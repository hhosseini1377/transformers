"""Benchmark a routing method with teacher-forced decoding: latency, cache misses and output quality in one pass.

Every method decodes the same reference answers token by token: the model predicts the next token, but the next input
is always the reference token. So each method does the same amount of work (latency is comparable), the cache evolves
exactly as in decoding (no replayed masks), and each step gives the method's real next-token distribution, which is
scored against the reference (perplexity) and against the original model (KL).

The original model's distributions do not depend on the cache, so they are computed once (a run with the original
routers, `teacher_record`) and stored compactly: per position, the top-k log-probabilities and the log-probability of
the reference token.
"""

import math
import time

import torch
import torch.nn.functional as F
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.generation.streamers import BaseStreamer


class ForceTokens(LogitsProcessor):
    """Makes `generate` emit `tokens` in order, whatever the model predicts (the raw logits are kept separately)."""

    def __init__(self, tokens: list[int]):
        self.tokens = tokens
        self.step = 0

    def __call__(self, input_ids, scores):
        forced = torch.full_like(scores, float("-inf"))
        forced[:, self.tokens[min(self.step, len(self.tokens) - 1)]] = 0
        self.step += 1
        return forced


class StepTimer(BaseStreamer):
    """Timestamps from `generate`: one when it starts (the prompt), then one per new token.

    `generate` moves each new token to the CPU before passing it here, which waits for the GPU, so the timestamps
    mark finished steps.
    """

    def __init__(self):
        self.times = []

    def put(self, value):
        self.times.append(time.perf_counter())

    def end(self):
        pass


@torch.no_grad()
def forced_decode(model, prompt: list[int], answer: list[int], pad_id: int):
    """Decode `answer` after `prompt`, forcing each token. Returns `(logits [A, V] float32, step_times)`.

    `logits[i]` is the model's distribution for `answer[i]`; `step_times` has `A + 1` timestamps (start, then one per
    token), so `times[1] - times[0]` is the time to the first token (prefill) and the rest are decode steps.
    """
    input_ids = torch.tensor([prompt], device=model.device)
    timer = StepTimer()
    out = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=len(answer),
        do_sample=False,
        logits_processor=LogitsProcessorList([ForceTokens(answer)]),
        output_logits=True,
        return_dict_in_generate=True,
        pad_token_id=pad_id,
        streamer=timer,
    )
    logits = torch.cat(out.logits).float()
    generated = out.sequences[0, len(prompt) :].tolist()
    if generated != answer[: len(generated)] or len(generated) != len(answer):
        raise RuntimeError("Forced decoding did not reproduce the reference answer")
    return logits, timer.times


def teacher_record(logits: torch.Tensor, answer: list[int], top_k: int) -> dict:
    """What later runs need from the original model for one sequence: top-k log-probs and the reference log-prob."""
    logp = F.log_softmax(logits, dim=-1)
    values, indices = logp.topk(top_k, dim=-1)
    targets = torch.tensor(answer, device=logp.device)
    return {
        "topk_logp": values.cpu(),
        "topk_idx": indices.to(torch.int32).cpu(),
        "ref_logp": logp.gather(-1, targets[:, None])[:, 0].cpu(),
    }


def topk_kl(logits: torch.Tensor, topk_logp: torch.Tensor, topk_idx: torch.Tensor) -> torch.Tensor:
    """Per-position KL(teacher || model), with the teacher kept as its top-k tokens plus one bucket for the rest.

    Merging the tail into one bucket can only lower the KL, so this slightly underestimates it; the coverage of the
    top-k (reported separately) says by how much it can matter.
    """
    logq = F.log_softmax(logits.float(), dim=-1)
    topk_logp = topk_logp.to(logq.device)
    p = topk_logp.exp()
    q_logp = logq.gather(-1, topk_idx.to(logq.device).long())
    p_tail = (1 - p.sum(-1)).clamp(min=0)
    q_tail = (1 - q_logp.exp().sum(-1)).clamp(min=1e-12)
    head = (p * (topk_logp - q_logp)).sum(-1)
    tail = torch.where(p_tail > 0, p_tail * (p_tail.clamp(min=1e-12).log() - q_tail.log()), torch.zeros_like(p_tail))
    return head + tail


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def run_benchmark(model, runtime, records: list, pad_id: int, warmup: list, teacher=None, save_teacher_top_k=None):
    """Teacher-forced decoding of `records` (`(prompt_ids, answer_ids)` pairs), after `warmup` pairs (not measured).

    The cache starts empty, carries over from one sequence to the next, and is warmed by `warmup`. With `teacher`
    (from a run with the original routers, same records) the result includes KL and agreement with it; with
    `save_teacher_top_k` it also returns this run's distributions as a teacher.
    Returns `(summary, per_sequence, teacher_out)`.
    """
    if teacher is not None and len(teacher) != len(records):
        raise ValueError(f"Teacher file has {len(teacher)} sequences, this run has {len(records)}")
    model.eval()
    runtime.reset()
    for prompt, answer in warmup:
        forced_decode(model, prompt, answer, pad_id)
    runtime.reset_stats()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    per_sequence, teacher_out = [], []
    totals = {"nll": 0.0, "teacher_nll": 0.0, "kl": 0.0, "coverage": 0.0, "top1": 0, "tokens": 0}
    ttft, steps = [], []
    for index, (prompt, answer) in enumerate(records):
        before = runtime.stats()
        logits, times = forced_decode(model, prompt, answer, pad_id)
        after = runtime.stats()

        targets = torch.tensor(answer, device=logits.device)
        nll = F.cross_entropy(logits, targets, reduction="sum").item()
        seq = {
            "index": index,
            "prompt_tokens": len(prompt),
            "answer_tokens": len(answer),
            "ttft_s": times[1] - times[0],
            "decode_ms_per_token": 1e3 * (times[-1] - times[1]) / max(len(answer) - 1, 1),
            "nll_per_token": nll / len(answer),
            "decode_misses": after["decode"]["misses"] - before["decode"]["misses"],
            "prefill_misses": after["prefill"]["misses"] - before["prefill"]["misses"],
        }
        totals["nll"] += nll
        totals["tokens"] += len(answer)
        ttft.append(seq["ttft_s"])
        steps += [b - a for a, b in zip(times[1:], times[2:])]

        if teacher is not None:
            t = teacher[index]
            if t["ref_logp"].numel() != len(answer):
                raise ValueError(f"Teacher sequence {index} has {t['ref_logp'].numel()} tokens, not {len(answer)}")
            kl = topk_kl(logits, t["topk_logp"], t["topk_idx"])
            top1 = (logits.argmax(-1).cpu() == t["topk_idx"][:, 0].long()).sum().item()
            coverage = t["topk_logp"].exp().sum(-1).sum().item()
            teacher_nll = -t["ref_logp"].sum().item()
            seq.update({"kl_per_token": kl.mean().item(), "top1_agreement": top1 / len(answer)})
            totals["kl"] += kl.sum().item()
            totals["top1"] += top1
            totals["coverage"] += coverage
            totals["teacher_nll"] += teacher_nll
        if save_teacher_top_k:
            teacher_out.append(teacher_record(logits, answer, save_teacher_top_k))
        per_sequence.append(seq)
        del logits

    stats = runtime.stats()
    tokens = totals["tokens"]
    decode_tokens = len(steps)
    summary = {
        "sequences": len(records),
        "answer_tokens": tokens,
        "latency": {
            "ttft_ms_mean": 1e3 * sum(ttft) / len(ttft),
            "ttft_ms_p50": 1e3 * _percentile(ttft, 0.5),
            "decode_ms_per_token_mean": 1e3 * sum(steps) / max(decode_tokens, 1),
            "decode_ms_per_token_p50": 1e3 * _percentile(steps, 0.5) if steps else None,
            "decode_ms_per_token_p90": 1e3 * _percentile(steps, 0.9) if steps else None,
            "decode_tokens_per_s": decode_tokens / sum(steps) if steps else None,
        },
        "cache": {
            "decode_miss_rate": stats["decode"]["miss_rate"],
            "decode_miss_rate_per_layer": stats["decode"]["miss_rate_per_layer"],
            "decode_misses_per_token": stats["decode"]["misses"] / max(tokens, 1),
            "prefill_misses_per_sequence": stats["prefill"]["misses"] / len(records),
            "prefill_bypasses_per_sequence": stats["prefill"]["bypasses"] / len(records),
        },
        "quality": {
            "nll_per_token": totals["nll"] / tokens,
            "perplexity": math.exp(totals["nll"] / tokens),
        },
        "max_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
    }
    if "store" in stats:
        store = stats["store"]
        summary["cache"].update({
            "copies": store["copies"],
            "scratch_copies": store["scratch_copies"],
            "gib_copied": store["bytes_copied"] / 2**30,
            "mib_copied_per_token": store["bytes_copied"] / 2**20 / max(tokens, 1),
        })
    if teacher is not None:
        summary["quality"].update({
            "perplexity_teacher": math.exp(totals["teacher_nll"] / tokens),
            "perplexity_ratio": math.exp((totals["nll"] - totals["teacher_nll"]) / tokens),
            "kl_per_token": totals["kl"] / tokens,
            "teacher_topk_coverage": totals["coverage"] / tokens,
            "top1_agreement": totals["top1"] / tokens,
        })
    return summary, per_sequence, teacher_out
