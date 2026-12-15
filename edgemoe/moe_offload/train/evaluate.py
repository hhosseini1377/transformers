"""Evaluation with real autoregressive generation and a live cache: no masks, no replay, no approximation.

Prompts are processed as one stream, like a server: the cache starts empty once and carries over from one prompt
to the next. Quality is measured against the original model's greedy answers stored in the dataset.
"""

import math

import torch
import torch.nn.functional as F

from ..patch import OffloadRuntime
from .data import SequenceDataset
from .losses import kl_per_position
from .replay import CacheReplay, replayed_masks


# measured CPU->GPU copy of one bf16 expert (6 MiB) from pinned memory on an A100 80GB PCIe
EXPERT_COPY_SECONDS = 260e-6


def _prefix_agreement(generated: list[int], reference: list[int]) -> float:
    """Fraction of the reference answer reproduced before the first differing token."""
    matched = 0
    for a, b in zip(generated, reference):
        if a != b:
            break
        matched += 1
    return matched / max(len(reference), 1)


@torch.no_grad()
def evaluate_live(
    model,
    runtime: OffloadRuntime,
    dataset: SequenceDataset,
    num_sequences: int,
    max_new_tokens: int,
    expert_copy_seconds: float = EXPERT_COPY_SECONDS,
) -> dict:
    """Greedy generation over the first `num_sequences` prompts with the runtime's live (simulated) cache."""
    model.eval()
    runtime.reset()
    config = model.generation_config
    pad_id = config.pad_token_id if config.pad_token_id is not None else 0

    agreements, exact, generated_tokens = [], 0, 0
    for index in range(min(num_sequences, len(dataset))):
        prompt, reference = dataset.records[index]
        input_ids = torch.tensor([prompt], device=model.device)
        out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=min(max_new_tokens, len(reference)),
            do_sample=False,
            pad_token_id=pad_id,
        )
        generated = out[0, len(prompt) :].tolist()
        target = reference[:max_new_tokens]
        agreements.append(_prefix_agreement(generated, target))
        exact += generated == target
        generated_tokens += len(generated)

    stats = runtime.stats()
    decode = stats["decode"]
    num_layers = runtime.residency.num_layers
    return {
        "sequences": len(agreements),
        "generated_tokens": generated_tokens,
        "decode_miss_rate": decode["miss_rate"],
        "decode_miss_rate_per_layer": decode["miss_rate_per_layer"],
        "decode_misses_per_token": decode["misses"] / max(generated_tokens, 1),
        "prefill_misses_per_sequence": stats["prefill"]["misses"] / max(len(agreements), 1),
        # all of a token's misses sit on the critical path of decoding (copies are not overlapped yet)
        "predicted_transfer_ms_per_token": 1e3 * expert_copy_seconds * decode["misses"] / max(generated_tokens, 1),
        "prefix_agreement": sum(agreements) / max(len(agreements), 1),
        "exact_match": exact / max(len(agreements), 1),
        "num_layers": num_layers,
    }


@torch.no_grad()
def evaluate_perplexity(
    model, runtime: OffloadRuntime, dataset: SequenceDataset, num_sequences: int, iterations: int = 1
) -> dict:
    """Teacher-forced perplexity of the answer tokens of the first `num_sequences`, against the original routers.

    Uses the same replayed per-token cache masks as validation, with its own cache stream; the live cache and its
    statistics are not touched. Perplexity is `exp(mean negative log-likelihood per token)`, weighted by token. When
    the answers are the original model's own output, this measures closeness to that model more than language quality,
    and is not comparable with perplexity on human-written text.
    """
    model.eval()
    residency = runtime.residency
    replay = CacheReplay(
        residency.num_layers, residency.num_experts, residency.capacity.tolist(), policy=residency.policy.name
    )
    nll, nll_original, kl, tokens = 0.0, 0.0, 0.0, 0
    used = min(num_sequences, len(dataset))
    for index in range(used):
        input_ids, prompt_len = dataset[index]
        input_ids = input_ids.to(model.device)
        targets = input_ids[0, prompt_len:]
        # positions prompt-1 .. T-2 predict the answer tokens
        keep = targets.numel() + 1
        masks, replayed = replayed_masks(model, runtime, input_ids, prompt_len, replay, iterations)
        with runtime.teacher_mode():
            original = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep).logits[0, :-1].float()
        with runtime.mask_mode(masks):
            gated = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep).logits[0, :-1].float()
        replay.commit(replayed)
        targets = targets.to(gated.device)
        nll += F.cross_entropy(gated, targets, reduction="sum").item()
        nll_original += F.cross_entropy(original.to(gated.device), targets, reduction="sum").item()
        kl += kl_per_position(gated, original.to(gated.device)).sum().item()
        tokens += targets.numel()
    return {
        "perplexity_sequences": used,
        "perplexity_tokens": tokens,
        "perplexity": math.exp(nll / tokens),
        "perplexity_original": math.exp(nll_original / tokens),
        "perplexity_ratio": math.exp((nll - nll_original) / tokens),
        "nll_per_token": nll / tokens,
        "nll_per_token_original": nll_original / tokens,
        "kl_per_token": kl / tokens,
    }
