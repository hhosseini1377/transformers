"""Routing histories for CECAR's scorer as its authors collect them: raw TriviaQA questions (no chat template), greedy decoding
by the original model for a fixed number of steps (past the end token), only the decode steps recorded.

    python -u edgemoe/scripts/collect_cecar_traces.py --model models_files/DeepSeek-V2-Lite-Chat --out data/.../cecar_triviaqa

Writes `<out>/train/shard_*.pt` in the format of record_traces.py with empty prompts, for scripts/train_cecar.py. As in
their script, the first decode step feeds the prompt's last token once more.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from moe_offload.models import load_model, load_processor, tokenizer_of
from moe_offload.run import git_state


@torch.no_grad()
def collect(model, prompts: list[list[int]], steps: int, pad_id: int) -> torch.Tensor:
    """`[B, L, steps, k]` uint8: the experts every decode step chose."""
    device = next(model.parameters()).device
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - len(p) :], mask[i, width - len(p) :] = torch.tensor(p), 1
    ids, mask = ids.to(device), mask.to(device)
    routers = [m.gate for m in model.modules() if hasattr(m, "gate") and hasattr(m, "experts")]
    step = [None] * len(routers)
    hooks = [r.register_forward_hook(lambda _m, _a, out, i=i: step.__setitem__(i, out[2])) for i, r in enumerate(routers)]
    try:
        out = model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=True,
                    logits_to_keep=1)
        token, history = ids[:, -1:], []
        for t in range(steps):
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            out = model(input_ids=token, attention_mask=mask, position_ids=mask.sum(-1, keepdim=True) - 1,
                        past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
            history.append(torch.stack(step, dim=1).to(torch.uint8))  # [B, L, k]
            token = out.logits[:, -1].argmax(-1, keepdim=True)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack(history, dim=2).cpu()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--questions", type=int, default=512)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    from datasets import load_dataset

    data = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="test")
    tokenizer = tokenizer_of(load_processor(args.model))
    prompts = [tokenizer(q.strip()).input_ids[:512] for q in data[: args.questions]["question"]]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    model = load_model(args.model, device_map=args.device).eval()
    out = Path(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, start in enumerate(range(0, len(prompts), args.batch_size)):
        topk = collect(model, prompts[start : start + args.batch_size], args.steps, pad_id)
        torch.save({"topk": [t.clone() for t in topk], "prompt_len": [0] * len(topk)}, out / "train" / f"shard_{n:03d}.pt")
        print(f"{start + len(topk)}/{len(prompts)} sequences ({time.time() - t0:.0f}s)", flush=True)
    (out / "meta.json").write_text(json.dumps({**vars(args), "dataset": "mandarjoshi/trivia_qa rc.nocontext test",
                                               "git": git_state(), "finished": True}, indent=2))


if __name__ == "__main__":
    main()
