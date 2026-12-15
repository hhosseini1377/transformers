"""Smoke test: load the real model with offloaded experts, generate, and report cache statistics and speed."""

import argparse
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from moe_offload.cache.allocation import capacity_arg
from moe_offload.patch import load_offloaded


REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(REPO_ROOT / "models_files" / "Qwen3.6-35B-A3B"))
    parser.add_argument("--capacity", type=capacity_arg, default=64,
                        help="experts cached on the GPU per layer: an int, or an allocation file")
    parser.add_argument("--policy", default="lru")
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--prompt", default="Explain why the sky is blue in three sentences.")
    parser.add_argument(
        "--gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replace the routers with CacheAwareRouter (--no-gate keeps the original routers)",
    )
    args = parser.parse_args()
    print(f"loading {args.model} with capacity {args.capacity}, policy {args.policy}, gate {args.gate}")
    t0 = time.perf_counter()
    model, runtime = load_offloaded(args.model, capacity=args.capacity, policy=args.policy, gate=args.gate)
    processor = AutoProcessor.from_pretrained(args.model)
    print(f"loaded in {time.perf_counter() - t0:.0f}s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    print(f"routers: {'CacheAwareRouter x' + str(len(runtime.gates)) if runtime.gates else 'original'}")

    messages = [{"role": "user", "content": [{"type": "text", "text": args.prompt}]}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=args.new_tokens, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    new_tokens = out.shape[1] - inputs["input_ids"].shape[1]

    print(processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
    stats = runtime.stats()
    for phase in ("prefill", "decode"):
        s = stats[phase]
        print(f"{phase}: miss rate {s['miss_rate']:.3f} ({s['misses']} misses, {s['bypasses']} bypassed)")
    print(f"copied {stats['store']['bytes_copied'] / 2**30:.2f} GiB")
    print(f"{new_tokens} tokens in {elapsed:.1f}s ({new_tokens / elapsed:.2f} tok/s, prefill included)")


if __name__ == "__main__":
    main()
