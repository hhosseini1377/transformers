"""Choose per-layer cache capacities for a fixed total of GPU slots, from recorded routing traces.

    python -u edgemoe/scripts/allocate_capacity.py --device cuda                  # 40 x 64 = 2560 slots, LRU
    python -u edgemoe/scripts/allocate_capacity.py --total 1280 --device cuda     # the memory of cap 32

1. Fit: replays `--fit-sequences` of the fit split (train) through LRU caches at every capacity of the grid
   (`--min`..`--max` by `--step`). Layers are independent caches, so this gives each layer's misses at each capacity.
2. Allocate: the per-layer capacities from the grid that sum to `--total` with the fewest misses (dynamic
   programming, `cache/allocation.py`). `--objective decode` counts decode misses (decode latency);
   `copies` adds the prefill misses (time to first token too).
3. Check: replays the eval split (val) with the uniform capacity of the same memory and with the allocation.

Writes outputs/allocations/<name>.json, usable wherever a capacity is accepted:
    bench_offload.py --capacity outputs/allocations/<name>.json
    train_gate.py --set capacity=outputs/allocations/<name>.json
Original-router traces: with a trained gate the best allocation differs (record gated traces and re-run).
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch

from moe_offload.cache.allocation import optimal_allocation
from moe_offload.config import REPO_ROOT, load_train_config
from moe_offload.run import git_state
from moe_offload.train.belady import load_traces, simulate, summarize


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: where the dataset is")
    parser.add_argument("--traces", help="trace directory (record_traces.py); default: <dataset dir>/../traces/original")
    parser.add_argument("--total", type=int, help="GPU slots over all layers; default: 64 per layer")
    parser.add_argument("--min", type=int, default=16, help="smallest capacity of a layer (at least top-k)")
    parser.add_argument("--max", type=int, default=160, help="largest capacity of a layer")
    parser.add_argument("--step", type=int, default=4, help="capacities considered: min, min+step, ..., max")
    parser.add_argument("--policy", default="lru", choices=["lru", "lfu"], help="the eviction policy at inference")
    parser.add_argument("--objective", default="decode", choices=["decode", "copies"],
                        help="decode: decode misses; copies: decode + prefill misses")
    parser.add_argument("--fit-split", default="train")
    parser.add_argument("--fit-sequences", type=int, default=1000, help="sequences of the fit split replayed")
    parser.add_argument("--eval-split", default="val")
    parser.add_argument("--eval-sequences", type=int, help="default: all")
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--name", help="allocation name; default: <policy>_<total>[_copies]")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "allocations"))
    return parser.parse_args(argv)


def per_sequence_objective(result: dict, objective: str) -> torch.Tensor:
    """`[C, L]` misses per sequence that the allocation minimizes."""
    sequences = max(result["prompts"], 1)
    misses = result["decode_misses"].double()
    if objective == "copies":
        misses = misses + result["prefill_misses"].double()
    return misses / sequences


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    traces = Path(args.traces) if args.traces else Path(cfg.dataset).parent / "traces" / "original"
    grid = list(range(args.min, args.max + 1, args.step))

    start = time.time()
    fit = load_traces(traces / args.fit_split, args.fit_sequences)
    num_layers, top_k = fit[0][1].shape[0], fit[0][1].shape[2]
    if args.min < top_k:
        raise SystemExit(f"--min must be at least top-k ({top_k}), or decode tokens would overflow the cache")
    total = args.total or 64 * num_layers
    name = args.name or f"{args.policy}_{total}" + ("_copies" if args.objective == "copies" else "")
    out = Path(args.out_dir) / f"{name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; pick another --name")
    fit_tokens = sum(a.shape[1] for _, a in fit)
    print(f"fit: {len(fit)} {args.fit_split} sequences, {fit_tokens} decode tokens; {len(grid)} capacities "
          f"{grid[0]}..{grid[-1]} on {args.device}", flush=True)

    curves = simulate(fit, grid, args.policy, args.num_experts, device=args.device)
    print(f"  replayed in {time.time() - start:.0f}s", flush=True)
    capacities = optimal_allocation(per_sequence_objective(curves, args.objective), grid, total)

    # check on held-out traces: the uniform capacity of the same memory against the allocation
    held_out = load_traces(traces / args.eval_split, args.eval_sequences)
    compared = [capacities]
    names = ["allocated"]
    if total % num_layers == 0:
        compared.insert(0, total // num_layers)
        names.insert(0, "uniform")
    start = time.time()
    checked = summarize(simulate(held_out, compared, args.policy, args.num_experts, device=args.device), names)
    print(f"eval: {len(held_out)} {args.eval_split} sequences in {time.time() - start:.0f}s", flush=True)

    fit_rates = summarize(curves, grid)
    allocation = {
        "capacities": capacities,
        "total": total,
        "num_layers": num_layers,
        "policy": args.policy,
        "objective": args.objective,
        "traces": str(traces),
        "fit": {"split": args.fit_split, "sequences": len(fit), "decode_tokens": fit_tokens, "grid": grid,
                # each layer's curve: decode misses per token at each grid capacity
                "decode_misses_per_token": (curves["decode_misses"].double() / max(fit_tokens, 1)).tolist(),
                "prefill_misses_per_prompt": (curves["prefill_misses"].double() / max(curves["prompts"], 1)).tolist(),
                "decode_miss_rate": {c: fit_rates[c]["decode_miss_rate"] for c in grid}},
        "eval": {"split": args.eval_split, "sequences": len(held_out), **checked},
        "args": vars(args),
        "created": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "git": git_state(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(allocation, indent=2))

    print(f"\ncapacities per layer (total {total}):")
    for row in range(0, num_layers, 10):
        print("  " + " ".join(f"{layer:>2d}:{capacities[layer]:<4d}" for layer in range(row, min(row + 10, num_layers))))
    print(f"\n{args.eval_split}, {args.policy}: {'':10s}{'decode miss':>12s}{'misses/token':>14s}{'prefill/prompt':>16s}")
    for key in names:
        r = checked[key]
        print(f"  {key:28s}{r['decode_miss_rate']:>12.4f}{r['decode_misses_per_token']:>14.1f}"
              f"{r['prefill_misses_per_prompt']:>16.0f}")
    if "uniform" in checked:
        u, a = checked["uniform"], checked["allocated"]
        print(f"  {'change':28s}{a['decode_miss_rate'] / u['decode_miss_rate'] - 1:>12.1%}"
              f"{a['decode_misses_per_token'] - u['decode_misses_per_token']:>14.1f}"
              f"{a['prefill_misses_per_prompt'] - u['prefill_misses_per_prompt']:>16.0f}")
        print("\nper layer decode miss rate, uniform -> allocated:")
        for row in range(0, num_layers, 5):
            print("  " + "  ".join(
                f"{layer:>2d}: {u['decode_miss_rate_per_layer'][layer]:.3f}->{a['decode_miss_rate_per_layer'][layer]:.3f}"
                for layer in range(row, min(row + 5, num_layers))))
    print(f"\nsaved to {out}")
    return out


if __name__ == "__main__":
    main()
