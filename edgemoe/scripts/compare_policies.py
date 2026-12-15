"""How far LRU is from the best possible eviction policy: LRU, LFU and Belady (MIN) on recorded routing traces.

    python -u edgemoe/scripts/compare_policies.py                                 # data/traces/original, val + train
    python -u edgemoe/scripts/compare_policies.py --splits val --capacities 32 64
    python -u edgemoe/scripts/compare_policies.py --splits val --capacities 64 outputs/allocations/lru_2560.json

Replays each split's traces in order through one cache per layer (carried across sequences, as at inference) for
every capacity (an int, or an allocation file: per-layer capacities) and policy (`moe_offload/train/belady.py`).
Runs on CPU by default (`--device cuda` is much faster with many capacities). Results go to
outputs/runs/eviction_offline/<time>_policies_<traces>/ (config.json, results.json).
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from moe_offload.cache.allocation import capacity_arg, capacity_name, resolve_capacity
from moe_offload.config import load_train_config, results_dir
from moe_offload.run import git_state
from moe_offload.train.belady import POLICIES, load_traces, next_uses, simulate, summarize


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: where the dataset and outputs are")
    parser.add_argument("--traces", help="trace directory (record_traces.py); default: <dataset dir>/../traces/original")
    parser.add_argument("--splits", nargs="+", default=["val", "train"])
    parser.add_argument("--capacities", type=capacity_arg, nargs="+", default=[32, 48, 64],
                        help="ints and/or allocation files (allocate_capacity.py)")
    parser.add_argument("--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    parser.add_argument("--max-sequences", type=int, help="per split (default: all)")
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args(argv)


def print_table(split: str, results: dict, capacities: list) -> None:
    print(f"\n{split}: decode miss rate (prefill misses per prompt)")
    print(f"{'policy':14s}" + "".join(f"{f'cap {c}' if isinstance(c, int) else c:>22s}" for c in capacities))
    for policy, by_cap in results.items():
        cells = "".join(f"{by_cap[c]['decode_miss_rate']:>13.4f} ({by_cap[c]['prefill_misses_per_prompt']:6.0f})"
                        for c in capacities)
        print(f"{policy:14s}{cells}")
    if "lru" in results and "belady" in results:
        gaps = "".join(f"{-(1 - results['belady'][c]['decode_miss_rate'] / results['lru'][c]['decode_miss_rate']):>22.1%}"
                       for c in capacities)
        print(f"{'belady vs lru':14s}{gaps}")


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    traces = Path(args.traces) if args.traces else Path(cfg.dataset).parent / "traces" / "original"
    run_dir = Path(results_dir(cfg.output_dir, "eviction_offline")) / f"{datetime.now():%Y%m%d-%H%M%S}_policies_{traces.name}"
    run_dir.mkdir(parents=True)
    meta = json.loads((traces / "meta.json").read_text()) if (traces / "meta.json").exists() else None
    (run_dir / "config.json").write_text(json.dumps(
        {"tag": "policies", "args": vars(args), "traces": str(traces), "traces_meta": meta, "git": git_state()},
        indent=2))
    print(f"run directory: {run_dir}", flush=True)

    out = {}
    for split in args.splits:
        start = time.time()
        sequences = load_traces(traces / split, args.max_sequences)
        num_layers = sequences[0][1].shape[0]
        names = [c if isinstance(c, int) else capacity_name(c) for c in args.capacities]
        capacities = [c if isinstance(c, int) else resolve_capacity(c, num_layers) for c in args.capacities]
        tokens = sum(a.shape[1] for _, a in sequences)
        print(f"{split}: {len(sequences)} sequences, {tokens} decode tokens ({time.time() - start:.0f}s)", flush=True)
        uses = next_uses(sequences, args.num_experts) if "belady" in args.policies else None
        results = {}
        for policy in args.policies:
            start = time.time()
            result = simulate(sequences, capacities, policy, args.num_experts, uses, device=args.device)
            results[policy] = summarize(result, names)
            rates = ", ".join(f"{c}: {results[policy][c]['decode_miss_rate']:.4f}" for c in names)
            print(f"  {policy}: {rates} ({time.time() - start:.0f}s)", flush=True)
        out[split] = {"sequences": len(sequences), "decode_tokens": tokens, "results": results,
                      "capacities": dict(zip(map(str, names), capacities))}
        (run_dir / "results.json").write_text(json.dumps(out, indent=2))
        print_table(split, results, names)
    print(f"\nsaved to {run_dir}")


if __name__ == "__main__":
    main()
