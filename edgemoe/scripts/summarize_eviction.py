"""Compare eviction-policy runs (train_eviction.py): one row per run and capacity, learned policy vs LRU and Belady.

    python edgemoe/scripts/summarize_eviction.py outputs/runs/eviction_offline/feature_ablation/*  [--out table.md]

Reads each run's results.json and config.json. Gap closed = (LRU - learned) / (LRU - Belady with the runtime's prefill
rule), in decode miss rate; all on that run's val traces.
"""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", help="also write the table (markdown) here")
    args = parser.parse_args(argv)
    lines = ["| run | traces | features | arch | cap | LRU miss | learned miss | vs LRU | gap closed | "
             "prefill vs LRU |", "|---|---|---|---|---|---|---|---|---|---|"]
    for run in sorted(Path(r) for r in args.runs):
        if not (run / "results.json").exists():
            lines.append(f"| {run.name} | (no results) | | | | | | | | |")
            continue
        res = json.loads((run / "results.json").read_text())
        cfg = json.loads((run / "config.json").read_text())
        a = cfg["args"]
        traces = Path(cfg["traces"]).name
        for cap in res["capacities"]:
            pol = res["policies"]
            lru, learned = pol["lru"][str(cap)], pol["learned"][str(cap)]
            belady = pol["belady_eviction"][str(cap)]
            gap = (lru["decode_miss_rate"] - learned["decode_miss_rate"]) / max(
                lru["decode_miss_rate"] - belady["decode_miss_rate"], 1e-9)
            prefill = learned["prefill_misses_per_prompt"] / lru["prefill_misses_per_prompt"] - 1
            lines.append(f"| {run.name} | {traces} | {a.get('features', 'base')} | {a.get('arch', 'shared')} | {cap} | "
                         f"{lru['decode_miss_rate']:.4f} | {learned['decode_miss_rate']:.4f} | "
                         f"{learned['decode_miss_rate'] / lru['decode_miss_rate'] - 1:+.1%} | {gap:.1%} | {prefill:+.1%} |")
    table = "\n".join(lines)
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
