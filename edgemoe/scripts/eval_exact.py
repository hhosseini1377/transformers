"""Exact token-by-token evaluation of several methods at once (moe_offload/train/exact_eval.py).

    python -u edgemoe/scripts/eval_exact.py --config deepseek_train_gate --capacity 32 --methods methods.json --out results.json

`methods.json` is a list of methods, e.g.
    [{"name": "original", "kind": "original"},
     {"name": "bias0.5", "kind": "bias", "bias_file": ".../logit_scales.json", "bias_stat": "gap", "lam": 0.5},
     {"name": "joint0.5", "kind": "gate", "checkpoint": ".../latest.pt", "scorer": ".../scorer.pt"},
     {"name": "cecar", "kind": "cecar", "beta": 1.0, "tau": 3, "cecar_scorer": ".../scorer.pt"}]
The results (KL, miss rate, misses per token, experts run) go to --out.
"""

import argparse
import json
import time
from pathlib import Path

from moe_offload.config import load_train_config
from moe_offload.models import load_model
from moe_offload.run import git_state
from moe_offload.train.data import SequenceDataset
from moe_offload.train.exact_eval import ExactEvaluator


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, dataset, truncation")
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--methods", required=True, help="JSON file: a list of methods")
    parser.add_argument("--sequences", type=int, default=64)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda:0", help="or auto: spread the model over all visible GPUs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg = load_train_config(args.config)
    methods = json.loads(Path(args.methods).read_text())
    for m in methods:
        if m["kind"] == "bias" and "bias" not in m:
            m["bias"] = json.loads(Path(m["bias_file"]).read_text())[m.get("bias_stat", "gap")]
    data = SequenceDataset(cfg.dataset, args.split, cfg.max_prompt_tokens, cfg.max_answer_tokens)
    evaluator = ExactEvaluator(load_model(cfg.model, device_map=args.device), methods, args.capacity)
    t0 = time.time()

    def log(done, sums):
        if done % 8 == 0:
            tokens = sum(s["tokens"] for s in sums)
            print(f"{done} sequences, {tokens} tokens, {1000 * (time.time() - t0) / tokens:.0f} ms/token", flush=True)

    results = evaluator.run(data, args.sequences, log)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": args.config, "model": cfg.model, "dataset": cfg.dataset, "split": args.split,
                               "capacity": args.capacity, "seconds": time.time() - t0, "git": git_state(),
                               "results": results}, indent=1))
    print(f"{'method':28s}{'KL':>9s}{'miss rate':>11s}{'miss/token':>12s}{'miss/request':>14s}{'experts':>9s}")
    for r in results:
        print(f"{r['name']:28s}{r['val_kl']:9.4f}{r['val_counted_miss']:11.4f}{r['misses_per_token']:12.2f}"
              f"{r['miss_per_request']:14.4f}{r['experts_per_layer']:9.2f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
