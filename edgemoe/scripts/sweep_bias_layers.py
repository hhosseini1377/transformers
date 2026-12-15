"""Fixed-bias baseline with a lambda per layer, chosen so that every layer reaches the same cache miss rate.

    python -u edgemoe/scripts/sweep_bias_layers.py --capacity 64

1. Measures the per-layer logit scales (as sweep_bias.py) on training sequences.
2. Calibration sweep, on training sequences: one shared lambda per run over a grid, saving each layer's cache miss rate
   -> layer_sweep.jsonl.
3. For each target miss rate, picks every layer's lambda from that sweep and evaluates the combination on the
   validation sequences (same validation as trained gates) -> sweep.jsonl, plottable with `plot_runs.py --sweep`, and
   layer_lambdas_target<t>.json.

The per-layer lambdas can then be used anywhere fixed bias can: `--layer-sweep <run dir>/layer_sweep.jsonl
--cmr-target <t>` in eval_gate.py and bench_offload.py. Results go to outputs/runs/baselines/<time>_bias_layers_cap<C>/.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from moe_offload.config import load_train_config, results_dir
from moe_offload.patch import attach, attach_gate
from moe_offload.run import git_state
from moe_offload.train.baseline import BIAS_STATISTICS, apply_bias, layer_lambdas, measure_logit_scale
from moe_offload.train.data import SequenceDataset
from moe_offload.train.layer_sweep import evaluate_per_layer
from moe_offload.train.trainer import load_base_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, data, cache policy")
    parser.add_argument("--capacity", type=int, default=64)
    parser.add_argument("--stat", default="gap", choices=BIAS_STATISTICS, help="per-layer logit scale")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5])
    parser.add_argument("--calibration-split", default="train", help="where each layer's miss rate is measured")
    parser.add_argument("--calibration-sequences", type=int, default=64)
    parser.add_argument("--scale-sequences", type=int, default=64, help="training sequences for the logit scales")
    parser.add_argument("--targets", type=float, nargs="*", default=[0.02, 0.03, 0.05, 0.08, 0.12],
                        help="per-layer miss rates to evaluate on validation; none skips step 3")
    parser.add_argument("--eval-sequences", type=int, help="validation sequences; default from the config (64)")
    parser.add_argument("--device-map", default="auto")
    return parser.parse_args(argv)


def append(path: Path, row: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config, capacity=args.capacity, gate_type="linear")
    eval_sequences = args.eval_sequences or cfg.eval_sequences

    run_dir = Path(results_dir(cfg.output_dir, "baselines")) / f"{datetime.now():%Y%m%d-%H%M%S}_bias_layers_cap{args.capacity}"
    run_dir.mkdir(parents=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"tag": "bias_layers", "config": cfg.to_dict(), "args": vars(args), "git": git_state()}, f, indent=2)
    print(f"run directory: {run_dir}", flush=True)

    torch.manual_seed(cfg.seed)
    calibration = SequenceDataset(cfg.dataset, args.calibration_split, cfg.max_prompt_tokens, cfg.max_answer_tokens)
    train = SequenceDataset(cfg.dataset, "train", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    model = load_base_model(cfg.model, args.device_map)
    runtime = attach(model, capacity=args.capacity, mode="simulated", policy=cfg.policy)
    attach_gate(model, runtime, gate_type="linear")

    # 1. per-layer logit scales
    scales = measure_logit_scale(model, runtime, train, args.scale_sequences)
    (run_dir / "logit_scales.json").write_text(json.dumps(scales, indent=2))
    bias = scales[args.stat]

    # 2. calibration sweep: one shared lambda per run, each layer's miss rate
    rows = []
    for lam in args.lambdas:
        apply_bias(runtime, bias, lam)
        result = evaluate_per_layer(model, runtime, calibration, args.calibration_sequences, cfg.mask_iterations)
        row = {"stat": args.stat, "lam": lam, "capacity": args.capacity, "split": args.calibration_split, **result}
        rows.append(row)
        append(run_dir / "layer_sweep.jsonl", row)
        per_layer = result["counted_miss_per_layer"]
        print(f"lam {lam}: miss {result['counted_miss']:.4f} kl {result['kl']:.4f} "
              f"layers min {min(per_layer):.4f} max {max(per_layer):.4f}", flush=True)

    # 3. per-layer lambdas for each target, evaluated on validation
    for target in args.targets:
        lams, flagged = layer_lambdas(rows, target)
        apply_bias(runtime, bias, lams)
        result = evaluate_per_layer(model, runtime, val, eval_sequences, cfg.mask_iterations)
        row = {
            "stat": f"{args.stat} per-layer",
            "lam": target,
            "target": target,
            "layer_lambdas": lams,
            "flagged_layers": flagged,
            "val_counted_miss": result["counted_miss"],
            "val_counted_miss_per_layer": result["counted_miss_per_layer"],
            "val_kl": result["kl"],
        }
        append(run_dir / "sweep.jsonl", row)
        (run_dir / f"layer_lambdas_target{target}.json").write_text(json.dumps(
            {"target": target, "capacity": args.capacity, "stat": args.stat, "layer_lambdas": lams,
             "flagged_layers": flagged}, indent=2))
        print(f"target {target}: val miss {result['counted_miss']:.4f} kl {result['kl']:.4f} "
              f"lambdas {min(lams):.2f}-{max(lams):.2f} flagged {flagged}", flush=True)
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
