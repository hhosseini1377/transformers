"""Training-free baseline: sweep a fixed, layer-specific bonus for cached experts.

    python -u edgemoe/scripts/sweep_bias.py --config train_gate --lambdas 0 0.1 0.2 0.5 1 2 5

Measures the per-layer logit scales once on training data, then runs the same teacher-forced validation as the trained
gates for each lambda and scale. Writes `logit_scales.json` and `sweep.jsonl` to outputs/runs/baselines/<time>_bias_cap<C>/; plot
them next to trained runs with `plot_runs.py <runs...> --sweep <run dir>/sweep.jsonl`.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from moe_offload.cache.allocation import capacity_arg, capacity_name
from moe_offload.config import load_train_config, results_dir
from moe_offload.run import git_state
from moe_offload.train.baseline import apply_bias, measure_logit_scale
from moe_offload.train.data import SequenceDataset
from moe_offload.train.trainer import GateTrainer, load_base_model, prepare_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, data, cache, validation")
    parser.add_argument("--capacity", type=capacity_arg, help="per layer: an int or an allocation file; default: config")
    parser.add_argument("--calibration-sequences", type=int, default=64, help="training sequences to measure on")
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0, 0.1, 0.2, 0.5, 1, 2, 5], help="for the gap")
    parser.add_argument("--range-lambdas", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2],
                        help="for the global max-min, which is a larger scale; pass none to skip it")
    args = parser.parse_args()

    overrides = {"gate_type": "linear", "gradient_checkpointing": False}
    if args.capacity is not None:
        overrides["capacity"] = args.capacity
    cfg = load_train_config(args.config, **overrides)

    run_dir = Path(results_dir(cfg.output_dir, "baselines")) / (
        f"{datetime.now():%Y%m%d-%H%M%S}_bias_{capacity_name(cfg.capacity)}")
    run_dir.mkdir(parents=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"tag": "bias_sweep", "config": cfg.to_dict(), "args": vars(args), "git": git_state()}, f, indent=2)
    print(f"run directory: {run_dir}", flush=True)

    torch.manual_seed(cfg.seed)
    train = SequenceDataset(cfg.dataset, "train", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    model = load_base_model(cfg.model, cfg.device_map)
    runtime = prepare_model(model, cfg)
    trainer = GateTrainer(model, runtime, cfg, train, val, run_dir)

    scales = measure_logit_scale(model, runtime, train, args.calibration_sequences)
    with open(run_dir / "logit_scales.json", "w") as f:
        json.dump(scales, f, indent=2)
    for stat in ("gap", "range"):
        values = scales[stat]
        mean = sum(values) / len(values)
        print(f"{stat}: min {min(values):.3f}  mean {mean:.3f}  max {max(values):.3f}", flush=True)

    for stat, lambdas in (("gap", args.lambdas), ("range", args.range_lambdas)):
        for lam in lambdas:
            apply_bias(runtime, scales[stat], lam)
            row = {"stat": stat, "lam": lam, **trainer.evaluate()}
            with open(run_dir / "sweep.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
