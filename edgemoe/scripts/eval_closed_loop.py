"""Closed-loop evaluation of a trained gate under a given cache policy (LRU, or a learned eviction policy).

    python -u edgemoe/scripts/eval_closed_loop.py --checkpoint <run>/checkpoints/latest.pt
    python -u edgemoe/scripts/eval_closed_loop.py --checkpoint <run>/checkpoints/latest.pt --eviction-scorer <scorer.pt>
    python -u edgemoe/scripts/eval_closed_loop.py --original --capacity 32 [--eviction-scorer <scorer.pt>]
    python -u edgemoe/scripts/eval_closed_loop.py --router-weights <remoe run>/checkpoints/latest.pt --capacity 32
    python -u edgemoe/scripts/eval_closed_loop.py --bias-file <bias sweep>/logit_scales.json --bias-lambda 0.5 --capacity 32

The gate routes under the residency its own routing produces in the simulated cache (carried across sequences), with
evictions decided by the given policy: exactly the training run's validation (`GateTrainer.evaluate`): teacher-forced
KL to the original model on the answer positions and the counted decode miss rate, on the first `--eval-sequences`
val sequences. Use it to compare gates trained under one policy and evaluated under another. Prints and writes
outputs/runs/factored_learned_evict/<time>_closedloop_<tag>/result.json.
"""

import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path

import torch

from moe_offload.config import TrainConfig, load_train_config, runs_dir
from moe_offload.run import git_state
from moe_offload.train.data import SequenceDataset
from moe_offload.train.trainer import GateTrainer, load_base_model, load_gate_checkpoint, prepare_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="a gate training checkpoint (its settings are used)")
    parser.add_argument("--original", action="store_true", help="the original routers (no gate)")
    parser.add_argument("--router-weights", help="ReMoE: fine-tuned router weights (train_remoe.py checkpoint)")
    parser.add_argument("--bias-file", help="fixed-bias baseline: logit_scales.json from sweep_bias.py")
    parser.add_argument("--bias-lambda", type=float)
    parser.add_argument("--bias-stat", default="gap")
    parser.add_argument("--config", default="train_gate", help="settings for the routers without --checkpoint")
    parser.add_argument("--eviction-scorer", default="", help="learned eviction policy; default: LRU")
    parser.add_argument("--capacity", type=int, help="default: the checkpoint's")
    parser.add_argument("--eval-sequences", type=int, default=64)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--tag", help="name for the result directory")
    args = parser.parse_args(argv)
    chosen = [args.checkpoint is not None, args.original, args.router_weights is not None, args.bias_file is not None]
    if sum(chosen) != 1:
        parser.error("give exactly one of --checkpoint, --original, --router-weights, --bias-file")
    if (args.bias_file is None) != (args.bias_lambda is None):
        parser.error("--bias-file and --bias-lambda go together")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
        fields = {f.name for f in dataclasses.fields(TrainConfig)}
        cfg = TrainConfig(**{k: v for k, v in saved.items() if k in fields})
    else:  # plain linear gates, configured below: zero bonus (original, ReMoE) or a fixed bias
        cfg = load_train_config(args.config, gate_type="linear")
    overrides = {"eviction_scorer": str(Path(args.eviction_scorer).resolve()) if args.eviction_scorer else "",
                 "eval_sequences": args.eval_sequences, "device_map": args.device_map, "init_checkpoint": "",
                 "gradient_checkpointing": False}
    if args.capacity:
        overrides["capacity"] = args.capacity
    cfg = dataclasses.replace(cfg, **overrides)
    policy = "learned" if cfg.eviction_scorer else cfg.policy
    if args.checkpoint:
        method = Path(args.checkpoint).parents[1].name
    elif args.original:
        method = "original"
    elif args.router_weights:
        method = Path(args.router_weights).parents[1].name
    else:
        method = f"bias_{args.bias_stat}_lam{args.bias_lambda}"
    tag = args.tag or f"{method}_{policy}"
    run_dir = Path(runs_dir("factored_learned_evict", cfg.model)) / f"{datetime.now():%Y%m%d-%H%M%S}_closedloop_{tag}"
    run_dir.mkdir(parents=True)

    model = load_base_model(cfg.model, cfg.device_map)
    runtime = prepare_model(model, cfg)
    if args.checkpoint:
        load_gate_checkpoint(runtime, args.checkpoint)
    elif args.router_weights:  # the teacher (KL reference) stays the original router
        from moe_offload.train.remoe import router_weights

        with torch.no_grad():
            for gate, w in zip(runtime.gates, router_weights(args.router_weights)):
                gate.keep_teacher_copy()
                gate.w_hidden.copy_(w.to(gate.w_hidden.device, gate.w_hidden.dtype))
    elif args.bias_file:
        from moe_offload.train.baseline import apply_bias

        apply_bias(runtime, json.loads(Path(args.bias_file).read_text())[args.bias_stat], args.bias_lambda)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    trainer = GateTrainer(model, runtime, cfg, val, val, run_dir)
    metrics = trainer.evaluate()
    result = {"method": method, "checkpoint": args.checkpoint, "router_weights": args.router_weights,
              "bias_file": args.bias_file, "bias_lambda": args.bias_lambda, "eviction_policy": policy, "eviction_scorer": cfg.eviction_scorer,
              "capacity": cfg.capacity, "lam": cfg.lam, "eval_sequences": cfg.eval_sequences, **metrics,
              "git": git_state()}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "git"}, indent=2))
    print(f"saved to {run_dir}")


if __name__ == "__main__":
    main()
