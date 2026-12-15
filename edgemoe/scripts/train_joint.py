"""Train the factored gate and the learned eviction policy together, in one loop (moe_offload/train/joint.py).

    python -u edgemoe/scripts/train_joint.py --set gate_type=factored miss_loss=top_m lam=0.5 capacity=32
    python -u edgemoe/scripts/train_joint.py --resume outputs/runs/<run dir>

The gate trains as in train_gate.py (same config file and settings), its cache simulated by the eviction scorer being
trained at the same time (LRU for the first `joint_warmup_steps` steps). A run directory
(outputs/runs/factored_learned_evict/<time>_joint_lam<l>_cap<C>/) holds config.json, metrics.jsonl (gate metrics, closed-loop validation, and
the scorer's loss / accuracy), checkpoints/ (gates + scorer; latest_scorer.pt is a plain scorer file) and, at the end,
scorer.pt. Evaluate with eval_closed_loop.py --checkpoint <run>/checkpoints/latest.pt --eviction-scorer <run>/scorer.pt.
"""

import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path

import torch
from train_gate import parse_overrides

from moe_offload.cache.allocation import capacity_name
from moe_offload.config import runs_dir
from moe_offload.run import git_state
from moe_offload.train.data import SequenceDataset
from moe_offload.train.joint import JointConfig, JointTrainer, load_joint_config
from moe_offload.train.trainer import load_base_model, prepare_model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="name in edgemoe/configs/ or a path")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    parser.add_argument("--resume", help="run directory to continue from its latest checkpoint")
    args = parser.parse_args(argv)

    if args.resume:
        run_dir = Path(args.resume)
        cfg = JointConfig(**json.loads((run_dir / "config.json").read_text())["config"])
    else:
        cfg = load_joint_config(args.config, **parse_overrides(args.set))
        if Path(cfg.output_dir).resolve() == Path(runs_dir("factored_lru", cfg.model)).resolve():
            cfg = dataclasses.replace(cfg, output_dir=runs_dir("factored_learned_evict", cfg.model))
        name = f"joint_lam{cfg.lam}_{capacity_name(cfg.capacity)}"
        run_dir = Path(cfg.output_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        run_dir.mkdir(parents=True)
        with open(run_dir / "config.json", "w") as f:
            json.dump({"tag": "train_joint", "config": cfg.to_dict(), "git": git_state()}, f, indent=2)
    print(f"run directory: {run_dir}", flush=True)

    torch.manual_seed(cfg.seed)
    train = SequenceDataset(cfg.dataset, "train", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    print(f"{len(train)} train / {len(val)} val sequences", flush=True)

    model = load_base_model(cfg.model, cfg.device_map)
    runtime = prepare_model(model, cfg)
    trainer = JointTrainer(model, runtime, cfg, train, val, run_dir)
    latest = run_dir / "checkpoints" / "latest.pt"
    if args.resume and latest.exists():
        trainer.load_checkpoint(latest)
        print(f"resumed at step {trainer.step} (scorer {'active' if trainer.scorer_active else 'warming up'})",
              flush=True)
    else:
        stats = trainer.calibrate_features()  # under LRU: the scorer is not trained yet
        if stats is not None:
            with open(run_dir / "feature_stats.json", "w") as f:
                json.dump(stats, f, indent=2)
    trainer.fit()


if __name__ == "__main__":
    main()
