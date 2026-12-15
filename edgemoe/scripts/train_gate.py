"""Train the cache-aware gates.

    python -u edgemoe/scripts/train_gate.py --config train_gate --set lam=0.3
    python -u edgemoe/scripts/train_gate.py --resume outputs/runs/<run dir>
    python -u edgemoe/scripts/train_gate.py --set init_checkpoint=<run>/checkpoints/latest.pt \
        eviction_scorer=<eviction run>/scorer.pt steps=1000      # fine-tune under the learned eviction policy

A run directory holds `config.json` (settings + git commit), `metrics.jsonl` and `checkpoints/` (gate weights,
optimizer, cache stream state; `latest.pt` resumes after preemption).
"""

import argparse
import dataclasses
import json
from datetime import datetime
from pathlib import Path

import torch
import yaml

from moe_offload.cache.allocation import capacity_name
from moe_offload.config import TrainConfig, load_train_config, runs_dir
from moe_offload.run import git_state
from moe_offload.train.data import SequenceDataset
from moe_offload.train.trainer import GateTrainer, load_base_model, load_gate_checkpoint, prepare_model


def parse_overrides(pairs: list[str]) -> dict:
    """`["lam=0.3", "capacity=32"]` -> `{"lam": 0.3, "capacity": 32}` (values parsed as YAML)."""
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="name in edgemoe/configs/ or a path")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    parser.add_argument("--resume", help="run directory to continue from its latest checkpoint")
    args = parser.parse_args()

    if args.resume:
        run_dir = Path(args.resume)
        cfg = TrainConfig(**json.loads((run_dir / "config.json").read_text())["config"])
    else:
        cfg = load_train_config(args.config, **parse_overrides(args.set))
        if isinstance(cfg.capacity, str):  # an allocation file: record it from any working directory
            cfg = dataclasses.replace(cfg, capacity=str(Path(cfg.capacity).resolve()))
        for key in ("eviction_scorer", "init_checkpoint"):  # files: record them from any working directory
            if getattr(cfg, key):
                cfg = dataclasses.replace(cfg, **{key: str(Path(getattr(cfg, key)).resolve())})
        if (cfg.eviction_scorer or cfg.init_checkpoint) and Path(cfg.output_dir).resolve() == Path(
                runs_dir("factored_lru", cfg.model)).resolve():
            cfg = dataclasses.replace(cfg, output_dir=runs_dir("factored_learned_evict", cfg.model))
        name = f"train_lam{cfg.lam}_{capacity_name(cfg.capacity)}"
        if cfg.eviction_scorer:
            name += "_learnedevict"
        if cfg.init_checkpoint:
            name += "_finetune"
        run_dir = Path(cfg.output_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        run_dir.mkdir(parents=True)
        with open(run_dir / "config.json", "w") as f:
            json.dump({"tag": "train_gate", "config": cfg.to_dict(), "git": git_state()}, f, indent=2)
    print(f"run directory: {run_dir}", flush=True)

    torch.manual_seed(cfg.seed)
    train = SequenceDataset(cfg.dataset, "train", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    print(f"{len(train)} train / {len(val)} val sequences", flush=True)

    model = load_base_model(cfg.model, cfg.device_map)
    runtime = prepare_model(model, cfg)
    capacities = runtime.residency.capacity.tolist()
    saved = json.loads((run_dir / "config.json").read_text())
    if "capacities" not in saved:
        saved["capacities"] = capacities  # what cfg.capacity resolved to (an allocation file could change later)
        (run_dir / "config.json").write_text(json.dumps(saved, indent=2))
    elif saved["capacities"] != capacities:
        raise ValueError(f"The run was trained with capacities {saved['capacities']}, {cfg.capacity!r} now gives "
                         f"{capacities}")
    trainer = GateTrainer(model, runtime, cfg, train, val, run_dir)
    latest = run_dir / "checkpoints" / "latest.pt"
    if args.resume and latest.exists():
        trainer.load_checkpoint(latest)  # restores the feature statistics too
        print(f"resumed at step {trainer.step}", flush=True)
    elif cfg.init_checkpoint:
        load_gate_checkpoint(runtime, cfg.init_checkpoint)  # its weights and feature statistics: no calibration
        print(f"gates initialized from {cfg.init_checkpoint}", flush=True)
    else:
        stats = trainer.calibrate_features()
        if stats is not None:
            with open(run_dir / "feature_stats.json", "w") as f:
                json.dump(stats, f, indent=2)
            print(f"gate feature statistics (mean over layers): {json.dumps(stats)}", flush=True)
    trainer.fit()


if __name__ == "__main__":
    main()
