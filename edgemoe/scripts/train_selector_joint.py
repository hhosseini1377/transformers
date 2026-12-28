"""Train the factored gate, the eviction scorer and the τ selector together (moe_offload/train/selector_joint.py).

    # experiment B: factored gate + scorer + selector
    python -u edgemoe/scripts/train_selector_joint.py --config deepseek_train_gate \
        --set gate_type=factored miss_loss=top_m lam=0.5 capacity=32
    # no selector: gate + scorer trained with a fixed tau (gate_bonus=stand_in: the candidate-aware gate)
    python -u edgemoe/scripts/train_selector_joint.py --config deepseek_train_gate \
        --set gate_type=factored gate_bonus=stand_in miss_loss=top_m lam=0.1 capacity=32 fixed_tau=3
    # the same with a weight threshold instead of a rank: fixed_theta=0.05 in place of fixed_tau=3
    # experiment A: original gate (frozen) + scorer + selector
    python -u edgemoe/scripts/train_selector_joint.py --config deepseek_train_gate \
        --set gate_type=factored miss_loss=top_m lam=0.5 capacity=32 selector_train_gate=false
    python -u edgemoe/scripts/train_selector_joint.py --resume <run dir>

Runs go to outputs/runs/[<model tag>/]selector_joint/<time>_sel_<gate|orig>_lam<l>_cap<C>/: config.json, metrics.jsonl,
checkpoints/ (gates + scorer + selector; latest_scorer.pt and latest_selector.pt are plain files), and at the end
scorer.pt and selector.pt.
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
from moe_offload.train.selector_joint import SelectorConfig, SelectorTrainer, load_selector_config
from moe_offload.train.trainer import load_base_model, load_gate_checkpoint, prepare_model


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="name in edgemoe/configs/ or a path")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    parser.add_argument("--resume", help="run directory to continue from its latest checkpoint")
    args = parser.parse_args(argv)

    if args.resume:
        run_dir = Path(args.resume)
        cfg = SelectorConfig(**json.loads((run_dir / "config.json").read_text())["config"])
    else:
        cfg = load_selector_config(args.config, **parse_overrides(args.set))
        if Path(cfg.output_dir).resolve() == Path(runs_dir("factored_lru", cfg.model)).resolve():
            cfg = dataclasses.replace(cfg, output_dir=runs_dir("selector_joint", cfg.model))
        which = "gate" if cfg.selector_train_gate else "orig"
        name = f"sel_{which}_lam{cfg.lam}_{capacity_name(cfg.capacity)}"
        if cfg.fixed_tau:
            name = f"tau{cfg.fixed_tau}_{cfg.gate_bonus}_lam{cfg.lam}_{capacity_name(cfg.capacity)}"
        if cfg.fixed_theta:
            name = f"theta{cfg.fixed_theta}_{cfg.gate_bonus}_lam{cfg.lam}_{capacity_name(cfg.capacity)}"
        run_dir = Path(cfg.output_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        run_dir.mkdir(parents=True)
        with open(run_dir / "config.json", "w") as f:
            json.dump({"tag": "train_selector_joint", "config": cfg.to_dict(), "git": git_state()}, f, indent=2)
    print(f"run directory: {run_dir}", flush=True)

    torch.manual_seed(cfg.seed)
    train = SequenceDataset(cfg.dataset, "train", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    print(f"{len(train)} train / {len(val)} val sequences", flush=True)

    model = load_base_model(cfg.model, cfg.device_map)
    runtime = prepare_model(model, cfg)
    trainer = SelectorTrainer(model, runtime, cfg, train, val, run_dir)
    latest = run_dir / "checkpoints" / "latest.pt"
    if args.resume and latest.exists():
        trainer.load_checkpoint(latest)
        print(f"resumed at step {trainer.step} (scorer {'active' if trainer.scorer_active else 'warming up'}, "
              f"selector {'on' if trainer.selector_active else 'off'})", flush=True)
    elif cfg.init_checkpoint:  # trained gates, with their own feature statistics
        load_gate_checkpoint(runtime, cfg.init_checkpoint)
        print(f"gates from {cfg.init_checkpoint}", flush=True)
    else:
        stats = trainer.calibrate_features()
        if stats is not None:
            with open(run_dir / "feature_stats.json", "w") as f:
                json.dump(stats, f, indent=2)
    trainer.fit()


if __name__ == "__main__":
    main()
