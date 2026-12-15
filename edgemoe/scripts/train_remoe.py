"""Train the ReMoE baseline: the original routers fine-tuned for expert reuse (moe_offload/train/remoe.py).

    python -u edgemoe/scripts/train_remoe.py                                    # the paper's defaults
    python -u edgemoe/scripts/train_remoe.py --set remoe_lambda_reuse=0.5
    python -u edgemoe/scripts/train_remoe.py --resume outputs/runs/<run dir>

A run directory (outputs/runs/remoe/<time>_remoe_reuse<r>_kl<k>/) holds `config.json`, `metrics.jsonl` (step 0 is the
original routers) and `checkpoints/` with the new router weights. Benchmark them as plain routers with
`bench_offload.py --router-weights <run>/checkpoints/latest.pt`.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from train_gate import parse_overrides

from moe_offload.run import git_state
from moe_offload.train.data import SequenceDataset
from moe_offload.train.remoe import ReMoEConfig, ReMoETrainer, load_remoe_config, prepare_remoe_model
from moe_offload.train.trainer import load_base_model


def run_name(cfg: ReMoEConfig) -> str:
    name = f"remoe_reuse{cfg.remoe_lambda_reuse}_kl{cfg.remoe_lambda_kl}"
    if cfg.remoe_lm_loss != "ce":
        name += f"_{cfg.remoe_lm_loss}"
    if cfg.remoe_positions != "all":
        name += f"_{cfg.remoe_positions}"
    return name


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="remoe", help="name in edgemoe/configs/ or a path")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override settings")
    parser.add_argument("--resume", help="run directory to continue from its latest checkpoint")
    args = parser.parse_args(argv)

    if args.resume:
        run_dir = Path(args.resume)
        cfg = ReMoEConfig(**json.loads((run_dir / "config.json").read_text())["config"])
    else:
        cfg = load_remoe_config(args.config, **parse_overrides(args.set))
        run_dir = Path(cfg.output_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{run_name(cfg)}"
        run_dir.mkdir(parents=True)
        with open(run_dir / "config.json", "w") as f:
            json.dump({"tag": "train_remoe", "config": cfg.to_dict(), "git": git_state()}, f, indent=2)
    print(f"run directory: {run_dir}", flush=True)

    torch.manual_seed(cfg.seed)
    train = SequenceDataset(cfg.dataset, "train", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    val = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    print(f"{len(train)} train / {len(val)} val sequences", flush=True)

    model = load_base_model(cfg.model, cfg.device_map)
    runtime = prepare_remoe_model(model, cfg)
    trainer = ReMoETrainer(model, runtime, cfg, train, val, run_dir)
    latest = run_dir / "checkpoints" / "latest.pt"
    if args.resume and latest.exists():
        trainer.load_checkpoint(latest)
        print(f"resumed at step {trainer.step}", flush=True)
    trainer.fit()


if __name__ == "__main__":
    main()
