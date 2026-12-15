"""Build the training data: prompts + greedy answers of the original model, as token ids.

    python -u edgemoe/scripts/build_dataset.py --num-train 4000 --num-val 200
    python -u edgemoe/scripts/build_dataset.py --out data/gsm8k_v1 --source openai/gsm8k --subset main \
        --field question --train-split train --val-split test

Resumable: re-running appends only the missing sequences. Datasets from the Hugging Face Hub are downloaded on first
use; if compute nodes have no internet, run `load_dataset(...)` once on a login node to fill the cache.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from moe_offload.config import REPO_ROOT
from moe_offload.run import git_state
from moe_offload.train.data import build_split, load_prompts
from moe_offload.models import load_processor
from moe_offload.train.trainer import load_base_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(REPO_ROOT / "models_files" / "Qwen3.6-35B-A3B"))
    parser.add_argument("--out", default=str(REPO_ROOT / "data" / "chat_v1"))
    parser.add_argument("--source", default="HuggingFaceH4/ultrachat_200k", help="HF dataset name or a .jsonl file")
    parser.add_argument("--subset", help="dataset configuration, for datasets with several (e.g. main for openai/gsm8k)")
    parser.add_argument("--field", default="prompt", help="column holding the prompt (or a conversation)")
    parser.add_argument("--train-split", default="train_sft")
    parser.add_argument("--val-split", default="test_sft")
    parser.add_argument("--num-train", type=int, default=4000)
    parser.add_argument("--num-val", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {**vars(args), "git": git_state(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    train_prompts = load_prompts(args.source, args.train_split, args.field, args.num_train, args.seed, args.subset)
    val_prompts = load_prompts(args.source, args.val_split, args.field, args.num_val, args.seed, args.subset)
    print(f"{len(train_prompts)} train and {len(val_prompts)} val prompts from {args.source}", flush=True)

    processor = load_processor(args.model)
    model = load_base_model(args.model, args.device_map).eval()
    torch.manual_seed(args.seed)
    for name, prompts in (("val", val_prompts), ("train", train_prompts)):
        path = out / f"{name}.jsonl"
        build_split(model, processor, prompts, path, args.max_new_tokens, args.batch_size, args.enable_thinking)


if __name__ == "__main__":
    main()
