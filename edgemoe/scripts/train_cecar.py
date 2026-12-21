"""Train CECAR's eviction scorer (moe_offload/train/cecar.py) on the original routers' traces.

    python -u edgemoe/scripts/train_cecar.py --traces data/deepseek_v2_lite_chat/traces/original --num-experts 64 \\
        --out outputs/runs/deepseek_v2_lite_chat/cecar/scorer

The authors train on 512 TriviaQA sequences of 512 tokens; this uses the first 512 training traces of our dataset, so the
scorer is in-distribution for our validation sequences. One scorer serves every capacity. Writes scorer.pt and config.json.
"""

import argparse
import json
import time
from pathlib import Path

from moe_offload.run import git_state
from moe_offload.train.belady import load_traces
from moe_offload.train.cecar import VARIANTS, save_cecar, train_cecar


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", required=True, help="trace directory of the original routers (record_traces.py)")
    parser.add_argument("--num-experts", type=int, required=True)
    parser.add_argument("--sequences", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--variant", default="hybrid", choices=sorted(VARIANTS), help="see moe_offload/train/cecar.py")
    parser.add_argument("--split", default="train", help="trace split")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "git": git_state()}, indent=2))
    t0 = time.time()
    sequences = load_traces(Path(args.traces) / args.split, args.sequences)
    scorer = train_cecar(sequences, args.num_experts, args.device, epochs=args.epochs, seed=args.seed,
                         variant=args.variant,
                         log=lambda s: print(s, flush=True))
    save_cecar(scorer, out / "scorer.pt", args=vars(args))
    print(f"saved {out / 'scorer.pt'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
