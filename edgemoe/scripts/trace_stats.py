"""Expert diversity of routing traces: how concentrated the routing is (to catch a gate/cache feedback loop).

    python -u edgemoe/scripts/trace_stats.py data/traces/original data/traces/factored_lam0.5_cap32 ...

Per trace directory and split (val by default), over the answer (decode) tokens of every sequence, averaged over layers:
- distinct experts used per sequence and layer
- normalized entropy of the expert usage per sequence and layer (1 = all 256 used equally)
- distinct experts used over the whole split per layer, and the entropy of that usage
Prints a table and writes `<trace dir>/<split>_stats.json`.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from moe_offload.train.belady import load_traces


def entropy(counts: torch.Tensor) -> torch.Tensor:
    """Normalized entropy of `[..., E]` counts along the last dim."""
    p = counts.float() / counts.sum(-1, keepdim=True).clamp(min=1)
    return -(p * p.clamp(min=1e-12).log()).sum(-1) / math.log(counts.shape[-1])


def stats(directory: Path, num_experts: int, max_sequences: int | None) -> dict:
    sequences = load_traces(directory, max_sequences)
    num_layers = sequences[0][1].shape[0]
    total = torch.zeros(num_layers, num_experts, dtype=torch.long)
    distinct, ent = [], []
    for _, answer in sequences:
        if answer.shape[1] == 0:
            continue
        counts = torch.zeros(num_layers, num_experts, dtype=torch.long)
        counts.scatter_add_(1, answer.long().reshape(num_layers, -1), torch.ones_like(answer.long().reshape(num_layers, -1)))
        total += counts
        distinct.append((counts > 0).sum(-1).float())
        ent.append(entropy(counts))
    distinct, ent = torch.stack(distinct), torch.stack(ent)  # [sequences, L]
    return {
        "sequences": len(sequences),
        "distinct_per_sequence": float(distinct.mean()),
        "entropy_per_sequence": float(ent.mean()),
        "distinct_overall": float((total > 0).sum(-1).float().mean()),
        "entropy_overall": float(entropy(total).mean()),
        "distinct_per_sequence_per_layer": distinct.mean(0).tolist(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("traces", nargs="+", help="trace directories (record_traces.py)")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-sequences", type=int)
    parser.add_argument("--num-experts", type=int, default=256)
    args = parser.parse_args(argv)
    print(f"{'traces':48s}{'distinct/seq':>13s}{'entropy/seq':>12s}{'distinct all':>13s}{'entropy all':>12s}")
    for directory in args.traces:
        d = Path(directory)
        s = stats(d / args.split, args.num_experts, args.max_sequences)
        (d / f"{args.split}_stats.json").write_text(json.dumps(s, indent=2))
        print(f"{d.name:48s}{s['distinct_per_sequence']:13.1f}{s['entropy_per_sequence']:12.3f}"
              f"{s['distinct_overall']:13.1f}{s['entropy_overall']:12.3f}")


if __name__ == "__main__":
    main()
