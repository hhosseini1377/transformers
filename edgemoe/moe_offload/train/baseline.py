"""Training-free baseline: a fixed, layer-specific bonus for cached experts.

    logits = original_logits + lam * bias[layer] * residency

`bias` is measured once from the original routers on training data and then stays fixed. Nothing is trained; the
`linear` gate expresses this exactly, with `w_residency = lam * bias[layer] * I`.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch

from ..patch import OffloadRuntime


BIAS_STATISTICS = ("gap", "range")


def logit_stats(logits: torch.Tensor, top_k: int) -> dict:
    """Sufficient statistics of `[tokens, experts]` router logits: per-token gap sum, token count, global min/max.

    The gap is `l_1 - l_(k+1)`: the highest logit minus the highest one that the top-k leaves out.
    """
    top = logits.float().topk(top_k + 1, dim=-1).values
    return {
        "gap_sum": (top[:, 0] - top[:, top_k]).sum().item(),
        "count": logits.shape[0],
        "low": logits.min().item(),
        "high": logits.max().item(),
    }


@torch.no_grad()
def measure_logit_scale(model, runtime: OffloadRuntime, dataset, num_sequences: int) -> dict:
    """Per-layer scales of the original routers' logits over the answer tokens of the first `num_sequences`.

    Returns `{"gap": [L], "range": [L], "num_sequences": n}`: `gap` is the mean per-token `l_1 - l_(k+1)`, `range` the
    global max minus min over every token and expert. Runs in teacher mode, so the cache is neither read nor updated
    and the result does not depend on capacity or on the gates' current bonus.
    """
    model.eval()
    gates = runtime.gates
    totals = [{"gap_sum": 0.0, "count": 0, "low": float("inf"), "high": float("-inf")} for _ in gates]
    used = min(num_sequences, len(dataset))
    for index in range(used):
        input_ids, prompt_len = dataset[index]
        with runtime.teacher_mode(), runtime.recording() as record:
            model(input_ids=input_ids.to(model.device), use_cache=False, logits_to_keep=1)
        for layer, (gate, total) in enumerate(zip(gates, totals)):
            stats = logit_stats(record[layer]["logits"][prompt_len:], gate.top_k)
            total["gap_sum"] += stats["gap_sum"]
            total["count"] += stats["count"]
            total["low"] = min(total["low"], stats["low"])
            total["high"] = max(total["high"], stats["high"])
    return {
        "gap": [t["gap_sum"] / t["count"] for t in totals],
        "range": [t["high"] - t["low"] for t in totals],
        "num_sequences": used,
    }


def apply_bias(runtime: OffloadRuntime, bias: list[float], lam: float | Sequence[float]) -> None:
    """Set each layer's gate to add `lam * bias[layer]` to the logit of every cached expert.

    `lam` is one value for every layer, or one per layer (see `layer_lambdas`).
    """
    if len(bias) != len(runtime.gates):
        raise ValueError(f"Got {len(bias)} bias values for {len(runtime.gates)} gates")
    lams = [lam] * len(bias) if isinstance(lam, (int, float)) else list(lam)
    if len(lams) != len(bias):
        raise ValueError(f"Got {len(lams)} lambdas for {len(runtime.gates)} gates")
    for gate, value, layer_lam in zip(runtime.gates, bias, lams):
        gate.set_constant_bonus(layer_lam * value)


# --- per-layer lambdas from a per-layer sweep (scripts/sweep_bias_layers.py) -----------------------------------------


def layer_lambdas(rows: list[dict], target: float) -> tuple[list[float], list[int]]:
    """Each layer's lambda for a target cache miss rate, from per-layer sweep rows (`lam`, `counted_miss_per_layer`).

    Per layer, the miss rate is made non-increasing in lambda (a running minimum smooths out noise), then the target is
    found between the two grid points around it, interpolating log(miss rate) linearly in lambda. A layer already at or
    below the target at the smallest lambda gets that lambda; a layer above the target even at the largest lambda gets
    the largest and is returned in `flagged`.
    """
    rows = sorted(rows, key=lambda r: r["lam"])
    lams = [r["lam"] for r in rows]
    num_layers = len(rows[0]["counted_miss_per_layer"])
    chosen, flagged = [], []
    for layer in range(num_layers):
        rates, low = [], float("inf")
        for r in rows:
            low = min(low, r["counted_miss_per_layer"][layer])
            rates.append(low)
        if rates[0] <= target:
            chosen.append(lams[0])
            continue
        if rates[-1] > target:
            chosen.append(lams[-1])
            flagged.append(layer)
            continue
        for (lam_a, rate_a), (lam_b, rate_b) in zip(zip(lams, rates), zip(lams[1:], rates[1:])):
            if rate_a >= target >= rate_b:
                log_a, log_b = math.log(max(rate_a, 1e-6)), math.log(max(rate_b, 1e-6))
                t = 0.0 if log_a == log_b else (log_a - math.log(target)) / (log_a - log_b)
                chosen.append(lam_a + t * (lam_b - lam_a))
                break
    return chosen, flagged


def load_layer_sweep(path: str | Path) -> dict:
    """A per-layer sweep: its rows, capacity, statistic and the logit scales it used (from the same directory)."""
    path = Path(path)
    rows = [json.loads(line) for line in open(path) if line.strip()]
    config = json.loads((path.parent / "config.json").read_text())
    return {
        "rows": rows,
        "capacity": config["config"]["capacity"],
        "stat": config["args"]["stat"],
        "scales": json.loads((path.parent / "logit_scales.json").read_text()),
    }


def apply_layer_sweep(runtime: OffloadRuntime, sweep: dict, target: float) -> dict:
    """Set the per-layer lambdas reaching `target` miss rate. The runtime's capacity must be the sweep's."""
    capacities = set(runtime.residency.capacity.tolist())
    if capacities != {sweep["capacity"]}:
        measured = sweep["capacity"]
        raise ValueError(f"The sweep was measured at capacity {measured}, the runtime has {sorted(capacities)}")
    lams, flagged = layer_lambdas(sweep["rows"], target)
    apply_bias(runtime, sweep["scales"][sweep["stat"]], lams)
    return {"layer_lambdas": lams, "flagged_layers": flagged}
