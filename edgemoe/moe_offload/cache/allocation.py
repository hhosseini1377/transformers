"""Per-layer cache capacities: one number for every layer, or an allocation that differs by layer.

A capacity *spec* is what configs and command lines hold:
- an int: the same capacity in every layer (`64`);
- a list of ints: one capacity per layer;
- the path to an allocation file (JSON with a `"capacities"` list), as written by `scripts/allocate_capacity.py`.

`resolve_capacity` turns any spec into the per-layer list that `attach()`, `ExpertResidency` and `CacheReplay` use.
`optimal_allocation` picks the per-layer capacities that minimize the total misses for a fixed total number of slots
(the same GPU memory), given each layer's misses at each candidate capacity.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import torch


def load_allocation(path: str | Path) -> dict:
    """An allocation file: a JSON object with at least `"capacities"` (one int per layer)."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or "capacities" not in data:
        raise ValueError(f"{path} is not an allocation file (a JSON object with a 'capacities' list)")
    return data


def resolve_capacity(spec, num_layers: int | None = None) -> list[int] | int:
    """The per-layer capacities of `spec` (an int, a list of ints or an allocation file path).

    With `num_layers`, always a list of that length (checked). Without it, an int spec stays an int, since its length
    is unknown.
    """
    if isinstance(spec, bool):
        raise TypeError(f"Invalid capacity {spec!r}")
    if isinstance(spec, int):
        capacities = spec if num_layers is None else [spec] * num_layers
    elif isinstance(spec, (str, Path)):
        text = str(spec)
        capacities = int(text) if text.isdigit() else load_allocation(text)["capacities"]
        if isinstance(capacities, int) and num_layers is not None:
            capacities = [capacities] * num_layers
    elif isinstance(spec, Sequence) or isinstance(spec, torch.Tensor):
        capacities = [int(c) for c in spec]
    else:
        raise TypeError(f"Invalid capacity {spec!r}: an int, a list of ints or an allocation file")
    if isinstance(capacities, list):
        if not all(isinstance(c, int) and not isinstance(c, bool) for c in capacities):
            raise TypeError(f"Capacities must be ints, got {capacities!r}")
        if num_layers is not None and len(capacities) != num_layers:
            raise ValueError(f"Expected {num_layers} capacities, got {len(capacities)} from {spec!r}")
    return capacities


def capacity_arg(text: str) -> int | str:
    """argparse type for `--capacity`: an int, or the path to an allocation file."""
    if text.isdigit():
        return int(text)
    if not Path(text).exists():
        raise ValueError(f"{text!r} is neither an int nor an existing allocation file")
    load_allocation(text)
    return str(Path(text).resolve())  # recorded with the run: valid from any working directory


def capacity_name(spec) -> str:
    """Short name for run directories: `cap64` for a uniform capacity, `cap-<file stem>` for an allocation file,
    `capsum<total>` for an inline list."""
    if isinstance(spec, (str, Path)) and not str(spec).isdigit():
        return f"cap-{Path(spec).stem}"
    capacities = resolve_capacity(spec)
    if isinstance(capacities, int):
        return f"cap{capacities}"
    if len(set(capacities)) == 1:
        return f"cap{capacities[0]}"
    return f"capsum{sum(capacities)}"


def same_capacity(a, b) -> bool:
    """Whether two specs give the same per-layer capacities (an int equals a list holding only that int)."""
    a, b = resolve_capacity(a), resolve_capacity(b)
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, int):
        a, b = b, a
    if isinstance(b, int):
        return all(c == b for c in a)
    return a == b


def optimal_allocation(misses: torch.Tensor, grid: Sequence[int], total: int) -> list[int]:
    """Per-layer capacities from `grid` summing to exactly `total` that minimize the summed misses.

    `misses` `[num_capacities, num_layers]`: each layer's misses at each capacity of `grid` (layers are independent
    caches, so the total is the sum over layers). Exact, by dynamic programming over layers and slots used; the curves
    need not be convex.
    """
    grid = [int(c) for c in grid]
    misses = torch.as_tensor(misses, dtype=torch.float64)
    if misses.shape[0] != len(grid):
        raise ValueError(f"misses has {misses.shape[0]} rows, the grid {len(grid)} capacities")
    num_layers = misses.shape[1]
    inf = float("inf")
    # best[b]: fewest misses of the layers so far using exactly b slots
    best = torch.full((total + 1,), inf, dtype=torch.float64)
    best[0] = 0.0
    choices = []
    for layer in range(num_layers):
        new = torch.full_like(best, inf)
        choice = torch.full((total + 1,), -1, dtype=torch.long)
        for i, c in enumerate(grid):
            if c > total:
                continue
            candidate = torch.full_like(best, inf)
            candidate[c:] = best[: total + 1 - c] + misses[i, layer]
            better = candidate < new
            new = torch.where(better, candidate, new)
            choice = torch.where(better, torch.tensor(i), choice)
        best = new
        choices.append(choice)
    if best[total] == inf:
        raise ValueError(f"No allocation from the grid {grid} sums to {total} over {num_layers} layers")
    capacities, budget = [], total
    for layer in reversed(range(num_layers)):
        c = grid[int(choices[layer][budget])]
        capacities.append(c)
        budget -= c
    return capacities[::-1]
