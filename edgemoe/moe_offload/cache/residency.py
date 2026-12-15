"""Expert residency: which experts of each MoE layer are cached on the GPU.

This module only does bookkeeping. It never moves weights: the simulated backend uses it as is, and the real
offloading backend reads `AccessResult.admitted` / `AccessResult.evicted` to issue the copies.

All state lives in `[num_layers, num_experts]` tensors, and `access()` avoids GPU->CPU syncs so it can sit on the
decode path. Semantics of one `access()` call, i.e. one forward pass through one MoE layer:

1. the experts needed by this call are compared against the residency *before* the call -> hits / misses
2. the needed experts become resident (if more are needed than fit, the already-resident ones are kept, then the
   most-used ones, and the rest bypass the cache)
3. the remaining capacity is filled with the previously resident experts the eviction policy ranks highest
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch


PREFILL, DECODE = 0, 1
_PHASES = {"prefill": PREFILL, "decode": DECODE}
_INT64_MIN = torch.iinfo(torch.int64).min


@dataclass
class AccessResult:
    """Per-expert masks (`[num_experts]`, bool) describing one `access()` call."""

    needed: torch.Tensor  # selected by at least one token
    hits: torch.Tensor  # needed and resident before the call
    misses: torch.Tensor  # needed and not resident before the call
    admitted: torch.Tensor  # misses that became resident (must be copied to the GPU)
    evicted: torch.Tensor  # resident before, not after (their slots get reused)
    bypassed: torch.Tensor  # needed but not cached because they did not fit (prefill overflow)


class EvictionPolicy:
    """Ranks experts for keeping: a higher key means more worth keeping. Ties are broken by lower expert index."""

    name: str

    def keys(self, state: "ExpertResidency", layer: int) -> torch.Tensor:
        raise NotImplementedError


class LRUPolicy(EvictionPolicy):
    name = "lru"

    def keys(self, state, layer):
        return state.last_used[layer]


class LFUPolicy(EvictionPolicy):
    """Least frequently used, ties broken by recency."""

    name = "lfu"

    def keys(self, state, layer):
        # use_count dominates; last_used <= tick < tick + 1 only breaks ties
        return state.use_count[layer] * (state.tick[layer] + 1) + state.last_used[layer]


POLICIES = {cls.name: cls for cls in (LRUPolicy, LFUPolicy)}


def _rank(keys: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Rank of every entry when candidates are sorted by descending key (non-candidates rank last)."""
    keys = torch.where(candidates, keys, _INT64_MIN)
    order = torch.argsort(keys, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.numel(), device=order.device)
    return rank


class ExpertResidency:
    """Tracks which experts are resident on the GPU, per layer, under a fixed per-layer capacity.

    Args:
        num_layers: number of MoE layers.
        num_experts: routed experts per layer.
        capacity: experts that fit on the GPU, one int for all layers or one per layer.
        policy: eviction policy name (`"lru"`, `"lfu"`) or an `EvictionPolicy` instance.
        device: where the state lives; use the model's device for decode-time use.
    """

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        capacity: int | Sequence[int],
        policy: str | EvictionPolicy = "lru",
        device: torch.device | str = "cpu",
    ):
        if isinstance(capacity, int):
            capacity = [capacity] * num_layers
        if len(capacity) != num_layers:
            raise ValueError(f"Expected {num_layers} capacities, got {len(capacity)}")
        if any(c < 0 for c in capacity):
            raise ValueError("Capacities must be non-negative")

        self.num_layers = num_layers
        self.num_experts = num_experts
        self.device = torch.device(device)
        self.policy = POLICIES[policy]() if isinstance(policy, str) else policy
        self.capacity = torch.tensor([min(c, num_experts) for c in capacity], dtype=torch.long, device=self.device)

        shape = (num_layers, num_experts)
        self.resident = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.last_used = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.use_count = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.tick = torch.zeros(num_layers, dtype=torch.long, device=self.device)
        # [phase, layer], counted in distinct experts per access() call
        self.hits = torch.zeros(2, num_layers, dtype=torch.long, device=self.device)
        self.misses = torch.zeros(2, num_layers, dtype=torch.long, device=self.device)
        self.bypasses = torch.zeros(2, num_layers, dtype=torch.long, device=self.device)

    def residency(self, layer: int) -> torch.Tensor:
        """Current `[num_experts]` bool residency of `layer`, i.e. the vector the cache-aware gate reads."""
        return self.resident[layer]

    @torch.no_grad()
    def access(self, layer: int, top_k_index: torch.Tensor, phase: str | None = None) -> AccessResult:
        """Record that `layer` routed tokens to `top_k_index` (`[num_tokens, top_k]`) and update residency.

        Indices equal to `num_experts` are treated as the "no expert" sentinel and ignored. `phase` defaults to
        `"decode"` for a single token and `"prefill"` otherwise.
        """
        num_experts = self.num_experts
        top_k_index = top_k_index.to(self.device)
        num_tokens = top_k_index.shape[0] if top_k_index.dim() > 1 else 1
        p = _PHASES[phase] if phase is not None else (DECODE if num_tokens == 1 else PREFILL)

        # per-expert token counts; the sentinel lands in the extra bucket, scatter_add avoids bincount's sync
        flat = top_k_index.reshape(-1).clamp(0, num_experts)
        counts = torch.zeros(num_experts + 1, dtype=torch.long, device=self.device)
        counts.scatter_add_(0, flat, torch.ones_like(flat))
        counts = counts[:num_experts]
        needed = counts > 0

        # clone: self.resident[layer] is overwritten below, and `evicted` needs the old state
        resident = self.resident[layer].clone()
        hits = needed & resident
        misses = needed & ~resident
        self.hits[p, layer] += hits.sum()
        self.misses[p, layer] += misses.sum()

        self.tick[layer] += 1
        self.last_used[layer] = torch.where(needed, self.tick[layer], self.last_used[layer])
        self.use_count[layer] += counts

        capacity = self.capacity[layer]
        # needed experts are kept first; on overflow, already-resident ones win (they cost no copy), then the ones
        # serving the most tokens. This keeps every bypassed expert a miss.
        keep_key = counts + resident.long() * (flat.numel() + 1)
        keep_needed = needed & (_rank(keep_key, needed) < capacity)
        # the remaining slots go to previously resident experts, best policy key first
        others = resident & ~keep_needed
        slots_left = capacity - keep_needed.sum()
        keep_others = others & (_rank(self.policy.keys(self, layer), others) < slots_left)

        new_resident = keep_needed | keep_others
        bypassed = needed & ~keep_needed
        self.bypasses[p, layer] += bypassed.sum()
        self.resident[layer] = new_resident

        return AccessResult(
            needed=needed,
            hits=hits,
            misses=misses,
            admitted=misses & keep_needed,
            evicted=resident & ~new_resident,
            bypassed=bypassed,
        )

    def reset(self, initial: torch.Tensor | None = None) -> None:
        """Clear all state and statistics. `initial` (`[num_layers, num_experts]` bool) warm-starts the cache."""
        for t in (self.resident, self.last_used, self.use_count, self.tick, self.hits, self.misses, self.bypasses):
            t.zero_()
        if initial is not None:
            initial = initial.to(device=self.device, dtype=torch.bool)
            if initial.shape != self.resident.shape:
                raise ValueError(f"Expected shape {tuple(self.resident.shape)}, got {tuple(initial.shape)}")
            if (initial.sum(dim=-1) > self.capacity).any():
                raise ValueError("Initial residency exceeds the capacity of at least one layer")
            self.resident.copy_(initial)

    def reset_stats(self) -> None:
        """Clear hit/miss/bypass counters only, e.g. after a warm-up run."""
        for t in (self.hits, self.misses, self.bypasses):
            t.zero_()

    def top_c_mask(self, scores: torch.Tensor) -> torch.Tensor:
        """`[num_layers, num_experts]` mask of the `capacity[l]` highest-scoring experts per layer.

        Use with `reset(initial=...)` to warm-start from expert usage frequencies, e.g. from router traces.
        """
        scores = scores.to(self.device)
        rank = torch.argsort(torch.argsort(scores, dim=-1, descending=True, stable=True), dim=-1)
        return rank < self.capacity[:, None]

    def stats(self) -> dict:
        """Hit/miss statistics per phase, as Python numbers (this syncs)."""
        out = {}
        for name, p in _PHASES.items():
            hits, misses = self.hits[p].cpu(), self.misses[p].cpu()
            accesses = hits + misses
            per_layer = (misses.double() / accesses.clamp(min=1)).tolist()
            out[name] = {
                "hits": int(hits.sum()),
                "misses": int(misses.sum()),
                "bypasses": int(self.bypasses[p].sum()),
                "miss_rate": float(misses.sum() / max(int(accesses.sum()), 1)),
                "miss_rate_per_layer": per_layer,
            }
        return out
