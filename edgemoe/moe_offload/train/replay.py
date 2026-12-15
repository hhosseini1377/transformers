"""Cache replay: the cache state each token would see during decoding, computed from a routing trace.

The router's choices for a fixed sequence can be read from one parallel forward pass (the model is causal), and a
cache policy only needs those choices in token order. Replaying them gives, for every token and layer, the residency
just before that token: the per-token masks the gates train on.

The eviction rules are those of `ExpertResidency.access` (tested to match exactly), applied to all layers at once:
one step per token instead of one call per token and layer. The prompt is one prefill-style access, like at
inference; the answer is replayed token by token.
"""

from dataclasses import dataclass

import torch

from ..cache.residency import ExpertResidency


_INT64_MIN = torch.iinfo(torch.int64).min


class CacheState:
    """Cache state of every layer: `[..., num_layers, num_experts]` tensors (the leading dims are free)."""

    def __init__(self, resident, last_used, use_count, tick):
        self.resident = resident
        self.last_used = last_used
        self.use_count = use_count
        self.tick = tick

    @classmethod
    def empty(cls, num_layers: int, num_experts: int, device="cpu") -> "CacheState":
        shape = (num_layers, num_experts)
        return cls(
            torch.zeros(shape, dtype=torch.bool, device=device),
            torch.zeros(shape, dtype=torch.long, device=device),
            torch.zeros(shape, dtype=torch.long, device=device),
            torch.zeros(num_layers, dtype=torch.long, device=device),
        )

    def clone(self) -> "CacheState":
        return CacheState(self.resident.clone(), self.last_used.clone(), self.use_count.clone(), self.tick.clone())

    def to(self, device) -> "CacheState":
        return CacheState(*(t.to(device) for t in (self.resident, self.last_used, self.use_count, self.tick)))


def _rank(keys: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Rank along the last dim when candidates are sorted by descending key (non-candidates rank last)."""
    keys = torch.where(candidates, keys, _INT64_MIN)
    order = torch.argsort(keys, dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
    return rank


def expert_counts(top_k_index: torch.Tensor, num_experts: int) -> torch.Tensor:
    """`[..., tokens, top_k]` expert ids -> `[..., num_experts]` number of (token, slot) pairs per expert."""
    flat = top_k_index.reshape(*top_k_index.shape[:-2], -1).clamp(0, num_experts)
    counts = torch.zeros(*flat.shape[:-1], num_experts + 1, dtype=torch.long, device=flat.device)
    counts.scatter_add_(-1, flat, torch.ones_like(flat))
    return counts[..., :num_experts]


def access(state: CacheState, counts: torch.Tensor, capacity: torch.Tensor, policy: str) -> torch.Tensor:
    """One cache access per layer, in place. `counts`: `[..., L, E]` pairs per expert. Returns the miss mask.

    Same rules as `ExpertResidency.access`: needed experts are kept first (already-resident ones, then the most-used),
    the remaining slots go to previously resident experts by policy key, the rest is evicted.
    """
    needed = counts > 0
    resident = state.resident
    misses = needed & ~resident

    state.tick += 1
    state.last_used = torch.where(needed, state.tick[..., None], state.last_used)
    state.use_count += counts

    # any multiplier above the largest count ranks resident experts first
    keep_key = counts + resident.long() * (counts.sum(-1, keepdim=True) + 1)
    keep_needed = needed & (_rank(keep_key, needed) < capacity[..., None])
    others = resident & ~keep_needed
    slots_left = capacity - keep_needed.sum(-1)
    if policy == "lru":
        keys = state.last_used
    elif policy == "lfu":
        keys = state.use_count * (state.tick[..., None] + 1) + state.last_used
    else:
        raise ValueError(f"Unknown policy {policy!r}")
    keep_others = others & (_rank(keys, others) < slots_left[..., None])

    state.resident = keep_needed | keep_others
    return misses


@dataclass
class ReplayResult:
    masks: torch.Tensor  # [L, prompt + answer, E] bool: residency each token's gate sees
    answer_misses: torch.Tensor  # [L, answer] distinct missed experts per answer token
    prompt_misses: torch.Tensor  # [L] distinct missed experts of the prompt's prefill access
    final: CacheState  # state after the sequence (carry it to the next sequence)


class CacheReplay:
    """Replays sequences through a simulated cache, carrying the cache from one sequence to the next.

    Args:
        num_layers, num_experts: model shape.
        capacity: experts cached per layer (one int or one per layer).
        policy: `"lru"` or `"lfu"`.
        carry: keep the cache between sequences (like a server); otherwise every sequence starts empty.
    """

    def __init__(self, num_layers, num_experts, capacity, policy="lru", carry=True, device="cpu"):
        if isinstance(capacity, int):
            capacity = [capacity] * num_layers
        self.num_layers, self.num_experts = num_layers, num_experts
        self.capacity = torch.tensor([min(c, num_experts) for c in capacity], dtype=torch.long, device=device)
        self.policy = policy
        self.carry = carry
        self.device = torch.device(device)
        self.state = CacheState.empty(num_layers, num_experts, self.device)

    def start_state(self) -> CacheState:
        """The cache the next sequence starts from."""
        if self.carry:
            return self.state.clone()
        return CacheState.empty(self.num_layers, self.num_experts, self.device)

    def replay(self, prompt_topk: torch.Tensor, answer_topk: torch.Tensor, start: CacheState) -> ReplayResult:
        """Replay one sequence from `start` (not modified). `*_topk`: `[L, tokens, top_k]` expert ids."""
        prompt_topk, answer_topk = prompt_topk.to(self.device), answer_topk.to(self.device)
        state = start.clone()
        num_prompt, num_answer = prompt_topk.shape[1], answer_topk.shape[1]

        masks = torch.empty(
            self.num_layers, num_prompt + num_answer, self.num_experts, dtype=torch.bool, device=self.device
        )
        # prefill: all prompt tokens see the starting cache, then one access with all their experts
        masks[:, :num_prompt] = state.resident[:, None]
        if num_prompt:
            prompt_misses = access(state, expert_counts(prompt_topk, self.num_experts), self.capacity, self.policy)
            prompt_misses = prompt_misses.sum(-1)
        else:
            prompt_misses = torch.zeros(self.num_layers, dtype=torch.long, device=self.device)

        # decode: token by token, all layers at once
        answer_counts = expert_counts(answer_topk[:, :, None, :], self.num_experts)  # [L, A, E]
        answer_misses = torch.empty(self.num_layers, num_answer, dtype=torch.long, device=self.device)
        for t in range(num_answer):
            masks[:, num_prompt + t] = state.resident
            answer_misses[:, t] = access(state, answer_counts[:, t], self.capacity, self.policy).sum(-1)
        return ReplayResult(masks, answer_misses, prompt_misses, state)

    def commit(self, result: ReplayResult) -> None:
        """Make `result.final` the cache the next sequence starts from (when carrying)."""
        if self.carry:
            self.state = result.final.clone()

    def reset(self) -> None:
        self.state = CacheState.empty(self.num_layers, self.num_experts, self.device)


@torch.no_grad()
def replayed_masks(model, runtime, input_ids: torch.Tensor, prompt_len: int, replay: CacheReplay, iterations: int = 1):
    """Per-token masks `[L, T, E]` from the current gates' routing, replayed from the stream's state.

    Each iteration routes the sequence under the current masks (first guess: every token sees the starting cache) and
    replays those choices through the cache. Returns `(masks, ReplayResult)`; the stream's state is not changed.
    """
    start = replay.start_state()
    device = runtime.residency.device
    masks = start.resident[:, None, :].expand(-1, input_ids.shape[1], -1).to(device)
    for _ in range(iterations):
        with runtime.mask_mode(masks), runtime.recording() as record:
            model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        topk = torch.stack([record[layer]["indices"].cpu() for layer in range(len(runtime.gates))])  # [L, T, k]
        if getattr(replay, "needs_probs", False):  # the learned eviction policy (eviction_replay.LearnedReplay)
            from .eviction_replay import router_probs

            # layers may sit on different GPUs (device_map="auto"): gather them on the replay's device
            logits = torch.stack([record[layer]["logits"].detach().to(replay.device)
                                  for layer in range(len(runtime.gates))])
            result = replay.replay(topk[:, :prompt_len], topk[:, prompt_len:], start, probs=router_probs(logits))
        else:
            result = replay.replay(topk[:, :prompt_len], topk[:, prompt_len:], start)
        masks = result.masks.to(device)
    return masks, result


def reference_replay(sequences, num_experts, capacity, policy="lru") -> list[torch.Tensor]:
    """Masks from `ExpertResidency`, one layer and token at a time, carrying the cache across `sequences`
    (a list of `(prompt_topk, answer_topk)`). Slow; for tests."""
    num_layers = sequences[0][1].shape[0]
    residency = ExpertResidency(num_layers, num_experts, capacity, policy=policy)
    all_masks = []
    for prompt_topk, answer_topk in sequences:
        num_prompt, num_answer = prompt_topk.shape[1], answer_topk.shape[1]
        masks = torch.empty(num_layers, num_prompt + num_answer, num_experts, dtype=torch.bool)
        for layer in range(num_layers):
            masks[layer, :num_prompt] = residency.residency(layer)
            if num_prompt:
                residency.access(layer, prompt_topk[layer], phase="prefill")
            for t in range(num_answer):
                masks[layer, num_prompt + t] = residency.residency(layer)
                residency.access(layer, answer_topk[layer, t : t + 1], phase="decode")
        all_masks.append(masks)
    return all_masks
