"""Offline comparison of cache policies on routing traces, including Belady's optimal policy (MIN).

Belady evicts the cached expert whose next use is furthest ahead (never used again counts as furthest). With the
whole request sequence known it gives the fewest misses: the lower bound for any eviction policy, learned or not.
A capacity is one int for every layer or a list with one per layer (an allocation).

The cache model is `CacheReplay`'s: every layer is its own cache; the prompt is one prefill access and the answer is
replayed token by token; the cache carries over from one sequence to the next; the experts a step needs are kept
first (on prefill overflow the rest are bypassed), and the remaining slots go to previously cached experts by the
policy. LRU and LFU call `replay.access` itself, so they reproduce `CacheReplay` exactly. Belady differs only in how
it ranks: by next use instead of last use. All capacities are simulated together (a leading dimension).

Traces come from `scripts/record_traces.py`; with original routers they are exact for any cache, since routing does
not depend on what is cached.
"""

from pathlib import Path

import torch

from ..cache.allocation import capacity_name
from .replay import CacheState, _rank, access, expert_counts


POLICIES = ("lru", "lfu", "belady")
NEVER = torch.iinfo(torch.int32).max  # next use of an expert that is not requested again


def load_traces(directory: str | Path, max_sequences: int | None = None) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """`(prompt_topk [L, P, k], answer_topk [L, A, k])` uint8 expert ids per sequence, in recording order."""
    sequences = []
    for path in sorted(Path(directory).glob("shard_*.pt")):
        shard = torch.load(path, map_location="cpu", weights_only=False)
        for topk, prompt_len in zip(shard["topk"], shard["prompt_len"]):
            sequences.append((topk[:, :prompt_len], topk[:, prompt_len:]))
            if max_sequences is not None and len(sequences) >= max_sequences:
                return sequences
    if not sequences:
        raise FileNotFoundError(f"No trace shards in {directory}")
    return sequences


def _num_steps(prompt: torch.Tensor, answer: torch.Tensor) -> int:
    return int(prompt.shape[1] > 0) + answer.shape[1]


def next_uses(sequences, num_experts: int):
    """When each request's expert is next requested by the same layer, numbering cache accesses over the whole stream
    (a prompt is one access, each answer token one); `NEVER` if it is not.

    Returns `(per_sequence, first)`: per sequence `(prompt [L, P * k] or None, answer [L, A, k])` int32, aligned with
    the flattened prompt ids and the answer ids; and `first` `[L, E]`, each expert's first request.
    """
    num_layers = sequences[0][1].shape[0]
    starts, step = [], 0
    for prompt, answer in sequences:
        starts.append(step)
        step += _num_steps(prompt, answer)

    last = torch.full((num_layers, num_experts), NEVER, dtype=torch.long)
    out = [None] * len(sequences)
    for i in reversed(range(len(sequences))):
        prompt, answer = sequences[i]
        first_answer_step = starts[i] + int(prompt.shape[1] > 0)
        answer = answer.long()
        answer_next = torch.empty(answer.shape, dtype=torch.int32)
        for t in reversed(range(answer.shape[1])):
            ids = answer[:, t]
            answer_next[:, t] = last.gather(1, ids)
            last.scatter_(1, ids, first_answer_step + t)
        prompt_next = None
        if prompt.shape[1]:
            ids = prompt.reshape(num_layers, -1).long()
            prompt_next = last.gather(1, ids).to(torch.int32)
            last.scatter_(1, ids, starts[i])
        out[i] = (prompt_next, answer_next)
    return out, last


def belady_access(state: CacheState, counts, capacity, next_use, ids, ids_next) -> torch.Tensor:
    """One Belady access per layer, in place; like `replay.access`, but ranking by next use (soonest kept).

    `next_use` `[L, E]` (shared by all capacities) is first moved past this step for the requested `ids` `[L, n]`,
    using `ids_next`. Returns the miss mask.
    """
    needed = counts > 0
    misses = needed & ~state.resident
    next_use.scatter_(1, ids, ids_next.long())
    keys = -next_use
    keep_needed = needed & (_rank(keys.expand_as(needed), needed) < capacity[..., None])
    others = state.resident & ~keep_needed
    slots_left = capacity - keep_needed.sum(-1)
    keep_others = others & (_rank(keys.expand_as(others), others) < slots_left[..., None])
    state.resident = keep_needed | keep_others
    state.tick += 1
    return misses


def capacity_matrix(capacities, num_layers: int, num_experts: int) -> torch.Tensor:
    """`[C, L]` per-layer capacities from a list of capacities, each an int (every layer) or a per-layer list."""
    rows = []
    for c in capacities:
        row = [c] * num_layers if isinstance(c, int) else [int(x) for x in c]
        if len(row) != num_layers:
            raise ValueError(f"Expected {num_layers} per-layer capacities, got {len(row)}")
        rows.append([min(x, num_experts) for x in row])
    return torch.tensor(rows, dtype=torch.long)


def simulate(sequences, capacities: list, policy: str, num_experts: int, uses=None, device="cpu") -> dict:
    """Replay the traces through one cache per capacity (carried across sequences) and count misses.

    `capacities`: each an int (every layer) or a per-layer list. `uses`: `next_uses(sequences, num_experts)`, needed
    for Belady (computed if missing). `device`: where the caches live (a GPU is much faster with many capacities).
    Returns per capacity `[C, L]` decode and prefill misses (on CPU), plus the token counts to turn them into rates.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy!r}")
    num_layers, top_k = sequences[0][1].shape[0], sequences[0][1].shape[2]
    num_caps = len(capacities)
    capacity = capacity_matrix(capacities, num_layers, num_experts).to(device)
    state = CacheState(
        torch.zeros(num_caps, num_layers, num_experts, dtype=torch.bool, device=device),
        torch.zeros(num_caps, num_layers, num_experts, dtype=torch.long, device=device),
        torch.zeros(num_caps, num_layers, num_experts, dtype=torch.long, device=device),
        torch.zeros(num_caps, num_layers, dtype=torch.long, device=device),
    )
    if policy == "belady":
        per_sequence, first = uses if uses is not None else next_uses(sequences, num_experts)
        next_use = first.clone().to(device)

    decode_misses = torch.zeros(num_caps, num_layers, dtype=torch.long, device=device)
    prefill_misses = torch.zeros(num_caps, num_layers, dtype=torch.long, device=device)
    decode_tokens = prompts = 0
    for i, (prompt, answer) in enumerate(sequences):
        prompt = prompt.to(device)
        if prompt.shape[1]:
            prompts += 1
            counts = expert_counts(prompt.long(), num_experts).expand(num_caps, -1, -1)
            if policy == "belady":
                ids = prompt.reshape(num_layers, -1).long()
                misses = belady_access(state, counts, capacity, next_use, ids, per_sequence[i][0].to(device))
            else:
                misses = access(state, counts, capacity, policy)
            prefill_misses += misses.sum(-1)
        answer = answer.to(device).long()
        answer_counts = expert_counts(answer[:, :, None, :], num_experts)  # [L, A, E]
        answer_next = per_sequence[i][1].to(device) if policy == "belady" else None
        for t in range(answer.shape[1]):
            counts = answer_counts[:, t].expand(num_caps, -1, -1)
            if policy == "belady":
                misses = belady_access(state, counts, capacity, next_use, answer[:, t], answer_next[:, t])
            else:
                misses = access(state, counts, capacity, policy)
            decode_misses += misses.sum(-1)
        decode_tokens += answer.shape[1]
    return {
        "capacities": list(capacities),
        "decode_misses": decode_misses.cpu(),
        "prefill_misses": prefill_misses.cpu(),
        "decode_tokens": decode_tokens,
        "prompts": prompts,
        "top_k": top_k,
    }


def summarize(result: dict, names: list | None = None) -> dict:
    """Rates per capacity: decode miss rate (misses / expert requests), per layer, and prefill misses per prompt.

    Keyed by `names` if given, else by the capacity (an int) or its `capacity_name` (a per-layer list).
    """
    out = {}
    requests = max(result["decode_tokens"] * result["top_k"], 1)
    for c, capacity in enumerate(result["capacities"]):
        per_layer = result["decode_misses"][c].double() / requests
        key = names[c] if names is not None else capacity if isinstance(capacity, int) else capacity_name(capacity)
        out[key] = {
            "decode_miss_rate": float(per_layer.mean()),
            "decode_miss_rate_per_layer": per_layer.tolist(),
            "decode_misses_per_token": float(result["decode_misses"][c].sum()) / max(result["decode_tokens"], 1),
            "prefill_misses_per_prompt": float(result["prefill_misses"][c].sum()) / max(result["prompts"], 1),
        }
    return out
