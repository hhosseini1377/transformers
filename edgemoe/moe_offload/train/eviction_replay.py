"""Cache replay under the learned eviction policy: a drop-in for `CacheReplay` (gate training, gated trace recording).

`LearnedReplay` replays sequences through one carried cache per layer exactly like `eviction.run_stream` does with the
"learned" policy: the needed experts are kept first (already cached, then the most used); the remaining slots go to the
previously cached experts the `EvictionScorer` ranks highest. The scorer's running features (`StreamFeatures`) are part
of the carried state, so they continue from one sequence to the next like the cache itself.

The scorer needs each token's router probabilities. As in the recorded traces, they are a softmax over the top
`PROB_TOP_M` (16) logits, zero elsewhere: `router_probs()` builds them from full logits (gate training records them),
`eviction.dense_probs()` from recorded top logits (trace recording).

The interface is `CacheReplay`'s (`start_state`, `replay`, `commit`, `reset`, `state`, `capacity`), plus `replay(...,
probs=...)`: `[L, T, E]` router probabilities of the sequence's tokens. Uniform capacities only: the scorer's capacity
feature is one number per cache.

For training the scorer while the gate trains (`train/joint.py`), two switches (both off by default):
- `use_lru`: rank the evictable experts by last use (LRU, exactly `eviction.run_stream`'s) instead of the scorer;
- `collect_rate`: on that share of the decode steps, record the eviction decisions like `eviction.run_stream` does,
  labelled with Belady distances computed **within the sequence** (its whole routing is known; an expert not needed
  again in this sequence counts as never used again, since later sequences are not routed yet). They are attached
  to the result as `result.decisions` (a dict of tensors, `eviction.concat` format, or None).
"""

import copy

import torch
import torch.nn.functional as F

from .belady import NEVER, next_uses
from .eviction import StreamFeatures, _collect, cache_access, concat, load_scorer
from .replay import ReplayResult, expert_counts


PROB_TOP_M = 16  # router logits kept per token in the traces the scorer was trained on (record_traces --top-logits)


def router_probs(logits: torch.Tensor, top_m: int = PROB_TOP_M) -> torch.Tensor:
    """`[..., E]` router logits -> probabilities as in the traces: softmax over the top `top_m` logits, 0 elsewhere."""
    values, index = logits.float().topk(min(top_m, logits.shape[-1]), dim=-1)
    probs = F.softmax(values.half().float(), dim=-1)  # traces store the top logits in float16
    return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, index, probs)


class LearnedState:
    """The carried state: `resident [L, E]` bool and the scorer's running features."""

    def __init__(self, resident: torch.Tensor, features: StreamFeatures):
        self.resident = resident
        self.features = features

    def clone(self) -> "LearnedState":
        return LearnedState(self.resident.clone(), copy.deepcopy(self.features))

    def to(self, device) -> "LearnedState":
        """Move the cache and every feature tensor (e.g. after loading a checkpoint on the CPU)."""
        features = copy.copy(self.features)
        for name, value in vars(features).items():
            if isinstance(value, torch.Tensor):
                setattr(features, name, value.to(device))
        features.device = torch.device(device)
        return LearnedState(self.resident.to(device), features)


class LearnedReplay:
    """`CacheReplay` with the learned eviction policy. `scorer` is an `EvictionScorer` or the path of a saved one."""

    needs_probs = True  # replayed_masks passes the router probabilities

    def __init__(self, num_layers, num_experts, capacity, scorer, carry=True, device="cpu"):
        if isinstance(capacity, int):
            capacity = [capacity] * num_layers
        if len(set(capacity)) != 1:
            raise ValueError("The learned eviction policy needs the same capacity in every layer")
        self.num_layers, self.num_experts = num_layers, num_experts
        self.device = torch.device(device)
        self.capacity = torch.tensor([min(c, num_experts) for c in capacity], dtype=torch.long, device=self.device)
        self.capacity_value = int(self.capacity[0])
        self.scorer = (load_scorer(scorer, self.device) if not isinstance(scorer, torch.nn.Module) else scorer).eval()
        if (self.scorer.num_layers, self.scorer.num_experts) != (num_layers, num_experts):
            raise ValueError(f"The scorer is for {self.scorer.num_layers} layers x {self.scorer.num_experts} experts")
        self.policy = "learned"
        self.carry = carry
        self.state = self._empty()
        self.use_lru = False  # rank by last use instead of the scorer (warm-up of joint training)
        self.collect_rate = 0.0  # share of decode steps whose eviction decisions are recorded
        self.generator = torch.Generator().manual_seed(0)

    def _empty(self) -> LearnedState:
        return LearnedState(torch.zeros(self.num_layers, self.num_experts, dtype=torch.bool, device=self.device),
                            StreamFeatures(self.num_layers, self.num_experts, self.device))

    def start_state(self) -> LearnedState:
        return self.state.clone() if self.carry else self._empty()

    def commit(self, result: ReplayResult) -> None:
        if self.carry:
            self.state = result.final.clone()

    def reset(self) -> None:
        self.state = self._empty()

    @torch.no_grad()
    def _access(self, state: LearnedState, counts: torch.Tensor):
        """One access of every layer (`counts [L, E]`), features already updated; updates `state.resident` and returns
        `eviction.cache_access`'s result (one cache)."""
        if self.use_lru:
            keys = state.features.last_use[None]
        else:
            keys = self.scorer.scores(state.features.features(self.scorer.stream_features),
                                      [self.capacity_value])  # [1, L, E]
        result = cache_access(state.resident[None], counts, self.capacity[None], keys)
        state.resident = result.resident[0]
        return result

    @torch.no_grad()
    def replay(self, prompt_topk: torch.Tensor, answer_topk: torch.Tensor, start: LearnedState,
               probs: torch.Tensor | None = None) -> ReplayResult:
        """Replay one sequence from `start` (not modified). `*_topk`: `[L, tokens, top_k]`; `probs`: `[L, prompt +
        answer, E]` router probabilities (`router_probs`), required."""
        if probs is None:
            raise ValueError("The learned eviction policy needs the router probabilities (probs=...)")
        prompt_topk, answer_topk = prompt_topk.to(self.device).long(), answer_topk.to(self.device).long()
        probs = probs.to(self.device).float()
        state = start.clone()
        num_prompt, num_answer = prompt_topk.shape[1], answer_topk.shape[1]
        if probs.shape[:2] != (self.num_layers, num_prompt + num_answer):
            raise ValueError(f"probs has shape {tuple(probs.shape)}, expected [L, {num_prompt + num_answer}, E]")
        collect = self.collect_rate > 0 and num_answer > 0
        if collect:
            # Belady labels within the sequence: its accesses are steps offset .. offset + n - 1 of the stream
            offset = state.features.step + 1
            (prompt_next, answer_next), first = (lambda u: (u[0][0], u[1]))(
                next_uses([(prompt_topk.cpu(), answer_topk.cpu())], self.num_experts))
            shift = lambda t: torch.where(t == NEVER, t.long(), t.long() + offset).to(self.device)  # noqa: E731
            next_use, answer_next = shift(first), shift(answer_next)
            prompt_next = shift(prompt_next) if prompt_next is not None else None
            groups = []
        masks = torch.empty(self.num_layers, num_prompt + num_answer, self.num_experts, dtype=torch.bool,
                            device=self.device)
        # prefill: every prompt token sees the starting cache, then one access with all their experts
        masks[:, :num_prompt] = state.resident[:, None]
        if num_prompt:
            counts = expert_counts(prompt_topk, self.num_experts)
            state.features.update(counts, probs[:, :num_prompt].mean(1), prompt_tokens=num_prompt)
            if collect:
                next_use.scatter_(1, prompt_topk.reshape(self.num_layers, -1), prompt_next)
            prompt_misses = self._access(state, counts).misses[0].sum(-1)
        else:
            prompt_misses = torch.zeros(self.num_layers, dtype=torch.long, device=self.device)
        # decode: token by token, all layers at once
        answer_counts = expert_counts(answer_topk[:, :, None, :], self.num_experts)  # [L, A, E]
        answer_misses = torch.empty(self.num_layers, num_answer, dtype=torch.long, device=self.device)
        for t in range(num_answer):
            masks[:, num_prompt + t] = state.resident
            state.features.update(answer_counts[:, t], probs[:, num_prompt + t])
            if collect:
                next_use.scatter_(1, answer_topk[:, t], answer_next[:, t])
            access = self._access(state, answer_counts[:, t])
            answer_misses[:, t] = access.misses[0].sum(-1)
            if collect and torch.rand((), generator=self.generator).item() < self.collect_rate:
                group = _collect(state.features.features(self.scorer.stream_features), access.candidates,
                                 access.evicted, next_use,
                                 state.features.step, [self.capacity_value], self.num_experts)
                if group is not None:
                    groups.append(group)
        result = ReplayResult(masks, answer_misses, prompt_misses, state)
        result.decisions = concat(groups) if collect else None
        return result
