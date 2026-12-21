"""CECAR (Kim et al., NeurIPS 2026, arXiv 2611.20119): cache-aware routing with a learned eviction score, as a baseline.

Reimplemented from the paper, with the details the paper leaves open taken from the authors' code
(https://github.com/hoonki2002/CECAR, MIT). During decoding, per token and layer, with router logits `z`:

    s(e)    eviction score of each cached expert (high = reused late), from two small networks on recency and frequency
    bonus   beta * (z_top1 - z_topk) * (1 - s(e) / max cached s)   for cached experts
    select  the top-k of z + bonus; the mixing weights still come from z
    prune   selected experts ranked beyond `tau` are dropped (not replaced) unless they are cached
    evict   the cached experts with the largest score

`tau` is the paper's threshold (3 for DeepSeek-V2-Lite, 4 for Qwen3-30B). `beta` is ours: the paper has beta = 1.
Prompts are routed by the original router.

Scorer (Appendix A, K): per layer, FFN-hot and FFN-cold (2 -> 32 -> 32 -> 1, SiLU, absolute value) regress two targets
of the Belady reuse distance D; `s = (1 - w) hot + w cold`, `w = min(0.5, 0.5 C / C_cap)`.

The paper and the released code disagree in places (the published numbers come from the code), so there are two variants
(`VARIANTS`), a property of the trained scorer:

                        "paper" (text, Algorithm 1, Appendix A and K)         "code" (the repository)
    hot target          1 from the reuse distance of the expert ranked        linear in the distance up to K = 48 steps
                        at 30/128 of the experts, per step (Eq. 3, App. K)    (64 experts) or 98 (128), then 1
    D_cold, C_cap       18, 36                                                15, 24
    training batches    one sequence per step, 20 sequences held out          512 random samples, 10% held out
    recency, frequency  +1 per token                                          +1 per token in training, but once per
                                                                              executed expert in the evaluation
    eviction scores     those the routing used (before this token's uses)     recomputed after this token's uses

Our default comparison used "hybrid": the code's constants with the recency of the paper.

Cache rules are the evaluator's (`exact_eval.py`): ours carry the cache between sequences, with the prompt as one access;
the authors' start every prompt with an empty cache and ignore the prompt.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .eviction import cache_access


HOT_HORIZON = {64: 48, 128: 98}  # code: K of the hot target, per number of experts (MODEL_CONFIGS)
HOT_SHARE = 0.76  # ... and about this share of the experts for other sizes
PAPER_HOT_SHARE = 98 / 128  # paper: the share of the experts, reused latest, whose hot target is 1
NEVER = 1e9


@dataclass(frozen=True)
class Variant:
    cold_distance: int  # D_cold
    capacity_cap: int  # C_cap
    ranked_hot: bool  # the hot target's cutoff is a rank among the experts at each step, not a fixed distance
    sequence_batches: bool
    aging_per_expert: bool
    evict_with_routing_scores: bool


VARIANTS = {
    "paper": Variant(18, 36, True, True, False, True),
    "code": Variant(15, 24, False, False, True, False),
    "hybrid": Variant(15, 24, False, False, False, False),
}


def hot_horizon(num_experts: int) -> int:
    return HOT_HORIZON.get(num_experts, max(2, round(HOT_SHARE * num_experts)))


class CecarScorer(nn.Module):
    """The eviction scorers of every layer, as stacked weights: `[..., L, E, 2]` features -> hot and cold `[..., L, E]`."""

    def __init__(self, num_layers: int, hidden: int = 32, variant: str = "hybrid"):
        super().__init__()
        self.variant = variant
        self.rules = VARIANTS[variant]
        self.num_layers, self.hidden = num_layers, hidden
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for _ in range(2):  # hot, cold
            for d_in, d_out in ((2, hidden), (hidden, hidden), (hidden, 1)):
                layers = [nn.Linear(d_in, d_out) for _ in range(num_layers)]  # default init, per layer
                self.weights.append(nn.Parameter(torch.stack([m.weight.detach().T for m in layers])))  # [L, in, out]
                self.biases.append(nn.Parameter(torch.stack([m.bias.detach() for m in layers])))  # [L, out]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = []
        for head in range(2):
            h = x
            for i in range(3):
                h = h @ self.weights[3 * head + i] + self.biases[3 * head + i][:, None, :]
                if i < 2:
                    h = F.silu(h)
            out.append(h.squeeze(-1).abs())
        return out[0], out[1]

    def score(self, x: torch.Tensor, capacity: int) -> torch.Tensor:
        """The eviction score at `capacity` experts per layer: the largest is evicted first."""
        hot, cold = self(x)
        w = min(0.5, 0.5 * capacity / self.rules.capacity_cap)
        return (1 - w) * hot + w * cold


def save_cecar(scorer: CecarScorer, path: str | Path, **extra) -> None:
    torch.save({"kind": "cecar", "num_layers": scorer.num_layers, "hidden": scorer.hidden,
                "variant": scorer.variant, "state": scorer.state_dict(), **extra}, path)


def load_cecar(path: str | Path, device="cpu", variant: str | None = None) -> CecarScorer:
    """`variant` overrides the saved one ("code" and "hybrid" scorers are trained alike, they differ in the aging)."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("kind") != "cecar":
        raise ValueError(f"{path} is not a CECAR scorer (scripts/train_cecar.py)")
    scorer = CecarScorer(saved["num_layers"], saved["hidden"], variant or saved.get("variant", "hybrid"))
    scorer.load_state_dict(saved["state"])
    return scorer.to(device).eval()


def features(recency: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
    """`recency`: 1 for an expert used at this step, +1 per step since (inf: never used); `frequency`: its uses."""
    top = frequency.amax(-1, keepdim=True)
    return torch.stack([1.0 / recency, frequency / (top + 1e-6)], dim=-1)


# -- training ------------------------------------------------------------------------------------------------------------------


def sequence_samples(used: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One sequence's accesses `used [L, T, E]` (bool) -> features `[L, T, E, 2]` and reuse distances `[L, T, E]`
    (steps until the next use after t; `NEVER` if none in the sequence)."""
    num_layers, steps, num_experts = used.shape
    t = torch.arange(steps, device=used.device, dtype=torch.float32)[None, :, None]
    last = torch.where(used, t, torch.full_like(t, -math.inf)).cummax(1).values  # -inf: not used yet
    recency = t - last + 1
    frequency = used.float().cumsum(1)
    # the next use strictly after t: the running minimum from the end, shifted by one step
    at = torch.where(used, t, torch.full_like(t, NEVER))
    upcoming = at.flip(1).cummin(1).values.flip(1)
    following = torch.cat([upcoming[:, 1:], torch.full_like(upcoming[:, :1], NEVER)], dim=1)
    distance = torch.where(following >= NEVER, following, following - t)
    return features(recency, frequency), distance


def ranked_cutoff(distance: torch.Tensor) -> torch.Tensor:
    """The paper's D_hot per step: the reuse distance from which `PAPER_HOT_SHARE` of the experts are reused later."""
    num_experts = distance.shape[-1]
    rank = num_experts - round(PAPER_HOT_SHARE * num_experts)
    return distance.sort(-1).values[..., rank : rank + 1].clamp(min=2)


def targets(distance: torch.Tensor, horizon, cold: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The hot (Eq. 3) and cold (Eq. 4) targets of the reuse distance; `horizon`: D_hot, a number or per step."""
    hot = (torch.minimum(distance.clamp(min=1), torch.as_tensor(horizon, device=distance.device)) - 1) / (horizon - 1)
    far = torch.where(distance < cold, 0.0, torch.where(distance < 2 * cold, 0.5, 1.0))
    return hot, far


def train_cecar(sequences, num_experts: int, device="cuda", hidden: int = 32, epochs: int = 200, batch_size: int = 512,
                lr: float = 2e-3, patience: int = 5, seed: int = 0, variant: str = "hybrid", log=print) -> CecarScorer:
    """Train every layer's scorer on `(prompt_topk, answer_topk)` traces (`belady.load_traces`): the prompt is the first
    access of its sequence, every answer token one more.

    As the authors: MSE on both targets, AdamW, early stopping on the training loss (per layer, keeping its best
    weights). Left out of training: the last 10% of the samples (at most 20,000), or the last 20 sequences ("paper").
    The layers are independent networks that share the batches.
    """
    from .replay import expert_counts

    torch.manual_seed(seed)
    rules = VARIANTS[variant]
    xs, ds, lengths = [], [], []
    for prompt, answer in sequences:
        answer = answer.to(device).long()
        used = expert_counts(answer[:, :, None, :], num_experts) > 0
        if prompt.shape[1]:
            used = torch.cat([expert_counts(prompt.to(device).long(), num_experts)[:, None] > 0, used], dim=1)
        x, d = sequence_samples(used)
        xs.append(x.half())
        ds.append(d.clamp(max=1000).short())
        lengths.append(d.shape[1])
    x, d = torch.cat(xs, 1), torch.cat(ds, 1)  # [L, N, E, 2], [L, N, E]
    del xs, ds
    total = x.shape[1]
    held = min(max(min(total // 10, 20_000), min(2048, total // 5)), total - 1)
    count = total - held
    if rules.sequence_batches:
        count = sum(lengths[: max(1, len(lengths) - 20)])
    num_layers = x.shape[0]
    scorer = CecarScorer(num_layers, hidden, variant).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=lr)

    def losses(rows):  # [L]
        distance = d[:, rows].float()
        horizon = ranked_cutoff(distance) if rules.ranked_hot else hot_horizon(num_experts)
        hot, cold = targets(distance, horizon, rules.cold_distance)
        out_hot, out_cold = scorer(x[:, rows].float().transpose(0, 1))  # [B, L, E]
        return (((out_hot.transpose(0, 1) - hot) ** 2).mean((1, 2))
                + ((out_cold.transpose(0, 1) - cold) ** 2).mean((1, 2)))

    best = torch.full((num_layers,), math.inf, device=device)
    waited = torch.zeros(num_layers, dtype=torch.long, device=device)
    kept = [p.detach().clone() for p in scorer.parameters()]
    for epoch in range(epochs):
        if rules.sequence_batches:
            batches = torch.arange(count, device=device).split([n for n in lengths[: max(1, len(lengths) - 20)]])
            batches = [batches[i] for i in torch.randperm(len(batches)).tolist()]
        else:
            batches = torch.randperm(count, device=device).split(batch_size)
        running, steps = torch.zeros(num_layers, device=device), 0
        for rows in batches:
            loss = losses(rows)
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()  # every parameter belongs to one layer: the layers' gradients do not mix
            optimizer.step()
            running += loss.detach()
            steps += 1
        running /= steps
        active = waited < patience  # a layer that has stopped keeps its best weights
        better = active & (running < best)
        best = torch.where(better, running, best)
        waited = torch.where(better, 0, waited + 1)
        for k, p in zip(kept, scorer.parameters()):
            k[better] = p.detach()[better]
        if epoch % 10 == 0 or not (waited < patience).any():
            log(f"epoch {epoch}: training loss {running.mean().item():.5f}, {int((waited < patience).sum())} layers active")
        if not (waited < patience).any():
            break
    with torch.no_grad():
        for k, p in zip(kept, scorer.parameters()):
            p.copy_(k)
        rows = torch.arange(count, total, device=device)
        held_out = torch.stack([losses(r) for r in rows.split(batch_size)]).mean().item() if count < total else math.nan
    log(f"{count} training samples per layer, {epoch + 1} epochs; loss: training {best.mean().item():.5f}, "
        f"held out {held_out:.5f}")
    return scorer.eval()


# -- cache and routing ---------------------------------------------------------------------------------------------------------


class LruScores:
    """CECAR-LRU (Appendix D): the score is the expert's place in the LRU order, 1 for the latest used cached expert."""

    rules = VARIANTS["hybrid"]

    def __init__(self, num_layers: int):
        self.num_layers = num_layers


class CecarCaches:
    """The caches of `M` CECAR settings side by side: `[M, L, E]` state, updated for all layers at once per access."""

    def __init__(self, scorer: CecarScorer | LruScores, num_settings: int, num_experts: int, capacity: int, device="cpu"):
        shape = (num_settings, scorer.num_layers, num_experts)
        self.scorer, self.rules, self.capacity = scorer, scorer.rules, min(capacity, num_experts)
        self.capacities = torch.full(shape[:2], self.capacity, dtype=torch.long, device=device)
        self.resident = torch.zeros(shape, dtype=torch.bool, device=device)
        self.recency = torch.full(shape, math.inf, device=device)
        self.frequency = torch.zeros(shape, device=device)
        self.score = torch.zeros(shape, device=device)

    def new_sequence(self, empty_cache: bool = False) -> None:
        """Restart the recency and frequency counts (the scorer is trained on single sequences), and the cache if asked."""
        self.recency.fill_(math.inf)
        self.frequency.zero_()
        if empty_cache:
            self.resident = torch.zeros_like(self.resident)

    def _rescore(self) -> None:
        if isinstance(self.scorer, LruScores):
            age = torch.where(self.resident, self.recency, -math.inf)
            place = torch.argsort(torch.argsort(age, dim=-1, stable=True), dim=-1)  # the oldest cached last
            first = self.resident.shape[-1] - self.resident.sum(-1, keepdim=True)
            self.score = torch.where(self.resident, place - first + 1.0, 0.0)
        else:
            self.score = self.scorer.score(features(self.recency, self.frequency), self.capacity)

    @torch.no_grad()
    def access(self, counts: torch.Tensor, prompt: bool = False) -> torch.Tensor:
        """One access per setting and layer (`counts [M, L, E]`: tokens per executed expert). Returns the misses.
        `prompt`: a prompt's access, which starts a new sequence."""
        used = counts > 0
        if prompt:
            self.new_sequence()
        routed_with = self.score
        age = used.sum(-1, keepdim=True).float() if self.rules.aging_per_expert and not prompt else 1.0
        self.recency = torch.where(used, 1.0, self.recency + age)
        self.frequency += used.float() * age
        if isinstance(self.scorer, LruScores):
            result = cache_access(self.resident, counts, self.capacities, -self.recency)
            misses, self.resident = result.misses, result.resident
            self._rescore()
            return misses
        self._rescore()
        if self.rules.evict_with_routing_scores and not prompt:
            # Algorithm 1, step 6: every missing expert replaces the cached one with the largest score of step 2. Read
            # literally, that may evict an expert this token still needs, to load it again: those are kept here
            misses, keep = used & ~self.resident, used & self.resident
            others = self.resident & ~used
            room = self.capacity - misses.sum(-1, keepdim=True) - keep.sum(-1, keepdim=True)
            order = torch.where(others, routed_with, math.inf).argsort(dim=-1, stable=True)
            place = torch.empty_like(order).scatter_(-1, order, torch.arange(order.shape[-1], device=order.device)
                                                     .expand_as(order))
            self.resident = (others & (place < room)) | keep | misses
            return misses
        result = cache_access(self.resident, counts, self.capacities, -self.score)
        self.resident = result.resident
        return result.misses

    def bonus_factors(self) -> torch.Tensor:
        """`1 - s / max cached s` for cached experts, 0 for the others: `[M, L, E]`."""
        cached = torch.where(self.resident, self.score, 0.0)
        return torch.where(self.resident, 1.0 - self.score / (cached.amax(-1, keepdim=True) + 1e-5), 0.0)


def cecar_select(logits: torch.Tensor, factors: torch.Tensor, resident: torch.Tensor, beta: torch.Tensor,
                 tau: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Selected experts `[M, T, k]` and which of them run, for logits `[M, T, E]`, `bonus_factors` and residency `[M, E]`,
    `beta [M]` and `tau [M]`."""
    top = logits.topk(top_k, dim=-1).values
    margin = top[..., :1] - top[..., -1:]
    index = (logits + beta[:, None, None] * margin * factors[:, None]).topk(top_k, dim=-1).indices
    cached = resident[:, None].expand(logits.shape).gather(-1, index)
    rank = torch.arange(top_k, device=logits.device)
    return index, (rank < tau[:, None, None]) | cached
