"""The τ selector: after the gate, decides per token and layer how many top-ranked experts must run even if uncached.

Rule (CECAR's pruning rule with a learned, per-token τ): while decoding, the gate's top-k experts are ranked by router
probability; ranks below τ always run, ranks τ and beyond run only if cached. τ is in 1..k; τ = k skips nothing.

Inputs per (token, layer), all from the gate's distribution and the cache:
  - the top-k router probabilities (full softmax), sorted by rank, and their logs (scaled)
  - the residency of those k experts, in rank order (1 = cached)
  - the probability mass outside the top-k
  - a learned layer embedding
A small MLP shared by all layers maps them to k scores, one per τ: P(τ) = softmax(scores).

For training (train/selector_joint.py) `keep_probs` gives q(r) = P(τ > r), the probability that an uncached expert at
rank r is loaded; the straight-through multiplier `hard + q - q.detach()` carries the KL gradient to the selector.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


LOG_SCALE = 10.0  # log-probabilities enter as log(p) / LOG_SCALE (roughly in [-1.5, 0])


def ranked(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`[..., E]` router logits -> the top-k full-softmax probabilities and expert ids, sorted by rank."""
    probs = F.softmax(logits.float(), dim=-1)
    values, index = probs.topk(top_k, dim=-1, sorted=True)
    return values, index


def selector_inputs(values: torch.Tensor, cached: torch.Tensor) -> torch.Tensor:
    """`values [..., k]` ranked probabilities, `cached [..., k]` their residency -> `[..., 3k + 1]` inputs."""
    outside = (1.0 - values.sum(-1, keepdim=True)).clamp(min=0.0)
    logs = values.clamp(min=1e-12).log() / LOG_SCALE
    return torch.cat([values, logs, cached.float(), outside], dim=-1)


def keep_probs(scores: torch.Tensor) -> torch.Tensor:
    """`[..., k]` scores (class j means τ = j + 1) -> q `[..., k]`, q[r] = P(τ > r) = sum_{j >= r} P(j); q[0] = 1."""
    p = F.softmax(scores.float(), dim=-1)
    return p.flip(-1).cumsum(-1).flip(-1)


def runs(tau: torch.Tensor, cached: torch.Tensor) -> torch.Tensor:
    """`tau [...]` (1..k), `cached [..., k]` in rank order -> which ranks run `[..., k]` bool."""
    rank = torch.arange(cached.shape[-1], device=cached.device)
    return (rank < tau[..., None]) | cached


class TauSelector(nn.Module):
    """Shared MLP + layer embedding: `[..., 3k + 1]` inputs -> `[..., k]` scores over τ = 1..k.

    Starts with P(τ = k) = `init_keep` for every input (zero last layer), so switching it on barely changes the model.
    """

    def __init__(self, num_layers: int, top_k: int, hidden: int = 32, layer_dim: int = 8, init_keep: float = 0.95):
        super().__init__()
        if not 0 < init_keep < 1:
            raise ValueError("init_keep must be in (0, 1)")
        self.config = {"num_layers": num_layers, "top_k": top_k, "hidden": hidden, "layer_dim": layer_dim,
                       "init_keep": init_keep}
        self.num_layers, self.top_k = num_layers, top_k
        self.layer_embedding = nn.Embedding(num_layers, layer_dim)
        nn.init.normal_(self.layer_embedding.weight, std=0.1)
        self.net = nn.Sequential(
            nn.Linear(3 * top_k + 1 + layer_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, top_k),
        )
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            last.bias.zero_()
            if top_k > 1:
                last.bias[-1] = math.log(init_keep * (top_k - 1) / (1 - init_keep))

    def forward(self, inputs: torch.Tensor, layer) -> torch.Tensor:
        """`inputs [..., 3k + 1]`; `layer` an int or a long tensor broadcastable to `inputs.shape[:-1]`."""
        layer = torch.as_tensor(layer, device=inputs.device, dtype=torch.long)
        emb = self.layer_embedding(layer.expand(inputs.shape[:-1]))
        return self.net(torch.cat([inputs.float(), emb], dim=-1))

    def scores(self, logits: torch.Tensor, resident: torch.Tensor, layer) -> tuple[torch.Tensor, ...]:
        """From router logits `[..., E]` and residency `[..., E]`: `(scores [..., k], index [..., k], cached [..., k])`,
        ranks in order. The inputs are detached: the selector does not train the gate through its inputs."""
        values, index = ranked(logits.detach(), self.top_k)
        cached = resident.gather(-1, index)
        return self(selector_inputs(values, cached), layer), index, cached

    @staticmethod
    def choose(scores: torch.Tensor, sample: bool, generator: torch.Generator | None = None) -> torch.Tensor:
        """τ (1..k) per row: sampled from P(τ) (training) or the most likely (evaluation)."""
        if sample:
            p = F.softmax(scores.float(), dim=-1).reshape(-1, scores.shape[-1])
            if generator is not None and generator.device != p.device:
                draw = torch.multinomial(p.cpu(), 1, generator=generator).to(p.device)
            else:
                draw = torch.multinomial(p, 1, generator=generator)
            return draw.reshape(scores.shape[:-1]) + 1
        return scores.argmax(-1) + 1


class FixedTau(nn.Module):
    """The same τ for every token and layer, with `TauSelector`'s interface and nothing to train."""

    def __init__(self, num_layers: int, top_k: int, tau: int):
        super().__init__()
        if not 1 <= tau <= top_k:
            raise ValueError(f"tau must be in 1..{top_k}, got {tau}")
        self.config = {"num_layers": num_layers, "top_k": top_k, "fixed_tau": tau}
        self.num_layers, self.top_k, self.tau = num_layers, top_k, tau

    def scores(self, logits: torch.Tensor, resident: torch.Tensor, layer) -> tuple[torch.Tensor, ...]:
        _, index = ranked(logits.detach(), self.top_k)
        scores = torch.full(index.shape, -1e4, device=index.device)  # P(τ) is exactly 1 after the softmax
        scores[..., self.tau - 1] = 0.0
        return scores, index, resident.gather(-1, index)


class FixedTheta(nn.Module):
    """Loads an uncached top-k expert only if its mixing weight is at least `theta`; the top-ranked one always runs.

    Ranks are sorted by weight, so this is a τ per token: τ = max(1, how many of the top-k weigh at least theta). Same
    interface as `FixedTau`, nothing to train. The weight is the full-softmax probability, or with `renormalize` (models
    that renormalize the top-k) the expert's share of the top-k. Experts outside the top-k are never loaded, so they
    are left out of the miss term (`outside_keep`).
    """

    outside_keep = 0.0

    def __init__(self, num_layers: int, top_k: int, theta: float, renormalize: bool = False):
        super().__init__()
        if not 0 < theta < 1:
            raise ValueError(f"theta must be in (0, 1), got {theta}")
        self.config = {"num_layers": num_layers, "top_k": top_k, "fixed_theta": theta, "renormalize": renormalize}
        self.num_layers, self.top_k, self.theta, self.renormalize = num_layers, top_k, theta, renormalize

    def scores(self, logits: torch.Tensor, resident: torch.Tensor, layer) -> tuple[torch.Tensor, ...]:
        weights, index = ranked(logits.detach(), self.top_k)
        if self.renormalize:
            weights = weights / weights.sum(-1, keepdim=True)
        tau = (weights >= self.theta).sum(-1, keepdim=True).clamp(min=1)
        scores = torch.full(index.shape, -1e4, device=index.device).scatter(-1, tau - 1, 0.0)  # P(τ) is exactly 1
        return scores, index, resident.gather(-1, index)


def save_selector(selector: TauSelector, path, **extra) -> None:
    torch.save({"config": selector.config, "state": selector.state_dict(), **extra}, path)


def load_selector(path, device="cpu") -> TauSelector:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "selector" in saved:  # a training checkpoint
        saved = {"config": saved["selector_config"], "state": saved["selector"]}
    config = saved["config"]
    kind = FixedTau if "fixed_tau" in config else FixedTheta if "fixed_theta" in config else TauSelector
    selector = kind(**{{"fixed_tau": "tau", "fixed_theta": "theta"}.get(k, k): v for k, v in config.items()})
    selector.load_state_dict(saved["state"])
    return selector.to(device).eval()
