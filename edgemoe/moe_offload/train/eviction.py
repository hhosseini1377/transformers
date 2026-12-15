"""Learned eviction policy: a small scorer trained to imitate Belady's choices, evaluated offline on routing traces.

The cache model is `CacheReplay`'s (one cache per layer, carried across sequences, the prompt is one prefill access,
needed experts kept first); the policy only decides which previously cached, not needed experts keep the remaining
slots. LRU ranks them by last use, Belady by next use (the offline optimum); the learned policy by a score computed from
features that are known at that moment, all running `[layers, experts]` state on the device:

    since_last      log(1 + steps since the expert's last use)            (recency, LRU's signal)
    never_used      1 if never used yet
    reuse_gap       log(1 + gap between its last two uses)
    use_ema_4/32/256  moving averages of "used at this step", half-lives 4, 32, 256 steps
    prob_now        the current token's router probability (softmax over the recorded top-16 logits; 0 outside)
    prob_ema_8      moving average of that probability, half-life 8
    prompt_frac     share of the current prompt's tokens that chose it
    prompt_used     1 if the current prompt used it
    since_prompt    log(1 + decode steps since the prompt)
    capacity        the cache's capacity / experts (one model serves several capacities)

plus learned embeddings of the layer and of each (layer, expert). A step is one cache access (the prompt, or one
answer token), numbered as in `belady.next_uses`.

Training (`scripts/train_eviction.py`): replay training traces under a behaviour policy (LRU first, then the learned
policy itself: DAgger), and at sampled eviction decisions record every candidate's features and its Belady label (steps
until this layer needs it again). The loss is listwise: the probability of evicting a Belady-optimal candidate (the
farthest next use; ties included), plus a small regression of the score on -log(1 + next-use distance).
"""

import math
from collections import namedtuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .belady import next_uses
from .replay import _rank, expert_counts


FEATURES = ("since_last", "never_used", "reuse_gap", "use_ema_4", "use_ema_32", "use_ema_256", "prob_now",
            "prob_ema_8", "prompt_frac", "prompt_used", "since_prompt", "capacity")  # the base set (default)
STREAM_FEATURES = len(FEATURES) - 1  # all but capacity, which is per cache
# optional feature groups (`EvictionScorer(features=...)`, `FEATURE_SETS`):
# sequence profile: what the current sequence (prompt + answer so far) is using, reset at every prompt
SEQ_FEATURES = ("seq_use_frac", "ans_use_ema_32", "ans_use_ema_128", "seq_prob_mean", "since_last_in_seq")
# near misses: experts close to being chosen
NEAR_FEATURES = ("rank_now", "near_miss_ema")
FEATURE_SETS = {
    "base": FEATURES,
    "seq": FEATURES[:-1] + SEQ_FEATURES + ("capacity",),
    "seq_near": FEATURES[:-1] + SEQ_FEATURES + NEAR_FEATURES + ("capacity",),
}
ARCHS = ("shared", "head", "separate")  # one MLP for all layers / shared body + per-layer output / one MLP per layer
USE_HALF_LIVES = (4, 32, 256)
ANSWER_HALF_LIVES = (32, 128)
NEAR_HALF_LIFE = 16
RANK_OUTSIDE = 17.0  # rank_now of an expert outside the recorded top-16 logits
PROB_HALF_LIFE = 8
NEVER_STEPS = 100_000  # stands for "never" in distances and gaps


# -- traces ---------------------------------------------------------------------------------------------------------------


def load_sequences(directory: str | Path, max_sequences: int | None = None) -> list[dict]:
    """Sequences of a trace split (`record_traces.py` with top logits): `prompt [L, P, k]`, `answer [L, A, k]` uint8
    expert ids and, for all `P + A` tokens, `logits [L, T, m]` float16 / `index [L, T, m]` uint8 (the top-m logits)."""
    out = []
    for path in sorted(Path(directory).glob("shard_*.pt")):
        shard = torch.load(path, map_location="cpu", weights_only=False)
        if "top_logits" not in shard:
            raise ValueError(f"{path} has no top logits: record the traces with --top-logits")
        for topk, prompt_len, logits, index in zip(shard["topk"], shard["prompt_len"], shard["top_logits"],
                                                   shard["top_index"]):
            out.append({"prompt": topk[:, :prompt_len], "answer": topk[:, prompt_len:], "logits": logits,
                        "index": index})
            if max_sequences is not None and len(out) >= max_sequences:
                return out
    if not out:
        raise FileNotFoundError(f"No trace shards in {directory}")
    return out


def pairs(sequences: list[dict]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """`(prompt, answer)` per sequence, the form `belady.next_uses` / `belady.simulate` take."""
    return [(s["prompt"], s["answer"]) for s in sequences]


def dense_probs(logits: torch.Tensor, index: torch.Tensor, num_experts: int) -> torch.Tensor:
    """`[..., m]` top logits and their expert ids -> `[..., E]` probabilities (softmax over the m; 0 elsewhere)."""
    probs = F.softmax(logits.float(), dim=-1)
    return torch.zeros(*probs.shape[:-1], num_experts, device=probs.device).scatter_(-1, index.long(), probs)


# -- running features -----------------------------------------------------------------------------------------------------


class StreamFeatures:
    """The policy's inputs, updated once per cache access. `[L, E]` tensors; `step` numbers the accesses from 0."""

    def __init__(self, num_layers: int, num_experts: int, device="cpu"):
        shape = (num_layers, num_experts)
        self.device = torch.device(device)
        self.step = -1
        self.last_use = torch.full(shape, -1.0, device=device)
        self.prev_gap = torch.full(shape, float(NEVER_STEPS), device=device)
        self.use_ema = torch.zeros(len(USE_HALF_LIVES), *shape, device=device)
        self.use_decay = torch.tensor([0.5 ** (1 / h) for h in USE_HALF_LIVES], device=device)[:, None, None]
        self.prob_now = torch.zeros(shape, device=device)
        self.prob_ema = torch.zeros(shape, device=device)
        self.prob_decay = 0.5 ** (1 / PROB_HALF_LIFE)
        self.prompt_frac = torch.zeros(shape, device=device)
        self.prompt_used = torch.zeros(shape, device=device)
        self.since_prompt = 0
        self._init_sequence_state()

    def _init_sequence_state(self) -> None:
        """State of the sequence-profile and near-miss features (also restores it in features saved before it)."""
        shape, device = self.last_use.shape, self.last_use.device
        self.seq_count = torch.zeros(shape, device=device)  # tokens of the current sequence that chose the expert
        self.seq_prob_sum = torch.zeros(shape, device=device)
        self.seq_tokens = 0
        self.last_use_seq = torch.full(shape, -1.0, device=device)  # step of the last use in this sequence
        self.ans_ema = torch.zeros(len(ANSWER_HALF_LIVES), *shape, device=device)
        self.ans_decay = torch.tensor([0.5 ** (1 / h) for h in ANSWER_HALF_LIVES], device=device)[:, None, None]
        self.near_ema = torch.zeros(shape, device=device)
        self.near_decay = 0.5 ** (1 / NEAR_HALF_LIFE)

    def update(self, counts: torch.Tensor, probs: torch.Tensor, prompt_tokens: int | None = None) -> None:
        """One access: `counts [L, E]` (tokens per expert), `probs [L, E]` (router probabilities, the prompt's mean for
        a prefill). `prompt_tokens` marks a prefill access."""
        if not hasattr(self, "seq_count"):
            self._init_sequence_state()
        self.step += 1
        needed = counts > 0
        seen = self.last_use >= 0
        self.prev_gap = torch.where(needed & seen, self.step - self.last_use, self.prev_gap)
        self.last_use = torch.where(needed, torch.full_like(self.last_use, float(self.step)), self.last_use)
        used = needed.float()
        self.use_ema.mul_(self.use_decay).add_((1 - self.use_decay) * used)
        self.prob_now = probs.clone()  # not a view: a saved state would otherwise hold the whole sequence's tensor
        self.prob_ema = self.prob_decay * self.prob_ema + (1 - self.prob_decay) * probs
        if prompt_tokens is not None:
            self.prompt_frac = counts.float() / max(prompt_tokens, 1)
            self.prompt_used = used
            self.since_prompt = 0
            # a new sequence: its profile starts from the prompt
            self.seq_count = counts.float().clone()
            self.seq_prob_sum = probs * prompt_tokens
            self.seq_tokens = prompt_tokens
            self.last_use_seq = torch.where(needed, torch.full_like(self.last_use, float(self.step)),
                                            torch.full_like(self.last_use, -1.0))
            self.ans_ema = torch.zeros_like(self.ans_ema)
        else:
            self.since_prompt += 1
            self.seq_count = self.seq_count + counts.float()
            self.seq_prob_sum = self.seq_prob_sum + probs
            self.seq_tokens += 1
            self.last_use_seq = torch.where(needed, torch.full_like(self.last_use, float(self.step)), self.last_use_seq)
            self.ans_ema = self.ans_decay * self.ans_ema + (1 - self.ans_decay) * used
        near = ((probs > 0) & ~needed).float()  # in the recorded top logits, not chosen
        self.near_ema = self.near_decay * self.near_ema + (1 - self.near_decay) * near

    def features(self, names=None) -> torch.Tensor:
        """`[L, E, len(names)]`: the named features (without capacity), default the base set (`FEATURES`)."""
        if not hasattr(self, "seq_count"):
            self._init_sequence_state()
        names = list(FEATURES[:-1]) if names is None else list(names)
        seen = self.last_use >= 0
        since = torch.where(seen, self.step - self.last_use, torch.full_like(self.last_use, float(NEVER_STEPS)))
        columns = {"since_last": lambda: torch.log1p(since), "never_used": lambda: (~seen).float(),
                   "reuse_gap": lambda: torch.log1p(self.prev_gap), "prob_now": lambda: self.prob_now,
                   "prob_ema_8": lambda: self.prob_ema, "prompt_frac": lambda: self.prompt_frac,
                   "prompt_used": lambda: self.prompt_used,
                   "since_prompt": lambda: torch.full_like(since, math.log1p(self.since_prompt)),
                   "seq_use_frac": lambda: self.seq_count / max(self.seq_tokens, 1),
                   "seq_prob_mean": lambda: self.seq_prob_sum / max(self.seq_tokens, 1),
                   "since_last_in_seq": lambda: torch.log1p(torch.where(
                       self.last_use_seq >= 0, self.step - self.last_use_seq,
                       torch.full_like(self.last_use_seq, float(NEVER_STEPS)))),
                   "rank_now": lambda: self._rank_now() / RANK_OUTSIDE,
                   "near_miss_ema": lambda: self.near_ema}
        for i, h in enumerate(USE_HALF_LIVES):
            columns[f"use_ema_{h}"] = (lambda i=i: self.use_ema[i])
        for i, h in enumerate(ANSWER_HALF_LIVES):
            columns[f"ans_use_ema_{h}"] = (lambda i=i: self.ans_ema[i])
        unknown = [n for n in names if n not in columns]
        if unknown:
            raise ValueError(f"Unknown features {unknown}")
        return torch.stack([columns[n]() for n in names], dim=-1)

    def _rank_now(self) -> torch.Tensor:
        """1-based rank of every expert in the current router probabilities; `RANK_OUTSIDE` if outside the top logits."""
        order = torch.argsort(self.prob_now, dim=-1, descending=True, stable=True)
        rank = torch.empty_like(self.prob_now)
        rank.scatter_(-1, order, torch.arange(1, order.shape[-1] + 1, device=order.device, dtype=rank.dtype)
                      .expand_as(order))
        return torch.where(self.prob_now > 0, rank, torch.full_like(rank, RANK_OUTSIDE))


def with_capacity(features: torch.Tensor, capacities, num_experts: int) -> torch.Tensor:
    """`[L, E, F-1]` stream features -> `[C, L, E, F]`, one copy per cache with its capacity feature."""
    caps = torch.tensor([c / num_experts for c in capacities], device=features.device)
    stacked = features.expand(len(capacities), *features.shape)
    cap_column = caps[:, None, None, None].expand(*stacked.shape[:-1], 1)
    return torch.cat([stacked, cap_column], dim=-1)


# -- the scorer -------------------------------------------------------------------------------------------------------------


class EvictionScorer(nn.Module):
    """Keep score per (layer, expert): higher means keep. MLP over standardized features plus learned embeddings of the
    layer and of the (layer, expert).

    `features`: the input features (names, ending with "capacity"; `FEATURE_SETS`), default the base set.
    `arch`: "shared" (one MLP for every layer), "head" (shared body, one output layer per layer) or "separate" (one MLP
    per layer). Every call scores rows of candidates that all belong to one layer (a decision, or one layer's experts).
    """

    def __init__(self, num_layers: int, num_experts: int, hidden: int = 64, layer_dim: int = 4, expert_dim: int = 8,
                 features=FEATURES, arch: str = "shared"):
        super().__init__()
        features = tuple(features)
        if features[-1] != "capacity":
            raise ValueError("The last feature must be capacity")
        if arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}, got {arch!r}")
        self.num_layers, self.num_experts = num_layers, num_experts
        self.features, self.stream_features, self.arch = features, list(features[:-1]), arch
        self.config = {"num_layers": num_layers, "num_experts": num_experts, "hidden": hidden, "layer_dim": layer_dim,
                       "expert_dim": expert_dim, "features": list(features), "arch": arch}
        self.register_buffer("mean", torch.zeros(len(features)))
        self.register_buffer("std", torch.ones(len(features)))
        self.layer_emb = nn.Embedding(num_layers, layer_dim)
        self.expert_emb = nn.Embedding(num_layers * num_experts, expert_dim)
        nn.init.normal_(self.layer_emb.weight, std=0.1)
        nn.init.normal_(self.expert_emb.weight, std=0.1)
        width = len(features) + layer_dim + expert_dim
        if arch == "separate":
            self.weights = nn.ParameterList()
            for d_in, d_out in ((width, hidden), (hidden, hidden), (hidden, 1)):
                layers = [nn.Linear(d_in, d_out) for _ in range(num_layers)]  # default init, per layer
                self.weights.append(nn.Parameter(torch.stack([m.weight.detach().T for m in layers])))
                self.weights.append(nn.Parameter(torch.stack([m.bias.detach() for m in layers])))
        else:
            self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, 1))
            if arch == "head":  # per-layer output layers, all starting as the shared one
                last = self.mlp[4]
                self.head_w = nn.Parameter(last.weight.detach()[0].repeat(num_layers, 1))
                self.head_b = nn.Parameter(last.bias.detach().repeat(num_layers))
                del self.mlp[4]

    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        with torch.no_grad():
            self.mean.copy_(mean)
            self.std.copy_(std.clamp(min=1e-4))

    def forward(self, features: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """`features [..., n, F]`, `ids [..., n]` = layer * E + expert -> scores `[..., n]`. The n candidates of a row
        belong to one layer (used to pick that layer's weights in the per-layer architectures)."""
        x = (features.float() - self.mean) / self.std
        ids = ids.long()
        parts = [x, self.layer_emb(ids // self.num_experts), self.expert_emb(ids)]
        h = torch.cat(parts, dim=-1)
        if self.arch == "shared":
            return self.mlp(h).squeeze(-1)
        layer = ids[..., 0] // self.num_experts  # [...]: the row's layer
        if self.arch == "head":
            h = self.mlp(h)  # shared body
            return (h * self.head_w[layer][..., None, :]).sum(-1) + self.head_b[layer][..., None]
        w1, b1, w2, b2, w3, b3 = self.weights
        h = F.gelu(torch.einsum("...nf,...fh->...nh", h, w1[layer]) + b1[layer][..., None, :])
        h = F.gelu(torch.einsum("...nf,...fh->...nh", h, w2[layer]) + b2[layer][..., None, :])
        return torch.einsum("...nf,...fh->...nh", h, w3[layer]).squeeze(-1) + b3[layer]

    def scores(self, stream_features: torch.Tensor, capacities) -> torch.Tensor:
        """`[L, E, F-1]` stream features -> `[C, L, E]` keep scores, one row per capacity."""
        x = with_capacity(stream_features, capacities, self.num_experts)
        ids = torch.arange(self.num_layers * self.num_experts, device=x.device).view(self.num_layers, -1)
        return self(x, ids.expand(x.shape[:-1]))


def save_scorer(scorer: EvictionScorer, path: Path, **extra) -> None:
    torch.save({"config": scorer.config, "state": scorer.state_dict(), **extra}, path)


def load_scorer(path: str | Path, device="cpu") -> EvictionScorer:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(saved["config"])  # scorers saved before features / arch were configurable: the base set, shared
    if cfg.pop("context_dim", 0):
        raise ValueError(f"{path} is a scorer with routing context, which is no longer supported")
    scorer = EvictionScorer(**cfg)
    scorer.load_state_dict(saved["state"])
    return scorer.to(device).eval()


# -- cache access with any keep score ---------------------------------------------------------------------------------------


Access = namedtuple("Access", "resident misses candidates evicted")


def _rank_float(keys: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Rank along the last dim by descending key (ties: lower index first); non-candidates rank last."""
    keys = torch.where(candidates, keys.float(), torch.full_like(keys, float("-inf"), dtype=torch.float))
    order = torch.argsort(keys, dim=-1, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(order.shape[-1], device=order.device).expand_as(order))
    return rank


def cache_access(resident: torch.Tensor, counts: torch.Tensor, capacity: torch.Tensor, keys: torch.Tensor) -> Access:
    """`replay.access` with an arbitrary keep score: `resident [C, L, E]`, `counts [L, E]`, `capacity [C, L]`,
    `keys [C, L, E]` (higher = keep). Needed experts are kept first (already resident, then the most used); the remaining
    slots go to the other resident experts by key. Returns the new residency, the misses, the candidates (resident, not
    kept as needed) and how many of them were evicted per cache and layer."""
    counts = counts.expand_as(resident)
    needed = counts > 0
    misses = needed & ~resident
    keep_key = counts + resident.long() * (counts.sum(-1, keepdim=True) + 1)
    keep_needed = needed & (_rank(keep_key, needed) < capacity[..., None])
    candidates = resident & ~keep_needed
    slots_left = capacity - keep_needed.sum(-1)
    keep_others = candidates & (_rank_float(keys, candidates) < slots_left[..., None])
    evicted = candidates.sum(-1) - keep_others.sum(-1)
    return Access(keep_needed | keep_others, misses, candidates, evicted)


# -- replay with collection ---------------------------------------------------------------------------------------------------


def _collect(features, candidates, evicted, next_use, step, capacities, num_experts) -> dict | None:
    """The eviction decisions of this step: per (cache, layer) that evicts, its candidates padded to the largest
    capacity: features, ids, Belady distance (steps until the next use), validity and the number evicted."""
    chosen = evicted > 0  # [C, L]
    if not chosen.any():
        return None
    num_caps, num_layers = evicted.shape
    width = max(capacities)
    order = torch.argsort((~candidates).to(torch.int8), dim=-1, stable=True)[..., :width]  # candidates first
    valid = torch.arange(width, device=order.device) < candidates.sum(-1, keepdim=True)
    full = with_capacity(features, capacities, num_experts)  # [C, L, E, F]
    feats = full.gather(2, order[..., None].expand(*order.shape, full.shape[-1]))
    dist = (next_use - step).clamp(max=NEVER_STEPS).expand(num_caps, -1, -1).gather(2, order)
    ids = torch.arange(num_layers, device=order.device)[None, :, None] * num_experts + order
    out = {"features": feats[chosen].half().cpu(), "ids": ids[chosen].int().cpu(), "dist": dist[chosen].int().cpu(),
           "valid": valid[chosen].cpu(), "evicted": evicted[chosen].short().cpu()}
    return out


@torch.no_grad()
def run_stream(sequences: list[dict], capacities: list[int], policy: str = "learned", num_experts: int = 256,
               scorer: EvictionScorer | None = None, uses=None, collect_rate: float = 0.0, seed: int = 0,
               device="cpu", log_every: int = 0, features=None) -> dict:
    """Replay the traces through one cache per capacity (carried across sequences) under `policy` ("lru", "learned",
    or "belady": keep the soonest next use, the labels' oracle), counting misses like `belady.simulate`; with
    `collect_rate`, also record that share of the decode steps' eviction decisions with Belady labels (`uses`:
    `belady.next_uses`, computed if missing). `features`: the stream features recorded with the decisions; default
    the scorer's (the base set without a scorer)."""
    if policy not in ("lru", "learned", "belady"):
        raise ValueError(f"Unknown policy {policy!r}")
    if policy == "learned" and scorer is None:
        raise ValueError("The learned policy needs a scorer")
    names = list(features) if features is not None else (scorer.stream_features if scorer is not None
                                                           else list(FEATURES[:-1]))
    num_layers, top_k = sequences[0]["answer"].shape[0], sequences[0]["answer"].shape[2]
    num_caps = len(capacities)
    capacity = torch.tensor([min(c, num_experts) for c in capacities], device=device)[:, None]
    capacity = capacity.expand(num_caps, num_layers).contiguous()
    resident = torch.zeros(num_caps, num_layers, num_experts, dtype=torch.bool, device=device)
    feats = StreamFeatures(num_layers, num_experts, device)
    collect = collect_rate > 0
    track = collect or policy == "belady"  # next uses are needed
    if track:
        per_sequence, first = uses if uses is not None else next_uses(pairs(sequences), num_experts)
        next_use = first.to(device)
        generator = torch.Generator().manual_seed(seed)
    decode_misses = torch.zeros(num_caps, num_layers, dtype=torch.long, device=device)
    prefill_misses = torch.zeros_like(decode_misses)
    decode_tokens = prompts = 0
    collected = []

    def keys():
        if policy == "lru":
            return feats.last_use.expand(num_caps, -1, -1)
        if policy == "belady":
            return (-next_use.float()).expand(num_caps, -1, -1)
        return scorer.scores(feats.features(names), capacities)

    for i, seq in enumerate(sequences):
        prompt, answer = seq["prompt"].to(device).long(), seq["answer"].to(device).long()
        logits, index = seq["logits"].to(device), seq["index"].to(device)
        prompt_len = prompt.shape[1]
        if prompt_len:
            prompts += 1
            counts = expert_counts(prompt, num_experts)
            feats.update(counts, dense_probs(logits[:, :prompt_len], index[:, :prompt_len], num_experts).mean(1),
                         prompt_tokens=prompt_len)
            if track:
                next_use.scatter_(1, prompt.reshape(num_layers, -1), per_sequence[i][0].to(device).long())
            result = cache_access(resident, counts, capacity, keys())
            resident = result.resident
            prefill_misses += result.misses.sum(-1)
        answer_counts = expert_counts(answer[:, :, None, :], num_experts)
        answer_probs = dense_probs(logits[:, prompt_len:], index[:, prompt_len:], num_experts)
        answer_next = per_sequence[i][1].to(device).long() if track else None
        for t in range(answer.shape[1]):
            feats.update(answer_counts[:, t], answer_probs[:, t])
            if track:
                next_use.scatter_(1, answer[:, t], answer_next[:, t])
            result = cache_access(resident, answer_counts[:, t], capacity, keys())
            if collect and torch.rand((), generator=generator).item() < collect_rate:
                group = _collect(feats.features(names), result.candidates, result.evicted, next_use, feats.step,
                                 capacities, num_experts)
                if group is not None:
                    collected.append(group)
            resident = result.resident
            decode_misses += result.misses.sum(-1)
        decode_tokens += answer.shape[1]
        if log_every and (i + 1) % log_every == 0:
            rate = decode_misses.sum(-1).double() / max(decode_tokens * top_k * num_layers, 1)
            print(f"  {policy}: {i + 1}/{len(sequences)} sequences, decode miss rate "
                  + ", ".join(f"cap {c}: {r:.4f}" for c, r in zip(capacities, rate.tolist())), flush=True)
    out = {"capacities": list(capacities), "decode_misses": decode_misses.cpu(), "prefill_misses": prefill_misses.cpu(),
           "decode_tokens": decode_tokens, "prompts": prompts, "top_k": top_k}
    if collect:
        out["data"] = concat(collected)
    return out


def concat(groups: list[dict]) -> dict | None:
    groups = [g for g in groups if g is not None]
    if not groups:
        return None
    return {k: torch.cat([g[k] for g in groups]) for k in groups[0]}


# -- training ---------------------------------------------------------------------------------------------------------------


def normalization(data: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std of every feature over the valid candidates."""
    x = data["features"][data["valid"]].float()
    return x.mean(0), x.std(0)


def listwise_loss(scores, dist, valid, evicted, aux_weight: float = 0.1):
    """Per decision: -log(probability of evicting a Belady-optimal candidate), eviction probability = softmax(-score)
    over the valid candidates; optimal = next use at least as far as the `evicted`-th farthest (so ties count). Plus
    `aux_weight` x smooth-L1 of the score against -log(1 + distance). Returns `(loss, accuracy)`: accuracy = share of
    decisions whose lowest-scored candidate is optimal."""
    neg_inf = torch.finfo(scores.dtype).min
    dist = dist.float()
    sorted_dist = torch.where(valid, dist, torch.full_like(dist, -1.0)).sort(dim=-1, descending=True).values
    threshold = sorted_dist.gather(-1, (evicted.long() - 1).clamp(min=0)[:, None])
    optimal = valid & (dist >= threshold)
    evict_logits = torch.where(valid, -scores, torch.full_like(scores, neg_inf))
    log_total = torch.logsumexp(evict_logits, dim=-1)
    log_optimal = torch.logsumexp(torch.where(optimal, evict_logits, torch.full_like(scores, neg_inf)), dim=-1)
    loss = (log_total - log_optimal).mean()
    if aux_weight:
        target = -torch.log1p(dist)
        loss = loss + aux_weight * F.smooth_l1_loss(scores[valid], target[valid])
    choice = evict_logits.argmax(-1)
    accuracy = optimal.gather(-1, choice[:, None]).float().mean()
    return loss, accuracy


def train_scorer(scorer: EvictionScorer, data: dict, epochs: int = 3, batch_size: int = 512, lr: float = 1e-3,
                 aux_weight: float = 0.1, val_fraction: float = 0.05, seed: int = 0, device="cpu",
                 log=print) -> list[dict]:
    """Fit the scorer on recorded decisions (a random `val_fraction` held out). Returns per-epoch metrics."""
    scorer.to(device).train()
    n = data["dist"].shape[0]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    num_val = max(1, int(n * val_fraction)) if n > 1 else 0
    val_idx, train_idx = perm[:num_val], perm[num_val:]
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=1e-4)

    def batch(idx):
        return [data[k][idx].to(device) for k in ("features", "ids", "dist", "valid", "evicted")]

    history = []
    for epoch in range(epochs):
        order = train_idx[torch.randperm(len(train_idx), generator=g)]
        total, acc, count = 0.0, 0.0, 0
        for start in range(0, len(order), batch_size):
            feats, ids, dist, valid, evicted = batch(order[start:start + batch_size])
            loss, accuracy = listwise_loss(scorer(feats, ids), dist, valid, evicted, aux_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(ids)
            acc += accuracy.item() * len(ids)
            count += len(ids)
        row = {"epoch": epoch, "train_loss": total / max(count, 1), "train_accuracy": acc / max(count, 1)}
        if num_val:
            scorer.eval()
            with torch.no_grad():
                vl, va, vc = 0.0, 0.0, 0
                for start in range(0, num_val, batch_size):
                    feats, ids, dist, valid, evicted = batch(val_idx[start:start + batch_size])
                    loss, accuracy = listwise_loss(scorer(feats, ids), dist, valid, evicted, aux_weight)
                    vl += loss.item() * len(ids)
                    va += accuracy.item() * len(ids)
                    vc += len(ids)
            row.update(val_loss=vl / vc, val_accuracy=va / vc)
            scorer.train()
        history.append(row)
        log(f"    epoch {epoch}: " + ", ".join(f"{k} {v:.4f}" for k, v in row.items() if k != "epoch"))
    scorer.eval()
    return history
