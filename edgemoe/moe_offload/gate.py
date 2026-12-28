"""Cache-aware router: routes each token from its hidden state and the layer's current expert residency.

`attach_gate()` in `patch.py` swaps it in for each MoE block's `gate`, which leaves the block's forward unchanged.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


GATE_TYPES = ("linear", "token_scaled", "factored")
# the "stand_in" bonus and its ablations, each without one part: -> (gained, lost), the halves of `stand_in_shift` it has
STAND_IN_BONUSES = {"stand_in": (True, True), "stand_in_no_d": (True, True), "stand_in_no_gained": (False, True),
                    "stand_in_no_lost": (True, False), "stand_in_only_gained": (True, False),
                    "stand_in_only_lost": (False, True)}
NO_DIAG_BONUSES = ("stand_in_no_d", "stand_in_only_gained", "stand_in_only_lost")  # no bonus_diag: it stays 0
BONUS_TYPES = ("full", "diag", "diag_lowrank", *STAND_IN_BONUSES)
LOW_RANK_BONUSES = ("diag_lowrank", *STAND_IN_BONUSES)  # the types with bonus_u and bonus_v
# per-token features the factored gate can scale its cache bonus with (all computed from the original router's
# logits and the residency, detached)
FEATURES = ("margin_to_cached", "weakest_weight", "misses_in_topk", "topm_entropy", "gap")
DEFAULT_FEATURES = ("margin_to_cached", "weakest_weight", "misses_in_topk", "topm_entropy")
FEATURE_TOP_M = 16  # experts considered by `topm_entropy`
CANDIDATE_TOP_M = 16  # the token's candidates in the "stand_in" bonus
MARGIN_CAP = 20.0  # `margin_to_cached` when no cached expert lies outside the top-k
# softplus(SOFTPLUS_INV_ONE) == 1: scaled gates start with a scale of exactly 1
SOFTPLUS_INV_ONE = math.log(math.e - 1)


def stand_in_shift(hidden_logits: torch.Tensor, resident: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                   gained: bool = True, lost: bool = True):
    """Moves score from the experts a token wants but that are not cached to cached candidates that can replace them.

    Among the token's `CANDIDATE_TOP_M` best experts by the original router's logits, each uncached expert i gives
    `want_i * S[j, i]` to every cached one j: i loses what the j gain, so the shift sums to 0. `want_i = p_i / p_top1` is
    how much the token wants i before any cache bonus (detached), `S = max(u @ v.T, 0)` how well j stands in for i.
    Experts outside the candidates neither give nor receive. For ablations, `gained=False` leaves out what the cached
    experts gain and `lost=False` what the uncached ones lose (the shift then no longer sums to 0).

    `hidden_logits [..., T, E]`, `resident` float broadcastable to it, `u`, `v` `[..., E, rank]` -> `[..., T, E]`.
    """
    logits = hidden_logits.detach().float()
    values, index = logits.topk(min(CANDIDATE_TOP_M, logits.shape[-1]), dim=-1)
    zeros = torch.zeros_like(logits)
    want = zeros.scatter(-1, index, torch.exp(values - values[..., :1]))
    missing = want * (1.0 - resident)
    cached = zeros.scatter(-1, index, 1.0) * resident
    s = (u @ v.transpose(-1, -2)).clamp(min=0.0)  # at u = 0 clamp still passes gradients, so training can start
    if not lost:
        return cached * (missing @ s.transpose(-1, -2))
    if not gained:
        return -missing * (cached @ s)
    return cached * (missing @ s.transpose(-1, -2)) - missing * (cached @ s)


def gate_config(
    gate_type: str = "linear",
    bonus: str = "diag_lowrank",
    bonus_rank: int = 8,
    scale_features=DEFAULT_FEATURES,
    scale_hidden: bool = False,
) -> dict:
    """The canonical description of a gate (what checkpoints store and `attach_gate` compares).

    Only the factored gate is configurable; the other types have fixed structure.
    """
    if gate_type not in GATE_TYPES:
        raise ValueError(f"gate_type must be one of {GATE_TYPES}, got {gate_type!r}")
    if gate_type == "linear":
        return {"gate_type": "linear", "bonus": "full", "bonus_rank": 0, "scale_features": [], "scale_hidden": False}
    if gate_type == "token_scaled":
        return {
            "gate_type": "token_scaled",
            "bonus": "full",
            "bonus_rank": 0,
            "scale_features": ["gap"],
            "scale_hidden": True,
        }
    if bonus not in BONUS_TYPES:
        raise ValueError(f"bonus must be one of {BONUS_TYPES}, got {bonus!r}")
    unknown = [f for f in scale_features if f not in FEATURES]
    if unknown:
        raise ValueError(f"Unknown scale features {unknown}; available: {FEATURES}")
    if len(set(scale_features)) != len(scale_features):
        raise ValueError(f"Duplicate scale features in {list(scale_features)}")
    return {
        "gate_type": "factored",
        "bonus": bonus,
        "bonus_rank": bonus_rank if bonus in LOW_RANK_BONUSES else 0,
        "scale_features": list(scale_features),
        "scale_hidden": bool(scale_hidden),
    }


def router_routing(router: nn.Module) -> dict:
    """How `router` turns its probabilities into expert weights, as `CacheAwareRouter` attributes.

    - Qwen-style routers (`Qwen3_5MoeTopKRouter`, ...): softmax -> top-k -> renormalize (or not, with
      `norm_topk_prob=False`), logits in the model dtype.
    - DeepSeek-V2 routers (`DeepseekV2TopkRouter`, recognized by `routed_scaling_factor` and `topk_method`): logits in
      fp32, softmax -> unsorted top-k (greedy) -> times `routed_scaling_factor`, no renormalization.
    """
    if hasattr(router, "topk_method"):
        if router.topk_method != "greedy":
            raise NotImplementedError(f"Router top-k method {router.topk_method!r} (only 'greedy' is supported)")
        # unsorted top-k as in the router: the experts' outputs are then summed in the same order (bf16 rounding)
        return {"renormalize": False, "routed_scaling": float(router.routed_scaling_factor), "logits_fp32": True,
                "sorted_topk": False}
    return {"renormalize": bool(getattr(router, "norm_topk_prob", True)), "routed_scaling": 1.0, "logits_fp32": False,
            "sorted_topk": True}


class CacheAwareRouter(nn.Module):
    """Drop-in replacement for a softmax -> top-k router: with renormalized weights such as `Qwen3_5MoeTopKRouter`, or
    with scaled, unnormalized weights and fp32 logits such as `DeepseekV2TopkRouter` (see `router_routing`).

    For each token:

        logits = hidden_state @ w_hidden.T  +  scale * bonus(residency)

    `w_hidden` holds the original router's weights (frozen by default). `bonus` gives each expert an amount that
    depends on which experts are cached; `scale` is one non-negative number per token for how strongly that token
    follows the cache. Selection and weights then follow the base router: softmax, top-k, renormalize. Every gate
    type starts as an exact no-op (zero bonus), so an untrained gate is the original router.

    `gate_type`:
    - `"linear"`: `bonus = residency @ w_residency.T` (full matrix), `scale = 1`.
    - `"token_scaled"`: the same bonus, `scale = softplus(hidden_state @ scale_hidden + scale_gap * gap + scale_bias)`
      with `gap` the original router's logit margin between its k-th and (k+1)-th expert.
    - `"factored"`: configurable.
        bonus `"full"`:         residency @ w_residency.T
        bonus `"diag"`:         residency * bonus_diag                  (each cached expert its own bonus)
        bonus `"diag_lowrank"`: residency * bonus_diag + (residency @ bonus_v) @ bonus_u.T   (rank `bonus_rank`)
        bonus `"stand_in"`:     residency * bonus_diag + `stand_in_shift(...)`: score moves from uncached experts the
                                token wants to cached candidates that can replace them (rank `bonus_rank`)
        bonus `"stand_in_no_d"`, `"stand_in_no_gained"`, `"stand_in_no_lost"`: ablations of `"stand_in"` without that part
        bonus `"stand_in_only_gained"`, `"stand_in_only_lost"`: that half of the shift and no bonus_diag
        scale: softplus(standardized(features) @ scale_weights [+ hidden_state @ scale_hidden] + scale_bias),
               or 1 with no features and no hidden term. Features (see `FEATURES`):
          margin_to_cached  original k-th logit minus the best cached expert outside the top-k (can a miss be avoided
                            cheaply?), capped at `MARGIN_CAP` when there is none
          weakest_weight    smallest of the k renormalized routing weights (how much does a swap change the output?)
          misses_in_topk    fraction of the original top-k that is not cached (how much is there to gain?)
          topm_entropy      entropy of the top-`FEATURE_TOP_M` logits' softmax, normalized (how undecided is the
                            router locally?)
          gap               original k-th minus (k+1)-th logit
        Features are standardized with per-layer `feature_mean` / `feature_std` (see `set_feature_stats`).

    Where the residency comes from, in order of precedence:
    1. the `residency` argument of `forward`
    2. the runtime's per-token masks while it is in mask mode (training, see `OffloadRuntime.mask_mode`)
    3. the runtime's live cache (`ExpertResidency`), during normal generation
    In the runtime's teacher mode the gate ignores residency and routes like the original router.

    Linked to its runtime by `attach_gate()` through `_edgemoe_runtime` and `_edgemoe_layer`, like the experts.
    """

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int, gate_type: str = "linear", dtype=None,
                 device=None, **options):
        super().__init__()
        self.config = gate_config(gate_type, **options)
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate_type = gate_type
        # how the selected experts' weights are formed, as in the replaced router (`router_routing`); not part of
        # `config`: they come from the model, not from the gate's training settings
        self.renormalize = True
        self.routed_scaling = 1.0
        self.logits_fp32 = False
        self.sorted_topk = True
        f32 = {"dtype": torch.float32, "device": device}

        self.w_hidden = nn.Parameter(
            torch.zeros(num_experts, hidden_dim, dtype=dtype, device=device), requires_grad=False
        )
        bonus = self.config["bonus"]
        if bonus == "full":
            self.w_residency = nn.Parameter(torch.zeros(num_experts, num_experts, **f32))
        elif bonus in NO_DIAG_BONUSES:
            self.register_buffer("bonus_diag", torch.zeros(num_experts, **f32))  # stays 0
        else:
            self.bonus_diag = nn.Parameter(torch.zeros(num_experts, **f32))
        if bonus in LOW_RANK_BONUSES:
            rank = self.config["bonus_rank"]
            # u starts at zero (so the bonus does too); v is random so u receives gradients from the first step
            self.bonus_u = nn.Parameter(torch.zeros(num_experts, rank, **f32))
            self.bonus_v = nn.Parameter(torch.randn(num_experts, rank, **f32) / math.sqrt(num_experts))

        if gate_type == "token_scaled":
            self.scale_hidden = nn.Parameter(torch.zeros(hidden_dim, **f32))
            self.scale_gap = nn.Parameter(torch.zeros((), **f32))
            self.scale_bias = nn.Parameter(torch.full((), SOFTPLUS_INV_ONE, **f32))
        elif gate_type == "factored" and self.has_scale:
            num_features = len(self.config["scale_features"])
            self.scale_weights = nn.Parameter(torch.zeros(num_features, **f32))
            self.scale_bias = nn.Parameter(torch.full((), SOFTPLUS_INV_ONE, **f32))
            if self.config["scale_hidden"]:
                self.scale_hidden = nn.Parameter(torch.zeros(hidden_dim, **f32))
            self.register_buffer("feature_mean", torch.zeros(num_features, **f32))
            self.register_buffer("feature_std", torch.ones(num_features, **f32))
        self._edgemoe_runtime = None
        self._edgemoe_layer = None
        # decode graphs (see `_DecodeGraph`): off unless `attach_gate(..., decode_graphs=True)`
        self.decode_graphs = False
        self._decode_graph = None
        self.graph_replays = 0  # decode steps served by the graph, to check that it was really used

    def _apply(self, fn, *args, **kwargs):
        # `.to()`, `.cuda()`, ... may move parameters to new memory, which a captured graph would not see
        self.drop_decode_graph()
        return super()._apply(fn, *args, **kwargs)

    def drop_decode_graph(self) -> None:
        """Forget the captured graph; the next qualifying decode step captures a new one."""
        self._decode_graph = None

    @property
    def has_scale(self) -> bool:
        return self.gate_type == "token_scaled" or bool(self.config["scale_features"] or self.config["scale_hidden"])

    @classmethod
    def from_router(cls, router: nn.Module, gate_type: str = "linear", **options) -> "CacheAwareRouter":
        """Copy `router`'s weights into `w_hidden`; the bonus starts at zero, so routing is unchanged."""
        num_experts, hidden_dim = router.weight.shape
        gate = cls(
            hidden_dim,
            num_experts,
            router.top_k,
            gate_type=gate_type,
            dtype=router.weight.dtype,
            device=router.weight.device,
            **options,
        )
        for name, value in router_routing(router).items():
            setattr(gate, name, value)
        with torch.no_grad():
            gate.w_hidden.copy_(router.weight)
        return gate

    def residency_parameters(self) -> list[nn.Parameter]:
        """Every parameter except `w_hidden`: what training updates (unless it also trains `w_hidden`)."""
        return [p for name, p in self.named_parameters() if name != "w_hidden"]

    def keep_teacher_copy(self) -> None:
        """Store a frozen copy of `w_hidden` for teacher mode, needed before training `w_hidden` itself."""
        self.register_buffer("w_hidden_teacher", self.w_hidden.detach().clone(), persistent=False)

    def set_constant_bonus(self, beta: float) -> None:
        """Training-free baseline: add `beta` to the logit of every resident expert, nothing else."""
        with torch.no_grad():
            if self.config["bonus"] == "full":
                self.w_residency.copy_(beta * torch.eye(self.num_experts, device=self.w_residency.device))
            else:
                self.bonus_diag.fill_(beta)
                if self.config["bonus"] in LOW_RANK_BONUSES:
                    self.bonus_u.zero_()

    def set_feature_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Per-layer standardization of the scale features (factored gate), e.g. measured on training data."""
        with torch.no_grad():
            self.feature_mean.copy_(mean)
            self.feature_std.copy_(std.clamp(min=1e-6))

    # -- pieces of the forward -------------------------------------------------------------------------------------

    def _residency(self, num_tokens: int, device) -> torch.Tensor:
        runtime = self._edgemoe_runtime
        if runtime.masks is not None:
            masks = runtime.masks[self._edgemoe_layer]
            if masks.dim() == 2 and masks.shape[0] != num_tokens:
                raise ValueError(f"Mask mode has masks for {masks.shape[0]} tokens, the gate got {num_tokens}")
            return masks.to(device)
        return runtime.residency.residency(self._edgemoe_layer).to(device)

    def bonus(self, residency: torch.Tensor, hidden_logits: torch.Tensor | None = None) -> torch.Tensor:
        """Per-expert bonus from the residency (`[E]` or `[T, E]` float) -> same shape. The "stand_in" bonus also needs
        the original router's logits `[T, E]` and is always per token."""
        kind = self.config["bonus"]
        if kind == "full":
            return F.linear(residency, self.w_residency)
        out = residency * self.bonus_diag
        if kind == "diag_lowrank":
            out = out + (residency @ self.bonus_v) @ self.bonus_u.T
        elif kind in STAND_IN_BONUSES:
            if hidden_logits is None:
                raise ValueError("The stand_in bonus needs the original router's logits")
            out = out + stand_in_shift(hidden_logits, residency, self.bonus_u, self.bonus_v, *STAND_IN_BONUSES[kind])
        return out

    def token_scale(self, hidden_states: torch.Tensor, hidden_logits: torch.Tensor) -> torch.Tensor:
        """`[num_tokens, 1]` scale of the token-scaled gate."""
        top = hidden_logits.detach().float().topk(self.top_k + 1, dim=-1).values
        gap = top[:, -2] - top[:, -1]  # margin between the original k-th and (k+1)-th expert
        pre = hidden_states.float() @ self.scale_hidden + self.scale_gap * gap + self.scale_bias
        return F.softplus(pre)[:, None]

    def features(self, hidden_logits: torch.Tensor, resident: torch.Tensor) -> torch.Tensor:
        """Raw (unstandardized) scale features, `[num_tokens, len(scale_features)]`, detached."""
        logits = hidden_logits.detach().float()
        num_tokens, k = logits.shape[0], self.top_k
        resident = resident.bool().expand(num_tokens, -1)
        top_m = min(FEATURE_TOP_M, self.num_experts)  # fewer only for models with fewer than 16 experts
        top_vals, top_idx = logits.topk(min(max(top_m, k + 1), self.num_experts), dim=-1)
        columns = []
        for name in self.config["scale_features"]:
            if name == "gap":
                value = top_vals[:, k - 1] - top_vals[:, k]
            elif name == "weakest_weight":
                value = F.softmax(top_vals[:, :k], dim=-1)[:, -1]  # = the k-th renormalized routing weight
            elif name == "misses_in_topk":
                value = (~resident.gather(1, top_idx[:, :k])).float().mean(-1)
            elif name == "topm_entropy":
                p = F.softmax(top_vals[:, :top_m], dim=-1)
                value = -(p * p.clamp(min=1e-12).log()).sum(-1) / math.log(top_m)
            else:  # margin_to_cached
                in_topk = torch.zeros_like(resident).scatter_(1, top_idx[:, :k], True)
                alternatives = torch.where(resident & ~in_topk, logits, float("-inf"))
                margin = top_vals[:, k - 1] - alternatives.max(-1).values
                value = torch.nan_to_num(margin, posinf=MARGIN_CAP).clamp(max=MARGIN_CAP)
            columns.append(value)
        return torch.stack(columns, dim=-1)

    def factored_scale(self, hidden_states, hidden_logits, resident):
        """`([num_tokens, 1] scale or None, raw features or None)` of the factored gate."""
        if not self.has_scale:
            return None, None
        pre = self.scale_bias.expand(hidden_states.shape[0])
        raw = None
        if self.config["scale_features"]:
            raw = self.features(hidden_logits, resident)
            pre = pre + ((raw - self.feature_mean) / self.feature_std) @ self.scale_weights
        if self.config["scale_hidden"]:
            pre = pre + hidden_states.float() @ self.scale_hidden
        return F.softplus(pre)[:, None], raw

    def _route(self, hidden_states: torch.Tensor, residency: torch.Tensor | None):
        """One routing step on `[num_tokens, hidden_dim]`: `(router_logits, router_scores, router_indices, scale,
        raw_features)`. Reads only tensors that are updated in place (weights, the cache's residency), so a decode
        graph can capture it."""
        runtime = self._edgemoe_runtime
        scale, raw_features = None, None
        if runtime is not None and runtime.teacher:
            # the original router: frozen hidden weights, no residency term
            router_logits = self._hidden_logits(hidden_states, getattr(self, "w_hidden_teacher", self.w_hidden))
        else:
            if residency is None:
                residency = self._residency(hidden_states.shape[0], hidden_states.device)
            hidden_logits = self._hidden_logits(hidden_states, self.w_hidden)
            residency_logits = self.bonus(residency.to(torch.float32), hidden_logits)
            if self.gate_type == "token_scaled":
                scale = self.token_scale(hidden_states, hidden_logits)
            elif self.gate_type == "factored":
                scale, raw_features = self.factored_scale(hidden_states, hidden_logits, residency > 0.5)
            if scale is not None:
                residency_logits = scale * residency_logits
            # add in fp32, then return to the model dtype: with a zero bonus this is bit-identical to the original
            # router
            router_logits = (hidden_logits.float() + residency_logits).to(hidden_logits.dtype)

        router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1, sorted=self.sorted_topk)
        if self.renormalize:
            router_top_value /= router_top_value.sum(dim=-1, keepdim=True)
        if self.routed_scaling != 1.0:
            router_top_value = router_top_value * self.routed_scaling
        router_scores = router_top_value.to(router_logits.dtype)
        return router_logits, router_scores, router_indices, scale, raw_features

    def _hidden_logits(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.logits_fp32:
            return F.linear(hidden_states.float(), weight.float())
        return F.linear(hidden_states, weight)

    def _graph_applies(self, hidden_states: torch.Tensor, residency: torch.Tensor | None) -> bool:
        """Whether this step can run as a decode graph: one token of inference with the live cache on the same GPU.
        Everything else (prefill, training, teacher and mask modes, recording) takes the eager path."""
        runtime = self._edgemoe_runtime
        return (
            self.decode_graphs
            and residency is None
            and hidden_states.shape[0] == 1
            and hidden_states.is_cuda
            and runtime is not None
            and not runtime.teacher
            and runtime.masks is None
            and runtime.record is None
            and runtime.residency.resident.device == hidden_states.device
            and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
        )

    def forward(self, hidden_states: torch.Tensor, residency: torch.Tensor | None = None):
        """Returns `(router_logits, router_scores, router_indices)` like the base router.

        `residency` is `[num_experts]` (shared by all tokens) or `[num_tokens, num_experts]` (one per token), bool or
        float.
        """
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        if self._graph_applies(hidden_states, residency):
            graph = self._decode_graph
            if graph is None or graph.key != (hidden_states.device, hidden_states.dtype):
                graph = self._decode_graph = _DecodeGraph(self, hidden_states)
            self.graph_replays += 1
            return graph(hidden_states)

        router_logits, router_scores, router_indices, scale, raw_features = self._route(hidden_states, residency)
        runtime = self._edgemoe_runtime
        if runtime is not None and runtime.record is not None:
            # keyed by layer, so a recomputation under gradient checkpointing overwrites rather than duplicates
            entry = {"logits": router_logits, "indices": router_indices}
            if scale is not None:
                entry["scale"] = scale.detach()
            if raw_features is not None:
                entry["features"] = raw_features
            runtime.record[self._edgemoe_layer] = entry
        return router_logits, router_scores, router_indices


class _DecodeGraph:
    """A CUDA graph of one gate's routing step for a single token (decode), replayed instead of ~30 eager launches.

    Capture records the kernels of `CacheAwareRouter._route` with fixed memory addresses: its own input buffer, the
    gate's parameters and the cache's residency row (both updated in place, so every replay sees their current
    values), and output buffers that each replay overwrites. A step copies the token's hidden state into the input
    buffer and replays the graph: one CPU submission. The outputs stay valid only until the same gate's next step,
    which is enough for the MoE block that consumes them right away.
    """

    def __init__(self, gate: CacheAwareRouter, hidden_states: torch.Tensor):
        device = hidden_states.device
        self.key = (device, hidden_states.dtype)
        self.input = hidden_states.detach().clone()
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(2):  # warm up outside the capture: cuBLAS handles and workspaces, lazy initialization
                gate._route(self.input, None)
        current.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = gate._route(self.input, None)[:3]

    def __call__(self, hidden_states: torch.Tensor):
        self.input.copy_(hidden_states)
        self.graph.replay()
        return self.outputs
