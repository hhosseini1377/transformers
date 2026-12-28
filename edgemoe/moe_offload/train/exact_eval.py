"""Exact closed-loop evaluation: decode token by token, every routing decision under the cache its own past choices left.

`GateTrainer.evaluate` approximates this: it routes a whole answer under the starting cache, replays those choices to get
every token's residency, and routes once more under it. Here nothing is approximated, which methods whose routing
feeds back on the cache at every token (CECAR) need.

Several methods run at once as rows of one batch: row 0 is the original model (the KL reference), each other row is one
method with its own routing, KV cache and expert cache. All rows read the same (reference) tokens. Reference and
methods share the same kernels and batch, so a method that routes like the original has a KL of 0 up to rounding.

The cache rules are those of `replay.py`: one cache per layer, carried across sequences, the prompt is one access, needed
experts are kept first. A layer's cache at token t depends only on its choices before t, so the caches of all layers are
updated together after each token.

Methods (dicts): `name`, `kind` and
    original                                        original routers
    bias      bias (one value per layer), lam       fixed bonus lam * bias for cached experts
    gate      checkpoint                            a trained factored gate
    cecar     beta, tau, cecar_scorer, [variant]   CECAR (train/cecar.py); cecar_scorer "lru": its LRU ablation
Cache rules (`rules`): "carry" (ours, above) or "authors" (CECAR's evaluation): every prompt starts with empty caches, is
routed by the original router and does not touch them. `generate` lets every method write its own answer.

`scorer`: our learned eviction policy (a scorer.pt) for the first three kinds; LRU without it.

Options of the first three kinds, not used in training (defaults: the method as trained):
    tau             CECAR's pruning rule on this method's routing: while decoding, selected experts ranked beyond `tau`
                    are dropped, not replaced, unless they are cached
    theta           instead of `tau`: an uncached expert is loaded only if its mixing weight (a share of the top-k for
                    models that renormalize them) is at least theta; the top-ranked expert always runs
    original_prompt the prompt is routed by the original router (as CECAR does), the bonus applies while decoding only
    original_weights the bonus only selects the experts; their mixing weights come from the original logits (as CECAR)
    selector        a trained τ selector (selector.pt or a selector_joint checkpoint): `tau` chosen per token and layer
                    (the most likely τ) from the method's routing and cache, same rule as `tau`
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..gate import LOW_RANK_BONUSES, STAND_IN_BONUSES, CacheAwareRouter, router_routing, stand_in_shift
from ..selector import load_selector, runs as selector_runs, selector_inputs
from .cecar import CecarCaches, LruScores, cecar_select, load_cecar
from .eviction_replay import LearnedReplay, router_probs
from .losses import kl_per_position
from .replay import CacheState, access, expert_counts


KINDS = ("original", "bias", "gate", "cecar")


def sample(logits: torch.Tensor, temperature: float, top_p: float, generator: torch.Generator) -> torch.Tensor:
    """One token per row of `logits [R, V]`: nucleus sampling, or greedy with temperature 0."""
    if temperature <= 0:
        return logits.argmax(-1)
    probs, order = F.softmax(logits.float() / temperature, dim=-1).sort(-1, descending=True)
    probs = torch.where(probs.cumsum(-1) - probs > top_p, 0.0, probs)  # keep the token that crosses top_p
    return order.gather(-1, torch.multinomial(probs, 1, generator=generator))[:, 0]


class _Gates:
    """The stacked parameters of one layer's factored gates, one per method (a zero or fixed bonus for the plain ones)."""

    def __init__(self, states: list[dict | float], num_experts: int, hidden_dim: int, top_k: int, device):
        gates = [s for s in states if isinstance(s, dict)]
        config = dict(gates[0]["config"]) if gates else {"gate_type": "factored"}
        for s in gates:
            if s["config"] != gates[0]["config"]:
                raise ValueError("All gates evaluated together need the same structure")
            if s.get("w_hidden") is not None:
                raise NotImplementedError("Gates with trained hidden weights are not supported")
        if config["gate_type"] != "factored" or config.get("bonus", "diag_lowrank") not in ("diag", *LOW_RANK_BONUSES) \
                or config.get("scale_hidden"):
            raise NotImplementedError(f"Only factored diag, diag_lowrank or stand_in gates without scale_hidden, got {config}")
        with torch.device("meta"):  # only its feature code is used
            self.proto = CacheAwareRouter(hidden_dim, num_experts, top_k, **config)
        rank = self.proto.config["bonus_rank"]
        num_features = len(self.proto.config["scale_features"])
        zeros = {"bonus_diag": torch.zeros(num_experts), "bonus_u": torch.zeros(num_experts, rank),
                 "bonus_v": torch.zeros(num_experts, rank), "scale_weights": torch.zeros(num_features),
                 "scale_bias": torch.zeros(()), "feature_mean": torch.zeros(num_features),
                 "feature_std": torch.ones(num_features)}
        # gates without a low-rank part (diag) or without scale features lack those tensors: zeros, unused
        rows = [{**zeros, **s} if isinstance(s, dict) else {**zeros, "bonus_diag": torch.full((num_experts,), float(s))}
                for s in states]
        self.p = {name: torch.stack([r[name].float().cpu() for r in rows]).to(device) for name in zeros}
        self.fixed = torch.tensor([not isinstance(s, dict) for s in states], device=device)
        self.any_gate = bool(gates) and num_features > 0

    def __call__(self, hidden_logits: torch.Tensor, resident: torch.Tensor) -> torch.Tensor:
        """`hidden_logits [m, T, E]`, `resident [m, E]` -> the gated logits."""
        p = self.p
        r = resident.float()
        kind = self.proto.config["bonus"]
        if kind in STAND_IN_BONUSES:
            bonus = (r * p["bonus_diag"])[:, None] + stand_in_shift(hidden_logits, r[:, None], p["bonus_u"], p["bonus_v"],
                                                                    *STAND_IN_BONUSES[kind])
        else:
            bonus = (r * p["bonus_diag"] + torch.einsum("me,mef,mgf->mg", r, p["bonus_v"], p["bonus_u"]))[:, None]
        scale = torch.ones(*hidden_logits.shape[:2], 1, device=r.device)
        if self.any_gate:
            m, t, e = hidden_logits.shape
            raw = self.proto.features(hidden_logits.reshape(-1, e), resident[:, None].expand(m, t, e).reshape(-1, e))
            raw = (raw.view(m, t, -1) - p["feature_mean"][:, None]) / p["feature_std"][:, None]
            pre = (raw * p["scale_weights"][:, None]).sum(-1) + p["scale_bias"][:, None]
            scale = torch.where(self.fixed[:, None, None], scale, F.softplus(pre)[..., None])
        return (hidden_logits.float() + scale * bonus).to(hidden_logits.dtype)


class _Router(nn.Module):
    """Replaces one MoE block's router during the evaluation: routes row 0 as the original, the others per method."""

    def __init__(self, evaluator, layer: int, router: nn.Module, gates: _Gates | None):
        super().__init__()
        self.evaluator, self.layer, self.gates = [evaluator], layer, gates  # in a list: not a submodule
        self.weight = router.weight
        self.top_k = router.top_k
        self.routing = router_routing(router)

    def forward(self, hidden_states: torch.Tensor):
        ev = self.evaluator[0]
        rows = ev.num_rows
        h = hidden_states.reshape(-1, hidden_states.shape[-1])
        if self.routing["logits_fp32"]:
            z = F.linear(h.float(), self.weight.float())
        else:
            z = F.linear(h, self.weight)
        z = z.view(rows, -1, z.shape[-1]).to(ev.device)  # [1 + M, T, E], with the caches (the block may be elsewhere)
        used = z  # the logits that weight the experts
        if self.gates is not None:
            g = ev.gate_rows
            used = z.clone()
            used[g] = self.gates(z[g], ev.resident[g - 1, self.layer])
            if not ev.decoding:
                used[g] = torch.where(ev.original_prompt[:, None, None], z[g], used[g])
        probs = F.softmax(used, dtype=torch.float, dim=-1)
        index = probs.topk(self.top_k, dim=-1).indices
        runs = torch.ones_like(index, dtype=torch.bool)
        if self.gates is not None:
            probs[g] = torch.where(ev.original_weights[:, None, None], F.softmax(z[g], dtype=torch.float, dim=-1), probs[g])
            if ev.decoding:
                cached = ev.resident[g - 1, self.layer][:, None].expand(z[g].shape).gather(-1, index[g])
                share = probs[g].gather(-1, index[g])
                if self.routing["renormalize"]:
                    share = share / share.sum(-1, keepdim=True)
                rank = torch.arange(self.top_k, device=z.device)
                runs[g] = (rank < ev.gate_tau[:, None, None]) | (share >= ev.theta[:, None, None]) | cached
                for row, selector in ev.selectors:  # learned τ instead of the fixed one
                    values = F.softmax(used[row].float(), dim=-1).gather(-1, index[row])
                    cached_row = ev.resident[row - 1, self.layer][None].expand(used.shape[1], -1).gather(-1, index[row])
                    tau = selector(selector_inputs(values, cached_row), self.layer).argmax(-1) + 1
                    runs[row] = selector_runs(tau, cached_row)
        if ev.decoding and len(ev.cecar_rows):
            c = ev.cecar_rows
            index[c], runs[c] = cecar_select(z[c].float(), ev.factors[:, self.layer], ev.resident[c - 1, self.layer],
                                             ev.beta, ev.tau, self.top_k)
        weights = probs.gather(-1, index)
        if self.routing["renormalize"]:
            weights = weights / weights.sum(-1, keepdim=True)
        weights = (weights * self.routing["routed_scaling"] * runs).to(used.dtype)
        ev.chosen[self.layer] = torch.where(runs, index, z.shape[-1])[1:]  # E: selected but not run
        if len(ev.scored_rows):
            ev.logits[self.layer] = used[ev.scored_rows]
        return tuple(x.flatten(0, 1).to(h.device) for x in (used, weights, index))


class ExactEvaluator:
    """Evaluates `methods` (see the module docstring) on `model` (an unpatched model on one or more GPUs) at one capacity."""

    def __init__(self, model, methods: list[dict], capacity: int, rules: str = "carry"):
        if rules not in ("carry", "authors"):
            raise ValueError(f"rules must be 'carry' or 'authors', got {rules!r}")
        self.rules = rules
        if not methods:
            raise ValueError("No methods to evaluate")
        names = [m["name"] for m in methods]
        if len(set(names)) != len(names):
            raise ValueError("Method names must be unique")
        self.model, self.methods, self.capacity = model.eval(), methods, capacity
        self.num_rows = 1 + len(methods)
        self.blocks = [m for m in model.modules() if hasattr(m, "gate") and hasattr(m, "experts")]
        routers = [b.gate for b in self.blocks]
        if any(isinstance(r, (CacheAwareRouter, _Router)) for r in routers):
            raise ValueError("The model already has patched routers; pass an unpatched model")
        self.routers = routers
        self.num_layers = len(routers)
        self.num_experts, hidden_dim = routers[0].weight.shape
        self.top_k = routers[0].top_k
        self.device = device = routers[0].weight.device  # of the caches; the model may span several GPUs

        states = []  # per plain/gate method: a fixed bonus per layer, or the gates' states
        gate_rows, cecar_rows, lru, self.learned = [], [], [], []
        plain = [m for m in methods if m["kind"] != "cecar"]
        if any(m.get("tau", 1) < 1 for m in plain):
            raise ValueError("tau must be at least 1")
        if any("tau" in m and m.get("selector") for m in plain):
            raise ValueError("Give a method either tau or a selector, not both")
        self.selectors = []  # (row, TauSelector) of the methods with a learned τ
        if any("theta" in m and ("tau" in m or m.get("selector")) for m in plain):
            raise ValueError("Give a method either theta, tau or a selector")
        # rank < tau or weight >= theta: with a theta only the top rank is unconditional, without one theta never applies
        self.gate_tau = torch.tensor([1 if "theta" in m else int(m.get("tau", self.top_k)) for m in plain], device=device)
        self.theta = torch.tensor([float(m.get("theta", float("inf"))) for m in plain], device=device)
        self.original_prompt = torch.tensor([bool(m.get("original_prompt")) for m in plain], device=device)
        self.original_weights = torch.tensor([bool(m.get("original_weights")) for m in plain], device=device)
        for row, m in enumerate(methods, start=1):
            kind = m["kind"]
            if kind not in KINDS:
                raise ValueError(f"Unknown kind {kind!r}, expected one of {KINDS}")
            if kind == "cecar":
                cecar_rows.append(row)
                continue
            gate_rows.append(row)
            if m.get("selector"):
                selector = load_selector(m["selector"], device)
                if (selector.num_layers, selector.top_k) != (self.num_layers, self.top_k):
                    raise ValueError(f"{m['name']}: the selector is for {selector.num_layers} layers, top-{selector.top_k}")
                self.selectors.append((row, selector))
            if kind == "gate":
                saved = torch.load(m["checkpoint"], map_location="cpu", weights_only=False)["gates"]
                if len(saved) != self.num_layers:
                    raise ValueError(f"{m['name']}: {len(saved)} gates for {self.num_layers} layers")
                states.append(saved)
            else:
                bias = [0.0] * self.num_layers if kind == "original" else [m["lam"] * b for b in m["bias"]]
                if len(bias) != self.num_layers:
                    raise ValueError(f"{m['name']}: {len(bias)} bias values for {self.num_layers} layers")
                states.append(bias)
            if m.get("scorer"):
                self.learned.append((row, LearnedReplay(self.num_layers, self.num_experts, capacity, m["scorer"],
                                                        device=device)))
            else:
                lru.append(row)
        rows = lambda r: torch.tensor(r, dtype=torch.long, device=device)  # noqa: E731
        self.gate_rows, self.cecar_rows, self.lru_rows = rows(gate_rows), rows(cecar_rows), rows(lru)
        self.scored_rows = rows([row for row, _ in self.learned])

        shape = (len(lru), self.num_layers, self.num_experts)
        self.lru_state = CacheState(*(torch.zeros(shape, dtype=t, device=device) for t in (torch.bool, torch.long,
                                                                                           torch.long)),
                                    torch.zeros(shape[:2], dtype=torch.long, device=device))
        self.lru_capacity = torch.full(shape[:2], min(capacity, self.num_experts), dtype=torch.long, device=device)
        cecar = [m for m in methods if m["kind"] == "cecar"]
        self.cecar = []  # (positions among the CECAR rows, their caches), one per scorer and variant
        if cecar:
            keys = [(m["cecar_scorer"], m.get("variant")) for m in cecar]
            for key in dict.fromkeys(keys):
                at = rows([i for i, k in enumerate(keys) if k == key])
                scorer = LruScores(self.num_layers) if key[0] == "lru" else load_cecar(key[0], device, key[1])
                self.cecar.append((at, CecarCaches(scorer, len(at), self.num_experts, capacity, device)))
            self.beta = torch.tensor([float(m["beta"]) for m in cecar], device=device)
            self.tau = torch.tensor([int(m["tau"]) for m in cecar], device=device)
            if (self.tau < 1).any():
                raise ValueError("tau must be at least 1")
            self.factors = torch.zeros(len(cecar), self.num_layers, self.num_experts, device=device)
        # what the routers read: each method's residency before the current access
        self.resident = torch.zeros(len(methods), self.num_layers, self.num_experts, dtype=torch.bool, device=device)
        self.decoding = False
        self.chosen: list = [None] * self.num_layers
        self.logits: list = [None] * self.num_layers
        self.patched = [
            _Router(self, layer, r, _Gates([s[layer] for s in states], self.num_experts, hidden_dim, self.top_k, device)
                    if states else None)
            for layer, r in enumerate(routers)
        ]

    def _update(self, prompt: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Every method's cache access for the tokens just routed. Returns the missed and executed experts `[M, L]`
        (distinct experts per access)."""
        chosen = torch.stack(self.chosen, dim=1)  # [M, L, T, k]
        counts = expert_counts(chosen, self.num_experts)  # [M, L, E]
        misses = torch.zeros_like(counts, dtype=torch.bool)
        if len(self.lru_rows):
            r = self.lru_rows - 1
            misses[r] = access(self.lru_state, counts[r], self.lru_capacity, "lru")
            self.resident[r] = self.lru_state.resident
        for i, (row, replay) in enumerate(self.learned):
            probs = router_probs(torch.stack([z[i] for z in self.logits]))  # [L, T, E]
            c = counts[row - 1]
            replay.state.features.update(c, probs.mean(1), prompt_tokens=probs.shape[1] if prompt else None)
            misses[row - 1] = replay._access(replay.state, c).misses[0]
            self.resident[row - 1] = replay.state.resident
        for at, caches in self.cecar:
            r = self.cecar_rows[at] - 1
            misses[r] = caches.access(counts[r], prompt=prompt)
            self.resident[r] = caches.resident
            self.factors[at] = caches.bonus_factors()
        return misses.sum(-1), (counts > 0).sum(-1)

    def _empty(self) -> None:
        """Empty every cache (the authors' rules)."""
        for t in (self.lru_state.resident, self.lru_state.last_used, self.lru_state.use_count, self.lru_state.tick):
            t.zero_()
        for _, replay in self.learned:
            replay.reset()
        for _, caches in self.cecar:
            caches.new_sequence(empty_cache=True)
        self.resident.zero_()
        if self.cecar:
            self.factors.zero_()

    def _prompt(self, ids: torch.Tensor):
        """Route a prompt `[1 + M, P]`. Returns the model's output and the prompt's misses `[M]`."""
        self.decoding = False
        if self.rules == "authors":
            self._empty()  # no cached experts: the gates' bonus is zero as well
        out = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
        misses = self._update(prompt=True)[0].sum(-1) if self.rules == "carry" else torch.zeros(
            len(self.methods), device=self.device)
        self.decoding = True
        return out, misses

    def _kl(self, logits: torch.Tensor) -> torch.Tensor:
        last = logits[:, -1]
        return kl_per_position(last[1:], last[:1].expand_as(last[1:]))

    @torch.no_grad()
    def sequence(self, input_ids: torch.Tensor, prompt_len: int) -> dict:
        """One sequence, `[1, prompt + answer]`. Sums over its answer tokens, `[M]` each."""
        ids = input_ids.to(self.device).expand(self.num_rows, -1)
        answer_len = ids.shape[1] - prompt_len
        out, prompt_misses = self._prompt(ids[:, :prompt_len])
        kl = self._kl(out.logits)
        misses = torch.zeros(len(self.methods), self.num_layers, device=self.device)
        executed = torch.zeros_like(misses)
        for t in range(answer_len):
            position = prompt_len + t
            out = self.model(input_ids=ids[:, position : position + 1], past_key_values=out.past_key_values,
                             use_cache=True, logits_to_keep=1)
            missed, ran = self._update(prompt=False)
            misses += missed
            executed += ran
            if t + 1 < answer_len:  # the last token predicts beyond the answer
                kl += self._kl(out.logits)
        self.decoding = False
        return {"kl": kl, "misses": misses, "executed": executed, "prompt_misses": prompt_misses, "tokens": answer_len}

    @torch.no_grad()
    def _generate(self, prompt_ids: list[int], max_new_tokens: int, eos_id: int, temperature: float, top_p: float,
                  generator: torch.Generator) -> dict:
        """Every method (and the original model, row 0) writes its own answer to one prompt."""
        ids = torch.tensor([prompt_ids], device=self.device).expand(self.num_rows, -1)
        out, _ = self._prompt(ids)
        misses = torch.zeros(len(self.methods), device=self.device)
        executed, tokens = torch.zeros_like(misses), torch.zeros_like(misses)
        active = torch.ones(self.num_rows, dtype=torch.bool, device=self.device)
        written = []
        for _ in range(max_new_tokens):
            token = sample(out.logits[:, -1], temperature, top_p, generator)
            written.append(torch.where(active, token, eos_id))
            active = active & (token != eos_id)
            if not active.any():
                break
            out = self.model(input_ids=written[-1][:, None], past_key_values=out.past_key_values, use_cache=True,
                             logits_to_keep=1)
            missed, ran = self._update(prompt=False)
            misses += missed.sum(-1) * active[1:]
            executed += ran.sum(-1) * active[1:]
            tokens += active[1:]
        self.decoding = False
        return {"misses": misses.tolist(), "executed": executed.tolist(), "tokens": tokens.tolist(),
                "ids": torch.stack(written, 1).tolist()}

    def generate(self, prompts: list[list[int]], max_new_tokens: int, eos_id: int, temperature: float = 0.7,
                 top_p: float = 0.95, seeds: list[int] | None = None, log=None) -> list[dict]:
        """Free generation on token-id prompts. One dict per prompt: per-method totals and all rows' token ids."""
        for block, router in zip(self.blocks, self.patched):
            block.gate = router
        try:
            out = []
            for i, prompt in enumerate(prompts):
                generator = torch.Generator(self.device).manual_seed(seeds[i] if seeds else i)
                out.append(self._generate(prompt, max_new_tokens, eos_id, temperature, top_p, generator))
                if log:
                    log(i + 1, out)
            return out
        finally:
            for block, router in zip(self.blocks, self.routers):
                block.gate = router

    def run(self, dataset, num_sequences: int, log=None) -> list[dict]:
        """Every method on the first `num_sequences` sequences of `dataset`, the caches carried along. As in
        `GateTrainer.evaluate`, `val_kl` and `val_counted_miss` average the per-sequence means."""
        for block, router in zip(self.blocks, self.patched):
            block.gate = router
        try:
            sums = []
            for i in range(min(num_sequences, len(dataset))):
                sums.append({k: v.cpu() if torch.is_tensor(v) else v for k, v in self.sequence(*dataset[i]).items()})
                if log:
                    log(i + 1, sums)
        finally:
            for block, router in zip(self.blocks, self.routers):
                block.gate = router
        return [self._summary(sums, i) for i in range(len(self.methods))]

    def _summary(self, sums: list[dict], i: int) -> dict:
        mean = lambda v: sum(v) / len(v)  # noqa: E731
        tokens = sum(s["tokens"] for s in sums)
        misses = sum(s["misses"][i].sum().item() for s in sums)
        executed = sum(s["executed"][i].sum().item() for s in sums)
        return {
            **self.methods[i],
            "capacity": self.capacity,
            "val_kl": mean([s["kl"][i].item() / s["tokens"] for s in sums]),
            # misses / experts that ran (the cache miss rate as CECAR reports it)
            "val_counted_miss": mean([(s["misses"][i].sum() / s["executed"][i].sum()).item() for s in sums]),
            # comparable between methods that run different numbers of experts
            "misses_per_token": misses / tokens,
            "miss_per_request": misses / (tokens * self.num_layers * self.top_k),
            "experts_per_layer": executed / (tokens * self.num_layers),
            "prefill_misses": mean([s["prompt_misses"][i].item() for s in sums]),
            "sequences": len(sums),
            "tokens": tokens,
            "kl_per_sequence": [s["kl"][i].item() / s["tokens"] for s in sums],
        }
