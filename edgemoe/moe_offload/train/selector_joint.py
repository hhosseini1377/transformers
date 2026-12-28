"""Joint training of the factored gate, the learned eviction scorer and the τ selector, in one loop.

Builds on `JointTrainer` (gate + scorer, train/joint.py) and adds the selector (`moe_offload/selector.py`):

  (a) routing pass, no grad: the gates route the sequence under the current masks
  (b) replay (`SelectiveReplay`), token by token: the selector reads the gate's top-k and the cache at that token and
      picks τ (sampled in training, the most likely in evaluation); uncached experts ranked τ and beyond are skipped:
      not loaded, not counted as a use. The scorer evicts. Its Belady labels count only the experts that ran.
  (c) teacher pass, as before
  (d) training pass under the masks, with the replay's skips applied (a forward hook on every gate multiplies the
      skipped experts' routing weights by 0). Loss:
          KL(teacher || student) + lam * sum over uncached top-m experts of p_gate * q
      q = P(τ > rank) is the probability that the expert is loaded (`expected_miss_kept`). The KL reaches the selector
      through the straight-through multiplier `hard + q - q.detach()` on each uncached top-k expert's weight.
  then the scorer's updates, as in joint training.

Schedule: gate steps under LRU until `joint_warmup_steps`, then the scorer evicts (as in joint training); the selector
switches on at `selector_start` (P(τ = k) = `selector_init_keep` at first, so it starts close to the joint model). Before
that the loss and every decision are exactly those of joint training.

`skip_loss` picks the miss term once the selector is on (the KL is the same in all three):
  "prob"       the loss above (default): one term, trains gate and selector, each load weighted by its probability
  "count"      every load costs 1/k (the counted miss rate), split so each part trains one module:
                   lam * soft count of the gate's uncached picks * q (q fixed)  +  lam_skip * uncached top-k * q
  "count_all"  "count", but the gate pays for an uncached pick whether or not the selector skips it (no q)

`fixed_tau` > 0 trains without a learned selector: that τ skips from the first step on (in the cache replay, the model's
output, the eviction labels and the miss term, which then counts only what is loaded: uncached experts in the top τ).
`fixed_theta` > 0 is the same with a weight threshold instead of a rank: an uncached top-k expert is loaded (and counted
in the miss term) only if its mixing weight is at least that θ, or if it is the top-ranked one.

`selector_train_gate=false` freezes the gate at the original router (experiment A: original gate + scorer + selector).
With `init_checkpoint` the frozen gate is that trained one; with a fixed tau or theta too, only the scorer trains, on the
frozen gate's routing: the second stage of sequential training (the first: a gate trained under LRU, by a
`joint_warmup_steps` beyond the last step). The scorer's schedule is the one of simultaneous training.

Approximation, as for the gate's masks: the routing pass (a) does not apply the skips (they are only known after the
replay), so the hidden states the replay's decisions were taken on differ slightly from the training pass. With
`mask_iterations` > 1 every further routing pass applies the previous round's skips.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import _load
from ..selector import FixedTau, FixedTheta, TauSelector, keep_probs, runs, save_selector
from .eviction import NEVER_STEPS, _collect, concat
from .eviction_replay import LearnedReplay, router_probs
from .joint import JointConfig, JointTrainer
from .losses import kl_per_position
from .replay import ReplayResult, expert_counts


@dataclass(frozen=True)
class SelectorConfig(JointConfig):
    """`JointConfig` plus the selector."""

    selector_hidden: int = 32  # MLP width
    selector_layer_dim: int = 8  # layer embedding size
    selector_lr: float = 1.0e-3
    selector_start: int = 300  # gate step at which the selector switches on (after the scorer's warm-up)
    selector_init_keep: float = 0.95  # P(τ = k) when it switches on
    selector_train_gate: bool = True  # false: the gate stays the original router (only scorer and selector train)
    fixed_tau: int = 0  # > 0: no learned selector, this τ for every token and layer from step 0
    fixed_theta: float = 0.0  # > 0: no learned selector, uncached experts load only with at least this mixing weight
    skip_loss: str = "prob"  # miss term with the selector on: "prob", "count" or "count_all" (see the module docstring)
    lam_skip: float = -1.0  # count losses: weight of the selector's part; negative: same as lam
    skip_temperature: float = 1.0  # count losses: softness, in logits, of the gate's top-k membership

    def __post_init__(self):
        super().__post_init__()
        if self.selector_start < 0:
            raise ValueError("selector_start must be >= 0")
        if not 0 < self.selector_init_keep < 1:
            raise ValueError("selector_init_keep must be in (0, 1)")
        if self.fixed_tau < 0:
            raise ValueError("fixed_tau must be >= 0 (0: a learned selector)")
        if self.fixed_tau and not self.selector_train_gate and not self.init_checkpoint:
            raise ValueError("fixed_tau with a frozen gate leaves nothing to train")
        if not 0 <= self.fixed_theta < 1:
            raise ValueError("fixed_theta must be in [0, 1) (0: off)")
        if self.fixed_theta and self.fixed_tau:
            raise ValueError("Give either fixed_tau or fixed_theta")
        if self.fixed_theta and not self.selector_train_gate and not self.init_checkpoint:
            raise ValueError("fixed_theta with a frozen gate leaves nothing to train")
        if self.skip_loss not in ("prob", "count", "count_all"):
            raise ValueError("skip_loss must be 'prob', 'count' or 'count_all'")
        if self.skip_loss == "prob" and self.lam_skip >= 0:
            raise ValueError("lam_skip only applies to skip_loss 'count' and 'count_all'")
        if self.skip_temperature <= 0:
            raise ValueError("skip_temperature must be > 0")


def load_selector_config(name_or_path="train_gate", **overrides) -> SelectorConfig:
    return _load(SelectorConfig, name_or_path, overrides)


# -- replay ---------------------------------------------------------------------------------------------------------


class SelectiveReplay(LearnedReplay):
    """`LearnedReplay` whose decode steps apply the selector's skips (when `selector_active`).

    Extra result fields when active: `tau [L, A]` (1..k), `skipped [L, T, E]` bool (prompt rows all False): the
    experts selected by the gate, uncached and not run. Inactive, it is exactly `LearnedReplay` (tau/skipped None).
    """

    def __init__(self, num_layers, num_experts, capacity, scorer, selector: TauSelector, carry=True, device="cpu",
                 seed: int = 0):
        super().__init__(num_layers, num_experts, capacity, scorer, carry=carry, device=device)
        self.selector = selector
        self.selector_active = False
        self.sample = False  # sample τ (training) or take the most likely (evaluation)
        self.tau_generator = torch.Generator(device=self.device).manual_seed(seed)

    @torch.no_grad()
    def replay(self, prompt_topk, answer_topk, start, probs=None, logits=None) -> ReplayResult:
        if not self.selector_active or logits is None:
            result = super().replay(prompt_topk, answer_topk, start, probs=probs)
            result.tau, result.skipped = None, None
            return result
        if probs is None:
            raise ValueError("The learned eviction policy needs the router probabilities (probs=...)")
        L, E = self.num_layers, self.num_experts
        prompt_topk, answer_topk = prompt_topk.to(self.device).long(), answer_topk.to(self.device).long()
        probs, logits = probs.to(self.device).float(), logits.to(self.device)
        state = start.clone()
        P, A = prompt_topk.shape[1], answer_topk.shape[1]
        if logits.shape[:2] != (L, P + A):
            raise ValueError(f"logits has shape {tuple(logits.shape)}, expected [L, {P + A}, E]")
        collect = self.collect_rate > 0 and A > 0

        masks = torch.empty(L, P + A, E, dtype=torch.bool, device=self.device)
        masks[:, :P] = state.resident[:, None]
        if P:  # prefill: no skipping (the rule applies while decoding)
            counts = expert_counts(prompt_topk, E)
            state.features.update(counts, probs[:, :P].mean(1), prompt_tokens=P)
            prompt_misses = self._access(state, counts).misses[0].sum(-1)
        else:
            prompt_misses = torch.zeros(L, dtype=torch.long, device=self.device)

        layers = torch.arange(L, device=self.device)
        k = self.selector.top_k
        tau = torch.empty(L, A, dtype=torch.long, device=self.device)
        skipped = torch.zeros(L, P + A, E, dtype=torch.bool, device=self.device)
        executed = torch.zeros(L, A, E, dtype=torch.bool, device=self.device)
        answer_misses = torch.empty(L, A, dtype=torch.long, device=self.device)
        pending = []  # (t, decisions of step t): Belady distances are filled in once the sequence's runs are known
        no_next = torch.zeros(L, E, dtype=torch.long, device=self.device)
        for t in range(A):
            resident = state.resident
            masks[:, P + t] = resident
            scores, index, cached = self.selector.scores(logits[:, P + t], resident, layers)  # [L, k]
            tau[:, t] = TauSelector.choose(scores, self.sample, self.tau_generator)
            run = runs(tau[:, t], cached)
            skipped[:, P + t].scatter_(1, index, ~run)
            counts = expert_counts(torch.where(run, index, E)[:, None, :], E)  # E: not run, not counted
            executed[:, t] = counts > 0
            state.features.update(counts, probs[:, P + t])
            access = self._access(state, counts)
            answer_misses[:, t] = access.misses[0].sum(-1)
            if collect and torch.rand((), generator=self.generator).item() < self.collect_rate:
                group = _collect(state.features.features(self.scorer.stream_features), access.candidates,
                                 access.evicted, no_next, 0, [self.capacity_value], E)
                if group is not None:
                    pending.append((t, group))

        result = ReplayResult(masks, answer_misses, prompt_misses, state)
        result.decisions = concat(self._label(pending, executed)) if collect else None
        result.tau, result.skipped = tau, skipped
        assert tau.min() >= 1 and tau.max() <= k
        return result

    @staticmethod
    def _label(pending, executed) -> list[dict]:
        """Belady distances within the sequence, from the experts that actually ran: steps until the next run of each
        candidate after step t (`NEVER_STEPS` if none in this sequence)."""
        if not pending:
            return []
        L, A, E = executed.shape
        wanted = {t for t, _ in pending}
        nxt = {}
        last = torch.full((L, E), NEVER_STEPS + A, dtype=torch.long, device=executed.device)
        for t in reversed(range(A)):
            if t in wanted:
                nxt[t] = last.clone()  # next run strictly after t
            last = torch.where(executed[:, t], t, last)
        out = []
        for t, group in pending:
            table = nxt[t].reshape(-1).cpu()
            group["dist"] = (table[group["ids"].long()] - t).clamp(max=NEVER_STEPS).int()
            out.append(group)
        return out


# -- loss -----------------------------------------------------------------------------------------------------------


def expected_miss_kept(record, masks, positions, keep, top_m: int | None = None) -> torch.Tensor:
    """`losses.expected_miss` with each uncached expert's probability times `keep[layer] [T, E]`, the probability that
    it is loaded (q). Equal to `expected_miss` when keep is all ones."""
    per_layer = []
    for layer in range(masks.shape[0]):
        logits = record[layer]["logits"].float()
        uncached = ~masks[layer].to(logits.device)
        q = keep[layer].to(logits.device)
        if top_m is None:
            probs = F.softmax(logits, dim=-1)
        else:
            top_logits, top_idx = logits.topk(top_m, dim=-1)
            probs = F.softmax(top_logits, dim=-1)
            uncached = uncached.expand_as(logits).gather(-1, top_idx)
            q = q.gather(-1, top_idx)
        selected = positions.to(probs.device)
        per_layer.append(((probs * uncached.to(probs.dtype) * q).sum(-1)[selected]).mean().to(masks.device))
    return torch.stack(per_layer).mean()


def soft_topk(logits: torch.Tensor, k: int, temperature: float = 1.0) -> torch.Tensor:
    """Soft top-k membership in (0, 1), summing to k over the last dim: sigmoid((logit - t) / temperature), with the
    threshold t solved per row. Gradients include t's, so raising a cached expert's logit pushes the others out."""
    x = logits.float() / temperature
    if k >= x.shape[-1]:
        return torch.ones_like(x)
    with torch.no_grad():
        lo, hi = x.min(-1, keepdim=True).values - 20.0, x.max(-1, keepdim=True).values + 20.0
        for _ in range(40):
            mid = (lo + hi) / 2
            over = torch.sigmoid(x - mid).sum(-1, keepdim=True) > k
            lo, hi = torch.where(over, mid, lo), torch.where(over, hi, mid)
        t = (lo + hi) / 2
        m = torch.sigmoid(x - t)
        slope = (m * (1 - m)).sum(-1, keepdim=True).clamp_min(1e-6)
    # one Newton step from the solution: leaves t's value and gives it the implicit gradient
    t = t + (torch.sigmoid(x - t).sum(-1, keepdim=True) - k) / slope
    return torch.sigmoid(x - t)


def count_miss_terms(record, masks, positions, keep, k: int, top_m: int | None = None, temperature: float = 1.0,
                     gate_pays_skipped: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """`(gate term, selector term)`, both misses per top-k slot where every load costs the same.

    Gate: soft count of uncached picks (`soft_topk` among the `top_m` highest logits), times q unless
    `gate_pays_skipped`; q is detached, so this trains only the gate. Selector: q summed over the uncached experts of
    the actual top-k; trains only the selector (its inputs are detached from the gate).
    """
    gate_terms, selector_terms = [], []
    for layer in range(masks.shape[0]):
        logits = record[layer]["logits"].float()
        pos = positions.to(logits.device)
        logits, indices = logits[pos], record[layer]["indices"][pos]
        uncached = (~masks[layer].to(logits.device)).expand(pos.shape[0], logits.shape[-1])[pos].float()
        q = keep[layer].to(logits.device)[pos]
        selector_terms.append((uncached * q).gather(-1, indices).mean().to(masks.device))
        cost = uncached if gate_pays_skipped else uncached * q.detach()
        if top_m is not None:
            logits, top_idx = logits.topk(top_m, dim=-1)
            cost = cost.gather(-1, top_idx)
        gate_terms.append(((soft_topk(logits, k, temperature) * cost).sum(-1) / k).mean().to(masks.device))
    return torch.stack(gate_terms).mean(), torch.stack(selector_terms).mean()


# -- trainer --------------------------------------------------------------------------------------------------------


class SelectorTrainer(JointTrainer):
    """`JointTrainer` (gate + scorer) with the τ selector trained in the same gradient step as the gate."""

    def __init__(self, model, runtime, cfg: SelectorConfig, train_data, val_data, run_dir: Path):
        num_layers, top_k = runtime.residency.num_layers, runtime.gates[0].top_k
        if cfg.fixed_tau:
            self.selector = FixedTau(num_layers, top_k, cfg.fixed_tau)
        elif cfg.fixed_theta:
            self.selector = FixedTheta(num_layers, top_k, cfg.fixed_theta, runtime.gates[0].renormalize)
        else:
            self.selector = TauSelector(num_layers, top_k, hidden=cfg.selector_hidden,
                                        layer_dim=cfg.selector_layer_dim, init_keep=cfg.selector_init_keep)
        self.selector_active = cfg.fixed_tau > 0 or cfg.fixed_theta > 0
        self._skip: dict | None = None  # set during the passes that apply the replay's skips (read by the hook)
        self._replayed = None  # the last replay result (compute_masks -> sequence_losses)
        super().__init__(model, runtime, cfg, train_data, val_data, run_dir)
        self.selector.to(self.mask_device)
        gate_params = list(self.params)
        if not cfg.selector_train_gate:
            for p in gate_params:
                p.requires_grad_(False)
            gate_params = []
        groups = []
        if not cfg.fixed_tau and not cfg.fixed_theta:
            groups.append({"params": list(self.selector.parameters()), "lr": cfg.selector_lr, "weight_decay": 0.0})
        if gate_params:
            groups.insert(0, {"params": gate_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
        self.params = gate_params + list(self.selector.parameters())
        self.scorer_only = not groups  # frozen gate, fixed tau or theta
        self.optimizer = torch.optim.AdamW(groups or [torch.nn.Parameter(torch.zeros(()))])  # it never gets a gradient
        self.hooks = [g.register_forward_hook(self._gate_hook) for g in runtime.gates]

    def _new_replay(self) -> SelectiveReplay:
        self.scorer.to(self.mask_device)
        self.selector.to(self.mask_device)
        replay = SelectiveReplay(self.num_layers, self.num_experts, self.runtime.residency.capacity.tolist(),
                                 self.scorer, self.selector, carry=self.cfg.cache_init == "carry",
                                 device=self.mask_device, seed=self.cfg.seed)
        replay.use_lru = not self.scorer_active
        replay.selector_active = self.selector_active
        return replay

    # -- the hook that applies the skips ----------------------------------------------------------------------------

    def _gate_hook(self, gate, args, output):
        st = self._skip
        if st is None or self.runtime.teacher:
            return None
        logits, scores, indices = output
        layer = gate._edgemoe_layer
        device = logits.device
        skipped = st["skipped"][layer].to(device)  # [T, E]
        weight = (~skipped.gather(-1, indices)).float()  # hard: 0 for skipped experts, in the gate's order
        if "q" in st:  # the training pass: q for the loss, and the straight-through term while backpropagating
            sel_device = self.mask_device
            sel_scores, index, cached = self.selector.scores(logits.to(sel_device), st["masks"][layer].to(sel_device),
                                                             layer)
            q = keep_probs(sel_scores)  # [T, k], ranks in order
            outside = q[:, -1:] * getattr(self.selector, "outside_keep", 1.0)  # q of the experts outside the top-k
            q_full = outside.expand(-1, logits.shape[-1]).contiguous().scatter(-1, index, q)  # [T, E]
            st["q"][layer] = q_full
            if torch.is_grad_enabled():
                straight = torch.where(cached | ~st["answer"][:, None].to(sel_device), 0.0, q - q.detach())
                straight = torch.zeros_like(q_full).scatter(-1, index, straight).to(device)
                weight = weight + straight.gather(-1, indices)
        return logits, (scores.float() * weight).to(scores.dtype), indices

    # -- passes -----------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def compute_masks(self, input_ids, prompt_len, replay):
        """`replayed_masks` with the selector: the replay also gets the full logits; further rounds apply the skips."""
        start = replay.start_state()
        device = self.runtime.residency.device
        masks = start.resident[:, None, :].expand(-1, input_ids.shape[1], -1).to(device)
        skipped, result = None, None
        for _ in range(self.cfg.mask_iterations):
            self._skip = {"skipped": skipped, "masks": masks} if skipped is not None else None
            try:
                with self.runtime.mask_mode(masks), self.runtime.recording() as record:
                    self.model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
            finally:
                self._skip = None
            topk = torch.stack([record[layer]["indices"].cpu() for layer in range(self.num_layers)])
            logits = torch.stack([record[layer]["logits"].detach().to(replay.device)
                                  for layer in range(self.num_layers)])
            result = replay.replay(topk[:, :prompt_len], topk[:, prompt_len:], start, probs=router_probs(logits),
                                   logits=logits)
            masks = result.masks.to(device)
            skipped = result.skipped
        self._replayed = result
        return masks, result

    def sequence_losses(self, input_ids, prompt_len, masks, backward: bool) -> dict:
        replayed = self._replayed
        k = self.top_k
        if self.scorer_only and backward:  # the replay is all the scorer trains on: no loss to compute
            return {"mean_tau": replayed.tau.float().mean().item()}
        if replayed is None or replayed.skipped is None:  # selector off: exactly joint training
            # with a frozen gate nothing trains before the selector switches on
            metrics = super().sequence_losses(input_ids, prompt_len, masks, backward and self.cfg.selector_train_gate)
            metrics.update(requested_miss=metrics["counted_miss"], skip_rate=0.0, mean_tau=float(k),
                           tau_token_std=0.0, tau_layer_std=0.0)
            return metrics

        num_tokens = input_ids.shape[1]
        logits_to_keep, miss_positions = self._positions(num_tokens, prompt_len)
        with torch.no_grad(), self.runtime.teacher_mode():
            teacher = self._forward(input_ids, logits_to_keep)[:-1]

        answer = torch.zeros(num_tokens, dtype=torch.bool)
        answer[prompt_len:] = True
        self._skip = {"skipped": replayed.skipped, "masks": masks, "answer": answer, "q": {}}
        try:
            with torch.set_grad_enabled(backward), self.runtime.mask_mode(masks):
                with self.runtime.recording() as record:
                    student = self._forward(input_ids, logits_to_keep)[:-1]
                kl = kl_per_position(student, teacher.to(student.device)).mean()
                top_m = self.cfg.miss_top_m if self.cfg.miss_loss == "top_m" else None
                selector_miss = None
                if self.cfg.skip_loss == "prob":
                    miss = expected_miss_kept(record, masks, miss_positions, self._skip["q"], top_m=top_m)
                    loss = kl.to(miss.device) + self.cfg.lam * miss
                else:
                    miss, selector_miss = count_miss_terms(
                        record, masks, miss_positions, self._skip["q"], k, top_m, self.cfg.skip_temperature,
                        gate_pays_skipped=self.cfg.skip_loss == "count_all")
                    lam_skip = self.cfg.lam_skip if self.cfg.lam_skip >= 0 else self.cfg.lam
                    loss = kl.to(miss.device) + self.cfg.lam * miss + lam_skip * selector_miss
                if backward:
                    (loss / self.cfg.grad_accum).backward()
        finally:
            self._skip = None

        with torch.no_grad():
            requested, ran_miss, skip = [], [], []
            for layer in range(self.num_layers):
                indices = record[layer]["indices"]
                pos = miss_positions.to(indices.device)
                resident = masks[layer].to(indices.device).gather(-1, indices)[pos]
                skipped = replayed.skipped[layer].to(indices.device).gather(-1, indices)[pos]
                requested.append((~resident).float().mean().cpu())
                ran_miss.append((~resident & ~skipped).float().mean().cpu())
                skip.append(skipped.float().mean().cpu())
        tau = replayed.tau.float()  # [L, A]
        metrics = {
            "loss": loss.item(),
            "kl": kl.item(),
            "expected_miss": miss.item(),
            "counted_miss": torch.stack(ran_miss).mean().item(),  # misses of the experts that ran, per top-k slot
            "requested_miss": torch.stack(requested).mean().item(),  # before skipping
            "skip_rate": torch.stack(skip).mean().item(),  # share of top-k slots skipped
            "mean_tau": tau.mean().item(),
            "tau_token_std": tau.std(1, unbiased=False).mean().item(),  # spread between tokens, within a layer
            "tau_layer_std": tau.mean(1).std(unbiased=False).item(),  # spread between the layers' averages
        }
        if selector_miss is not None:
            metrics["selector_miss"] = selector_miss.item()
        if "scale" in record[0]:
            scales = [record[layer]["scale"][miss_positions.to(record[layer]["scale"].device), 0] for layer in record]
            metrics["gate_scale"] = torch.stack([s.float().mean().cpu() for s in scales]).mean().item()
        return metrics

    # -- training ---------------------------------------------------------------------------------------------------

    def train_step(self, batch) -> dict:
        self.replay.sample = True
        try:
            out = super().train_step(batch)
        finally:
            self.replay.sample = False
        if not self.selector_active and self.scorer_active and self.step >= self.cfg.selector_start:
            self.selector_active = True
            self.replay.selector_active = True
        out["selector_active"] = float(self.selector_active)
        return out

    def save_checkpoint(self) -> Path:
        path = super().save_checkpoint()
        extra = {"selector": self.selector.state_dict(), "selector_config": self.selector.config,
                 "selector_active": self.selector_active}
        for target in (path, path.parent / "latest.pt"):
            state = torch.load(target, map_location="cpu", weights_only=False)
            state.update(extra)
            torch.save(state, target)
        save_selector(self.selector, path.parent / "latest_selector.pt", step=self.step)
        return path

    def load_checkpoint(self, path: Path) -> None:
        super().load_checkpoint(path)
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.selector.load_state_dict(state["selector"])
        self.selector_active = state["selector_active"]
        self.replay.selector_active = self.selector_active

    def fit(self):
        t0 = time.time()
        super().fit()
        save_selector(self.selector, self.run_dir / "selector.pt", step=self.step, seconds=time.time() - t0)
