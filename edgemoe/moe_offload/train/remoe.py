"""ReMoE baseline: router-only fine-tuning for expert reuse (Zhu et al., ICML 2026, arXiv:2605.27081).

ReMoE fine-tunes the original routers' weights so that consecutive tokens reuse experts, without looking at the cache:

    L = L_LM + lambda_KL * L_Trust + a_reuse(t) * lambda_reuse * L_Reuse
             + a_loc(t) * (lambda_smooth * L_Smooth + lambda_lag * L_Lag + lambda_WS * L_WS)

per MoE layer (averaged over layers), on the routing distributions P_t = softmax(router logits) over all experts:
- L_Reuse  = -log(rho + 1e-8), rho = mean_t m_t, m_t = (1/K) sum_{k in E_(t-1)} P_t(k), E_(t-1) the previous token's
             top-k (no gradient)
- L_Smooth = mean_t SymKL(P_t, P_(t-1))
- L_Lag    = 1/(T-1) sum_t 1/|D| sum_{d in D, t-d >= 0} SymKL(P_t, P_(t-d))
- L_WS     = mean over windows of W tokens of the entropy of the window's mean distribution
- L_Trust  = mean_t KL(P_t || P_ref_t), P_ref_t from the frozen original router on the same hidden state
- L_LM     = next-token cross entropy (the paper), or KL to the original model (`remoe_lm_loss: kl`)
with linear warm-ups a_reuse = min(1, step / reuse_warmup), a_loc = min(1, step / loc_warmup).

Not given in the paper (no training code is published), chosen here: the window W = 16; the reuse warm-up applies to
the reuse term and the locality warm-up to the other three; the learning rate warms up linearly, then decays linearly
to zero (the Hugging Face Trainer default the paper's settings point to).

Implementation: a linear `CacheAwareRouter` whose cache bonus stays zero is a plain router; only its `w_hidden` (the
router weights) trains, through an fp32 master copy (bf16 cannot hold updates of a 5e-5 learning rate). Teacher mode
routes with the frozen original weights (`keep_teacher_copy`), which is also the trust reference. Checkpoints hold the
new router weights like any gate checkpoint, so `bench_offload.py --router-weights <checkpoint>` (plain routers, no
gate) and `--checkpoint` (as a zero-bonus gate) both load them. The routing does not depend on the cache, so the cache
capacity only matters for the logged miss rates (`remoe_eval_capacities`).
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import TrainConfig, _load
from ..patch import OffloadRuntime, attach, attach_gate
from .losses import counted_miss, kl_per_position
from .replay import CacheReplay
from .trainer import GateTrainer, gate_state, load_gate_state


EPS = 1e-8


@dataclass(frozen=True)
class ReMoEConfig(TrainConfig):
    """`TrainConfig` plus the ReMoE objective. Defaults: the paper (Appendix E) where it gives them."""

    remoe_lambda_kl: float = 0.45
    remoe_lambda_reuse: float = 0.2
    remoe_lambda_smooth: float = 0.05
    remoe_lambda_lag: float = 0.05
    remoe_lambda_ws: float = 0.01
    remoe_reuse_warmup: int = 400  # steps for the reuse term to reach full weight
    remoe_loc_warmup: int = 800  # steps for smooth / lag / working-set to reach full weight
    remoe_lags: list = field(default_factory=lambda: [1, 2, 4, 8, 16])
    remoe_window: int = 16  # W of the working-set loss (not given in the paper)
    remoe_lm_loss: str = "ce"  # ce: next-token cross entropy (the paper); kl: KL to the original model
    remoe_positions: str = "all"  # tokens the losses use: all (the paper) or answer (decode tokens only)
    lr_warmup: int = 200
    remoe_eval_capacities: list = field(default_factory=lambda: [32, 64])  # LRU miss rates logged at validation

    def __post_init__(self):
        super().__post_init__()
        if self.gate_type != "linear":
            raise ValueError("ReMoE trains plain routers: gate_type must be 'linear'")
        if self.remoe_lm_loss not in ("ce", "kl"):
            raise ValueError(f"remoe_lm_loss must be 'ce' or 'kl', got {self.remoe_lm_loss!r}")
        if self.remoe_positions not in ("all", "answer"):
            raise ValueError(f"remoe_positions must be 'all' or 'answer', got {self.remoe_positions!r}")
        if self.remoe_window < 1 or not self.remoe_lags or min(self.remoe_lags) < 1:
            raise ValueError("remoe_window and every lag must be at least 1")


def load_remoe_config(name_or_path="remoe", **overrides) -> ReMoEConfig:
    """`ReMoEConfig` from a YAML file in `edgemoe/configs/` (or a path), with optional keyword overrides."""
    return _load(ReMoEConfig, name_or_path, overrides)


# -- losses on one layer's routing distributions `[T, E]` ----------------------------------------------------------------


def _kl(p_log: torch.Tensor, q_log: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) per row from log-probabilities."""
    return (p_log.exp() * (p_log - q_log)).sum(-1)


def sym_kl(p_log: torch.Tensor, q_log: torch.Tensor) -> torch.Tensor:
    """0.5 * (KL(P || Q) + KL(Q || P)) per row."""
    return 0.5 * (_kl(p_log, q_log) + _kl(q_log, p_log))


def reuse_loss(probs: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """-log(mean_t m_t + 1e-8), m_t = (1/K) * probability at t on the experts selected at t-1 (no gradient)."""
    top_k = indices.shape[-1]
    reuse = probs[1:].gather(-1, indices[:-1].detach()).sum(-1) / top_k
    return -torch.log(reuse.mean() + EPS)


def smooth_loss(log_probs: torch.Tensor) -> torch.Tensor:
    return sym_kl(log_probs[1:], log_probs[:-1]).mean()


def lag_loss(log_probs: torch.Tensor, lags) -> torch.Tensor:
    """1/(T-1) * sum over t of 1/|D| * sum over lags d with t-d >= 0 of SymKL(P_t, P_(t-d))."""
    num_tokens = log_probs.shape[0]
    total = log_probs.new_zeros(())
    for d in lags:
        if d < num_tokens:
            total = total + sym_kl(log_probs[d:], log_probs[:-d]).sum()
    return total / (len(lags) * (num_tokens - 1))


def working_set_loss(probs: torch.Tensor, window: int) -> torch.Tensor:
    """Mean entropy of the mean distribution of each full window of `window` tokens (one window if fewer tokens)."""
    num_tokens = probs.shape[0]
    windows = max(num_tokens // window, 1)
    size = min(window, num_tokens)
    mean = probs[: windows * size].reshape(windows, size, -1).mean(1)
    return -(mean * mean.clamp(min=1e-12).log()).sum(-1).mean()


def trust_loss(log_probs: torch.Tensor, ref_log_probs: torch.Tensor) -> torch.Tensor:
    """mean_t KL(P_t || P_ref_t), the reference without gradient."""
    return _kl(log_probs, ref_log_probs.detach()).mean()


def expert_overlap(indices: torch.Tensor) -> torch.Tensor:
    """EOR: mean over t of |E_t & E_(t-1)| / K, from `[T, K]` top-k indices (no gradient)."""
    if indices.shape[0] < 2:
        return indices.new_zeros((), dtype=torch.float32)
    same = (indices[1:, :, None] == indices[:-1, None, :]).any(-1)
    return same.float().mean()


def layer_losses(logits: torch.Tensor, ref_logits: torch.Tensor, indices: torch.Tensor, cfg: ReMoEConfig) -> dict:
    """All ReMoE terms of one layer over its selected tokens (`[T, E]` logits, `[T, K]` top-k indices)."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    ref_log_probs = F.log_softmax(ref_logits.float(), dim=-1)
    return {
        "reuse": reuse_loss(probs, indices),
        "smooth": smooth_loss(log_probs),
        "lag": lag_loss(log_probs, cfg.remoe_lags),
        "ws": working_set_loss(probs, cfg.remoe_window),
        "trust": trust_loss(log_probs, ref_log_probs),
        "eor": expert_overlap(indices),
    }


def warmup(step: int, steps: int) -> float:
    return 1.0 if steps <= 0 else min(1.0, step / steps)


def combine(terms: dict, lm: torch.Tensor, cfg: ReMoEConfig, step: int) -> torch.Tensor:
    """The ReMoE objective from layer-averaged `terms` and the LM loss, at optimizer step `step`."""
    a_reuse, a_loc = warmup(step, cfg.remoe_reuse_warmup), warmup(step, cfg.remoe_loc_warmup)
    locality = (cfg.remoe_lambda_smooth * terms["smooth"] + cfg.remoe_lambda_lag * terms["lag"]
                + cfg.remoe_lambda_ws * terms["ws"])
    return (lm + cfg.remoe_lambda_kl * terms["trust"] + a_reuse * cfg.remoe_lambda_reuse * terms["reuse"]
            + a_loc * locality)


def linear_schedule(warmup_steps: int, total_steps: int):
    """Learning-rate factor: linear warm-up, then linear decay to zero."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return factor


# -- model setup ----------------------------------------------------------------------------------------------------------


def prepare_remoe_model(model, cfg: ReMoEConfig) -> OffloadRuntime:
    """Plain-router gates (zero cache bonus, frozen) whose router weights train; the original weights stay as the
    teacher / trust reference. Everything else is frozen."""
    runtime = attach(model, capacity=cfg.capacity, mode="simulated", policy=cfg.policy)
    attach_gate(model, runtime, gate_type="linear")
    for p in model.parameters():
        p.requires_grad_(False)
    for gate in runtime.gates:
        gate.keep_teacher_copy()
        gate.w_hidden.requires_grad_(True)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return runtime


class ReMoETrainer(GateTrainer):
    """`GateTrainer` with the ReMoE objective: no cache in the loss, router weights in fp32 master copies."""

    def __init__(self, model, runtime: OffloadRuntime, cfg: ReMoEConfig, train_data, val_data, run_dir: Path):
        super().__init__(model, runtime, cfg, train_data, val_data, run_dir)
        self.weights = [gate.w_hidden for gate in runtime.gates]
        self.masters = [w.detach().float().clone() for w in self.weights]
        self.params = self.masters
        self.optimizer = torch.optim.AdamW(self.masters, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, linear_schedule(cfg.lr_warmup, cfg.steps))
        self.ref_logits: dict[int, torch.Tensor] = {}
        for gate in runtime.gates:
            gate.register_forward_pre_hook(self._capture_reference)

    def _capture_reference(self, gate, args):
        """Trust reference: the frozen original router on the hidden states this gate is given (no gradient)."""
        if self.runtime.record is None or self.runtime.teacher:
            return
        with torch.no_grad():
            hidden = args[0].reshape(-1, gate.hidden_dim)
            self.ref_logits[gate._edgemoe_layer] = F.linear(hidden.detach(), gate.w_hidden_teacher).float()

    # -- one sequence ----------------------------------------------------------------------------------------------

    def sequence_terms(self, input_ids, prompt_len, backward: bool, teacher: torch.Tensor | None = None,
                       step: int | None = None) -> tuple[dict, dict]:
        """Forward (and backward) of one sequence. Returns `(metrics, record)`: the loss terms and every layer's
        routing (for the cache replay)."""
        cfg = self.cfg
        num_tokens = input_ids.shape[1]
        start = 0 if cfg.remoe_positions == "all" else prompt_len  # first token the routing losses use
        lm_from = 1 if cfg.remoe_positions == "all" else prompt_len  # first token the LM loss predicts
        logits_to_keep = num_tokens - lm_from + 1
        # the residency is irrelevant (the cache bonus is zero): all-false masks keep the live cache out of it
        masks = torch.zeros(len(self.runtime.gates), num_tokens, self.num_experts, dtype=torch.bool,
                            device=self.mask_device)
        self.ref_logits = {}
        with torch.set_grad_enabled(backward), self.runtime.mask_mode(masks):
            with self.runtime.recording() as record:
                logits = self._forward(input_ids, logits_to_keep)[:-1]
            targets = input_ids[0, lm_from:].to(logits.device)
            if cfg.remoe_lm_loss == "ce":
                lm = F.cross_entropy(logits.float(), targets)
            else:
                lm = kl_per_position(logits, teacher.to(logits.device)).mean()
            per_layer = [layer_losses(record[layer]["logits"][start:], self.ref_logits[layer][start:],
                                      record[layer]["indices"][start:], cfg) for layer in range(len(record))]
            terms = {k: torch.stack([t[k].to(lm.device) for t in per_layer]).mean() for k in per_layer[0]}
            loss = combine(terms, lm, cfg, self.step if step is None else step)
            if backward:
                (loss / cfg.grad_accum).backward()
        metrics = {"loss": loss.item(), "lm": lm.item(), **{k: v.item() for k, v in terms.items()}}
        return metrics, record

    def _replay_misses(self, record: dict, prompt_len: int, replay: CacheReplay) -> torch.Tensor:
        """Counted miss rate per layer of these routing decisions under the carried LRU cache; commits the replay."""
        topk = torch.stack([record[layer]["indices"].detach().cpu() for layer in range(len(record))])
        result = replay.replay(topk[:, :prompt_len], topk[:, prompt_len:], replay.start_state())
        replay.commit(result)
        positions = torch.zeros(topk.shape[1], dtype=torch.bool)
        positions[prompt_len:] = True
        return counted_miss(record, result.masks, positions)

    # -- training --------------------------------------------------------------------------------------------------

    def train_step(self, batch) -> dict:
        self.model.train()
        for w in self.weights:
            w.grad = None
        metrics = []
        for _ in range(self.cfg.grad_accum):
            input_ids, prompt_len = next(batch)
            input_ids = input_ids.to(self.model.device)
            teacher = None
            if self.cfg.remoe_lm_loss == "kl":
                teacher = self._teacher_logits(input_ids, prompt_len)
            seq, record = self.sequence_terms(input_ids, prompt_len, backward=True, teacher=teacher)
            seq["counted_miss"] = self._replay_misses(record, prompt_len, self.replay).mean().item()
            metrics.append(seq)
            self.sequences_seen += 1
        for w, m in zip(self.weights, self.masters):
            m.grad = w.grad.float() if w.grad is not None else torch.zeros_like(m)
        grad_norm = torch.nn.utils.clip_grad_norm_(self.masters, self.cfg.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        with torch.no_grad():
            for w, m in zip(self.weights, self.masters):
                w.copy_(m)
                w.grad = None
        self.step += 1
        out = {k: sum(m[k] for m in metrics) / len(metrics) for k in metrics[0]}
        out["grad_norm"] = grad_norm.item()
        out["lr"] = self.scheduler.get_last_lr()[0]
        return out

    @torch.no_grad()
    def _teacher_logits(self, input_ids, prompt_len) -> torch.Tensor:
        """The original model's logits at the positions the LM loss uses."""
        lm_from = 1 if self.cfg.remoe_positions == "all" else prompt_len
        with self.runtime.teacher_mode():
            return self._forward(input_ids, input_ids.shape[1] - lm_from + 1)[:-1]

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Validation, comparable with the cache-aware gates' (`GateTrainer.evaluate`): KL(original || ReMoE) on the
        answer positions and the counted decode miss rate under a carried LRU cache (fresh per evaluation), at the
        configured capacity (`val_counted_miss`) and at each of `remoe_eval_capacities`; plus the ReMoE terms."""
        self.model.eval()
        cfg = self.cfg
        num_layers, num_experts = len(self.runtime.gates), self.num_experts
        capacities = sorted({*cfg.remoe_eval_capacities, *([cfg.capacity] if isinstance(cfg.capacity, int) else [])})
        replays = {c: CacheReplay(num_layers, num_experts, c, policy=cfg.policy) for c in capacities}
        replays["config"] = self._new_replay()
        metrics = []
        for index in range(min(cfg.eval_sequences, len(self.val_data))):
            input_ids, prompt_len = self.val_data[index]
            input_ids = input_ids.to(self.model.device)
            answer_len = input_ids.shape[1] - prompt_len
            with self.runtime.teacher_mode():
                teacher_answer = self._forward(input_ids, answer_len + 1)[:-1]
            teacher = self._teacher_logits(input_ids, prompt_len) if cfg.remoe_lm_loss == "kl" else None
            seq, record = self.sequence_terms(input_ids, prompt_len, backward=False, teacher=teacher)
            # the student's answer logits again, for the KL used by every method (cheap next to the teacher pass)
            masks = torch.zeros(num_layers, input_ids.shape[1], num_experts, dtype=torch.bool, device=self.mask_device)
            with self.runtime.mask_mode(masks):
                student_answer = self._forward(input_ids, answer_len + 1)[:-1]
            seq["kl"] = kl_per_position(student_answer, teacher_answer.to(student_answer.device)).mean().item()
            seq["counted_miss"] = self._replay_misses(record, prompt_len, replays["config"]).mean().item()
            for c in capacities:
                seq[f"counted_miss_cap{c}"] = self._replay_misses(record, prompt_len, replays[c]).mean().item()
            metrics.append(seq)
        return {f"val_{k}": sum(m[k] for m in metrics) / len(metrics) for k in metrics[0]}

    def fit(self):
        cfg = self.cfg
        batch = self.train_data.stream(cfg.seed, start=self.sequences_seen)
        log_path = self.run_dir / "metrics.jsonl"
        if self.step == 0:
            first = {"step": 0, **self.evaluate()}  # the original routers, as the reference point
            with open(log_path, "a") as f:
                f.write(json.dumps(first) + "\n")
            print(json.dumps(first), flush=True)
        while self.step < cfg.steps:
            t0 = time.perf_counter()
            metrics = self.train_step(batch)
            metrics["seconds"] = time.perf_counter() - t0
            metrics["step"] = self.step
            if self.step % cfg.eval_every == 0 or self.step == cfg.steps:
                metrics.update(self.evaluate())
            if self.step % cfg.log_every == 0 or "val_loss" in metrics:
                with open(log_path, "a") as f:
                    f.write(json.dumps(metrics) + "\n")
                print(json.dumps(metrics), flush=True)
            if self.step % cfg.save_every == 0 or self.step == cfg.steps:
                self.save_checkpoint()

    # -- checkpoints -----------------------------------------------------------------------------------------------

    def save_checkpoint(self) -> Path:
        directory = self.run_dir / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        state = {
            "gates": gate_state(self.runtime),  # holds the trained router weights (`w_hidden`)
            "masters": [m.detach().cpu() for m in self.masters],
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "step": self.step,
            "sequences_seen": self.sequences_seen,
            "replay_state": vars(self.replay.state),
            "config": self.cfg.to_dict(),
            "method": "remoe",
        }
        path = directory / f"step_{self.step:06d}.pt"
        torch.save(state, path)
        torch.save(state, directory / "latest.pt")
        return path

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        load_gate_state(self.runtime, state["gates"])
        with torch.no_grad():
            for m, saved in zip(self.masters, state["masters"]):
                m.copy_(saved)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = state["step"]
        self.sequences_seen = state["sequences_seen"]
        for name, value in state["replay_state"].items():
            setattr(self.replay.state, name, value)


def router_weights(checkpoint: str | Path) -> list[torch.Tensor]:
    """The router weights `[E, H]` per layer stored in a gate checkpoint (ReMoE, or any run that trained them)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = [entry.get("w_hidden") for entry in state["gates"]]
    if any(w is None for w in weights):
        raise ValueError(f"{checkpoint} does not hold trained router weights")
    return weights


def set_router_weights(model, weights: list[torch.Tensor]) -> int:
    """Copy `weights` into the model's original routers (`mlp.gate.weight` of each MoE block, in layer order), so the
    model routes with them and no gate is needed. Returns the number of routers set."""
    routers = [m.gate for m in model.modules() if hasattr(m, "experts") and hasattr(getattr(m, "gate", None), "weight")]
    if len(routers) != len(weights):
        raise ValueError(f"Found {len(routers)} routers for {len(weights)} weight tensors")
    with torch.no_grad():
        for router, w in zip(routers, weights):
            if router.weight.shape != w.shape:
                raise ValueError(f"Router weight {tuple(router.weight.shape)} vs {tuple(w.shape)}")
            router.weight.copy_(w.to(router.weight.device, router.weight.dtype))
    return len(routers)
