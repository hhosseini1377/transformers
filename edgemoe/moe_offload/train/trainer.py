"""Training loop for the cache-aware gates.

One sequence (batch size 1) per micro-step:
  (a) routing pass, no grad: route with the current gates under the current masks, record each layer's top-k
  (b) replay: run those choices through the simulated cache, from the stream's carried-over state -> per-token masks
      (a) and (b) repeat `mask_iterations` times, so the masks follow the gates as they train
  (c) teacher pass, no grad: the original routers (teacher mode)
  (d) training pass: gates read the masks; loss = KL(teacher || student) + lam * expected miss; backward
`grad_accum` micro-steps make one optimizer step. Only the gates' residency weights train (and their hidden weights
with `train_hidden_weights`); the model itself is frozen.
"""

import json
import time
from pathlib import Path

import torch

from ..config import TrainConfig
from ..gate import gate_config
from ..patch import OffloadRuntime, attach, attach_gate
from .losses import counted_miss, expected_miss, kl_per_position
from .replay import CacheReplay, replayed_masks


def load_base_model(model_path: str, device_map: str = "auto"):
    """The checkpoint with every weight on the GPU(s), as training and evaluation need (simulated mode)."""
    from ..models import load_model

    return load_model(model_path, device_map=device_map)


def prepare_model(model, cfg: TrainConfig) -> OffloadRuntime:
    """Attach a simulated cache and cache-aware gates, freeze the model, and make the gate weights trainable."""
    runtime = attach(model, capacity=cfg.capacity, mode="simulated", policy=cfg.policy)
    attach_gate(model, runtime, **cfg.gate_options())
    for p in model.parameters():
        p.requires_grad_(False)
    for gate in runtime.gates:
        for p in gate.residency_parameters():
            p.requires_grad_(True)
        if cfg.train_hidden_weights:
            gate.keep_teacher_copy()
            gate.w_hidden.requires_grad_(True)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return runtime


def trainable_parameters(runtime: OffloadRuntime) -> list[torch.nn.Parameter]:
    return [p for gate in runtime.gates for p in gate.parameters() if p.requires_grad]


class GateTrainer:
    def __init__(self, model, runtime: OffloadRuntime, cfg: TrainConfig, train_data, val_data, run_dir: Path):
        self.model, self.runtime, self.cfg = model, runtime, cfg
        self.train_data, self.val_data = train_data, val_data
        self.run_dir = Path(run_dir)
        self.num_layers = runtime.residency.num_layers
        self.num_experts = runtime.residency.num_experts
        self.mask_device = runtime.residency.device

        self.params = trainable_parameters(runtime)
        self.optimizer = torch.optim.AdamW(self.params, lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.replay = self._new_replay()
        self.step = 0  # optimizer steps done
        self.sequences_seen = 0

    def _new_replay(self) -> CacheReplay:
        if getattr(self.cfg, "eviction_scorer", ""):  # the learned eviction policy instead of LRU / LFU
            from .eviction_replay import LearnedReplay

            return LearnedReplay(
                self.num_layers,
                self.num_experts,
                self.runtime.residency.capacity.tolist(),
                self.cfg.eviction_scorer,
                carry=self.cfg.cache_init == "carry",
                device=self.mask_device,  # the scorer runs at every replayed token: keep it on the GPU
            )
        return CacheReplay(
            self.num_layers,
            self.num_experts,
            self.runtime.residency.capacity.tolist(),  # cfg.capacity resolved per layer
            policy=self.cfg.policy,
            carry=self.cfg.cache_init == "carry",
        )

    # -- passes ----------------------------------------------------------------------------------------------------

    def _forward(self, input_ids: torch.Tensor, logits_to_keep: int):
        return self.model(input_ids=input_ids, use_cache=False, logits_to_keep=logits_to_keep).logits[0]

    @torch.no_grad()
    def compute_masks(self, input_ids: torch.Tensor, prompt_len: int, replay: CacheReplay):
        """(a)+(b): per-token masks `[L, T, E]` from the current gates' routing, replayed from the stream's state."""
        return replayed_masks(self.model, self.runtime, input_ids, prompt_len, replay, self.cfg.mask_iterations)

    def _positions(self, num_tokens: int, prompt_len: int):
        """Which logits enter the KL, and which token positions enter the miss term."""
        answer_len = num_tokens - prompt_len
        if self.cfg.kl_positions == "answer":
            logits_to_keep = answer_len + 1  # positions prompt-1 .. T-1; the last one predicts beyond the answer
        else:
            logits_to_keep = 0  # all positions
        miss_positions = torch.zeros(num_tokens, dtype=torch.bool)
        miss_positions[prompt_len:] = True
        return logits_to_keep, miss_positions

    def sequence_losses(self, input_ids, prompt_len, masks, backward: bool) -> dict:
        """(c)+(d): KL and expected miss on one sequence; backpropagates `(kl + lam * miss) / grad_accum` if asked."""
        num_tokens = input_ids.shape[1]
        logits_to_keep, miss_positions = self._positions(num_tokens, prompt_len)

        with torch.no_grad(), self.runtime.teacher_mode():
            teacher = self._forward(input_ids, logits_to_keep)[:-1]

        # the backward pass stays inside mask mode: gradient checkpointing recomputes the gates and needs the masks
        with torch.set_grad_enabled(backward), self.runtime.mask_mode(masks):
            with self.runtime.recording() as record:
                student = self._forward(input_ids, logits_to_keep)[:-1]
            kl = kl_per_position(student, teacher.to(student.device)).mean()
            top_m = self.cfg.miss_top_m if self.cfg.miss_loss == "top_m" else None
            miss = expected_miss(record, masks, miss_positions, top_m=top_m)
            loss = kl.to(miss.device) + self.cfg.lam * miss
            if backward:
                (loss / self.cfg.grad_accum).backward()
        metrics = {
            "loss": loss.item(),
            "kl": kl.item(),
            "expected_miss": miss.item(),
            "counted_miss": counted_miss(record, masks, miss_positions).mean().item(),
        }
        if "scale" in record[0]:
            # mean token scale of the cache bonus over answer positions (token-scaled gates)
            scales = [record[layer]["scale"][miss_positions.to(record[layer]["scale"].device), 0] for layer in record]
            metrics["gate_scale"] = torch.stack([s.float().mean().cpu() for s in scales]).mean().item()
        return metrics

    # -- training ----------------------------------------------------------------------------------------------------

    def train_step(self, batch) -> dict:
        """One optimizer step over `grad_accum` sequences from `batch` (an iterator). Returns averaged metrics."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        metrics = []
        for _ in range(self.cfg.grad_accum):
            input_ids, prompt_len = next(batch)
            input_ids = input_ids.to(self.model.device)
            masks, replayed = self.compute_masks(input_ids, prompt_len, self.replay)
            seq = self.sequence_losses(input_ids, prompt_len, masks, backward=True)
            self.replay.commit(replayed)
            seq["prefill_misses"] = replayed.prompt_misses.float().mean().item()
            seq["replay_answer_miss_rate"] = replayed.answer_misses.float().mean().item() / self.top_k
            metrics.append(seq)
            self.sequences_seen += 1
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip)
        self.optimizer.step()
        self.step += 1
        out = {k: sum(m[k] for m in metrics) / len(metrics) for k in metrics[0]}
        out["grad_norm"] = grad_norm.item()
        return out

    @property
    def top_k(self) -> int:
        return self.runtime.gates[0].top_k

    @torch.no_grad()
    def calibrate_features(self) -> dict | None:
        """Standardize the factored gates' scale features before training.

        Per layer, the mean and standard deviation of each feature over the answer tokens of the first
        `feature_calibration_sequences` training sequences, with masks replayed from the (still untrained) gates.
        Returns the per-feature averages over layers, or None if the gates have no features.
        """
        gates = self.runtime.gates
        if not any(g.gate_type == "factored" and g.config["scale_features"] for g in gates):
            return None
        self.model.eval()
        replay = self._new_replay()
        collected = [[] for _ in gates]
        for index in range(min(self.cfg.feature_calibration_sequences, len(self.train_data))):
            input_ids, prompt_len = self.train_data[index]
            input_ids = input_ids.to(self.model.device)
            masks, replayed = self.compute_masks(input_ids, prompt_len, replay)
            with self.runtime.mask_mode(masks), self.runtime.recording() as record:
                self._forward(input_ids, logits_to_keep=1)
            replay.commit(replayed)
            for layer in range(len(gates)):
                collected[layer].append(record[layer]["features"][prompt_len:].float().cpu())
        means, stds = [], []
        for layer, gate in enumerate(gates):
            values = torch.cat(collected[layer])
            mean, std = values.mean(0), values.std(0)
            gate.set_feature_stats(mean, std)
            means.append(mean)
            stds.append(std)
        names = gates[0].config["scale_features"]
        mean, std = torch.stack(means).mean(0), torch.stack(stds).mean(0)
        return {name: {"mean": mean[i].item(), "std": std[i].item()} for i, name in enumerate(names)}

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Teacher-forced validation: KL and miss rates on the first `eval_sequences` validation sequences, with masks
        from the current gates and a fresh cache stream (so training's stream is untouched)."""
        self.model.eval()
        replay = self._new_replay()
        metrics = []
        for index in range(min(self.cfg.eval_sequences, len(self.val_data))):
            input_ids, prompt_len = self.val_data[index]
            input_ids = input_ids.to(self.model.device)
            masks, replayed = self.compute_masks(input_ids, prompt_len, replay)
            seq = self.sequence_losses(input_ids, prompt_len, masks, backward=False)
            replay.commit(replayed)
            metrics.append(seq)
        return {f"val_{k}": sum(m[k] for m in metrics) / len(metrics) for k in metrics[0]}

    def fit(self):
        cfg = self.cfg
        batch = self.train_data.stream(cfg.seed, start=self.sequences_seen)
        log_path = self.run_dir / "metrics.jsonl"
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
            "gates": gate_state(self.runtime),
            "optimizer": self.optimizer.state_dict(),
            "step": self.step,
            "sequences_seen": self.sequences_seen,
            "replay_state": vars(self.replay.state),
            "config": self.cfg.to_dict(),
        }
        path = directory / f"step_{self.step:06d}.pt"
        torch.save(state, path)
        torch.save(state, directory / "latest.pt")
        return path

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=False)
        load_gate_state(self.runtime, state["gates"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        self.sequences_seen = state["sequences_seen"]
        for name, value in state["replay_state"].items():
            setattr(self.replay.state, name, value)
        # saved from the replay's device, loaded on the CPU: back to where the replay runs (GPU for learned eviction)
        self.replay.state = self.replay.state.to(self.replay.device)


def gate_state(runtime: OffloadRuntime) -> list[dict]:
    """The trained part of every gate, in layer order (small: what a checkpoint or a result needs).

    Each entry has the gate's config, every parameter and buffer except the original router's `w_hidden` (stored only
    if it was trained), so evaluation can rebuild identical gates.
    """
    state = []
    for gate in runtime.gates:
        entry = {"config": dict(gate.config)}
        for name, p in gate.named_parameters():
            if name != "w_hidden":
                entry[name] = p.detach().cpu()
        for name, b in gate.named_buffers():
            if name != "w_hidden_teacher":
                entry[name] = b.detach().cpu()
        entry["w_hidden"] = gate.w_hidden.detach().cpu() if gate.w_hidden.requires_grad else None
        state.append(entry)
    return state


def _saved_config(saved: dict) -> dict:
    if "config" in saved:
        return saved["config"]
    return gate_config(saved.get("gate_type", "linear"))  # older checkpoints: linear or token-scaled gates


def load_gate_state(runtime: OffloadRuntime, state: list[dict]) -> None:
    if len(state) != len(runtime.gates):
        raise ValueError(f"Checkpoint has {len(state)} gates, the model has {len(runtime.gates)}")
    with torch.no_grad():
        for gate, saved in zip(runtime.gates, state):
            if _saved_config(saved) != gate.config:
                raise ValueError(f"Checkpoint has gates {_saved_config(saved)}, the model has gates {gate.config}")
            tensors = {**dict(gate.named_parameters()), **dict(gate.named_buffers())}
            for name, value in saved.items():
                if name not in ("config", "gate_type") and value is not None:
                    tensors[name].copy_(value)


def checkpoint_gate_config(path: str | Path) -> dict:
    """The gate config a checkpoint was trained with: pass it to `attach_gate(model, runtime, **config)`."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    return _saved_config(state["gates"][0])


def checkpoint_gate_type(path: str | Path) -> str:
    return checkpoint_gate_config(path)["gate_type"]


def load_gate_checkpoint(runtime: OffloadRuntime, path: str | Path) -> None:
    """Load trained gate weights (from a trainer checkpoint) into an attached model's gates."""
    load_gate_state(runtime, torch.load(path, map_location="cpu", weights_only=False)["gates"])
