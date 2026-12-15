"""Train the factored gate and the learned eviction policy together, in one loop.

Every gate training step replays its sequences' routing through the simulated cache to get the residency masks
(`GateTrainer`). Here that replay is a `LearnedReplay` driven by the scorer being trained, and it also records a sample of
its eviction decisions, labelled with Belady distances from the gate's current routing (within the sequence: later
sequences are not routed yet). After every gate optimizer step the scorer takes `joint_scorer_updates` gradient steps
on decisions from a buffer of the most recent ones (online DAgger: the decisions come from the current scorer acting on
the current gate's routing). The replay holds the scorer object itself, so the next sequence already uses the update.

Warm-up: an untrained scorer evicts at random, so for the first `joint_warmup_steps` gate steps the replay evicts by LRU
while recording decisions; then the scorer's feature normalization is set from them, it is fitted for
`joint_warmup_epochs` epochs and takes over. Validation (`evaluate`) is closed-loop: a fresh cache under the current
scorer (LRU during the warm-up).

Checkpoints hold the gates (as usual) and the scorer (+ its optimizer); the decision buffer is not saved (it refills).
`latest_scorer.pt` next to the checkpoints is a plain scorer file for `eval_closed_loop.py` / `record_traces.py`.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import TrainConfig, _load
from .eviction import FEATURE_SETS, EvictionScorer, concat, listwise_loss, normalization, save_scorer, train_scorer
from .eviction_replay import LearnedReplay
from .trainer import GateTrainer


@dataclass(frozen=True)
class JointConfig(TrainConfig):
    """`TrainConfig` plus the scorer's training (the gate's settings are the usual ones)."""

    joint_hidden: int = 64  # scorer MLP width
    joint_features: str = "base"  # scorer input features: base, seq or seq_near (eviction.FEATURE_SETS)
    joint_arch: str = "shared"  # scorer architecture: shared, head or separate (eviction.ARCHS)
    joint_sample_rate: float = 0.05  # share of each sequence's decode steps whose eviction decisions are recorded
    joint_buffer: int = 200_000  # most recent decisions kept for the scorer's updates
    joint_scorer_lr: float = 1.0e-3
    joint_scorer_batch: int = 512
    joint_scorer_updates: int = 4  # scorer gradient steps after every gate optimizer step
    joint_aux_weight: float = 0.1  # weight of the distance regression in the scorer's loss
    joint_warmup_steps: int = 200  # gate steps under LRU while the first decisions are recorded
    joint_warmup_epochs: int = 4  # epochs over those decisions before the scorer takes over

    def __post_init__(self):
        super().__post_init__()
        if self.eviction_scorer:
            raise ValueError("Joint training trains its own scorer: leave eviction_scorer empty")
        if not 0 < self.joint_sample_rate <= 1:
            raise ValueError("joint_sample_rate must be in (0, 1]")
        if not isinstance(self.capacity, int):
            raise ValueError("Joint training needs one capacity for every layer (an int)")


def load_joint_config(name_or_path="train_gate", **overrides) -> JointConfig:
    """`JointConfig` from a YAML file in `edgemoe/configs/` (or a path), with optional keyword overrides."""
    return _load(JointConfig, name_or_path, overrides)


class JointTrainer(GateTrainer):
    """`GateTrainer` whose cache replay is the learned eviction policy, trained alongside the gate."""

    def __init__(self, model, runtime, cfg: JointConfig, train_data, val_data, run_dir: Path):
        self.scorer = EvictionScorer(runtime.residency.num_layers, runtime.residency.num_experts,
                                     hidden=cfg.joint_hidden, features=FEATURE_SETS[cfg.joint_features],
                                     arch=cfg.joint_arch)
        self.scorer_active = False  # False: LRU during the warm-up
        super().__init__(model, runtime, cfg, train_data, val_data, run_dir)  # builds self.replay (_new_replay)
        self.scorer_optimizer = torch.optim.AdamW(self.scorer.parameters(), lr=cfg.joint_scorer_lr, weight_decay=1e-4)
        self.buffer: dict | None = None
        self.scorer_generator = torch.Generator().manual_seed(cfg.seed)

    def _new_replay(self) -> LearnedReplay:
        # on the cache's device (the GPU in training): the scorer runs at every replayed token
        self.scorer.to(self.mask_device)
        replay = LearnedReplay(self.num_layers, self.num_experts, self.runtime.residency.capacity.tolist(),
                               self.scorer, carry=self.cfg.cache_init == "carry", device=self.mask_device)
        replay.use_lru = not self.scorer_active
        return replay

    # -- the scorer's data and updates ---------------------------------------------------------------------------

    def _add(self, decisions: dict | None) -> None:
        if decisions is None:
            return
        self.buffer = concat([self.buffer, decisions])
        n = self.buffer["dist"].shape[0]
        if n > self.cfg.joint_buffer:
            self.buffer = {k: v[n - self.cfg.joint_buffer:] for k, v in self.buffer.items()}

    def _scorer_step(self) -> dict:
        """`joint_scorer_updates` minibatch steps on random decisions of the buffer."""
        cfg = self.cfg
        n = self.buffer["dist"].shape[0]
        self.scorer.train()
        losses, accs = [], []
        for _ in range(cfg.joint_scorer_updates):
            idx = torch.randint(n, (min(cfg.joint_scorer_batch, n),), generator=self.scorer_generator)
            feats, ids, dist, valid, evicted = (self.buffer[k][idx].to(self.mask_device)
                                                for k in ("features", "ids", "dist", "valid", "evicted"))
            loss, acc = listwise_loss(self.scorer(feats, ids), dist, valid, evicted, cfg.joint_aux_weight)
            self.scorer_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.scorer.parameters(), 1.0)
            self.scorer_optimizer.step()
            losses.append(loss.item())
            accs.append(acc.item())
        self.scorer.eval()
        return {"scorer_loss": sum(losses) / len(losses), "scorer_accuracy": sum(accs) / len(accs)}

    def _activate_scorer(self) -> dict:
        """End of the warm-up: normalize on the recorded decisions, fit, and let the scorer evict."""
        self.scorer.set_normalization(*[t.to(self.mask_device) for t in normalization(self.buffer)])
        history = train_scorer(self.scorer, self.buffer, epochs=self.cfg.joint_warmup_epochs,
                               batch_size=self.cfg.joint_scorer_batch, lr=self.cfg.joint_scorer_lr,
                               aux_weight=self.cfg.joint_aux_weight, seed=self.cfg.seed, device=self.mask_device,
                               log=lambda *_: None)
        self.scorer_optimizer = torch.optim.AdamW(self.scorer.parameters(), lr=self.cfg.joint_scorer_lr,
                                                  weight_decay=1e-4)
        self.scorer_active = True
        self.replay.use_lru = False
        return {"scorer_warmup_" + k: v for k, v in history[-1].items() if k != "epoch"}

    # -- training ------------------------------------------------------------------------------------------------

    def train_step(self, batch) -> dict:
        """A gate step (`GateTrainer.train_step`, its replay recording decisions), then the scorer's updates."""
        self.replay.collect_rate = self.cfg.joint_sample_rate
        recorded = []
        original_commit = self.replay.commit

        def commit(result):  # the result the gate step trains on and carries: keep its decisions
            recorded.append(getattr(result, "decisions", None))
            original_commit(result)

        self.replay.commit = commit
        try:
            out = super().train_step(batch)
        finally:
            self.replay.commit = original_commit
            self.replay.collect_rate = 0.0
        for decisions in recorded:
            self._add(decisions)
        out["scorer_active"] = float(self.scorer_active)
        out["decisions_buffered"] = 0 if self.buffer is None else int(self.buffer["dist"].shape[0])
        if not self.scorer_active and self.step >= self.cfg.joint_warmup_steps and self.buffer is not None:
            out.update(self._activate_scorer())
        elif self.scorer_active and self.buffer is not None:
            out.update(self._scorer_step())
        return out

    def save_checkpoint(self) -> Path:
        path = super().save_checkpoint()
        extra = {"scorer": self.scorer.state_dict(), "scorer_config": self.scorer.config,
                 "scorer_optimizer": self.scorer_optimizer.state_dict(), "scorer_active": self.scorer_active}
        for target in (path, path.parent / "latest.pt"):
            state = torch.load(target, map_location="cpu", weights_only=False)
            state.update(extra)
            torch.save(state, target)
        save_scorer(self.scorer, path.parent / "latest_scorer.pt", step=self.step)
        return path

    def load_checkpoint(self, path: Path) -> None:
        super().load_checkpoint(path)
        self.replay.state = self.replay.state.to(self.mask_device)  # saved from the device, loaded on the CPU
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.scorer.load_state_dict(state["scorer"])
        self.scorer_optimizer.load_state_dict(state["scorer_optimizer"])
        self.scorer_active = state["scorer_active"]
        self.replay.use_lru = not self.scorer_active

    def fit(self):
        t0 = time.time()
        super().fit()
        save_scorer(self.scorer, self.run_dir / "scorer.pt", step=self.step, seconds=time.time() - t0)
