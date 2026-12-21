"""The τ selector (moe_offload/selector.py) and joint training of gate, scorer and selector (train/selector_joint.py)."""

import json

import pytest
import torch

from moe_offload.selector import TauSelector, keep_probs, load_selector, runs
from moe_offload.train.data import SequenceDataset
from moe_offload.train.eviction import NEVER_STEPS, dense_probs
from moe_offload.train.eviction_replay import LearnedReplay
from moe_offload.train.joint import JointTrainer
from moe_offload.train.losses import expected_miss
from moe_offload.train.selector_joint import (
    SelectiveReplay,
    SelectorConfig,
    SelectorTrainer,
    expected_miss_kept,
)
from moe_offload.train.trainer import prepare_model
from test_eviction import EXPERTS, LAYERS, full_traces
from test_eviction_replay import scorer_for


K = 3  # top-k of full_traces


def dense_logits(seq):
    """`[L, T, E]` logits whose top-k are the trace's routed experts, in rank order."""
    logits = torch.full((LAYERS, seq["logits"].shape[1], EXPERTS), -30.0)
    return logits.scatter(-1, seq["index"].long(), seq["logits"].float())


def force_tau(selector: TauSelector, tau: int) -> TauSelector:
    with torch.no_grad():
        selector.net[-1].bias.zero_()
        selector.net[-1].bias[tau - 1] = 20.0
    return selector


# -- the selector -------------------------------------------------------------------------------------------------


def test_keep_probs_are_p_tau_greater_than_rank():
    scores = torch.randn(5, 4)
    p = torch.softmax(scores, -1)
    q = keep_probs(scores)
    for r in range(4):
        expected = sum(p[:, j] for j in range(4) if j + 1 > r)  # class j is τ = j + 1
        torch.testing.assert_close(q[:, r], expected)
    assert torch.allclose(q[:, 0], torch.ones(5))


def test_runs_rule():
    cached = torch.tensor([[False, True, False, False]])
    assert runs(torch.tensor([2]), cached).tolist() == [[True, True, False, False]]
    assert runs(torch.tensor([4]), cached).tolist() == [[True] * 4]
    assert runs(torch.tensor([1]), cached).tolist() == [[True, True, False, False]]


def test_selector_starts_at_tau_k_and_round_trips(tmp_path):
    sel = TauSelector(LAYERS, K, hidden=8, init_keep=0.9)
    scores = sel(torch.rand(7, 3 * K + 1), 1)
    torch.testing.assert_close(torch.softmax(scores, -1)[:, -1], torch.full((7,), 0.9))
    assert (TauSelector.choose(scores, sample=False) == K).all()
    from moe_offload.selector import save_selector

    save_selector(sel, tmp_path / "s.pt")
    again = load_selector(tmp_path / "s.pt")
    assert all(torch.equal(a, b) for a, b in zip(sel.state_dict().values(), again.state_dict().values()))


# -- the replay ---------------------------------------------------------------------------------------------------


def run_both(seqs, selector, capacity=4):
    scorer = scorer_for(seqs, [capacity])
    plain = LearnedReplay(LAYERS, EXPERTS, capacity, scorer)
    ours = SelectiveReplay(LAYERS, EXPERTS, capacity, scorer, selector)
    ours.selector_active = True
    for r in (plain, ours):
        r.collect_rate = 1.0
    out = []
    for s in seqs:
        probs = dense_probs(s["logits"], s["index"], EXPERTS)
        a = plain.replay(s["prompt"], s["answer"], plain.start_state(), probs=probs)
        b = ours.replay(s["prompt"], s["answer"], ours.start_state(), probs=probs, logits=dense_logits(s))
        plain.commit(a)
        ours.commit(b)
        out.append((s, a, b))
    return out


def test_tau_k_reproduces_the_learned_replay_exactly():
    seqs = full_traces(31, num_sequences=4, answer=(10, 15))
    for _, a, b in run_both(seqs, TauSelector(LAYERS, K, hidden=8)):  # argmax τ = k: nothing skipped
        assert torch.equal(a.masks, b.masks)
        assert torch.equal(a.answer_misses, b.answer_misses)
        assert torch.equal(a.prompt_misses, b.prompt_misses)
        assert not b.skipped.any() and (b.tau == K).all()
        assert (a.decisions is None) == (b.decisions is None)
        if a.decisions is not None:
            for key in a.decisions:
                assert torch.equal(a.decisions[key], b.decisions[key]), key


def test_tau_1_skips_uncached_lower_ranks_and_labels_count_only_runs():
    seqs = full_traces(32, num_sequences=3, answer=(12, 16))
    for s, a, b in run_both(seqs, force_tau(TauSelector(LAYERS, K, hidden=8), 1)):
        P = s["prompt"].shape[1]
        assert (b.tau == 1).all()
        assert not b.skipped[:, :P].any()
        answer = s["answer"].long()
        for t in range(answer.shape[1]):
            resident = b.masks[:, P + t]
            for layer in range(LAYERS):
                ids = answer[layer, t]  # rank order
                skipped = b.skipped[layer, P + t]
                # rank 0 and cached experts run; the other uncached ones are skipped; nothing else is
                expected = torch.zeros(EXPERTS, dtype=torch.bool)
                for r, e in enumerate(ids.tolist()):
                    if r > 0 and not resident[layer, e]:
                        expected[e] = True
                assert torch.equal(skipped, expected)
        assert (b.answer_misses <= 1).all()  # only rank 0 can miss
        assert b.answer_misses.sum() <= a.answer_misses.sum()
        if b.decisions is not None:
            assert b.decisions["dist"][b.decisions["valid"]].min() >= 1


def test_labels_are_the_next_run_after_the_step():
    L, A, E = 2, 6, 5
    g = torch.Generator().manual_seed(0)
    executed = torch.rand(L, A, E, generator=g) > 0.6
    ids = torch.arange(L * E, dtype=torch.int32).reshape(L, E)  # one row per layer: every expert of the layer
    pending = [(t, {"ids": ids.clone(), "dist": torch.zeros(L, E, dtype=torch.int32)}) for t in (0, 2, 5)]
    steps = [t for t, _ in pending]
    for t, group in zip(steps, SelectiveReplay._label(pending, executed)):
        for layer in range(L):
            for e in range(E):
                later = [u for u in range(t + 1, A) if executed[layer, u, e]]
                assert int(group["dist"][layer, e]) == (later[0] - t if later else NEVER_STEPS)


def test_expected_miss_kept_with_ones_is_expected_miss():
    T, E = 5, 8
    record = {layer: {"logits": torch.randn(T, E)} for layer in range(2)}
    masks = torch.rand(2, T, E) > 0.5
    pos = torch.tensor([False, True, True, True, True])
    ones = {layer: torch.ones(T, E) for layer in range(2)}
    for top_m in (None, 4):
        torch.testing.assert_close(expected_miss_kept(record, masks, pos, ones, top_m),
                                   expected_miss(record, masks, pos, top_m))


# -- the trainer on the tiny model ----------------------------------------------------------------------------------


def settings(tmp_path, **overrides):
    out = dict(dataset=str(tmp_path), capacity=6, grad_accum=2, steps=4, gradient_checkpointing=False,
               eval_sequences=2, eval_every=1000, save_every=1000, log_every=1, output_dir=str(tmp_path / "runs"),
               gate_type="factored", gate_bonus="diag", miss_loss="top_m", miss_top_m=8, lam=1.0,
               joint_hidden=8, joint_sample_rate=1.0, joint_warmup_steps=1, joint_warmup_epochs=2,
               joint_scorer_batch=32, joint_scorer_updates=2,
               selector_hidden=8, selector_start=1, selector_init_keep=0.5)
    out.update(overrides)
    return out


def make(tmp_path, directory, **overrides):
    from test_offload import tiny_model
    from test_train import DEVICE

    cfg = SelectorConfig(**settings(tmp_path, **overrides))
    model = tiny_model().to(DEVICE)
    runtime = prepare_model(model, cfg)
    data = SequenceDataset(tmp_path, "train", 64, 64)
    directory.mkdir(parents=True, exist_ok=True)
    return SelectorTrainer(model, runtime, cfg, data, data, directory)


@pytest.fixture
def dataset(tmp_path):
    from test_train import write_dataset

    write_dataset(tmp_path, num=6, seed=0)
    return tmp_path


@pytest.mark.usefixtures("torch_kernels")
def test_selector_off_is_joint_training(dataset):
    trainer = make(dataset, dataset / "run")
    ids, prompt_len = trainer.train_data[0]
    ids = ids.to(trainer.model.device)
    masks, _ = trainer.compute_masks(ids, prompt_len, trainer._new_replay())
    ours = trainer.sequence_losses(ids, prompt_len, masks, backward=False)
    joint = JointTrainer.sequence_losses(trainer, ids, prompt_len, masks, backward=False)
    for key in joint:
        assert ours[key] == joint[key], key
    assert ours["skip_rate"] == 0.0


@pytest.mark.usefixtures("torch_kernels")
def test_no_skip_selector_leaves_the_kl_unchanged(dataset):
    # active selector that keeps everything (τ = k): same KL as without it; the miss term is discounted by q
    trainer = make(dataset, dataset / "run")
    trainer.selector_active = True
    ids, prompt_len = trainer.train_data[0]
    ids = ids.to(trainer.model.device)
    masks, replayed = trainer.compute_masks(ids, prompt_len, trainer._new_replay())  # argmax: τ = k
    assert replayed.skipped is not None and not replayed.skipped.any()
    ours = trainer.sequence_losses(ids, prompt_len, masks, backward=False)
    trainer._replayed = None
    plain = trainer.sequence_losses(ids, prompt_len, masks, backward=False)
    assert ours["kl"] == pytest.approx(plain["kl"], abs=1e-6)
    assert ours["expected_miss"] <= plain["expected_miss"] + 1e-6
    assert ours["counted_miss"] == pytest.approx(plain["counted_miss"])


@pytest.mark.usefixtures("torch_kernels")
@pytest.mark.parametrize("checkpointing", [False, True])
def test_skips_reach_the_output_and_the_selector_gets_gradients(dataset, checkpointing):
    trainer = make(dataset, dataset / "run", gradient_checkpointing=checkpointing)
    trainer.model.train()  # checkpointing only recomputes in train mode
    trainer.selector_active = True
    force_tau(trainer.selector, 1)
    with torch.no_grad():
        trainer.selector.net[-1].bias[0] = 2.0  # mostly τ = 1, not saturated
    ids, prompt_len = trainer.train_data[0]
    ids = ids.to(trainer.model.device)
    masks, replayed = trainer.compute_masks(ids, prompt_len, trainer._new_replay())
    assert replayed.skipped.any()
    trainer.selector.zero_grad()
    out = trainer.sequence_losses(ids, prompt_len, masks, backward=True)
    assert out["skip_rate"] > 0 and out["counted_miss"] < out["requested_miss"]
    assert out["kl"] > 0
    grads = [p.grad for p in trainer.selector.parameters()]
    assert all(g is not None for g in grads) and any(g.abs().sum() > 0 for g in grads)


@pytest.mark.usefixtures("torch_kernels")
@pytest.mark.parametrize("train_gate", [True, False])
def test_training_switches_on_trains_and_round_trips(dataset, train_gate):
    trainer = make(dataset, dataset / "run", selector_train_gate=train_gate)
    gate_before = [p.detach().clone() for g in trainer.runtime.gates for p in g.residency_parameters()]
    stream = trainer.train_data.stream(0)
    trainer.train_step(stream)  # warm-up step; then the scorer and (step >= 1) the selector switch on
    assert trainer.scorer_active and trainer.selector_active and trainer.replay.selector_active
    sel_before = [p.detach().clone() for p in trainer.selector.parameters()]
    out = trainer.train_step(stream)
    assert out["selector_active"] == 1.0 and "skip_rate" in out and "scorer_loss" in out
    assert any(not torch.equal(p, b) for p, b in zip(trainer.selector.parameters(), sel_before))
    gate_after = [p.detach() for g in trainer.runtime.gates for p in g.residency_parameters()]
    changed = any(not torch.equal(a, b) for a, b in zip(gate_after, gate_before))
    assert changed == train_gate
    val = trainer.evaluate()
    assert 0.0 <= val["val_counted_miss"] <= val["val_requested_miss"] <= 1.0

    trainer.save_checkpoint()
    again = make(dataset, dataset / "again", selector_train_gate=train_gate)
    again.load_checkpoint(trainer.run_dir / "checkpoints" / "latest.pt")
    assert again.selector_active and again.replay.selector_active and again.step == trainer.step
    assert all(torch.equal(a, b) for a, b in zip(again.selector.state_dict().values(),
                                                  trainer.selector.state_dict().values()))
    plain = load_selector(trainer.run_dir / "checkpoints" / "latest_selector.pt")
    assert all(torch.equal(a.cpu(), b.cpu())
               for a, b in zip(plain.state_dict().values(), trainer.selector.state_dict().values()))

    trainer.fit()
    assert (trainer.run_dir / "selector.pt").exists() and (trainer.run_dir / "scorer.pt").exists()
    lines = [json.loads(line) for line in open(trainer.run_dir / "metrics.jsonl")]
    assert lines[-1]["step"] == 4 and lines[-1]["selector_active"] == 1.0
