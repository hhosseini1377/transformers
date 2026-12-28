"""The τ selector (moe_offload/selector.py) and joint training of gate, scorer and selector (train/selector_joint.py)."""

import json

import pytest
import torch

from moe_offload.gate import NO_DIAG_BONUSES
from moe_offload.selector import FixedTau, FixedTheta, TauSelector, keep_probs, load_selector, runs
from moe_offload.train.data import SequenceDataset
from moe_offload.train.eviction import NEVER_STEPS, dense_probs
from moe_offload.train.eviction_replay import LearnedReplay
from moe_offload.train.joint import JointTrainer
from moe_offload.train.losses import expected_miss
from moe_offload.train.selector_joint import (
    SelectiveReplay,
    SelectorConfig,
    SelectorTrainer,
    count_miss_terms,
    expected_miss_kept,
    soft_topk,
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


def test_soft_topk_sums_to_k_and_matches_numerical_gradients():
    logits = (torch.randn(6, 16) * 3).double()
    m = soft_topk(logits, 4)
    torch.testing.assert_close(m.sum(-1), torch.full((6,), 4.0), atol=1e-3, rtol=0)
    hard = torch.zeros(6, 16).scatter(-1, logits.topk(4).indices, 1.0)
    torch.testing.assert_close(soft_topk(logits, 4, temperature=1e-3), hard, atol=1e-2, rtol=0)
    # raising one logit takes membership from the others: the gradient of the total is 0
    x = logits.float().requires_grad_()
    soft_topk(x, 4).sum().backward()
    assert x.grad.abs().max() < 1e-3
    # and the gradient of one membership agrees with finite differences (through the threshold)
    x = logits.float().requires_grad_()
    soft_topk(x, 4)[:, 0].sum().backward()
    for j in (0, 5):
        d = torch.zeros(6, 16)
        d[:, j] = 0.05
        numeric = (soft_topk(logits.float() + d, 4)[:, 0] - soft_topk(logits.float() - d, 4)[:, 0]) / 0.1
        torch.testing.assert_close(x.grad[:, j], numeric, atol=2e-3, rtol=0)


@pytest.mark.parametrize("top_m", [None, 6])
def test_count_miss_terms_values_and_who_gets_gradients(top_m):
    T, E = 5, 8
    masks = torch.rand(2, T, E) > 0.5
    pos = torch.tensor([False, True, True, True, True])
    logits = [torch.randn(T, E, requires_grad=True) for _ in range(2)]
    keep = {layer: torch.rand(T, E, requires_grad=True) for layer in range(2)}
    record = {layer: {"logits": x, "indices": x.topk(K).indices} for layer, x in enumerate(logits)}

    def hard(q):
        return torch.stack([(~masks[i] * q[i]).gather(-1, record[i]["indices"])[pos].mean() for i in range(2)]).mean()

    # near-zero temperature: the gate's soft count is the actual count, with q ("count") or without ("count_all")
    ones = {i: torch.ones(T, E) for i in range(2)}
    for pays, q in ((False, keep), (True, ones)):
        gate, sel = count_miss_terms(record, masks, pos, keep, K, top_m, 1e-4, gate_pays_skipped=pays)
        torch.testing.assert_close(gate, hard(q), atol=1e-2, rtol=0)
        torch.testing.assert_close(sel, hard(keep))
    gate, sel = count_miss_terms(record, masks, pos, keep, K, top_m)
    grads = torch.autograd.grad(gate, [*logits, *keep.values()], retain_graph=True, allow_unused=True)
    assert all(g.abs().sum() > 0 for g in grads[:2]) and grads[2:] == (None, None)
    grads = torch.autograd.grad(sel, [*logits, *keep.values()], allow_unused=True)
    assert grads[:2] == (None, None) and all(g.abs().sum() > 0 for g in grads[2:])


def test_skip_loss_settings_and_old_configs(tmp_path):
    old = SelectorConfig(**settings(tmp_path)).to_dict()
    for name in ("skip_loss", "lam_skip", "skip_temperature"):
        old.pop(name)
    assert SelectorConfig(**old).skip_loss == "prob"  # a config.json from before these settings
    for bad in (dict(skip_loss="x"), dict(lam_skip=0.1), dict(skip_loss="count", skip_temperature=0.0)):
        with pytest.raises(ValueError):
            SelectorConfig(**settings(tmp_path, **bad))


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


@pytest.mark.usefixtures("torch_kernels")
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("skip_loss", ["count", "count_all"])
def test_count_losses_train_gate_and_selector(dataset, skip_loss, checkpointing):
    trainer = make(dataset, dataset / "run", skip_loss=skip_loss, lam=0.5, lam_skip=2.0,
                   gradient_checkpointing=checkpointing)
    trainer.model.train()
    trainer.selector_active = True
    ids, prompt_len = trainer.train_data[0]
    ids = ids.to(trainer.model.device)
    masks, _ = trainer.compute_masks(ids, prompt_len, trainer._new_replay())
    out = trainer.sequence_losses(ids, prompt_len, masks, backward=True)
    assert out["loss"] == pytest.approx(out["kl"] + 0.5 * out["expected_miss"] + 2.0 * out["selector_miss"], abs=1e-5)
    assert out["selector_miss"] > 0 and out["expected_miss"] > 0
    gate_grads = [p.grad for g in trainer.runtime.gates for p in g.residency_parameters() if p.grad is not None]
    assert any(g.abs().sum() > 0 for g in gate_grads)
    assert any(p.grad.abs().sum() > 0 for p in trainer.selector.parameters())
    stream = trainer.train_data.stream(0)
    trainer.scorer_active = False
    assert trainer.train_step(stream)["loss"] > 0
    assert "val_selector_miss" in trainer.evaluate()


@pytest.mark.parametrize("tau", [1, 2, K])
def test_fixed_tau_is_a_selector_forced_to_tau(tau):
    fixed = FixedTau(LAYERS, K, tau)
    logits, resident = torch.randn(LAYERS, EXPERTS), torch.rand(LAYERS, EXPERTS) > 0.5
    scores, index, cached = fixed.scores(logits, resident, torch.arange(LAYERS))
    assert (TauSelector.choose(scores, sample=True, generator=torch.Generator().manual_seed(0)) == tau).all()
    assert keep_probs(scores).tolist() == [[1.0] * tau + [0.0] * (K - tau)] * LAYERS
    _, want_index, want_cached = TauSelector(LAYERS, K).scores(logits, resident, torch.arange(LAYERS))
    assert torch.equal(index, want_index) and torch.equal(cached, want_cached)
    out = run_both(full_traces(0, 2), fixed), run_both(full_traces(0, 2), force_tau(TauSelector(LAYERS, K), tau))
    for (_, _, a), (_, _, b) in zip(*out):
        assert torch.equal(a.masks, b.masks) and torch.equal(a.skipped, b.skipped) and (a.tau == tau).all()


@pytest.mark.usefixtures("torch_kernels")
def test_selector_with_the_stand_in_gate(dataset):
    # adaptive tau on top of the stand_in gate, with two routing rounds: both train, and the tau spreads are logged
    trainer = make(dataset, dataset / "run", gate_bonus="stand_in", mask_iterations=2, gradient_checkpointing=True)
    stream = trainer.train_data.stream(0)
    out = trainer.train_step(stream)  # selector still off
    assert out["tau_token_std"] == out["tau_layer_std"] == 0.0
    params = {"gate": [p for g in trainer.runtime.gates for p in g.residency_parameters()],
              "selector": list(trainer.selector.parameters())}
    before = {name: [p.detach().clone() for p in group] for name, group in params.items()}
    out = trainer.train_step(stream)
    for name, group in params.items():
        assert any(not torch.equal(p, b) for p, b in zip(group, before[name])), name
    assert out["tau_token_std"] > 0  # sampled from a 50/50-ish P(tau)
    force_tau(trainer.selector, 1)
    val = trainer.evaluate()
    assert val["val_mean_tau"] == 1.0 and val["val_tau_token_std"] == val["val_tau_layer_std"] == 0.0


@pytest.mark.usefixtures("torch_kernels")
@pytest.mark.parametrize("bonus", ["diag_lowrank", "stand_in"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_fixed_tau_training(dataset, bonus, checkpointing):
    trainer = make(dataset, dataset / "run", fixed_tau=1, gate_bonus=bonus, mask_iterations=2,
                   gradient_checkpointing=checkpointing)
    before = [p.detach().clone() for g in trainer.runtime.gates for p in g.residency_parameters()]
    stream = trainer.train_data.stream(0)
    out = trainer.train_step(stream)  # skips from the first step, still under LRU
    assert out["mean_tau"] == 1.0 and out["skip_rate"] > 0 and trainer.scorer_active
    out = trainer.train_step(stream)
    assert "scorer_loss" in out and out["counted_miss"] < out["requested_miss"]
    after = [p.detach() for g in trainer.runtime.gates for p in g.residency_parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    assert trainer.evaluate()["val_mean_tau"] == 1.0
    trainer.save_checkpoint()
    again = make(dataset, dataset / "again", fixed_tau=1, gate_bonus=bonus, mask_iterations=2)
    again.load_checkpoint(trainer.run_dir / "checkpoints" / "latest.pt")
    assert again.selector_active and again.step == trainer.step
    assert load_selector(trainer.run_dir / "checkpoints" / "latest.pt").tau == 1
    trainer.fit()
    assert (trainer.run_dir / "scorer.pt").exists()


# -- a weight threshold instead of a rank ---------------------------------------------------------------------------


@pytest.mark.parametrize("renormalize", [False, True])
def test_fixed_theta_loads_by_weight(renormalize, tmp_path):
    from moe_offload.selector import save_selector

    logits, resident = 2 * torch.randn(200, EXPERTS), torch.rand(200, EXPERTS) > 0.5
    selector = FixedTheta(LAYERS, K, 0.3, renormalize)
    scores, index, cached = selector.scores(logits, resident, 0)
    weights = torch.softmax(logits, -1).gather(-1, index)
    if renormalize:
        weights = weights / weights.sum(-1, keepdim=True)
    want = (weights >= 0.3) | cached  # the rule as the exact evaluator writes it
    want[:, 0] = True
    tau = TauSelector.choose(scores, sample=True, generator=torch.Generator().manual_seed(0))
    assert torch.equal(runs(tau, cached), want) and len(tau.unique()) > 1
    q = keep_probs(scores)
    assert torch.equal((q == 1) | cached, want) and ((q == 0) | (q == 1)).all()
    save_selector(selector, tmp_path / "s.pt")
    again = load_selector(tmp_path / "s.pt")
    assert isinstance(again, FixedTheta) and again.config == selector.config
    with pytest.raises(ValueError, match="theta"):
        FixedTheta(LAYERS, K, 0.0)


def test_fixed_theta_settings(tmp_path):
    for bad in ({"fixed_theta": 0.1, "fixed_tau": 2}, {"fixed_theta": 1.5},
                {"fixed_theta": 0.1, "selector_train_gate": False}):
        with pytest.raises(ValueError, match="fixed_theta"):
            SelectorConfig(**settings(tmp_path, **bad))


@pytest.mark.usefixtures("torch_kernels")
@pytest.mark.parametrize("checkpointing", [False, True])
def test_fixed_theta_training(dataset, checkpointing):
    trainer = make(dataset, dataset / "run", fixed_theta=0.2, gate_bonus="stand_in", mask_iterations=2,
                   gradient_checkpointing=checkpointing)
    before = [p.detach().clone() for g in trainer.runtime.gates for p in g.residency_parameters()]
    stream = trainer.train_data.stream(0)
    out = trainer.train_step(stream)
    assert 1.0 <= out["mean_tau"] < trainer.top_k and out["skip_rate"] > 0
    out = trainer.train_step(stream)
    assert "scorer_loss" in out and out["counted_miss"] < out["requested_miss"]
    after = [p.detach() for g in trainer.runtime.gates for p in g.residency_parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
    trainer.save_checkpoint()
    again = make(dataset, dataset / "again", fixed_theta=0.2, gate_bonus="stand_in", mask_iterations=2)
    again.load_checkpoint(trainer.run_dir / "checkpoints" / "latest.pt")
    assert again.selector_active and again.step == trainer.step


@pytest.mark.usefixtures("torch_kernels")
def test_fixed_theta_miss_term(dataset):
    """The logged miss term is the sum of p (over the top-m candidates) of the uncached top-k experts theta loads."""
    trainer = make(dataset, dataset / "run", fixed_theta=0.2, gate_bonus="stand_in")
    seen = {}
    import moe_offload.train.selector_joint as module

    original = module.expected_miss_kept

    def spy(record, masks, positions, keep, top_m=None):
        value = original(record, masks, positions, keep, top_m=top_m)
        layers = []
        for layer in range(masks.shape[0]):
            logits = record[layer]["logits"].float()
            weights, index = torch.softmax(logits, -1).topk(trainer.top_k, dim=-1)
            renormalize = trainer.runtime.gates[0].renormalize  # True on this Qwen-style model
            loaded = (weights / weights.sum(-1, keepdim=True) if renormalize else weights) >= 0.2
            loaded[:, 0] = True
            loaded &= ~masks[layer].expand_as(logits).gather(-1, index)
            m = logits.shape[-1] if top_m is None else top_m
            p = weights / torch.softmax(logits, -1).topk(m, dim=-1).values.sum(-1, keepdim=True)
            layers.append((p * loaded).sum(-1)[positions].mean())
        seen["want"], seen["got"] = torch.stack(layers).mean().item(), value.item()
        return value

    module.expected_miss_kept = spy
    try:
        trainer.train_step(trainer.train_data.stream(0))
    finally:
        module.expected_miss_kept = original
    assert seen["got"] == pytest.approx(seen["want"], abs=1e-5) and seen["got"] > 0


# -- ablations ------------------------------------------------------------------------------------------------------


@pytest.mark.usefixtures("torch_kernels")
@pytest.mark.parametrize("bonus, features", [
    *[(b, True) for b in ("stand_in_no_d", "stand_in_no_gained", "stand_in_no_lost", "diag")],
    *[(b, False) for b in NO_DIAG_BONUSES]])
def test_ablated_gates_train(dataset, bonus, features):
    options = {} if features else {"gate_features": []}
    trainer = make(dataset, dataset / "run", fixed_theta=0.2, gate_bonus=bonus, mask_iterations=2, **options)
    before = {n: p.detach().clone() for n, p in trainer.runtime.gates[0].named_parameters()}
    stream = trainer.train_data.stream(0)
    for _ in range(3):
        assert "mean_tau" in trainer.train_step(stream)
    changed = {n for n, p in trainer.runtime.gates[0].named_parameters() if not torch.equal(p, before[n])}
    assert changed >= {"bonus_u" if bonus in NO_DIAG_BONUSES else "bonus_diag", *(["scale_weights"] if features else [])}
    if not features:
        assert set(before) == {"w_hidden", "bonus_u", "bonus_v"}
    if bonus in NO_DIAG_BONUSES:
        assert not trainer.runtime.gates[0].bonus_diag.any()


@pytest.mark.usefixtures("torch_kernels")
def test_sequential_training(dataset):
    from moe_offload.train.trainer import load_gate_checkpoint

    common = dict(fixed_theta=0.2, gate_bonus="stand_in", mask_iterations=2)
    first = make(dataset, dataset / "first", **common, joint_warmup_steps=1000)
    first.fit()
    assert not first.scorer_active and first.replay.use_lru  # the gate's stage: LRU to the end
    path = str(first.run_dir / "checkpoints" / "latest.pt")

    second = make(dataset, dataset / "second", **common, selector_train_gate=False, init_checkpoint=path)
    load_gate_checkpoint(second.runtime, path)
    state = lambda t: [p.detach().clone() for g in t.runtime.gates for _, p in g.state_dict().items()]  # noqa: E731
    scorer = [p.detach().clone() for p in second.scorer.parameters()]
    second.fit()
    assert second.scorer_active and all(torch.equal(a, b) for a, b in zip(state(first), state(second)))
    assert any(not torch.equal(a, b) for a, b in zip(scorer, second.scorer.parameters()))
    lines = [json.loads(line) for line in open(second.run_dir / "metrics.jsonl")]
    assert "scorer_loss" in lines[-1] and "val_kl" in lines[-1]  # validation still measures the loss
    again = make(dataset, dataset / "again", **common, selector_train_gate=False, init_checkpoint=path)
    again.load_checkpoint(second.run_dir / "checkpoints" / "latest.pt")
    assert again.scorer_active and again.step == second.step
