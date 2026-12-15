"""Learned eviction policy (train/eviction.py): simulator, features, Belady labels, loss and training."""

import math

import pytest
import torch

from moe_offload.train.belady import NEVER, simulate
from moe_offload.train.eviction import (
    FEATURES,
    NEVER_STEPS,
    EvictionScorer,
    StreamFeatures,
    listwise_loss,
    load_scorer,
    load_sequences,
    normalization,
    pairs,
    run_stream,
    save_scorer,
    train_scorer,
)
from moe_offload.train.replay import expert_counts
from test_belady import random_traces


EXPERTS, LAYERS, K, WIDTH = 24, 3, 3, 6


def full_traces(seed, num_sequences=5, prompt=(0, 6), answer=(4, 15)):
    """Random traces with top logits: the routed experts first (highest logits), then other experts."""
    g = torch.Generator().manual_seed(seed + 100)
    out = []
    for p, a in random_traces(seed, num_sequences, LAYERS, EXPERTS, K, prompt, answer):
        topk = torch.cat([p, a], dim=1).long()
        tokens = topk.shape[1]
        scores = torch.rand(LAYERS, tokens, EXPERTS, generator=g)
        scores.scatter_(-1, topk, 2.0)  # the routed experts rank first
        index = scores.topk(WIDTH, dim=-1).indices
        index[..., :K] = topk  # in routing order, like record_traces
        logits = torch.sort(torch.randn(LAYERS, tokens, WIDTH, generator=g), dim=-1, descending=True).values
        out.append({"prompt": p, "answer": a, "logits": logits.half(), "index": index.to(torch.uint8)})
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lru_reproduces_the_reference_simulator(seed):
    seqs = full_traces(seed)
    caps = [3, 5, 9]  # 3: prompts overflow it
    ours = run_stream(seqs, caps, "lru", EXPERTS)
    reference = simulate(pairs(seqs), caps, "lru", EXPERTS)
    assert torch.equal(ours["decode_misses"], reference["decode_misses"])
    assert torch.equal(ours["prefill_misses"], reference["prefill_misses"])


def test_features_match_a_direct_computation():
    seqs = full_traces(3, num_sequences=3)
    feats = StreamFeatures(LAYERS, EXPERTS)
    stream = []  # (counts, is_prefill, prompt_len) per access
    for s in seqs:
        p, a = s["prompt"].long(), s["answer"].long()
        if p.shape[1]:
            counts = expert_counts(p, EXPERTS)
            feats.update(counts, torch.zeros(LAYERS, EXPERTS), prompt_tokens=p.shape[1])
            stream.append(counts)
        for t in range(a.shape[1]):
            counts = expert_counts(a[:, t][:, None, :], EXPERTS)
            feats.update(counts, torch.zeros(LAYERS, EXPERTS))
            stream.append(counts)
    x = feats.features()
    step = len(stream) - 1
    for layer in range(LAYERS):
        for e in range(EXPERTS):
            uses = [s for s, c in enumerate(stream) if c[layer, e] > 0]
            if uses:
                assert x[layer, e, 0].item() == pytest.approx(math.log1p(step - uses[-1]))
                gap = uses[-1] - uses[-2] if len(uses) > 1 else NEVER_STEPS
                assert x[layer, e, 2].item() == pytest.approx(math.log1p(gap))
            else:
                assert x[layer, e, 1].item() == 1.0
            ema = 0.0
            decay = 0.5 ** (1 / 4)
            for c in stream:
                ema = decay * ema + (1 - decay) * float(c[layer, e] > 0)
            assert x[layer, e, 3].item() == pytest.approx(ema, abs=1e-5)


def test_collected_decisions_have_belady_labels():
    seqs = full_traces(4, num_sequences=6)
    caps = [4, 7]
    out = run_stream(seqs, caps, "lru", EXPERTS, collect_rate=1.0)
    data = out["data"]
    assert data["features"].shape[-1] == len(FEATURES)
    assert data["dist"].shape[0] > 0
    assert (data["evicted"] >= 1).all()
    for valid, evicted in zip(data["valid"], data["evicted"]):
        assert evicted <= valid.sum()
    # every valid distance is a real next use (>= 1 step ahead) or "never"
    d = data["dist"][data["valid"]]
    assert ((d >= 1) & (d <= NEVER_STEPS)).all()
    assert int(NEVER) > NEVER_STEPS


@pytest.mark.parametrize("seed", [0, 1])
def test_next_use_tracking_reproduces_belady(seed):
    # the labels come from the same next-use tracking: ranking by it must be exactly Belady. With prompts that fit
    # the caches (belady.simulate also uses the oracle to pick which needed experts to keep when a prompt overflows)
    seqs = full_traces(seed, prompt=(1, 3))
    caps = [6, 9, 12]
    ours = run_stream(seqs, caps, "belady", EXPERTS)
    reference = simulate(pairs(seqs), caps, "belady", EXPERTS)
    assert torch.equal(ours["decode_misses"], reference["decode_misses"])
    assert torch.equal(ours["prefill_misses"], reference["prefill_misses"])


def test_listwise_loss_counts_ties_as_optimal():
    scores = torch.tensor([[0.0, 0.0, 5.0, 0.0]])
    dist = torch.tensor([[NEVER_STEPS, NEVER_STEPS, 3, 0]])
    valid = torch.tensor([[True, True, True, False]])
    evicted = torch.tensor([1])
    loss, accuracy = listwise_loss(scores, dist, valid, evicted, aux_weight=0.0)
    # eviction probabilities: softmax(-score) over the 3 valid; the two "never" candidates are both optimal
    p = torch.softmax(torch.tensor([0.0, 0.0, -5.0]), 0)
    assert loss.item() == pytest.approx(-math.log(p[0] + p[1]), rel=1e-5)
    assert accuracy.item() == 1.0


def test_training_learns_and_the_policy_runs(tmp_path):
    seqs = full_traces(5, num_sequences=12, answer=(10, 25))
    caps = [4, 8]
    data = run_stream(seqs, caps, "lru", EXPERTS, collect_rate=1.0)["data"]
    scorer = EvictionScorer(LAYERS, EXPERTS, hidden=16)
    scorer.set_normalization(*normalization(data))
    history = train_scorer(scorer, data, epochs=15, batch_size=64, lr=3e-3, val_fraction=0.0, log=lambda *_: None)
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    learned = run_stream(seqs, caps, "learned", EXPERTS, scorer=scorer)
    belady = simulate(pairs(seqs), caps, "belady", EXPERTS)
    assert (learned["decode_misses"].sum(-1) >= belady["decode_misses"].sum(-1)).all()  # nothing beats Belady

    save_scorer(scorer, tmp_path / "s.pt")
    again = run_stream(seqs, caps, "learned", EXPERTS, scorer=load_scorer(tmp_path / "s.pt"))
    assert torch.equal(again["decode_misses"], learned["decode_misses"])


def test_load_sequences(tmp_path):
    seqs = full_traces(6, num_sequences=3)
    shard = {"index": [0, 1, 2], "prompt_len": [s["prompt"].shape[1] for s in seqs],
             "topk": [torch.cat([s["prompt"], s["answer"]], 1) for s in seqs],
             "top_logits": [s["logits"] for s in seqs], "top_index": [s["index"] for s in seqs]}
    torch.save(shard, tmp_path / "shard_000.pt")
    loaded = load_sequences(tmp_path)
    assert len(loaded) == 3 and len(load_sequences(tmp_path, 2)) == 2
    for a, b in zip(loaded, seqs):
        assert all(torch.equal(a[k], b[k]) for k in ("prompt", "answer", "logits", "index"))


# -- saved scorers ----------------------------------------------------------------------------------------------------


def test_saved_scorers_without_context_load_and_context_scorers_are_rejected(tmp_path):
    scorer = EvictionScorer(LAYERS, EXPERTS, hidden=8)
    assert "context_dim" not in scorer.config
    for name, extra in (("plain", {}), ("zero", {"context_dim": 0})):  # zero: written while context was optional
        torch.save({"config": {**scorer.config, **extra}, "state": scorer.state_dict()}, tmp_path / f"{name}.pt")
        loaded = load_scorer(tmp_path / f"{name}.pt")
        assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), scorer.state_dict().values()))
    torch.save({"config": {**scorer.config, "context_dim": 16}, "state": scorer.state_dict()}, tmp_path / "ctx.pt")
    with pytest.raises(ValueError, match="routing context"):
        load_scorer(tmp_path / "ctx.pt")
