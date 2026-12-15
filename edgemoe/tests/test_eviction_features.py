"""Eviction scorer feature groups (sequence profile, near misses) and per-layer architectures (train/eviction.py)."""

import math

import pytest
import torch

from moe_offload.train.belady import simulate
from moe_offload.train.eviction import (
    ARCHS,
    FEATURE_SETS,
    FEATURES,
    NEAR_FEATURES,
    RANK_OUTSIDE,
    SEQ_FEATURES,
    EvictionScorer,
    StreamFeatures,

    load_scorer,
    normalization,
    pairs,
    run_stream,
    save_scorer,
    train_scorer,
)
from moe_offload.train.eviction_replay import LearnedReplay
from test_eviction import EXPERTS, LAYERS, full_traces
from test_eviction_replay import replay_all


def test_feature_sets():
    assert FEATURE_SETS["base"] == FEATURES
    assert FEATURE_SETS["seq"] == FEATURES[:-1] + SEQ_FEATURES + ("capacity",)
    assert FEATURE_SETS["seq_near"] == FEATURES[:-1] + SEQ_FEATURES + NEAR_FEATURES + ("capacity",)
    feats = StreamFeatures(LAYERS, EXPERTS)
    feats.update(torch.zeros(LAYERS, EXPERTS, dtype=torch.long), torch.zeros(LAYERS, EXPERTS), prompt_tokens=1)
    assert torch.equal(feats.features(), feats.features(FEATURES[:-1]))  # the default is the base set
    names = list(FEATURE_SETS["seq_near"][:-1])
    assert feats.features(names).shape == (LAYERS, EXPERTS, len(names))
    with pytest.raises(ValueError, match="Unknown"):
        feats.features(["nope"])


def test_sequence_and_near_miss_features_by_hand():
    # one layer, 4 experts; probabilities as recorded: zero outside the top logits
    feats = StreamFeatures(1, 4)
    prompt_counts = torch.tensor([[3, 0, 1, 0]])
    prompt_probs = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
    feats.update(prompt_counts, prompt_probs, prompt_tokens=4)  # step 0
    t1 = torch.tensor([[0, 1, 0, 0]])
    p1 = torch.tensor([[0.1, 0.6, 0.0, 0.3]])
    feats.update(t1, p1)  # step 1
    t2 = torch.tensor([[1, 0, 0, 0]])
    p2 = torch.tensor([[0.7, 0.0, 0.0, 0.3]])
    feats.update(t2, p2)  # step 2
    x = dict(zip(FEATURE_SETS["seq_near"][:-1], feats.features(FEATURE_SETS["seq_near"][:-1])[0].unbind(-1)))

    tokens = 4 + 2
    assert torch.allclose(x["seq_use_frac"], torch.tensor([4, 1, 1, 0]) / tokens)
    assert torch.allclose(x["seq_prob_mean"], (prompt_probs[0] * 4 + p1[0] + p2[0]) / tokens)
    never = math.log1p(100_000)
    assert torch.allclose(x["since_last_in_seq"], torch.tensor([0.0, math.log1p(1), math.log1p(2), never]))
    d32 = 0.5 ** (1 / 32)
    # answer-only averages: zero after the prompt, then two decode steps
    assert torch.allclose(x["ans_use_ema_32"], torch.tensor([1 - d32, d32 * (1 - d32), 0.0, 0.0]))
    # rank in the current probabilities [0.7, 0, 0, 0.3]; outside the top logits -> RANK_OUTSIDE
    assert torch.allclose(x["rank_now"], torch.tensor([1, RANK_OUTSIDE, RANK_OUTSIDE, 2]) / RANK_OUTSIDE)
    dn = 0.5 ** (1 / 16)
    near = [torch.tensor([0., 1., 0., 0.]), torch.tensor([1., 0., 0., 1.]), torch.tensor([0., 0., 0., 1.])]
    expected = torch.zeros(4)
    for n in near:
        expected = dn * expected + (1 - dn) * n
    assert torch.allclose(x["near_miss_ema"], expected)

    feats.update(torch.tensor([[0, 0, 2, 0]]), torch.tensor([[0.0, 0.0, 1.0, 0.0]]), prompt_tokens=2)  # new prompt
    y = dict(zip(FEATURE_SETS["seq_near"][:-1], feats.features(FEATURE_SETS["seq_near"][:-1])[0].unbind(-1)))
    assert torch.allclose(y["seq_use_frac"], torch.tensor([0.0, 0.0, 1.0, 0.0]))  # the profile restarted
    assert not y["ans_use_ema_32"].any()


@pytest.mark.parametrize("arch", ARCHS)
def test_architectures_and_per_layer_independence(arch):
    torch.manual_seed(0)
    scorer = EvictionScorer(LAYERS, EXPERTS, hidden=8, arch=arch)
    stream = torch.randn(LAYERS, EXPERTS, len(FEATURES) - 1)
    before = scorer.scores(stream, [4, 8])
    assert before.shape == (2, LAYERS, EXPERTS)
    with torch.no_grad():  # change layer 0's own weights (for a per-layer architecture)
        if arch == "separate":
            scorer.weights[0][0] += 1.0
        elif arch == "head":
            scorer.head_w[0] += 1.0
        else:
            scorer.mlp[0].weight += 1.0
    after = scorer.scores(stream, [4, 8])
    assert not torch.allclose(after[:, 0], before[:, 0])
    assert torch.allclose(after[:, 1:], before[:, 1:]) == (arch != "shared")  # other layers untouched unless shared


def test_parameter_counts():
    def count(arch):
        return sum(p.numel() for p in EvictionScorer(40, 256, hidden=64, arch=arch).parameters())
    shared = count("shared")
    assert shared == 87_905
    assert count("head") == shared + 39 * 65  # 40 output layers instead of one
    mlp = (24 * 64 + 64) + (64 * 64 + 64) + (64 + 1)
    assert count("separate") == shared + 39 * mlp


@pytest.mark.parametrize("features,arch", [("seq_near", "shared"), ("seq", "head"), ("seq_near", "separate")])
def test_training_save_load_and_replay_agree(tmp_path, features, arch):
    seqs = full_traces(31, num_sequences=10, answer=(10, 25))
    caps = [4, 8]
    torch.manual_seed(0)
    scorer = EvictionScorer(LAYERS, EXPERTS, hidden=16, features=FEATURE_SETS[features], arch=arch)
    data = run_stream(seqs, caps, "lru", EXPERTS, collect_rate=1.0, features=scorer.stream_features)["data"]
    assert data["features"].shape[-1] == len(FEATURE_SETS[features])
    scorer.set_normalization(*normalization(data))
    history = train_scorer(scorer, data, epochs=12, batch_size=64, lr=3e-3, val_fraction=0.0, log=lambda *_: None)
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    learned = run_stream(seqs, caps, "learned", EXPERTS, scorer=scorer)
    belady = simulate(pairs(seqs), caps, "belady", EXPERTS)
    assert (learned["decode_misses"].sum(-1) >= belady["decode_misses"].sum(-1)).all()
    save_scorer(scorer, tmp_path / "s.pt")
    loaded = load_scorer(tmp_path / "s.pt")
    assert loaded.features == scorer.features and loaded.arch == arch
    again = run_stream(seqs, caps, "learned", EXPERTS, scorer=loaded)
    assert torch.equal(again["decode_misses"], learned["decode_misses"])

    # the training-time replay (LearnedReplay) evicts exactly like the offline simulator with this scorer
    decode, prefill = replay_all(LearnedReplay(LAYERS, EXPERTS, 4, loaded), seqs)
    reference = run_stream(seqs, [4], "learned", EXPERTS, scorer=loaded)
    assert torch.equal(decode, reference["decode_misses"][0])
    assert torch.equal(prefill, reference["prefill_misses"][0])


def test_scorers_saved_before_features_and_arch_load_as_base_shared(tmp_path):
    scorer = EvictionScorer(LAYERS, EXPERTS, hidden=8)
    old_config = {k: v for k, v in scorer.config.items() if k != "arch"}
    torch.save({"config": old_config, "state": scorer.state_dict()}, tmp_path / "old.pt")
    loaded = load_scorer(tmp_path / "old.pt")
    assert loaded.arch == "shared" and loaded.features == FEATURES
