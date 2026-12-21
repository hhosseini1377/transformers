"""CECAR baseline: features, targets and selection against direct per-expert computations, training, the cache."""

import math

import pytest
import torch

from moe_offload.train.cecar import (
    CecarCaches, CecarScorer, LruScores, cecar_select, load_cecar, ranked_cutoff, save_cecar, sequence_samples, targets,
    train_cecar,
)


def test_samples_match_a_direct_computation():
    torch.manual_seed(0)
    used = torch.rand(2, 15, 5) < 0.3
    x, d = sequence_samples(used)
    for layer in range(2):
        counts, last = [0] * 5, [None] * 5
        for t in range(15):
            for e in range(5):
                if used[layer, t, e]:
                    counts[e] += 1
                    last[e] = t
            for e in range(5):
                recency = 0.0 if last[e] is None else 1 / (t - last[e] + 1)
                assert x[layer, t, e, 0].item() == pytest.approx(recency)
                assert x[layer, t, e, 1].item() == pytest.approx(counts[e] / (max(counts) + 1e-6))
                later = [u for u in range(t + 1, 15) if used[layer, u, e]]
                assert d[layer, t, e].item() == (later[0] - t if later else 1e9)


def test_targets_match_the_papers_example():
    d = torch.tensor([1.0, 2, 3, 4, 5, 6, 10, 15, 20, 30, 1e9])
    hot, cold = targets(d, 6, 15)
    torch.testing.assert_close(hot, torch.tensor([0, 0.2, 0.4, 0.6, 0.8, 1, 1, 1, 1, 1, 1]))
    assert cold.tolist() == [0, 0, 0, 0, 0, 0, 0, 0.5, 0.5, 1, 1]


def reference_select(z, cached_scores, beta, tau, k):
    """One token, written like the authors' code: `cached_scores` {expert: eviction score}."""
    top = sorted(z, reverse=True)
    delta = top[0] - top[k - 1]
    biased = list(z)
    if cached_scores:
        biggest = max(cached_scores.values())
        for e, s in cached_scores.items():
            biased[e] += beta * delta * (1.0 - s / (biggest + 1e-5))
    chosen = sorted(range(len(z)), key=lambda e: -biased[e])[:k]
    return [e for i, e in enumerate(chosen) if i < tau or e in cached_scores]


def test_selection_matches_the_reference():
    torch.manual_seed(1)
    settings = [(0.0, 4), (1.0, 4), (1.0, 2), (2.5, 1)]
    caches = CecarCaches(CecarScorer(1), len(settings), 12, capacity=5)
    caches.resident[:] = torch.zeros(12, dtype=torch.bool).index_fill_(0, torch.tensor([1, 4, 7, 8, 11]), True)
    caches.score = torch.rand(len(settings), 1, 12)
    z = torch.randn(1, 20, 12).expand(len(settings), -1, -1)
    beta, tau = (torch.tensor(v) for v in zip(*settings))
    index, runs = cecar_select(z, caches.bonus_factors()[:, 0], caches.resident[:, 0], beta, tau, 4)
    dropped = 0
    for m, (b, t) in enumerate(settings):
        scores = {e: caches.score[m, 0, e].item() for e in (1, 4, 7, 8, 11)}
        for n in range(20):
            want = reference_select(z[m, n].tolist(), scores, b, t, 4)
            assert index[m, n][runs[m, n]].tolist() == want
            dropped += 4 - len(want)
    assert dropped > 0


@pytest.mark.parametrize("variant", ["hybrid", "code"])
def test_cache_evicts_the_largest_score(variant):
    torch.manual_seed(2)
    scorer = CecarScorer(2, variant=variant)
    caches = CecarCaches(scorer, 1, 8, capacity=4)
    first = torch.zeros(1, 2, 8)
    first[..., :4] = 1
    assert caches.access(first, prompt=True).sum() == 8  # an empty cache misses everything
    for used in ([1], [1, 2]):  # 1, 2 and 3 now differ in recency and frequency
        counts = torch.zeros(1, 2, 8)
        counts[..., used] = 1
        assert not caches.access(counts).any()
    step = torch.zeros(1, 2, 8)
    step[..., [0, 5]] = 1
    before = caches.resident.clone()
    misses = caches.access(step)
    assert misses.nonzero()[:, 2].tolist() == [5, 5]
    assert caches.recency[0, 0, 1] == (3 if variant == "code" else 2)  # 2 experts ran
    assert math.isinf(caches.recency[0, 0, 6])
    for layer in range(2):
        out = [e for e in range(8) if before[0, layer, e] and not caches.resident[0, layer, e]]
        candidates = [1, 2, 3]
        assert out == [max(candidates, key=lambda e: caches.score[0, layer, e].item())]
    assert (caches.resident.sum(-1) == 4).all()
    caches.access(first, prompt=True)  # a new prompt restarts the counts, not the cache
    assert caches.frequency.max() == 1 and math.isinf(caches.recency[0, 0, 5])


def test_training_learns_the_reuse_and_round_trips(tmp_path):
    # experts 0-1 are used at every step, 2-7 in turn: the scorer must prefer to evict the latter
    answer = torch.stack([torch.tensor([0, 1, 2 + t % 6]) for t in range(120)])[None].expand(2, -1, -1)
    sequences = [(torch.zeros(2, 0, 3, dtype=torch.uint8), answer.to(torch.uint8))] * 6
    scorer = train_cecar(sequences, 8, device="cpu", epochs=12, batch_size=64, log=lambda s: None)
    caches = CecarCaches(scorer, 1, 8, capacity=5)
    for t in range(40):
        counts = torch.zeros(1, 2, 8)
        counts[0, :, answer[0, t]] = 1
        misses = caches.access(counts)
    assert not misses[..., :2].any() and caches.resident[..., :2].all()
    score = caches.score[0]
    assert (score[:, :2].amax(-1) < score[:, 2:].mean(-1)).all()
    save_cecar(scorer, tmp_path / "scorer.pt")
    x = torch.rand(3, 2, 8, 2)
    torch.testing.assert_close(load_cecar(tmp_path / "scorer.pt").score(x, 5), scorer.score(x, 5))


def test_paper_hot_cutoff_is_a_rank():
    """Appendix K: with 128 experts, the 98 reused latest get a hot target of 1."""
    d = torch.randperm(128)[None].float() + 1  # distances 1 .. 128
    hot, _ = targets(d, ranked_cutoff(d), 18)
    assert (hot == 1).sum() == 98
    order = d[0].argsort()
    assert (hot[0, order].diff() >= 0).all() and hot[0, order[0]] == 0


def reference_replace(resident, scores, executed):
    """Algorithm 1, step 6, one expert at a time (a new expert has no score of step 2 and is not a victim; nor is
    one this token still needs)."""
    cache, scored = set(resident), set(resident) - set(executed)
    for e in executed:
        if e not in cache:
            victim = max(scored, key=lambda x: scores[x])
            cache = (cache - {victim}) | {e}
            scored.discard(victim)
    return cache


def test_paper_variant_follows_algorithm_1():
    torch.manual_seed(3)
    caches = CecarCaches(CecarScorer(1, variant="paper"), 1, 16, capacity=6)
    start = torch.zeros(1, 1, 16)
    start[..., :6] = 1
    caches.access(start, prompt=True)
    evictions = 0
    for _ in range(60):
        executed = torch.randperm(16)[:3].tolist()
        counts = torch.zeros(1, 1, 16)
        counts[..., executed] = 1
        before, scores = caches.resident[0, 0].nonzero()[:, 0].tolist(), caches.score[0, 0].tolist()
        misses = caches.access(counts)
        assert set(misses[0, 0].nonzero()[:, 0].tolist()) == set(executed) - set(before)
        if len({scores[e] for e in before}) == len(before):  # ties may be broken either way
            want = reference_replace(before, scores, executed)
            assert set(caches.resident[0, 0].nonzero()[:, 0].tolist()) == want
            evictions += len(set(executed) - set(before))
    assert evictions > 20


def test_lru_ablation_scores():
    caches = CecarCaches(LruScores(1), 1, 6, capacity=3)
    for e in (0, 1, 2, 1, 4):  # 0 is evicted by 4; order of use: 2, 1, 4
        counts = torch.zeros(1, 1, 6)
        counts[..., e] = 1
        caches.access(counts)
    assert caches.resident[0, 0].tolist() == [False, True, True, False, True, False]
    assert caches.score[0, 0].tolist() == [0, 2, 3, 0, 1, 0]
    torch.testing.assert_close(caches.bonus_factors()[0, 0, [1, 2, 4]], torch.tensor([1 / 3, 0, 2 / 3]), atol=1e-4, rtol=0)


@pytest.mark.parametrize("variant", ["paper", "code"])
def test_variants_train(variant):
    answer = torch.stack([torch.tensor([0, 1, 2 + t % 6]) for t in range(120)])[None].expand(2, -1, -1)
    sequences = [(torch.zeros(2, 0, 3, dtype=torch.uint8), answer.to(torch.uint8))] * 24
    scorer = train_cecar(sequences, 8, device="cpu", epochs=30, batch_size=64, variant=variant, log=lambda s: None)
    x, _ = sequence_samples(torch.zeros(2, 120, 8, dtype=torch.bool).scatter_(2, answer, True))
    score = scorer.score(x[:, 60:90].transpose(0, 1), 5)
    assert (score[..., :2].mean() + 0.1 < score[..., 2:].mean()) and scorer.variant == variant
