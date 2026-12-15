"""Offline cache-policy simulation (train/belady.py): LRU/LFU match CacheReplay, Belady is optimal."""

import itertools

import pytest
import torch

from moe_offload.train.belady import NEVER, load_traces, next_uses, simulate, summarize
from moe_offload.train.replay import CacheReplay


def random_traces(seed, num_sequences=5, layers=3, experts=12, k=3, prompt=(0, 6), answer=(1, 15)):
    g = torch.Generator().manual_seed(seed)
    sequences = []
    for _ in range(num_sequences):
        p = int(torch.randint(*prompt, (1,), generator=g))
        a = int(torch.randint(*answer, (1,), generator=g))
        # k distinct experts per token and layer, skewed so that some are reused often
        weights = torch.rand(layers, experts, generator=g) ** 3 + 0.01
        topk = torch.stack([torch.multinomial(weights, k, generator=g) for _ in range(p + a)], dim=1)
        sequences.append((topk[:, :p].to(torch.uint8), topk[:, p:].to(torch.uint8)))
    return sequences


def replay_counts(sequences, experts, capacity, policy):
    """Reference: decode and prefill misses per layer from CacheReplay, carrying the cache."""
    replay = CacheReplay(sequences[0][1].shape[0], experts, capacity, policy=policy)
    decode = prefill = 0
    for prompt, answer in sequences:
        result = replay.replay(prompt.long(), answer.long(), replay.start_state())
        replay.commit(result)
        decode = decode + result.answer_misses.sum(-1)
        prefill = prefill + result.prompt_misses
    return decode, prefill


@pytest.mark.parametrize("policy", ["lru", "lfu"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lru_and_lfu_reproduce_cache_replay(policy, seed):
    sequences = random_traces(seed)
    result = simulate(sequences, [4, 6, 12], policy, num_experts=12)  # 4: prompts overflow it
    for c, capacity in enumerate([4, 6, 12]):
        decode, prefill = replay_counts(sequences, 12, capacity, policy)
        assert torch.equal(result["decode_misses"][c], decode)
        assert torch.equal(result["prefill_misses"][c], prefill)


def test_capacities_together_equal_separate_runs():
    sequences = random_traces(3)
    for policy in ("lru", "belady"):
        together = simulate(sequences, [3, 5, 8], policy, num_experts=12)
        for c, capacity in enumerate([3, 5, 8]):
            alone = simulate(sequences, [capacity], policy, num_experts=12)
            assert torch.equal(together["decode_misses"][c], alone["decode_misses"][0])
            assert torch.equal(together["prefill_misses"][c], alone["prefill_misses"][0])


def test_next_uses():
    sequences = random_traces(4, num_sequences=3, layers=2, experts=8, k=2)
    per_sequence, first = next_uses(sequences, 8)
    # the stream of accesses: one per prompt, one per answer token; check each request against a direct search
    stream = []
    for prompt, answer in sequences:
        if prompt.shape[1]:
            stream.append(prompt.reshape(2, -1).long())
        stream += [answer[:, t].long() for t in range(answer.shape[1])]

    def direct(layer, expert, after):
        later = [s for s in range(after + 1, len(stream)) if expert in stream[s][layer].tolist()]
        return later[0] if later else NEVER

    step = 0
    for (prompt, answer), (prompt_next, answer_next) in zip(sequences, per_sequence):
        if prompt.shape[1]:
            ids = prompt.reshape(2, -1)
            for layer, j in itertools.product(range(2), range(ids.shape[1])):
                assert prompt_next[layer, j] == direct(layer, int(ids[layer, j]), step)
            step += 1
        for t in range(answer.shape[1]):
            for layer, j in itertools.product(range(2), range(2)):
                assert answer_next[layer, t, j] == direct(layer, int(answer[layer, t, j]), step)
            step += 1
    for layer, expert in itertools.product(range(2), range(8)):
        assert first[layer, expert] == direct(layer, expert, -1)


def optimal_misses(requests, capacity):
    """Fewest misses over all eviction choices (dynamic programming over cache contents); every requested expert
    must be cached at its step."""
    best = {frozenset(): 0}
    for request in requests:
        request = frozenset(request)
        nxt = {}
        for cache, misses in best.items():
            cost = misses + len(request - cache)
            pool = cache | request
            keep = min(capacity, len(pool))
            for extra in itertools.combinations(sorted(pool - request), keep - len(request)):
                state = request | frozenset(extra)
                nxt[state] = min(nxt.get(state, cost), cost)
        best = nxt
    return min(best.values())


@pytest.mark.parametrize("seed", range(6))
def test_belady_is_optimal(seed):
    # decode only, one layer: Belady must reach the exhaustive optimum
    sequences = random_traces(seed, num_sequences=2, layers=1, experts=7, k=2, prompt=(0, 1), answer=(6, 9))
    requests = [answer[0, t].tolist() for _, answer in sequences for t in range(answer.shape[1])]
    for capacity in (2, 3, 4):
        result = simulate(sequences, [capacity], "belady", num_experts=7)
        assert int(result["decode_misses"].sum()) == optimal_misses(requests, capacity)


@pytest.mark.parametrize("seed", range(5))
def test_belady_never_worse_than_lru_or_lfu(seed):
    sequences = random_traces(seed, num_sequences=6, prompt=(1, 3))  # prompts fit the caches: no overflow
    caps = [6, 8, 10]
    belady = simulate(sequences, caps, "belady", num_experts=12)
    total = belady["decode_misses"] + belady["prefill_misses"]
    for policy in ("lru", "lfu"):
        other = simulate(sequences, caps, policy, num_experts=12)
        assert (total <= other["decode_misses"] + other["prefill_misses"]).all()  # per layer and capacity


def test_load_and_summarize(tmp_path):
    sequences = random_traces(5, num_sequences=4)
    shard = {"index": list(range(4)), "prompt_len": [p.shape[1] for p, _ in sequences],
             "topk": [torch.cat([p, a], dim=1) for p, a in sequences]}
    torch.save(shard, tmp_path / "shard_000.pt")
    loaded = load_traces(tmp_path)
    assert all(torch.equal(a, b) and torch.equal(c, d) for (a, c), (b, d) in zip(loaded, sequences))
    assert len(load_traces(tmp_path, max_sequences=2)) == 2

    result = simulate(loaded, [4, 12], "lru", num_experts=12)
    summary = summarize(result)
    tokens = sum(a.shape[1] for _, a in sequences)
    assert summary[4]["decode_miss_rate"] == pytest.approx(float(result["decode_misses"][0].sum()) / (tokens * 3 * 3))
    assert summary[12]["decode_miss_rate"] < summary[4]["decode_miss_rate"]
    assert len(summary[4]["decode_miss_rate_per_layer"]) == 3
