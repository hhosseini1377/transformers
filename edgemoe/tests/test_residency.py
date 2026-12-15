import random

import pytest
import torch

from moe_offload.cache.residency import ExpertResidency


def idx(*experts):
    """A single decode token routed to `experts`."""
    return torch.tensor([list(experts)])


def resident_set(state, layer=0):
    return set(state.residency(layer).nonzero().flatten().tolist())


def test_cold_start_fills_without_evicting():
    state = ExpertResidency(num_layers=1, num_experts=8, capacity=4)
    result = state.access(0, idx(0, 1))
    assert result.misses.sum() == 2 and result.evicted.sum() == 0
    state.access(0, idx(2, 3))
    assert resident_set(state) == {0, 1, 2, 3}


def test_misses_are_counted_against_state_before_the_call():
    state = ExpertResidency(num_layers=1, num_experts=8, capacity=2)
    state.access(0, idx(0))
    before = state.residency(0).clone()
    result = state.access(0, idx(0, 3))
    assert not before[3]
    assert result.hits.tolist() == before.logical_and(result.needed).tolist()
    assert result.misses.nonzero().flatten().tolist() == [3]


def test_lru_evicts_least_recently_used():
    state = ExpertResidency(num_layers=1, num_experts=4, capacity=2, policy="lru")
    state.access(0, idx(0))
    state.access(0, idx(1))
    result = state.access(0, idx(2))
    assert result.evicted.nonzero().flatten().tolist() == [0]
    assert resident_set(state) == {1, 2}
    result = state.access(0, idx(0))
    assert result.evicted.nonzero().flatten().tolist() == [1]


def test_lfu_keeps_frequently_used():
    state = ExpertResidency(num_layers=1, num_experts=4, capacity=2, policy="lfu")
    for _ in range(3):
        state.access(0, idx(0))
    state.access(0, idx(1))
    state.access(0, idx(2))  # LRU would evict 0 here, LFU evicts 1
    assert resident_set(state) == {0, 2}


def test_needed_experts_are_never_evicted():
    state = ExpertResidency(num_layers=1, num_experts=6, capacity=3)
    state.access(0, idx(0, 1, 2))
    result = state.access(0, idx(0, 3, 4))
    assert resident_set(state) == {0, 3, 4}
    assert set(result.evicted.nonzero().flatten().tolist()) == {1, 2}


def test_overflow_keeps_most_used_and_counts_bypass():
    state = ExpertResidency(num_layers=1, num_experts=8, capacity=2)
    # expert 0 serves 3 tokens, expert 2 serves 2, expert 1 serves 1
    prefill = torch.tensor([[0, 2], [0, 1], [0, 2]])
    result = state.access(0, prefill)
    assert resident_set(state) == {0, 2}
    assert result.bypassed.nonzero().flatten().tolist() == [1]
    stats = state.stats()
    assert stats["prefill"]["bypasses"] == 1 and stats["decode"]["misses"] == 0


def test_overflow_prefers_resident_experts():
    state = ExpertResidency(num_layers=1, num_experts=8, capacity=2)
    state.access(0, idx(5))
    # expert 5 serves fewer tokens than 0 and 2, but is already cached, so keeping it saves a copy
    result = state.access(0, torch.tensor([[0, 2], [0, 5], [0, 2]]))
    assert resident_set(state) == {0, 5}
    assert result.bypassed.nonzero().flatten().tolist() == [2]
    assert not (result.bypassed & ~result.misses).any()


def test_phase_split():
    state = ExpertResidency(num_layers=1, num_experts=8, capacity=4)
    state.access(0, torch.tensor([[0, 1], [2, 3]]))
    state.access(0, idx(0, 5))
    stats = state.stats()
    assert stats["prefill"]["misses"] == 4
    assert stats["decode"]["hits"] == 1 and stats["decode"]["misses"] == 1
    assert stats["decode"]["miss_rate"] == 0.5


def test_sentinel_index_is_ignored():
    state = ExpertResidency(num_layers=1, num_experts=4, capacity=2)
    result = state.access(0, idx(1, 4))
    assert result.needed.nonzero().flatten().tolist() == [1]


def test_layers_are_independent_and_per_layer_capacity():
    state = ExpertResidency(num_layers=2, num_experts=8, capacity=[1, 3])
    state.access(0, idx(0, 1))
    state.access(1, idx(0, 1))
    assert len(resident_set(state, 0)) == 1
    assert resident_set(state, 1) == {0, 1}


def test_reset_and_warm_start():
    state = ExpertResidency(num_layers=2, num_experts=4, capacity=2)
    freq = torch.tensor([[5.0, 1.0, 3.0, 0.0], [0.0, 2.0, 2.0, 9.0]])
    state.reset(initial=state.top_c_mask(freq))
    assert resident_set(state, 0) == {0, 2}
    assert resident_set(state, 1) == {3, 1}  # tie between 1 and 2 goes to the lower index
    assert state.access(0, idx(0)).hits.sum() == 1
    with pytest.raises(ValueError):
        state.reset(initial=torch.ones(2, 4, dtype=torch.bool))


def _reference_lru(trace, num_experts, capacity):
    """Plain-Python LRU with the same semantics, one needed set per call."""
    resident, last_used, misses = set(), dict.fromkeys(range(num_experts), 0), 0
    for tick, needed in enumerate(trace, start=1):
        misses += len(needed - resident)
        for e in needed:
            last_used[e] = tick
        resident |= needed
        while len(resident) > capacity:
            # evict the least recently used non-needed expert; among equal ticks the highest index goes first
            victim = min(resident - needed, key=lambda e: (last_used[e], -e))
            resident.remove(victim)
    return misses, resident


@pytest.mark.parametrize("seed", range(5))
def test_matches_reference_lru(seed):
    rng = random.Random(seed)
    num_experts, capacity, top_k = 16, 6, 3
    trace = [set(rng.sample(range(num_experts), top_k)) for _ in range(300)]
    state = ExpertResidency(num_layers=1, num_experts=num_experts, capacity=capacity, policy="lru")
    for needed in trace:
        state.access(0, torch.tensor([sorted(needed)]))
    ref_misses, ref_resident = _reference_lru(trace, num_experts, capacity)
    assert state.stats()["decode"]["misses"] == ref_misses
    assert resident_set(state) == ref_resident


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cuda_matches_cpu():
    torch.manual_seed(0)
    trace = [torch.randint(0, 32, (1, 4)) for _ in range(200)]
    cpu = ExpertResidency(num_layers=1, num_experts=32, capacity=8)
    gpu = ExpertResidency(num_layers=1, num_experts=32, capacity=8, device="cuda")
    for t in trace:
        cpu.access(0, t)
        gpu.access(0, t.cuda())
    assert cpu.stats() == gpu.stats()
    assert torch.equal(cpu.resident, gpu.resident.cpu())
