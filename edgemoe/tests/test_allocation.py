"""Per-layer capacities (cache/allocation.py): specs, the optimal allocation, and their use in configs and replays."""

import copy
import itertools
import json

import pytest
import torch

from moe_offload.cache.allocation import (
    capacity_arg,
    capacity_name,
    optimal_allocation,
    resolve_capacity,
    same_capacity,
)
from moe_offload.config import load_train_config
from moe_offload.train.belady import simulate
from moe_offload.train.replay import CacheReplay, reference_replay
from test_belady import random_traces


def write_allocation(tmp_path, capacities, name="alloc"):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"capacities": capacities, "total": sum(capacities)}))
    return path


def test_resolve_capacity(tmp_path):
    path = write_allocation(tmp_path, [4, 8, 12])
    assert resolve_capacity(64) == 64
    assert resolve_capacity(64, 3) == [64, 64, 64]
    assert resolve_capacity("64", 2) == [64, 64]
    assert resolve_capacity([1, 2, 3], 3) == [1, 2, 3]
    assert resolve_capacity(str(path)) == [4, 8, 12]
    assert resolve_capacity(path, 3) == [4, 8, 12]
    with pytest.raises(ValueError, match="Expected 4 capacities"):
        resolve_capacity(path, 4)
    with pytest.raises(TypeError):
        resolve_capacity(True)
    with pytest.raises(FileNotFoundError):
        resolve_capacity(str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([1, 2]))
    with pytest.raises(ValueError, match="not an allocation file"):
        resolve_capacity(bad)


def test_names_and_comparison(tmp_path):
    path = write_allocation(tmp_path, [4, 8, 12], name="lru_24")
    assert capacity_name(64) == "cap64"
    assert capacity_name([32, 32]) == "cap32"
    assert capacity_name([16, 48]) == "capsum64"
    assert capacity_name(str(path)) == "cap-lru_24"
    assert capacity_arg("32") == 32 and capacity_arg(str(path)) == str(path.resolve())
    with pytest.raises(ValueError):
        capacity_arg(str(tmp_path / "missing.json"))
    assert same_capacity(64, 64) and not same_capacity(64, 32)
    assert same_capacity(8, [8, 8]) and same_capacity([8, 8], 8) and not same_capacity(8, [8, 9])
    assert same_capacity(str(path), [4, 8, 12]) and not same_capacity(str(path), 8)


@pytest.mark.parametrize("seed", range(4))
def test_optimal_allocation_matches_brute_force(seed):
    g = torch.Generator().manual_seed(seed)
    grid = [2, 3, 5, 8]
    misses = torch.rand(len(grid), 3, generator=g) * 10  # any curves, not necessarily convex
    for total in (8, 11, 15, 20):
        options = [c for c in itertools.product(range(len(grid)), repeat=3) if sum(grid[i] for i in c) == total]
        if not options:
            with pytest.raises(ValueError):
                optimal_allocation(misses, grid, total)
            continue
        best = min(sum(float(misses[i, layer]) for layer, i in enumerate(c)) for c in options)
        capacities = optimal_allocation(misses, grid, total)
        assert sum(capacities) == total and all(c in grid for c in capacities)
        found = sum(float(misses[grid.index(c), layer]) for layer, c in enumerate(capacities))
        assert found == pytest.approx(best)


def test_optimal_allocation_moves_slots_to_the_layer_that_needs_them():
    grid = [2, 4, 6]
    misses = torch.tensor([[10.0, 1.0], [5.0, 1.0], [0.0, 1.0]])  # layer 0 gains from every slot, layer 1 never
    assert optimal_allocation(misses, grid, 8) == [6, 2]


def test_config_accepts_capacity_specs(tmp_path):
    path = write_allocation(tmp_path, [4, 8])
    assert load_train_config("train_gate", capacity=32).capacity == 32
    assert load_train_config("train_gate", capacity=[4, 8]).capacity == [4, 8]
    assert load_train_config("train_gate", capacity=str(path)).capacity == str(path)
    with pytest.raises(TypeError):
        load_train_config("train_gate", capacity=1.5)
    with pytest.raises(FileNotFoundError):
        load_train_config("train_gate", capacity=str(tmp_path / "missing.json"))


def test_simulate_with_per_layer_capacities():
    sequences = random_traces(7, num_sequences=5, layers=3, experts=12, k=3)
    per_layer = [4, 6, 9]
    together = simulate(sequences, [per_layer, 6], "lru", num_experts=12)
    for layer, capacity in enumerate(per_layer):  # layers are independent caches
        alone = simulate(sequences, [capacity], "lru", num_experts=12)
        assert together["decode_misses"][0, layer] == alone["decode_misses"][0, layer]
        assert together["prefill_misses"][0, layer] == alone["prefill_misses"][0, layer]
    uniform = simulate(sequences, [6], "lru", num_experts=12)
    assert torch.equal(together["decode_misses"][1], uniform["decode_misses"][0])
    belady = simulate(sequences, [per_layer], "belady", num_experts=12)
    assert (belady["decode_misses"][0] <= together["decode_misses"][0]).all()


def test_replay_with_per_layer_capacities_matches_residency():
    sequences = [tuple(x.long() for x in seq) for seq in random_traces(8, num_sequences=3, layers=3, experts=12, k=3)]
    capacity = [2, 5, 9]  # 2: prompts overflow it
    replay = CacheReplay(3, 12, capacity)
    expected = reference_replay(sequences, 12, capacity)
    for (prompt, answer), masks in zip(sequences, expected):
        result = replay.replay(prompt, answer, replay.start_state())
        replay.commit(result)
        assert torch.equal(result.masks, masks)
    assert all(r <= c for r, c in zip(replay.state.resident.sum(-1).tolist(), capacity))


# -- real model: unequal slot buffers ----------------------------------------------------------------------------------

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
def test_offloaded_with_unequal_capacities(tmp_path):
    from test_offload import baseline, generate, tiny_model

    from moe_offload.patch import attach

    cpu_model = tiny_model()
    torch.manual_seed(1)
    prompt = torch.randint(0, 128, (1, 12), device="cuda")
    ref_seq, ref_logits = baseline(cpu_model, prompt)
    capacities = [2, 9, 4, 16]  # overflow in some layers, everything cached in the last
    path = write_allocation(tmp_path, capacities)

    sim_model = copy.deepcopy(cpu_model).cuda()
    sim = attach(sim_model, capacity=capacities, mode="simulated")
    generate(sim_model, prompt)

    model = copy.deepcopy(cpu_model)
    runtime = attach(model, capacity=str(path), mode="offloaded", scratch_slots=3)
    assert runtime.residency.capacity.tolist() == capacities
    for m, slots, capacity in zip(runtime.experts, runtime.store.layers, capacities):
        assert m.gate_up_proj.shape[0] == capacity and slots.capacity == capacity
    seq, logits = generate(model, prompt)

    assert torch.equal(seq, ref_seq)
    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0.05)
    stats = runtime.stats()
    assert {k: stats[k] for k in ("prefill", "decode")} == {k: sim.stats()[k] for k in ("prefill", "decode")}
    runtime.store.check_consistency()
    resident = runtime.residency.resident.sum(-1).tolist()
    assert all(r <= c for r, c in zip(resident, capacities))
