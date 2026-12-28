"""The recorded decode step (`moe_offload/decode_step.py`): graphs against eager, and both against the exact evaluator."""

import copy

import pytest
import torch
from moe_offload.decode_step import LearnedEviction, attach_decode_step
from moe_offload.patch import attach, attach_gate
from moe_offload.train.eviction import EvictionScorer, StreamFeatures, save_scorer
from moe_offload.train.eviction_replay import router_probs
from moe_offload.train.exact_eval import ExactEvaluator
from moe_offload.train.replay import expert_counts
from moe_offload.train.trainer import gate_state
from test_exact_eval import loud, sequences, tiny_qwen
from test_models import tiny_deepseek
from test_offload import tiny_model as tiny_qwen35


CAPACITY = 4
GATES = {"stand_in": {}, "stand_in_no_d": {"scale_features": []}, "stand_in_only_lost": {"scale_features": []}}


def random_scorer(num_layers, num_experts):
    torch.manual_seed(3)
    scorer = EvictionScorer(num_layers, num_experts)
    with torch.no_grad():
        for p in scorer.parameters():
            p.normal_(0, 0.5)
        scorer.std.fill_(2.0)
    return scorer.eval()


def test_features_match_the_training_ones():
    torch.manual_seed(0)
    num_layers, num_experts, capacity = 2, 32, 5
    scorer = random_scorer(num_layers, num_experts)
    policy = LearnedEviction(scorer, torch.full((num_layers,), capacity), "cpu")
    stream = StreamFeatures(num_layers, num_experts)
    for tokens in (7, 1, 1, 1, 4, 1, 1, 1, 1, 1):
        logits = torch.randn(num_layers, tokens, num_experts) * 2
        index = logits.topk(3, dim=-1).indices
        index[:, :, 2] = torch.where(torch.rand(num_layers, tokens) < 0.5, num_experts, index[:, :, 2])  # some not run
        prompt = tokens > 1
        stream.update(
            expert_counts(index, num_experts), router_probs(logits).mean(1), prompt_tokens=tokens if prompt else None
        )
        expected = scorer.scores(stream.features(scorer.stream_features), [capacity])[0]
        for layer in range(num_layers):
            policy.observe(layer, logits[layer], index[layer], prompt)
            torch.testing.assert_close(policy.keys(None, layer), expected[layer], rtol=1e-5, atol=1e-5)


def gated(model, bonus, learned, theta, graphs, base="batched_mm"):
    runtime = attach(model, capacity=CAPACITY, mode="offloaded", device="cuda", base=base)
    attach_gate(model, runtime, gate_type="factored", bonus=bonus, **GATES[bonus])
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for gate in runtime.gates:
            for name, p in gate.named_parameters():
                if name != "w_hidden":
                    p.copy_(torch.randn(p.shape, generator=generator))
    scorer = random_scorer(len(runtime.experts), runtime.experts[0].num_experts) if learned else None
    return runtime, attach_decode_step(model, runtime, theta, scorer, graphs)


@torch.no_grad()
def decode(model, runtime, steps, data):
    """Teacher-forced logits of every answer position and the decode misses, the cache carried across sequences."""
    logits, misses = [], []
    steps.reset()
    for ids, p in data:
        ids = ids.cuda()
        out = model(ids[:, :p], use_cache=True)
        runtime.reset_stats()
        for t in range(p, ids.shape[1]):
            out = model(ids[:, t : t + 1], past_key_values=out.past_key_values, use_cache=True)
            logits.append(out.logits[0, -1].float().cpu())
        misses.append(runtime.residency.misses[1].tolist())
        runtime.store.check_consistency()
    return torch.stack(logits), misses


needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
builds = pytest.mark.parametrize("build", [tiny_deepseek, tiny_qwen, tiny_qwen35])
kinds = pytest.mark.parametrize(
    "bonus,learned", [("stand_in", True), ("stand_in_no_d", True), ("stand_in_only_lost", False)]
)


def theta_of(build):
    return {tiny_deepseek: 0.15, tiny_qwen: 0.3, tiny_qwen35: 0.2}[build]


@needs_gpu
@builds
@kinds
@pytest.mark.parametrize("base", ["batched_mm", "grouped_mm"])  # grouped_mm: the math stays eager
def test_graphs_match_eager(build, bonus, learned, base):
    plain, data = loud(build()).to(torch.bfloat16), sequences()
    results = {}
    for graphs in ("off", "split", "joint"):
        model = copy.deepcopy(plain)
        runtime, steps = gated(model, bonus, learned, theta_of(build), graphs, base)
        results[graphs] = decode(model, runtime, steps, data)
        answers = sum(ids.shape[1] - p for ids, p in data)
        assert steps.steps == answers * len(steps.layers)  # every decode step went through it
        parts = {"off": (0, 0), "split": (3, 5), "joint": (1, 2)}[graphs][base == "batched_mm"]
        assert all(len(s.graphs or {}) == parts for s in steps.layers)
        again = decode(model, runtime, steps, data)  # the recorded graphs, from a reset cache
        assert again[1] == results[graphs][1] and torch.equal(again[0], results[graphs][0])
    for graphs in ("split", "joint"):
        assert results[graphs][1] == results["off"][1]
        assert torch.equal(results[graphs][0], results["off"][0])  # the same kernels: identical, not just close
    assert sum(map(sum, results["off"][1])) > 0


@needs_gpu
@builds
@kinds
def test_loads_match_the_exact_evaluator(build, bonus, learned, tmp_path):
    plain, data = loud(build()).to(torch.float32), sequences()
    model = copy.deepcopy(plain)
    runtime, steps = gated(model, bonus, learned, theta_of(build), "off")
    _, misses = decode(model, runtime, steps, data)

    checkpoint, scorer = tmp_path / "gates.pt", tmp_path / "scorer.pt"
    torch.save({"gates": gate_state(runtime)}, checkpoint)
    method = {"name": "m", "kind": "gate", "checkpoint": str(checkpoint), "theta": theta_of(build)}
    if learned:
        save_scorer(random_scorer(len(steps.layers), runtime.experts[0].num_experts), scorer)
        method["scorer"] = str(scorer)
    evaluator = ExactEvaluator(copy.deepcopy(plain).cuda(), [method], CAPACITY)
    for block, router in zip(evaluator.blocks, evaluator.patched):
        block.gate = router
    assert misses == [evaluator.sequence(ids, p)["misses"][0].long().tolist() for ids, p in data]


@needs_gpu
def test_timing_script(tmp_path):
    from types import SimpleNamespace

    from scripts.time_decode_step import MODES, measure_all

    model = loud(tiny_deepseek()).to(torch.bfloat16)
    trained, _ = gated(copy.deepcopy(model), "stand_in_no_d", True, 0.15, "off")
    (tmp_path / "checkpoints").mkdir()
    torch.save({"gates": gate_state(trained)}, tmp_path / "checkpoints" / "latest.pt")
    save_scorer(random_scorer(2, 8), tmp_path / "scorer.pt")
    runtime = attach(model, capacity=CAPACITY, mode="offloaded", device="cuda")
    args = SimpleNamespace(run=str(tmp_path), theta=0.15, new_tokens=12, repeats=2, modes=MODES)
    results = measure_all(model, runtime, [[1, 2, 3, 4], [5, 6, 7]], args, eos=-1)
    for graphs in ("split", "joint"):
        for key in ("tokens", "loads_per_token"):
            assert results[graphs][key] == results["off"][key]
    assert set(results["joint"]["parts"]) == {"attention", "decide", "read", "copy", "math", "shared_expert", "rest"}
    assert set(results["original_lru"]["parts"]) == {
        "attention",
        "gate",
        "evict",
        "read_slots_copy",
        "math",
        "shared_expert",
        "rest",
    }
