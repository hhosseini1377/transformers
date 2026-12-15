"""Decode graphs (`attach_gate(..., decode_graphs=True)`): the same routing as the eager gates (needs a GPU)."""

import pytest
import torch

from moe_offload.patch import attach, attach_gate
from moe_offload.train.trainer import gate_state, load_gate_state
from test_offload import generate, tiny_model


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def randomize(runtime, seed):
    """Random (fixed by `seed`) trained parameters, strong enough to change routing."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for gate in runtime.gates:
            for name, p in gate.named_parameters():
                if name != "w_hidden":
                    p.copy_(torch.randn(p.shape, generator=g) * 2)


def gated(mode, decode_graphs, capacity=4, seed=0, gate_type="factored"):
    model = tiny_model()
    if mode == "simulated":
        model = model.cuda()
    runtime = attach(model, capacity=capacity, mode=mode, device="cuda")
    attach_gate(model, runtime, gate_type=gate_type, decode_graphs=decode_graphs)
    randomize(runtime, seed)
    return model, runtime


@pytest.fixture
def prompt():
    torch.manual_seed(1)
    return torch.randint(0, 128, (1, 12), device="cuda")


def run(model, runtime, prompt, new_tokens=16):
    runtime.reset()
    seq, logits = generate(model, prompt, new_tokens)
    return seq, logits, runtime.residency.stats()


@pytest.mark.parametrize("mode", ["simulated", "offloaded"])
@pytest.mark.parametrize("gate_type", ["factored", "linear"])
def test_graphs_route_exactly_like_eager(mode, gate_type, prompt):
    eager_model, eager_runtime = gated(mode, decode_graphs=False, gate_type=gate_type)
    seq, logits, stats = run(eager_model, eager_runtime, prompt)
    assert all(g.graph_replays == 0 for g in eager_runtime.gates)

    model, runtime = gated(mode, decode_graphs=True, gate_type=gate_type)
    graph_seq, graph_logits, graph_stats = run(model, runtime, prompt)
    # the same kernels on the same data: identical, not just close
    assert torch.equal(graph_seq, seq)
    torch.testing.assert_close(graph_logits, logits, rtol=0, atol=0)
    assert graph_stats == stats
    assert stats["decode"]["misses"] > 0  # the cache changed between decode steps, and the graphs followed it
    # every decode step except the first new token (which comes from the prefill) went through each gate's graph
    assert all(g.graph_replays == 15 for g in runtime.gates)

    # a second generation reuses the captured graphs and still matches
    again_seq, _, again_stats = run(model, runtime, prompt)
    assert torch.equal(again_seq, seq) and again_stats == stats


def test_new_weights_reach_the_graph(prompt):
    model, runtime = gated("simulated", decode_graphs=True, seed=0)
    run(model, runtime, prompt)  # captures with seed-0 weights
    graphs = [g._decode_graph for g in runtime.gates]

    other_model, other_runtime = gated("simulated", decode_graphs=False, seed=1)
    load_gate_state(runtime, gate_state(other_runtime))  # in place, like loading a checkpoint
    seq, logits, stats = run(model, runtime, prompt)
    expected_seq, expected_logits, expected_stats = run(other_model, other_runtime, prompt)
    assert all(g._decode_graph is graph for g, graph in zip(runtime.gates, graphs))  # not recaptured
    assert torch.equal(seq, expected_seq) and stats == expected_stats
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)


def test_relinking_to_a_new_runtime_drops_the_graphs(prompt):
    model, runtime = gated("simulated", decode_graphs=True, capacity=4)
    run(model, runtime, prompt)
    assert all(g._decode_graph is not None for g in runtime.gates)

    # a new cache (other capacity, new residency tensor): stale graphs would read the old cache's residency
    new_runtime = attach(model, capacity=8, mode="simulated", device="cuda")
    attach_gate(model, new_runtime, gate_type="factored", decode_graphs=True)
    assert all(g._decode_graph is None for g in new_runtime.gates)
    seq, logits, stats = run(model, new_runtime, prompt)

    eager_model, eager_runtime = gated("simulated", decode_graphs=False, capacity=8)
    expected_seq, expected_logits, expected_stats = run(eager_model, eager_runtime, prompt)
    assert torch.equal(seq, expected_seq) and stats == expected_stats
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)


def test_prefill_and_recording_stay_eager(prompt):
    model, runtime = gated("simulated", decode_graphs=True)
    with torch.no_grad():
        model(input_ids=prompt)  # 12 tokens: prefill
        with runtime.recording() as record:
            model(input_ids=prompt[:, :1])  # one token, but recording: needs per-step tensors
    assert all(g.graph_replays == 0 and g._decode_graph is None for g in runtime.gates)
    assert len(record) == len(runtime.gates)
