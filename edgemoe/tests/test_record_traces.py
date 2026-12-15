"""record_traces.py: routing traces of every prefill and decode token, on the tiny Qwen3.5-MoE model."""

import sys
from pathlib import Path

import pytest
import torch

from moe_offload.patch import attach, attach_gate
from moe_offload.train.data import SequenceDataset
from moe_offload.train.replay import CacheReplay
from test_offload import NUM_EXPERTS, TOP_K, tiny_model
from test_train import DEVICE, router_topk, write_dataset


sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import record_traces  # noqa: E402


pytestmark = pytest.mark.usefixtures("torch_kernels")


def setup(tmp_path, num=5):
    write_dataset(tmp_path, num=num, seed=0)
    model = tiny_model().to(DEVICE)
    runtime = attach(model, capacity=6, mode="simulated")
    attach_gate(model, runtime, gate_type="linear")
    return model, runtime, SequenceDataset(tmp_path, "train", 64, 64)


def load(directory):
    shards = [torch.load(p, weights_only=False) for p in sorted(directory.glob("shard_*.pt"))]
    return {key: [x for s in shards for x in s[key]] for key in shards[0]}


def replay_misses(traces, capacity):
    """Decode misses when replaying the traces in order through one carried LRU cache."""
    replay = CacheReplay(len(traces["topk"][0]), NUM_EXPERTS, capacity)
    misses = 0
    for topk, prompt_len in zip(traces["topk"], traces["prompt_len"]):
        topk = topk.long()
        result = replay.replay(topk[:, :prompt_len], topk[:, prompt_len:], replay.start_state())
        replay.commit(result)
        misses += int(result.answer_misses.sum())
    return misses


def test_original_traces_are_the_original_routing(tmp_path):
    model, runtime, data = setup(tmp_path)
    record_traces.record_split(model, runtime, data, tmp_path / "out", 5, shard_size=2, top_logits=16)
    assert len(list((tmp_path / "out").glob("shard_*.pt"))) == 3

    traces = load(tmp_path / "out")
    reference = tiny_model().to(DEVICE)
    assert traces["index"] == list(range(5))
    for i in range(5):
        input_ids, prompt_len = data[i]
        expected = router_topk(reference, input_ids[:, :-1].to(DEVICE))  # the last token is never fed back
        topk = traces["topk"][i]
        assert topk.dtype == torch.uint8 and topk.shape == (len(runtime.gates), input_ids.shape[1] - 1, TOP_K)
        assert torch.equal(topk.long(), expected)
        assert traces["prompt_len"][i] == prompt_len
        # the stored logits: the routed experts first, then the highest of the rest
        assert traces["top_logits"][i].shape == (len(runtime.gates), input_ids.shape[1] - 1, NUM_EXPERTS)
        assert torch.equal(traces["top_index"][i][..., :TOP_K].long(), expected)
        values = traces["top_logits"][i].float()
        assert (values[..., TOP_K:].max(-1).values <= values[..., :TOP_K].min(-1).values).all()
        assert (values[..., TOP_K + 1 :] <= values[..., TOP_K:-1]).all()  # the rest in decreasing order
    # teacher mode: the live cache was neither read nor updated
    stats = runtime.residency.stats()
    assert stats["decode"]["hits"] + stats["decode"]["misses"] + stats["prefill"]["misses"] == 0


def test_existing_shards_are_kept(tmp_path):
    model, runtime, data = setup(tmp_path)
    out = tmp_path / "out"
    record_traces.record_split(model, runtime, data, out, 5, shard_size=2, top_logits=0)
    first = load(out)
    assert "top_logits" not in first
    stamp = (out / "shard_001.pt").stat().st_mtime_ns
    (out / "shard_000.pt").unlink()
    record_traces.record_split(model, runtime, data, out, 5, shard_size=2, top_logits=0)
    assert (out / "shard_001.pt").stat().st_mtime_ns == stamp  # kept
    again = load(out)
    assert all(torch.equal(a, b) for a, b in zip(again["topk"], first["topk"]))


def test_gated_traces_follow_the_replayed_cache(tmp_path):
    model, runtime, data = setup(tmp_path, num=6)
    record_traces.record_split(model, runtime, data, tmp_path / "original", 6, shard_size=10, top_logits=0)

    for gate in runtime.gates:
        gate.set_constant_bonus(50.0)  # route to cached experts whenever possible
    replay = CacheReplay(len(runtime.gates), NUM_EXPERTS, 6)
    record_traces.record_split(model, runtime, data, tmp_path / "gated", 6, shard_size=10, top_logits=0,
                               replay=replay, iterations=2)
    original, gated = load(tmp_path / "original"), load(tmp_path / "gated")
    assert replay_misses(gated, 6) < replay_misses(original, 6)
    assert not torch.equal(gated["topk"][-1], original["topk"][-1])
    # the replay carried its cache through every sequence
    assert int(replay.state.resident.sum()) == 6 * len(runtime.gates)

    with pytest.raises(FileExistsError):  # gated traces depend on the carried cache: no resuming
        record_traces.record_split(model, runtime, data, tmp_path / "gated", 6, shard_size=10, top_logits=0,
                                   replay=CacheReplay(len(runtime.gates), NUM_EXPERTS, 6))
