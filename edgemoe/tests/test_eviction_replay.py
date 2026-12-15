"""Cache replay under the learned eviction policy (train/eviction_replay.py) and its use in gate training and tracing."""

import pytest
import torch

from moe_offload.train.eviction import EvictionScorer, dense_probs, normalization, run_stream, save_scorer
from moe_offload.train.eviction_replay import LearnedReplay, router_probs
from moe_offload.train.replay import expert_counts
from test_eviction import EXPERTS, LAYERS, full_traces


def scorer_for(seqs, caps, seed=0):
    """A small scorer, normalized on decisions from these traces (untrained weights are fine for equality tests)."""
    torch.manual_seed(seed)
    scorer = EvictionScorer(LAYERS, EXPERTS, hidden=8)
    data = run_stream(seqs, caps, "lru", EXPERTS, collect_rate=1.0)["data"]
    scorer.set_normalization(*normalization(data))
    return scorer.eval()


def replay_all(replay, seqs):
    decode = prefill = 0
    for s in seqs:
        probs = dense_probs(s["logits"], s["index"], EXPERTS)
        result = replay.replay(s["prompt"], s["answer"], replay.start_state(), probs=probs)
        replay.commit(result)
        decode = decode + result.answer_misses.sum(-1)
        prefill = prefill + result.prompt_misses
    return decode, prefill


@pytest.mark.parametrize("capacity", [3, 5, 9])  # 3: prompts overflow it
def test_learned_replay_reproduces_the_offline_simulator(capacity):
    seqs = full_traces(11, num_sequences=6)
    scorer = scorer_for(seqs, [capacity])
    reference = run_stream(seqs, [capacity], "learned", EXPERTS, scorer=scorer)
    decode, prefill = replay_all(LearnedReplay(LAYERS, EXPERTS, capacity, scorer), seqs)
    assert torch.equal(decode, reference["decode_misses"][0])
    assert torch.equal(prefill, reference["prefill_misses"][0])


def test_masks_are_the_cache_each_token_sees():
    seqs = full_traces(12, num_sequences=3)
    replay = LearnedReplay(LAYERS, EXPERTS, 5, scorer_for(seqs, [5]))
    for s in seqs:
        probs = dense_probs(s["logits"], s["index"], EXPERTS)
        start = replay.start_state()
        result = replay.replay(s["prompt"], s["answer"], start, probs=probs)
        prompt_len = s["prompt"].shape[1]
        assert torch.equal(result.masks[:, :prompt_len], start.resident[:, None].expand(-1, prompt_len, -1))
        needed = expert_counts(s["answer"].long()[:, :, None, :], EXPERTS) > 0  # [L, A, E]
        misses = (needed & ~result.masks[:, prompt_len:]).sum(-1)
        assert torch.equal(misses, result.answer_misses)
        assert int(result.final.resident.sum(-1).max()) <= 5
        replay.commit(result)


def test_without_carry_every_sequence_starts_empty():
    seqs = full_traces(13, num_sequences=4)
    scorer = scorer_for(seqs, [4])
    replay = LearnedReplay(LAYERS, EXPERTS, 4, scorer, carry=False)
    decode, _ = replay_all(replay, seqs)
    alone = sum(run_stream([s], [4], "learned", EXPERTS, scorer=scorer)["decode_misses"][0] for s in seqs)
    assert torch.equal(decode, alone)
    assert not replay.state.resident.any()


def test_router_probs_match_the_traces_top_logits():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(LAYERS, 7, EXPERTS, generator=g)
    values, index = logits.topk(6, dim=-1)
    assert torch.allclose(router_probs(logits, top_m=6), dense_probs(values.half(), index, EXPERTS))
    assert torch.allclose(router_probs(logits).sum(-1), torch.ones(LAYERS, 7))


def test_needs_probs_and_a_uniform_capacity():
    seqs = full_traces(14, num_sequences=1)
    scorer = scorer_for(seqs, [4])
    replay = LearnedReplay(LAYERS, EXPERTS, 4, scorer)
    with pytest.raises(ValueError, match="router probabilities"):
        replay.replay(seqs[0]["prompt"], seqs[0]["answer"], replay.start_state())
    with pytest.raises(ValueError, match="same capacity"):
        LearnedReplay(LAYERS, EXPERTS, [4, 5, 6], scorer)
    with pytest.raises(ValueError, match="layers"):
        LearnedReplay(LAYERS + 1, EXPERTS, 4, scorer)


# -- with the tiny model: gate training and gated traces under the learned policy -------------------------------------


@pytest.mark.usefixtures("torch_kernels")
def test_gate_training_and_tracing_under_the_learned_policy(tmp_path):
    from test_offload import NUM_EXPERTS
    from test_record_traces import load
    from test_train import make_trainer

    import record_traces

    tiny_layers = 4
    torch.manual_seed(0)
    path = tmp_path / "scorer.pt"
    save_scorer(EvictionScorer(tiny_layers, NUM_EXPERTS, hidden=8), path)

    trainer, model, runtime = make_trainer(tmp_path / "run", gate_type="factored", gate_bonus="diag",
                                           eviction_scorer=str(path), steps=2)
    assert isinstance(trainer.replay, LearnedReplay)
    before = [p.detach().clone() for p in trainer.params]
    trainer.train_step(trainer.train_data.stream(0))
    assert any(not torch.equal(p, b) for p, b in zip(trainer.params, before))
    assert int(trainer.replay.state.resident.sum(-1).max()) <= 6 and trainer.replay.state.features.step > 0
    val = trainer.evaluate()
    assert 0.0 <= val["val_counted_miss"] <= 1.0

    trainer.save_checkpoint()  # the carried state (cache + scorer features) round-trips
    again, _, _ = make_trainer(tmp_path / "again", gate_type="factored", gate_bonus="diag",
                               eviction_scorer=str(path), steps=2)
    again.load_checkpoint(trainer.run_dir / "checkpoints" / "latest.pt")
    assert torch.equal(again.replay.state.resident, trainer.replay.state.resident)
    assert again.replay.state.features.step == trainer.replay.state.features.step

    # gated traces with the cache simulated by the learned policy
    replay = LearnedReplay(tiny_layers, NUM_EXPERTS, 6, str(path))
    record_traces.record_split(model, runtime, trainer.val_data, tmp_path / "traces", 4, shard_size=10,
                               top_logits=16, replay=replay)
    traces = load(tmp_path / "traces")
    assert len(traces["topk"]) == 4 and traces["topk"][0].shape[0] == tiny_layers
    assert int(replay.state.resident.sum(-1).max()) <= 6 and replay.state.features.step > 0
