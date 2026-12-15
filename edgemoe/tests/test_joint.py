"""Joint training of the gate and the eviction policy (train/joint.py) and the replay's LRU / collection switches."""

import json

import pytest
import torch

from moe_offload.train.data import SequenceDataset
from moe_offload.train.eviction import EvictionScorer, dense_probs, load_scorer, run_stream
from moe_offload.train.eviction_replay import LearnedReplay
from moe_offload.train.joint import JointConfig, JointTrainer
from moe_offload.train.trainer import prepare_model
from test_eviction import EXPERTS, LAYERS, full_traces
from test_eviction_replay import replay_all, scorer_for


def test_lru_switch_reproduces_lru():
    seqs = full_traces(21, num_sequences=5)
    replay = LearnedReplay(LAYERS, EXPERTS, 4, EvictionScorer(LAYERS, EXPERTS, hidden=8))
    replay.use_lru = True
    decode, prefill = replay_all(replay, seqs)
    reference = run_stream(seqs, [4], "lru", EXPERTS)
    assert torch.equal(decode, reference["decode_misses"][0])
    assert torch.equal(prefill, reference["prefill_misses"][0])


@pytest.mark.parametrize("use_lru", [True, False])
def test_collected_decisions_equal_the_offline_simulator_on_one_sequence(use_lru):
    # on a single sequence, "within the sequence" labels are the simulator's exact Belady labels
    seq = full_traces(22, num_sequences=1, prompt=(3, 6), answer=(12, 16))[0]
    scorer = scorer_for([seq], [4])
    replay = LearnedReplay(LAYERS, EXPERTS, 4, scorer)
    replay.use_lru, replay.collect_rate = use_lru, 1.0
    result = replay.replay(seq["prompt"], seq["answer"], replay.start_state(),
                           probs=dense_probs(seq["logits"], seq["index"], EXPERTS))
    ours = result.decisions
    reference = run_stream([seq], [4], "lru" if use_lru else "learned", EXPERTS, scorer=scorer,
                           collect_rate=1.0)["data"]
    assert ours is not None and set(ours) == set(reference)
    for key in ours:
        assert torch.equal(ours[key], reference[key]), key


def test_no_collection_by_default_and_labels_are_censored_at_the_sequence_end():
    seqs = full_traces(23, num_sequences=2, answer=(10, 14))
    replay = LearnedReplay(LAYERS, EXPERTS, 4, scorer_for(seqs, [4]))
    probs = [dense_probs(s["logits"], s["index"], EXPERTS) for s in seqs]
    first = replay.replay(seqs[0]["prompt"], seqs[0]["answer"], replay.start_state(), probs=probs[0])
    assert first.decisions is None
    replay.commit(first)
    replay.collect_rate = 1.0
    second = replay.replay(seqs[1]["prompt"], seqs[1]["answer"], replay.start_state(), probs=probs[1])
    d = second.decisions
    answer_len = seqs[1]["answer"].shape[1]
    # within the sequence a used-again distance is at most the steps left; anything else is "never"
    finite = d["dist"][d["valid"]]
    assert ((finite <= answer_len) | (finite >= 100_000)).all()


# -- the joint trainer on the tiny model -------------------------------------------------------------------------------


@pytest.mark.usefixtures("torch_kernels")
def test_joint_training_updates_gate_and_scorer_and_round_trips(tmp_path):
    from test_offload import tiny_model
    from test_train import DEVICE, write_dataset

    write_dataset(tmp_path, num=6, seed=0)
    settings = dict(dataset=str(tmp_path), capacity=6, grad_accum=2, steps=3, gradient_checkpointing=False,
                    eval_sequences=2, eval_every=1000, save_every=1000, log_every=1,
                    output_dir=str(tmp_path / "runs"), gate_type="factored", gate_bonus="diag",
                    joint_hidden=8, joint_sample_rate=1.0, joint_warmup_steps=1, joint_warmup_epochs=2,
                    joint_scorer_batch=32, joint_scorer_updates=2)

    def make(directory):
        model = tiny_model().to(DEVICE)
        runtime = prepare_model(model, JointConfig(**settings))
        data = SequenceDataset(tmp_path, "train", 64, 64)
        directory.mkdir(parents=True, exist_ok=True)
        return JointTrainer(model, runtime, JointConfig(**settings), data, data, directory)

    trainer = make(tmp_path / "run")
    assert trainer.replay.use_lru and not trainer.scorer_active
    gate_before = [p.detach().clone() for p in trainer.params]
    stream = trainer.train_data.stream(0)
    first = trainer.train_step(stream)  # warm-up step: LRU, decisions recorded, then the scorer takes over
    assert first["decisions_buffered"] > 0 and trainer.scorer_active and not trainer.replay.use_lru
    assert "scorer_warmup_train_loss" in first
    scorer_before = [p.detach().clone() for p in trainer.scorer.parameters()]
    second = trainer.train_step(stream)
    assert "scorer_loss" in second
    assert any(not torch.equal(p, b) for p, b in zip(trainer.scorer.parameters(), scorer_before))
    assert any(not torch.equal(p, b) for p, b in zip(trainer.params, gate_before))
    assert 0.0 <= trainer.evaluate()["val_counted_miss"] <= 1.0

    trainer.save_checkpoint()
    again = make(tmp_path / "again")
    again.load_checkpoint(trainer.run_dir / "checkpoints" / "latest.pt")
    assert again.scorer_active and not again.replay.use_lru and again.step == trainer.step
    assert all(torch.equal(a, b) for a, b in zip(again.scorer.state_dict().values(),
                                                  trainer.scorer.state_dict().values()))
    plain = load_scorer(trainer.run_dir / "checkpoints" / "latest_scorer.pt")
    assert all(torch.equal(a.cpu(), b.cpu())
               for a, b in zip(plain.state_dict().values(), trainer.scorer.state_dict().values()))

    trainer.fit()  # the remaining step, then scorer.pt
    assert (trainer.run_dir / "scorer.pt").exists()
    lines = [json.loads(line) for line in open(trainer.run_dir / "metrics.jsonl")]
    assert lines[-1]["step"] == 3 and lines[-1]["scorer_active"] == 1.0


def test_joint_config_trains_its_own_scorer():
    with pytest.raises(ValueError, match="own scorer"):
        JointConfig(eviction_scorer="x.pt")
    with pytest.raises(ValueError, match="one capacity"):
        JointConfig(capacity=[32, 64])
