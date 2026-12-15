"""Training pipeline on the tiny Qwen3.5-MoE model (runs on CPU or GPU)."""

import json

import pytest
import torch

from moe_offload.config import TrainConfig
from moe_offload.train.data import SequenceDataset
from moe_offload.train.replay import CacheReplay
from moe_offload.train.trainer import (
    GateTrainer,
    checkpoint_gate_config,
    checkpoint_gate_type,
    load_gate_checkpoint,
    prepare_model,
)
from test_offload import NUM_EXPERTS, TOP_K, tiny_model


pytestmark = pytest.mark.usefixtures("torch_kernels")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FACTORED = dict(gate_type="factored", gate_bonus="diag_lowrank", gate_bonus_rank=4)
GATES = {"linear": {"gate_type": "linear"}, "token_scaled": {"gate_type": "token_scaled"}, "factored": FACTORED}


def write_dataset(directory, num, seed):
    g = torch.Generator().manual_seed(seed)
    for split in ("train", "val"):
        with open(directory / f"{split}.jsonl", "w") as f:
            for _ in range(num):
                prompt = torch.randint(0, 128, (int(torch.randint(3, 8, (1,), generator=g)),), generator=g)
                answer = torch.randint(0, 128, (int(torch.randint(4, 12, (1,), generator=g)),), generator=g)
                f.write(json.dumps({"prompt_ids": prompt.tolist(), "answer_ids": answer.tolist()}) + "\n")


def make_trainer(tmp_path, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_dataset(tmp_path, num=6, seed=0)
    settings = dict(
        dataset=str(tmp_path),
        capacity=6,
        grad_accum=2,
        steps=3,
        gradient_checkpointing=False,
        eval_sequences=3,
        eval_every=1000,
        save_every=1000,
        log_every=1,
        output_dir=str(tmp_path / "runs"),
    )
    settings.update(overrides)
    cfg = TrainConfig(**settings)
    model = tiny_model().to(DEVICE)
    runtime = prepare_model(model, cfg)
    train = SequenceDataset(tmp_path, "train", 64, 64)
    val = SequenceDataset(tmp_path, "val", 64, 64)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return GateTrainer(model, runtime, cfg, train, val, run_dir), model, runtime


def router_topk(model, input_ids):
    """Top-k of the original routers (hooks on an unpatched model)."""
    record = {}
    hooks = [
        layer.mlp.gate.register_forward_hook(lambda m, i, o, layer_idx=idx: record.__setitem__(layer_idx, o[2]))
        for idx, layer in enumerate(model.model.layers)
    ]
    with torch.no_grad():
        model(input_ids=input_ids, use_cache=False)
    for h in hooks:
        h.remove()
    return torch.stack([record[i].cpu() for i in range(len(record))])


@pytest.mark.parametrize("gate_type", list(GATES))
def test_teacher_and_untrained_mask_mode_reproduce_the_original_model(tmp_path, gate_type):
    reference = tiny_model().to(DEVICE)
    input_ids = torch.randint(0, 128, (1, 10), device=DEVICE)
    with torch.no_grad():
        expected = reference(input_ids=input_ids, use_cache=False).logits

    trainer, model, runtime = make_trainer(tmp_path, **GATES[gate_type])
    with torch.no_grad():
        with runtime.teacher_mode():
            assert torch.equal(model(input_ids=input_ids, use_cache=False).logits, expected)
        masks = torch.rand(len(runtime.gates), 10, NUM_EXPERTS, device=DEVICE) < 0.5
        with runtime.mask_mode(masks):
            # zero residency weights: masks have no effect yet
            assert torch.equal(model(input_ids=input_ids, use_cache=False).logits, expected)
    # mask and teacher passes leave the live cache alone
    assert runtime.residency.stats()["prefill"]["misses"] == 0


def test_untrained_masks_equal_replay_of_original_routing(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    input_ids, prompt_len = trainer.train_data[0]
    input_ids = input_ids.to(DEVICE)
    masks, _ = trainer.compute_masks(input_ids, prompt_len, trainer._new_replay())

    topk = router_topk(tiny_model().to(DEVICE), input_ids)
    replay = CacheReplay(topk.shape[0], NUM_EXPERTS, 6)
    expected = replay.replay(topk[:, :prompt_len], topk[:, prompt_len:], replay.start_state()).masks
    assert torch.equal(masks.cpu(), expected)


@pytest.mark.parametrize("gate_type", list(GATES))
def test_initial_loss_is_zero_kl_and_lambda_zero_has_no_gradient(tmp_path, gate_type):
    trainer, model, runtime = make_trainer(tmp_path, lam=0.0, **GATES[gate_type])
    metrics = trainer.train_step(trainer.train_data.stream(seed=0))
    assert metrics["kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["grad_norm"] == pytest.approx(0.0, abs=1e-6)
    assert 0 < metrics["expected_miss"] <= 1
    assert 0 <= metrics["counted_miss"] <= 1


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("gate_type", list(GATES))
def test_training_lowers_expected_miss(tmp_path, checkpointing, gate_type):
    trainer, model, runtime = make_trainer(
        tmp_path, lam=1.0, lr=0.05, gradient_checkpointing=checkpointing, **GATES[gate_type]
    )
    before = trainer.evaluate()["val_expected_miss"]
    initial = [[p.detach().clone() for p in g.residency_parameters()] for g in runtime.gates]
    stream = trainer.train_data.stream(seed=0)
    for _ in range(15):
        metrics = trainer.train_step(stream)
    assert metrics["grad_norm"] > 0
    after = trainer.evaluate()
    assert after["val_expected_miss"] < before
    assert after["val_kl"] > 0  # routing moved away from the teacher
    # the residency parameters moved, the hidden weights did not
    moved = [
        not torch.equal(p, q) for g, init in zip(runtime.gates, initial) for p, q in zip(g.residency_parameters(), init)
    ]
    assert any(moved)
    assert all(not g.w_hidden.requires_grad for g in runtime.gates)


@pytest.mark.parametrize("gate_type", list(GATES))
def test_fit_logs_and_checkpoint_round_trip(tmp_path, gate_type):
    trainer, model, runtime = make_trainer(
        tmp_path, lam=1.0, lr=0.05, steps=2, eval_every=2, save_every=2, **GATES[gate_type]
    )
    trainer.fit()
    lines = [json.loads(line) for line in open(trainer.run_dir / "metrics.jsonl")]
    assert [m["step"] for m in lines] == [1, 2] and "val_kl" in lines[-1]
    checkpoint = trainer.run_dir / "checkpoints" / "latest.pt"
    assert checkpoint.exists()

    assert checkpoint_gate_type(checkpoint) == gate_type
    assert checkpoint_gate_config(checkpoint) == runtime.gates[0].config
    if gate_type != "linear":
        assert "gate_scale" in lines[-1] and "val_gate_scale" in lines[-1]

    fresh, _, fresh_runtime = make_trainer(tmp_path / "other", **GATES[gate_type])
    load_gate_checkpoint(fresh_runtime, checkpoint)
    for a, b in zip(runtime.gates, fresh_runtime.gates):
        for (name, p), q in zip(a.named_parameters(), b.parameters()):
            assert torch.equal(p.cpu(), q.cpu()), name
        for (name, p), q in zip(a.named_buffers(), b.buffers()):
            assert torch.equal(p.cpu(), q.cpu()), name

    other_type = "linear" if gate_type != "linear" else "factored"
    _, _, mismatched = make_trainer(tmp_path / "mismatch", **GATES[other_type])
    with pytest.raises(ValueError, match="gates"):
        load_gate_checkpoint(mismatched, checkpoint)

    fresh.load_checkpoint(checkpoint)
    assert fresh.step == 2 and fresh.sequences_seen == trainer.sequences_seen
    assert torch.equal(fresh.replay.state.resident, trainer.replay.state.resident)


def test_train_hidden_weights_keeps_a_teacher_copy(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path, lam=1.0, lr=0.05, train_hidden_weights=True)
    stream = trainer.train_data.stream(seed=0)
    trainer.train_step(stream)
    gate = runtime.gates[0]
    assert gate.w_hidden.requires_grad and not torch.equal(gate.w_hidden, gate.w_hidden_teacher)
    # the teacher still routes like the original model
    reference = tiny_model().to(DEVICE)
    input_ids = torch.randint(0, 128, (1, 6), device=DEVICE)
    with torch.no_grad(), runtime.teacher_mode():
        got = model(input_ids=input_ids, use_cache=False).logits
    with torch.no_grad():
        assert torch.equal(got, reference(input_ids=input_ids, use_cache=False).logits)


# --- data building, live evaluation, configs ---------------------------------------------------------------------


def test_load_prompts_from_jsonl(tmp_path):
    from moe_offload.train.data import load_prompts

    path = tmp_path / "prompts.jsonl"
    rows = [
        {"prompt": "first"},
        {"prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "second"}]},
        {"prompt": "  "},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    assert sorted(load_prompts(str(path), "unused", "prompt", num=10, seed=0)) == ["first", "second"]


def generated_dataset(directory, model, num, new_tokens):
    """A dataset whose answers are `model`'s own greedy continuations (one prompt at a time: no padding)."""
    from moe_offload.train.data import generate_answers

    directory.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(1)
    with open(directory / "val.jsonl", "w") as f:
        for _ in range(num):
            prompt = torch.randint(0, 128, (6,), generator=g).tolist()
            answer = generate_answers(model, [prompt], new_tokens, pad_id=0, eos_ids=set())[0]
            f.write(json.dumps({"prompt_ids": prompt, "answer_ids": answer}) + "\n")
    return SequenceDataset(directory, "val", 64, 64)


def test_evaluate_live(tmp_path):
    from moe_offload.patch import attach, attach_gate
    from moe_offload.train.evaluate import evaluate_live

    reference = tiny_model().to(DEVICE)
    data = generated_dataset(tmp_path / "data", reference, num=4, new_tokens=8)

    # original routers in a simulated cache: answers reproduced exactly
    plain = tiny_model().to(DEVICE)
    plain_runtime = attach(plain, capacity=4, mode="simulated")
    baseline = evaluate_live(plain, plain_runtime, data, num_sequences=4, max_new_tokens=8)
    assert baseline["prefix_agreement"] == 1.0 and baseline["exact_match"] == 1.0
    assert baseline["generated_tokens"] == 32 and 0 < baseline["decode_miss_rate"] < 1

    # untrained gates change nothing
    model = tiny_model().to(DEVICE)
    runtime = attach(model, capacity=4, mode="simulated")
    attach_gate(model, runtime)
    untrained = evaluate_live(model, runtime, data, num_sequences=4, max_new_tokens=8)
    assert untrained["decode_miss_rate"] == baseline["decode_miss_rate"] and untrained["exact_match"] == 1.0

    # a large constant bonus for cached experts cuts misses (and changes the answers)
    for gate in runtime.gates:
        gate.set_constant_bonus(50.0)
    biased = evaluate_live(model, runtime, data, num_sequences=4, max_new_tokens=8)
    assert biased["decode_miss_rate"] < baseline["decode_miss_rate"]


def test_train_config_file_lists_every_setting():
    import yaml

    from moe_offload.config import config_path, load_train_config

    listed = yaml.safe_load(config_path("train_gate").read_text())
    assert set(listed) == set(TrainConfig().to_dict())
    cfg = load_train_config("train_gate", lam=0.3)
    assert cfg.lam == 0.3 and cfg.lr == 1.0e-3


def test_parse_overrides():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_gate", Path(__file__).parents[1] / "scripts" / "train_gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_overrides(["lam=0.3", "capacity=32", "cache_init=empty"]) == {
        "lam": 0.3,
        "capacity": 32,
        "cache_init": "empty",
    }


def test_feature_calibration_and_top_m_training(tmp_path):
    trainer, model, runtime = make_trainer(
        tmp_path, lam=1.0, lr=0.05, miss_loss="top_m", miss_top_m=6, **FACTORED
    )
    stats = trainer.calibrate_features()
    assert set(stats) == set(TrainConfig().gate_features)
    gate = runtime.gates[0]
    assert not torch.equal(gate.feature_std, torch.ones_like(gate.feature_std))  # measured, not the defaults
    # calibration changes nothing about routing yet (the bonus is still zero)
    input_ids, prompt_len = trainer.train_data[0]
    input_ids = input_ids.to(DEVICE)
    masks, _ = trainer.compute_masks(input_ids, prompt_len, trainer._new_replay())
    assert trainer.sequence_losses(input_ids, prompt_len, masks, backward=False)["kl"] == pytest.approx(0.0, abs=1e-6)

    before = trainer.evaluate()["val_expected_miss"]
    stream = trainer.train_data.stream(seed=0)
    for _ in range(15):
        trainer.train_step(stream)
    assert trainer.evaluate()["val_expected_miss"] < before


def test_no_calibration_without_features(tmp_path):
    trainer, _, _ = make_trainer(tmp_path)
    assert trainer.calibrate_features() is None


# --- perplexity ------------------------------------------------------------------------------------------------


def test_perplexity_of_untrained_gates_equals_the_original_and_matches_a_direct_computation(tmp_path):
    from moe_offload.train.evaluate import evaluate_perplexity

    trainer, model, runtime = make_trainer(tmp_path)
    result = evaluate_perplexity(model, runtime, trainer.val_data, num_sequences=3)
    assert result["perplexity_sequences"] == 3
    assert result["perplexity"] == result["perplexity_original"]
    assert result["perplexity_ratio"] == 1.0 and result["kl_per_token"] == pytest.approx(0.0, abs=1e-6)
    # neither pass touches the live cache
    assert runtime.residency.stats()["prefill"]["misses"] == 0

    # the same number, directly from an unmodified model
    reference = tiny_model().to(DEVICE).eval()
    nll, tokens = 0.0, 0
    with torch.no_grad():
        for index in range(3):
            input_ids, prompt_len = trainer.val_data[index]
            input_ids = input_ids.to(DEVICE)
            logits = reference(input_ids=input_ids, use_cache=False).logits[0].float()
            targets = input_ids[0, prompt_len:]
            nll += torch.nn.functional.cross_entropy(logits[prompt_len - 1 : -1], targets, reduction="sum").item()
            tokens += targets.numel()
    assert result["perplexity_tokens"] == tokens
    assert result["nll_per_token"] == pytest.approx(nll / tokens, rel=1e-5)


def test_perplexity_moves_with_a_cache_bonus_and_reports_kl(tmp_path):
    from moe_offload.train.evaluate import evaluate_perplexity

    trainer, model, runtime = make_trainer(tmp_path)
    for gate in runtime.gates:
        gate.set_constant_bonus(50.0)
    result = evaluate_perplexity(model, runtime, trainer.val_data, num_sequences=3)
    assert result["kl_per_token"] > 0
    assert result["perplexity"] != result["perplexity_original"]
    assert result["perplexity_ratio"] == pytest.approx(result["perplexity"] / result["perplexity_original"], rel=1e-6)
