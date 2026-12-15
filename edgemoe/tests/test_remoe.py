"""ReMoE baseline (train/remoe.py): its losses, training of the router weights only, and loading them back."""

import argparse
import copy
import math

import pytest
import torch
import yaml

from moe_offload.config import config_path
from moe_offload.patch import attach
from moe_offload.train.data import SequenceDataset
from moe_offload.train.methods import configure_gates, method_name
from moe_offload.train.remoe import (
    ReMoEConfig,
    ReMoETrainer,
    combine,
    expert_overlap,
    lag_loss,
    linear_schedule,
    load_remoe_config,
    prepare_remoe_model,
    reuse_loss,
    router_weights,
    set_router_weights,
    smooth_loss,
    sym_kl,
    trust_loss,
    working_set_loss,
)
from test_offload import NUM_EXPERTS, tiny_model
from test_train import DEVICE, router_topk, write_dataset


pytestmark = pytest.mark.usefixtures("torch_kernels")


# -- losses -------------------------------------------------------------------------------------------------------------


def test_reuse_loss_by_hand():
    probs = torch.tensor([[0.5, 0.3, 0.2, 0.0], [0.1, 0.6, 0.1, 0.2], [0.4, 0.4, 0.1, 0.1]])
    indices = torch.tensor([[0, 1], [1, 3], [0, 1]])  # top-2 per token
    # m_1 = (P_1[0] + P_1[1]) / 2 = 0.35, m_2 = (P_2[1] + P_2[3]) / 2 = 0.25
    assert reuse_loss(probs, indices).item() == pytest.approx(-math.log(0.3 + 1e-8))


def test_divergences():
    g = torch.Generator().manual_seed(0)
    log_p = torch.log_softmax(torch.randn(5, 6, generator=g), -1)
    log_q = torch.log_softmax(torch.randn(5, 6, generator=g), -1)
    assert torch.allclose(sym_kl(log_p, log_q), sym_kl(log_q, log_p))
    assert torch.allclose(sym_kl(log_p, log_p), torch.zeros(5), atol=1e-6)
    assert trust_loss(log_p, log_p).item() == pytest.approx(0.0, abs=1e-6)
    assert trust_loss(log_p, log_q).item() > 0
    # with lag 1 only, the lag loss is the smoothness loss
    assert lag_loss(log_p, [1]).item() == pytest.approx(smooth_loss(log_p).item())
    # lags at least as long as the sequence add nothing, but still count in 1/|D|
    assert lag_loss(log_p, [1, 9]).item() == pytest.approx(smooth_loss(log_p).item() / 2)
    by_hand = (sym_kl(log_p[1:], log_p[:-1]).sum() + sym_kl(log_p[2:], log_p[:-2]).sum()) / (2 * 4)
    assert lag_loss(log_p, [1, 2]).item() == pytest.approx(by_hand.item())


def test_working_set_loss():
    uniform = torch.full((8, 4), 0.25)
    assert working_set_loss(uniform, 4).item() == pytest.approx(math.log(4))
    one_hot = torch.zeros(8, 4)
    one_hot[:, 2] = 1
    assert working_set_loss(one_hot, 4).item() == pytest.approx(0.0, abs=1e-6)
    alternating = torch.eye(2).repeat(4, 1)  # experts 0, 1, 0, 1, ...: each window of 2 averages to [0.5, 0.5]
    assert working_set_loss(alternating, 2).item() == pytest.approx(math.log(2))
    assert working_set_loss(alternating, 1).item() == pytest.approx(0.0, abs=1e-6)
    assert working_set_loss(uniform[:3], 16).item() == pytest.approx(math.log(4))  # fewer tokens than W: one window


def test_expert_overlap():
    indices = torch.tensor([[0, 1], [1, 2], [3, 4], [3, 4]])
    assert expert_overlap(indices).item() == pytest.approx((0.5 + 0.0 + 1.0) / 3)


def test_combine_and_schedules():
    cfg = ReMoEConfig(remoe_reuse_warmup=10, remoe_loc_warmup=20)
    terms = {"trust": torch.tensor(1.0), "reuse": torch.tensor(1.0), "smooth": torch.tensor(1.0),
             "lag": torch.tensor(1.0), "ws": torch.tensor(1.0)}
    lm = torch.tensor(2.0)
    locality = cfg.remoe_lambda_smooth + cfg.remoe_lambda_lag + cfg.remoe_lambda_ws
    assert combine(terms, lm, cfg, 0).item() == pytest.approx(2 + cfg.remoe_lambda_kl)
    assert combine(terms, lm, cfg, 5).item() == pytest.approx(
        2 + cfg.remoe_lambda_kl + 0.5 * cfg.remoe_lambda_reuse + 0.25 * locality)
    assert combine(terms, lm, cfg, 40).item() == pytest.approx(
        2 + cfg.remoe_lambda_kl + cfg.remoe_lambda_reuse + locality)
    factor = linear_schedule(4, 12)
    assert [factor(s) for s in (0, 3, 4, 8, 12)] == pytest.approx([0.25, 1.0, 1.0, 0.5, 0.0])


def test_config_file_lists_every_setting_and_validates():
    with open(config_path("remoe")) as f:
        listed = set(yaml.safe_load(f))
    fields = set(ReMoEConfig.__dataclass_fields__)
    assert listed == fields, f"missing {sorted(fields - listed)}, unknown {sorted(listed - fields)}"
    cfg = load_remoe_config("remoe")
    assert cfg.lr == 5e-5 and cfg.steps == 2000 and cfg.remoe_lambda_kl == 0.45 and cfg.remoe_lambda_reuse == 0.2
    with pytest.raises(ValueError, match="linear"):
        load_remoe_config("remoe", gate_type="factored")
    with pytest.raises(ValueError):
        load_remoe_config("remoe", remoe_lm_loss="mse")


# -- training on the tiny model ---------------------------------------------------------------------------------------


def make_trainer(tmp_path, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    write_dataset(tmp_path, num=6, seed=0)
    settings = dict(
        dataset=str(tmp_path), capacity=6, grad_accum=2, steps=3, gradient_checkpointing=False,
        eval_sequences=2, eval_every=1000, save_every=1000, log_every=1, output_dir=str(tmp_path / "runs"),
        lr=1e-2, lr_warmup=1, remoe_reuse_warmup=0, remoe_loc_warmup=0, remoe_window=4, remoe_lags=[1, 2],
        remoe_eval_capacities=[4, 8],
    )
    settings.update(overrides)
    cfg = ReMoEConfig(**settings)
    model = tiny_model().to(DEVICE)
    runtime = prepare_remoe_model(model, cfg)
    train = SequenceDataset(tmp_path, "train", 64, 64)
    val = SequenceDataset(tmp_path, "val", 64, 64)
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    return ReMoETrainer(model, runtime, cfg, train, val, run_dir), model, runtime


def test_untrained_start_and_only_router_weights_train(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    input_ids, prompt_len = trainer.train_data[0]
    metrics, record = trainer.sequence_terms(input_ids.to(DEVICE), prompt_len, backward=False)
    assert metrics["trust"] == pytest.approx(0.0, abs=1e-5)  # untrained: the router is its own reference
    assert len(record) == len(runtime.gates)

    before = [g.w_hidden.detach().clone() for g in runtime.gates]
    frozen = {n: p.detach().clone() for n, p in model.named_parameters() if ".gate." not in n}
    trainer.train_step(trainer.train_data.stream(0))
    changed = [not torch.equal(g.w_hidden, b) for g, b in zip(runtime.gates, before)]
    assert any(changed)
    for g, b in zip(runtime.gates, before):
        assert torch.equal(g.w_hidden_teacher, b)  # the reference stays the original router
        assert not g.w_residency.any()  # the cache bonus stays zero: plain routers
    for n, p in model.named_parameters():
        if n in frozen:
            assert torch.equal(p, frozen[n]), n
    for g, m in zip(runtime.gates, trainer.masters):
        assert torch.equal(g.w_hidden, m.to(g.w_hidden.dtype))


def test_fp32_masters_keep_small_updates(tmp_path):
    trainer, _, runtime = make_trainer(tmp_path, lr=1e-7)
    masters = [m.clone() for m in trainer.masters]
    weights = [g.w_hidden.detach().clone() for g in runtime.gates]
    trainer.train_step(trainer.train_data.stream(0))
    assert any(not torch.equal(m, b) for m, b in zip(trainer.masters, masters))  # fp32 holds the update
    if weights[0].dtype == torch.bfloat16:
        # below bf16 resolution for all but near-zero weights: the routers' weights barely move, the masters do
        moved_bf16 = sum(int((g.w_hidden != b).sum()) for g, b in zip(runtime.gates, weights))
        moved_fp32 = sum(int((m != b).sum()) for m, b in zip(trainer.masters, masters))
        assert moved_bf16 < 0.1 * moved_fp32


def test_teacher_mode_routes_like_the_original_after_training(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    for _ in range(2):
        trainer.train_step(trainer.train_data.stream(0))
    reference = tiny_model().to(DEVICE)
    input_ids = torch.randint(0, 128, (1, 10), device=DEVICE)
    with torch.no_grad(), runtime.teacher_mode(), runtime.recording() as record:
        model(input_ids=input_ids, use_cache=False)
    teacher = torch.stack([record[layer]["indices"].cpu() for layer in range(len(record))])
    assert torch.equal(teacher, router_topk(reference, input_ids))


def test_fit_logs_and_checkpoint_round_trip(tmp_path):
    trainer, _, runtime = make_trainer(tmp_path, steps=2, eval_every=2, save_every=2)
    trainer.fit()
    lines = [yaml.safe_load(line) for line in open(trainer.run_dir / "metrics.jsonl")]
    assert lines[0]["step"] == 0 and lines[0]["val_kl"] == pytest.approx(0.0, abs=1e-5)  # the original routers
    final = lines[-1]
    assert final["step"] == 2
    for key in ("val_kl", "val_counted_miss", "val_counted_miss_cap4", "val_counted_miss_cap8", "val_eor",
                "val_reuse", "val_trust", "val_lm"):
        assert key in final, key
    assert final["val_counted_miss_cap4"] >= final["val_counted_miss_cap8"]

    resumed, _, runtime2 = make_trainer(tmp_path / "again", steps=2)
    resumed.load_checkpoint(trainer.run_dir / "checkpoints" / "latest.pt")
    assert resumed.step == 2
    for a, b in zip(runtime.gates, runtime2.gates):
        assert torch.equal(a.w_hidden, b.w_hidden)
    for a, b in zip(trainer.masters, resumed.masters):
        assert torch.equal(a, b)
    assert resumed.scheduler.get_last_lr() == trainer.scheduler.get_last_lr()


def test_router_weights_load_into_plain_routers(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path, steps=2, save_every=2)
    trainer.fit()
    checkpoint = trainer.run_dir / "checkpoints" / "latest.pt"
    input_ids = torch.randint(0, 128, (1, 12), device=DEVICE)
    masks = torch.zeros(len(runtime.gates), 12, NUM_EXPERTS, dtype=torch.bool, device=runtime.residency.device)
    with torch.no_grad(), runtime.mask_mode(masks), runtime.recording() as record:
        model(input_ids=input_ids, use_cache=False)
    trained = torch.stack([record[layer]["indices"].cpu() for layer in range(len(record))])

    plain = tiny_model().to(DEVICE)
    assert not torch.equal(router_topk(plain, input_ids), trained)  # training changed the routing
    assert set_router_weights(plain, router_weights(checkpoint)) == len(runtime.gates)
    assert torch.equal(router_topk(plain, input_ids), trained)

    # through the benchmark's method selection: the routers change, no gate is attached
    fresh = copy.deepcopy(tiny_model()).to(DEVICE)
    fresh_runtime = attach(fresh, capacity=6, mode="simulated")
    args = argparse.Namespace(router_weights=str(checkpoint), checkpoint=None, beta=None, bias_file=None,
                              bias_stat="gap", bias_lambda=None, layer_sweep=None, cmr_target=None)
    assert method_name(args) == "router_weights"
    assert configure_gates(fresh, fresh_runtime, args) is None
    assert fresh_runtime.gates is None
    assert torch.equal(router_topk(fresh, input_ids), trained)
