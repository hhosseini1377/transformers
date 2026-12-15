"""The training-free fixed-bias baseline, on the tiny Qwen3.5-MoE model (runs on CPU or GPU)."""

import json

import pytest
import torch

from moe_offload.train.baseline import apply_bias, logit_stats, measure_logit_scale
from test_offload import NUM_EXPERTS, tiny_model
from test_train import DEVICE, make_trainer


pytestmark = pytest.mark.usefixtures("torch_kernels")


def test_logit_stats_on_a_hand_made_example():
    logits = torch.tensor([[5.0, 3.0, 2.0, -1.0], [0.0, 1.0, 4.0, 2.0]])
    stats = logit_stats(logits, top_k=2)  # l_1 - l_3: 5 - 2 and 4 - 1
    assert stats == {"gap_sum": 6.0, "count": 2, "low": -1.0, "high": 5.0}


def test_measure_matches_the_original_routers_and_leaves_the_cache_alone(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    scales = measure_logit_scale(model, runtime, trainer.train_data, num_sequences=3)
    assert scales["num_sequences"] == 3
    assert runtime.residency.stats()["prefill"]["misses"] == 0
    assert runtime.residency.stats()["decode"]["misses"] == 0

    # the same statistics, from hooks on the routers of an unpatched model
    reference = tiny_model().to(DEVICE)
    top_k = runtime.gates[0].top_k
    logits = {i: [] for i in range(len(reference.model.layers))}
    hooks = [
        layer.mlp.gate.register_forward_hook(lambda m, i, o, idx=idx: logits[idx].append(o[0].detach().float().cpu()))
        for idx, layer in enumerate(reference.model.layers)
    ]
    prompt_lens = []
    with torch.no_grad():
        for index in range(3):
            input_ids, prompt_len = trainer.train_data[index]
            prompt_lens.append(prompt_len)
            reference(input_ids=input_ids.to(DEVICE), use_cache=False)
    for hook in hooks:
        hook.remove()
    for layer, per_sequence in logits.items():
        answers = torch.cat([seq[p:] for seq, p in zip(per_sequence, prompt_lens)])
        top = answers.topk(top_k + 1, dim=-1).values
        assert scales["gap"][layer] == pytest.approx((top[:, 0] - top[:, top_k]).mean().item(), rel=1e-5)
        assert scales["range"][layer] == pytest.approx((answers.max() - answers.min()).item(), rel=1e-5)


def test_each_layer_adds_its_bias_to_cached_experts_only(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    bias = [0.5 + i for i in range(len(runtime.gates))]
    apply_bias(runtime, bias, lam=0.5)
    resident = torch.zeros(NUM_EXPERTS, dtype=torch.bool, device=DEVICE)
    resident[[1, 4, 9]] = True
    for gate, value in zip(runtime.gates, bias):
        torch.testing.assert_close(gate.bonus(resident.float()), 0.5 * value * resident.float())

    with pytest.raises(ValueError):
        apply_bias(runtime, bias[:-1], lam=1.0)


def test_lambda_zero_is_the_original_and_a_large_bias_cuts_misses(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    scales = measure_logit_scale(model, runtime, trainer.train_data, num_sequences=3)

    apply_bias(runtime, scales["gap"], lam=0.0)
    original = trainer.evaluate()
    assert original["val_kl"] == pytest.approx(0.0, abs=1e-6)

    apply_bias(runtime, scales["gap"], lam=5.0)
    biased = trainer.evaluate()
    assert biased["val_counted_miss"] < original["val_counted_miss"]
    assert biased["val_kl"] > 0


def test_scales_round_trip_through_json(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    scales = measure_logit_scale(model, runtime, trainer.train_data, num_sequences=2)
    loaded = json.loads(json.dumps(scales))
    assert loaded == scales


def test_plot_groups_a_sweep_by_statistic(tmp_path):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "plot_runs.py"
    spec = importlib.util.spec_from_file_location("plot_runs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    sweep = tmp_path / "sweep.jsonl"
    rows = [
        {"stat": "gap", "lam": 1.0, "val_kl": 0.2, "val_counted_miss": 0.1},
        {"stat": "gap", "lam": 0.0, "val_kl": 0.0, "val_counted_miss": 0.2},
        {"stat": "range", "lam": 0.1, "val_kl": 0.1, "val_counted_miss": 0.15},
    ]
    sweep.write_text("\n".join(json.dumps(r) for r in rows))
    groups = dict(module.load_sweep(sweep))
    assert [r["lam"] for r in groups["fixed bias (gap)"]] == [0.0, 1.0]
    assert len(groups["fixed bias (range)"]) == 1
