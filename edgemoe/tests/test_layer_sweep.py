"""Fixed bias with per-layer lambdas (sweep_bias_layers.py) on the tiny model; runs on CPU or GPU."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from moe_offload.train.baseline import apply_bias, apply_layer_sweep, layer_lambdas, load_layer_sweep
from moe_offload.train.layer_sweep import evaluate_per_layer
from moe_offload.train.methods import add_layer_sweep_args, check_method_args, configure_gates, method_name
from test_train import make_trainer


pytestmark = pytest.mark.usefixtures("torch_kernels")


def rows(per_lambda: dict) -> list[dict]:
    return [{"lam": lam, "counted_miss_per_layer": rates} for lam, rates in per_lambda.items()]


def test_layer_lambdas_interpolates_clamps_and_flags():
    sweep = rows({
        0.0: [0.40, 0.04, 0.50, 0.30],
        1.0: [0.10, 0.03, 0.30, 0.31],  # layer 3 rises: noise, smoothed to a running minimum
        2.0: [0.025, 0.02, 0.20, 0.05],
    })
    lams, flagged = layer_lambdas(sweep, target=0.05)
    # layer 0: between 1 (0.10) and 2 (0.025), log-linear: 1 + log(0.10/0.05) / log(0.10/0.025) = 1.5
    assert lams[0] == pytest.approx(1.5)
    assert lams[1] == 0.0  # already below the target without a bias
    assert lams[2] == 2.0 and flagged == [2]  # cannot reach it: the largest lambda, flagged
    assert lams[3] == pytest.approx(2.0)  # smoothed rates 0.30, 0.30, 0.05 reach it at 2


def test_apply_bias_accepts_one_lambda_per_layer(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path)
    bias = [1.0 + i for i in range(len(runtime.gates))]
    lams = [0.5 * i for i in range(len(runtime.gates))]
    apply_bias(runtime, bias, lams)
    r = torch.ones(runtime.gates[0].num_experts, device=runtime.gates[0].w_residency.device)
    for gate, value, lam in zip(runtime.gates, bias, lams):
        torch.testing.assert_close(gate.bonus(r), lam * value * r)
    with pytest.raises(ValueError):
        apply_bias(runtime, bias, lams[:-1])


def test_per_layer_validation_matches_the_trainers(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path, eval_sequences=3)
    apply_bias(runtime, [1.0] * len(runtime.gates), 2.0)
    expected = trainer.evaluate()
    got = evaluate_per_layer(model, runtime, trainer.val_data, num_sequences=3)
    assert got["counted_miss"] == pytest.approx(expected["val_counted_miss"], rel=1e-5)
    assert got["kl"] == pytest.approx(expected["val_kl"], rel=1e-4, abs=1e-7)
    assert len(got["counted_miss_per_layer"]) == len(runtime.gates)


def write_sweep(directory: Path, capacity: int, per_lambda: dict, num_layers: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"config": {"capacity": capacity}, "args": {"stat": "gap"}}))
    (directory / "logit_scales.json").write_text(json.dumps({"gap": [2.0] * num_layers, "range": [20.0] * num_layers}))
    path = directory / "layer_sweep.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows(per_lambda)))
    return path


def test_layer_sweep_file_sets_the_gates_and_checks_capacity(tmp_path):
    trainer, model, runtime = make_trainer(tmp_path / "run")  # capacity 6, 4 layers
    path = write_sweep(tmp_path / "sweep", 6, {0.0: [0.4] * 4, 1.0: [0.1] * 4, 2.0: [0.025] * 4}, 4)
    info = apply_layer_sweep(runtime, load_layer_sweep(path), target=0.05)
    assert info["layer_lambdas"] == pytest.approx([1.5] * 4) and info["flagged_layers"] == []
    r = torch.ones(runtime.gates[0].num_experts, device=runtime.gates[0].w_residency.device)
    torch.testing.assert_close(runtime.gates[0].bonus(r), 1.5 * 2.0 * r)

    wrong = write_sweep(tmp_path / "other", 32, {0.0: [0.4] * 4, 1.0: [0.1] * 4}, 4)
    with pytest.raises(ValueError, match="capacity"):
        apply_layer_sweep(runtime, load_layer_sweep(wrong), target=0.05)


def method_args(**values):
    base = dict(checkpoint=None, beta=None, bias_file=None, bias_stat="gap", bias_lambda=None, layer_sweep=None,
                cmr_target=None)
    return SimpleNamespace(**{**base, **values})


def test_method_selection_and_arguments(tmp_path):
    from test_offload import tiny_model
    from moe_offload.patch import attach

    path = write_sweep(tmp_path / "sweep", 4, {0.0: [0.4] * 4, 1.0: [0.1] * 4}, 4)
    args = method_args(layer_sweep=str(path), cmr_target=0.2)
    assert method_name(args) == "bias_layers_cmr0.2"
    model = tiny_model()
    runtime = attach(model, capacity=4, mode="simulated", device="cpu")
    info = configure_gates(model, runtime, args)
    assert len(info["layer_lambdas"]) == 4 and runtime.gates is not None

    parser = argparse.ArgumentParser()
    for flag in ("--checkpoint", "--bias-file", "--bias-stat"):
        parser.add_argument(flag)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--bias-lambda", type=float)
    add_layer_sweep_args(parser)
    with pytest.raises(SystemExit):
        check_method_args(parser, parser.parse_args(["--layer-sweep", "x.jsonl"]))  # needs --cmr-target
    with pytest.raises(SystemExit):
        check_method_args(parser, parser.parse_args(["--layer-sweep", "x", "--cmr-target", "0.1", "--beta", "1"]))


def test_sweep_script_arguments():
    path = Path(__file__).parents[1] / "scripts" / "sweep_bias_layers.py"
    spec = importlib.util.spec_from_file_location("sweep_bias_layers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parse_args([])
    assert args.capacity == 64 and args.calibration_split == "train" and args.stat == "gap"
    assert args.lambdas[0] == 0 and args.targets == [0.02, 0.03, 0.05, 0.08, 0.12]
    assert module.parse_args(["--targets"]).targets == []
