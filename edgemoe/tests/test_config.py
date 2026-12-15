import json

import pytest
import torch

from moe_offload.config import CONFIG_DIR, RunConfig, TrainConfig, check_load_settings, config_path, load_config
from moe_offload.run import print_result, run_generation, save_run


def write(tmp_path, text):
    path = tmp_path / "exp.yaml"
    path.write_text(text)
    return path


def test_shared_config_loads_and_lists_every_setting():
    import yaml

    cfg = load_config("compare")
    listed = yaml.safe_load(config_path("compare").read_text())
    assert set(listed) == set(RunConfig().to_dict()), "compare.yaml should list every setting"
    assert cfg.to_dict() == {**RunConfig().to_dict(), **listed}


def test_name_resolves_to_config_dir():
    assert config_path("compare") == CONFIG_DIR / "compare.yaml"


def test_file_and_overrides_take_precedence(tmp_path):
    cfg = load_config(write(tmp_path, "new_tokens: 32\ncapacity: 16\n"), capacity=8)
    assert cfg.new_tokens == 32 and cfg.capacity == 8
    assert cfg.prompt == RunConfig().prompt


def test_unknown_key_raises(tmp_path):
    with pytest.raises(ValueError, match="capcity"):
        load_config(write(tmp_path, "capcity: 32\n"))


@pytest.mark.parametrize("text", ["capacity: '64'\n", "gate: 1\n", "new_tokens: true\n"])
def test_wrong_type_raises(tmp_path, text):
    with pytest.raises(TypeError):
        load_config(write(tmp_path, text))


def test_config_is_immutable():
    with pytest.raises(AttributeError):
        load_config("compare").capacity = 1


def test_check_load_settings(tmp_path):
    loaded = load_config(write(tmp_path, "capacity: 64\n"))
    check_load_settings(loaded, load_config(write(tmp_path, "capacity: 64\nprompt: hi\n")))
    with pytest.raises(RuntimeError, match="capacity"):
        check_load_settings(loaded, load_config(write(tmp_path, "capacity: 32\n")))


class FakeProcessor:
    def __init__(self):
        self.seen = None

    def apply_chat_template(self, messages, **kwargs):
        self.seen = (messages, kwargs)

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=torch.tensor([[1, 2, 3]]))

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids.tolist()))


class FakeModel:
    device = "cpu"

    def generate(self, input_ids, max_new_tokens, do_sample):
        self.kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
        return torch.cat([input_ids, torch.arange(max_new_tokens)[None] + 10], dim=1)


class FakeRuntime:
    resets = 0

    def reset(self):
        self.resets += 1

    def stats(self):
        phase = {"miss_rate": 0.5, "misses": 2, "bypasses": 0}
        return {"prefill": phase, "decode": phase, "store": {"bytes_copied": 2**30}}


def test_run_generation_uses_config_and_saves(tmp_path, capsys):
    cfg = load_config(
        write(tmp_path, "prompt: hello\nnew_tokens: 4\nenable_thinking: true\n"), output_dir=str(tmp_path / "runs")
    )
    processor, model, runtime = FakeProcessor(), FakeModel(), FakeRuntime()
    result = run_generation(model, processor, cfg, runtime)

    messages, kwargs = processor.seen
    assert messages[0]["content"][0]["text"] == "hello" and kwargs["enable_thinking"] is True
    assert model.kwargs == {"max_new_tokens": 4, "do_sample": False}
    assert runtime.resets == 1
    assert result["text"] == "10 11 12 13" and result["new_tokens"] == 4 and result["prompt_tokens"] == 3
    assert result["cache"]["decode"]["misses"] == 2

    print_result(result)
    assert "decode: miss rate 0.500" in capsys.readouterr().out

    run_dir = save_run(cfg, result, tag="offload")
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["tag"] == "offload" and saved["config"] == cfg.to_dict() and "commit" in saved["git"]
    assert json.loads((run_dir / "result.json").read_text())["text"] == result["text"]


def _eval_gate_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "eval_gate.py"
    spec = importlib.util.spec_from_file_location("eval_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _eval_args(**overrides):
    from types import SimpleNamespace

    values = dict(
        checkpoint=None, beta=None, bias_file=None, bias_stat="gap", bias_lambda=None, capacities="32,64",
        num_sequences=10, new_tokens=20, perplexity_sequences=None, split="val", device_map="cuda:0",
    )
    return SimpleNamespace(**{**values, **overrides})


def test_eval_config_records_the_gates_of_the_checkpoint_not_the_config_file(tmp_path):
    module = _eval_gate_script()
    train_cfg = TrainConfig(gate_type="linear", capacity=64, lam=0.1, output_dir=str(tmp_path))
    options = dict(gate_type="factored", bonus="diag", bonus_rank=0, scale_features=["gap"], scale_hidden=False)
    cfg = module.eval_config(train_cfg, _eval_args(checkpoint="gates.pt"), options)
    assert cfg.method == "trained" and cfg.checkpoint == "gates.pt"
    assert cfg.gate["gate_type"] == "factored" and cfg.gate["scale_features"] == ["gap"]
    assert cfg.capacities == [32, 64]
    assert cfg.perplexity_sequences == 10  # defaults to --num-sequences

    run_dir = save_run(cfg, {"by_capacity": {}}, tag="eval_test")
    saved = json.loads((run_dir / "config.json").read_text())["config"]
    assert saved["gate"]["gate_type"] == "factored"
    # settings that only matter for training aren't recorded as if they applied here
    assert not {"gate_type", "capacity", "lam", "lr", "miss_loss"} & set(saved)


@pytest.mark.parametrize(
    "overrides, method, gate_type",
    [
        ({}, "original", "linear"),
        ({"beta": 2.0}, "beta2.0", "linear"),
        ({"bias_file": "scales.json", "bias_lambda": 0.5}, "bias_gap_lam0.5", "linear"),
    ],
)
def test_eval_config_for_baselines(overrides, method, gate_type):
    module = _eval_gate_script()
    cfg = module.eval_config(TrainConfig(), _eval_args(**overrides), {"gate_type": "linear"})
    assert cfg.method == method and cfg.gate["gate_type"] == gate_type
    assert (cfg.bias_stat == "gap") == ("bias_file" in overrides)
