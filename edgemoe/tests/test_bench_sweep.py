"""bench_factored_sweep.py: finding the trained factored gates, and benchmarking them on one loaded offloaded model."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from moe_offload.patch import attach, attach_gate
from moe_offload.train.trainer import gate_state
from test_bench import make_records
from test_offload import tiny_model
from test_train import DEVICE


sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import bench_factored_sweep as sweep  # noqa: E402


pytestmark = pytest.mark.usefixtures("torch_kernels")


def fake_run(runs_dir, name, *, lam, capacity=4, gate_type="factored", steps=10, last_step=10, gates=None):
    run = runs_dir / name
    (run / "checkpoints").mkdir(parents=True)
    config = {"lam": lam, "capacity": capacity, "gate_type": gate_type, "steps": steps}
    (run / "config.json").write_text(json.dumps({"config": config}))
    (run / "metrics.jsonl").write_text(json.dumps({"step": last_step // 2}) + "\n" + json.dumps({"step": last_step}) + "\n")
    torch.save({"gates": gates or []}, run / "checkpoints" / "latest.pt")
    return run


def test_find_factored_runs(tmp_path):
    fake_run(tmp_path, "20260101-000000_train_lam0.5_cap4", lam=0.5)
    newest = fake_run(tmp_path, "20260102-000000_train_lam0.5_cap4", lam=0.5)
    first = fake_run(tmp_path, "20260101-000000_train_lam0.1_cap4", lam=0.1)
    fake_run(tmp_path, "20260101-000000_train_lam1.0_cap4", lam=1.0, last_step=5)  # unfinished
    fake_run(tmp_path, "20260101-000000_train_lam2.0_cap4", lam=2.0, gate_type="linear")
    fake_run(tmp_path, "20260101-000000_train_lam3.0_cap8", lam=3.0, capacity=8)
    assert sweep.find_factored_runs(tmp_path, 4) == [(0.1, first), (0.5, newest)]
    assert sweep.find_factored_runs(tmp_path, 4, lambdas=[0.5]) == [(0.5, newest)]
    assert [lam for lam, _ in sweep.find_factored_runs(tmp_path, 8)] == [3.0]
    assert sweep.find_factored_runs(tmp_path, 16) == []


def trained_gates(seed, **gate_options):
    """A factored-gate checkpoint for the tiny model, with random (but fixed) trained parameters."""
    model = tiny_model()
    runtime = attach(model, capacity=4, mode="simulated", device="cpu")
    attach_gate(model, runtime, gate_type="factored", **gate_options)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for gate in runtime.gates:
            for name, p in gate.named_parameters():
                if name != "w_hidden":
                    p.copy_(torch.randn(p.shape, generator=g) * 2)
    return gate_state(runtime)


def test_sweep_reuses_the_model_and_reloads_for_another_gate_config(tmp_path, monkeypatch):
    runs_dir, out_dir = tmp_path / "runs", tmp_path / "out"
    fake_run(runs_dir, "1_train_lam0.1_cap4", lam=0.1, gates=trained_gates(0))
    fake_run(runs_dir, "1_train_lam0.5_cap4", lam=0.5, gates=trained_gates(1))
    fake_run(runs_dir, "1_train_lam1.0_cap4", lam=1.0, gates=trained_gates(2, bonus="diag"))

    cfg = SimpleNamespace(model="tiny", dataset="fake", policy="lru", max_prompt_tokens=6, max_answer_tokens=8,
                          output_dir=str(out_dir))
    monkeypatch.setattr(sweep, "load_train_config", lambda name: cfg)  # (no --output-dir: a plain namespace)
    monkeypatch.setattr(sweep.bench, "load_records", lambda cfg, args: (make_records(1, 1), make_records(3, 2)))
    loads = []

    def load_model(cfg, args):
        loads.append(args.tag)
        model = tiny_model()
        return model, attach(model, capacity=4, mode="offloaded", device=DEVICE, scratch_slots=args.scratch_slots)

    monkeypatch.setattr(sweep.bench, "load_model", load_model)

    out = sweep.main(["--capacity", "4", "--runs-dir", str(runs_dir), "--num-sequences", "3", "--warmup", "1",
                      "--new-tokens", "8", "--device", DEVICE])
    assert loads == ["original_cap4", "factored_lam1.0_cap4"]  # one reload, for the differently configured gate

    summary = json.loads((out / "summary.json").read_text())
    rows = summary["runs"]
    assert [(r["method"], r["lam"]) for r in rows] == [("original", None), ("factored", 0.1), ("factored", 0.5),
                                                       ("factored", 1.0)]
    assert Path(summary["teacher"]).exists() and summary["teacher"].startswith(rows[0]["run_dir"])
    assert rows[0]["kl_per_token"] is None and all(r["kl_per_token"] > 0 for r in rows[1:])
    # each lambda really ran with its own gates
    assert len({r["kl_per_token"] for r in rows[1:]}) == 3
    for r in rows[1:]:
        result = json.loads((Path(r["run_dir"]) / "result.json").read_text())
        assert result["args"]["checkpoint"].endswith(f"lam{r['lam']}_cap4/checkpoints/latest.pt")
        assert (Path(r["run_dir"]) / "per_sequence.jsonl").exists()
