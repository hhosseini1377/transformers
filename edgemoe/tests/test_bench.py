"""Offloading benchmark (teacher-forced decoding) on the tiny Qwen3.5-MoE model; runs on CPU or GPU."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from moe_offload.patch import attach
from moe_offload.train.bench import forced_decode, run_benchmark, topk_kl
from moe_offload.train.methods import configure_gates
from test_offload import tiny_model
from test_train import DEVICE


pytestmark = pytest.mark.usefixtures("torch_kernels")


def make_records(num, seed):
    g = torch.Generator().manual_seed(seed)
    return [
        (torch.randint(1, 128, (6,), generator=g).tolist(), torch.randint(1, 128, (8,), generator=g).tolist())
        for _ in range(num)
    ]


def prepared(mode, capacity=4, **method):
    model = tiny_model()
    if mode == "simulated":
        model = model.to(DEVICE)
    runtime = attach(model, capacity=capacity, mode=mode, device=DEVICE)
    args = SimpleNamespace(checkpoint=None, beta=None, bias_file=None, bias_stat="gap", bias_lambda=None)
    vars(args).update(method)
    configure_gates(model, runtime, args)
    return model, runtime


def test_topk_kl():
    torch.manual_seed(0)
    teacher, student = torch.randn(5, 20), torch.randn(5, 20)
    exact = F.kl_div(F.log_softmax(student, -1), F.log_softmax(teacher, -1), log_target=True, reduction="none").sum(-1)
    full = F.log_softmax(teacher, -1).topk(20, -1)
    torch.testing.assert_close(topk_kl(student, full.values, full.indices), exact, rtol=1e-4, atol=1e-5)
    part = F.log_softmax(teacher, -1).topk(5, -1)
    assert (topk_kl(student, part.values, part.indices) <= exact + 1e-6).all()  # merging the tail can only lower it
    assert topk_kl(teacher, part.values, part.indices).abs().max() < 1e-5  # identical distributions


def test_forced_decoding_reproduces_the_answer_and_the_full_forward():
    model, runtime = prepared("simulated")
    prompt, answer = make_records(1, seed=0)[0]
    logits, times = forced_decode(model, prompt, answer, pad_id=0)
    assert logits.shape == (len(answer), 128) and len(times) == len(answer) + 1

    reference = tiny_model().to(DEVICE).eval()
    with torch.no_grad():
        full = reference(input_ids=torch.tensor([prompt + answer], device=DEVICE), use_cache=False).logits[0].float()
    torch.testing.assert_close(logits, full[len(prompt) - 1 : -1], rtol=0, atol=0.1)  # bf16, cached vs full pass


def test_offloaded_matches_simulated_and_the_teacher_round_trip():
    warmup, records = make_records(2, seed=1), make_records(4, seed=2)
    sim_model, sim_runtime = prepared("simulated")
    teacher_summary, _, teacher = run_benchmark(sim_model, sim_runtime, records, 0, warmup, save_teacher_top_k=16)
    assert len(teacher) == 4 and teacher[0]["topk_logp"].shape == (8, 16)

    model, runtime = prepared("offloaded")
    summary, per_sequence, _ = run_benchmark(model, runtime, records, 0, warmup, teacher=teacher)
    # same cache decisions; bf16 rounding (e.g. the prefill overflow through the scratch slots sums experts in a
    # different order) can flip a near-tied routing choice, so allow a sliver of difference
    expected = teacher_summary["cache"]["decode_miss_rate"]
    assert summary["cache"]["decode_miss_rate"] == pytest.approx(expected, abs=0.01)
    assert summary["cache"]["copies"] > 0 and summary["cache"]["gib_copied"] > 0
    assert summary["quality"]["kl_per_token"] < 1e-3
    assert summary["quality"]["perplexity_ratio"] == pytest.approx(1.0, abs=0.01)
    assert summary["quality"]["top1_agreement"] > 0.9
    assert len(per_sequence) == 4 and per_sequence[0]["answer_tokens"] == 8
    assert summary["latency"]["decode_tokens_per_s"] > 0 and summary["latency"]["ttft_ms_p50"] > 0


def test_a_strong_bonus_cuts_misses_and_costs_quality():
    warmup, records = make_records(2, seed=1), make_records(4, seed=2)
    model, runtime = prepared("simulated")
    original, _, teacher = run_benchmark(model, runtime, records, 0, warmup, save_teacher_top_k=16)

    model, runtime = prepared("simulated", beta=50.0)
    biased, _, _ = run_benchmark(model, runtime, records, 0, warmup, teacher=teacher)
    assert biased["cache"]["decode_miss_rate"] < original["cache"]["decode_miss_rate"]
    assert biased["quality"]["kl_per_token"] > 1e-6  # the tiny random model's output barely depends on its experts
    assert biased["quality"]["top1_agreement"] <= 1.0


def test_teacher_must_match_the_records():
    model, runtime = prepared("simulated")
    records = make_records(3, seed=2)
    _, _, teacher = run_benchmark(model, runtime, records, 0, [], save_teacher_top_k=8)
    with pytest.raises(ValueError):
        run_benchmark(model, runtime, records[:2], 0, [], teacher=teacher)
    longer = [(p, a + [5]) for p, a in records]
    with pytest.raises(ValueError):
        run_benchmark(model, runtime, longer, 0, [], teacher=teacher)


def _script():
    path = Path(__file__).parents[1] / "scripts" / "bench_offload.py"
    spec = importlib.util.spec_from_file_location("bench_offload", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_arguments():
    script = _script()
    args = script.parse_args(["--checkpoint", "gates.pt", "--capacity", "32"])
    assert args.mode == "offloaded" and args.capacity == 32
    with pytest.raises(SystemExit):
        script.parse_args(["--checkpoint", "gates.pt", "--save-teacher"])
    with pytest.raises(SystemExit):
        script.parse_args(["--bias-lambda", "0.5"])
    with pytest.raises(SystemExit):
        script.parse_args(["--beta", "1", "--checkpoint", "gates.pt"])
