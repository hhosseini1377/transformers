"""End-to-end checks of simulated and offloaded modes on a tiny Qwen3.5-MoE model (needs a GPU)."""

import copy

import pytest
import torch

from moe_offload.patch import attach, detach


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

NUM_EXPERTS, TOP_K = 16, 4


def tiny_model():
    from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=TOP_K,
        layer_types=["linear_attention", "full_attention"] * 2,
    )
    torch.manual_seed(0)
    model = Qwen3_5MoeForCausalLM(config).eval().to(torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("mlp.gate.weight"):
                p.normal_(std=1.0)  # spread routing over many experts
    return model


@pytest.fixture(scope="module")
def cpu_model():
    return tiny_model()


@pytest.fixture
def prompt():
    torch.manual_seed(1)
    return torch.randint(0, 128, (1, 12), device="cuda")


def generate(model, prompt, new_tokens=16):
    out = model.generate(
        prompt,
        max_new_tokens=new_tokens,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=None,
        return_dict_in_generate=True,
        output_logits=True,
    )
    return out.sequences, torch.stack(out.logits)


def baseline(cpu_model, prompt):
    model = copy.deepcopy(cpu_model).cuda()
    return generate(model, prompt)


def test_simulated_is_bit_identical(cpu_model, prompt):
    ref_seq, ref_logits = baseline(cpu_model, prompt)
    model = copy.deepcopy(cpu_model).cuda()
    runtime = attach(model, capacity=6, mode="simulated")
    seq, logits = generate(model, prompt)
    assert torch.equal(seq, ref_seq)
    assert torch.equal(logits, ref_logits)
    stats = runtime.stats()
    assert stats["decode"]["misses"] > 0 and stats["decode"]["hits"] > 0
    detach(model, runtime)
    assert torch.equal(generate(model, prompt)[1], ref_logits)


@pytest.mark.parametrize("capacity", [2, 6, NUM_EXPERTS])
def test_offloaded_matches_baseline_and_simulated(cpu_model, prompt, capacity):
    ref_seq, ref_logits = baseline(cpu_model, prompt)

    sim_model = copy.deepcopy(cpu_model).cuda()
    sim = attach(sim_model, capacity=capacity, mode="simulated")
    generate(sim_model, prompt)

    model = copy.deepcopy(cpu_model)
    runtime = attach(model, capacity=capacity, mode="offloaded", scratch_slots=3)
    seq, logits = generate(model, prompt)

    assert torch.equal(seq, ref_seq)
    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0.05)
    stats = runtime.stats()
    assert {k: stats[k] for k in ("prefill", "decode")} == {k: sim.stats()[k] for k in ("prefill", "decode")}
    runtime.store.check_consistency()
    # every miss that was admitted was copied exactly once
    total_misses = stats["prefill"]["misses"] + stats["decode"]["misses"]
    bypasses = stats["prefill"]["bypasses"] + stats["decode"]["bypasses"]
    assert stats["store"]["copies"] == total_misses - bypasses
    assert stats["store"]["scratch_copies"] == bypasses


def test_offloaded_holds_only_slots_on_gpu(cpu_model):
    model = copy.deepcopy(cpu_model)
    runtime = attach(model, capacity=3, mode="offloaded")
    for m, slots in zip(runtime.experts, runtime.store.layers):
        assert m.gate_up_proj.shape[0] == 3 and m.gate_up_proj.is_cuda
        assert slots.cpu_gate_up.shape[0] == NUM_EXPERTS and slots.cpu_gate_up.is_pinned()


def test_prefill_overflow_streams_through_scratch(cpu_model, prompt):
    ref_logits = baseline(cpu_model, prompt)[1]
    model = copy.deepcopy(cpu_model)
    runtime = attach(model, capacity=2, mode="offloaded", scratch_slots=3)
    logits = generate(model, prompt)[1]
    assert runtime.stats()["prefill"]["bypasses"] > 0
    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0.05)


def test_warm_start_with_full_cache_has_no_misses(cpu_model, prompt):
    model = copy.deepcopy(cpu_model)
    initial = torch.ones(4, NUM_EXPERTS, dtype=torch.bool)
    runtime = attach(model, capacity=NUM_EXPERTS, mode="offloaded", initial=initial)
    generate(model, prompt)
    stats = runtime.stats()
    assert stats["prefill"]["misses"] == stats["decode"]["misses"] == 0
    assert stats["store"]["copies"] == 0
