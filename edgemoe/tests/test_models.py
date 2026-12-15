"""Other models than Qwen: DeepSeek-V2 routing in the cache-aware gate, model loading, per-model output folders."""

import json
from types import SimpleNamespace

import pytest
import torch

from moe_offload.cache.residency import ExpertResidency
from moe_offload.config import RUNS_ROOT, TrainConfig, results_dir, runs_dir
from moe_offload.gate import CacheAwareRouter, router_routing
from moe_offload.models import is_multimodal, model_tag
from moe_offload.patch import attach, attach_gate


def tiny_deepseek_config(**overrides):
    from transformers import DeepseekV2Config

    values = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, kv_lora_rank=8, q_lora_rank=None, qk_nope_head_dim=8,
        qk_rope_head_dim=8, v_head_dim=8, n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2,
        first_k_dense_replace=1, topk_method="greedy", n_group=1, topk_group=1, routed_scaling_factor=1.0,
        norm_topk_prob=False, max_position_embeddings=64,
    )
    values.update(overrides)
    return DeepseekV2Config(**values)


def tiny_deepseek(**overrides):
    from transformers import DeepseekV2ForCausalLM

    torch.manual_seed(0)
    model = DeepseekV2ForCausalLM(tiny_deepseek_config(**overrides)).eval()
    with torch.no_grad():
        for m in model.modules():
            if type(m).__name__ == "DeepseekV2TopkRouter":
                m.weight.normal_()
    return model


def deepseek_router(scaling=1.0):
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2TopkRouter

    router = DeepseekV2TopkRouter(tiny_deepseek_config(routed_scaling_factor=scaling))
    torch.manual_seed(0)
    with torch.no_grad():
        router.weight.normal_()
    return router


def linked(gate, num_experts=8):
    residency = ExpertResidency(1, num_experts, capacity=2)
    gate._edgemoe_runtime = SimpleNamespace(residency=residency, masks=None, record=None, teacher=False)
    gate._edgemoe_layer = 0
    return gate


@pytest.mark.parametrize("scaling", [1.0, 2.5])
def test_deepseek_router_is_reproduced(scaling):
    router = deepseek_router(scaling)
    gate = linked(CacheAwareRouter.from_router(router))
    assert (gate.renormalize, gate.routed_scaling, gate.logits_fp32) == (False, scaling, True)
    hidden = torch.randn(10, 32)
    logits, scores, indices = gate(hidden)
    ref_logits, ref_scores, ref_indices = router(hidden)
    torch.testing.assert_close(logits, ref_logits)
    # the reference's top-k is unsorted: compare per expert
    order, ref_order = indices.sort(-1), ref_indices.sort(-1)
    torch.testing.assert_close(order.values, ref_order.values)
    torch.testing.assert_close(scores.gather(-1, order.indices), ref_scores.gather(-1, ref_order.indices))
    assert not torch.allclose(scores.sum(-1), torch.ones(10))  # not renormalized


def test_unsupported_topk_method_raises():
    router = deepseek_router()
    router.topk_method = "group_limited_greedy"
    with pytest.raises(NotImplementedError):
        router_routing(router)


def test_qwen_router_keeps_renormalizing():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

    router = Qwen3_5MoeTopKRouter(SimpleNamespace(num_experts_per_tok=2, num_experts=8, hidden_size=32))
    assert router_routing(router) == {"renormalize": True, "routed_scaling": 1.0, "logits_fp32": False, "sorted_topk": True}


@pytest.mark.parametrize("mode", ["simulated", "offloaded"])
def test_untrained_gates_leave_deepseek_unchanged(mode):
    if mode == "offloaded" and not torch.cuda.is_available():
        pytest.skip("offloading needs a GPU")
    model = tiny_deepseek()
    input_ids = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        expected = model(input_ids).logits
    device = "cuda:0" if mode == "offloaded" else "cpu"
    runtime = attach(model, capacity=4, mode=mode, device=device if mode == "offloaded" else None)
    gates = attach_gate(model, runtime, gate_type="factored")
    assert len(gates) == 2  # the first layer is dense
    assert runtime.residency.num_experts == 8
    with torch.no_grad():
        got = model(input_ids.to(device)).logits.cpu()
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_model_tag_and_class(tmp_path):
    assert model_tag("/x/models_files/Qwen3.6-35B-A3B") == ""
    assert model_tag("/x/models_files/DeepSeek-V2-Lite-Chat/") == "deepseek_v2_lite_chat"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v2"}))
    assert not is_multimodal(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": {}}))
    assert is_multimodal(tmp_path)


def test_runs_go_to_the_models_folder():
    ds = "/x/models_files/DeepSeek-V2-Lite-Chat"
    root = RUNS_ROOT / "deepseek_v2_lite_chat"
    assert runs_dir("factored_lru") == str(RUNS_ROOT / "factored_lru")
    assert runs_dir("factored_lru", ds) == str(root / "factored_lru")
    # a default output folder follows the model; an explicit one is kept
    assert TrainConfig().output_dir == str(RUNS_ROOT / "factored_lru")
    assert TrainConfig(model=ds).output_dir == str(root / "factored_lru")
    assert TrainConfig(model=ds, output_dir="/elsewhere").output_dir == "/elsewhere"
    # non-training results go next to the model's training runs
    assert results_dir(str(RUNS_ROOT / "factored_lru"), "baselines") == str(RUNS_ROOT / "baselines")
    assert results_dir(str(root / "factored_lru"), "baselines") == str(root / "baselines")
    assert results_dir(str(root), "benchmarks") == str(root / "benchmarks")
    assert results_dir("/elsewhere", "baselines") == "/elsewhere"
