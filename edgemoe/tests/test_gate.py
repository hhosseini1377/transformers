import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from moe_offload.cache.residency import ExpertResidency
from moe_offload.gate import NO_DIAG_BONUSES, CacheAwareRouter
from moe_offload.patch import attach, attach_gate, load_offloaded


HIDDEN, NUM_EXPERTS, TOP_K = 32, 8, 2


def base_router():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

    config = SimpleNamespace(num_experts_per_tok=TOP_K, num_experts=NUM_EXPERTS, hidden_size=HIDDEN)
    router = Qwen3_5MoeTopKRouter(config)
    torch.manual_seed(0)
    with torch.no_grad():
        router.weight.normal_()
    return router


def linked_gate(router, resident_experts):
    residency = ExpertResidency(1, NUM_EXPERTS, capacity=len(resident_experts))
    residency.resident[0, resident_experts] = True
    gate = CacheAwareRouter.from_router(router)
    gate._edgemoe_runtime, gate._edgemoe_layer = SimpleNamespace(residency=residency, masks=None, record=None, teacher=False), 0
    return gate


def test_from_router_routes_like_the_base_router():
    router = base_router()
    gate = linked_gate(router, [0, 3])
    hidden = torch.randn(10, HIDDEN)
    for got, expected in zip(gate(hidden), router(hidden)):
        torch.testing.assert_close(got, expected)


def test_logits_are_a_linear_map_of_hidden_and_residency():
    gate = linked_gate(base_router(), [1, 5])
    with torch.no_grad():
        gate.w_residency.normal_()
    weight = torch.cat([gate.w_hidden, gate.w_residency], dim=1)
    hidden = torch.randn(10, HIDDEN)
    resident = gate._edgemoe_runtime.residency.resident[0].float()
    expected = F.linear(torch.cat([hidden, resident.expand(10, -1)], dim=-1), weight)
    torch.testing.assert_close(gate(hidden)[0], expected)

    # an explicit per-token residency overrides the runtime's
    masks = torch.rand(10, NUM_EXPERTS) < 0.5
    expected = F.linear(torch.cat([hidden, masks.float()], dim=-1), weight)
    torch.testing.assert_close(gate(hidden, residency=masks)[0], expected)


def test_residency_weights_steer_routing_to_resident_experts():
    gate = linked_gate(base_router(), [2, 6])
    gate.set_constant_bonus(100.0)
    _, scores, indices = gate(torch.randn(10, HIDDEN))
    assert (indices.sort(dim=-1).values == torch.tensor([2, 6])).all()
    torch.testing.assert_close(scores.sum(-1), torch.ones(10))


def test_gradients_reach_the_residency_columns():
    gate = linked_gate(base_router(), [0, 1])
    gate(torch.randn(4, HIDDEN))[0].sum().backward()
    assert gate.w_residency.grad.abs().sum() > 0
    assert gate.w_hidden.grad is None  # frozen: the original router's weights


def test_parameters_and_dtypes():
    gate = CacheAwareRouter.from_router(base_router().to(torch.bfloat16))
    assert gate.w_hidden.dtype == torch.bfloat16 and not gate.w_hidden.requires_grad
    assert gate.w_residency.dtype == torch.float32 and gate.w_residency.requires_grad
    assert not gate.w_residency.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_untrained_gate_keeps_generation_unchanged():
    from test_offload import generate, tiny_model

    cpu_model = tiny_model()
    prompt = torch.randint(0, 128, (1, 12), device="cuda")
    ref_seq, ref_logits = generate(copy.deepcopy(cpu_model).cuda(), prompt)

    model = copy.deepcopy(cpu_model).cuda()
    runtime = attach(model, capacity=6, mode="simulated")
    gates = attach_gate(model, runtime)
    assert len(gates) == len(runtime.experts)
    assert all(g._edgemoe_layer == layer for layer, g in enumerate(gates))
    seq, logits = generate(model, prompt)
    assert torch.equal(seq, ref_seq)
    torch.testing.assert_close(logits, ref_logits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("gate", [False, True])
def test_load_offloaded_gate_option(tmp_path, gate):
    from test_offload import generate, tiny_model
    from transformers import Qwen3_5MoeForCausalLM

    cpu_model = tiny_model()
    cpu_model.save_pretrained(tmp_path)
    prompt = torch.randint(0, 128, (1, 12), device="cuda")
    ref_seq, ref_logits = generate(copy.deepcopy(cpu_model).cuda(), prompt)

    model, runtime = load_offloaded(tmp_path, capacity=6, model_cls=Qwen3_5MoeForCausalLM, gate=gate)
    routers = [layer.mlp.gate for layer in model.model.layers]
    if gate:
        assert runtime.gates == routers and all(isinstance(r, CacheAwareRouter) for r in routers)
        assert all(r.w_hidden.is_cuda for r in routers)
    else:
        assert runtime.gates is None and not any(isinstance(r, CacheAwareRouter) for r in routers)
    # untrained gates route like the originals. The tiny random model has very flat logits, so bf16 rounding in the
    # offloaded experts can break an exact tie the other way; the sequences then differ from that token on.
    seq, logits = generate(model, prompt)
    assert_same_up_to_ties(seq, logits, ref_seq, ref_logits, prompt_len=prompt.shape[1])


def assert_same_up_to_ties(seq, logits, ref_seq, ref_logits, prompt_len, margin=0.01):
    """Logits agree up to the first differing token, and a differing token only replaces a near-tied choice."""
    new, ref_new = seq[0, prompt_len:], ref_seq[0, prompt_len:]
    different = (new != ref_new).nonzero()
    first = different[0, 0].item() if len(different) else len(new)
    torch.testing.assert_close(logits[:first], ref_logits[:first], rtol=0, atol=0.05)
    if first < len(new):
        top2 = ref_logits[first, 0].float().topk(2).values
        assert (top2[0] - top2[1]).item() < margin, f"token {first} differs without a near-tie"


# --- token-scaled gate -------------------------------------------------------------------------------------------


def scaled_gate(resident_experts):
    gate = CacheAwareRouter.from_router(base_router(), gate_type="token_scaled")
    residency = ExpertResidency(1, NUM_EXPERTS, capacity=len(resident_experts))
    residency.resident[0, resident_experts] = True
    gate._edgemoe_runtime = SimpleNamespace(residency=residency, masks=None, record=None, teacher=False)
    gate._edgemoe_layer = 0
    return gate


def test_token_scaled_starts_as_the_linear_gate():
    router = base_router()
    hidden = torch.randn(10, HIDDEN)
    linear, scaled = linked_gate(router, [0, 3]), scaled_gate([0, 3])
    # untrained: exactly the original router
    for got, expected in zip(scaled(hidden), router(hidden)):
        torch.testing.assert_close(got, expected)
    # with the same residency weights, the initial scale of 1 gives the linear gate's logits
    with torch.no_grad():
        linear.w_residency.normal_()
        scaled.w_residency.copy_(linear.w_residency)
    torch.testing.assert_close(scaled.token_scale(hidden, F.linear(hidden, scaled.w_hidden)), torch.ones(10, 1))
    torch.testing.assert_close(scaled(hidden)[0], linear(hidden)[0])


def test_token_scaled_logits_formula():
    gate = scaled_gate([1, 5])
    with torch.no_grad():
        gate.w_residency.normal_()
        gate.scale_hidden.normal_(std=0.3)
        gate.scale_gap.fill_(-0.5)
    hidden = torch.randn(10, HIDDEN)
    hidden_logits = F.linear(hidden, gate.w_hidden)
    top = hidden_logits.topk(TOP_K + 1, dim=-1).values
    gap = top[:, -2] - top[:, -1]
    scale = F.softplus(hidden @ gate.scale_hidden + gate.scale_gap * gap + gate.scale_bias)[:, None]
    resident = gate._edgemoe_runtime.residency.resident[0].float()
    expected = hidden_logits + scale * F.linear(resident, gate.w_residency)
    torch.testing.assert_close(gate(hidden)[0], expected)
    assert scale.std() > 0  # the bonus differs from token to token


def test_token_scaled_gradients_and_parameters():
    gate = scaled_gate([0, 1])
    assert len(gate.residency_parameters()) == 4 and not gate.w_hidden.requires_grad
    with torch.no_grad():
        gate.w_residency.normal_()  # at zero residency weights the scale has no effect, hence no gradient
    gate(torch.randn(4, HIDDEN))[0].sum().backward()
    for p in gate.residency_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_unknown_gate_type_raises():
    with pytest.raises(ValueError):
        CacheAwareRouter.from_router(base_router(), gate_type="bilinear")


# --- factored gate -----------------------------------------------------------------------------------------------


def factored_gate(resident_experts, **options):
    gate = CacheAwareRouter.from_router(base_router(), gate_type="factored", **options)
    residency = ExpertResidency(1, NUM_EXPERTS, capacity=len(resident_experts))
    residency.resident[0, resident_experts] = True
    gate._edgemoe_runtime = SimpleNamespace(residency=residency, masks=None, record=None, teacher=False)
    gate._edgemoe_layer = 0
    return gate


ALL_DEFAULT_FEATURES = ["margin_to_cached", "weakest_weight", "misses_in_topk", "topm_entropy"]


@pytest.mark.parametrize("bonus", ["full", "diag", "diag_lowrank", "stand_in", "stand_in_no_d", "stand_in_no_gained",
                                   "stand_in_no_lost", "stand_in_only_gained", "stand_in_only_lost"])
@pytest.mark.parametrize("features", [[], ["gap"], ALL_DEFAULT_FEATURES])
def test_factored_starts_as_the_original_router(bonus, features):
    router = base_router()
    gate = factored_gate([0, 3, 5], bonus=bonus, scale_features=features)
    hidden = torch.randn(10, HIDDEN)
    for got, expected in zip(gate(hidden), router(hidden)):
        torch.testing.assert_close(got, expected)


def test_factored_bonus_formulas():
    r = torch.tensor([1.0, 0, 1, 0, 0, 1, 0, 0])
    diag = factored_gate([0], bonus="diag", scale_features=[])
    lowrank = factored_gate([0], bonus="diag_lowrank", bonus_rank=3, scale_features=[])
    with torch.no_grad():
        for g in (diag, lowrank):
            g.bonus_diag.normal_()
        lowrank.bonus_u.normal_()
    torch.testing.assert_close(diag.bonus(r), r * diag.bonus_diag)
    expected = r * lowrank.bonus_diag + (r @ lowrank.bonus_v) @ lowrank.bonus_u.T
    torch.testing.assert_close(lowrank.bonus(r), expected)
    assert lowrank.bonus_v.shape == (NUM_EXPERTS, 3)


def test_stand_in_moves_score_from_missing_to_cached_candidates(monkeypatch):
    import moe_offload.gate as gate_module

    monkeypatch.setattr(gate_module, "CANDIDATE_TOP_M", 4)
    gate = factored_gate([0], bonus="stand_in", bonus_rank=3, scale_features=[])
    with torch.no_grad():
        gate.bonus_diag.normal_()
        gate.bonus_u.normal_()
        gate.bonus_v.normal_()
    logits = torch.stack([torch.randperm(NUM_EXPERTS).float() * 0.3 for _ in range(5)])
    r = (torch.rand(5, NUM_EXPERTS) > 0.5).float()
    got = gate.bonus(r, logits) - r * gate.bonus_diag
    s = (gate.bonus_u @ gate.bonus_v.T).clamp(min=0)  # s[j, i]: j stands in for i
    expected = torch.zeros(5, NUM_EXPERTS)
    for t in range(5):
        candidates = logits[t].topk(4).indices.tolist()
        for i in candidates:
            for j in candidates:
                if not r[t, i] and r[t, j]:
                    moved = torch.exp(logits[t, i] - logits[t].max()) * s[j, i]
                    expected[t, j] += moved
                    expected[t, i] -= moved
        outside = [e for e in range(NUM_EXPERTS) if e not in candidates]
        assert (got[t, outside] == 0).all()
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(got.sum(-1), torch.zeros(5), atol=1e-5, rtol=0)
    with pytest.raises(ValueError, match="logits"):
        gate.bonus(r)


def test_stand_in_ablations_leave_out_one_part():
    logits = torch.randn(5, NUM_EXPERTS)
    r = (torch.rand(5, NUM_EXPERTS) > 0.5).float()
    gates = {b: factored_gate([0], bonus=b, bonus_rank=3, scale_features=[])
             for b in ("stand_in", *NO_DIAG_BONUSES, "stand_in_no_gained", "stand_in_no_lost")}
    full = gates["stand_in"]
    with torch.no_grad():
        full.bonus_diag.normal_()
        full.bonus_u.normal_()
        full.bonus_v.normal_()
        for name, gate in gates.items():
            gate.bonus_u.copy_(full.bonus_u)
            gate.bonus_v.copy_(full.bonus_v)
            if name not in NO_DIAG_BONUSES:
                gate.bonus_diag.copy_(full.bonus_diag)
    own = r * full.bonus_diag
    shift = full.bonus(r, logits) - own  # cached experts gain, uncached ones lose
    assert (shift > 0).any() and (shift < 0).any()
    torch.testing.assert_close(gates["stand_in_no_d"].bonus(r, logits), shift)
    torch.testing.assert_close(gates["stand_in_no_gained"].bonus(r, logits), own + shift.clamp(max=0))
    torch.testing.assert_close(gates["stand_in_no_lost"].bonus(r, logits), own + shift.clamp(min=0))
    torch.testing.assert_close(gates["stand_in_only_gained"].bonus(r, logits), shift.clamp(min=0))
    torch.testing.assert_close(gates["stand_in_only_lost"].bonus(r, logits), shift.clamp(max=0))
    for name in NO_DIAG_BONUSES:
        names = [n for n, _ in gates[name].named_parameters()]
        assert "bonus_diag" not in names and "bonus_u" in names  # d is fixed at 0, not trained


def test_stand_in_trains_from_its_zero_start():
    gate = factored_gate([0, 1, 4], bonus="stand_in")
    hidden = torch.randn(16, HIDDEN)
    optimizer = torch.optim.AdamW(gate.residency_parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad()
        logits = gate(hidden)[0]
        F.softmax(logits, -1)[:, [2, 3, 5, 6, 7]].sum().backward()  # push probability onto the cached experts
        optimizer.step()
    assert all(p.grad.abs().sum() > 0 for p in (gate.bonus_u, gate.bonus_v, gate.bonus_diag))
    assert (gate.bonus_u @ gate.bonus_v.T).max() > 0


def test_feature_values_on_a_hand_made_example():
    # top-2 router over 8 experts; logits sorted for readability: experts 0..7 have logits 7..0
    gate = factored_gate([0], scale_features=ALL_DEFAULT_FEATURES + ["gap"])
    logits = torch.tensor([[7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]])
    resident = torch.tensor([True, False, False, True, False, True, False, False])  # cached: 0, 3, 5
    margin, weakest, misses, entropy, gap = gate.features(logits, resident)[0].tolist()
    assert margin == pytest.approx(6.0 - 4.0)  # k-th logit (expert 1) minus best cached outside the top-2 (expert 3)
    assert weakest == pytest.approx(torch.softmax(torch.tensor([7.0, 6.0]), 0)[1].item())
    assert misses == pytest.approx(0.5)  # top-2 = {0, 1}, expert 1 not cached
    p = torch.softmax(logits[0], 0)  # only 8 experts (< FEATURE_TOP_M): the whole distribution, normalized by log 8
    assert entropy == pytest.approx((-(p * p.log()).sum() / torch.log(torch.tensor(8.0))).item(), rel=1e-5)
    assert gap == pytest.approx(1.0)

    # no cached expert outside the top-k: the margin is capped
    only_top = torch.tensor([True, True] + [False] * 6)
    assert gate.features(logits, only_top)[0, 0].item() == 20.0


def test_factored_scale_uses_standardized_features():
    gate = factored_gate([0, 3], scale_features=["gap", "weakest_weight"])
    with torch.no_grad():
        gate.bonus_diag.normal_()
        gate.scale_weights.copy_(torch.tensor([0.5, -1.0]))
    gate.set_feature_stats(torch.tensor([1.0, 0.2]), torch.tensor([2.0, 0.1]))
    hidden = torch.randn(10, HIDDEN)
    hidden_logits = F.linear(hidden, gate.w_hidden)
    resident = gate._edgemoe_runtime.residency.resident[0]
    raw = gate.features(hidden_logits, resident)
    standardized = (raw - torch.tensor([1.0, 0.2])) / torch.tensor([2.0, 0.1])
    scale = F.softplus(standardized @ gate.scale_weights + gate.scale_bias)
    expected = hidden_logits + scale[:, None] * gate.bonus(resident.float())
    torch.testing.assert_close(gate(hidden)[0], expected)


def test_factored_gradients_reach_all_trainable_parameters():
    gate = factored_gate([0, 1, 4], bonus="diag_lowrank", scale_hidden=True)
    with torch.no_grad():
        gate.bonus_diag.normal_()
        gate.bonus_u.normal_()
    gate(torch.randn(6, HIDDEN))[0].sum().backward()
    names = [n for n, p in gate.named_parameters() if p.requires_grad]
    assert set(names) == {"bonus_diag", "bonus_u", "bonus_v", "scale_weights", "scale_bias", "scale_hidden"}
    for name, p in gate.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_constant_bonus_for_factored_gates():
    gate = factored_gate([2, 6], bonus="diag_lowrank", scale_features=[])
    gate.set_constant_bonus(100.0)
    _, _, indices = gate(torch.randn(10, HIDDEN))
    assert (indices.sort(dim=-1).values == torch.tensor([2, 6])).all()


def test_invalid_factored_options():
    with pytest.raises(ValueError, match="bonus"):
        factored_gate([0], bonus="dense")
    with pytest.raises(ValueError, match="features"):
        factored_gate([0], scale_features=["entropy_of_everything"])


def test_top_m_expected_miss():
    from moe_offload.train.losses import expected_miss

    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    masks = torch.tensor([[[True, False, True, False]]])  # cached: 0, 2
    record = {0: {"logits": logits}}
    positions = torch.tensor([True])
    p_all = torch.softmax(logits[0], 0)
    assert expected_miss(record, masks, positions).item() == pytest.approx((p_all[1] + p_all[3]).item())
    p_top = torch.softmax(logits[0, :2], 0)  # top-2: experts 0 and 1
    assert expected_miss(record, masks, positions, top_m=2).item() == pytest.approx(p_top[1].item())
