"""The exact evaluator against the live simulated cache with the real gates, one method and one token at a time."""

import copy

import pytest
import torch
from test_models import tiny_deepseek

from moe_offload.gate import NO_DIAG_BONUSES, CacheAwareRouter
from moe_offload.patch import attach, attach_gate
from moe_offload.train.cecar import CecarScorer, save_cecar
from moe_offload.train.eviction import EvictionScorer, save_scorer
from moe_offload.train.exact_eval import ExactEvaluator
from moe_offload.train.losses import kl_per_position
from moe_offload.train.trainer import gate_state


CAPACITY = 4


def loud(model):
    """Scale up the experts and the output head of a tiny random model, so that routing changes show in the KL."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "experts." in name and "shared" not in name:
                p.mul_(12)
            elif name == "lm_head.weight":
                p.mul_(20)
    return model


def sequences():
    torch.manual_seed(5)
    return [(torch.randint(0, 64, (1, p + a)), p) for p, a in ((6, 9), (3, 12), (8, 7))]


def tiny_qwen():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    config = Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                            num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, max_position_embeddings=64)
    model = Qwen3MoeForCausalLM(config).eval()
    with torch.no_grad():
        for m in model.modules():
            if type(m).__name__ == "Qwen3MoeTopKRouter":
                m.weight.normal_()
    return model


def gated(model, seed, strength, bonus="diag_lowrank", **options):
    """`model` with random factored gates and a live simulated LRU cache."""
    runtime = attach(model, capacity=CAPACITY, mode="simulated", policy="lru")
    attach_gate(model, runtime, gate_type="factored", bonus=bonus, **options)
    torch.manual_seed(seed)
    with torch.no_grad():
        for gate in runtime.gates:
            if bonus not in NO_DIAG_BONUSES:
                gate.bonus_diag.normal_(strength, 0.5)
            if bonus != "diag":
                gate.bonus_u.normal_(0, 1.0 if bonus.startswith("stand_in") else 0.3)
                gate.bonus_v.normal_(0, 1.0 if bonus.startswith("stand_in") else 0.3)
            if gate.has_scale:
                gate.scale_weights.normal_(0, 0.5)
                gate.feature_mean.normal_()
                gate.feature_std.uniform_(0.5, 2)
    return runtime


@torch.no_grad()
def live_reference(model, runtime, plain, data):
    """KL and decode miss rate of every sequence, decoding with the live cache."""
    kls, rates = [], []
    for ids, p in data:
        reference = plain(ids).logits[0]
        out = model(ids[:, :p], use_cache=True)
        logits = [out.logits[0, -1]]
        runtime.reset_stats()
        for t in range(p, ids.shape[1]):
            out = model(ids[:, t : t + 1], past_key_values=out.past_key_values, use_cache=True)
            logits.append(out.logits[0, -1])
        rates.append(runtime.stats()["decode"]["miss_rate"])
        kls.append(kl_per_position(torch.stack(logits[:-1]), reference[p - 1 : -1]).mean().item())
    return kls, rates


@pytest.mark.parametrize("bonus", ["diag_lowrank", "stand_in"])
@pytest.mark.parametrize("build", [tiny_deepseek, tiny_qwen])
def test_gates_match_the_live_cache(build, bonus, tmp_path):
    plain, data, methods, expected = loud(build()), sequences(), [], []
    for i, strength in enumerate((0.5, 3.0)):
        model = copy.deepcopy(plain)
        runtime = gated(model, i, strength, bonus)
        torch.save({"gates": gate_state(runtime)}, tmp_path / f"{i}.pt")
        methods.append({"name": f"gate{i}", "kind": "gate", "checkpoint": str(tmp_path / f"{i}.pt")})
        expected.append(live_reference(model, runtime, plain, data))
    model = copy.deepcopy(plain)
    runtime = attach(model, capacity=CAPACITY, mode="simulated", policy="lru")
    attach_gate(model, runtime, gate_type="linear")
    for layer, gate in enumerate(runtime.gates):
        gate.set_constant_bonus(1.5 * (layer + 1))
    methods.append({"name": "bias", "kind": "bias", "lam": 1.5, "bias": [1.0 * (i + 1) for i in range(len(runtime.gates))]})
    expected.append(live_reference(model, runtime, plain, data))

    methods.insert(1, {"name": "original", "kind": "original"})  # rows of different kinds must not mix
    results = {r["name"]: r for r in ExactEvaluator(plain, methods, CAPACITY).run(data, 3)}
    assert results["original"]["val_kl"] == pytest.approx(0, abs=1e-6)
    for name, (kls, rates) in zip(("gate0", "gate1", "bias"), expected):
        assert results[name]["kl_per_sequence"] == pytest.approx(kls, rel=1e-3, abs=1e-6)
        assert results[name]["val_counted_miss"] == pytest.approx(sum(rates) / 3, abs=1e-6)
        assert results[name]["val_kl"] > 1e-4
        assert results[name]["experts_per_layer"] == pytest.approx(2)
    # the model is restored
    assert not any(isinstance(m, CacheAwareRouter) or type(m).__name__ == "_Router" for m in plain.modules())


@pytest.mark.parametrize("bonus, options", [("diag", {}), ("stand_in_no_d", {}), ("stand_in_no_gained", {}),
                                            ("stand_in_no_lost", {}), ("stand_in", {"scale_features": []}),
                                            *[(b, {"scale_features": []}) for b in NO_DIAG_BONUSES]])
def test_ablated_gates_match_the_live_cache(bonus, options, tmp_path):
    plain, data = loud(tiny_deepseek()), sequences()
    model = copy.deepcopy(plain)
    runtime = gated(model, 0, 1.0, bonus, **options)
    torch.save({"gates": gate_state(runtime)}, tmp_path / "g.pt")
    kls, rates = live_reference(model, runtime, plain, data)
    method = {"name": "g", "kind": "gate", "checkpoint": str(tmp_path / "g.pt")}
    (r,) = ExactEvaluator(plain, [method], CAPACITY).run(data, 3)
    assert r["kl_per_sequence"] == pytest.approx(kls, rel=1e-3, abs=1e-6) and r["val_kl"] > 1e-4
    assert r["val_counted_miss"] == pytest.approx(sum(rates) / 3, abs=1e-6)


def test_learned_eviction_matches_its_replay(tmp_path):
    """The original routing does not depend on the cache, so the replay of its trace gives the exact misses."""
    from moe_offload.train.eviction_replay import LearnedReplay, router_probs

    plain, data = tiny_deepseek(), sequences()
    torch.manual_seed(3)
    save_scorer(EvictionScorer(2, 8), tmp_path / "scorer.pt")
    result = ExactEvaluator(plain, [{"name": "o", "kind": "original", "scorer": str(tmp_path / "scorer.pt")}],
                            CAPACITY).run(data, 3)[0]
    model = copy.deepcopy(plain)
    runtime = attach(model, capacity=CAPACITY, mode="simulated", policy="lru")
    attach_gate(model, runtime, gate_type="linear")
    replay, rates = LearnedReplay(2, 8, CAPACITY, str(tmp_path / "scorer.pt")), []
    for ids, p in data:
        with torch.no_grad(), runtime.teacher_mode(), runtime.recording() as record:
            model(ids)
        topk = torch.stack([record[i]["indices"] for i in range(2)])
        probs = router_probs(torch.stack([record[i]["logits"] for i in range(2)]))
        out = replay.replay(topk[:, :p], topk[:, p:], replay.start_state(), probs=probs)
        replay.commit(out)
        rates.append(out.answer_misses.float().mean().item() / 2)
    assert result["val_counted_miss"] == pytest.approx(sum(rates) / 3, abs=1e-6)


def test_cecar_rows(tmp_path):
    plain, data = loud(tiny_deepseek()), sequences()
    torch.manual_seed(4)
    save_cecar(CecarScorer(2), tmp_path / "c.pt")
    cecar = {"kind": "cecar", "cecar_scorer": str(tmp_path / "c.pt")}
    methods = [{**cecar, "name": "exact routing", "beta": 0.0, "tau": 2}, {**cecar, "name": "prune", "beta": 0.0, "tau": 1},
               {"name": "original", "kind": "original"}, {**cecar, "name": "bonus", "beta": 2.0, "tau": 2}]
    r = {x["name"]: x for x in ExactEvaluator(plain, methods, CAPACITY).run(data, 3)}
    assert r["exact routing"]["val_kl"] == pytest.approx(0, abs=1e-6)  # no bonus, nothing dropped
    assert r["exact routing"]["experts_per_layer"] == 2
    assert r["prune"]["val_kl"] > 1e-4 and 1 <= r["prune"]["experts_per_layer"] < 2
    assert r["bonus"]["val_kl"] > 1e-4 and r["bonus"]["experts_per_layer"] == 2
    assert r["bonus"]["misses_per_token"] < r["exact routing"]["misses_per_token"]


def test_pruning_matches_cecars_rule(tmp_path):
    """Without a bonus, our rows with `tau` and CECAR's beta = 0 rows drop the same experts (nothing is
    evicted here, so the two policies keep the same cache)."""
    plain, data = loud(tiny_deepseek()), [(ids, 1) for ids, _ in sequences()]  # short prompts: some experts stay uncached
    torch.manual_seed(4)
    save_cecar(CecarScorer(2), tmp_path / "c.pt")
    methods = [{"name": "ours", "kind": "original", "tau": 1}, {"name": "full", "kind": "original"},
               {"name": "theirs", "kind": "cecar", "cecar_scorer": str(tmp_path / "c.pt"), "beta": 0.0, "tau": 1}]
    r = {x["name"]: x for x in ExactEvaluator(plain, methods, capacity=8).run(data, 3)}  # no evictions: all 8 fit
    for key in ("val_kl", "misses_per_token", "experts_per_layer"):
        assert r["ours"][key] == pytest.approx(r["theirs"][key], rel=1e-4, abs=1e-7)
    assert r["ours"]["experts_per_layer"] < 2 == r["full"]["experts_per_layer"]
    assert r["ours"]["val_kl"] > 1e-4 and r["full"]["val_kl"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("build", [tiny_deepseek, tiny_qwen])
def test_theta_loads_by_weight(build, tmp_path):
    """The limits of the weight rule are tau = 1 and no skipping; in between, exactly the uncached experts whose mixing
    weight is below theta are dropped (checked on every decision against the router's own output)."""
    plain, data = loud(build()), sequences()
    torch.save({"gates": gate_state(gated(copy.deepcopy(plain), 0, 1.0, "stand_in"))}, tmp_path / "g.pt")
    gate = {"kind": "gate", "checkpoint": str(tmp_path / "g.pt")}
    theta = 0.2 if build is tiny_deepseek else 0.35
    methods = [{**gate, "name": "all", "theta": 0.0}, {**gate, "name": "full"}, {**gate, "name": "none", "theta": 1.1},
               {**gate, "name": "tau1", "tau": 1}, {**gate, "name": "mid", "theta": theta}]
    ev = ExactEvaluator(plain, methods, CAPACITY)
    seen = {"load": 0, "skip": 0}

    def check(router, args, output):
        if not ev.decoding:
            return
        logits, _, index = (x.view(ev.num_rows, -1, x.shape[-1])[5] for x in output)  # the row of "mid"
        share = logits.float().softmax(-1).gather(-1, index)
        if router.routing["renormalize"]:
            share = share / share.sum(-1, keepdim=True)
        ran = ev.chosen[router.layer][4] < logits.shape[-1]
        cached = ev.resident[4, router.layer][index]
        for rank in range(router.top_k):
            for t in range(index.shape[0]):
                assert bool(ran[t, rank]) == (rank == 0 or bool(cached[t, rank]) or bool(share[t, rank] >= theta))
                if rank and not cached[t, rank]:
                    seen["load" if ran[t, rank] else "skip"] += 1

    for router in ev.patched:
        router.register_forward_hook(check)
    r = {x["name"]: x for x in ev.run(data, 3)}
    assert seen["load"] > 0 and seen["skip"] > 0
    for a, b in (("all", "full"), ("none", "tau1")):
        for key in ("val_kl", "misses_per_token", "experts_per_layer"):
            assert r[a][key] == pytest.approx(r[b][key], rel=1e-5, abs=1e-7)
    assert r["none"]["experts_per_layer"] < r["mid"]["experts_per_layer"] < r["all"]["experts_per_layer"]
    with pytest.raises(ValueError):
        ExactEvaluator(plain, [{**gate, "name": "x", "tau": 1, "theta": 0.1}], CAPACITY)


def test_original_prompt_and_weights(tmp_path):
    plain, data = loud(tiny_deepseek()), sequences()
    bias = {"kind": "bias", "lam": 1.0, "bias": [50.0, 50.0]}  # always picks cached experts
    methods = [{**bias, "name": "both"}, {**bias, "name": "prompt", "original_prompt": True},
               {**bias, "name": "weights", "original_weights": True}, {"name": "original", "kind": "original"}]
    r = {x["name"]: x for x in ExactEvaluator(plain, methods, CAPACITY).run(data, 3)}
    assert r["prompt"]["prefill_misses"] > r["both"]["prefill_misses"]
    assert r["prompt"]["misses_per_token"] == r["weights"]["misses_per_token"] == 0  # selection is still cache-aware
    assert len({round(r[n]["val_kl"], 6) for n in ("both", "prompt", "weights", "original")}) == 4


def test_authors_rules_and_generation(tmp_path):
    """Emptied caches: a sequence's result does not depend on what ran before, and the prompt loads nothing. Greedy
    generation reproduces the model's own, and misses match a replay of the written tokens."""
    plain, data = loud(tiny_deepseek()), sequences()
    torch.manual_seed(4)
    for v in ("paper", "code"):
        save_cecar(CecarScorer(2, variant=v), tmp_path / f"{v}.pt")
    methods = [{"name": "lru", "kind": "original"},
               *({"name": v, "kind": "cecar", "cecar_scorer": str(tmp_path / f"{v}.pt"), "beta": 1.0, "tau": 1}
                 for v in ("paper", "code")),
               {"name": "cecar-lru", "kind": "cecar", "cecar_scorer": "lru", "beta": 1.0, "tau": 2}]
    ev = ExactEvaluator(plain, methods, CAPACITY, rules="authors")
    both = ev.run(data[:2], 2)
    alone = ev.run(data[1:2], 1)
    for a, b in zip(both, alone):
        assert a["kl_per_sequence"][1] == pytest.approx(b["kl_per_sequence"][0], abs=1e-6)
        assert a["prefill_misses"] == 0
    prompt = data[0][0][0, :6].tolist()
    out = ev.generate([prompt], 10, eos_id=-1, temperature=0)[0]
    want = plain.generate(torch.tensor([prompt]), max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0)
    assert out["ids"][0] == out["ids"][1] == want[0, 6:].tolist()
    assert out["tokens"] == [10.0] * 4
    written = torch.tensor([prompt + out["ids"][1]])
    again = ev.run([(written, 6)], 1)[0]
    assert out["misses"][0] == again["misses_per_token"] * 10
    stopped = ev.generate([prompt], 10, eos_id=want[0, 8].item(), temperature=0)[0]
    assert stopped["tokens"][0] == want[0, 6:].tolist().index(want[0, 8].item())


def test_bad_methods_raise(tmp_path):
    model = tiny_deepseek()
    with pytest.raises(ValueError, match="unique"):
        ExactEvaluator(model, [{"name": "a", "kind": "original"}] * 2, CAPACITY)
    with pytest.raises(ValueError, match="Unknown kind"):
        ExactEvaluator(model, [{"name": "a", "kind": "x"}], CAPACITY)


def test_selector_rows_match_fixed_tau(tmp_path):
    """A selector that always picks τ = t drops exactly what a fixed `tau: t` row drops."""
    from moe_offload.selector import TauSelector, save_selector

    plain, data = loud(tiny_deepseek()), [(ids, 1) for ids, _ in sequences()]
    top_k = plain.config.num_experts_per_tok
    for t in (1, top_k):
        selector = TauSelector(len([m for m in plain.modules() if hasattr(m, "gate") and hasattr(m, "experts")]),
                               top_k, hidden=8)
        with torch.no_grad():
            selector.net[-1].bias.zero_()
            selector.net[-1].bias[t - 1] = 20.0
        save_selector(selector, tmp_path / f"s{t}.pt")
    methods = [{"name": "sel1", "kind": "original", "selector": str(tmp_path / "s1.pt")},
               {"name": "tau1", "kind": "original", "tau": 1},
               {"name": "selk", "kind": "original", "selector": str(tmp_path / f"s{top_k}.pt")},
               {"name": "full", "kind": "original"}]
    r = {x["name"]: x for x in ExactEvaluator(plain, methods, CAPACITY).run(data, 3)}
    for key in ("val_kl", "misses_per_token", "experts_per_layer"):
        assert r["sel1"][key] == pytest.approx(r["tau1"][key], rel=1e-5, abs=1e-7)
        assert r["selk"][key] == pytest.approx(r["full"][key], rel=1e-5, abs=1e-7)
    assert r["sel1"]["experts_per_layer"] < r["full"]["experts_per_layer"]
    with pytest.raises(ValueError, match="either tau or a selector"):
        ExactEvaluator(plain, [{"name": "x", "kind": "original", "tau": 1, "selector": str(tmp_path / "s1.pt")}],
                       CAPACITY)
