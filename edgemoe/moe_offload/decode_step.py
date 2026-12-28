"""The whole cache decision of a decode step as CUDA graphs: gate, θ rule, learned eviction, slots, expert math.

`attach_gate(..., decode_graphs=True)` records only the gate. Here everything between a token's hidden state and the list
of experts to load is one graph per MoE layer ("decide"), and the experts' math is a second one ("math"):

    decide:  hidden state -> gate logits -> top-k and weights -> θ rule -> usage features -> eviction scores
             -> new residency -> a slot for every missed expert            (one graph, no CPU)
    read:    the CPU reads the missed experts and their slots              (the one GPU->CPU sync per layer)
    copy:    the CPU starts the copies                                     (pinned memory -> slots, copy stream)
    math:    the experts' outputs, weighted and summed, + the shared expert (one graph; waits for the copies)

Two graphs, because the copies in between depend on what "decide" chose and only the CPU can start them. The math can only
be recorded with the "batched_mm" kernel (`attach(..., base="batched_mm")`): on GPUs before Hopper, PyTorch's grouped
matmul reads its offsets on the CPU. With "grouped_mm" the decision is a graph and the math stays eager.

Same rules as the exact evaluator (`train/exact_eval.py`, methods with `theta` and `scorer`): while decoding, an uncached
top-k expert is loaded only if its mixing weight is at least θ, the top-ranked and the cached ones always run, and the
experts not needed by the token are evicted by the `EvictionScorer`. A skipped expert keeps its place with weight 0, so
every step has the same shapes. Prompts run eagerly through the existing code, with the same eviction policy.

    runtime = attach(model, 32, mode="offloaded", base="batched_mm")
    attach_gate(model, runtime, **checkpoint_gate_config(ckpt)); load_gate_checkpoint(runtime, ckpt)
    attach_decode_step(model, runtime, theta=0.05, scorer="scorer.pt", graphs="joint")

`graphs`: "joint" (above), "split" (one graph per part: gate, eviction, slots, math, shared
expert; to time them) or "off" (eager).
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from .cache.residency import EvictionPolicy
from .experts import _SlotView, base_implementation
from .train.eviction import FEATURES, NEVER_STEPS, PROB_HALF_LIFE, USE_HALF_LIVES, load_scorer
from .train.eviction_replay import router_probs
from .train.replay import expert_counts


GRAPHS = ("joint", "split", "off")
# the parts recorded together in each mode, in order
PARTS = {
    "joint": (("gate", "evict", "slots"), ("math", "shared_expert")),
    "split": (("gate",), ("evict",), ("slots",), ("math",), ("shared_expert",)),
}


class LearnedEviction(EvictionPolicy):
    """The learned eviction policy for the live cache: `StreamFeatures` (base set) with every value, the counters
    included, in GPU tensors that are updated in place, one row per layer. A CUDA graph can therefore record it."""

    name = "learned"

    def __init__(self, scorer, capacity: torch.Tensor, device):
        self.scorer = (scorer if isinstance(scorer, nn.Module) else load_scorer(scorer)).to(device).eval()
        unknown = [f for f in self.scorer.features if f not in FEATURES]
        if unknown:
            raise NotImplementedError(f"Only the base features are supported, the scorer also uses {unknown}")
        num_layers, num_experts = self.scorer.num_layers, self.scorer.num_experts
        if capacity.shape[0] != num_layers:
            raise ValueError(f"The scorer is for {num_layers} layers, the cache has {capacity.shape[0]}")
        shape = (num_layers, num_experts)
        zeros = lambda *s: torch.zeros(*s, device=device)  # noqa: E731
        self.step, self.since_prompt = zeros(num_layers), zeros(num_layers)
        self.last_use, self.prev_gap = zeros(shape), zeros(shape)
        self.use_ema = zeros(num_layers, len(USE_HALF_LIVES), num_experts)
        self.prob_now, self.prob_ema = zeros(shape), zeros(shape)
        self.prompt_frac, self.prompt_used = zeros(shape), zeros(shape)
        self.use_decay = torch.tensor([0.5 ** (1 / h) for h in USE_HALF_LIVES], device=device)[:, None]
        self.prob_decay = 0.5 ** (1 / PROB_HALF_LIFE)
        self.capacity = (capacity.to(device).float() / num_experts)[:, None].expand(shape).clone()
        self.ids = torch.arange(num_layers * num_experts, device=device).view(shape)
        self.reset()

    def state(self) -> list[torch.Tensor]:
        """Everything an access changes."""
        return [
            self.step,
            self.since_prompt,
            self.last_use,
            self.prev_gap,
            self.use_ema,
            self.prob_now,
            self.prob_ema,
            self.prompt_frac,
            self.prompt_used,
        ]

    def reset(self) -> None:
        for t in self.state():
            t.zero_()
        self.step.fill_(-1)
        self.last_use.fill_(-1)
        self.prev_gap.fill_(NEVER_STEPS)

    @torch.no_grad()
    def observe(self, layer: int, logits: torch.Tensor, index: torch.Tensor, prompt: bool) -> None:
        """One access of `layer`, before `ExpertResidency.access`: the tokens' gate logits `[T, E]` and chosen experts
        `[T, k]` (`E`: not run). The counterpart of `StreamFeatures.update`."""
        counts = expert_counts(index, self.scorer.num_experts)
        probs = router_probs(logits).mean(0)
        needed, used = counts > 0, (counts > 0).float()
        step, last_use, gap, ema = self.step[layer], self.last_use[layer], self.prev_gap[layer], self.use_ema[layer]
        step.add_(1)
        gap.copy_(torch.where(needed & (last_use >= 0), step - last_use, gap))
        last_use.copy_(torch.where(needed, step, last_use))
        ema.mul_(self.use_decay).add_((1 - self.use_decay) * used)
        self.prob_now[layer].copy_(probs)
        self.prob_ema[layer].mul_(self.prob_decay).add_((1 - self.prob_decay) * probs)
        if prompt:
            self.prompt_frac[layer].copy_(counts.float() / logits.shape[0])
            self.prompt_used[layer].copy_(used)
            self.since_prompt[layer].zero_()
        else:
            self.since_prompt[layer].add_(1)

    @torch.no_grad()
    def keys(self, state, layer: int) -> torch.Tensor:
        last_use, ema = self.last_use[layer], self.use_ema[layer]
        seen = last_use >= 0
        columns = {
            "since_last": lambda: torch.log1p(torch.where(seen, self.step[layer] - last_use, NEVER_STEPS)),
            "never_used": lambda: (~seen).float(),
            "reuse_gap": lambda: torch.log1p(self.prev_gap[layer]),
            "prob_now": lambda: self.prob_now[layer],
            "prob_ema_8": lambda: self.prob_ema[layer],
            "prompt_frac": lambda: self.prompt_frac[layer],
            "prompt_used": lambda: self.prompt_used[layer],
            "since_prompt": lambda: torch.log1p(self.since_prompt[layer]).expand_as(last_use),
            "capacity": lambda: self.capacity[layer],
        }
        for i, h in enumerate(USE_HALF_LIVES):
            columns[f"use_ema_{h}"] = lambda i=i: ema[i]
        return self.scorer(torch.stack([columns[f]() for f in self.scorer.features], dim=-1), self.ids[layer])


def shared_expert_of(block: nn.Module):
    """What a MoE block adds to its experts' output, as a function of the hidden state (None: nothing)."""
    if hasattr(block, "shared_experts"):  # DeepSeek
        return block.shared_experts
    if hasattr(block, "shared_expert"):  # Qwen
        return lambda h: F.sigmoid(block.shared_expert_gate(h)) * block.shared_expert(h)
    return None


class DecodeStep:
    """One MoE layer's decode step (see the module docstring): the whole MoE block for a single token."""

    def __init__(self, shared: "DecodeSteps", layer: int, gate: nn.Module, block: nn.Module):
        self.shared, self.layer, self.gate = shared, layer, gate
        self.shared_expert = shared_expert_of(block)
        runtime = shared.runtime
        self.residency, self.store = runtime.residency, runtime.store
        self.slots = self.store.layers[layer]
        self.view = _SlotView(block.experts, self.slots.gpu_gate_up, self.slots.gpu_down)
        if self.slots.capacity < gate.top_k:
            raise ValueError(
                f"Layer {layer} caches {self.slots.capacity} experts, fewer than the {gate.top_k} of a token"
            )
        self.graphs = None  # {first part's name: graph}
        self.recorded = set()  # every part inside a graph
        self.values = {}  # what the parts hand to each other: in graph mode, the graphs' own buffers

    # -- the parts, all on the GPU and with fixed shapes ----------------------------------------------------------------

    def _gate(self, v: dict) -> None:
        logits, weights, index, _, _ = self.gate._route(v["hidden"], None)
        share = F.softmax(logits, dtype=torch.float, dim=-1).gather(-1, index)  # θ applies to the unrounded weights
        if self.gate.renormalize:
            share = share / share.sum(-1, keepdim=True)
        cached = self.residency.residency(self.layer)[index]
        top = torch.zeros_like(cached).scatter_(-1, share.argmax(-1, keepdim=True), True)
        runs = top | cached | (share >= self.shared.theta)
        v.update(
            logits=logits,
            index=index,
            weights=weights * runs,
            top=top,
            missed=runs & ~cached,
            chosen=torch.where(runs, index, self.gate.num_experts),
        )

    def _evict(self, v: dict) -> None:
        if isinstance(self.residency.policy, LearnedEviction):
            self.residency.policy.observe(self.layer, v["logits"], v["chosen"], prompt=False)
        v["admitted"] = self.residency.access(self.layer, v["chosen"], phase="decode").admitted

    def _slots(self, v: dict) -> None:
        """Give each missed expert a free slot (the evicted experts' slots are free) and update the expert -> slot map."""
        num_experts, capacity, slot_of = self.gate.num_experts, self.slots.capacity, self.slots.slot_of_expert
        index, missed = v["index"][0], v["missed"][0]
        kept = self.residency.residency(self.layer) & ~v["admitted"]
        taken = torch.zeros(capacity + 1, dtype=torch.int, device=index.device)
        taken.scatter_(0, torch.where(kept, slot_of, capacity), 1)
        free = torch.argsort(taken[:capacity], stable=True)  # free slots first
        slot = free[(missed.cumsum(0) - 1).clamp(min=0)]
        new = torch.full((num_experts + 1,), -1, dtype=torch.long, device=index.device)
        new[:num_experts] = torch.where(kept, slot_of, -1)
        new.scatter_(0, torch.where(missed, index, num_experts), slot)
        slot_of.copy_(new[:num_experts])
        v["loads"] = torch.stack([torch.where(missed, index, -1), slot])
        # skipped experts have weight 0; they point at the top-ranked one's slot, which always holds valid weights
        slot_index = slot_of[index]
        v["slot_index"] = torch.where(slot_index >= 0, slot_index, (slot_index * v["top"][0]).sum())[None]

    def _math(self, v: dict) -> None:
        v["output"] = self.shared.runtime.base_forward(self.view, v["hidden"], v["slot_index"], v["weights"])

    def _shared_expert(self, v: dict) -> None:
        if self.shared_expert is not None:
            v["output"] = v["output"] + self.shared_expert(v["hidden"])

    # -- recording --------------------------------------------------------------------------------------------------------

    def _state(self) -> list[torch.Tensor]:
        r = self.residency
        learned = r.policy.state() if isinstance(r.policy, LearnedEviction) else []
        return [
            r.resident,
            r.last_used,
            r.use_count,
            r.tick,
            r.hits,
            r.misses,
            r.bypasses,
            self.slots.slot_of_expert,
            *learned,
        ]

    def _run(self, parts, v: dict) -> None:
        for part in parts:
            getattr(self, f"_{part}")(v)

    def _capture(self, hidden: torch.Tensor) -> None:
        """Record the graphs. Recording does not run the kernels, but the warm-up before it does: undo what it changed."""
        groups = PARTS[self.shared.graphs]
        if self.shared.runtime.base_forward is not base_implementation("batched_mm"):
            groups = groups[:-1] if self.shared.graphs == "joint" else groups[:-2]
        self.values = v = {"hidden": hidden.detach().clone()}
        saved = [t.clone() for t in self._state()]
        for _ in range(2):  # cuBLAS workspaces and lazy initialization must not happen while recording
            warm = dict(v)
            for parts in groups:
                self._run(parts, warm)
        for t, s in zip(self._state(), saved):
            t.copy_(s)
        self.graphs, self.recorded = {}, {part for parts in groups for part in parts}
        for parts in groups:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.shared.pool):
                self._run(parts, v)
            self.graphs[parts[0]] = graph

    # -- one step ---------------------------------------------------------------------------------------------------------

    def _do(self, *parts) -> None:
        """Run `parts`: replay the graph that starts with each (parts inside another's graph are done with it), the ones
        that are not recorded eagerly."""
        for part in parts:
            if part not in self.recorded:
                with self.shared.stage(part):
                    self._run((part,), self.values)
            elif part in self.graphs:
                name = "decide" if self.shared.graphs == "joint" and part == "gate" else part
                with self.shared.stage(name):
                    self.graphs[part].replay()

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        """`[1, hidden]` -> the MoE block's output `[1, hidden]`. In graph mode valid until this layer's next step."""
        if self.shared.graphs == "off":
            self.values = {"hidden": hidden}
        else:
            if self.graphs is None:
                self._capture(hidden)
            self.values["hidden"].copy_(hidden)
        self._do("gate", "evict", "slots")
        with self.shared.stage("read"):
            experts, slots = self.values["loads"].tolist()  # waits for the GPU
        with self.shared.stage("copy"):
            pairs = [(e, s) for e, s in zip(experts, slots) if e >= 0]
            self._mirror(pairs)
            self.store.load(self.layer, pairs)
        self._do("math", "shared_expert")
        self.store.mark_used(self.layer)
        self.shared.steps += 1
        return self.values["output"]

    def _mirror(self, pairs: list[tuple[int, int]]) -> None:
        """Repeat the GPU's slot changes in the store's CPU maps, which the prompts use. Evicted slots are always reused in
        the same step: experts are only evicted to make room."""
        s = self.slots
        for expert, slot in pairs:
            old = s.expert_of_slot[slot]
            if old >= 0:
                s.slot_of_expert_host[old] = -1
            else:
                s.free_slots.remove(slot)
            s.expert_of_slot[slot] = expert
            s.slot_of_expert_host[expert] = slot


def _patch(block: nn.Module, step: DecodeStep) -> None:
    """Send single tokens of `block` through `step`. Prompts keep the block's own forward, and also tell the learned
    eviction policy what they routed."""
    original = type(block).forward

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[:-1].numel() == 1:
            return step(hidden_states.reshape(1, -1)).view(hidden_states.shape)
        return original(block, hidden_states)

    def observe(gate, args, out):
        policy = step.residency.policy
        if isinstance(policy, LearnedEviction):
            policy.observe(step.layer, out[0], out[2], prompt=True)

    block.forward = forward
    step.gate.register_forward_hook(observe)


class DecodeSteps:
    """The decode steps of all layers, and what they share."""

    def __init__(self, runtime, theta: float, graphs: str):
        self.runtime, self.theta, self.graphs = runtime, theta, graphs
        self.stage = lambda name: nullcontext()  # replace to time the parts
        self.steps = 0  # layer steps served, to check that they were used
        self.layers: list[DecodeStep] = []
        # memory of all graphs: the layers always replay in the order they were recorded, one after the other, so each can
        # reuse the others' temporary buffers
        self.pool = None

    def set_graphs(self, graphs: str) -> None:
        """Switch between "joint", "split" and "off"; recorded graphs are dropped."""
        if graphs not in GRAPHS:
            raise ValueError(f"graphs must be one of {GRAPHS}, got {graphs!r}")
        self.graphs = graphs
        for step in self.layers:
            step.graphs, step.recorded, step.values = None, set(), {}
        self.pool = torch.cuda.graph_pool_handle() if graphs != "off" else None

    def reset(self, initial: torch.Tensor | None = None) -> None:
        """`OffloadRuntime.reset`, plus the learned policy's features."""
        policy = self.runtime.residency.policy
        if isinstance(policy, LearnedEviction):
            policy.reset()
        self.runtime.reset(initial)


def attach_decode_step(model: nn.Module, runtime, theta: float, scorer=None, graphs: str = "joint") -> DecodeSteps:
    """Serve single tokens of an offloaded model with cache-aware gates through `DecodeStep`s.

    `theta`: minimum mixing weight to load an uncached expert (0: load all). `scorer`: the learned eviction policy (a
    `scorer.pt` or an `EvictionScorer`), None keeps the runtime's policy (LRU, LFU). Graphs are recorded at each layer's
    first decode step. The cache is emptied.
    """
    if runtime.mode != "offloaded" or runtime.gates is None:
        raise ValueError("Needs an offloaded runtime with cache-aware gates (attach_gate)")
    if not 0 <= theta < 1:
        raise ValueError(f"theta must be in [0, 1), got {theta}")
    steps = DecodeSteps(runtime, theta, graphs)
    steps.set_graphs(graphs)
    if scorer is not None:
        residency = runtime.residency
        residency.policy = LearnedEviction(scorer, residency.capacity, residency.device)
    layer_of = {id(m): layer for layer, m in enumerate(runtime.experts)}
    blocks = [m for m in model.modules() if id(getattr(m, "experts", None)) in layer_of and hasattr(m, "gate")]
    for block in sorted(blocks, key=lambda b: layer_of[id(b.experts)]):
        layer = layer_of[id(block.experts)]
        step = DecodeStep(steps, layer, runtime.gates[layer], block)
        _patch(block, step)
        steps.layers.append(step)
    steps.reset()
    return steps
