"""Attach expert residency tracking (and optionally real offloading) to a loaded transformers MoE model."""

import gc
from collections.abc import Sequence
from contextlib import contextmanager

import torch

from .cache.allocation import resolve_capacity
from .cache.residency import EvictionPolicy, ExpertResidency
from .cache.store import ExpertStore
from .experts import OFFLOADED, SIMULATED, base_implementation, register
from .gate import CacheAwareRouter, gate_config


def find_experts_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Experts modules using transformers' `@use_experts_implementation`, in layer order."""
    return [m for m in model.modules() if hasattr(m, "gate_up_proj") and hasattr(m, "_apply_gate")]


class OffloadRuntime:
    """Everything `attach()` wires into the model: residency, optional store, and the base experts kernel."""

    def __init__(self, model, experts, residency, store, mode, base):
        self.model = model
        self.experts = experts
        self.residency = residency
        self.store = store
        self.mode = mode
        self.base_forward = base_implementation(base)
        self.gates: list[CacheAwareRouter] | None = None  # set by `attach_gate()`
        # training: per-token residency masks for the gates ([layers, tokens, experts]); while set, the live cache is
        # neither read nor updated
        self.masks: torch.Tensor | None = None
        # training: when a dict, each gate stores its logits and top-k indices in it, keyed by layer
        self.record: dict | None = None
        # training: gates route like the original routers (the distillation teacher)
        self.teacher = False

    @property
    def live(self) -> bool:
        """Whether the live cache is read and updated (False in mask and teacher mode)."""
        return self.masks is None and not self.teacher

    @contextmanager
    def teacher_mode(self):
        """Gates route exactly like the original routers, and the cache is not updated."""
        if self.mode != "simulated":
            raise RuntimeError("Teacher mode needs a simulated runtime (all experts on the GPU)")
        previous, self.teacher = self.teacher, True
        try:
            yield
        finally:
            self.teacher = previous

    @contextmanager
    def mask_mode(self, masks: torch.Tensor):
        """Gates read `masks[layer]` (`[tokens, experts]`) instead of the live cache, and the cache is not updated.

        Run the backward pass inside this context too: gradient checkpointing recomputes the gates during backward
        and must see the same masks.
        """
        if self.mode != "simulated":
            raise RuntimeError("Mask mode needs a simulated runtime (all experts on the GPU)")
        previous, self.masks = self.masks, masks
        try:
            yield
        finally:
            self.masks = previous

    @contextmanager
    def recording(self):
        """Collect each gate's `{"logits", "indices"}` of the forward passes run inside this context."""
        previous, self.record = self.record, {}
        try:
            yield self.record
        finally:
            self.record = previous

    def reset(self, initial: torch.Tensor | None = None) -> None:
        """Reset residency and statistics, optionally warm-starting with `initial` (`[layers, experts]` bool)."""
        self.residency.reset(initial)
        if self.store is not None:
            self.store.sync_from_residency()

    def reset_stats(self) -> None:
        self.residency.reset_stats()
        if self.store is not None:
            self.store.copies = [0] * len(self.store.layers)
            self.store.scratch_copies = [0] * len(self.store.layers)

    def stats(self) -> dict:
        out = {"mode": self.mode, **self.residency.stats()}
        if self.store is not None:
            out["store"] = self.store.stats()
        return out


def attach(
    model: torch.nn.Module,
    capacity: int | Sequence[int] | str,
    mode: str = "simulated",
    policy: str | EvictionPolicy = "lru",
    initial: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    scratch_slots: int = 16,
    base: str = "grouped_mm",
) -> OffloadRuntime:
    """Attach an expert cache to `model`.

    Args:
        capacity: experts cached on the GPU per layer: one int for every layer, one int per layer, or the path to an
            allocation file (`cache/allocation.py`).
        mode: `"simulated"` keeps all experts on the GPU and only tracks residency. `"offloaded"` moves the experts to
            pinned CPU memory, replaces each experts module's weights with its GPU slot buffers, then moves the rest of
            the model to `device`. For `"offloaded"`, load the model on CPU so the full experts never touch the GPU.
        policy: eviction policy for `ExpertResidency`.
        initial: optional warm-start residency, `[num_layers, num_experts]` bool.
        device: GPU for the cache. Defaults to the experts' device (simulated) or `cuda:0` (offloaded).
        scratch_slots: shared GPU slots for experts that overflow a layer's cache during prefill (offloaded only).
        base: transformers experts kernel used for the math (`"grouped_mm"` or `"batched_mm"`).
    """
    if mode not in ("simulated", "offloaded"):
        raise ValueError(f"Unknown mode {mode!r}")
    experts = find_experts_modules(model)
    if not experts:
        raise ValueError("No experts modules using `@use_experts_implementation` found in the model")
    if any(m.has_bias for m in experts):
        raise NotImplementedError("Experts with biases are not supported yet")

    if device is None:
        device = experts[0].gate_up_proj.device if mode == "simulated" else "cuda:0"
    device = torch.device(device)

    capacity = resolve_capacity(capacity, len(experts))
    residency = ExpertResidency(len(experts), experts[0].num_experts, capacity, policy=policy, device=device)

    store = None
    if mode == "offloaded":
        # the store takes the full expert weights and leaves each module only its GPU slots
        store = ExpertStore(experts, residency, device, scratch_slots=scratch_slots)
        gc.collect()
        model.to(device)

    runtime = OffloadRuntime(model, experts, residency, store, mode, base)
    for layer, m in enumerate(experts):
        m._edgemoe_runtime = runtime
        m._edgemoe_layer = layer

    runtime.reset(initial)
    register()
    model.set_experts_implementation(SIMULATED if mode == "simulated" else OFFLOADED)
    return runtime


def attach_gate(
    model: torch.nn.Module, runtime: OffloadRuntime, gate_type: str = "linear", decode_graphs: bool = False,
    **gate_options,
) -> list[CacheAwareRouter]:
    """Replace each MoE block's router with a `CacheAwareRouter` that reads `runtime.residency`.

    The gates start as copies of the original routers (zero residency weights), so routing is unchanged until they
    are trained. Gates attached earlier are kept (with their weights) and only relinked to `runtime`. Returns the
    gates in layer order, also stored as `runtime.gates`.

    Args:
        gate_type: `"linear"`, `"token_scaled"` or `"factored"` (see `CacheAwareRouter`).
        decode_graphs: run each gate's single-token (decode) step as a CUDA graph, one launch instead of ~30; same
            results, less CPU overhead. Captured on first use; other steps (prefill, training) stay eager.
        gate_options: options of the factored gate (`bonus`, `bonus_rank`, `scale_features`, `scale_hidden`).
    """
    requested = gate_config(gate_type, **gate_options)
    layer_of = {id(m): layer for layer, m in enumerate(runtime.experts)}
    blocks = [m for m in model.modules() if id(getattr(m, "experts", None)) in layer_of and hasattr(m, "gate")]
    if len(blocks) != len(runtime.experts):
        raise ValueError(f"Found {len(blocks)} MoE blocks with a `gate` for {len(runtime.experts)} experts modules")

    gates = [None] * len(blocks)
    for block in blocks:
        router = block.gate
        if isinstance(router, CacheAwareRouter):
            if router.config != requested:
                raise ValueError(f"The model already has gates {router.config}, not {requested}; reload it")
        else:
            if getattr(router, "bias", None) is not None or router.weight.dim() != 2:
                raise NotImplementedError(f"Unsupported router {type(router).__name__}")
            router = CacheAwareRouter.from_router(router, gate_type=gate_type, **gate_options)
        layer = layer_of[id(block.experts)]
        router._edgemoe_runtime = runtime
        router._edgemoe_layer = layer
        router.decode_graphs = decode_graphs
        router.drop_decode_graph()  # a graph captured for another runtime reads that runtime's residency
        block.gate = router
        gates[layer] = router
    runtime.gates = gates
    return gates


def detach(model: torch.nn.Module, runtime: OffloadRuntime, base: str = "grouped_mm") -> None:
    """Switch a simulated model back to a plain experts implementation. Offloaded models cannot be detached."""
    if runtime.mode != "simulated":
        raise ValueError("An offloaded model no longer holds its full expert weights on the GPU; reload it instead")
    model.set_experts_implementation(base)


def load_offloaded(model_path, capacity, model_cls=None, device="cuda:0", gate=False, **attach_kwargs):
    """Load a checkpoint on CPU and attach an offloaded expert cache, so the full experts never touch the GPU.

    Needs host RAM for the full model plus the pinned expert copies while attaching.

    Args:
        gate: also replace each router with a `CacheAwareRouter` (see `attach_gate()`), reachable as
            `runtime.gates`: `True` for the linear gate, a gate type (`"linear"`, `"token_scaled"`, `"factored"`), or
            a gate config dict (as stored in checkpoints). Off by default, so the model routes with its original
            routers.
    """
    if model_cls is None:
        from .models import model_class

        model_cls = model_class(model_path)
    model = model_cls.from_pretrained(model_path, dtype="auto")
    runtime = attach(model, capacity, mode="offloaded", device=device, **attach_kwargs)
    if isinstance(gate, dict):
        attach_gate(model, runtime, **gate)
    elif gate:
        attach_gate(model, runtime, gate_type=gate if isinstance(gate, str) else "linear")
    return model, runtime
