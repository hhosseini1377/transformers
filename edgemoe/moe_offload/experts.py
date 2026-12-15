"""Experts implementations registered in transformers' `ExpertsInterface`.

- `edgemoe_simulated`: experts stay on the GPU; residency is only tracked (exact miss counts, no transfers).
- `edgemoe_offloaded`: experts live in pinned CPU memory and are computed from the GPU slot cache.

Both call `ExpertResidency.access()` at the same point with the same arguments, so their hit/miss statistics are
identical by construction. Both delegate the math to an existing implementation (`grouped_mm` by default).

Each experts module is linked to its runtime by `patch.attach()` through `_edgemoe_runtime` and `_edgemoe_layer`.
"""

import torch
from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS, ExpertsInterface


SIMULATED = "edgemoe_simulated"
OFFLOADED = "edgemoe_offloaded"


class _SlotView:
    """Stands in for an experts module, with slot buffers as weights, for the transformers experts kernels.

    The kernels only read these attributes from `self`. `num_experts` must be the slot count, since it sizes the
    per-expert token histogram.
    """

    def __init__(self, module: torch.nn.Module, gate_up: torch.Tensor, down: torch.Tensor):
        self.num_experts = gate_up.shape[0]
        self.gate_up_proj = gate_up
        self.down_proj = down
        self.has_gate = module.has_gate
        self.has_bias = module.has_bias
        self.is_transposed = module.is_transposed
        self.is_concatenated = module.is_concatenated
        self._is_expert_parallel = False
        self._apply_gate = module._apply_gate
        self.act_fn = module.act_fn


def simulated_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    runtime = self._edgemoe_runtime
    if runtime.live:  # in mask/teacher mode (training) the cache state comes from the masks, not from live updates
        runtime.residency.access(self._edgemoe_layer, top_k_index)
    return runtime.base_forward(self, hidden_states, top_k_index, top_k_weights)


def offloaded_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    runtime, layer = self._edgemoe_runtime, self._edgemoe_layer
    store = runtime.store
    slots = store.layers[layer]

    result = runtime.residency.access(layer, top_k_index)
    bypassed = store.apply(layer, result)

    slot_index = slots.slot_of_expert[top_k_index]
    view = _SlotView(self, slots.gpu_gate_up, slots.gpu_down)
    if not bypassed:
        output = runtime.base_forward(view, hidden_states, slot_index, top_k_weights)
        store.mark_used(layer)
        return output

    # Prefill overflow: compute the cached experts first, then stream the bypassed ones through the scratch slots.
    # Pairs routed elsewhere get weight 0 and a valid dummy slot, so every call keeps the same shapes.
    cached = slot_index >= 0
    output = runtime.base_forward(view, hidden_states, slot_index.clamp(min=0), top_k_weights * cached)
    store.mark_used(layer)

    scratch_view = _SlotView(self, store.scratch_gate_up, store.scratch_down)
    for start in range(0, len(bypassed), store.scratch_slots):
        chunk = bypassed[start : start + store.scratch_slots]
        store.load_scratch(layer, chunk)
        remap = torch.full((slots.num_experts,), -1, dtype=torch.long)
        remap[chunk] = torch.arange(len(chunk))
        scratch_index = remap.to(top_k_index.device)[top_k_index]
        in_chunk = scratch_index >= 0
        output = output + runtime.base_forward(
            scratch_view, hidden_states, scratch_index.clamp(min=0), top_k_weights * in_chunk
        )
        store.mark_used(layer, scratch=True)
    return output


def register() -> None:
    """Register the edgemoe implementations (idempotent)."""
    ExpertsInterface.register(SIMULATED, simulated_experts_forward)
    ExpertsInterface.register(OFFLOADED, offloaded_experts_forward)


def base_implementation(name: str):
    """The transformers experts function used for the math, e.g. `"grouped_mm"` or `"batched_mm"`."""
    if name not in ("grouped_mm", "batched_mm"):
        raise ValueError(f"Unsupported base implementation {name!r}, use 'grouped_mm' or 'batched_mm'")
    return ALL_EXPERTS_FUNCTIONS[name]
