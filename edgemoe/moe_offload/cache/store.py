"""Expert weight storage for offloading: pinned CPU master copies and GPU slot buffers.

`ExpertResidency` decides *which* experts are resident; `ExpertStore` makes the GPU match that decision. Per layer it
keeps the full `[num_experts, ...]` expert tensors in pinned CPU memory and `[capacity, ...]` slot buffers on the GPU,
plus the expert -> slot map used to remap router outputs before calling the experts kernel.

Copies run on a dedicated copy stream. Two events keep the streams ordered:
- before overwriting a layer's slots, the copy stream waits for the last compute that read them (`mark_used`)
- before computing, the compute stream waits for the copies that filled them
"""

import torch

from .residency import AccessResult, ExpertResidency


class LayerSlots:
    """Expert weights of one MoE layer: pinned CPU master copy plus `capacity` GPU slots."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, capacity: int, device: torch.device):
        pin = device.type == "cuda"
        self.cpu_gate_up = torch.empty(gate_up.shape, dtype=gate_up.dtype, pin_memory=pin).copy_(gate_up)
        self.cpu_down = torch.empty(down.shape, dtype=down.dtype, pin_memory=pin).copy_(down)
        self.num_experts = gate_up.shape[0]
        self.capacity = capacity

        self.gpu_gate_up = torch.empty((capacity, *gate_up.shape[1:]), dtype=gate_up.dtype, device=device)
        self.gpu_down = torch.empty((capacity, *down.shape[1:]), dtype=down.dtype, device=device)

        # host-side maps drive the copies; the device copy of slot_of_expert remaps router outputs
        self.slot_of_expert_host = [-1] * self.num_experts
        self.expert_of_slot = [-1] * capacity
        self.free_slots = list(range(capacity - 1, -1, -1))
        self.slot_of_expert = torch.full((self.num_experts,), -1, dtype=torch.long, device=device)

        self.used = torch.cuda.Event() if pin else None
        if self.used is not None:
            self.used.record()

    @property
    def expert_bytes(self) -> int:
        return (self.cpu_gate_up[0].numel() + self.cpu_down[0].numel()) * self.cpu_gate_up.element_size()

    def clear(self) -> None:
        self.slot_of_expert_host = [-1] * self.num_experts
        self.expert_of_slot = [-1] * self.capacity
        self.free_slots = list(range(self.capacity - 1, -1, -1))
        self.slot_of_expert.fill_(-1)


class ExpertStore:
    """GPU expert cache for all MoE layers, kept in sync with an `ExpertResidency`.

    Takes ownership of the expert weights: each module's `gate_up_proj` / `down_proj` is replaced by its GPU slot
    buffers, and the full weights then live only in the pinned CPU copies.

    Args:
        experts: the experts modules, in layer order (each with `gate_up_proj` and `down_proj`).
        residency: the bookkeeper whose decisions this store executes.
        device: GPU to cache on.
        scratch_slots: GPU slots shared by all layers for experts that are needed but do not fit in a layer's cache
            (prefill overflow). They are streamed through in rounds of this size.
    """

    def __init__(
        self,
        experts: list[torch.nn.Module],
        residency: ExpertResidency,
        device: torch.device | str,
        scratch_slots: int = 16,
    ):
        self.device = torch.device(device)
        self.residency = residency
        self.layers = []
        for m, capacity in zip(experts, residency.capacity.tolist()):
            slots = LayerSlots(m.gate_up_proj.data, m.down_proj.data, capacity, self.device)
            # Hand the module its GPU slots right away: nothing references the original full weights any more, so
            # they are freed before the next layer is pinned and host RAM never holds two full copies.
            m.gate_up_proj = torch.nn.Parameter(slots.gpu_gate_up, requires_grad=False)
            m.down_proj = torch.nn.Parameter(slots.gpu_down, requires_grad=False)
            self.layers.append(slots)

        first = self.layers[0]
        self.scratch_slots = scratch_slots
        self.scratch_gate_up = torch.empty(
            (scratch_slots, *first.cpu_gate_up.shape[1:]), dtype=first.cpu_gate_up.dtype, device=self.device
        )
        self.scratch_down = torch.empty(
            (scratch_slots, *first.cpu_down.shape[1:]), dtype=first.cpu_down.dtype, device=self.device
        )

        is_cuda = self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(self.device) if is_cuda else None
        self.scratch_used = torch.cuda.Event() if is_cuda else None
        if self.scratch_used is not None:
            self.scratch_used.record()

        self.copies = [0] * len(self.layers)
        self.scratch_copies = [0] * len(self.layers)

    # -- copies ----------------------------------------------------------------------------------------------------

    def _copy(self, pairs, src_gate_up, src_down, dst_gate_up, dst_down, wait_for):
        """Copy experts `pairs = [(expert, slot), ...]` and make the current stream wait for them."""
        if not pairs:
            return
        if self.copy_stream is None:
            for expert, slot in pairs:
                dst_gate_up[slot].copy_(src_gate_up[expert])
                dst_down[slot].copy_(src_down[expert])
            return
        self.copy_stream.wait_event(wait_for)  # don't overwrite slots a queued kernel still reads
        with torch.cuda.stream(self.copy_stream):
            for expert, slot in pairs:
                dst_gate_up[slot].copy_(src_gate_up[expert], non_blocking=True)
                dst_down[slot].copy_(src_down[expert], non_blocking=True)
            done = torch.cuda.Event()
            done.record()
        torch.cuda.current_stream(self.device).wait_event(done)

    def load(self, layer: int, pairs: list[tuple[int, int]]) -> None:
        s = self.layers[layer]
        self._copy(pairs, s.cpu_gate_up, s.cpu_down, s.gpu_gate_up, s.gpu_down, s.used)
        self.copies[layer] += len(pairs)

    def load_scratch(self, layer: int, experts: list[int]) -> None:
        s = self.layers[layer]
        pairs = list(zip(experts, range(len(experts))))
        self._copy(pairs, s.cpu_gate_up, s.cpu_down, self.scratch_gate_up, self.scratch_down, self.scratch_used)
        self.scratch_copies[layer] += len(experts)

    def mark_used(self, layer: int, scratch: bool = False) -> None:
        """Record that the kernels just queued on the current stream read this layer's slots (or the scratch)."""
        event = self.scratch_used if scratch else self.layers[layer].used
        if event is not None:
            event.record()

    # -- residency -> slots ----------------------------------------------------------------------------------------

    def _assign(self, layer: int, evicted: list[int], admitted: list[int]) -> list[tuple[int, int]]:
        s = self.layers[layer]
        for expert in evicted:
            slot = s.slot_of_expert_host[expert]
            s.slot_of_expert_host[expert] = -1
            s.expert_of_slot[slot] = -1
            s.free_slots.append(slot)
        pairs = []
        for expert in admitted:
            slot = s.free_slots.pop()
            s.slot_of_expert_host[expert] = slot
            s.expert_of_slot[slot] = expert
            pairs.append((expert, slot))
        if evicted or admitted:
            s.slot_of_expert.copy_(torch.tensor(s.slot_of_expert_host, dtype=torch.long))
        return pairs

    def apply(self, layer: int, result: AccessResult) -> list[int]:
        """Make `layer`'s slots match `result`: free evicted slots, copy admitted experts in.

        Returns the bypassed experts, which the caller must stream through the scratch slots. This syncs once with
        the GPU, because the host has to know which experts to copy.
        """
        flags = torch.stack([result.admitted, result.evicted, result.bypassed]).cpu()
        admitted, evicted, bypassed = (f.nonzero().flatten().tolist() for f in flags)
        self.load(layer, self._assign(layer, evicted, admitted))
        return bypassed

    def sync_from_residency(self) -> None:
        """Rebuild every layer's slots from the current residency, e.g. after `ExpertResidency.reset(initial=...)`."""
        for layer, s in enumerate(self.layers):
            s.clear()
            experts = self.residency.residency(layer).nonzero().flatten().tolist()
            self.load(layer, self._assign(layer, [], experts))
        self.copies = [0] * len(self.layers)
        self.scratch_copies = [0] * len(self.layers)

    def check_consistency(self) -> None:
        """Assert that slots, maps and residency agree (for tests and debugging)."""
        for layer, s in enumerate(self.layers):
            resident = set(self.residency.residency(layer).nonzero().flatten().tolist())
            cached = {e for e in s.expert_of_slot if e >= 0}
            assert cached == resident, f"layer {layer}: slots hold {cached}, residency says {resident}"
            assert s.slot_of_expert.tolist() == s.slot_of_expert_host, f"layer {layer}: device slot map is stale"
            for slot, expert in enumerate(s.expert_of_slot):
                if expert >= 0:
                    assert s.slot_of_expert_host[expert] == slot

    def stats(self) -> dict:
        expert_bytes = self.layers[0].expert_bytes
        copies, scratch = sum(self.copies), sum(self.scratch_copies)
        return {
            "expert_bytes": expert_bytes,
            "copies": copies,
            "scratch_copies": scratch,
            "bytes_copied": (copies + scratch) * expert_bytes,
            "copies_per_layer": list(self.copies),
        }
