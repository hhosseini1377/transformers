"""Per-layer validation for the fixed-bias baseline: like the training validation, but keeping each layer's miss rate.

The definitions match `GateTrainer.evaluate` (answer positions, replayed per-token cache masks from a fresh stream that
carries over between sequences, KL to the original routers), so results can be plotted next to trained runs.
"""

import torch

from .losses import counted_miss, kl_per_position
from .replay import CacheReplay, replayed_masks


@torch.no_grad()
def evaluate_per_layer(model, runtime, dataset, num_sequences: int, iterations: int = 1) -> dict:
    """`counted_miss` (mean), `counted_miss_per_layer` ([L]) and `kl`, averaged over the first `num_sequences`."""
    model.eval()
    residency = runtime.residency
    replay = CacheReplay(
        residency.num_layers, residency.num_experts, residency.capacity.tolist(), policy=residency.policy.name
    )
    per_layer = torch.zeros(residency.num_layers)
    kl_total, used = 0.0, min(num_sequences, len(dataset))
    for index in range(used):
        input_ids, prompt_len = dataset[index]
        input_ids = input_ids.to(model.device)
        num_tokens = input_ids.shape[1]
        keep = num_tokens - prompt_len + 1  # positions prompt-1 .. T-1; the last one predicts beyond the answer
        positions = torch.zeros(num_tokens, dtype=torch.bool)
        positions[prompt_len:] = True

        masks, replayed = replayed_masks(model, runtime, input_ids, prompt_len, replay, iterations)
        with runtime.teacher_mode():
            teacher = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep).logits[0, :-1]
        with runtime.mask_mode(masks), runtime.recording() as record:
            student = model(input_ids=input_ids, use_cache=False, logits_to_keep=keep).logits[0, :-1]
        replay.commit(replayed)
        kl_total += kl_per_position(student, teacher.to(student.device)).mean().item()
        per_layer += counted_miss(record, masks, positions).cpu()
    per_layer /= used
    return {
        "counted_miss": per_layer.mean().item(),
        "counted_miss_per_layer": per_layer.tolist(),
        "kl": kl_total / used,
        "sequences": used,
    }
