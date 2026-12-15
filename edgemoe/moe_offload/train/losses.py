"""Training losses for the cache-aware gates: KL to the original model and expected miss mass.

Positions: for a sequence of `T = prompt + answer` tokens,
- the logits at positions `prompt-1 .. T-2` predict the answer tokens (the KL is taken there, or on all positions),
- the tokens at positions `prompt .. T-1` are routed during decoding at inference (the miss term is taken there);
  prompt tokens are routed in one prefill pass, which training does not try to optimize.
"""

import torch
import torch.nn.functional as F


def kl_per_position(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) per position, in nats. Both `[positions, vocab]`; computed in fp32."""
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.float(), dim=-1)
    return F.kl_div(student, teacher, log_target=True, reduction="none").sum(-1)


def expected_miss(
    record: dict, masks: torch.Tensor, positions: torch.Tensor, top_m: int | None = None
) -> torch.Tensor:
    """Mean over layers and `positions` of the router probability on non-resident experts.

    Args:
        record: `{layer: {"logits": [T, E], ...}}` from `OffloadRuntime.recording()`.
        masks: `[L, T, E]` bool residency each token's gate saw.
        positions: `[T]` bool, which token positions count.
        top_m: if set, only the `top_m` experts with the highest logits count, and the result is the share of their
            (renormalized) probability on non-resident experts. That keeps the loss on the experts where swaps
            happen instead of the long tail of experts that are never selected.
    Differentiable in the router logits; this is the latency term of the loss.
    """
    per_layer = []
    for layer in range(masks.shape[0]):
        logits = record[layer]["logits"].float()
        uncached = ~masks[layer].to(logits.device)
        if top_m is None:
            probs = F.softmax(logits, dim=-1)
        else:
            top_logits, top_idx = logits.topk(top_m, dim=-1)
            probs = F.softmax(top_logits, dim=-1)
            uncached = uncached.expand_as(logits).gather(-1, top_idx)
        selected = positions.to(probs.device)
        per_layer.append(((probs * uncached.to(probs.dtype)).sum(-1)[selected]).mean().to(masks.device))
    return torch.stack(per_layer).mean()


@torch.no_grad()
def counted_miss(record: dict, masks: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Per-layer fraction of selected (top-k) experts that were not resident, over `positions`: the real miss rate
    of these routing decisions under these masks. `[L]`, for logging (not differentiable)."""
    rates = []
    for layer in range(masks.shape[0]):
        indices = record[layer]["indices"]
        resident = masks[layer].to(indices.device).gather(-1, indices)  # [T, k]
        selected = positions.to(indices.device)
        rates.append((~resident[selected]).float().mean().to(masks.device))
    return torch.stack(rates)
