import pytest
import torch


@pytest.fixture
def torch_kernels(monkeypatch):
    """Without a GPU, make the Qwen3.5-MoE linear-attention layers use transformers' pure-PyTorch functions.

    `causal_conv1d` and `flash-linear-attention` are installed in the env but only run on CUDA; transformers picks
    them at import time, keeping the PyTorch reference as `__wrapped__`.
    """
    if torch.cuda.is_available():
        return
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as modeling

    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        fn = getattr(modeling, name, None)
        if fn is not None and hasattr(fn, "__wrapped__"):
            monkeypatch.setattr(modeling, name, fn.__wrapped__)
