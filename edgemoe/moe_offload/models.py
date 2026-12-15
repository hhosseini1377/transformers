"""Which model class, processor and output folder a checkpoint uses, so every script runs on any supported MoE model.

Supported: multimodal Qwen3.5/3.6 MoE checkpoints (`AutoModelForImageTextToText`, `AutoProcessor`) and text-only
causal LMs such as DeepSeek-V2-Lite (`AutoModelForCausalLM`, `AutoTokenizer`). A checkpoint counts as multimodal when
its config has a `vision_config`.

Runs of the default model (Qwen3.6-35B-A3B) keep their folders under outputs/runs/<category>; other models get
outputs/runs/<model tag>/<category> (see `model_tag` and `config.runs_dir`).
"""

import json
import re
from pathlib import Path


# the model whose runs live directly under outputs/runs/<category> (all runs before other models were added)
DEFAULT_MODEL_NAME = "Qwen3.6-35B-A3B"


def _config(model_path) -> dict:
    path = Path(model_path) / "config.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def is_multimodal(model_path) -> bool:
    """Whether the checkpoint is an image-text model (loaded with `AutoModelForImageTextToText`)."""
    return "vision_config" in _config(model_path)


def model_class(model_path):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    return AutoModelForImageTextToText if is_multimodal(model_path) else AutoModelForCausalLM


def load_model(model_path, device_map=None):
    """The checkpoint in its own dtype; `device_map=None` keeps it on the CPU."""
    kwargs = {"dtype": "auto"}
    if device_map is not None:
        kwargs["device_map"] = device_map
    return model_class(model_path).from_pretrained(model_path, **kwargs)


def load_processor(model_path):
    """`AutoProcessor` for multimodal checkpoints, `AutoTokenizer` otherwise. Both have `apply_chat_template`,
    `decode` and the special token ids the scripts use."""
    from transformers import AutoProcessor, AutoTokenizer

    return (AutoProcessor if is_multimodal(model_path) else AutoTokenizer).from_pretrained(model_path)


def tokenizer_of(processor):
    """The tokenizer behind a processor (or the tokenizer itself)."""
    return getattr(processor, "tokenizer", processor)


def model_tag(model_path) -> str:
    """Folder name for a model's runs: "" for the default model, else its folder name in snake case
    (`DeepSeek-V2-Lite-Chat` -> `deepseek_v2_lite_chat`)."""
    name = Path(str(model_path).rstrip("/")).name
    if name == DEFAULT_MODEL_NAME:
        return ""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")
