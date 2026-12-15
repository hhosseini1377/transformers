"""One generation code path for every setup (baseline, offloaded, ...): they differ only in how the model loads."""

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerBase

from .config import REPO_ROOT, EvalConfig, RunConfig


def build_inputs(processor, cfg: RunConfig, device) -> dict:
    content = cfg.prompt if isinstance(processor, PreTrainedTokenizerBase) else [{"type": "text", "text": cfg.prompt}]
    messages = [{"role": "user", "content": content}]
    return processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=cfg.enable_thinking,
    ).to(device)


def run_generation(model, processor, cfg: RunConfig, runtime=None) -> dict:
    """Generate `cfg.new_tokens` tokens for `cfg.prompt` and time it.

    With a `runtime` (offloaded or simulated cache), the cache and its statistics are reset first and the cache
    statistics are included in the result.
    """
    inputs = build_inputs(processor, cfg, model.device)
    prompt_tokens = inputs["input_ids"].shape[1]

    if runtime is not None:
        runtime.reset()
    torch.manual_seed(cfg.seed)
    cuda = torch.cuda.is_available()

    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(**inputs, max_new_tokens=cfg.new_tokens, do_sample=cfg.do_sample)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0

    new_tokens = out.shape[1] - prompt_tokens
    result = {
        "text": processor.decode(out[0, prompt_tokens:], skip_special_tokens=True),
        "prompt_tokens": prompt_tokens,
        "new_tokens": new_tokens,
        "seconds": seconds,
        "tokens_per_s": new_tokens / seconds,
        "max_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
    }
    if runtime is not None:
        result["cache"] = runtime.stats()
    return result


def print_result(result: dict) -> None:
    print(result["text"])
    print()
    cache = result.get("cache")
    if cache is not None:
        for phase in ("prefill", "decode"):
            s = cache[phase]
            print(f"{phase}: miss rate {s['miss_rate']:.3f} ({s['misses']} misses, {s['bypasses']} bypassed)")
        if "store" in cache:
            print(f"copied {cache['store']['bytes_copied'] / 2**30:.2f} GiB")
    print(
        f"{result['new_tokens']} tokens in {result['seconds']:.1f}s "
        f"({result['tokens_per_s']:.2f} tok/s, prefill included)"
    )


def git_state() -> dict:
    """Commit of this repo (the transformers fork, which also holds edgemoe/) and whether it had local changes."""

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {
        "commit": commit.strip() if commit else None,
        "branch": (git("rev-parse", "--abbrev-ref", "HEAD") or "").strip() or None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


def save_run(cfg: RunConfig | EvalConfig, result: dict, tag: str) -> Path:
    """Write `config.json` and `result.json` to `<cfg.output_dir>/<timestamp>_<tag>/` and return that directory."""
    base = Path(cfg.output_dir) / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    run_dir, n = base, 1
    while run_dir.exists():  # two runs with the same tag within one second
        n += 1
        run_dir = base.with_name(f"{base.name}_{n}")
    run_dir.mkdir(parents=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump({"tag": tag, "config": cfg.to_dict(), "git": git_state()}, f, indent=2)
    with open(run_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    return run_dir
