"""Where the time of one decode step goes in real offloading: eager against CUDA graphs (`moe_offload/decode_step.py`).

    python -u edgemoe/scripts/time_decode_step.py --config deepseek_train_gate --capacity 32 --theta 0.05 \
        --run <run folder with checkpoints/latest.pt and scorer.pt> --out result.json

Lets the model answer a few prompts greedily, the cache carried from one to the next, with
    original_lru   the original routers and LRU eviction (the runtime as it was; other routing, so other loads)
    off_grouped    our gate, θ rule and learned eviction, eager, with the runtime's default experts kernel (grouped_mm)
    off            the same with the batched_mm kernel, the one a graph can record
    split, joint   `off` as graphs: one per part / one for the whole decision plus one for the experts and the shared expert
The last three must write the same tokens and load the same experts; the script checks it.

Every mode runs twice: once plain, for the real time per token, and once with a GPU sync around every part, for the
breakdown. The syncs add time, so the parts sum to a bit more than the plain step; both totals are reported. `cpu` is the
part of each time before the closing sync: the CPU's own work (launching, Python).
"""

import argparse
import gc
import json
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from moe_offload.config import load_train_config
from moe_offload.decode_step import attach_decode_step
from moe_offload.experts import base_implementation
from moe_offload.models import load_model, load_processor, tokenizer_of
from moe_offload.patch import attach, attach_gate
from moe_offload.train.data import chat_prompt_ids
from moe_offload.train.trainer import checkpoint_gate_config, load_gate_checkpoint


MODES = ("off_grouped", "off", "split", "joint")
PROMPTS = [
    "Explain why the sky is blue in a few sentences.",
    "Write a Python function that returns the n-th Fibonacci number, and explain how it works.",
    "A train travels 60 km in 45 minutes. What is its average speed in km/h? Show your steps.",
    "Give me three tips for a job interview.",
]


class Timer:
    """Adds up the time of named parts, with a GPU sync before and after each. Nested parts are subtracted."""

    def __init__(self):
        self.total, self.cpu, self.calls = defaultdict(float), defaultdict(float), defaultdict(int)
        self.inner = []  # per open part: time of the parts inside it
        self.on = False

    @contextmanager
    def __call__(self, name: str):
        if not self.on:
            yield
            return
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.inner.append(0.0)
        yield
        launched = time.perf_counter()
        torch.cuda.synchronize()
        end = time.perf_counter()
        nested = self.inner.pop()
        self.total[name] += end - start - nested
        self.cpu[name] += max(launched - start - nested, 0.0)
        self.calls[name] += 1
        if self.inner:
            self.inner[-1] += end - start


def time_module(module, name: str, timer) -> list:
    """Hooks that time every call of `module` as the part `name`."""
    open_parts = []

    def before(*_):
        open_parts.append(timer(name))
        open_parts[-1].__enter__()

    def after(*_):
        open_parts.pop().__exit__(None, None, None)  # returns nothing: a hook's return value replaces the output

    return [module.register_forward_pre_hook(before), module.register_forward_hook(after)]


def moe_blocks(model, runtime) -> list:
    experts = {id(m) for m in runtime.experts}
    return [m for m in model.modules() if id(getattr(m, "experts", None)) in experts]


def time_modules(model, runtime, timer) -> list:
    """Hooks that time the attention blocks and the rest of every MoE block (the shared expert) as parts."""
    handles = []
    for name, module in model.named_modules():
        if name.endswith(("self_attn", "linear_attn")) and "visual" not in name:
            handles += time_module(module, "attention", timer)
    for block in moe_blocks(model, runtime):
        handles += time_module(block, "shared_expert", timer)
    return handles


@contextmanager
def original_parts(model, runtime, timer):
    """Time the parts of the runtime as it was (`offloaded_experts_forward`)."""
    residency, store, base = runtime.residency, runtime.store, runtime.base_forward
    handles = [h for block in moe_blocks(model, runtime) for h in time_module(block.gate, "gate", timer)]

    def wrap(function, name):
        def inner(*args, **kwargs):
            with timer(name):
                return function(*args, **kwargs)

        return inner

    residency.access, runtime.base_forward = wrap(residency.access, "evict"), wrap(base, "math")
    store.apply = wrap(store.apply, "read_slots_copy")
    try:
        yield
    finally:
        del residency.access, store.apply
        runtime.base_forward = base
        for handle in handles:
            handle.remove()


@torch.no_grad()
def answer(model, runtime, reset, prompts, new_tokens, eos, timer=None) -> dict:
    """Greedy answers to `prompts` from an empty cache. Decode steps only: wall time per token, loads per token."""
    reset()
    times, written, loads = [], [], []
    for ids in prompts:
        if timer:
            timer.on = False  # the prompt is not part of the breakdown
        out = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=True, logits_to_keep=1)
        token = out.logits[0, -1].argmax()
        answer_ids = [token.item()]
        before = runtime.residency.misses[1].sum().item()
        for i in range(new_tokens - 1):
            if answer_ids[-1] == eos:
                break
            torch.cuda.synchronize()
            if timer:
                timer.on = True
            start = time.perf_counter()
            out = model(
                input_ids=token.view(1, 1), past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1
            )
            token = out.logits[0, -1].argmax()
            answer_ids.append(token.item())  # the CPU waits for the token
            times.append(time.perf_counter() - start)
        written.append(answer_ids)
        loads.append((runtime.residency.misses[1].sum().item() - before) / max(len(answer_ids) - 1, 1))
    return {"times": times, "tokens": written, "loads": loads}


def measure(name, model, runtime, reset, prompts, args, eos, timer, parts=None) -> dict:
    answer(model, runtime, reset, prompts[:1], 8, eos)  # records the graphs, warms up
    plain = [answer(model, runtime, reset, prompts, args.new_tokens, eos) for _ in range(args.repeats)]
    handles = time_modules(model, runtime, timer)
    timer.__init__()
    with parts or nullcontext():
        timed = answer(model, runtime, reset, prompts, args.new_tokens, eos, timer)
    timer.on = False
    for handle in handles:
        handle.remove()
    assert all(r["tokens"] == plain[0]["tokens"] and r["loads"] == plain[0]["loads"] for r in (*plain, timed))
    steps = len(timed["times"])
    per_step = {
        part: {
            "ms": 1e3 * timer.total[part] / steps,
            "cpu_ms": 1e3 * timer.cpu[part] / steps,
            "calls": timer.calls[part] / steps,
        }
        for part in timer.total
    }
    step = 1e3 * statistics.mean(timed["times"])
    per_step["rest"] = {"ms": step - sum(p["ms"] for p in per_step.values()), "cpu_ms": 0.0, "calls": 1}
    result = {
        "ms_per_token": 1e3 * statistics.mean(t for r in plain for t in r["times"]),
        "ms_per_token_runs": [1e3 * statistics.mean(r["times"]) for r in plain],
        "ms_per_token_median": 1e3 * statistics.median(t for r in plain for t in r["times"]),
        "ms_per_token_with_syncs": step,
        "parts": per_step,
        "decode_steps": steps,
        "loads_per_token": plain[0]["loads"],
        "tokens": plain[0]["tokens"],
        "loads_mean": sum(r * (len(t) - 1) for r, t in zip(plain[0]["loads"], plain[0]["tokens"])) / steps,
    }
    print(
        f"\n== {name}: {result['ms_per_token']:.1f} ms/token (runs {[round(x, 1) for x in result['ms_per_token_runs']]}, "
        f"median {result['ms_per_token_median']:.1f}), {result['loads_mean']:.1f} loads/token, {steps} steps; with syncs "
        f"{step:.1f} ms:",
        flush=True,
    )
    for part, t in per_step.items():
        print(f"   {part:16s} {t['ms']:8.2f} ms   cpu {t['cpu_ms']:7.2f} ms   {t['calls']:5.0f} calls", flush=True)
    return result


def measure_all(model, runtime, prompts, args, eos) -> dict:
    """Every mode of the module docstring, on a model with a fresh offloaded runtime."""
    timer, results = Timer(), {}
    checkpoint = f"{args.run}/checkpoints/latest.pt"
    results["original_lru"] = measure(
        "original_lru", model, runtime, runtime.reset, prompts, args, eos, timer, original_parts(model, runtime, timer)
    )
    attach_gate(model, runtime, **checkpoint_gate_config(checkpoint))
    load_gate_checkpoint(runtime, checkpoint)
    model.to("cuda:0")
    steps = attach_decode_step(model, runtime, args.theta, f"{args.run}/scorer.pt", "off")
    steps.stage = timer
    for name in args.modes:
        graphs = name.split("_")[0]
        runtime.base_forward = base_implementation("grouped_mm" if name == "off_grouped" else "batched_mm")
        steps.set_graphs(graphs)
        gc.collect()
        torch.cuda.empty_cache()
        memory = torch.cuda.memory_reserved()
        results[name] = measure(name, model, runtime, steps.reset, prompts, args, eos, timer)
        torch.cuda.empty_cache()  # what stays reserved belongs to the graphs
        results[name]["graph_mib"] = (torch.cuda.memory_reserved() - memory) / 2**20
        runtime.store.check_consistency()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="deepseek_train_gate")
    parser.add_argument("--model", help="model folder, instead of the config's")
    parser.add_argument("--run", required=True, help="training run: checkpoints/latest.pt and scorer.pt")
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--theta", type=float, default=0.05)
    parser.add_argument("--new-tokens", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES, help="besides original_lru")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model_path = args.model or load_train_config(args.config).model
    processor = load_processor(model_path)
    tokenizer = tokenizer_of(processor)
    prompts = chat_prompt_ids(processor, PROMPTS, enable_thinking=False)
    start = time.perf_counter()
    model = load_model(model_path).eval()
    runtime = attach(model, args.capacity, mode="offloaded", policy="lru", device="cuda:0")
    print(
        f"{torch.cuda.get_device_name()}, loaded in {time.perf_counter() - start:.0f} s, "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on the GPU, expert "
        f"{runtime.store.layers[0].expert_bytes / 2**20:.1f} MiB",
        flush=True,
    )

    # one expert's copy alone, as the store does it
    slots, times = runtime.store.layers[0], []
    for expert in range(16):
        torch.cuda.synchronize()
        start = time.perf_counter()
        slots.gpu_gate_up[0].copy_(slots.cpu_gate_up[expert], non_blocking=True)
        slots.gpu_down[0].copy_(slots.cpu_down[expert], non_blocking=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    copy_ms = 1e3 * statistics.median(times)
    print(f"one expert copied alone: {copy_ms:.3f} ms = {slots.expert_bytes / copy_ms / 1e6:.1f} GB/s", flush=True)

    results = measure_all(model, runtime, prompts, args, tokenizer.eos_token_id)
    same = {
        g: results[g]["tokens"] == results["off"]["tokens"]
        and results[g]["loads_per_token"] == results["off"]["loads_per_token"]
        for g in ("split", "joint")
        if g in results and "off" in results
    }
    print(f"\nsame tokens and loads as eager: {same}")
    for prompt, ids in zip(PROMPTS, results[args.modes[-1]]["tokens"]):
        print(f"\n> {prompt}\n{tokenizer.decode(ids, skip_special_tokens=True)}")
    Path(args.out).write_text(
        json.dumps(
            {
                "args": vars(args),
                "gpu": torch.cuda.get_device_name(),
                "copy_ms": copy_ms,
                "same_as_eager": same,
                "prompts": PROMPTS,
                "results": results,
            },
            indent=1,
        )
    )
    if not all(same.values()):
        raise SystemExit("The graphs did not reproduce the eager run")


if __name__ == "__main__":
    main()
