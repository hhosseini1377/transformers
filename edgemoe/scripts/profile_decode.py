"""Profile decode steps of the offloaded model: where the time of one token goes.

    python -u edgemoe/scripts/profile_decode.py --capacity 64                      # original routers
    python -u edgemoe/scripts/profile_decode.py --capacity 64 --checkpoint <run>/checkpoints/latest.pt --decode-graphs
    python -u edgemoe/scripts/profile_decode.py --mode simulated                   # all experts on the GPU

Loads the model like bench_offload.py, prefills one val prompt and decodes `--warmup` tokens (teacher-forced, with a
plain `model(...)` loop and the KV cache, no `generate`), then profiles `--steps` more decode steps. Each part of a
layer is wrapped in a labelled profiler region from outside (no runtime code changes):
    gate          the router / cache-aware gate (one CUDA graph replay with --decode-graphs)
    access        ExpertResidency.access (the cache decision, on the GPU)
    store_apply   ExpertStore.apply (the GPU->CPU sync, slot assignment, issuing the copies)
    expert_math   the experts kernel (grouped_mm) on the slot buffers
    moe_other     the rest of each MoE block (shared expert, routing glue)
    attention     full-attention and linear-attention blocks
and the whole step as `step`. Reports, per region and per decode step: host time spent inside it (own: without the
nested labelled regions), kernel launches and synchronizing CUDA calls made in it, and GPU time; plus the step's wall
time measured without the profiler. Writes outputs/profiles/<time>_
<tag>/ (summary.json, table.txt, trace.json for chrome://tracing or Perfetto).
"""

import argparse
import json
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from moe_offload.cache.allocation import capacity_arg
from moe_offload.config import REPO_ROOT, load_train_config
from moe_offload.patch import attach, attach_gate
from moe_offload.train.data import SequenceDataset
from moe_offload.train.trainer import checkpoint_gate_config, load_base_model, load_gate_checkpoint


REGIONS = ("gate", "access", "store_apply", "expert_math", "moe_other", "attention")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate")
    parser.add_argument("--mode", default="offloaded", choices=["offloaded", "simulated"])
    parser.add_argument("--capacity", type=capacity_arg, default=64)
    parser.add_argument("--scratch-slots", type=int, default=16)
    parser.add_argument("--checkpoint", help="trained gates; omit for the original routers")
    parser.add_argument("--decode-graphs", action="store_true")
    parser.add_argument("--sequence", type=int, default=0, help="val sequence used")
    parser.add_argument("--warmup", type=int, default=32, help="decode steps before profiling")
    parser.add_argument("--steps", type=int, default=8, help="decode steps profiled")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tag")
    return parser.parse_args(argv)


def load(cfg, args):
    if args.mode == "offloaded":
        from moe_offload.models import load_model as load_checkpoint

        model = load_checkpoint(cfg.model)
        runtime = attach(model, args.capacity, mode="offloaded", policy=cfg.policy, device=args.device,
                         scratch_slots=args.scratch_slots)
    else:
        model = load_base_model(cfg.model, args.device)
        runtime = attach(model, args.capacity, mode="simulated", policy=cfg.policy)
    if args.checkpoint:
        attach_gate(model, runtime, decode_graphs=args.decode_graphs, **checkpoint_gate_config(args.checkpoint))
        load_gate_checkpoint(runtime, args.checkpoint)
    return model.eval(), runtime


@contextmanager
def wrapped(obj, name: str, label: str):
    """Temporarily wrap `obj.name` (a function or method) in a profiler region."""
    original = getattr(obj, name)

    def inner(*a, **k):
        with record_function(label):
            return original(*a, **k)

    setattr(obj, name, inner)
    try:
        yield
    finally:
        setattr(obj, name, original)


def region_hooks(model, runtime):
    """Forward pre/post hooks that open and close profiler regions on the model's blocks."""
    handles = []

    def add(module, label):
        state = {}

        def pre(mod, args):
            state["r"] = record_function(label)
            state["r"].__enter__()

        def post(mod, args, out):
            state.pop("r").__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post))

    experts = {id(m) for m in runtime.experts}
    for name, module in model.named_modules():
        if name.endswith(("self_attn", "linear_attn")):
            add(module, "attention")
        elif hasattr(module, "experts") and id(module.experts) in experts:
            add(module, "moe_other")  # the whole MoE block; nested regions are subtracted later
            add(module.gate, "gate")
    return handles


LAUNCHES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch", "cudaMemcpyAsync",
            "cudaStreamSynchronize", "cudaEventSynchronize", "cudaMemcpy")


def region_times(prof, steps: int) -> dict:
    """Per region and decode step: CPU time inside it (inclusive of nested regions, and their `own` time with the
    nested labelled regions removed), CUDA API calls launched directly in it (innermost region), and GPU time."""
    events = list(prof.events())
    labelled = [e for e in events if e.name in REGIONS or e.name == "step"]
    out = {}
    for name in (*REGIONS, "step"):
        evs = [e for e in labelled if e.name == name]
        gpu = sum(e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total for e in evs)
        out[name] = {"calls": len(evs) / steps, "cpu_ms_incl": sum(e.cpu_time_total for e in evs) / 1e3 / steps,
                     "gpu_ms": gpu / 1e3 / steps, "api_calls": 0.0, "launches": 0.0, "graph_launches": 0.0,
                     "syncs": 0.0}
    # own CPU time: the block regions contain the others
    nested = {"moe_other": ("gate", "access", "store_apply", "expert_math"), "step": ("moe_other", "attention")}
    for name, inner in nested.items():
        out[name]["cpu_ms_own"] = out[name]["cpu_ms_incl"] - sum(out[i]["cpu_ms_incl"] for i in inner)
    for name in REGIONS:
        out[name].setdefault("cpu_ms_own", out[name]["cpu_ms_incl"])
    intervals = sorted(((e.time_range.start, e.time_range.end, e.name) for e in labelled), key=lambda x: x[1] - x[0])
    for e in events:
        if e.name not in LAUNCHES:
            continue
        t = e.time_range.start
        region = next((name for start, end, name in intervals if start <= t <= end), None)
        if region is None:
            continue
        out[region]["api_calls"] += 1 / steps
        if "Launch" in e.name:
            out[region]["launches"] += 1 / steps
        if e.name == "cudaGraphLaunch":
            out[region]["graph_launches"] += 1 / steps
        if "Synchronize" in e.name or e.name == "cudaMemcpy":
            out[region]["syncs"] += 1 / steps
    return out


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    tag = args.tag or ("original" if not args.checkpoint else "gate") + f"_{args.mode}"
    out = REPO_ROOT / "outputs" / "profiles" / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}"
    out.mkdir(parents=True)
    model, runtime = load(cfg, args)
    data = SequenceDataset(cfg.dataset, "val", cfg.max_prompt_tokens, cfg.max_answer_tokens)
    input_ids, prompt_len = data[args.sequence]
    input_ids = input_ids.to(args.device)
    needed = args.warmup + args.steps
    if input_ids.shape[1] - prompt_len < needed:
        raise SystemExit(f"Sequence {args.sequence} has fewer than {needed} answer tokens")

    with torch.no_grad():
        result = model(input_ids=input_ids[:, :prompt_len], use_cache=True)
        past = result.past_key_values
        position = prompt_len

        def step():
            nonlocal past, position
            token = input_ids[:, position : position + 1]
            result = model(input_ids=token, past_key_values=past, use_cache=True)
            past = result.past_key_values
            position += 1
            return result.logits[:, -1].argmax(-1).item()  # the host waits for the token, as generate does

        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()

        # plain timing first (no profiler overhead)
        walls = []
        for _ in range(args.steps):
            t0 = time.perf_counter()
            step()
            walls.append((time.perf_counter() - t0) * 1e3)

        handles = region_hooks(model, runtime)
        with wrapped(runtime.residency, "access", "access"), \
                wrapped(runtime, "base_forward", "expert_math"), \
                (wrapped(runtime.store, "apply", "store_apply") if runtime.store is not None else _null()):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(args.steps):
                    with record_function("step"):
                        step()
                torch.cuda.synchronize()
        for h in handles:
            h.remove()

    regions = region_times(prof, args.steps)
    prof.export_chrome_trace(str(out / "trace.json"))
    table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=40)
    (out / "table.txt").write_text(table)
    summary = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "decode_ms_per_step_unprofiled": sorted(walls)[len(walls) // 2],
        "regions_per_step": regions,
        "moe_layers": len(runtime.experts),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\ndecode step (no profiler, median of {args.steps}): {summary['decode_ms_per_step_unprofiled']:.1f} ms")
    print(f"{'region':14s}{'calls':>7s}{'CPU ms own':>12s}{'CPU ms incl':>13s}{'launches':>10s}{'syncs':>7s}"
          f"{'GPU ms':>9s}")
    for name in ("step", *REGIONS):
        r = regions[name]
        print(f"{name:14s}{r['calls']:7.0f}{r['cpu_ms_own']:12.2f}{r['cpu_ms_incl']:13.2f}{r['launches']:10.0f}"
              f"{r['syncs']:7.0f}{r['gpu_ms']:9.2f}")
    print("(step own = embeddings, norms, final head, Python and cache glue outside the labelled blocks)")
    print(f"\nsaved to {out}")


@contextmanager
def _null():
    yield


if __name__ == "__main__":
    main()
