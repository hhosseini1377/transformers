"""Real offloaded benchmark of every trained factored gate at one capacity, plus the original routers.

    python -u edgemoe/scripts/bench_factored_sweep.py --capacity 64
    python -u edgemoe/scripts/bench_factored_sweep.py --capacity 64 --dry-run      # only list what would run

Finds the finished factored-gate training runs at that capacity in outputs/runs/factored_lru (one per lambda: the newest if there
are several), then, with one loaded offloaded model:
1. the original routers: the no-gate baseline, saving the teacher (unless --teacher gives one);
2. each lambda's latest checkpoint against that teacher.
Every run is a normal bench_offload.py result (outputs/runs/benchmarks/<time>_bench_<tag>/), and a summary table goes to
outputs/runs/benchmarks/<time>_bench_sweep_cap<C>/summary.json (cap-<allocation name> for
an allocation file). Runs go one after another, so they never compete for the
CPU-GPU link; keep the node otherwise idle for clean latency numbers.
"""

import argparse
import dataclasses
import gc
import json
from datetime import datetime
from pathlib import Path

import bench_offload as bench
import torch

from moe_offload.cache.allocation import capacity_arg, capacity_name, same_capacity
from moe_offload.config import load_train_config, results_dir


def find_factored_runs(runs_dir: Path, capacity, lambdas: list[float] | None = None) -> list[tuple[float, Path]]:
    """Finished factored-gate training runs at `capacity` with a `latest.pt`, as `(lambda, run dir)`, one per lambda
    (the newest), sorted by lambda. `capacity` is an int or an allocation file; runs match when their per-layer
    capacities are the same."""
    found = {}
    for run in sorted(Path(runs_dir).glob("*_train_*")):
        config_path, metrics_path = run / "config.json", run / "metrics.jsonl"
        checkpoint = run / "checkpoints" / "latest.pt"
        if not (config_path.exists() and metrics_path.exists() and checkpoint.exists()):
            continue
        cfg = json.loads(config_path.read_text())["config"]
        if cfg.get("gate_type") != "factored":
            continue
        if cfg.get("eviction_scorer") or cfg.get("init_checkpoint"):
            continue  # trained for the learned eviction policy (joint_gate_eviction.sbatch), not the runtime's LRU
        trained = json.loads(config_path.read_text()).get("capacities", cfg.get("capacity"))
        try:
            if not same_capacity(trained, capacity):
                continue
        except (OSError, ValueError, TypeError):
            continue  # e.g. an allocation file that no longer exists
        lines = [line for line in open(metrics_path) if line.strip()]
        if not lines or json.loads(lines[-1])["step"] < cfg["steps"]:
            continue  # unfinished
        lam = cfg["lam"]
        if lambdas is None or lam in lambdas:
            found[lam] = run  # runs are sorted by name (start time), so the newest wins
    return sorted(found.items())


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, dataset, cache policy")
    parser.add_argument("--capacity", type=capacity_arg, default=64, help="an int, or an allocation file")
    parser.add_argument("--runs-dir", help="where the training runs are; default: output_dir of the config")
    parser.add_argument("--lambdas", type=float, nargs="+", help="only these lambdas (default: every one found)")
    parser.add_argument("--teacher", help="an existing teacher.pt for the same records; default: make one")
    parser.add_argument("--num-sequences", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--scratch-slots", type=int, default=16)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", help="where the results go; default: output_dir of the config")
    parser.add_argument("--decode-graphs", action="store_true", help="the gates' decode steps as CUDA graphs")
    parser.add_argument("--dry-run", action="store_true", help="list the runs that would be benchmarked, then stop")
    return parser.parse_args(argv)


def bench_args(args, **extra) -> argparse.Namespace:
    """bench_offload.py arguments for one run of the sweep."""
    argv = [
        "--config", args.config, "--mode", "offloaded", "--capacity", str(args.capacity),
        "--scratch-slots", str(args.scratch_slots), "--split", args.split,
        "--num-sequences", str(args.num_sequences), "--warmup", str(args.warmup),
        "--new-tokens", str(args.new_tokens), "--device", args.device,
    ]
    for key, value in extra.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return bench.parse_args(argv)


def summary_row(label: str, lam, run_dir: Path, result: dict) -> dict:
    latency, cache, quality = result["latency"], result["cache"], result["quality"]
    return {
        "method": label,
        "lam": lam,
        "run_dir": str(run_dir),
        "decode_tokens_per_s": latency["decode_tokens_per_s"],
        "decode_ms_per_token_p50": latency["decode_ms_per_token_p50"],
        "ttft_ms_p50": latency["ttft_ms_p50"],
        "decode_miss_rate": cache["decode_miss_rate"],
        "mib_copied_per_token": cache.get("mib_copied_per_token"),
        "perplexity_ratio": quality.get("perplexity_ratio"),
        "kl_per_token": quality.get("kl_per_token"),
        "top1_agreement": quality.get("top1_agreement"),
    }


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    runs_dir = Path(args.runs_dir or cfg.output_dir)
    if args.output_dir:
        cfg = dataclasses.replace(cfg, output_dir=args.output_dir)
    runs = find_factored_runs(runs_dir, args.capacity, args.lambdas)
    print(f"factored runs at capacity {args.capacity}:", flush=True)
    for lam, run in runs:
        print(f"  lambda {lam}: {run.name}", flush=True)
    if not runs:
        raise SystemExit(f"No finished factored runs at capacity {args.capacity} in {runs_dir}")
    if args.dry_run:
        return None

    first = bench_args(args, tag=f"original_{capacity_name(args.capacity)}",
                       **({"teacher": args.teacher} if args.teacher else {"save_teacher": True}))
    warmup, records = bench.load_records(cfg, first)
    model, runtime = bench.load_model(cfg, first)

    # 1. original routers (before any gate replaces them): the baseline, and the teacher
    run_dir, result = bench.benchmark_loaded(cfg, first, model, runtime, warmup, records,
                                             bench.load_teacher(cfg, first))
    teacher_path = args.teacher or str(run_dir / "teacher.pt")
    rows = [summary_row("original", None, run_dir, result)]

    # 2. each lambda, swapping only the gate weights on the same loaded model
    for lam, run in runs:
        graphs = {"decode_graphs": True} if args.decode_graphs else {}
        suffix = "_graphs" if args.decode_graphs else ""
        run_args = bench_args(args, checkpoint=run / "checkpoints" / "latest.pt", teacher=teacher_path,
                              tag=f"factored_lam{lam}_{capacity_name(args.capacity)}{suffix}", **graphs)
        teacher = bench.load_teacher(cfg, run_args)
        try:
            run_dir, result = bench.benchmark_loaded(cfg, run_args, model, runtime, warmup, records, teacher)
        except ValueError as error:
            if "already has gates" not in str(error):
                raise
            # a checkpoint with a differently configured gate: start again from a fresh model
            print(f"reloading the model for lambda {lam}: {error}", flush=True)
            del model, runtime
            gc.collect()
            torch.cuda.empty_cache()
            model, runtime = bench.load_model(cfg, run_args)
            run_dir, result = bench.benchmark_loaded(cfg, run_args, model, runtime, warmup, records, teacher)
        rows.append(summary_row("factored", lam, run_dir, result))

    out = Path(results_dir(cfg.output_dir, "benchmarks")) / (
        f"{datetime.now():%Y%m%d-%H%M%S}_bench_sweep_{capacity_name(args.capacity)}")
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps({"args": vars(args), "teacher": teacher_path, "runs": rows}, indent=2))
    print(f"\n{'method':10s} {'lambda':>6s} {'tok/s':>7s} {'ms/tok':>7s} {'miss':>7s} {'MiB/tok':>8s} "
          f"{'ppl ratio':>9s} {'KL':>7s} {'top-1':>6s}")
    for r in rows:
        def show(value, fmt):
            return format(value, fmt) if value is not None else "-".rjust(int(fmt.split(".")[0].rstrip("fg")))
        print(f"{r['method']:10s} {show(r['lam'], '6g'):>6s} {show(r['decode_tokens_per_s'], '7.2f')} "
              f"{show(r['decode_ms_per_token_p50'], '7.1f')} {show(r['decode_miss_rate'], '7.4f')} "
              f"{show(r['mib_copied_per_token'], '8.1f')} {show(r['perplexity_ratio'], '9.4f')} "
              f"{show(r['kl_per_token'], '7.4f')} {show(r['top1_agreement'], '6.3f')}")
    print(f"summary: {out / 'summary.json'}")
    return out


if __name__ == "__main__":
    main()
