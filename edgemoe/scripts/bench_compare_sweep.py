"""Real offloaded benchmark of the original routers, the training-free bias baseline and the trained factored gates,
all on one node with one loaded model, so their latencies are comparable.

    python -u edgemoe/scripts/bench_compare_sweep.py --capacity 64 --bias-lambdas 0.1 0.2 0.5 0.7 1.0 \\
        --bias-file outputs/runs/baselines/<time>_bias_cap64/logit_scales.json --teacher <original run>/teacher.pt --decode-graphs

Order: the original routers (the latency reference; saves the teacher unless --teacher), the bias baseline at each
lambda (linear gates with a fixed per-layer bonus, `sweep_bias.py`), then every finished factored-gate training run at
that capacity (as in `bench_factored_sweep.py`; `--no-factored` skips them), then each `--remoe-runs` checkpoint
(fine-tuned router weights loaded into the plain routers, no gate; on a freshly loaded model). Each run is a normal bench_offload.py
result; the summary goes to outputs/runs/benchmarks/<time>_bench_compare_cap<C>_<host>/summary.json. Runs go one after another, so
they never compete for the CPU-GPU link.
"""

import argparse
import dataclasses
import gc
import json
import socket
from datetime import datetime
from pathlib import Path

import bench_factored_sweep as sweep
import bench_offload as bench
import torch

from moe_offload.cache.allocation import capacity_arg, capacity_name
from moe_offload.config import load_train_config, results_dir
from moe_offload.train.baseline import BIAS_STATISTICS


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, dataset, cache policy")
    parser.add_argument("--capacity", type=capacity_arg, default=64, help="an int, or an allocation file")
    parser.add_argument("--bias-file", required=True, help="logit_scales.json from sweep_bias.py at this capacity")
    parser.add_argument("--bias-stat", default="gap", choices=BIAS_STATISTICS)
    parser.add_argument("--bias-lambdas", type=float, nargs="+", required=True)
    parser.add_argument("--no-factored", action="store_true", help="skip the trained factored gates")
    parser.add_argument("--lambdas", type=float, nargs="+", help="factored runs: only these lambdas")
    parser.add_argument("--remoe-runs", nargs="*", default=[], help="ReMoE run directories (train_remoe.py)")
    parser.add_argument("--runs-dir", help="where the training runs are; default: output_dir of the config")
    parser.add_argument("--output-dir", help="where the results go; default: output_dir of the config")
    parser.add_argument("--teacher", help="an existing teacher.pt for the same records; default: make one")
    parser.add_argument("--num-sequences", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--scratch-slots", type=int, default=16)
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--decode-graphs", action="store_true", help="the gates' decode steps as CUDA graphs")
    parser.add_argument("--dry-run", action="store_true", help="list the runs, then stop")
    return parser.parse_args(argv)


def summary_row(label, lam, run_dir, result) -> dict:
    row = sweep.summary_row(label, lam, run_dir, result)
    row["ttft_ms_p50"] = result["latency"]["ttft_ms_p50"]
    row["decode_misses_per_token"] = result["cache"]["decode_misses_per_token"]
    return row


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    runs_dir = Path(args.runs_dir or cfg.output_dir)
    if args.output_dir:
        cfg = dataclasses.replace(cfg, output_dir=args.output_dir)
    cap = capacity_name(args.capacity)
    factored = [] if args.no_factored else sweep.find_factored_runs(runs_dir, args.capacity, args.lambdas)
    suffix = "_graphs" if args.decode_graphs else ""
    graphs = {"decode_graphs": True} if args.decode_graphs else {}
    host = socket.gethostname().split(".")[0]
    out = Path(results_dir(cfg.output_dir, "benchmarks")) / f"{datetime.now():%Y%m%d-%H%M%S}_bench_compare_{cap}_{host}"
    print(f"host {host}; bias ({args.bias_stat}) lambdas {args.bias_lambdas}; factored "
          f"{[lam for lam, _ in factored]}; remoe {[Path(r).name for r in args.remoe_runs]}", flush=True)
    if args.dry_run:
        return None

    first = sweep.bench_args(args, tag=f"original_{cap}_{host}",
                             **({"teacher": args.teacher} if args.teacher else {"save_teacher": True}))
    warmup, records = bench.load_records(cfg, first)
    model, runtime = bench.load_model(cfg, first)

    run_dir, result = bench.benchmark_loaded(cfg, first, model, runtime, warmup, records,
                                             bench.load_teacher(cfg, first))
    teacher_path = args.teacher or str(run_dir / "teacher.pt")
    rows = [summary_row("original", None, run_dir, result)]

    plan = [("bias", lam, {"bias_file": args.bias_file, "bias_stat": args.bias_stat, "bias_lambda": lam,
                           "tag": f"bias_{args.bias_stat}_lam{lam}_{cap}{suffix}_{host}"})
            for lam in args.bias_lambdas]
    plan += [("factored", lam, {"checkpoint": run / "checkpoints" / "latest.pt",
                                "tag": f"factored_lam{lam}_{cap}{suffix}_{host}"}) for lam, run in factored]
    for run in args.remoe_runs:
        name = Path(run).name.split("_", 1)[1]  # remoe_reuse<r>_kl<k>
        plan.append(("remoe", name, {"router_weights": str(Path(run) / "checkpoints" / "latest.pt"),
                                     "tag": f"{name}_{cap}_{host}"}))
    for label, lam, extra in plan:
        run_args = sweep.bench_args(args, teacher=teacher_path, **extra, **({} if label == "remoe" else graphs))
        teacher = bench.load_teacher(cfg, run_args)
        reload = None
        if label == "remoe" and runtime.gates is not None:
            reload = "ReMoE needs the plain routers"  # the gates replaced them; their weights are set on a fresh model
        try:
            if reload is not None:
                raise ValueError("already has gates")
            run_dir, result = bench.benchmark_loaded(cfg, run_args, model, runtime, warmup, records, teacher)
        except ValueError as error:
            if "already has gates" not in str(error):
                raise
            reload = reload or str(error)
        if reload is not None:
            # outside the except block: the exception's traceback holds the old model, whose GPU memory must be free
            # before the new one loads (two copies do not fit on a 40 GB GPU)
            print(f"reloading the model for {label} {lam}: {reload}", flush=True)
            del model, runtime
            gc.collect()
            torch.cuda.empty_cache()
            model, runtime = bench.load_model(cfg, run_args)
            run_dir, result = bench.benchmark_loaded(cfg, run_args, model, runtime, warmup, records, teacher)
        rows.append(summary_row(label, lam, run_dir, result))
        print(json.dumps(rows[-1]), flush=True)

        out.mkdir(parents=True, exist_ok=True)  # rewritten after every run, so partial results survive
        (out / "summary.json").write_text(json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "host": host, "teacher": teacher_path,
             "runs": rows}, indent=2))

    print(f"\n{'method':9s} {'lambda':>6s} {'ms/tok':>7s} {'TTFT':>6s} {'miss':>7s} {'ppl ratio':>9s} {'KL':>7s}")
    for r in rows:
        def show(value, fmt):
            return format(value, fmt) if value is not None else "-"
        print(f"{r['method']:9s} {show(r['lam'], 'g'):>6s} {show(r['decode_ms_per_token_p50'], '.1f'):>7s} "
              f"{show(r['ttft_ms_p50'], '.0f'):>6s} {show(r['decode_miss_rate'], '.4f'):>7s} "
              f"{show(r['perplexity_ratio'], '.4f'):>9s} {show(r['kl_per_token'], '.4f'):>7s}")
    return rows


if __name__ == "__main__":
    main()
