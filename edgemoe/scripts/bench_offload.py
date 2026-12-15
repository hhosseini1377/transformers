"""Benchmark a routing method on the real offloaded model: latency, cache misses and output quality.

Every method decodes the same reference answers (teacher-forced: the next input is always the reference token), so the
work per method is identical and each step gives the method's real next-token distribution under a live cache.

    # 1. once: the original routers, saving their distributions as the teacher (also the no-gate baseline)
    python -u edgemoe/scripts/bench_offload.py --capacity 64 --save-teacher --tag original
    # 2. each method against that teacher
    python -u edgemoe/scripts/bench_offload.py --capacity 64 --teacher outputs/runs/<original run>/teacher.pt \\
        --checkpoint outputs/runs/<run>/checkpoints/latest.pt --tag factored_lam0.5
    python -u edgemoe/scripts/bench_offload.py --capacity 64 --teacher ... --bias-file <logit_scales.json> \\
        --bias-lambda 0.5 --tag bias_lam0.5
    # reference speed with every expert on the GPU (no transfers)
    python -u edgemoe/scripts/bench_offload.py --mode simulated --capacity 64 --teacher ... --tag original_gpu

Results go to outputs/runs/benchmarks/<time>_bench_<tag>/: config.json, result.json, per_sequence.jsonl (and teacher.pt).
Offloaded mode needs one GPU and ~150 GB of host RAM; for clean latency numbers run nothing else on the node.
"""

import argparse
import json
from pathlib import Path

import torch

from moe_offload.cache.allocation import capacity_arg
from moe_offload.config import BenchConfig, load_train_config, results_dir
from moe_offload.patch import attach
from moe_offload.run import save_run
from moe_offload.train.baseline import BIAS_STATISTICS
from moe_offload.train.bench import run_benchmark
from moe_offload.train.data import SequenceDataset
from moe_offload.train.methods import (
    add_layer_sweep_args,
    check_method_args,
    configure_gates,
    gate_options,
    method_name,
)
from moe_offload.train.trainer import load_base_model


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, dataset, cache policy")
    parser.add_argument("--mode", default="offloaded", choices=["offloaded", "simulated"])
    parser.add_argument("--capacity", type=capacity_arg, default=64,
                        help="experts cached on the GPU per layer: an int, or an allocation file (allocate_capacity.py)")
    parser.add_argument("--scratch-slots", type=int, default=16)
    parser.add_argument("--checkpoint", help="trained gates (any gate type); omit for the original routers")
    parser.add_argument("--beta", type=float, help="constant bonus for cached experts")
    parser.add_argument("--bias-file", help="logit_scales.json from sweep_bias.py")
    parser.add_argument("--bias-lambda", type=float)
    parser.add_argument("--bias-stat", default="gap", choices=BIAS_STATISTICS)
    add_layer_sweep_args(parser)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num-sequences", type=int, default=20, help="measured sequences")
    parser.add_argument("--warmup", type=int, default=2, help="sequences decoded first, not measured")
    parser.add_argument("--new-tokens", type=int, default=256, help="answer tokens decoded per sequence (at most)")
    parser.add_argument("--teacher", help="teacher.pt from a run with --save-teacher (enables KL and agreement)")
    parser.add_argument("--save-teacher", action="store_true", help="save this run's distributions as the teacher")
    parser.add_argument("--teacher-top-k", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tag", help="name for the result directory")
    parser.add_argument("--router-weights", help="a checkpoint with fine-tuned router weights (train_remoe.py): copied "
                        "into the original routers, no gate attached")
    parser.add_argument("--decode-graphs", action="store_true",
                        help="run the gates' decode steps as CUDA graphs (needs gates: not the original routers)")
    args = parser.parse_args(argv)
    check_method_args(parser, args)
    if args.save_teacher and method_name(args) != "original":
        parser.error("--save-teacher needs the original routers (no --checkpoint, --beta or --bias-file)")
    if args.decode_graphs and gate_options(args) is None:
        parser.error("--decode-graphs applies to gates; the original routers (and --router-weights) have none")
    return args


def load_records(cfg, args):
    data = SequenceDataset(cfg.dataset, args.split, cfg.max_prompt_tokens, cfg.max_answer_tokens)
    records = [(prompt, answer[: args.new_tokens]) for prompt, answer in data.records]
    needed = args.warmup + args.num_sequences
    if len(records) < needed:
        raise ValueError(f"{args.split} has {len(records)} sequences, {needed} needed")
    return records[: args.warmup], records[args.warmup : needed]


def records_key(cfg, args) -> dict:
    """What the teacher file must match: the same sequences, truncated the same way."""
    return {
        "dataset": cfg.dataset,
        "split": args.split,
        "warmup": args.warmup,
        "num_sequences": args.num_sequences,
        "new_tokens": args.new_tokens,
        "max_prompt_tokens": cfg.max_prompt_tokens,
        "max_answer_tokens": cfg.max_answer_tokens,
    }


def load_model(cfg, args):
    if args.mode == "offloaded":
        from moe_offload.models import load_model as load_checkpoint

        model = load_checkpoint(cfg.model)  # on CPU; experts get pinned
        runtime = attach(
            model, args.capacity, mode="offloaded", policy=cfg.policy, device=args.device,
            scratch_slots=args.scratch_slots,
        )
    else:
        model = load_base_model(cfg.model, args.device)
        runtime = attach(model, args.capacity, mode="simulated", policy=cfg.policy)
    return model, runtime


def load_teacher(cfg, args):
    """The teacher's per-sequence distributions, checked to be from the same records; None without `--teacher`."""
    if not args.teacher:
        return None
    saved = torch.load(args.teacher, map_location="cpu", weights_only=False)
    if saved["records"] != records_key(cfg, args):
        raise ValueError(f"Teacher was made on {saved['records']}, this run uses {records_key(cfg, args)}")
    return saved["sequences"]


def benchmark_loaded(cfg, args, model, runtime, warmup, records, teacher):
    """Set the method's gates on an already loaded model, benchmark it and save the results. Returns
    `(run_dir, result)`. The cache and its statistics are reset first, so one loaded model can serve several runs."""
    scales = json.loads(Path(args.bias_file).read_text()) if args.bias_file else None
    layers = configure_gates(model, runtime, args, scales)
    config = model.generation_config
    eos = config.eos_token_id
    pad_id = config.pad_token_id if config.pad_token_id is not None else (eos[0] if isinstance(eos, list) else eos)

    for gate in runtime.gates or []:
        gate.graph_replays = 0
    summary, per_sequence, teacher_out = run_benchmark(
        model, runtime, records, pad_id, warmup, teacher=teacher,
        save_teacher_top_k=args.teacher_top_k if args.save_teacher else None,
    )

    method = method_name(args)
    capacities = runtime.residency.capacity.tolist()
    run_cfg = BenchConfig(
        model=cfg.model, dataset=cfg.dataset, split=args.split, mode=args.mode, capacity=args.capacity,
        policy=cfg.policy, scratch_slots=args.scratch_slots, method=method, gate=gate_options(args),
        checkpoint=args.checkpoint, beta=args.beta, bias_file=args.bias_file,
        bias_stat=args.bias_stat if args.bias_file else None, bias_lambda=args.bias_lambda,
        layer_sweep=args.layer_sweep, cmr_target=args.cmr_target,
        num_sequences=args.num_sequences, warmup=args.warmup, new_tokens=args.new_tokens, teacher=args.teacher,
        max_prompt_tokens=cfg.max_prompt_tokens, max_answer_tokens=cfg.max_answer_tokens, device=args.device,
        output_dir=results_dir(cfg.output_dir, "benchmarks"), decode_graphs=args.decode_graphs, capacities=capacities,
        router_weights=args.router_weights,
    )
    result = {"method": method, "mode": args.mode, "capacity": args.capacity, "capacities": capacities,
              "args": vars(args), **summary}
    if runtime.gates is not None:
        # decode steps that ran as a graph, over all gates and sequences (warm-up included): 0 means eager
        result["decode_graph_replays"] = sum(gate.graph_replays for gate in runtime.gates)
    if layers is not None:
        result["bias_layers"] = layers
    run_dir = save_run(run_cfg, result, tag=f"bench_{args.tag or method}")
    with open(run_dir / "per_sequence.jsonl", "w") as f:
        for seq in per_sequence:
            f.write(json.dumps(seq) + "\n")
    if args.save_teacher:
        torch.save({"records": records_key(cfg, args), "sequences": teacher_out}, run_dir / "teacher.pt")

    print(json.dumps({k: v for k, v in result.items() if k not in ("args",)}, indent=2, default=str))
    print(f"saved to {run_dir}", flush=True)
    return run_dir, result


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    warmup, records = load_records(cfg, args)
    teacher = load_teacher(cfg, args)
    model, runtime = load_model(cfg, args)
    return benchmark_loaded(cfg, args, model, runtime, warmup, records, teacher)[0]

if __name__ == "__main__":
    main()
