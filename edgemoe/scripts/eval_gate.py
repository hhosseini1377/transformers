"""Evaluate gates with real generation and a live (simulated) cache, at one or more capacities.

    python -u edgemoe/scripts/eval_gate.py --checkpoint outputs/runs/<run>/checkpoints/latest.pt
    python -u edgemoe/scripts/eval_gate.py                      # baseline: original routers
    python -u edgemoe/scripts/eval_gate.py --beta 2.0           # baseline: constant bonus for cached experts
    python -u edgemoe/scripts/eval_gate.py --bias-file outputs/runs/baselines/<sweep>/logit_scales.json --bias-lambda 0.5
                                                                # baseline: layer-specific bonus (sweep_bias.py)

Results go to outputs/runs/benchmarks/<time>_eval_<tag>/ (config.json + result.json).
"""

import argparse
import json
from pathlib import Path

from moe_offload.config import EvalConfig, TrainConfig, load_train_config, results_dir
from moe_offload.gate import gate_config
from moe_offload.patch import attach, attach_gate
from moe_offload.run import save_run
from moe_offload.train.baseline import BIAS_STATISTICS, apply_bias, apply_layer_sweep, load_layer_sweep
from moe_offload.train.data import SequenceDataset
from moe_offload.train.evaluate import evaluate_live, evaluate_perplexity
from moe_offload.train.methods import add_layer_sweep_args, check_method_args, method_name
from moe_offload.train.trainer import checkpoint_gate_config, load_base_model, load_gate_checkpoint


def eval_config(cfg: TrainConfig, args, gate_options: dict) -> EvalConfig:
    """What this evaluation used. The gates come from the checkpoint and the capacities from the arguments, so only the
    model, data and cache policy are taken from the training config file."""
    return EvalConfig(
        model=cfg.model,
        dataset=cfg.dataset,
        split=args.split,
        policy=cfg.policy,
        capacities=[int(c) for c in args.capacities.split(",")],
        method=method_name(args),
        gate=gate_config(**gate_options),
        checkpoint=args.checkpoint,
        beta=args.beta,
        bias_file=args.bias_file,
        bias_stat=args.bias_stat if args.bias_file else None,
        bias_lambda=args.bias_lambda,
        layer_sweep=getattr(args, "layer_sweep", None),
        cmr_target=getattr(args, "cmr_target", None),
        num_sequences=args.num_sequences,
        new_tokens=args.new_tokens,
        perplexity_sequences=args.num_sequences if args.perplexity_sequences is None else args.perplexity_sequences,
        mask_iterations=cfg.mask_iterations,
        max_prompt_tokens=cfg.max_prompt_tokens,
        max_answer_tokens=cfg.max_answer_tokens,
        device_map=args.device_map,
        output_dir=results_dir(cfg.output_dir, "benchmarks"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file for model, dataset and policy")
    parser.add_argument("--checkpoint", help="trained gates; omit for the original routers")
    parser.add_argument("--beta", type=float, help="constant bonus for cached experts (training-free baseline)")
    parser.add_argument("--bias-file", help="logit_scales.json from sweep_bias.py (training-free baseline)")
    parser.add_argument("--bias-lambda", type=float, help="multiplies the layer-specific bias")
    parser.add_argument("--bias-stat", default="gap", choices=BIAS_STATISTICS)
    add_layer_sweep_args(parser)
    parser.add_argument("--capacities", default="64", help="comma-separated experts cached per layer")
    parser.add_argument("--num-sequences", type=int, default=100)
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--perplexity-sequences", type=int, help="default: --num-sequences; 0 skips perplexity")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--tag", help="name for the result directory")
    args = parser.parse_args()
    check_method_args(parser, args)
    scales = json.loads(Path(args.bias_file).read_text()) if args.bias_file else None
    layer_sweep = load_layer_sweep(args.layer_sweep) if args.layer_sweep else None

    cfg = load_train_config(args.config)
    data = SequenceDataset(cfg.dataset, args.split, cfg.max_prompt_tokens, cfg.max_answer_tokens)
    model = load_base_model(cfg.model, args.device_map)

    gate_options = checkpoint_gate_config(args.checkpoint) if args.checkpoint else {"gate_type": "linear"}
    run_cfg = eval_config(cfg, args, gate_options)
    results = {}
    for capacity in run_cfg.capacities:
        runtime = attach(model, capacity=capacity, mode="simulated", policy=cfg.policy)
        # the first call swaps in the gates; later calls relink them to the new runtime, keeping their weights
        attach_gate(model, runtime, **gate_options)
        if args.checkpoint:
            load_gate_checkpoint(runtime, args.checkpoint)
        elif args.beta is not None:
            for gate in runtime.gates:
                gate.set_constant_bonus(args.beta)
        elif scales is not None:
            apply_bias(runtime, scales[args.bias_stat], args.bias_lambda)
        layers = apply_layer_sweep(runtime, layer_sweep, args.cmr_target) if layer_sweep else None
        results[capacity] = evaluate_live(model, runtime, data, args.num_sequences, args.new_tokens)
        if layers is not None:
            results[capacity].update(layers)
        if run_cfg.perplexity_sequences > 0:
            perplexity = evaluate_perplexity(model, runtime, data, run_cfg.perplexity_sequences, cfg.mask_iterations)
            results[capacity].update(perplexity)
        print(json.dumps({"capacity": capacity, **results[capacity]}), flush=True)

    result = {"method": run_cfg.method, "args": vars(args), "by_capacity": results}
    print(f"saved to {save_run(run_cfg, result, tag=f'eval_{args.tag or run_cfg.method}')}")


if __name__ == "__main__":
    main()
