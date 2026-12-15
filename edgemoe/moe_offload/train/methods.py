"""Choosing the routing method of an evaluation: original routers, trained gates, a training-free baseline, or
fine-tuned router weights (the ReMoE baseline: plain routers, no gate)."""

from ..patch import attach_gate
from .baseline import apply_bias, apply_layer_sweep, load_layer_sweep
from .remoe import router_weights, set_router_weights
from .trainer import checkpoint_gate_config, load_gate_checkpoint


def method_name(args) -> str:
    """`args` has `checkpoint`, `beta`, `bias_file`, `bias_stat`, `bias_lambda` (and optionally `layer_sweep` and
    `cmr_target`, `router_weights`)."""
    if getattr(args, "router_weights", None):
        return "router_weights"
    if args.checkpoint:
        return "trained"
    if args.beta is not None:
        return f"beta{args.beta}"
    if args.bias_file:
        return f"bias_{args.bias_stat}_lam{args.bias_lambda}"
    if getattr(args, "layer_sweep", None):
        return f"bias_layers_cmr{args.cmr_target}"
    return "original"


def check_method_args(parser, args) -> None:
    layer_sweep = getattr(args, "layer_sweep", None)
    chosen = (args.checkpoint is not None, args.beta is not None, args.bias_file is not None, layer_sweep is not None,
              getattr(args, "router_weights", None) is not None)
    if sum(chosen) > 1:
        parser.error("use only one of --checkpoint, --beta, --bias-file, --layer-sweep and --router-weights")
    if (args.bias_file is None) != (args.bias_lambda is None):
        parser.error("--bias-file and --bias-lambda go together")
    if (layer_sweep is None) != (getattr(args, "cmr_target", None) is None):
        parser.error("--layer-sweep and --cmr-target go together")


def gate_options(args) -> dict | None:
    """Gates to attach: the checkpoint's own, untrained linear gates for the baselines, or none (original routers)."""
    if args.checkpoint:
        return checkpoint_gate_config(args.checkpoint)
    if args.beta is not None or args.bias_file or getattr(args, "layer_sweep", None):
        return {"gate_type": "linear"}
    return None


def configure_gates(model, runtime, args, scales: dict | None = None) -> dict | None:
    """Attach and set the gates of the chosen method (nothing for the original routers).

    For per-layer lambdas (`--layer-sweep`), returns the chosen lambdas and any layers that cannot reach the target.
    `--router-weights` replaces the original routers' weights instead (the model keeps routing without gates).
    """
    if getattr(args, "router_weights", None):
        set_router_weights(model, router_weights(args.router_weights))
        return None
    options = gate_options(args)
    if options is None:
        return None
    attach_gate(model, runtime, decode_graphs=getattr(args, "decode_graphs", False), **options)
    if args.checkpoint:
        load_gate_checkpoint(runtime, args.checkpoint)
    elif args.beta is not None:
        for gate in runtime.gates:
            gate.set_constant_bonus(args.beta)
    elif getattr(args, "layer_sweep", None):
        return apply_layer_sweep(runtime, load_layer_sweep(args.layer_sweep), args.cmr_target)
    else:
        apply_bias(runtime, scales[args.bias_stat], args.bias_lambda)
    return None


def add_layer_sweep_args(parser) -> None:
    parser.add_argument("--layer-sweep", help="layer_sweep.jsonl from sweep_bias_layers.py: per-layer lambdas")
    parser.add_argument("--cmr-target", type=float, help="cache miss rate each layer's lambda aims for")
