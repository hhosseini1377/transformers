"""Record which experts every token routes to, prefill and decode, for offline studies of cache policies.

    python -u edgemoe/scripts/record_traces.py                                   # original routers, train + val
    python -u edgemoe/scripts/record_traces.py --splits val --max-sequences 20   # quick look
    python -u edgemoe/scripts/record_traces.py --checkpoint outputs/runs/<run>/checkpoints/latest.pt

One teacher-forced forward per sequence (prompt + the dataset's reference answer, which is the original model's own
greedy output): the model is causal, so each token routes as it would in prefill + step-by-step decoding. The last
answer token is dropped, since generation never feeds it back in.

- Original routers (default): routing does not depend on the cache, so the trace is exact for any cache or policy.
- `--checkpoint`: a trained gate routes with the cache it would see. As in training, each sequence's per-token
  residency comes from replaying the cache (LRU at the checkpoint's capacity, carried from sequence to sequence);
  the trace is the gate's routing under that residency. It is only valid for that cache and policy.
  `--eviction-scorer`: the replayed cache uses the learned eviction policy instead (train_eviction.py).

Output: `<dataset dir>/../traces/<name>/<split>/shard_<k>.pt` with lists, one entry per sequence:
    index        position in the split
    prompt_len   prompt tokens (prefill: the cache handles them as one batch); the rest are decode tokens
    topk         [layers, tokens, top_k] uint8 expert ids (routing weights: softmax of their logits, renormalized)
    top_logits   [layers, tokens, n] float16 highest router logits (with `--top-logits n`, default 16)
    top_index    [layers, tokens, n] uint8 their expert ids
plus `meta.json`. Shards that already exist are kept (resume) for the original routers.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from moe_offload.cache.allocation import capacity_arg, capacity_name
from moe_offload.config import load_train_config
from moe_offload.patch import attach, attach_gate
from moe_offload.run import git_state
from moe_offload.train.data import SequenceDataset
from moe_offload.train.replay import CacheReplay, replayed_masks
from moe_offload.train.trainer import checkpoint_gate_config, load_base_model, load_gate_checkpoint


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: model, dataset, truncation, policy")
    parser.add_argument("--checkpoint", help="trained gates; omit for the original routers")
    parser.add_argument("--capacity", type=capacity_arg,
                        help="cache for --checkpoint traces (an int or an allocation file); default: the checkpoint's")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--max-sequences", type=int, help="per split (default: all)")
    parser.add_argument("--eviction-scorer", help="--checkpoint traces: simulate the cache with this learned eviction "
                        "policy (scorer.pt from train_eviction.py) instead of the config's policy")
    parser.add_argument("--top-logits", type=int, default=16, help="router logits kept per token and layer; 0: none")
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--out", help="output directory; default: <dataset dir>/../traces/<name>")
    parser.add_argument("--device-map", default="cuda:0")
    parser.add_argument("--router-weights", help="ReMoE: fine-tuned router weights (train_remoe.py checkpoint) in the "
                        "original routers; routing ignores the cache, so the traces fit any policy")
    parser.add_argument("--bias-file", help="fixed-bias baseline: logit_scales.json from sweep_bias.py (gated traces)")
    parser.add_argument("--bias-lambda", type=float)
    parser.add_argument("--bias-stat", default="gap")
    args = parser.parse_args(argv)
    chosen = [args.checkpoint is not None, args.router_weights is not None, args.bias_file is not None]
    if sum(chosen) > 1:
        parser.error("use only one of --checkpoint, --router-weights and --bias-file")
    if (args.bias_file is None) != (args.bias_lambda is None):
        parser.error("--bias-file and --bias-lambda go together")
    if args.eviction_scorer and not (args.checkpoint or args.bias_file):
        parser.error("--eviction-scorer applies to gated traces (--checkpoint); original-router traces fit any policy")
    return args


def route(model, runtime, input_ids: torch.Tensor, top_logits: int) -> dict:
    """One routing pass in the runtime's current mode: `topk` `[L, T, k]` (long) and, if asked, the top logits."""
    with runtime.recording() as record:
        model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    layers = [record[layer] for layer in range(len(runtime.gates))]
    # on the CPU: with device_map="auto" the layers (and their routing) are spread over several GPUs
    topk = torch.stack([r["indices"].cpu() for r in layers])
    out = {"topk": topk}
    if top_logits:
        # the routed experts first (in routing order, so exact bf16 ties cannot reorder them), then the next highest
        logits = torch.stack([r["logits"].float().cpu() for r in layers])
        rest = logits.scatter(-1, topk, float("-inf")).topk(min(top_logits, logits.shape[-1]) - topk.shape[-1], -1)
        index = torch.cat([topk, rest.indices], dim=-1)
        values = torch.cat([logits.gather(-1, topk), rest.values], dim=-1)
        out["top_logits"], out["top_index"] = values.half().cpu(), index.to(torch.uint8).cpu()
    return out


@torch.no_grad()
def trace_sequence(model, runtime, input_ids: torch.Tensor, prompt_len: int, top_logits: int,
                   replay: CacheReplay | None = None, iterations: int = 1) -> dict:
    """The routing trace of one sequence (its last token already removed). Without `replay`: the original routers.
    With it: the gates under replayed per-token residency, then the replay moves on to the next sequence."""
    input_ids = input_ids.to(model.device)
    if replay is None:
        with runtime.teacher_mode():
            return route(model, runtime, input_ids, top_logits)
    masks, _ = replayed_masks(model, runtime, input_ids, prompt_len, replay, iterations)
    with runtime.mask_mode(masks):
        out = route(model, runtime, input_ids, top_logits)
    extra = {}
    if getattr(replay, "needs_probs", False):  # learned eviction policy: router probabilities from the top logits
        from moe_offload.train.eviction import dense_probs

        if "top_logits" not in out:
            raise ValueError("The learned eviction policy needs --top-logits")
        extra["probs"] = dense_probs(out["top_logits"], out["top_index"], runtime.gates[0].num_experts)
    replay.commit(replay.replay(out["topk"][:, :prompt_len], out["topk"][:, prompt_len:], replay.start_state(),
                                **extra))
    return out


def record_split(model, runtime, dataset, out_dir: Path, num_sequences: int, shard_size: int, top_logits: int,
                 replay: CacheReplay | None = None, iterations: int = 1) -> int:
    """Write the traces of the first `num_sequences` sequences in shards; returns the tokens traced."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(runtime.gates) and runtime.gates[0].num_experts > 256:
        raise ValueError("Expert ids are stored as uint8")
    tokens = 0
    for start in range(0, num_sequences, shard_size):
        path = out_dir / f"shard_{start // shard_size:03d}.pt"
        if path.exists():
            if replay is not None:
                raise FileExistsError(f"{path} exists; gated traces carry the cache across sequences, start afresh")
            print(f"keeping {path}", flush=True)
            continue
        shard = {"index": [], "prompt_len": [], "topk": [], "top_logits": [], "top_index": []}
        for i in range(start, min(start + shard_size, num_sequences)):
            input_ids, prompt_len = dataset[i]
            input_ids = input_ids[:, :-1]  # generation never feeds the last answer token back in
            out = trace_sequence(model, runtime, input_ids, prompt_len, top_logits, replay, iterations)
            shard["index"].append(i)
            shard["prompt_len"].append(prompt_len)
            shard["topk"].append(out["topk"].to(torch.uint8))
            if top_logits:
                shard["top_logits"].append(out["top_logits"])
                shard["top_index"].append(out["top_index"])
            tokens += input_ids.shape[1]
        if not top_logits:
            del shard["top_logits"], shard["top_index"]
        torch.save(shard, path)
        print(f"{path}: sequences {start}-{i}, {tokens} tokens so far", flush=True)
    return tokens


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    bias = args.bias_file is not None
    gated = args.checkpoint is not None or bias  # routing depends on the cache
    capacity = args.capacity or cfg.capacity
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["config"]
        capacity = args.capacity or saved["capacity"]
    if args.checkpoint:
        name = f"{Path(args.checkpoint).parents[1].name}_{capacity_name(capacity)}"
    elif bias:
        name = f"bias_{args.bias_stat}_lam{args.bias_lambda}_{capacity_name(capacity)}"
    elif args.router_weights:
        name = Path(args.router_weights).parents[1].name.split("_", 1)[1]  # e.g. remoe_reuse0.2_kl0.45
    else:
        name = "original"
    out = Path(args.out) if args.out else Path(cfg.dataset).parent / "traces" / name
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "routers": "bias" if bias else "gated" if gated else "remoe" if args.router_weights else "original",
        "checkpoint": args.checkpoint,
        "capacity": capacity if gated else None,  # original-router traces are valid for any cache
        "capacities": None,  # per layer, filled in once the model is loaded (gated traces)
        "policy": (f"learned:{args.eviction_scorer}" if args.eviction_scorer else cfg.policy) if gated else None,
        "mask_iterations": cfg.mask_iterations if gated else None,
        "model": cfg.model,
        "dataset": cfg.dataset,
        "max_prompt_tokens": cfg.max_prompt_tokens,
        "max_answer_tokens": cfg.max_answer_tokens,
        "top_logits": args.top_logits,
        "last_token_dropped": True,
        "args": vars(args),
        "git": git_state(),
        "started": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        "splits": {},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"traces: {out}", flush=True)

    model = load_base_model(cfg.model, args.device_map)
    if args.router_weights:  # before the gates copy the routers: teacher mode then routes with these weights
        from moe_offload.train.remoe import router_weights, set_router_weights

        set_router_weights(model, router_weights(args.router_weights))
    runtime = attach(model, capacity=capacity, mode="simulated", policy=cfg.policy)
    if args.checkpoint:
        attach_gate(model, runtime, **checkpoint_gate_config(args.checkpoint))
        load_gate_checkpoint(runtime, args.checkpoint)
    elif bias:
        from moe_offload.train.baseline import apply_bias

        attach_gate(model, runtime, gate_type="linear")
        apply_bias(runtime, json.loads(Path(args.bias_file).read_text())[args.bias_stat], args.bias_lambda)
    else:
        attach_gate(model, runtime, gate_type="linear")  # zero bonus; only used in teacher mode, to record routing
    model.eval()
    if gated:
        meta["capacities"] = runtime.residency.capacity.tolist()

    for split in args.splits:
        data = SequenceDataset(cfg.dataset, split, cfg.max_prompt_tokens, cfg.max_answer_tokens)
        num = min(len(data), args.max_sequences or len(data))
        replay = None
        if gated and args.eviction_scorer:  # every split starts from an empty cache, carried across its sequences
            from moe_offload.train.eviction_replay import LearnedReplay

            replay = LearnedReplay(len(runtime.gates), runtime.gates[0].num_experts,
                                   runtime.residency.capacity.tolist(), args.eviction_scorer)
        elif gated:
            replay = CacheReplay(len(runtime.gates), runtime.gates[0].num_experts, runtime.residency.capacity.tolist(),
                                 policy=cfg.policy)
        tokens = record_split(model, runtime, data, out / split, num, args.shard_size, args.top_logits, replay,
                              cfg.mask_iterations)
        meta["splits"][split] = {"sequences": num, "tokens_recorded_this_run": tokens}
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
    meta["finished"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done: {out}", flush=True)


if __name__ == "__main__":
    main()
