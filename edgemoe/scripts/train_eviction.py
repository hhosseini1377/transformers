"""Train the learned eviction policy on routing traces and compare it with LRU, LFU and Belady (offline).

    python -u edgemoe/scripts/train_eviction.py --device cuda                          # defaults below
    python -u edgemoe/scripts/train_eviction.py --train-sequences 200 --val-sequences 50 --rounds 1   # quick check
    python -u edgemoe/scripts/train_eviction.py --traces data/traces/<gated> --capacities 32 --init-scorer <run>/scorer.pt

1. Round 0: replay `--train-sequences` training traces under LRU (caches of every `--capacities`, carried across
   sequences) and record a `--sample-rate` share of the decode steps' eviction decisions with Belady labels.
2. Train the scorer on them (listwise loss: evict a Belady-optimal candidate).
3. Rounds 1..R (DAgger): replay the same traces with the learned policy, add its decisions, retrain.
4. After every round: replay the val traces with the learned policy. At the end: LRU, LFU and Belady on the same val
   traces (`belady.simulate`), and a check that this simulator's LRU reproduces it exactly.

Uses the original-router traces (`record_traces.py`, with top logits). Results in outputs/runs/eviction_offline/<time>_eviction/:
config.json, metrics.jsonl (per round), scorer.pt, results.json and results.md (miss rates, share of the LRU-Belady
gap closed, estimated decode latency change).
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch

from moe_offload.config import load_train_config, runs_dir
from moe_offload.run import git_state
from moe_offload.train.belady import next_uses, simulate, summarize
from moe_offload.train.eviction import (
    ARCHS,
    FEATURE_SETS,
    EvictionScorer,
    concat,
    load_scorer,
    load_sequences,
    normalization,
    pairs,
    run_stream,
    save_scorer,
    train_scorer,
)


# decode ms per decode miss per token: least-squares fit on the offloaded benchmarks (latency_estimate.json)
MS_PER_MISS = {32: 0.264, 64: 0.263}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="train_gate", help="TrainConfig file: where the dataset is")
    parser.add_argument("--traces", help="trace directory; default: <dataset dir>/../traces/original")
    parser.add_argument("--capacities", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--train-sequences", type=int, default=1500, help="training traces replayed per round")
    parser.add_argument("--val-sequences", type=int, help="default: all")
    parser.add_argument("--sample-rate", type=float, default=0.01, help="share of decode steps recorded")
    parser.add_argument("--rounds", type=int, default=2, help="DAgger rounds after the LRU round")
    parser.add_argument("--epochs", type=int, default=4, help="epochs on the round-0 data")
    parser.add_argument("--round-epochs", type=int, default=2, help="epochs over all data after each DAgger round")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--init-scorer", help="continue from this scorer.pt (keeps its size and feature normalization)")
    parser.add_argument("--features", default="base", choices=sorted(FEATURE_SETS),
                        help="input features: base, seq (+ sequence profile), seq_near (+ near misses)")
    parser.add_argument("--arch", default="shared", choices=ARCHS,
                        help="shared MLP, shared body + per-layer output (head), or one MLP per layer (separate)")
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", help="run directory; default: outputs/runs/eviction_offline/<time>_eviction")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_train_config(args.config)
    traces = Path(args.traces) if args.traces else Path(cfg.dataset).parent / "traces" / "original"
    run_dir = Path(args.out) if args.out else Path(runs_dir("eviction_offline", cfg.model)) / (
        f"{datetime.now():%Y%m%d-%H%M%S}_eviction" + (f"_{args.features}" if args.features != "base" else "")
        + (f"_{args.arch}" if args.arch != "shared" else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"tag": "eviction", "args": vars(args), "traces": str(traces),
                                                     "git": git_state()}, indent=2))
    log_path = run_dir / "metrics.jsonl"
    torch.manual_seed(args.seed)
    E, caps, device = args.num_experts, args.capacities, args.device

    def log_row(row):
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    start = time.time()
    train = load_sequences(traces / "train", args.train_sequences)
    val = load_sequences(traces / "val", args.val_sequences)
    print(f"{len(train)} train / {len(val)} val sequences from {traces} ({time.time() - start:.0f}s)", flush=True)
    train_uses = next_uses(pairs(train), E)
    print(f"next uses computed ({time.time() - start:.0f}s)", flush=True)
    num_layers = train[0]["answer"].shape[0]

    if args.init_scorer:
        scorer = load_scorer(args.init_scorer, device)
        print(f"continuing from {args.init_scorer}", flush=True)
    else:
        scorer = EvictionScorer(num_layers, E, hidden=args.hidden, features=FEATURE_SETS[args.features],
                                arch=args.arch).to(device)
    every = max(1, len(train) // 5)

    def evaluate(round_index):
        t0 = time.time()
        result = run_stream(val, caps, "learned", E, scorer=scorer, device=device)
        summary = summarize(result)
        row = {"round": round_index, "val": {str(c): {"decode_miss_rate": summary[c]["decode_miss_rate"],
                                                      "prefill_misses_per_prompt": summary[c]["prefill_misses_per_prompt"]}
                                             for c in caps}, "seconds": time.time() - t0}
        print(f"  round {round_index} val: " + ", ".join(
            f"cap {c}: {summary[c]['decode_miss_rate']:.4f}" for c in caps), flush=True)
        return summary, row

    # round 0: LRU behaviour
    t0 = time.time()
    print("round 0: replaying train under LRU", flush=True)
    collected = run_stream(train, caps, "lru", E, uses=train_uses, collect_rate=args.sample_rate, seed=args.seed,
                           device=device, log_every=every, features=scorer.stream_features)
    data = collected["data"]
    print(f"  {data['dist'].shape[0]} decisions ({time.time() - t0:.0f}s)", flush=True)
    if not args.init_scorer:  # a continued scorer keeps the normalization its weights were trained with
        scorer.set_normalization(*[t.to(device) for t in normalization(data)])
    history = train_scorer(scorer, data, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                           aux_weight=args.aux_weight, seed=args.seed, device=device)
    summary, row = evaluate(0)
    log_row({**row, "decisions": int(data["dist"].shape[0]), "training": history})
    save_scorer(scorer, run_dir / "scorer_round0.pt")

    for r in range(1, args.rounds + 1):
        t0 = time.time()
        print(f"round {r}: replaying train with the learned policy", flush=True)
        collected = run_stream(train, caps, "learned", E, scorer=scorer, uses=train_uses,
                               collect_rate=args.sample_rate, seed=args.seed + r, device=device, log_every=every)
        data = concat([data, collected["data"]])
        print(f"  {data['dist'].shape[0]} decisions in total ({time.time() - t0:.0f}s)", flush=True)
        history = train_scorer(scorer, data, epochs=args.round_epochs, batch_size=args.batch_size, lr=args.lr,
                               aux_weight=args.aux_weight, seed=args.seed + r, device=device)
        summary, row = evaluate(r)
        log_row({**row, "decisions": int(data["dist"].shape[0]), "training": history})
        save_scorer(scorer, run_dir / f"scorer_round{r}.pt")
    save_scorer(scorer, run_dir / "scorer.pt", args=vars(args))

    # baselines on the same val traces
    print("baselines on val: LRU, LFU, Belady", flush=True)
    val_pairs = pairs(val)
    base = {p: summarize(simulate(val_pairs, caps, p, E, device=device)) for p in ("lru", "lfu", "belady")}
    own_lru = summarize(run_stream(val, caps, "lru", E, device=device))
    lru_check = all(abs(own_lru[c]["decode_miss_rate"] - base["lru"][c]["decode_miss_rate"]) < 1e-12 for c in caps)
    # Belady with the runtime's prefill rule: the best any eviction policy can do here
    evict_only = summarize(run_stream(val, caps, "belady", E, uses=next_uses(val_pairs, E), device=device))
    policies = {**base, "belady_eviction": evict_only, "learned": summary}

    results = {"val_sequences": len(val), "capacities": caps, "lru_check": lru_check, "policies": {}}
    lines = [f"# Learned eviction policy vs LRU, LFU, Belady (offline, val traces of `{traces.name}`)\n",
             f"Scorer: features `{args.features}` ({len(scorer.features)}), architecture `{scorer.arch}`, "
             f"{sum(p.numel() for p in scorer.parameters())} parameters. "
             f"Trained on {len(train)} train sequences ({args.rounds} DAgger rounds); evaluated on {len(val)} val "
             "sequences, caches carried across sequences. Gap closed = (LRU - policy) / (LRU - Belady eviction) in decode "
             "miss rate, where belady_eviction is Belady with the runtime's prefill rule (the best an eviction policy "
             "can reach); belady (belady.simulate) also uses the oracle to choose which needed experts to keep when a "
             "prompt overflows, a slightly stronger bound. Est. decode "
             f"change: misses/token x {MS_PER_MISS} ms (fit on the offloaded benchmarks). This "
             f"simulator's LRU matches belady.simulate: {lru_check}.\n"]
    for c in caps:
        lru, bel = base["lru"][c]["decode_miss_rate"], evict_only[c]["decode_miss_rate"]
        lines.append(f"\n## Capacity {c}\n")
        lines.append("| policy | decode miss rate | vs LRU | gap closed | misses/token | prefill misses/prompt | "
                     "est. decode ms/token vs LRU |")
        lines.append("|---|---|---|---|---|---|---|")
        for name in ("lru", "lfu", "learned", "belady_eviction", "belady"):
            s = policies[name][c]
            closed = (lru - s["decode_miss_rate"]) / (lru - bel) if lru > bel else float("nan")
            ms = MS_PER_MISS.get(c, 0.26) * (s["decode_misses_per_token"] - base["lru"][c]["decode_misses_per_token"])
            results["policies"].setdefault(name, {})[str(c)] = {**{k: v for k, v in s.items()},
                                                                "gap_closed": closed, "est_decode_ms_vs_lru": ms}
            lines.append(f"| {name} | {s['decode_miss_rate']:.4f} | {s['decode_miss_rate'] / lru - 1:+.1%} | "
                         f"{closed:.1%} | {s['decode_misses_per_token']:.1f} | {s['prefill_misses_per_prompt']:.0f} | "
                         f"{ms:+.1f} |")
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    (run_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved to {run_dir} ({(time.time() - start) / 60:.0f} min)")
    return run_dir


if __name__ == "__main__":
    main()
