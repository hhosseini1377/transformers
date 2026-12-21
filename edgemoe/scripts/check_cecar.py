"""Reproduce CECAR's ablation (Table 1 of the paper): DeepSeek-V2-Lite-Chat, HumanEval, 24 cached experts per layer.

The authors' evaluation rules: the stripped HumanEval prompt as plain completion, sampling at temperature 0.7 and top-p 0.95, at
most 2048 new tokens, every prompt starting with an empty cache that the prompt does not touch; hit rate = hits / executed experts
over all decode steps. Every method writes its own answers.

    python -u edgemoe/scripts/check_cecar.py --scorers code=.../scorer.pt paper=.../scorer.pt --shard 0/6 --out check/0.json
    python edgemoe/scripts/check_cecar.py --merge check/*.json
"""

import argparse
import json
from pathlib import Path


# Table 1: (ML policy, bonus, pruning) -> hit rate in %
PUBLISHED = {(0, 0, 0): 54.83, (1, 0, 0): 57.95, (0, 1, 0): 75.91, (0, 0, 1): 63.47, (1, 1, 0): 76.57, (1, 0, 1): 66.87,
             (0, 1, 1): 82.82, (1, 1, 1): 86.87}
TOP_K, TAU = 6, 3


def build_methods(scorers: dict[str, str], tau: int, only_pruning: bool = False) -> list[dict]:
    methods = []
    for (ml, bonus, prune) in PUBLISHED:
        if only_pruning and not prune:
            continue
        for name, path in (scorers.items() if ml else [("lru", "lru")]):
            methods.append({"name": f"{name}|{ml}{bonus}{prune}", "kind": "cecar", "cecar_scorer": path, "beta": float(bonus),
                            "tau": tau if prune else TOP_K, "variant": name if ml else None})
    return methods


def report(files: list[str]) -> None:
    parts = [json.loads(Path(f).read_text()) for f in files]
    names = parts[0]["methods"]
    answers = [a for p in parts for a in p["answers"]]
    per = lambda key, i: sum(a[key][i] for a in answers)  # noqa: E731
    print(f"{len(answers)} prompts")
    print(f"{'policy':8s}{'bonus':>6s}{'prune':>6s}{'published':>11s}{'ours':>8s}{'diff':>7s}{'experts':>9s}{'tokens':>8s}")
    for i, name in enumerate(names):
        policy, bits = name.split("|")
        rate = 100 * (1 - per("misses", i) / per("executed", i))
        want = PUBLISHED[tuple(int(b) for b in bits)]
        print(f"{policy:8s}{bits[1]:>6s}{bits[2]:>6s}{want:11.2f}{rate:8.2f}{rate - want:+7.2f}"
              f"{per('executed', i) / per('tokens', i) / parts[0]['layers']:9.2f}{per('tokens', i) / len(answers):8.0f}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--scorers", nargs="+", help="variant=scorer.pt")
    parser.add_argument("--model", default="models_files/DeepSeek-V2-Lite-Chat")
    parser.add_argument("--prompts", type=int, default=164)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--tau", type=int, default=TAU, help="pruning threshold (the paper: 3)")
    parser.add_argument("--only-pruning", action="store_true", help="only the rows with pruning")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th prompt from i")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out")
    parser.add_argument("--merge", nargs="+", help="print the table from finished shards")
    args = parser.parse_args(argv)
    if args.merge:
        return report(args.merge)

    from datasets import load_dataset

    from moe_offload.models import load_model, load_processor, tokenizer_of
    from moe_offload.run import git_state
    from moe_offload.train.exact_eval import ExactEvaluator

    i, n = (int(x) for x in args.shard.split("/"))
    tokenizer = tokenizer_of(load_processor(args.model))
    index = list(range(args.prompts))[i::n]
    texts = load_dataset("openai/openai_humaneval", split="test")["prompt"]
    prompts = [tokenizer(texts[j].strip()).input_ids for j in index]
    methods = build_methods(dict(s.split("=", 1) for s in args.scorers), args.tau, args.only_pruning)
    evaluator = ExactEvaluator(load_model(args.model, device_map=args.device), methods, 24, rules="authors")

    def save(done, answers):
        payload = {"methods": [m["name"] for m in methods], "layers": evaluator.num_layers, "index": index[:done],
                   "args": vars(args), "git": git_state(),
                   "answers": [{**{k: a[k] for k in ("misses", "executed", "tokens")},
                                "text": [tokenizer.decode(x, skip_special_tokens=True) for x in a["ids"]]} for a in answers]}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload))
        print(f"{done}/{len(prompts)} prompts, longest answer {max(answers[-1]['tokens']):.0f} tokens", flush=True)

    evaluator.generate(prompts, args.max_new_tokens, tokenizer.eos_token_id, 0.7, 0.95, seeds=index, log=save)
    print("FINISHED")


if __name__ == "__main__":
    main()
