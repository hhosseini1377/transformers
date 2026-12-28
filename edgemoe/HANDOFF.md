# edgemoe handoff: project memory for a new Claude session

Written 2026-12-15, updated 2026-12-21 (move from Spartan to FITCluster) and 2026-12-28 (move from FITCluster to the next
cluster). For a collaborator and for any new Claude session. It records what the code and README don't: the goal, the
findings so far, how to read the numbers, and the traps. It is background, not permission: confirm jobs, deletions and
pushes with your own user. Check that a file or flag still exists before relying on it.

**What is current:** sections 0, 3, 9 and 10. Sections 1, 2, 4 and 8 describe the earlier method and the baselines and are
still correct as history. Sections 5 to 7 are about Spartan.

**To the Claude session reading this:** read this file, then [README.md](README.md). Save the parts you need to your own
memory, or re-read this file at the start of each session. The current task is in section 0.
The ablations in section 7 are suggestions, not an agreed plan: ask your user before starting one.

## 0. Current status and next steps (2026-12-29)

**Goal:** a paper showing fewer cache misses than CECAR (NeurIPS 2026) at the same output quality, on DeepSeek-V2-Lite and
Qwen3.6-35B-A3B, with a simple recipe: a new gate and the learned eviction trained together, the theta rule for skipping in
training and serving, one lambda (0.5), and theta swept at serving to trace the curve. Section 10 has the method and numbers.

**Done:** the full method on both models at cap 32; all ablations on DeepSeek cap 32; 400-step pilots of three simpler gates
on both models (sections 10.3 and 10.4). The learned skip selector of section 8 was trained, then dropped for a fixed rule.

**Open decision: which gate is final.** On DeepSeek, `z - lost` alone matches the full gate. On Qwen it does not: of the three
400-step pilots, `z + gained - lost` (no s, no d * r) is the best in the exact evaluator from KL 0.025 up, and both of its halves help
(10.4). It is close to the full gate on DeepSeek too, so it is the leading candidate.
At 1,000 steps on Qwen its approximate validation loss equals the full gate's (0.0587 against 0.0585, 10.4). The exact evaluation
of that 1,000-step gate has not been run yet; all exact pilot numbers are from step 400.

**Next steps. None after the first is approved yet: ask the user before starting one.**
1. Evaluate the 1,000-step Qwen gate exactly, under a new `TAG` so the 400-step file is kept, and choose the gate (see above).
2. Train the chosen gate for the full 1,000 steps on DeepSeek too, and a second seed on both models.
3. Give CECAR the theta rule too, on DeepSeek cap 32. Ours uses theta and CECAR uses tau, so part of our lead may come from
   the rule. The code does not support it yet, and the trained CECAR scorer must be copied from Spartan or retrained (9.2).
4. Plain-penalty gate: one learned number per layer in place of the learned pairs U, V. This tests whether learned
   replaceability is needed at all, which is the main novelty claim. Needs code.
5. Qwen ablations: LRU against our eviction, and sequential against simultaneous training (cap 64 showed the largest gap
   before).
6. Downstream accuracy. We only have KL. CECAR reports HumanEval, MBPP, GPQA-Diamond and MATH-500. Plan: new files
   `scripts/eval_tasks.py` (every method writes its own answers through `ExactEvaluator.generate`, `rules="authors"`) and
   `scripts/score_tasks.py`; leave `check_cecar.py` alone, it reproduces CECAR's Table 1. HumanEval on DeepSeek first: at most
   about 10 A100-hours.
7. An exact CECAR on Qwen. Only our tuned `hybrid` variant exists there.

**How the user wants to work:** explain a design before changing code; prefer adding code to modifying it; never delete
anything without asking; compare against the *exact* CECAR, not a tuned variant; try a short pilot before a full training; keep
the method simple; check `nvidia-smi` before using a shared GPU node.

## 1. The project in one minute

A Mixture-of-Experts model is too big for the GPU, so only `C` experts per layer are cached there and the rest stay in
CPU memory. A token that needs an uncached expert causes a miss (a slow copy). We reduce misses in two ways:

1. **Factored gate:** replaces each layer's router. It adds a learned bonus for cached experts to the original router's
   logits, so near-ties go to an expert that is already cached.
2. **Learned eviction (the "scorer"):** a small MLP that decides which cached experts to keep, replacing LRU. It is
   trained to imitate Belady's optimal choice (evict the expert needed farthest in the future).

The claim to support: gate + learned eviction gives fewer misses **at the same output quality** than the original
routers with LRU, a training-free fixed bias, and ReMoE (router fine-tuning).

| model | MoE layers | experts per layer | top-k | capacities tested |
|---|---|---|---|---|
| Qwen3.6-35B-A3B (`MODEL=qwen`) | 40 | 256 | 8 | 32, 64 (LRU gates also at 48) |
| DeepSeek-V2-Lite-Chat (`MODEL=deepseek`) | 26 (layer 0 is dense) | 64 | 6 | 16, 32 |

## 2. The earlier method (the "previous simultaneous" baseline; the current one is in section 10)

**Gate** (`moe_offload/gate.py`), per token with hidden state `h` and cache mask `r` (1 = cached):

    logits = W h + s(h, r) * ( d * r + U (V^T r) )

- `W`: the original router, frozen. `d`: one bonus per expert. `U, V`: rank-8 interactions between experts.
- `s`: softplus of a linear function of 4 standardized features (`margin_to_cached`, `weakest_weight`,
  `misses_in_topk`, `topm_entropy`), so each token decides how strongly to follow the cache.
- Untrained, the gate reproduces the original router exactly. It has 4,357 trained parameters per layer on Qwen.
- Loss: `KL(original model || gated model) on answer tokens + lambda * expected miss mass within the top-16 experts`.
  Higher lambda means fewer misses and higher KL.

**Scorer** (`moe_offload/train/eviction.py`): one keep score per cached, not currently needed expert; the lowest scores
are evicted. Inputs are 12 features (recency, usage averages, router probability, prompt usage, capacity) plus layer
and (layer, expert) embeddings, into a 64-64-1 MLP. Loss: -log P(evict a Belady-optimal candidate) + 0.1 * smooth-L1
on -log(1 + next-use distance).

**Training variants:**

| name in reports | folder prefix | what happens |
|---|---|---|
| LRU gates (the reference) | `factored_lru/` | gate trained with an LRU cache |
| Sequential | `scratch_*` | scorer 0 trained on the original routers' traces; gate trained under scorer 0; scorer 1 trained on that gate's traces |
| Simultaneous | `truejoint_*` | gate and scorer trained in one loop: 200 gate steps under LRU while decisions are recorded, scorer fitted at step 200, then 4 scorer updates after every gate step |

In simultaneous training the Belady labels only look ahead within the current sequence.

## 3. How to read the numbers

- **KL**: KL(original || method) per answer token, teacher-forced on 64 validation sequences of chat_v1.
- **Two evaluators.** Sections 3 and 4 use the approximate closed loop (`eval_closed_loop.py`). Everything with skipping or
  CECAR uses the exact token-by-token evaluator (`eval_exact.py`, section 8). Don't mix them in one table.
- **Miss**: decode miss rate in a *simulated* cache carried across sequences (`val_counted_miss` in the result files).
  Prefill misses are not included.
- **Never compare miss rates at different KL.** We interpolate the LRU gates' KL/miss curve (lambda 0.1, 0.5, 1, 2) at the
  method's KL and report the relative difference. Far outside that curve, report n/a.
- **lambda is not comparable between methods.** The fixed bias has its own lambda scale.
- **Every setting is one training run with seed 0.** We have no seed variance, so don't read anything into a difference
  of a few points.

## 4. Results so far

Decode misses relative to the LRU gates at the same KL (negative is better):

| model, capacity | method | lambda 0.1 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| Qwen, 32 | simultaneous | -16% | -20% | -7% | -12% |
| Qwen, 32 | sequential, scorer 1 | -11% | -13% | -5% | +5% |
| Qwen, 64 | simultaneous | -24% | -20% | -19% | -18% |
| Qwen, 64 | sequential, scorer 1 | -18% | -5% | +3% | +48% (extrapolated) |
| DeepSeek, 16 | simultaneous | -11% | -12% | -13% | -9% |
| DeepSeek, 16 | sequential, scorer 1 | -10% | -11% | -11% | -5% |
| DeepSeek, 32 | simultaneous | -20% | -22% | -22% | -22% |
| DeepSeek, 32 | sequential, scorer 1 | -19% | -22% | -19% | -18% |

Simultaneous runs as KL / decode miss, to compare ablations against:

| model, capacity | original routers + LRU | lambda 0.1 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| Qwen, 32 | 0 / 0.3414 | 0.0141 / 0.1879 | 0.0557 / 0.0960 | 0.1122 / 0.0723 | 0.2265 / 0.0413 |
| Qwen, 64 | 0 / 0.1898 | 0.0105 / 0.0816 | 0.0280 / 0.0387 | 0.0491 / 0.0250 | 0.0887 / 0.0148 |
| DeepSeek, 16 | 0 / 0.5377 | 0.0175 / 0.3843 | 0.0903 / 0.2505 | 0.1941 / 0.1837 | 0.4724 / 0.1103 |
| DeepSeek, 32 | 0 / 0.2976 | 0.0141 / 0.1732 | 0.0498 / 0.1068 | 0.0934 / 0.0756 | 0.1738 / 0.0479 |

What we can say:
- Simultaneous beats the LRU gates in all 16 settings.
- Simultaneous is clearly better than sequential on Qwen at cap 64. On DeepSeek the gap is only 0-4 points, so "training
  them together matters" is not established there.
- The gate and scorer work as a pair. A simultaneous gate run under plain LRU has 1-20% *more* misses than a gate
  trained under LRU.
- A learned scorer also helps the baselines (4-19% fewer misses), but they stay well behind at the same KL.

Already ablated, so don't repeat without a reason: **scorer input features and architecture** (`base`, `seq`, `seq_near`;
`shared`, `head`, `separate`), offline on Qwen. Cap 32 showed no effect. At cap 64 the share of the LRU-to-Belady gap
closed went from 25% to 29% at best.

Measured latency (Qwen, real offloading, **LRU gates only**): decode is limited by the CPU issuing kernels, not by
copies. At cap 64, 126 ms/token drops to 111-117 ms. Time to first token gains more: 1339 ms drops to 535-1115 ms. Large
miss-rate gains therefore buy only a few ms of decode on this hardware.

Not done yet:
- The scorer exists only in the simulated cache. The offloaded runtime supports LRU/LFU, so learned eviction has no
  latency numbers.
- No latency measurements on DeepSeek, and no repeated seeds anywhere.
- GSM8K: the datasets are built for both models. Qwen has offloaded benchmarks (`outputs/runs_gsm8k/`); learned eviction and
  DeepSeek have not been evaluated on it.

## 5. Where things are on Spartan

Project root on Spartan: `/data/gpfs/projects/punim2662/transformers` (called `$MAIN` below). You need access to project
punim2662.

- Code: `edgemoe/`, on `main` of `github.com/hhosseini1377/transformers`. The README's section on an `edgemoe` branch is out
  of date. `src/transformers` is used unmodified.
- **Not in git**, only under `$MAIN`: `models_files/`, `data/`, `outputs/`. Section 9 lists what to copy.
- Runs: `outputs/runs/<category>/` for Qwen and `outputs/runs/deepseek_v2_lite_chat/<category>/` for DeepSeek.
- Reports with the full tables, including baselines:
  - `outputs/runs/reports/comparison_simultaneous_cap32_cap64.md` (Qwen)
  - `outputs/runs/deepseek_v2_lite_chat/reports/comparison_simultaneous_cap16_cap32.md` (DeepSeek)
  - `outputs/runs/reports/factored_gate_latency/` (measured latency)
  - `outputs/runs/eviction_offline/feature_ablation/summary.md` (scorer ablation)
- Scripts behind the two comparison reports, with the interpolation code:
  `outputs/claude_checks/simultaneous_report.py` and `simultaneous_report_deepseek.py`.
- Python: `/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python`.
- Main code: `train/trainer.py` (gate training), `train/joint.py` (simultaneous), `train/eviction_replay.py` (simulated
  cache with the scorer), `train/replay.py` (LRU/LFU), all under `edgemoe/moe_offload/`.

## 6. Traps when a second person runs this

1. **The shared environment imports the code in `$MAIN`, not yours.** Set `PYTHONPATH` to your clone (below), and check it.
   Don't `pip install -e` into the shared environment: that would redirect everyone's imports.
2. **The config files contain absolute `$MAIN` paths.** Reading models and data from there is fine, but `output_dir` also
   points there. Always pass your own `output_dir`.
3. **Don't use the `slurm/*.sbatch` experiment scripts for ablations as they are.** They `cd` into `$MAIN`, and name results
   only by lambda and capacity. Every step is skipped if its output exists, so an ablation at an existing
   lambda/capacity would silently return the *old* result. They also `rm -rf` unfinished trace folders. Call the Python
   scripts directly, or copy a script and change its paths and names.
4. **Two defaults in `train_gate.yaml` are not what we use.** Always set `gate_type=factored miss_loss=top_m` (the defaults
   are `linear` and `all`).
5. **`record_traces.py` writes next to the dataset by default**, i.e. into `$MAIN/data`. Pass `--out`. Traces take 2-5 GB per
   run with a train split, and the project disk was 90% full (50 GB free) on 2026-12-15.
6. **`scripts/trace_stats.py`, `train_eviction.py` and `compare_policies.py` default to 256 experts.** Pass `--num-experts 64`
   for DeepSeek.
7. **YAML floats need a dot:** `1.0e-3`, not `1e-3`.
8. The existing runs in `$MAIN/outputs` and `$MAIN/data` are the reference results. Don't modify or delete them.

## 7. Running an ablation

Set up once, in your own directory:

```bash
git clone git@github.com:hhosseini1377/transformers.git && cd transformers
export MAIN=/data/gpfs/projects/punim2662/transformers
export PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
export PYTHONPATH=$PWD/edgemoe:$PWD/src        # in every shell and job script
$PY -c "import moe_offload, transformers; print(moe_offload.__file__, transformers.__file__)"  # both must be your clone
(cd edgemoe && $PY -m pytest tests -q)         # GPU tests are skipped on a node without a GPU
```

One ablation run, here simultaneous training with the low-rank term removed (DeepSeek, cap 32, lambda 0.5, one GPU).
Run it inside a GPU job (for the Slurm header and module lines, copy the top of
`edgemoe/slurm/train_joint.sbatch`, with your own account and partition):

```bash
NAME=diag_only_lam0.5_cap32; OUT=$PWD/outputs/ablations/$NAME; mkdir -p $OUT
$PY -u edgemoe/scripts/train_joint.py --config deepseek_train_gate --set gate_type=factored miss_loss=top_m \
    lam=0.5 capacity=32 save_every=100 output_dir=$OUT gate_bonus=diag | tee $OUT/train.log
RUN=$(grep -m1 "^run directory:" $OUT/train.log | cut -d' ' -f3)
$PY -u edgemoe/scripts/eval_closed_loop.py --checkpoint $RUN/checkpoints/latest.pt \
    --eviction-scorer $RUN/scorer.pt --tag $NAME
```

- If a job stops, continue it with `train_joint.py --resume $RUN`.
- The evaluation writes `result.json` (`val_kl`, `val_counted_miss`) under your clone's `outputs/runs/`.
- For Qwen use `--config train_gate` and two 80 GB GPUs.
- For the LRU-gate version use `train_gate.py` with the same `--set` list (without `joint_*` keys) and evaluate without
  `--eviction-scorer`.

Approximate time per experiment on A100 80 GB, evaluation included:

| | LRU gate | simultaneous | sequential |
|---|---|---|---|
| DeepSeek, 1 GPU | 4 h | 7.5 h | 9 h |
| Qwen, 2 GPUs | not timed | 15 h | 17 h |

DeepSeek at cap 32 is the cheapest useful place to start.

Suggested ablations, all available as `--set` options today:

| question | setting (default in brackets) |
|---|---|
| Is the gain larger than seed noise? Worth doing first. | `seed=1`, `seed=2` (0) |
| Do interactions between experts matter? | `gate_bonus=diag` or `full` (`diag_lowrank`); `gate_bonus_rank=2`, `4`, `16` (8) |
| Does the per-token strength matter? | `'gate_features=[]'` (4 features) |
| Which strength feature matters? | `'gate_features=[...]'`, leaving one out |
| Does limiting the miss loss to the top 16 help? | `miss_loss=all` (`top_m`); `miss_top_m=8`, `32` (16) |
| Does the gate need masks from its own routing? | `mask_iterations=2` (1; slower) |
| How much scorer training is needed? | `joint_scorer_updates=1`, `16` (4) |
| Does the warm-up length matter? | `joint_warmup_steps=50`, `500` (200) |
| Does the distance regression help the scorer? | `joint_aux_weight=0.0` (0.1) |

Change one setting at a time, keep the rest at the values above, and compare at equal KL against the runs in section 4.
One lambda gives one point, so a variant whose KL shifts needs at least two lambdas for a fair comparison.

## 8. Skipping, the selector, CECAR and the exact evaluator

**Fixed skipping (tau).** While decoding, rank the gate's top-k experts. Ranks below tau always run; ranks tau and beyond
run only if cached, otherwise they are dropped (not replaced, weights not renormalized). tau = k skips nothing.

**Selector** (`moe_offload/selector.py`): picks tau per token and layer. One MLP shared by all layers; inputs are the sorted
top-k probabilities and their logs, the residency of those experts, the probability outside the top-k and a layer
embedding; output is a softmax over tau = 1..k.

**Training the three together** (`moe_offload/train/selector_joint.py`, `scripts/train_selector_joint.py`):
- Loss: `KL + lambda * sum over uncached top-16 experts of p_gate * q`, with q = P(tau > rank), the probability that the
  expert is loaded. One lambda is shared by gate and selector. With the selector off this is the loss of section 2.
- tau is sampled in training. The KL reaches the selector through a straight-through multiplier,
  `hard + q - q.detach()`. The selector's inputs are detached from the gate.
- The scorer gets no gradient from this loss. It still imitates Belady, on the experts that actually ran.
- Schedule: LRU until step 200, then the scorer evicts; the selector switches on at step 300 with P(tau = k) = 0.95.
- Metrics: `counted_miss` (experts that ran), `requested_miss` (before skipping), `skip_rate`, `mean_tau`.

**What the smoke test showed:** the pipeline runs and saves its files, at about 11 s/step with the selector on (9 s for
gate + scorer only), so roughly 10 h per run on an A100. It says nothing about quality. Validation skipped nothing, and the
0.65% skipped in training is what random sampling at the initial P(tau) gives. Peak GPU memory was not measured reliably.

**Watch for:** evaluation uses the most likely tau, training a sampled one. If P(tau) stays spread out, `skip_rate` can be
high while `val_skip_rate` stays 0. Check both early. First knobs: `selector_lr`, `selector_start`, `selector_init_keep`.

**Exact evaluator** (`moe_offload/train/exact_eval.py`, `scripts/eval_exact.py`): decodes token by token, so every decision sees
the cache its own past choices left. Many methods run as rows of one batch. To evaluate the trained runs:

```bash
CAP=32; R=outputs/runs/deepseek_v2_lite_chat; mkdir -p $R/cecar/methods
$PY - $CAP <<'EOF' > $R/cecar/methods/selector_cap$CAP.json
import json, sys
out = []
for lam in ("0.1", "0.5", "1.0", "2.0"):
    log = f"outputs/runs/deepseek_v2_lite_chat/selector_joint/sel_gate_lam{lam}_cap{sys.argv[1]}/train.log"
    run = next(line.split(": ")[1].strip() for line in open(log) if line.startswith("run directory:"))
    out.append({"name": f"selector_{lam}", "kind": "gate", "checkpoint": f"{run}/checkpoints/latest.pt",
                "scorer": f"{run}/scorer.pt", "selector": f"{run}/selector.pt"})
print(json.dumps(out, indent=1))
EOF
$PY -u edgemoe/scripts/eval_exact.py --config deepseek_train_gate --capacity $CAP \
    --methods $R/cecar/methods/selector_cap$CAP.json --out $R/cecar/selector_cap$CAP.json
```

The `selector` option is tested on tiny models with the original routers, not yet on a trained gate.

**The bar to beat: simultaneous gate + scorer with fixed tau**, DeepSeek, exact evaluator, 64 validation sequences. Cells are
KL / misses per token (all 26 layers together).

Cap 16:

| gate lambda | tau 1 | tau 2 | tau 3 | tau 4 | tau 5 | tau 6 |
|---|---|---|---|---|---|---|
| 0.1 | 0.2899 / 8.2 | 0.1453 / 17.0 | 0.0807 / 26.2 | 0.0471 / 36.2 | 0.0277 / 47.0 | 0.0173 / 58.6 |
| 0.5 | 0.4440 / 5.4 | 0.2764 / 11.2 | 0.1895 / 17.3 | 0.1426 / 23.6 | 0.1105 / 30.2 | 0.0913 / 37.5 |
| 1.0 | 0.5979 / 3.4 | 0.4232 / 7.5 | 0.3289 / 11.8 | 0.2742 / 16.3 | 0.2309 / 21.1 | 0.2004 / 26.5 |
| 2.0 | 0.9320 / 1.5 | 0.7354 / 3.6 | 0.6406 / 6.0 | 0.5680 / 8.6 | 0.5137 / 11.4 | 0.4740 / 14.8 |

Cap 32:

| gate lambda | tau 1 | tau 2 | tau 3 | tau 4 | tau 5 | tau 6 |
|---|---|---|---|---|---|---|
| 0.1 | 0.1439 / 2.9 | 0.0743 / 6.4 | 0.0455 / 10.3 | 0.0290 / 15.0 | 0.0203 / 20.3 | 0.0143 / 26.1 |
| 0.5 | 0.2004 / 1.8 | 0.1239 / 4.0 | 0.0874 / 6.5 | 0.0704 / 9.3 | 0.0594 / 12.2 | 0.0513 / 15.5 |
| 1.0 | 0.2580 / 1.1 | 0.1764 / 2.6 | 0.1389 / 4.4 | 0.1164 / 6.3 | 0.1031 / 8.4 | 0.0926 / 10.6 |
| 2.0 | 0.3631 / 0.6 | 0.2763 / 1.5 | 0.2305 / 2.5 | 0.2031 / 3.7 | 0.1825 / 5.0 | 0.1729 / 6.4 |

**CECAR** (arXiv 2611.20119; reimplemented in `moe_offload/train/cecar.py`): a cache bonus used for selection only, fixed-tau
skipping, and a small learned eviction scorer. The paper and the authors' code disagree on some constants, so there are two
exact variants, `code` and `paper`. `code` at tau 4 reproduces the full-method hit rate of their Table 1 (86.85% against 86.87%
published). Exact CECAR with beta = 1 on our DeepSeek validation set, KL / misses per token:

| cap, variant | tau 1 | tau 2 | tau 3 | tau 4 | tau 5 | tau 6 |
|---|---|---|---|---|---|---|
| 16, code | 0.4994 / 4.1 | 0.2591 / 12.4 | 0.1369 / 22.3 | 0.0796 / 33.0 | 0.0472 / 44.4 | 0.0292 / 56.3 |
| 16, paper | 0.3504 / 7.0 | 0.1738 / 16.9 | 0.0915 / 28.3 | 0.0481 / 40.8 | 0.0274 / 54.0 | 0.0161 / 67.8 |
| 32, code | 0.3276 / 1.0 | 0.1784 / 3.1 | 0.1070 / 6.2 | 0.0696 / 10.0 | 0.0501 / 14.5 | 0.0396 / 19.5 |
| 32, paper | 0.2113 / 2.0 | 0.1067 / 5.4 | 0.0637 / 9.9 | 0.0385 / 15.4 | 0.0268 / 21.7 | 0.0203 / 28.7 |

A third variant, `hybrid`, is **ours, not the paper's**: the authors' constants with per-token aging. The beta/tau grids
(`cecar_coarse`, `cecar_fine`, and all Qwen CECAR results) use it. Label it as such. Don't download and run the authors'
repository; the reimplementation was written from reading it.

Simultaneous gate + fixed tau against that tuned hybrid grid, misses per token at equal KL (best settings of each,
interpolated, so single cells are noisy):

| model, cap | KL 0.03 | 0.05 | 0.075 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|---|---|
| DeepSeek, 16 | -12% | -9% | -10% | -6% | -9% | +5% |
| DeepSeek, 32 | -13% | -10% | -16% | +5% | -10% | -18% |
| Qwen, 32 | -17% | -24% | -4% | -30% | -2% | -23% |
| Qwen, 64 | -22% | -42% | -40% | -42% | -56% | -61% |

- The advantage is large on Qwen at cap 64 and modest on DeepSeek.
- **Original routers + our scorer + fixed tau** is close to the full method on DeepSeek and on Qwen at cap 32, so much of the
  gain there comes from skipping and eviction, not from the gate. Keep that ablation in every comparison.
- Without skipping, ours and CECAR's bonus are about even on DeepSeek.

**Why a learned tau might help** (offline study, DeepSeek, cap 32, original routers): KL when 50% / 70% of the uncached
requests are skipped was 0.0251 / 0.0548 for fixed tau, 0.0132 / 0.0353 for a threshold on the expert's weight, 0.0082 / 0.0250
for a small MLP predicting each expert's cost, and 0.0055 / 0.0186 when that MLP also read the hidden state. The hidden state
signals how much later output depends on the token (correlation 0.58), not the router's uncertainty (0.01). It is left out of
the current selector to keep it simple, and is the first thing to add if the selector disappoints.

## 9. Moving to another cluster

Written for a move away from FITCluster, where the repo is `/home/adeltoosi/transformers` and `outputs`, `data` and the models
are links into `/nfsdata`. If the new cluster is Spartan, see the note at the end.

**9.1 Code.** `src/transformers` in the same repo is required.

```bash
git clone git@github.com:hhosseini1377/transformers.git && cd transformers
```

**9.2 Files that are not in git.** From the repo root on the new cluster. The slash at the end of each source matters: it
copies what a link points to, not the link.

```bash
SRC=<user>@<fitcluster-login>:/home/adeltoosi/transformers
mkdir -p outputs data/chat_v1 data/deepseek_v2_lite_chat/{chat_v1,gsm8k_v1} data/gsm8k_v1 \
    data/deepseek_v2_lite_chat/traces/cecar_triviaqa models_files/{DeepSeek-V2-Lite-Chat,Qwen3.6-35B-A3B}
rsync -avP $SRC/outputs/ outputs/                                                               # 0.9 GB: all runs and results
rsync -avP $SRC/data/chat_v1/ data/chat_v1/                                                     # 14 MB, Qwen
rsync -avP $SRC/data/deepseek_v2_lite_chat/chat_v1/ data/deepseek_v2_lite_chat/chat_v1/         # 14 MB, DeepSeek
rsync -avP $SRC/data/deepseek_v2_lite_chat/traces/cecar_triviaqa/ data/deepseek_v2_lite_chat/traces/cecar_triviaqa/  # 40 MB
rsync -avP $SRC/models_files/DeepSeek-V2-Lite-Chat/ models_files/DeepSeek-V2-Lite-Chat/         # 31 GB (also on Hugging Face)
rsync -avP $SRC/models_files/Qwen3.6-35B-A3B/ models_files/Qwen3.6-35B-A3B/                     # 68 GB (also on Hugging Face)
```

- Copy the datasets, don't rebuild them: the models wrote the answers, and other answers would break every comparison.
- `gsm8k_v1` (both models, 9 MB) is optional. The other traces (9 GB) are only for training scorers offline.
- **Only on Spartan:** the trained CECAR scorers (`outputs/runs/deepseek_v2_lite_chat/cecar/`, `outputs/runs/cecar/`), the
  earlier gates and ReMoE runs (`factored_lru/`, `factored_learned_evict/`, `remoe/`) and their result files. FITCluster has only
  their numbers, in `outputs/runs/reports/baselines_and_knobs.md`. Without Spartan, retrain CECAR's scorer with
  `scripts/train_cecar.py --variant paper` on the `cecar_triviaqa` traces.

**9.3 Environment.** Rebuild it. Versions on FITCluster: Python 3.11.6, torch 2.9.1+cu129, accelerate 1.15.0, datasets 5.2.0,
numpy 2.4.6, safetensors 0.8.0, tokenizers 0.23.2, huggingface_hub 1.33.0, einops 0.8.2, triton 3.5.1, PyYAML 6.0.3, matplotlib
3.11.2, pytest 8.4.2. Qwen also uses flash-linear-attention 0.5.2. The newer job scripts expect the environment in `.venv`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e . && pip install -e edgemoe     # after torch and the packages above
```

**9.4 Paths.** The configs, job scripts, saved method lists and run configs hold absolute paths. Train logs too, and some
scripts read the run folder from them. From the repo root:

```bash
NEW=$(pwd -P); OLD=/data/gpfs/projects/punim2662
{ grep -rlE "/home/adeltoosi/transformers|$OLD" edgemoe/configs edgemoe/slurm
  grep -rlE "/home/adeltoosi/transformers|$OLD" outputs/runs --include=*.json --include=*.yaml --include=train.log; } \
    | xargs sed -i "s|/home/adeltoosi/transformers|$NEW|g; s|$OLD/conda-envs/edgemoe/bin/python|$NEW/.venv/bin/python|g; s|$OLD/transformers|$NEW|g"
```

A run copied unfinished can be resumed after this. Then edit by hand in the job scripts you use: `--partition`, `--qos`, `--exclude`,
`--gres`, account and any `module` lines. Keep these edits out of `main`.

**9.5 Check, then train.**

```bash
python -c "import moe_offload, transformers; print(moe_offload.__file__, transformers.__file__)"    # both in this clone
(cd edgemoe && python -m pytest tests -q)      # on a GPU node, so the GPU tests run too
python outputs/runs/deepseek_v2_lite_chat/ablations/compare.py    # must print the ablation table of 10.3
python outputs/runs/tau_gate_eval/compare_cap32.py                # must print the Qwen rows of 10.2
CHECK=1 VARIANTS="only_lost only_gained" sbatch edgemoe/slurm/train_gate_parts.sbatch    # 4 steps on the real model
```

| job | script | GPUs | time |
|---|---|---|---|
| DeepSeek training, 2 runs side by side | `train_ablation.sbatch`, `train_gate_parts.sbatch` | 1 A100 80 GB | ~8 h for 1,000 steps |
| DeepSeek exact evaluation, 9 thetas | `eval_ablation.sbatch` | 1 A100 | 40-50 min |
| Qwen training | `train_tau_gate_qwen.sbatch` | 2 A40 48 GB | ~14 h for 1,000 steps |
| Qwen exact evaluation | `eval_tau_gate_qwen.sbatch` | 2 A40 | ~2.5 h |

- Submitting again continues a run from its last checkpoint. A larger `STEPS` extends it: the learning rate is constant, so a
  400-step pilot is the first part of a 1,000-step run. (`train_ablation.sbatch` continues, but cannot extend.)
- Never edit a script that a running job's bash is still reading (one called by `bash` inside a job).
- The scorer's replay buffer is not in the checkpoints; it refills after a resume.
- FITCluster only: A100 jobs over an hour below 50% GPU use get cancelled, so two DeepSeek runs share one GPU.

**9.6 The Claude conversation (optional).** Claude Code keeps it under `~/.claude/projects/<name>/`, where `<name>` is the
repo's full path with every non-alphanumeric character replaced by a dash. Copy the contents of that folder (21 MB) to the
folder with the new path's name on the new cluster, then run `claude --resume` from the repo root. Otherwise start a new
session and have it read this file.

**If the new cluster is Spartan:** models, data and the baselines are already there. Run `git pull`, then copy only `outputs/`, with
`--dry-run` first to see that nothing there gets overwritten. In 9.4 change only the `/home/adeltoosi/transformers` paths, and
point the newer job scripts at the conda Python instead of `.venv/bin/python`.

## 10. The current method and its results (2026-12-28)

**10.1 Method**

*Gate* (`gate_bonus=stand_in` in `moe_offload/gate.py`). Per token, over its 16 best experts by the original logits `z`:

    score_e = z_e + s * ( d_e * r_e + gained_e - lost_e )
    want_i   = p_i / p_top1                 how much the token wants expert i (detached)
    S[j, i]  = max(U V^T, 0)[j, i]          how well expert j replaces expert i (learned, rank 8)
    lost_i   = want_i * sum over cached j of S[j, i]           for uncached i
    gained_j = sum over uncached i of want_i * S[j, i]         for cached j

`r` = 1 if cached, `d` = one bonus per expert, `s` = the per-token strength of section 2. In words: an uncached expert loses score
when good replacements for it are cached. Simpler gates: `stand_in_only_lost` (z - lost), `stand_in_only_gained`,
`stand_in_no_d` with `gate_features=[]` (z + gained - lost, called gained_lost).

*Theta rule* (`fixed_theta`, `FixedTheta` in `moe_offload/selector.py`): an uncached top-k expert is loaded only if its mixing
weight is at least theta. The top-ranked expert always runs, and so do cached ones. Trained with theta 0.05 on DeepSeek (about
tau 3) and 0.11 on Qwen (about tau 4), then swept at serving.

*Training*: gate and scorer together (`train_selector_joint.py`), `KL + lambda * sum of p_e over the uncached experts that would be
loaded`, `miss_loss=top_m`, `mask_iterations=2`, 1,000 steps, lr 1e-3; LRU until step 200, then the scorer evicts.

**10.2 Results, cap 32, exact evaluator, 64 sequences, seed 0.** Misses per token at equal KL, lower is better, interpolated on
the lower convex hull. For the miss rate over all requests divide by 156 (DeepSeek) or 320 (Qwen).

| DeepSeek | KL 0.02 | 0.03 | 0.04 | 0.05 | 0.06 |
|---|---|---|---|---|---|
| **Full gate, theta** | 15.7 | 10.3 | 8.3 | 6.6 | 5.5 |
| **z - lost, theta (400 steps)** | 15.4 | 10.4 | 8.0 | 6.5 | 5.4 |
| Previous simultaneous, tau | 20.6 | 14.7 | 11.9 | 9.7 | 8.3 |
| CECAR exact, `paper`, tau | - | 20.0 | 15.1 | 12.9 | 10.7 |
| Fixed bias, LRU, no skipping | 37.1 | 32.7 | 29.9 | 28.1 | 26.3 |

| Qwen | KL 0.02 | 0.03 | 0.04 | 0.05 | 0.06 |
|---|---|---|---|---|---|
| **Full gate, theta** | 32.6 | 20.5 | 15.2 | 12.3 | 10.2 |
| Previous simultaneous, tau | 37.6 | 25.9 | 19.9 | 16.2 | 13.7 |
| Original routers + learned eviction, tau | 35.5 | 27.0 | 21.7 | 18.3 | 14.8 |
| CECAR `hybrid` (ours, tuned), tau | 38.7 | 30.2 | 24.4 | 21.1 | 18.0 |

- Against CECAR at KL 0.03-0.06: 45-49% fewer misses on DeepSeek and 32-44% fewer on Qwen, there against our tuned variant.
- On Qwen at KL 0.015 or below we are not ahead of the original routers with learned eviction.
- ReMoE has one DeepSeek point, approximate evaluator: KL 0.125, miss rate 20.0% with learned eviction, 24.6% with LRU.
- The baselines use tau or no skipping, ours theta. Say so, or give them theta too.

**10.3 Ablations, DeepSeek cap 32, lambda 0.5, seed 0.** Change in misses against the full gate at equal KL:

| variant | KL 0.02 | 0.03 | 0.04 | 0.05 | 0.06 |
|---|---|---|---|---|---|
| no s | +1% | +1% | +1% | +1% | +1% |
| no d * r | -3% | -3% | -3% | -3% | -5% |
| no lost | +4% | +7% | +7% | +10% | +10% |
| no gained | -4% | -4% | -6% | -5% | -6% |
| neither lost nor gained | +2% | +7% | +6% | +8% | +7% |
| sequential training | +3% | +5% | +3% | +2% | +2% |
| LRU, gate trained with LRU | +36% | +39% | +36% | +36% | +39% |
| LRU only at serving | +34% | +35% | +33% | +34% | +37% |
| pilot, 400 steps: only lost | -2% | +1% | -4% | -1% | -1% |
| pilot, 400 steps: gained and lost | -1% | +2% | -2% | +1% | +1% |
| pilot, 400 steps: only gained | -1% | +5% | +1% | +6% | +7% |

Learned eviction contributes most. Of the gate's parts only `lost` clearly matters. Training the two together is worth just 2-5%
here, so don't claim much for it from DeepSeek alone. All of this is one seed: read the direction, not the exact percent.

**10.4 Qwen pilots** (cap 32, theta 0.11, lambda 0.5, 400 steps), approximate validation, loss / KL / miss rate:

| gate | step 200 | step 400 |
|---|---|---|
| Full gate | 0.0645 / 0.0224 / 12.4% | 0.0609 / 0.0254 / 11.2% |
| gained and lost | 0.0652 / 0.0218 / 12.7% | 0.0618 / 0.0246 / 11.6% |
| only gained | 0.0667 / 0.0208 / 13.1% | 0.0643 / 0.0220 / 12.3% |
| only lost | 0.0669 / 0.0213 / 13.3% | 0.0637 / 0.0228 / 12.7% |

Runs: `outputs/runs/tau_gate/theta0.11_stand_in_{no_d,only_gained,only_lost}_s1_iter2_lam0.5_cap32/`; numbers in `metrics.jsonl`.
The gates sit at different KL, so their miss rates can't be compared directly; the loss can, as lambda is the same. The gates
with one term may also just learn more slowly. Don't decide on approximate validation alone: for one DeepSeek pilot it showed a KL of 0.040 where the exact evaluator
gave 0.027.

Exact evaluation, misses per token at the same KL (`compare_cap32.py`). The full gate trained 1,000 steps, the pilots 400:

| gate | KL 0.02 | 0.03 | 0.04 | 0.05 | 0.06 |
|---|---|---|---|---|---|
| Full gate | 32.6 | 20.5 | 15.2 | 12.3 | 10.2 |
| gained and lost | 32.7 | 22.1 | 16.9 | 13.7 | 11.8 |
| only gained | 32.2 | 22.3 | 17.7 | 14.8 | 13.0 |
| only lost | 35.8 | 23.6 | 17.6 | 14.5 | 12.5 |
| previous simultaneous training + tau | 37.6 | 25.9 | 19.9 | 16.2 | 13.7 |
| CECAR, our tuned hybrid | 38.7 | 30.2 | 24.4 | 21.1 | 18.0 |

The gained and lost run was continued to 1,000 steps (same folder; `scorer_step400.pt` is the scorer of the 400-step gate). Approximate
validation, loss / KL / miss rate:

| step | Full gate | gained and lost |
|---|---|---|
| 600 | 0.0596 / 0.0272 / 10.7% | 0.0601 / 0.0262 / 11.1% |
| 800 | 0.0581 / 0.0273 / 10.4% | 0.0594 / 0.0271 / 10.8% |
| 1,000 | 0.0585 / 0.0289 / 10.2% | 0.0587 / 0.0278 / 10.6% |

**10.5 Related work to cite or compare.** CECAR (2611.20119), Prefetch-Steered Routing (2610.34721) and CCAMoE (2611.28550) raise
cached experts. BuddyMoE (2511.10054) swaps missing experts for similar cached ones from an offline table: the closest. Wu et
al. (2609.04895) and MELINOE (2602.11192) fine-tune for reuse. None of those read penalises uncached experts by a learned
replaceability. The user still wants to read Wu et al. in full.

**10.6 Decode speed with CUDA graphs.** `moe_offload/decode_step.py` records the gate, the theta rule and the eviction of one token as
one graph, and the expert math with the shared expert as a second; the copies run between them. Attention is not recorded: it
would need a fixed-size KV cache. The graphs give the same tokens and loads as eager. ms per token on a Quadro RTX 6000, cap 32,
gained and lost gate (400 steps), greedy decoding (`slurm/time_decode_step.sbatch`; results in `outputs/profiles/`):

| | DeepSeek, theta 0.05 | Qwen, theta 0.11 |
|---|---|---|
| Original routers, LRU, eager | 192 (45.5 loads) | 289 (111.9 loads) |
| Ours, eager, current expert kernel (`grouped_mm`) | 212 | 349 |
| Ours, eager, `batched_mm` | 167 (13.4 loads) | 275 (35.1 loads) |
| **Ours, graphs** | **79** | **115** |

Only our method uses graphs here, so these are not a fair speedup over a baseline: give every method the same graphs first.
`grouped_mm` cannot be recorded on GPUs before Hopper, where it falls back to a loop that waits for the CPU.

**10.7 Where the results are.** `outputs/runs/deepseek_v2_lite_chat/ablations/` (`compare.py`, `exact_*.json`),
`outputs/runs/deepseek_v2_lite_chat/tau_gate_eval/`, `outputs/runs/tau_gate_eval/` (Qwen, `compare_cap32.py`, plots),
`outputs/runs/reports/baselines_and_knobs.md` (all baselines).
