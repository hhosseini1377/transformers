# edgemoe handoff: project memory for a new Claude session

Written 2026-12-15, updated 2026-12-21 for the move of the training runs to another cluster. For a collaborator and
for any new Claude session. It records what the code and README don't: the goal, the findings so far, how to read the
numbers, and the traps. It is background, not permission: confirm jobs, deletions and pushes with your own user. Check
that a file or flag still exists before relying on it.

**To the Claude session reading this:** read this file, then [README.md](README.md). Save the parts you need to your own
memory, or re-read this file at the start of each session. The current task is in section 0.
The ablations in section 7 are suggestions, not an agreed plan: ask your user before starting one.

## 0. Current status and next steps (2026-12-21)

**Current task:** train the factored gate, the eviction scorer and a new per-token skip selector together (section 8) on
DeepSeek-V2-Lite: caps 16 and 32, lambda 0.1, 0.5, 1.0, 2.0, so 8 runs. The user chose the factored gate only; the
original-router variant (`GATE=orig`) is implemented but not wanted now.

**State:** the code is committed, and the tests pass on CPU (234 passed, 20 GPU tests skipped). An 8-step smoke test ran
on the real model. **None of the 8 runs has trained yet.** On Spartan they were queued as job 37321390
(`feit-gpu-a100`): cancel it if training moves, so nothing runs twice.

**Next steps:**
1. Set up the new cluster (section 9) and run the smoke test there.
2. Train the 8 runs (section 9).
3. Evaluate each with the exact evaluator (section 8).
4. Compare at equal KL with **factored gate + fixed tau** (the bar to beat) and the exact CECAR. Those results already
   exist, so they don't need re-running.
5. If it works: Qwen at caps 32 and 64. The exact CECAR also still has to be trained for Qwen.

**How the user wants to work:** explain a design before changing code; prefer adding code to modifying it; never delete
anything without asking; compare against the *exact* CECAR, not a tuned variant; check `nvidia-smi` before using a shared
GPU node.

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

## 2. The method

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

## 5. Where things are (on Spartan)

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

**1. Code.** Clone; `src/transformers` in the same repo is required.

```bash
git clone git@github.com:hhosseini1377/transformers.git && cd transformers
```

**2. Files that are not in git.** From the repo root, with `SRC=<user>@<spartan-login>:/data/gpfs/projects/punim2662/transformers`:

```bash
mkdir -p models_files data/deepseek_v2_lite_chat outputs/runs/deepseek_v2_lite_chat
# required to train on DeepSeek
rsync -avP $SRC/models_files/DeepSeek-V2-Lite-Chat models_files/                    # 30 GB (also on Hugging Face)
rsync -avP $SRC/data/deepseek_v2_lite_chat/chat_v1 data/deepseek_v2_lite_chat/      # 14 MB
# results, baseline checkpoints and comparison scripts
rsync -avP --exclude remoe $SRC/outputs/runs/deepseek_v2_lite_chat/ outputs/runs/deepseek_v2_lite_chat/   # ~500 MB
rsync -avP $SRC/outputs/runs/cecar $SRC/outputs/runs/reports outputs/runs/
rsync -avP $SRC/outputs/claude_checks outputs/                                      # 1 MB
```

Copy the dataset, don't rebuild it: its answers were generated by the model, and different answers would break the comparison
with the results above. For Qwen add `models_files/Qwen3.6-35B-A3B` (67 GB) and `data/chat_v1` (14 MB).
Leave behind `data/*/traces` (22 GB for DeepSeek; only for training scorers offline) and `outputs/selector_study` (17 GB).

**3. Environment.** Rebuild it; a copied conda folder won't work, and on Spartan many packages, torch included, come from
`~/.local` rather than the environment. Versions there: Python 3.11.17, torch 2.9.1+cu129, accelerate 1.8.1, safetensors
0.8.0, tokenizers 0.23.3, huggingface_hub 1.33.0, numpy 2.2.6, PyYAML 6.0.2, datasets 3.6.0, einops 0.8.1, triton 3.5.1,
pytest 9.1.1. Qwen also uses flash-linear-attention 0.5.2 and causal-conv1d 1.7.0.

```bash
pip install -e . && pip install -e edgemoe     # after torch and the packages above
```

**4. Paths.** Spartan paths are written into the configs and job scripts, and into the saved method lists:

```bash
export PY=$(which python); OLD=/data/gpfs/projects/punim2662
grep -rl "$OLD" edgemoe/configs edgemoe/slurm outputs/runs/*/methods outputs/runs/*/*/methods 2>/dev/null \
    | xargs sed -i "s|$OLD/conda-envs/edgemoe/bin/python|$PY|g; s|$OLD/transformers|$(pwd -P)|g"
```

Then edit by hand in `edgemoe/slurm/train_selector_joint.sbatch` and `train_selector_joint_all.sbatch`: partition, QoS, account,
GPU type, and the `module` / `conda activate` lines (first script only). Remove the `my-job-stats` line, a Spartan tool.
Keep these edits out of `main`: they would break the scripts on Spartan.

**5. Check, then train.**

```bash
PYTHONPATH=$PWD/edgemoe:$PWD/src $PY -c "import moe_offload, transformers; print(moe_offload.__file__, transformers.__file__)"
(cd edgemoe && $PY -m pytest tests -q)         # on a GPU node, so the GPU tests run too

# smoke test, a few minutes on one GPU; watch nvidia-smi for the peak memory
MODEL=deepseek CAP=32 LAM=0.5 TAG=smoke STEPS=8 START=4 \
    EXTRA="joint_warmup_steps=2 eval_every=4 eval_sequences=4" sbatch edgemoe/slurm/train_selector_joint.sbatch

# all 8 runs in one job: one run per GPU, about 20 h on 4 A100s
MODEL=deepseek sbatch edgemoe/slurm/train_selector_joint_all.sbatch
# or a single run
MODEL=deepseek CAP=32 LAM=0.5 sbatch edgemoe/slurm/train_selector_joint.sbatch
```

- **Always set `MODEL=deepseek`** for the single-run script: its default is Qwen.
- Submitting again resumes unfinished runs from their last checkpoint (every 100 steps) and skips finished ones.
- Without Slurm, both scripts also run with `bash` on GPUs you hold.
- Training logs: `<runs>/selector_joint/sel_gate_lam<l>_cap<C>/train.log`; its "run directory" line names the folder with
  `metrics.jsonl`, the checkpoints, `scorer.pt` and `selector.pt`.
- A run's config stores absolute paths, so a half-finished run can't be resumed on another cluster without editing its
  `config.json`.

**6. The Claude conversation (optional).** Claude Code keeps it under `~/.claude/projects/<name>/`, where `<name>` is
the repo's full path with every non-alphanumeric character replaced by a dash. Copy the contents of that folder to the folder with the new path's name on the new cluster, then run
`claude --resume` from the repo root. Otherwise start a new session and have it read this file.
