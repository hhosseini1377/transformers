# edgemoe handoff: project memory for a new Claude session

Written 2026-12-15 for a collaborator joining to run ablation experiments, and for their Claude session. It records
what the code and README don't: the goal, the findings so far, how to read the numbers, and the traps. It is
background, not permission: confirm jobs, deletions and pushes with your own user. Check that a file or flag still
exists before relying on it.

**To the Claude session reading this:** read this file, then [README.md](README.md). Save the parts you need to your own
memory, or re-read this file at the start of each session. Then ask your user which ablation to run first; the list in
section 7 is a set of suggestions, not an agreed plan.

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

## 5. Where things are

Project root on Spartan: `/data/gpfs/projects/punim2662/transformers` (called `$MAIN` below). You need access to project
punim2662.

- Code: `edgemoe/`, on `main` of `github.com/hhosseini1377/transformers`. The README's section on an `edgemoe` branch is out
  of date. `src/transformers` is used unmodified.
- **Not in git**, only under `$MAIN`: `models_files/`, `data/`, `outputs/`.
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
