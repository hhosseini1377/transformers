# edgemoe

Research code for cache-aware routing in MoE models: a fraction of each layer's experts is cached on the GPU,
the rest stays in CPU memory, and a new gate learns to trade accuracy against cache misses.

This folder lives on the `edgemoe` branch of the transformers fork and uses the library without modifying it.

## Layout

- `moe_offload/` — the package (`cache/`, gate, offloaded experts, model patching, traces)
- `scripts/` — entry points
- `slurm/` — sbatch files (submit from the repo root so `outputs/` resolves)
- `notebooks/`, `tests/`

Results live in `outputs/runs/`, one folder per kind of run (`config.py`: `runs_dir`, `results_dir`; scripts write
to the right one by default):

| folder | what | written by |
|---|---|---|
| `factored_lru/` | factored gates trained under LRU | `train_gate.py` |
| `factored_learned_evict/` | gates trained with a learned eviction policy, joint runs, the experiment folders, closed-loop evaluations | `train_gate.py` (with `eviction_scorer` / `init_checkpoint`), `train_joint.py`, `eval_closed_loop.py` |
| `remoe/` | ReMoE router training | `train_remoe.py` |
| `benchmarks/` | offloaded benchmarks (teachers included), sweep summaries, live evaluations | `bench_offload.py`, `bench_*_sweep.py`, `eval_gate.py` |
| `baselines/` | bias-baseline sweeps (`logit_scales.json`) | `sweep_bias.py`, `sweep_bias_layers.py` |
| `eviction_offline/` | offline eviction-policy studies | `train_eviction.py`, `compare_policies.py` |
| `reports/` | written analyses and plots | by hand, `plot_joint.py` |
| `legacy/` | superseded runs | — |

`outputs/runs/moved.json` maps the earlier flat run names to these folders.

## Setup

```bash
conda activate /data/gpfs/projects/punim2662/conda-envs/edgemoe
pip install -e edgemoe --no-deps    # run from the repo root
python -c "import transformers; print(transformers.__file__)"   # must point into this repo's src/
```

Model checkpoints are in `<repo root>/models_files/`, and job logs in `<repo root>/outputs/`. Both are ignored via
`.git/info/exclude`.

## Expert cache

```python
from moe_offload.patch import attach, load_offloaded

# simulated: experts stay on the GPU, residency is tracked (exact miss rates, no transfers)
runtime = attach(model, capacity=64, mode="simulated", policy="lru")

# offloaded: experts in pinned CPU memory, `capacity` per layer cached on the GPU
model, runtime = load_offloaded(model_path, capacity=64)

model.generate(...)
runtime.stats()          # hit/miss per phase and layer, copies and bytes moved
runtime.reset(initial)   # clear, optionally warm-start with a [layers, experts] bool mask
```

- `moe_offload/cache/residency.py`: `ExpertResidency`, which decides what is cached (LRU/LFU) and counts hits/misses
- `moe_offload/cache/store.py`: `ExpertStore`, pinned CPU masters, GPU slots, copies on a separate stream
- `moe_offload/experts.py`: `edgemoe_simulated` / `edgemoe_offloaded` experts implementations
- `moe_offload/patch.py`: `attach()` / `load_offloaded()`
- `scripts/offload_smoke.py`: real-model smoke test

### Per-layer capacities

`capacity` can differ by layer: an int (every layer), a list with one per layer, or the path to an allocation file
(`moe_offload/cache/allocation.py`). Every script and config that takes a capacity accepts all three; results record
the spec and the resolved per-layer list (`capacities`).

`scripts/allocate_capacity.py` (`slurm/allocate_capacity.sbatch`) picks the per-layer capacities for a fixed total of
slots (default 64 per layer, i.e. the GPU memory of cap 64) from routing traces (`scripts/record_traces.py`): it
replays training traces through LRU caches at a grid of capacities, then chooses the allocation with the fewest misses
by dynamic programming, and checks it against the uniform capacity on the val traces. It writes
`outputs/allocations/<name>.json`:

```bash
python -u edgemoe/scripts/allocate_capacity.py --device cuda                       # outputs/allocations/lru_2560.json
python -u edgemoe/scripts/compare_policies.py --splits val --device cuda --capacities 64 outputs/allocations/lru_2560.json
python -u edgemoe/scripts/bench_offload.py --capacity outputs/allocations/lru_2560.json --save-teacher --tag original
python -u edgemoe/scripts/train_gate.py --set capacity=outputs/allocations/lru_2560.json lam=0.5
```

Run names use `cap-<allocation name>` instead of `cap<C>`. An allocation from original-router traces is not the best
one for a trained gate, which changes how many experts each layer uses; record gated traces to re-allocate.

Run the tests with `cd edgemoe && python -m pytest` (the offloading tests need a GPU).

## Experiment settings

Every setting lives in `RunConfig` (`moe_offload/config.py`); an experiment is a YAML file in `configs/` that overrides
some of them. Everything that runs the model reads the same file and the same generation code (`moe_offload/run.py`),
so setups differ only in how the model is loaded:

```python
cfg = load_config("compare")                        # configs/compare.yaml; unknown or mistyped keys raise
result = run_generation(model, processor, cfg, runtime)   # runtime=None for the baseline
save_run(cfg, result, tag="offload")                # <cfg.output_dir>/<time>_offload/{config,result}.json + git commit
```

`notebooks/baseline.ipynb` (stock HF) and `notebooks/offload.ipynb` both use `configs/compare.yaml`.

## Training the cache-aware gates

Only each layer's `w_residency` trains (`[256, 256]`, fp32); `w_hidden` keeps the original router, so the teacher is
the same model in teacher mode. Loss: `KL(teacher || student) + lam * expected miss mass` on answer tokens. Per
sequence: a routing pass with the current gates, a cache replay (`train/replay.py`, carried across sequences) giving
each token's residency mask, then teacher and training passes. Settings: `configs/train_gate.yaml`.

`gate_type: token_scaled` scales the cache bonus per token, `softplus(h · scale_hidden + scale_gap · gap + bias)`,
where `gap` is the original router's margin between its k-th and (k+1)-th expert; the default `linear` gives every
token the same bonus. `gate_type: factored` separates *which* experts the cache favours (`gate_bonus`: `diag`,
`diag_lowrank` with `gate_bonus_rank`, or `full`) from *how strongly* each token follows it: a softplus of
standardized, cache-aware features (`gate_features`: `margin_to_cached`, `weakest_weight`, `misses_in_topk`,
`topm_entropy`, `gap`; standardized on `feature_calibration_sequences` training sequences before training).
`miss_loss: top_m` restricts the latency term to the `miss_top_m` highest-scoring experts. Checkpoints record the full
gate config, and `eval_gate.py` rebuilds matching gates.

```bash
# from the repo root
sbatch edgemoe/slurm/build_dataset.sbatch                        # prompts + original model's answers -> data/chat_v1
sbatch edgemoe/slurm/train_gate.sbatch                           # lambda sweep (array), 2 x A100 per task
sbatch edgemoe/slurm/eval_gate.sbatch --capacities 32,64,128     # baseline: original routers
sbatch edgemoe/slurm/eval_gate.sbatch --beta 2.0                 # baseline: constant bonus for cached experts
sbatch edgemoe/slurm/eval_gate.sbatch --checkpoint outputs/runs/<run>/checkpoints/latest.pt --capacities 32,64,128
```

Training-free baseline (`train/baseline.py`): `logits = original + lam * bias[layer] * residency`, with `bias` measured
once from the original routers. `scripts/sweep_bias.py` writes `logit_scales.json` and `sweep.jsonl`; plot it with
`plot_runs.py <runs...> --sweep <run dir>/sweep.jsonl`, and evaluate live with `eval_gate.py --bias-file ... --bias-lambda ...`.

Evaluation (`train/evaluate.py`) uses real generation with a live cache: decode miss rate, predicted transfer time per
token, and agreement with the original model's answers.

## Offloading benchmark

`scripts/bench_offload.py` runs a method on the real offloaded model (`--mode simulated` for the all-on-GPU reference)
with teacher-forced decoding of fixed reference answers: identical work per method, a live cache, and real
next-token distributions. It reports latency (time to first token, decode ms/token and tokens/s), cache misses and
bytes copied, and quality: perplexity on the answers and, against a saved teacher (`--save-teacher` on an
original-routers run, then `--teacher`), top-k KL, perplexity ratio and top-1 agreement. `slurm/bench_offload.sbatch`
runs it as a job.

`scripts/bench_factored_sweep.py --capacity 64` (`slurm/bench_factored_sweep.sbatch`) runs this for every finished
factored-gate training run at that capacity: one loaded model, the original routers first (saving the teacher), then
each lambda's `latest.pt`; per-run results as above plus `outputs/runs/benchmarks/<time>_bench_sweep_cap<C>/summary.json`.

`--decode-graphs` (both scripts) runs each gate's single-token step as a CUDA graph
(`attach_gate(..., decode_graphs=True)`): one launch instead of ~30 eager ones, identical routing. In eager mode the
gate's launches cost ~0.5 ms per layer, because the offloaded path's per-layer `.cpu()` sync stops the CPU from queuing
ahead. Results record `decode_graphs` and `decode_graph_replays` (0 means the graphs were not used).

## Branches

- `main` mirrors upstream: `git fetch upstream && git checkout main && git merge upstream/main`
- `edgemoe` holds this work. Merge `main` into it deliberately, and record which commit results were produced on.

## Changes to transformers itself

Keep these in separate `[lib]` commits that only touch `src/transformers/`, and list them here.

- (none)
