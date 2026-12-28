#!/bin/bash
# Exact evaluation of two ablation runs (train_ablation.sbatch) over a sweep of theta; the two share one A100.
#   VARIANTS="no_s no_d" sbatch edgemoe/slurm/eval_ablation.sbatch
# Also: full_lru, the full method's gate served with LRU instead of its scorer (no training of its own).
# Results: outputs/runs/deepseek_v2_lite_chat/ablations/exact_<variant>_lam<L>_cap<C>_seed<S>.json (compare.py there).
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=70GB
#SBATCH --output=outputs/eval_ablation_%j.out
cd /home/adeltoosi/transformers
CAP=${CAP:-32}; LAM=${LAM:-0.5}; SEED=${SEED:-0}; SEQS=${SEQS:-64}; ROOT=outputs/runs/deepseek_v2_lite_chat/ablations
export THETAS=${THETAS:-"0.03 0.035 0.04 0.05 0.06 0.07 0.08 0.12 0.18"}
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
PIDS=()
for V in $VARIANTS; do
    TAG=${V}_lam${LAM}_cap${CAP}_seed${SEED}
    .venv/bin/python - $V $TAG $ROOT $LAM $CAP $SEED <<'PYEOF' || exit 1
import glob, json, os, sys
variant, tag, root, lam, cap, seed = sys.argv[1:]
trained = "full" if variant == "full_lru" else variant
folder = f"{root}/{trained}_lam{lam}_cap{cap}_seed{seed}"
if trained == "full" and seed == "0":  # trained before the ablations
    folder = f"{root}/../tau_gate/theta0.05_stand_in_iter2_lam{lam}_cap{cap}"
run = os.path.dirname(sorted(glob.glob(f"{folder}/*/scorer.pt"))[-1])  # scorer.pt: written when training is over
method = {"kind": "gate", "checkpoint": f"{run}/checkpoints/latest.pt"}
if variant not in ("lru", "full_lru"):  # those evict by LRU
    method["scorer"] = f"{run}/scorer.pt"
json.dump([{"name": f"{variant}_theta{t}", **method, "theta": float(t)} for t in os.environ["THETAS"].split()],
          open(f"{root}/methods_{tag}.json", "w"), indent=1)
PYEOF
    .venv/bin/python -u edgemoe/scripts/eval_exact.py --config deepseek_train_gate --capacity $CAP --sequences $SEQS \
        --methods $ROOT/methods_$TAG.json --out $ROOT/exact_$TAG.json > $ROOT/eval_$TAG.log 2>&1 &
    PIDS+=($!)
done
FAIL=0; for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
echo "$VARIANTS fail=$FAIL $(date)"; exit $FAIL
