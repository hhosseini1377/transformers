#!/bin/bash
# Exact evaluation of the fixed-tau gates (train_tau_gate_pair.sbatch) at one capacity: two processes share one A100.
#   CAP=32 sbatch edgemoe/slurm/eval_tau_gate.sbatch
# TAG=name_ reads methods_cap32_name_{a,b}.json instead (and names the results the same way).
# THETAS="0.03 0.05" with GATES="<folder of a> <folder of b>" (training folders under tau_gate/) writes the two methods
# files first, from the newest finished run in each folder: every gate with its own scorer at every theta.
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=70GB
#SBATCH --output=outputs/eval_tau_gate_%j.out
cd /home/adeltoosi/transformers
CAP=${CAP:-32}; TAG=${TAG:-}; E=outputs/runs/deepseek_v2_lite_chat/tau_gate_eval
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
if [ -n "$THETAS" ]; then
    .venv/bin/python - $E/methods_cap${CAP}_$TAG $GATES <<'PYEOF' || exit 1
import glob, json, os, sys
base, folders = sys.argv[1], sys.argv[2:]
assert len(folders) == 2, folders
for part, folder in zip("ab", folders):
    run = os.path.dirname(sorted(glob.glob(f"outputs/runs/deepseek_v2_lite_chat/tau_gate/{folder}/*/scorer.pt"))[-1])
    methods = [{"name": f"{folder}_theta{t}", "kind": "gate", "checkpoint": f"{run}/checkpoints/latest.pt",
                "scorer": f"{run}/scorer.pt", "theta": float(t)} for t in os.environ["THETAS"].split()]
    json.dump(methods, open(f"{base}{part}.json", "w"), indent=1)
PYEOF
fi
PIDS=()
for P in a b; do
    .venv/bin/python -u edgemoe/scripts/eval_exact.py --config deepseek_train_gate --capacity $CAP --methods $E/methods_cap${CAP}_$TAG$P.json \
        --out $E/exact_cap${CAP}_$TAG$P.json > $E/eval_cap${CAP}_$TAG$P.log 2>&1 &
    PIDS+=($!)
done
FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
echo "cap $CAP fail=$FAIL $(date)"; exit $FAIL
