#!/bin/bash
# Exact evaluation of the fixed-tau gates (train_tau_gate_pair.sbatch) at one capacity: two processes share one A100.
#   CAP=32 sbatch edgemoe/slurm/eval_tau_gate.sbatch
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=70GB
#SBATCH --output=outputs/eval_tau_gate_%j.out
cd /home/adeltoosi/transformers
CAP=${CAP:-32}; E=outputs/runs/deepseek_v2_lite_chat/tau_gate_eval
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
PIDS=()
for P in a b; do
    .venv/bin/python -u edgemoe/scripts/eval_exact.py --config deepseek_train_gate --capacity $CAP --methods $E/methods_cap${CAP}_$P.json \
        --out $E/exact_cap${CAP}_$P.json > $E/eval_cap${CAP}_$P.log 2>&1 &
    PIDS+=($!)
done
FAIL=0; for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
echo "cap $CAP fail=$FAIL $(date)"; exit $FAIL
