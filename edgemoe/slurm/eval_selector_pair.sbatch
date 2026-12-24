#!/bin/bash
# Exact evaluation of the gate + scorer + selector runs at one capacity (fitcluster): learned skipping, the same gates
# with fixed tau 1..6, and the original routers with LRU. Two processes (lambda 0.1/0.5 and 1.0/2.0) share one GPU: one
# alone keeps an A100 only ~30% busy, below FITCluster's 50% rule for jobs over an hour. Submit from the repo root:
#   CAP=16 sbatch edgemoe/slurm/eval_selector_pair.sbatch
#   on an A40: CAP=16 PARTS=low sbatch -p defq --qos=normal -w node07 -c 2 edgemoe/slurm/eval_selector_pair.sbatch
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=70GB
#SBATCH --output=outputs/eval_selector_%j.out

cd /home/adeltoosi/transformers
PY=.venv/bin/python
CAP=${CAP:-32}
PARTS=${PARTS:-"low high"}
export PYTORCH_ALLOC_CONF=expandable_segments:True
E=outputs/runs/deepseek_v2_lite_chat/selector_eval
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > outputs/gpu_util_${SLURM_JOB_ID}_eval_cap$CAP.csv &
MONITOR=$!
PIDS=()
for P in $PARTS; do
    $PY -u edgemoe/scripts/eval_exact.py --config deepseek_train_gate --capacity $CAP --methods $E/methods_cap${CAP}_$P.json \
        --out $E/exact_cap${CAP}_$P.json > outputs/eval_selector_${SLURM_JOB_ID}_cap${CAP}_$P.out 2>&1 &
    PIDS+=($!)
done
FAIL=0
for p in "${PIDS[@]}"; do wait $p || FAIL=1; done
kill $MONITOR
echo "cap $CAP parts $PARTS fail=$FAIL $(date)"
exit $FAIL
