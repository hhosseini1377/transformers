#!/bin/bash
# Simultaneous training of the gate and the eviction scorer with a fixed tau (no selector): one run per lambda, two
# sharing one A100 (one alone falls below the 50% utilisation the A100 policy requires). Submit from the repo root:
#   CAP=32 TAU=3 BONUS=stand_in LAMS="0.1 0.5" ITER=2 STEPS=1000 sbatch edgemoe/slurm/train_tau_gate_pair.sbatch
# TAU=0: a learned selector picks tau per token and layer (folder adaptive_...; it switches on at step 300).
# TAU=topk: no skipping in training, all top-k experts always run (folder topk_...): the learned selector never switches on.
# THETA=0.05: a weight threshold instead of tau (folder theta0.05_...); TAU is then ignored.
# Resubmitting with the same settings continues each run from its last checkpoint (raise STEPS to train longer).
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --output=outputs/train_tau_gate_%j.out

cd /home/adeltoosi/transformers
CAP=${CAP:-32}; TAU=${TAU:-3}; BONUS=${BONUS:-stand_in}; LAMS=${LAMS:-"0.1 0.5"}; ITER=${ITER:-2}; STEPS=${STEPS:-1000}
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))
PY=.venv/bin/python
ROOT=outputs/runs/deepseek_v2_lite_chat/tau_gate
NAME=tau$TAU; SKIP="fixed_tau=$TAU"
[ "$TAU" = 0 ] && NAME=adaptive
[ "$TAU" = topk ] && NAME=topk && SKIP="fixed_tau=0 selector_start=1000000000"
[ -n "$THETA" ] && NAME=theta$THETA && SKIP="fixed_theta=$THETA"
UTIL=outputs/gpu_util_${SLURM_JOB_ID}_tau_gate.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $UTIL &
MONITOR=$!
RUN_PIDS=()
GPUS=(${CUDA_VISIBLE_DEVICES//,/ })  # with several GPUs (--gres=gpu:2) the runs take turns: one each
for LAM in $LAMS; do
    OUT=$ROOT/${NAME}_${BONUS}_iter${ITER}_lam${LAM}_cap${CAP}
    mkdir -p $OUT
    RUN=$(ls -d $OUT/*/checkpoints/latest.pt 2>/dev/null | tail -1)
    if [ -n "$RUN" ]; then
        RUN=$(dirname $(dirname $RUN))
        $PY - $RUN/config.json $STEPS <<'PYEOF'
import json, sys
path, steps = sys.argv[1], int(sys.argv[2])
saved = json.load(open(path))
saved["config"]["steps"] = max(steps, saved["config"]["steps"])
json.dump(saved, open(path, "w"), indent=2)
PYEOF
        ARGS="--resume $RUN"
    else
        ARGS="--config deepseek_train_gate --set gate_type=factored gate_bonus=$BONUS miss_loss=top_m lam=$LAM capacity=$CAP $SKIP mask_iterations=$ITER steps=$STEPS eval_every=100 save_every=100 output_dir=$PWD/$OUT"
    fi
    [ ${#GPUS[@]} -gt 1 ] && export CUDA_VISIBLE_DEVICES=${GPUS[$(( ${#RUN_PIDS[@]} % ${#GPUS[@]} ))]}
    ( $PY -u edgemoe/scripts/train_selector_joint.py $ARGS >> $OUT/train.log 2>&1; echo "lambda $LAM exit $?  $(date)" ) &
    RUN_PIDS+=($!)
done
wait "${RUN_PIDS[@]}"
kill $MONITOR 2>/dev/null
echo "mean GPU utilisation: $(awk -F', ' '{s+=$2; n++} END{printf "%.1f%%", s/n}' $UTIL)"
echo "ALL DONE $(date)"
