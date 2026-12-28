#!/bin/bash
# Which part of the shift the gate needs, with s = 1 and no d * r; every other setting as in train_ablation.sbatch
# (stand_in gate + learned eviction trained together, theta 0.05, lambda 0.5, seed 0). Submit from the repo root:
#   STEPS=400 VARIANTS="only_lost only_gained" sbatch edgemoe/slurm/train_gate_parts.sbatch
#   only_gained  z + gained        only_lost  z - lost        gained_lost  z + gained - lost
# also every variant of train_ablation.sbatch. Two run at a time on one A100: one alone falls below the 50% utilisation
# the A100 policy requires. The learning rate is constant, so STEPS=400 is the first part of a 1,000-step run:
# resubmitting with a larger STEPS continues it. Runs go to outputs/runs/deepseek_v2_lite_chat/ablations/.
# A name may end in @<seed> (only_lost@1). CHECK=1: 4 steps of each, into ablations/check_<job>/.
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --output=outputs/train_gate_parts_%j.out
cd /home/adeltoosi/transformers
CAP=${CAP:-32}; LAM=${LAM:-0.5}; THETA=${THETA:-0.05}; SEED=${SEED:-0}; STEPS=${STEPS:-1000}
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
ROOT=$PWD/outputs/runs/deepseek_v2_lite_chat/ablations; WARMUP=200
EXTRA=(eval_every=100 save_every=100)
if [ -n "$CHECK" ]; then
    ROOT=$ROOT/check_$SLURM_JOB_ID; STEPS=4; WARMUP=1
    EXTRA=(eval_every=4 save_every=4 log_every=1 eval_sequences=2 feature_calibration_sequences=4)
fi
folder() { echo $ROOT/${1}_lam${LAM}_cap${CAP}_seed${SEED}; }
run() {  # one variant, from its last checkpoint if it has one
    local V=${1%@*} OUT RUN ARGS SET SEED=$SEED; [[ $1 == *@* ]] && SEED=${1#*@}; OUT=$(folder $V); mkdir -p $OUT
    SET=(gate_type=factored gate_bonus=stand_in miss_loss=top_m lam=$LAM capacity=$CAP fixed_theta=$THETA mask_iterations=2
         steps=$STEPS seed=$SEED joint_warmup_steps=$WARMUP "${EXTRA[@]}" output_dir=$OUT)
    case $V in
        full) ;;
        no_s) SET+=("gate_features=[]") ;;
        no_d|no_gained|no_lost) SET+=(gate_bonus=stand_in_$V) ;;
        no_swap) SET+=(gate_bonus=diag) ;;
        only_gained|only_lost) SET+=(gate_bonus=stand_in_$V "gate_features=[]") ;;
        gained_lost) SET+=(gate_bonus=stand_in_no_d "gate_features=[]") ;;
        lru) SET+=(joint_warmup_steps=1000000000) ;;
        sequential) RUN=$(ls -d $(folder lru)/*/scorer.pt | tail -1)  # written when the gate's training is over
            [ -n "$RUN" ] || { echo "sequential: train lru first"; return 1; }
            SET+=(selector_train_gate=false init_checkpoint=$(dirname $RUN)/checkpoints/latest.pt) ;;
        *) echo "unknown variant $V"; return 1 ;;
    esac
    RUN=$(ls -d $OUT/*/checkpoints/latest.pt 2>/dev/null | tail -1)
    ARGS=(--config deepseek_train_gate --set "${SET[@]}")
    if [ -n "$RUN" ]; then
        RUN=$(dirname $(dirname $RUN)); ARGS=(--resume $RUN)
        sed -i -E "s/\"steps\": [0-9]+/\"steps\": $STEPS/" $RUN/config.json  # may train for longer than it was started for
    fi
    .venv/bin/python -u edgemoe/scripts/train_selector_joint.py "${ARGS[@]}" >> $OUT/train.log 2>&1
    local CODE=$?; echo "$1 exit $CODE  $(date)"; return $CODE
}
chain() { for V in ${1//+/ }; do run $V || return 1; done; }
UTIL=outputs/gpu_util_${SLURM_JOB_ID}_ablation.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $UTIL &
MONITOR=$!
echo "$VARIANTS: cap $CAP lambda $LAM theta $THETA seed $SEED on $(hostname)  $(date)"
FAIL=0; SLOTS=($VARIANTS)
for ((i = 0; i < ${#SLOTS[@]}; i += 2)); do  # two at a time
    PIDS=()
    for S in "${SLOTS[@]:i:2}"; do chain $S & PIDS+=($!); done
    for P in "${PIDS[@]}"; do wait $P || FAIL=1; done
done
kill $MONITOR
awk -F', ' '{s += $2; if ($3 > m) m = $3} END {print "GPU use " s / NR "%, peak memory " m " MiB"}' $UTIL
echo "fail=$FAIL $(date)"; exit $FAIL
