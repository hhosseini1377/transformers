#!/bin/bash
# Ablations of the final method on DeepSeek: stand_in gate + learned eviction trained together, theta 0.05, lambda 0.5.
# Each variant leaves out one part and keeps every other setting. Two run at a time on one A100 (one alone falls below the
# 50% utilisation the A100 policy requires). Submit from the repo root:
#   VARIANTS="no_s no_d" sbatch edgemoe/slurm/train_ablation.sbatch
#   full        the method itself (for more seeds; seed 0 is tau_gate/theta0.05_stand_in_iter2_lam0.5_cap32)
#   no_s        the per-token strength s is fixed at 1
#   no_d        no d * r: cached experts get no bonus of their own
#   no_gained   cached stand-ins gain nothing (uncached experts still lose)
#   no_lost     uncached experts lose nothing (cached stand-ins still gain)
#   no_swap     neither: only s * d * r is left
#   lru         the gate trained with LRU eviction, no scorer
#   sequential  that gate, frozen, and the scorer trained on it: needs lru first ("lru+sequential": one after the other)
# Runs go to outputs/runs/deepseek_v2_lite_chat/ablations/<variant>_lam<L>_cap<C>_seed<S>/. Resubmitting continues them.
# CHECK=1: 4 steps of each variant, two at a time, into ablations/check_<job>/.
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --output=outputs/train_ablation_%j.out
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
    local V=$1 OUT RUN ARGS SET; OUT=$(folder $V); mkdir -p $OUT
    SET=(gate_type=factored gate_bonus=stand_in miss_loss=top_m lam=$LAM capacity=$CAP fixed_theta=$THETA mask_iterations=2
         steps=$STEPS seed=$SEED joint_warmup_steps=$WARMUP "${EXTRA[@]}" output_dir=$OUT)
    case $V in
        full) ;;
        no_s) SET+=("gate_features=[]") ;;
        no_d|no_gained|no_lost) SET+=(gate_bonus=stand_in_$V) ;;
        no_swap) SET+=(gate_bonus=diag) ;;
        lru) SET+=(joint_warmup_steps=1000000000) ;;
        sequential) RUN=$(ls -d $(folder lru)/*/scorer.pt | tail -1)  # written when the gate's training is over
            [ -n "$RUN" ] || { echo "sequential: train lru first"; return 1; }
            SET+=(selector_train_gate=false init_checkpoint=$(dirname $RUN)/checkpoints/latest.pt) ;;
        *) echo "unknown variant $V"; return 1 ;;
    esac
    RUN=$(ls -d $OUT/*/checkpoints/latest.pt 2>/dev/null | tail -1)
    ARGS=(--config deepseek_train_gate --set "${SET[@]}")
    [ -n "$RUN" ] && ARGS=(--resume $(dirname $(dirname $RUN)))
    .venv/bin/python -u edgemoe/scripts/train_selector_joint.py "${ARGS[@]}" >> $OUT/train.log 2>&1
    local CODE=$?; echo "$V exit $CODE  $(date)"; return $CODE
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
