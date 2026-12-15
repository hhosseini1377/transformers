#!/bin/bash
# Train the factored gate and the learned eviction policy together in one loop (scripts/train_joint.py), then evaluate
# the result in closed loop (the gate under its own scorer, and under LRU) and record its val routing for expert
# diversity. Resubmitting resumes the training run. Submit from the repo root:
#   sbatch edgemoe/slurm/train_joint.sbatch                    # cap 32, lambda 0.5, 3000 steps
#   CAP=64 LAM=0.5 sbatch edgemoe/slurm/train_joint.sbatch
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:A100:2
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/train_joint_%j.out

if [ -n "$SLURM_JOB_ID" ] && command -v module > /dev/null; then  # also runs with bash on GPUs you hold
    module purge
    module load GCCcore/11.3.0
    module load CUDA/12.4.1
    module load Miniconda3/23.10.0-1
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate edgemoe
fi
cd /data/gpfs/projects/punim2662/transformers
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
set -o pipefail
source edgemoe/slurm/model_env.sh  # MODEL=qwen (default) or deepseek

CAP=${CAP:-32}
LAM=${LAM:-0.5}
STEPS=${STEPS:-3000}
DIR=$RUNS/factored_learned_evict/truejoint_lam${LAM}_cap${CAP}
mkdir -p $DIR
echo "=== gate + eviction trained together, cap $CAP, lambda $LAM, $STEPS steps  $(date)"

# 1. joint training (the log names the run directory at once: a restart resumes that run)
if [ ! -f $DIR/train.done ]; then
    if grep -q "^run directory:" $DIR/train.log 2>/dev/null; then
        RUN=$(grep -m1 "^run directory:" $DIR/train.log | cut -d' ' -f3)
        $PY -u edgemoe/scripts/train_joint.py --resume $RUN | tee -a $DIR/train.log || { echo "EXIT train $?"; exit 1; }
    else
        $PY -u edgemoe/scripts/train_joint.py --config $CONFIG --set gate_type=factored miss_loss=top_m \
            lam=$LAM capacity=$CAP steps=$STEPS save_every=100 | tee $DIR/train.log || { echo "EXIT train $?"; exit 1; }
    fi
    touch $DIR/train.done
fi
RUN=$(grep -m1 "^run directory:" $DIR/train.log | cut -d' ' -f3)
GATE=$RUN/checkpoints/latest.pt
SCORER=$RUN/scorer.pt

# 2. closed loop: the gate under its own scorer, and under LRU
for EVAL in learned lru; do
    [ -f $DIR/eval_$EVAL.json ] && continue
    $PY -u edgemoe/scripts/eval_closed_loop.py --config $CONFIG --checkpoint $GATE \
        $([ $EVAL = learned ] && echo "--eviction-scorer $SCORER") --tag truejoint_lam${LAM}_cap${CAP}_$EVAL \
        | tee $DIR/eval_$EVAL.log || exit 1
    cp "$(ls -td $RUNS/factored_learned_evict/*_closedloop_truejoint_lam${LAM}_cap${CAP}_$EVAL | head -1)/result.json" $DIR/eval_$EVAL.json
done

# 3. its val routing under its scorer, for expert diversity
TRACES=$TRACES_ROOT/truejoint_lam${LAM}_cap${CAP}
if [ ! -f $TRACES/meta.json ] || ! grep -q '"finished"' $TRACES/meta.json; then
    rm -rf $TRACES
    $PY -u edgemoe/scripts/record_traces.py --config $CONFIG --checkpoint $GATE --capacity $CAP --eviction-scorer $SCORER \
        --splits val --device-map $DEVICE_MAP --out $TRACES || { echo "EXIT traces $?"; exit 1; }
fi
STATS=($TRACES_ROOT/original)  # the LRU-trained gate's traces exist only for some lambdas
[ -d $TRACES_ROOT/factored_lam${LAM}_cap${CAP}/val ] && STATS+=($TRACES_ROOT/factored_lam${LAM}_cap${CAP})
$PY -u edgemoe/scripts/trace_stats.py --num-experts $NUM_EXPERTS "${STATS[@]}" $TRACES | tee $DIR/diversity.txt

echo "=== closed-loop summary"
$PY - <<EOF | tee $DIR/summary.txt
import json, glob
print(f"{'eviction':12s}{'val KL':>9s}{'decode miss':>13s}")
for f in sorted(glob.glob("$DIR/eval_*.json")):
    r = json.load(open(f))
    print(f"{f.split('eval_')[-1][:-5]:12s}{r['val_kl']:9.4f}{r['val_counted_miss']:13.4f}")
EOF
echo "ALL DONE $(date)"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
