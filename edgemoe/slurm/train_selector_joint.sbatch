#!/bin/bash
# Train the gate, the eviction scorer and the τ selector together (scripts/train_selector_joint.py). Resubmitting
# resumes the run. Evaluate the result with the exact evaluator (method option "selector"). Submit from the repo root:
#   MODEL=deepseek CAP=32 LAM=0.5 sbatch edgemoe/slurm/train_selector_joint.sbatch            # B: factored gate
#   MODEL=deepseek CAP=32 LAM=0.5 GATE=orig sbatch edgemoe/slurm/train_selector_joint.sbatch  # A: original gate
#   MODEL=qwen ... sbatch --gres=gpu:2 edgemoe/slurm/train_selector_joint.sbatch         # Qwen needs 2 GPUs
#   smoke test: TAG=smoke STEPS=8 START=4 EXTRA="joint_warmup_steps=2 eval_every=4 eval_sequences=4" ...
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --output=outputs/train_selector_joint_%j.out

cd /home/adeltoosi/transformers
PY=/home/adeltoosi/transformers/.venv/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
set -o pipefail
source edgemoe/slurm/model_env.sh  # MODEL=qwen (default) or deepseek

CAP=${CAP:-32}
LAM=${LAM:-0.5}
STEPS=${STEPS:-3000}
GATE=${GATE:-gate}  # gate: train the factored gate too; orig: keep the original router
START=${START:-300}  # gate step at which the selector switches on
[ $GATE = orig ] && TRAIN_GATE=false || TRAIN_GATE=true
DIR=$RUNS/selector_joint/sel_${GATE}_lam${LAM}_cap${CAP}${TAG:+_$TAG}
mkdir -p $DIR
echo "=== gate ($GATE) + eviction + selector, cap $CAP, lambda $LAM, $STEPS steps, selector from $START  $(date)"

if [ ! -f $DIR/train.done ]; then
    if grep -q "^run directory:" $DIR/train.log 2>/dev/null; then
        RUN=$(grep -m1 "^run directory:" $DIR/train.log | cut -d' ' -f3)
        $PY -u edgemoe/scripts/train_selector_joint.py --resume $RUN | tee -a $DIR/train.log || { echo "EXIT train $?"; exit 1; }
    else
        $PY -u edgemoe/scripts/train_selector_joint.py --config $CONFIG --set gate_type=factored miss_loss=top_m \
            lam=$LAM capacity=$CAP steps=$STEPS save_every=100 selector_start=$START selector_train_gate=$TRAIN_GATE $EXTRA \
            | tee $DIR/train.log || { echo "EXIT train $?"; exit 1; }
    fi
    touch $DIR/train.done
fi
echo "ALL DONE $(date)"

