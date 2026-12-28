#!/bin/bash
# Qwen3.6-35B-A3B: simultaneous training of the gate and the eviction scorer with a fixed tau, one run on two 45 GB+ GPUs
# of defq (the model needs ~70 GB; its layers are split over the GPUs). Submit from the repo root:
#   CAP=32 LAM=0.5 TAU=4 sbatch edgemoe/slurm/train_tau_gate_qwen.sbatch
# THETA=0.11: a threshold on the expert's share of the top-k weight instead of tau (folder theta0.11_...; TAU is ignored).
# PLAIN=1: the gate without the per-token strength s (gate_features=[]), folder ..._s1_...; BONUS picks the bonus, e.g.
#   PLAIN=1 STEPS=400 THETA=0.11 BONUS=stand_in_only_lost sbatch ...   z - lost
#   also BONUS=stand_in_only_gained (z + gained) and BONUS=stand_in_no_d (z + gained - lost): no d * r in any of the three
# Resubmitting with the same settings continues from the last checkpoint (raise STEPS to train longer).
#SBATCH --nodes 1
#SBATCH --partition=defq
#SBATCH --qos=normal
#SBATCH --exclude=node[01-04],node06
#SBATCH --gres=gpu:2
#SBATCH --time=4-00:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=90GB
#SBATCH --output=outputs/train_tau_gate_qwen_%j.out

cd /home/adeltoosi/transformers
CAP=${CAP:-32}; LAM=${LAM:-0.5}; TAU=${TAU:-4}; BONUS=${BONUS:-stand_in}; ITER=${ITER:-2}; STEPS=${STEPS:-1000}
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
PY=.venv/bin/python
NAME=tau$TAU; SKIP="fixed_tau=$TAU"
[ -n "$THETA" ] && NAME=theta$THETA && SKIP="fixed_theta=$THETA"
PART=$BONUS
[ -n "$PLAIN" ] && PART=${BONUS}_s1 && SKIP="$SKIP gate_features=[]"
OUT=$PWD/outputs/runs/tau_gate/${NAME}_${PART}_iter${ITER}_lam${LAM}_cap${CAP}
mkdir -p $OUT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > outputs/gpu_util_${SLURM_JOB_ID}_qwen.csv &
MONITOR=$!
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
    ARGS="--config train_gate --set model=$PWD/models_files/Qwen3.6-35B-A3B dataset=$PWD/data/chat_v1 device_map=auto gate_type=factored gate_bonus=$BONUS miss_loss=top_m lam=$LAM capacity=$CAP $SKIP mask_iterations=$ITER steps=$STEPS log_every=5 eval_every=200 save_every=50 output_dir=$OUT"
fi
echo "cap $CAP lambda $LAM $SKIP $BONUS on $(hostname)  $(date)"
$PY -u edgemoe/scripts/train_selector_joint.py $ARGS >> $OUT/train.log 2>&1
CODE=$?
kill $MONITOR
echo "exit $CODE  $(date)"
exit $CODE
