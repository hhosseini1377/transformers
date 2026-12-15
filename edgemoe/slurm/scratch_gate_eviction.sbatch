#!/bin/bash
# The factored gate and the learned eviction policy, both trained from scratch (nothing trained under LRU):
#   1. scorer 0 from scratch on the original routers' traces (valid for any cache policy)
#   2. the gate from the original router (full training), its cache simulated by scorer 0 throughout
#   3. the new gate's traces, recorded under scorer 0
#   4. scorer 1 from scratch on those traces (the new gate's routing)
#   5. closed-loop evaluation of the new gate under scorer 1, scorer 0 and LRU; expert diversity
# Every step is skipped if its output exists, so resubmitting continues where a job stopped. Submit from the repo root:
#   sbatch edgemoe/slurm/scratch_gate_eviction.sbatch                # cap 32, lambda 0.5
#   CAP=64 sbatch edgemoe/slurm/scratch_gate_eviction.sbatch
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:A100:2
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/scratch_gate_eviction_%j.out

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
DIR=$RUNS/factored_learned_evict/scratch_lam${LAM}_cap${CAP}
mkdir -p $DIR
# the same gate settings as the LRU-trained factored gates (20261104-181451 / 20261102-172404)
GATE_SETTINGS="gate_type=factored miss_loss=top_m lam=$LAM capacity=$CAP save_every=100"
echo "=== gate + eviction from scratch, cap $CAP, lambda $LAM  $(date)"

closed_loop() {  # gate, scorer ("" = LRU), name
    [ -f $DIR/eval_$3.json ] && return
    $PY -u edgemoe/scripts/eval_closed_loop.py --config $CONFIG --checkpoint $1 ${2:+--eviction-scorer $2} --tag scratch_lam${LAM}_cap${CAP}_$3 \
        | tee $DIR/eval_$3.log || exit 1
    cp "$(ls -td $RUNS/factored_learned_evict/*_closedloop_scratch_lam${LAM}_cap${CAP}_$3 | head -1)/result.json" $DIR/eval_$3.json
}

# 1. scorer 0 on the original routers' traces
SCORER0=$DIR/s0_eviction/scorer.pt
if [ ! -f $SCORER0 ]; then
    $PY -u edgemoe/scripts/train_eviction.py --device cuda --num-experts $NUM_EXPERTS --traces $TRACES_ROOT/original --capacities $CAP \
        --out $DIR/s0_eviction || { echo "EXIT scorer 0 $?"; exit 1; }
fi

# 2. the gate from scratch under scorer 0; the log names its run directory at once, so a restart resumes that run
if [ ! -f $DIR/gate.done ]; then
    if grep -q "^run directory:" $DIR/gate.log 2>/dev/null; then
        RUN=$(grep -m1 "^run directory:" $DIR/gate.log | cut -d' ' -f3)
        echo "resuming $RUN"
        $PY -u edgemoe/scripts/train_gate.py --resume $RUN | tee -a $DIR/gate.log || { echo "EXIT gate $?"; exit 1; }
    else
        $PY -u edgemoe/scripts/train_gate.py --config $CONFIG --set $GATE_SETTINGS steps=$STEPS \
            eviction_scorer=$SCORER0 | tee $DIR/gate.log || { echo "EXIT gate $?"; exit 1; }
    fi
    touch $DIR/gate.done
fi
RUN=$(grep -m1 "^run directory:" $DIR/gate.log | cut -d' ' -f3)
GATE=$RUN/checkpoints/latest.pt

# 3. its traces under scorer 0
TRACES=$TRACES_ROOT/scratch_lam${LAM}_cap${CAP}
if [ ! -f $TRACES/meta.json ] || ! grep -q '"finished"' $TRACES/meta.json; then
    rm -rf $TRACES  # gated traces carry the cache: no partial resume
    $PY -u edgemoe/scripts/record_traces.py --config $CONFIG --checkpoint $GATE --capacity $CAP --eviction-scorer $SCORER0 \
        --splits val train --max-sequences 1500 --device-map $DEVICE_MAP --out $TRACES || { echo "EXIT traces $?"; exit 1; }
fi

# 4. scorer 1 from scratch on the new gate's routing
SCORER1=$DIR/s1_eviction/scorer.pt
if [ ! -f $SCORER1 ]; then
    $PY -u edgemoe/scripts/train_eviction.py --device cuda --num-experts $NUM_EXPERTS --traces $TRACES --capacities $CAP --out $DIR/s1_eviction \
        || { echo "EXIT scorer 1 $?"; exit 1; }
fi

# 5. closed loop
closed_loop $GATE $SCORER1 gate_learned_s1
closed_loop $GATE $SCORER0 gate_learned_s0
closed_loop $GATE "" gate_lru

echo "=== expert diversity (val)"
STATS=($TRACES_ROOT/original)  # the LRU-trained gate's traces exist only for some lambdas
[ -d $TRACES_ROOT/factored_lam${LAM}_cap${CAP}/val ] && STATS+=($TRACES_ROOT/factored_lam${LAM}_cap${CAP})
$PY -u edgemoe/scripts/trace_stats.py --num-experts $NUM_EXPERTS "${STATS[@]}" $TRACES | tee $DIR/diversity.txt
echo "=== closed-loop summary"
$PY - <<EOF | tee $DIR/summary.txt
import json, glob
print(f"{'gate / eviction':26s}{'val KL':>9s}{'decode miss':>13s}")
for f in sorted(glob.glob("$DIR/eval_*.json")):
    r = json.load(open(f))
    print(f"{f.split('eval_')[-1][:-5]:26s}{r['val_kl']:9.4f}{r['val_counted_miss']:13.4f}")
EOF
echo "ALL DONE $(date)"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
