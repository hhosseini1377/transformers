#!/bin/bash
# Train the factored gate and the learned eviction policy together, alternating (one capacity per job).
#   round 0: the LRU-trained gate (GATE0) and a scorer trained on its LRU-recorded traces
#   round r: 1. fine-tune the gate under scorer r-1          (train_gate.py, init_checkpoint + eviction_scorer)
#            2. record its traces under scorer r-1           (record_traces.py --eviction-scorer)
#            3. train scorer r on them, from scorer r-1      (train_eviction.py --init-scorer, with DAgger)
#            4. closed-loop evaluation of gate r under scorer r and under LRU, and expert diversity
# Every step is skipped if its output exists, so resubmitting continues where a job stopped. Submit from the repo root:
#   sbatch edgemoe/slurm/joint_gate_eviction.sbatch                  # cap 32, 1 round
#   CAP=32 ROUNDS=2 sbatch edgemoe/slurm/joint_gate_eviction.sbatch
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:A100:2
# SBATCH --constraint=dlg5            # deeplearn only (80 GB A100s); feit nodes have no such feature
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/joint_gate_eviction_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
set -o pipefail

CAP=${CAP:-32}
ROUNDS=${ROUNDS:-1}
FT_STEPS=${FT_STEPS:-1000}
LAM=${LAM:-0.5}
declare -A GATE0_OF=([32]=20261104-181451_train_lam0.5_cap32 [64]=20261102-172404_train_lam0.5_cap64)
GATE0=outputs/runs/factored_lru/${GATE0_OF[$CAP]}/checkpoints/latest.pt
TRACES0=data/traces/factored_lam${LAM}_cap${CAP}           # GATE0's traces, recorded under LRU
DIR=outputs/runs/factored_learned_evict/joint_lam${LAM}_cap${CAP}                  # everything of this experiment
mkdir -p $DIR
GATE_SETTINGS="gate_type=factored miss_loss=top_m lam=$LAM capacity=$CAP"
echo "=== joint gate + eviction, cap $CAP, $ROUNDS round(s), gate0 $GATE0  $(date)"

closed_loop() {  # gate, scorer ("" = LRU), name
    [ -f $DIR/eval_$3.json ] && return
    $PY -u edgemoe/scripts/eval_closed_loop.py --checkpoint $1 ${2:+--eviction-scorer $2} --tag joint_cap${CAP}_$3 \
        | tee $DIR/eval_$3.log || exit 1
    cp "$(ls -td outputs/runs/factored_learned_evict/*_closedloop_joint_cap${CAP}_$3 | head -1)/result.json" $DIR/eval_$3.json
}

# round 0: a scorer for GATE0's own (LRU-recorded) routing
SCORER=$DIR/r0_eviction/scorer.pt
if [ ! -f $SCORER ]; then
    $PY -u edgemoe/scripts/train_eviction.py --device cuda --traces $TRACES0 --capacities $CAP --out $DIR/r0_eviction \
        || { echo "EXIT r0 eviction $?"; exit 1; }
fi
closed_loop $GATE0 "" r0_gate_lru
closed_loop $GATE0 $SCORER r0_gate_learned

GATE=$GATE0
for R in $(seq 1 $ROUNDS); do
    echo "=== round $R  $(date)"
    # 1. fine-tune the gate under the current scorer
    RUN=$DIR/r${R}_gate
    if [ ! -f $RUN.path ]; then
        $PY -u edgemoe/scripts/train_gate.py --config train_gate --set $GATE_SETTINGS steps=$FT_STEPS \
            save_every=250 eval_every=250 init_checkpoint=$GATE eviction_scorer=$SCORER \
            | tee $DIR/r${R}_gate.log || { echo "EXIT r$R gate $?"; exit 1; }
        grep -m1 "^run directory:" $DIR/r${R}_gate.log | cut -d' ' -f3 > $RUN.path
    fi
    NEW_GATE=$(cat $RUN.path)/checkpoints/latest.pt
    # 2. its traces, with the cache simulated by the same scorer
    TRACES=data/traces/joint_lam${LAM}_cap${CAP}_r${R}
    if [ ! -f $TRACES/meta.json ] || ! grep -q '"finished"' $TRACES/meta.json; then
        rm -rf $TRACES  # gated traces carry the cache: no partial resume
        $PY -u edgemoe/scripts/record_traces.py --checkpoint $NEW_GATE --capacity $CAP --eviction-scorer $SCORER \
            --splits val train --max-sequences 1500 --device-map auto --out $TRACES \
            || { echo "EXIT r$R traces $?"; exit 1; }
    fi
    # 3. the next scorer, from the current one, on the new routing
    NEW_SCORER=$DIR/r${R}_eviction/scorer.pt
    if [ ! -f $NEW_SCORER ]; then
        $PY -u edgemoe/scripts/train_eviction.py --device cuda --traces $TRACES --capacities $CAP \
            --init-scorer $SCORER --out $DIR/r${R}_eviction || { echo "EXIT r$R eviction $?"; exit 1; }
    fi
    # 4. closed loop: the new gate under the new scorer, and under LRU
    closed_loop $NEW_GATE $NEW_SCORER r${R}_gate_learned
    closed_loop $NEW_GATE "" r${R}_gate_lru
    GATE=$NEW_GATE
    SCORER=$NEW_SCORER
done

echo "=== expert diversity (val)"
$PY -u edgemoe/scripts/trace_stats.py data/traces/original $TRACES0 data/traces/joint_lam${LAM}_cap${CAP}_r* \
    | tee $DIR/diversity.txt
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
