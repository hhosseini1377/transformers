#!/bin/bash
# Learned eviction for the other routing methods (cap 32 by default, CAP=64 for 64), compared like the factored gate + learned eviction rows:
# each method's routing recorded under LRU (exact for routers that ignore the cache), a scorer trained offline on it
# (train_eviction.py), then closed-loop evaluation under LRU and under that scorer (eval_closed_loop.py, 64 val seqs).
#   original routers : at cap 32 the sequential experiment's scorer 0; otherwise a scorer trained on the original
#                      traces here
#   fixed bias       : lambda 0.5 and 0.7 (they bracket the factored gates' KL ~0.056)
#   ReMoE            : the paper's setting (reuse 0.2, KL 0.45)
# Every step is skipped if its output exists (resubmitting continues). Submit from the repo root:
#   sbatch edgemoe/slurm/other_methods_eviction.sbatch
#   CAP=64 sbatch edgemoe/slurm/other_methods_eviction.sbatch
# or in parts, in parallel on GPUs you already hold (PARTS: any of original bias0.5 bias0.7 remoe):
#   CUDA_VISIBLE_DEVICES=0,1 PARTS="bias0.5" bash edgemoe/slurm/other_methods_eviction.sbatch
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:A100:2
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/other_methods_eviction_%j.out

if [ -n "$SLURM_JOB_ID" ] && command -v module > /dev/null; then
    module purge
    module load GCCcore/11.3.0
    module load CUDA/12.4.1
    module load Miniconda3/23.10.0-1
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate edgemoe
fi
cd /data/gpfs/projects/punim2662/transformers
PARTS=${PARTS:-"original bias0.5 bias0.7 remoe"}
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
set -o pipefail
source edgemoe/slurm/model_env.sh  # MODEL=qwen (default) or deepseek

CAP=${CAP:-32}
DIR=$RUNS/factored_learned_evict/other_methods_cap${CAP}
mkdir -p $DIR
if [ $MODEL = qwen ]; then
    declare -A BIAS_OF=([32]=20261105-132028_bias_cap32 [64]=20261104-151054_bias_cap64)  # bias sweeps' logit scales
    BIAS=outputs/runs/baselines/${BIAS_OF[$CAP]}/logit_scales.json
    REMOE=outputs/runs/remoe/20261122-031227_remoe_reuse0.2_kl0.45/checkpoints/latest.pt
else  # the model's latest bias sweep at this capacity and its ReMoE run (paper settings)
    BIAS=$(ls -td $RUNS/baselines/*_bias_cap${CAP} 2>/dev/null | head -1)/logit_scales.json
    REMOE=$(ls -td $RUNS/remoe/*_remoe_reuse0.2_kl0.45 2>/dev/null | head -1)/checkpoints/latest.pt
fi
if [ $MODEL = qwen ] && [ $CAP = 32 ]; then  # the scorer the cap-32 rows were computed with
    SCORER_ORIGINAL=$RUNS/factored_learned_evict/scratch_lam0.5_cap32/s0_eviction/scorer.pt
else
    SCORER_ORIGINAL=$DIR/original_eviction/scorer.pt
fi
echo "=== learned eviction for the other methods, cap $CAP  $(date)"

evaluate() {  # name, scorer ("" = LRU), router arguments...
    local name=$1 scorer=$2; shift 2
    [ -f $DIR/eval_$name.json ] && return
    $PY -u edgemoe/scripts/eval_closed_loop.py --config $CONFIG "$@" --capacity $CAP ${scorer:+--eviction-scorer $scorer} \
        --tag othermethods_cap${CAP}_$name | tee $DIR/eval_$name.log || { echo "EXIT eval $name"; exit 1; }
    cp "$(ls -td $RUNS/factored_learned_evict/*_closedloop_othermethods_cap${CAP}_$name | head -1)/result.json" \
        $DIR/eval_$name.json
}

method() {  # name, traces dir, router arguments...: record traces, train a scorer, evaluate under LRU and it
    local name=$1 traces=$2; shift 2
    if [ ! -f $traces/meta.json ] || ! grep -q '"finished"' $traces/meta.json; then
        rm -rf $traces
        $PY -u edgemoe/scripts/record_traces.py --config $CONFIG "$@" --capacity $CAP --splits val train --max-sequences 1500 \
            --device-map $DEVICE_MAP --out $traces || { echo "EXIT traces $name"; exit 1; }
    fi
    if [ ! -f $DIR/${name}_eviction/scorer.pt ]; then
        $PY -u edgemoe/scripts/train_eviction.py --device cuda --num-experts $NUM_EXPERTS --traces $traces --capacities $CAP \
            --out $DIR/${name}_eviction || { echo "EXIT eviction $name"; exit 1; }
    fi
    evaluate ${name}_lru "" "$@"
    evaluate ${name}_learned $DIR/${name}_eviction/scorer.pt "$@"
}

echo "parts: $PARTS"
for PART in $PARTS; do
    case $PART in
        original)  # the original routers' traces exist (valid for any cache); a scorer for this capacity
            if [ ! -f $SCORER_ORIGINAL ]; then
                $PY -u edgemoe/scripts/train_eviction.py --device cuda --num-experts $NUM_EXPERTS --traces $TRACES_ROOT/original --capacities $CAP \
                    --out $DIR/original_eviction || { echo "EXIT eviction original"; exit 1; }
            fi
            evaluate original_lru "" --original
            evaluate original_learned $SCORER_ORIGINAL --original ;;
        bias0.5) [ -f $BIAS ] || { echo "no bias logit scales for cap $CAP"; exit 1; }
                 method bias0.5 $TRACES_ROOT/bias_gap_lam0.5_cap${CAP} --bias-file $BIAS --bias-lambda 0.5 ;;
        bias0.7) [ -f $BIAS ] || { echo "no bias logit scales for cap $CAP"; exit 1; }
                 method bias0.7 $TRACES_ROOT/bias_gap_lam0.7_cap${CAP} --bias-file $BIAS --bias-lambda 0.7 ;;
        remoe) [ -f $REMOE ] || { echo "no ReMoE checkpoint"; exit 1; }
               method remoe $TRACES_ROOT/remoe_reuse0.2_kl0.45 --router-weights $REMOE ;;
        *) echo "unknown part $PART"; exit 1 ;;
    esac
done

echo "=== summary"
$PY - <<EOF | tee $DIR/summary.txt
import json, glob
print(f"{'method / eviction':24s}{'val KL':>9s}{'decode miss':>13s}")
for f in sorted(glob.glob("$DIR/eval_*.json")):
    r = json.load(open(f))
    print(f"{f.split('eval_')[-1][:-5]:24s}{r['val_kl']:9.4f}{r['val_counted_miss']:13.4f}")
EOF
echo "ALL DONE $(date)"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
