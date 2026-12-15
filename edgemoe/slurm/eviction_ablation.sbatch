#!/bin/bash
# Offline comparison of eviction-scorer features and architectures (train_eviction.py, no model). One array task per
# configuration; results in outputs/runs/eviction_offline/feature_ablation/<name>/. Submit from the repo root:
#   sbatch edgemoe/slurm/eviction_ablation.sbatch
# then: python edgemoe/scripts/summarize_eviction.py outputs/runs/eviction_offline/feature_ablation/*
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:1
#SBATCH --array=0-7%4
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH -A punim2662
#SBATCH --output=outputs/eviction_ablation_%A_%a.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

# name, traces, capacities, features, architecture
RUNS=(
    "orig_base_shared original 32,64 base shared"
    "orig_seq_shared original 32,64 seq shared"
    "orig_seqnear_shared original 32,64 seq_near shared"
    "orig_seqnear_head original 32,64 seq_near head"
    "orig_seqnear_separate original 32,64 seq_near separate"
    "gated32_base_shared factored_lam0.5_cap32 32 base shared"
    "gated32_seqnear_shared factored_lam0.5_cap32 32 seq_near shared"
    "gated32_seqnear_head factored_lam0.5_cap32 32 seq_near head"
)
read -r NAME TRACES CAPS FEATURES ARCH <<< "${RUNS[$SLURM_ARRAY_TASK_ID]}"
OUT=outputs/runs/eviction_offline/feature_ablation/$NAME
echo "=== $NAME: traces $TRACES, caps $CAPS, features $FEATURES, arch $ARCH  $(date)"
[ -f $OUT/results.json ] && { echo "done already"; exit 0; }
rm -rf $OUT
$PY -u edgemoe/scripts/train_eviction.py --device cuda --traces data/traces/$TRACES --capacities ${CAPS//,/ } \
    --features $FEATURES --arch $ARCH --out $OUT
echo "EXIT $?  $(date)"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
