#!/bin/bash
# Train the ReMoE baseline, one array task per (lambda_reuse, lambda_KL). Submit from the repo root:
#   sbatch edgemoe/slurm/train_remoe.sbatch                      # all four runs
#   sbatch --array=0 edgemoe/slurm/train_remoe.sbatch            # only the paper's defaults
#   sbatch --array=0 edgemoe/slurm/train_remoe.sbatch steps=4 eval_every=2 eval_sequences=4   # quick check
# Extra arguments are --set overrides for every task.
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:A100:2
# SBATCH --constraint=dlg5             # 80 GB A100 nodes, like the gate training
#SBATCH --array=0-3
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/train_remoe_%A_%a.out

# 0: the paper's defaults; 1: more reuse; 2: aggressive; 3: no trust anchor (the paper's "w/o Trust" ablation)
REUSE=(0.2 0.5 1.0 0.3)
KL=(0.45 0.45 0.2 0.0)
I=$SLURM_ARRAY_TASK_ID

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/train_remoe.py --config remoe \
    --set remoe_lambda_reuse=${REUSE[$I]} remoe_lambda_kl=${KL[$I]} "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
