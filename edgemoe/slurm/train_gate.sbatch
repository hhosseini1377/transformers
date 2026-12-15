#!/bin/bash
# Train the cache-aware gates, one array task per lambda. Submit from the repo root:
#   sbatch edgemoe/slurm/train_gate.sbatch                   # all lambdas
#   sbatch --array=2 edgemoe/slurm/train_gate.sbatch         # only LAMS[2]
#   sbatch edgemoe/slurm/train_gate.sbatch capacity=32       # extra --set overrides for every task
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:A100:2
#SBATCH --constraint=dlg5             # 80 GB A100 nodes; dlg4 nodes have 40 GB A100s
#SBATCH --array=0-4
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/train_gate_%A_%a.out

LAMS=(0.01 0.03 0.1 0.3 1.0)
LAM=${LAMS[$SLURM_ARRAY_TASK_ID]}

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/train_gate.py --config train_gate --set lam=$LAM "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
