#!/bin/bash
# Choose per-layer cache capacities from the routing traces (no model; the GPU only speeds up the cache replay).
# Submit from the repo root, passing allocate_capacity.py arguments:
#   sbatch edgemoe/slurm/allocate_capacity.sbatch                     # 40 x 64 = 2560 slots
#   sbatch edgemoe/slurm/allocate_capacity.sbatch --total 1280        # the memory of cap 32
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH -A punim2662
#SBATCH --output=outputs/allocate_capacity_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/allocate_capacity.py --device cuda "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
