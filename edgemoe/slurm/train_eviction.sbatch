#!/bin/bash
# Train the learned eviction policy on the routing traces and compare it with LRU, LFU and Belady (offline; no model
# is loaded, the GPU runs the cache replay and the small scorer). Submit from the repo root:
#   sbatch edgemoe/slurm/train_eviction.sbatch [train_eviction.py arguments]
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=96GB
#SBATCH -A punim2662
#SBATCH --output=outputs/train_eviction_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/train_eviction.py --device cuda "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
