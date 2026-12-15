#!/bin/bash
# Offloading benchmark (real CPU->GPU expert copies). Submit from the repo root, passing bench_offload.py arguments:
#   sbatch edgemoe/slurm/bench_offload.sbatch --capacity 64 --save-teacher --tag original
#   sbatch edgemoe/slurm/bench_offload.sbatch --capacity 64 --teacher outputs/runs/<original>/teacher.pt \
#       --checkpoint outputs/runs/<run>/checkpoints/latest.pt --tag factored_lam0.5
# For clean latency numbers nothing else should use the node's CPU-GPU link: uncomment --exclusive (whole node).
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --q 
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dlg5             # 80 GB A100 nodes; keep all benchmark runs on one GPU type
# SBATCH --exclusive
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=160GB                   # model loaded on CPU (~70 GB) + pinned experts (~60 GB)
#SBATCH -A punim2662
#SBATCH --output=outputs/bench_offload_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/bench_offload.py "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
