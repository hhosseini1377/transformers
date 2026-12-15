#!/bin/bash
# Real offloaded comparison on one node: original routers, fixed bias, factored gates, ReMoE (bench_compare_sweep.py).
# Submit from the repo root, passing bench_compare_sweep.py arguments:
#   sbatch edgemoe/slurm/bench_compare_sweep.sbatch --capacity 64 --bias-file <logit_scales.json> --bias-lambdas 0.5 1.0
# For clean latency numbers nothing else should use the node's CPU-GPU link: uncomment --exclusive (whole node).
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dlg5             # 80 GB A100 nodes; keep all benchmark runs on one GPU type
# SBATCH --exclusive
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=160GB                   # model loaded on CPU (~70 GB) + pinned experts (~60 GB)
#SBATCH -A punim2662
#SBATCH --output=outputs/bench_compare_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/bench_compare_sweep.py "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
