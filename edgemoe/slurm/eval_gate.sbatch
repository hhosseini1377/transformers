#!/bin/bash
# Evaluate gates with real generation and a live cache. Submit from the repo root, passing eval_gate.py arguments:
#   sbatch edgemoe/slurm/eval_gate.sbatch --checkpoint outputs/runs/<run>/checkpoints/latest.pt --capacities 32,64,128
#   sbatch edgemoe/slurm/eval_gate.sbatch --capacities 32,64,128             # original routers
#   sbatch edgemoe/slurm/eval_gate.sbatch --beta 2.0 --capacities 64         # constant-bonus baseline
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dlg5             # 80 GB A100 nodes; dlg4 nodes have 40 GB A100s
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/eval_gate_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python

$PY -u edgemoe/scripts/eval_gate.py "$@"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
