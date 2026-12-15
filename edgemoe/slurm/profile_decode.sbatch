#!/bin/bash
# Profile decode steps (scripts/profile_decode.py): original routers and the factored gate offloaded at cap 64, and
# the original routers with every expert on the GPU (simulated: needs an 80 GB GPU). Submit from the repo root:
#   sbatch edgemoe/slurm/profile_decode.sbatch
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dlg5             # 80 GB A100: the simulated run holds every expert on the GPU
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=160GB                   # offloaded: model loaded on CPU (~70 GB) + pinned experts (~60 GB)
#SBATCH -A punim2662
#SBATCH --output=outputs/profile_decode_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True

$PY -u edgemoe/scripts/profile_decode.py --capacity 64 --tag original_offloaded_cap64
$PY -u edgemoe/scripts/profile_decode.py --capacity 64 --decode-graphs --tag factored0.5_graphs_offloaded_cap64 \
    --checkpoint outputs/runs/factored_lru/20261102-172404_train_lam0.5_cap64/checkpoints/latest.pt
$PY -u edgemoe/scripts/profile_decode.py --mode simulated --capacity 64 --tag original_simulated

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
