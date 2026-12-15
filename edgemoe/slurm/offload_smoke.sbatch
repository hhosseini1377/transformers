#!/bin/bash
# Real-model smoke test of offloaded experts. Submit from the repo root:
#   sbatch edgemoe/slurm/offload_smoke.sbatch            (defaults: capacity 64, 64 new tokens)
#   sbatch edgemoe/slurm/offload_smoke.sbatch 32 128     (capacity 32, 128 new tokens)
#SBATCH --nodes 1
#SBATCH --partition=feit-gpu-a100
#SBATCH --qos=feit
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
# host RAM: the model is loaded on CPU (~70 GB) and the experts are re-pinned layer by layer (~60 GB pinned)
#SBATCH --mem=150GB
#SBATCH -A punim2662
#SBATCH --output=outputs/offload_smoke_%j.out

CAPACITY=${1:-64}
NEW_TOKENS=${2:-64}

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe

# Call the env's interpreter by path: sbatch inherits the submitting shell's environment, which can make a bare
# `python` resolve to a different interpreter.
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
echo "CONDA_PREFIX=$CONDA_PREFIX  python on PATH=$(which python)  PYTHONPATH=$PYTHONPATH"
$PY -c "import sys, transformers; print(sys.executable); print('transformers', transformers.__version__, transformers.__file__)"
nvidia-smi --query-gpu=name,memory.total --format=csv

$PY -u edgemoe/scripts/offload_smoke.py --capacity "$CAPACITY" --new-tokens "$NEW_TOKENS"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
