#!/bin/bash
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
# SBATCH --qos=feit
#SBATCH --qos=gpgpudeeplearn
#SBATCH --constraint=dlg5
#SBATCH --gres=gpu:4
#SBATCH --time=14-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=150GB
#SBATCH -A punim2662
#SBATCH --output=outputs/jupyter_%j.out

# --- 1. Load Cluster Modules ---
module purge

module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1

# Set CUDA_HOME and PATH and LD_LIBRARY_PATH (needed for nvcc / extension builds)
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# --- 2. Activate the Conda Environment ---
# 'edgemoe' already has this repo (src/transformers) installed in editable mode,
# so local changes to the code are picked up with no reinstall needed.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe

# --- 3. Install/Update Packages and Register Kernel (Crucial Step) ---
# Already installed (in ~/.local). Re-running pip here on every job can pull new versions of transformers'
# dependencies into ~/.local and break the env, so leave it off unless something is missing.
# pip install ipykernel jupyterlab peft

# Register the environment as a kernel. It will overwrite the registration if it exists.
python -m ipykernel install --user --name=edgemoe --display-name "SLURM Job Kernel (edgemoe)"

# --- 4. Start the Jupyter Server ---
# `python -m jupyterlab`, not `jupyter lab`: the `jupyter` launcher in ~/.local/bin is hard-wired to a cluster-module
# Python that cannot start without its module loaded.
python -m jupyterlab --no-browser --port=8890 --ip=0.0.0.0

# --- Cleanup (Optional, but good practice) ---
conda deactivate

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
