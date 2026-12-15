#!/bin/bash
# Eviction policies on the factored gate's own routing: record gated traces (the gate routes under the LRU cache it
# would see, carried across sequences), then train the learned eviction policy on them and compare it with LRU, LFU and
# Belady on the gated val traces (train_eviction.py reports all four). One trained gate per capacity: gated traces are
# only valid at the capacity they were recorded with. Submit from the repo root:
#   sbatch edgemoe/slurm/gated_policies.sbatch
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:A100:1
#SBATCH --constraint=dlg5             # 80 GB A100: trace recording holds every expert on the GPU
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH -A punim2662
#SBATCH --output=outputs/gated_policies_%j.out

module purge
module load GCCcore/11.3.0
module load CUDA/12.4.1
module load Miniconda3/23.10.0-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate edgemoe
PY=/data/gpfs/projects/punim2662/conda-envs/edgemoe/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True

# (factored gate lambda 0.5 checkpoint, capacity it was trained at)
RUNS=("20261102-172404_train_lam0.5_cap64 64" "20261104-181451_train_lam0.5_cap32 32")

for ENTRY in "${RUNS[@]}"; do
    read -r RUN CAP <<< "$ENTRY"
    TRACES=data/traces/factored_lam0.5_cap${CAP}
    echo "=== $RUN (cap $CAP) -> $TRACES  $(date)"
    # val (all 200) and the first 1500 train sequences (what train_eviction.py uses), with top-16 logits
    $PY -u edgemoe/scripts/record_traces.py --checkpoint outputs/runs/$RUN/checkpoints/latest.pt --capacity $CAP \
        --splits val train --max-sequences 1500 --out $TRACES || { echo "EXIT record $RUN $?"; continue; }
    echo "=== learned eviction + LRU / LFU / Belady on $TRACES  $(date)"
    $PY -u edgemoe/scripts/train_eviction.py --device cuda --traces $TRACES --capacities $CAP \
        --out outputs/runs/$(date +%Y%m%d-%H%M%S)_eviction_gated_lam0.5_cap${CAP}
    echo "EXIT eviction $RUN $?"
done
echo "ALL DONE $(date)"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
