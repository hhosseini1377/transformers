#!/bin/bash
# Short pilot runs sharing one A100 (two at once keep it above the 50% utilisation the A100 policy requires).
# Each argument is a prepared run directory (config.json + checkpoints/latest.pt), continued to its `steps`:
#   sbatch edgemoe/slurm/pilot_skip_loss.sbatch <run dir> <run dir>
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --output=outputs/pilot_skip_loss_%j.out

cd /home/adeltoosi/transformers
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 )) PYTHONPATH=edgemoe
UTIL=outputs/gpu_util_${SLURM_JOB_ID}_pilot.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $UTIL &
MONITOR=$!
RUN_PIDS=()
for RUN in "$@"; do
    ( .venv/bin/python -u edgemoe/scripts/train_selector_joint.py --resume $RUN > $RUN/train.log 2>&1
      echo "$RUN exit $?  $(date)" ) &
    RUN_PIDS+=($!)
done
wait "${RUN_PIDS[@]}"
kill $MONITOR 2>/dev/null
echo "mean GPU utilisation: $(awk -F', ' '{s+=$2; n++} END{printf "%.1f%%", s/n}' $UTIL)"
echo "ALL DONE $(date)"
