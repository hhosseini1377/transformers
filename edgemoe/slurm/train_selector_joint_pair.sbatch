#!/bin/bash
# Two gate + scorer + selector runs sharing one GPU (fitcluster). One run alone keeps an A100 only ~25% busy, and
# FITCluster's A100 policy cancels jobs running over an hour below 50% average GPU utilisation; two runs together keep
# it ~97% busy. Each run is train_selector_joint.sbatch run with bash (resumes, skips finished runs), so resubmitting
# continues where it stopped. GPU utilisation is logged every 30 s. Submit from the repo root:
#   MODEL=deepseek CAP=16 LAMS="0.1 0.5" sbatch edgemoe/slurm/train_selector_joint_pair.sbatch
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --output=outputs/train_selector_joint_pair_%j.out

cd /home/adeltoosi/transformers
export MODEL=${MODEL:-deepseek}
CAP=${CAP:-32}
LAMS=${LAMS:-"0.1 0.5"}
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / 2 ))
UTIL=outputs/gpu_util_${SLURM_JOB_ID}_cap${CAP}.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > $UTIL &
MONITOR=$!
echo "=== cap $CAP, lambdas $LAMS on one GPU, model $MODEL, utilisation log $UTIL  $(date)"

RUN_PIDS=()
for LAM in $LAMS; do
    log=outputs/train_selector_joint_pair_${SLURM_JOB_ID}_cap${CAP}_lam${LAM}.out
    echo "cap $CAP lambda $LAM -> $log  $(date)"
    ( CAP=$CAP LAM=$LAM bash edgemoe/slurm/train_selector_joint.sbatch > $log 2>&1; echo "cap $CAP lambda $LAM exit $?  $(date)" ) &
    RUN_PIDS+=($!)
done
wait "${RUN_PIDS[@]}"
kill $MONITOR 2>/dev/null
echo "mean GPU utilisation: $(awk -F', ' '{s+=$2; n++} END{printf "%.1f%%", s/n}' $UTIL)"
echo "ALL DONE $(date)"
