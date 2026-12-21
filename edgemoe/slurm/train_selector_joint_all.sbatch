#!/bin/bash
# All gate + scorer + selector runs of one model in a single job: one run per GPU, each GPU working through its share of
# the (capacity, lambda) list in order. Each run is train_selector_joint.sbatch run with bash (resumes, skips finished
# runs), so resubmitting this job continues where it stopped. Submit from the repo root:
#   MODEL=deepseek sbatch edgemoe/slurm/train_selector_joint_all.sbatch
#   MODEL=deepseek CAPS="32 16" LAMS="0.1 0.5 1.0 2.0" sbatch edgemoe/slurm/train_selector_joint_all.sbatch
#SBATCH --nodes 1
#SBATCH --partition=deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:A100:4
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=256GB
#SBATCH -A punim2662
#SBATCH --output=outputs/train_selector_joint_all_%j.out

cd /data/gpfs/projects/punim2662/transformers
export MODEL=${MODEL:-deepseek}
CAPS=${CAPS:-"32 16"}
LAMS=${LAMS:-"0.1 0.5 1.0 2.0"}
NUM_GPUS=$(nvidia-smi -L | wc -l)
RUNS_LIST=()
for CAP in $CAPS; do for LAM in $LAMS; do RUNS_LIST+=("$CAP $LAM"); done; done
echo "=== ${#RUNS_LIST[@]} runs on $NUM_GPUS GPUs, model $MODEL  $(date)"

worker() {  # GPU $1 runs entries $1, $1 + NUM_GPUS, ... of the list
    local gpu=$1
    for ((i = gpu; i < ${#RUNS_LIST[@]}; i += NUM_GPUS)); do
        set -- ${RUNS_LIST[$i]}
        local log=outputs/train_selector_joint_all_${SLURM_JOB_ID}_cap$1_lam$2.out
        echo "GPU $gpu: cap $1 lambda $2 -> $log  $(date)"
        CUDA_VISIBLE_DEVICES=$gpu CAP=$1 LAM=$2 bash edgemoe/slurm/train_selector_joint.sbatch > $log 2>&1
        echo "GPU $gpu: cap $1 lambda $2 exit $?  $(date)"
    done
}
for ((g = 0; g < NUM_GPUS; g++)); do worker $g & done
wait
echo "ALL DONE $(date)"

##DO NOT ADD/EDIT BEYOND THIS LINE##
##Job monitor command to list the resource usage
my-job-stats -a -n -s
