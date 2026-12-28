#!/bin/bash
# Tests of the recorded decode step, then its time breakdown on a few prompts (scripts/time_decode_step.py), one GPU.
#   sbatch edgemoe/slurm/time_decode_step.sbatch                       # DeepSeek-V2-Lite, gained + lost gate
#   CONFIG=train_gate THETA=0.11 RUN=<Qwen run> ARGS="--repeats 2" sbatch --mem=170GB --time=1:30:00 ...    # Qwen
#   sbatch --partition=A100 --qos=gpua100 edgemoe/slurm/time_decode_step.sbatch
#SBATCH --nodes 1
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --time=00:50:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=80GB
#SBATCH --output=outputs/time_decode_step_%j.out
cd /home/adeltoosi/transformers
CONFIG=${CONFIG:-deepseek_train_gate}; THETA=${THETA:-0.05}; CAP=${CAP:-32}
RUN=${RUN:-$(ls -d outputs/runs/deepseek_v2_lite_chat/ablations/gained_lost_lam0.5_cap32_seed0/*/ | tail -1)}
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.used,utilization.gpu,pcie.link.gen.max,pcie.link.width.current --format=csv
.venv/bin/python -m pytest -q ${TESTS:-edgemoe/tests/test_decode_step.py} 2>&1 | tail -40
mkdir -p outputs/profiles
.venv/bin/python -u edgemoe/scripts/time_decode_step.py --config $CONFIG --run ${RUN%/} --capacity $CAP --theta $THETA $ARGS \
    --out outputs/profiles/decode_step_${CONFIG}_cap${CAP}_theta${THETA}_$SLURM_JOB_ID.json
CODE=$?; echo "exit=$CODE $(date)"; exit $CODE
