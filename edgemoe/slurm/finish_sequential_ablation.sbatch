#!/bin/bash
# The sequential ablation (gate already trained by train_ablation.sbatch) next to ablation evaluations on one A100.
# Alone, the scorer-only training uses ~30% of the GPU and the cluster cancels it (job 323392), so evaluations run beside it.
# EVALS: evaluated one after the other; EXTRA: evaluated only while the training is still going.
#   sbatch edgemoe/slurm/finish_sequential_ablation.sbatch
# The exit code is the training's, so that the sequential run's own evaluation can wait for it (afterok).
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=100GB
#SBATCH --output=outputs/finish_sequential_%j.out
cd /home/adeltoosi/transformers
EVALS=${EVALS:-"no_swap lru full_lru"}; EXTRA=${EXTRA:-full}
echo "sequential beside $EVALS ($EXTRA) on $(hostname)  $(date)"
VARIANTS=sequential bash edgemoe/slurm/train_ablation.sbatch & TRAIN=$!
for V in $EVALS; do VARIANTS=$V bash edgemoe/slurm/eval_ablation.sbatch; done
for V in $EXTRA; do kill -0 $TRAIN 2>/dev/null && VARIANTS=$V bash edgemoe/slurm/eval_ablation.sbatch; done
wait $TRAIN; CODE=$?
echo "training exit $CODE  $(date)"; exit $CODE
