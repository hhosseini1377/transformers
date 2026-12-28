#!/bin/bash
# Short check before adaptive-tau training: 4 steps of the real model with the scorer and the selector switched on after
# steps 1 and 2, then a save and a 2-sequence validation. Fails unless all of it works. Submit from the repo root:
#   CAP=32 BONUS=stand_in sbatch edgemoe/slurm/check_adaptive_tau.sbatch
# THETA=0.05 checks training with that weight threshold instead of the learned selector.
#SBATCH --nodes 1
#SBATCH --partition=A100
#SBATCH --qos=gpua100
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=50GB
#SBATCH --output=outputs/check_adaptive_tau_%j.out

set -e
cd /home/adeltoosi/transformers
CAP=${CAP:-32}; BONUS=${BONUS:-stand_in}; SKIP="fixed_tau=0"; [ -z "$THETA" ] || SKIP="fixed_theta=$THETA"
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
OUT=$PWD/outputs/runs/deepseek_v2_lite_chat/adaptive_check/$SLURM_JOB_ID
mkdir -p $OUT
.venv/bin/python -u edgemoe/scripts/train_selector_joint.py --config deepseek_train_gate --set gate_type=factored \
    gate_bonus=$BONUS miss_loss=top_m lam=0.5 capacity=$CAP $SKIP mask_iterations=2 steps=4 eval_every=4 save_every=4 \
    log_every=1 eval_sequences=2 joint_warmup_steps=1 selector_start=2 feature_calibration_sequences=4 output_dir=$OUT
.venv/bin/python - $OUT <<'PYEOF'
import glob, json, math, sys
rows = [json.loads(line) for line in open(glob.glob(sys.argv[1] + "/*/metrics.jsonl")[0])]
last = rows[-1]
assert last["step"] == 4 and last["selector_active"] == 1.0 and "scorer_loss" in last, last
assert last["mean_tau"] < 6 and last["skip_rate"] > 0 and last["tau_token_std"] > 0, last
assert all(math.isfinite(r[k]) for r in rows for k in ("loss", "kl", "grad_norm")), rows
assert "val_tau_token_std" in last and "val_kl" in last, last
print("CHECK PASSED")
PYEOF
