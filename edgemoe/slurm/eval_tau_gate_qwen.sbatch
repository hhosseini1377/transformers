#!/bin/bash
# Exact evaluation of Qwen gates from train_tau_gate_qwen.sbatch on two A40s of defq (the model takes ~67 GB). It uses only
# ~20% of a GPU, too little for a job over an hour on the A100 partition.
#   GATE=theta0.11_stand_in_iter2_lam0.5_cap32 THETAS="0.08 0.11 0.16" TAUS="3 4" sbatch edgemoe/slurm/eval_tau_gate_qwen.sbatch
# GATE: a folder under outputs/runs/tau_gate/; its newest finished run is used, with its own eviction scorer, once per theta
# and once per tau. ORIGINAL_TAUS="3 8" adds the original routers with LRU (to check against the saved baselines).
# TAG=name: name of the results (default: GATE). SEQS=4: a short test.
#SBATCH --nodes 1
#SBATCH --partition=defq
#SBATCH --qos=normal
#SBATCH --exclude=node[01-04],node06
#SBATCH --gres=gpu:2
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=60GB
#SBATCH --output=outputs/eval_tau_gate_qwen_%j.out
cd /home/adeltoosi/transformers
CAP=${CAP:-32}; SEQS=${SEQS:-64}; TAG=${TAG:-$GATE}; E=outputs/runs/tau_gate_eval
export PYTHONPATH=edgemoe PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 THETAS TAUS ORIGINAL_TAUS
mkdir -p $E
.venv/bin/python - "$GATE" $E/methods_cap${CAP}_$TAG.json $E/config_$TAG.yaml <<'PYEOF' || exit 1
import glob, json, os, sys
import yaml
gate, methods_file, config_file = sys.argv[1:]
values = lambda name: (os.environ.get(name) or "").split()  # noqa: E731
run = os.path.dirname(sorted(glob.glob(f"outputs/runs/tau_gate/{gate}/*/scorer.pt"))[-1])
base = {"kind": "gate", "checkpoint": f"{run}/checkpoints/latest.pt", "scorer": f"{run}/scorer.pt"}
methods = [{"name": f"{gate}_theta{t}", **base, "theta": float(t)} for t in values("THETAS")]
methods += [{"name": f"{gate}_tau{t}", **base, "tau": int(t)} for t in values("TAUS")]
methods += [{"name": f"original_lru_tau{t}", "kind": "original", "tau": int(t)} for t in values("ORIGINAL_TAUS")]
json.dump(methods, open(methods_file, "w"), indent=1)
config = yaml.safe_load(open("edgemoe/configs/train_gate.yaml"))
config.update(model=f"{os.getcwd()}/models_files/Qwen3.6-35B-A3B", dataset=f"{os.getcwd()}/data/chat_v1")
yaml.safe_dump(config, open(config_file, "w"))
print(run, len(methods), "methods")
PYEOF
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 15 > $E/gpu_$TAG.csv &
MONITOR=$!
.venv/bin/python -u edgemoe/scripts/eval_exact.py --config $E/config_$TAG.yaml --capacity $CAP --sequences $SEQS --device auto \
    --methods $E/methods_cap${CAP}_$TAG.json --out $E/exact_cap${CAP}_$TAG.json > $E/eval_cap${CAP}_$TAG.log 2>&1
CODE=$?
kill $MONITOR
awk -F', ' '$2 > 0 || n {n++; s += $2} $3 > m {m = $3} END {print "GPU use " s / n "%, peak memory " m " MiB"}' $E/gpu_$TAG.csv
echo "$TAG exit=$CODE $(date)"; exit $CODE
