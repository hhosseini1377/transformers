# Which model an experiment script runs on, from MODEL (sourced by the experiment scripts):
#   MODEL=qwen (default)  Qwen3.6-35B-A3B        configs/train_gate.yaml,          outputs/runs/,  data/traces/
#   MODEL=deepseek        DeepSeek-V2-Lite-Chat  configs/deepseek_train_gate.yaml, outputs/runs/deepseek_v2_lite_chat/,
#                                                data/deepseek_v2_lite_chat/traces/
# Sets CONFIG (TrainConfig file), REMOE_CONFIG, RUNS (runs root), TRACES_ROOT, NUM_EXPERTS and DEVICE_MAP.
MODEL=${MODEL:-qwen}
case $MODEL in
    qwen)
        CONFIG=train_gate; REMOE_CONFIG=remoe
        RUNS=outputs/runs; TRACES_ROOT=data/traces; NUM_EXPERTS=256; DEVICE_MAP=auto ;;
    deepseek)
        CONFIG=deepseek_train_gate; REMOE_CONFIG=deepseek_remoe
        RUNS=outputs/runs/deepseek_v2_lite_chat; TRACES_ROOT=data/deepseek_v2_lite_chat/traces; NUM_EXPERTS=64
        DEVICE_MAP=cuda:0 ;;
    *) echo "unknown MODEL $MODEL (qwen or deepseek)"; exit 1 ;;
esac
