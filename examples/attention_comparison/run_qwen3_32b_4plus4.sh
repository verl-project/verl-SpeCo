#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Own Mooncake + TP4 teacher; train baseline, MLA, Mamba sequentially on four GPUs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export MODEL_PATH=${MODEL_PATH:-/nas/disk1/model_inference/Qwen3-8B}
export TRAIN_FILE=${TRAIN_FILE:-/nas/disk6/xyr/speco_paper/data/opb-cmb_zh-mix-qwen3-8b.jsonl}
export EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-/model/ljh/speco_experiments/qwen3_8b_$(date +%Y%m%d_%H%M%S)}
export PYTHON_BIN=${PYTHON_BIN:-python3}
export VLLM_DEVICES=0,1,2,3 VLLM_TP=4
export TRAIN_DEVICES=4,5,6,7 TRAIN_GPUS=4
export BATCH_SIZE_PER_GPU=2 DSPARK_NUM_ANCHORS=512 DATA_SOURCE=online
export DSPARK_NUM_TARGET_LAYERS=5
export EPOCHS=${EPOCHS:-5}
if ! [[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'EPOCHS must be a positive integer' >&2; exit 2
fi
# Convert nominal epochs to the existing step-based training budget.
training_plan=$("$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
path = Path(os.environ['TRAIN_FILE'])
if path.suffix.lower() != '.jsonl':
    raise SystemExit('Epoch-to-step conversion currently requires JSONL input')
with path.open('rb') as stream:
    samples = sum(1 for line in stream if line.strip())
if samples == 0:
    raise SystemExit('TRAIN_FILE contains no nonblank samples')
global_batch = int(os.environ['TRAIN_GPUS']) * int(os.environ['BATCH_SIZE_PER_GPU'])
total = samples * int(os.environ['EPOCHS'])
print(samples, (total + global_batch - 1) // global_batch)
PY
)
read -r SAMPLE_COUNT MAX_STEPS <<< "$training_plan"
export MAX_STEPS
export SAVE_INTERVAL_STEPS=0
export SAVE_FINAL_CHECKPOINT=true
# Bound production before the consumers have mounted their memory segments.
export PRODUCER_MAX_PENDING_SAMPLES=${PRODUCER_MAX_PENDING_SAMPLES:-12}
export SCHEDULER_LOW_WATERMARK_SAMPLES=${SCHEDULER_LOW_WATERMARK_SAMPLES:-8}
export SCHEDULER_HIGH_WATERMARK_SAMPLES=${SCHEDULER_HIGH_WATERMARK_SAMPLES:-12}
export VLLM_MAX_INFLIGHT_REQUESTS=${VLLM_MAX_INFLIGHT_REQUESTS:-1}
export VLLM_PER_ENDPOINT_CONCURRENCY=${VLLM_PER_ENDPOINT_CONCURRENCY:-1}
export PRODUCER_INPUT_QUEUE_SIZE=${PRODUCER_INPUT_QUEUE_SIZE:-8}
export PRODUCER_PUBLISH_QUEUE_SIZE=${PRODUCER_PUBLISH_QUEUE_SIZE:-2}
export SPECO_VLLM_HIDDEN_STATES_MOONCAKE_GLOBAL_SEGMENT_BYTES=${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_GLOBAL_SEGMENT_BYTES:-17179869184}
export TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console"]'}
export VLLM_HOST=127.0.0.1
export VLLM_BASE_PORT=${VLLM_BASE_PORT:-8100}
export MOONCAKE_RPC_PORT=${MOONCAKE_RPC_PORT:-51051}
export SPECO_TQ_MOONCAKE_MASTER="127.0.0.1:${MOONCAKE_RPC_PORT}"
export SPECO_VLLM_ENDPOINTS="[http://127.0.0.1:${VLLM_BASE_PORT}/v1]"
export VLLM_READY_TIMEOUT_SECONDS=${VLLM_READY_TIMEOUT_SECONDS:-1800}
# Force a fresh local Ray runtime instead of an inherited cluster address.
unset RAY_ADDRESS
export PYTHONUNBUFFERED=1
source examples/attention_comparison/mooncake_env.sh
command -v mooncake_master >/dev/null
command -v setsid >/dev/null
mkdir -p "$EXPERIMENT_ROOT/logs"
export HIDDEN_STATES_DIR="$EXPERIMENT_ROOT/teacher_hidden_states"

# Read the actual model depth; do not reuse the Qwen3-8B capture plan.
capture_plan=$("$PYTHON_BIN" - <<'PY'
import json, os, socket, shutil
from pathlib import Path
root = Path(os.environ['EXPERIMENT_ROOT'])
if not Path(os.environ['TRAIN_FILE']).is_file():
    raise SystemExit('TRAIN_FILE does not exist')
cfg = json.loads((Path(os.environ['MODEL_PATH']) / 'config.json').read_text())
depth = int(cfg.get('text_config', cfg)['num_hidden_layers'])
if depth < 8:
    raise SystemExit('Expected a deep Qwen3 target')
# Match build_target_layer_ids, converting decoder indices to vLLM output IDs.
aux = [round(1 + i * (depth - 4) / 4) + 1 for i in range(5)]
print(json.dumps(aux, separators=(',', ':')))
print(json.dumps(aux + [depth], separators=(',', ':')))
for port in (int(os.environ['VLLM_BASE_PORT']), int(os.environ['MOONCAKE_RPC_PORT'])):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
free = shutil.disk_usage(root).free / 2**30
# A starting floor, not an estimate of all retained checkpoints.
if free < float(os.environ.get('MIN_FREE_GIB', '100')):
    raise SystemExit(f'Only {free:.1f} GiB free at {root}; use a roomier output filesystem')
PY
)
export VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${capture_plan%%$'\n'*}
export VLLM_HIDDEN_STATE_LAYER_IDS=${capture_plan##*$'\n'}

pids=()
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Output: $EXPERIMENT_ROOT"
echo "Teacher: GPUs=$VLLM_DEVICES TP=$VLLM_TP port=$VLLM_BASE_PORT; Mooncake=$SPECO_TQ_MOONCAKE_MASTER"
echo "Model: $MODEL_PATH"
echo "Training: GPUs=$TRAIN_DEVICES batch/card=2 packing=true anchors=512 nominal_epochs=$EPOCHS"
echo "Budget: samples=$SAMPLE_COUNT global_batch=$((TRAIN_GPUS * BATCH_SIZE_PER_GPU)) steps=$MAX_STEPS; save=final_only"
echo "Capture: aux=$VLLM_AUX_HIDDEN_STATE_LAYER_IDS all=$VLLM_HIDDEN_STATE_LAYER_IDS"

setsid mooncake_master --rpc_port="$MOONCAKE_RPC_PORT" > "$EXPERIMENT_ROOT/logs/mooncake.log" 2>&1 &
master_pid=$!
pids+=("$master_pid")
"$PYTHON_BIN" - "$MOONCAKE_RPC_PORT" "$master_pid" <<'PY'
import os, socket, sys, time
for _ in range(120):
    os.kill(int(sys.argv[2]), 0)
    try:
        with socket.create_connection(('127.0.0.1', int(sys.argv[1])), timeout=1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit('Mooncake master startup timed out; inspect logs/mooncake.log')
PY
setsid bash examples/attention_comparison/start_teacher.sh > "$EXPERIMENT_ROOT/logs/teacher.log" 2>&1 &
teacher_pid=$!
pids+=("$teacher_pid")
"$PYTHON_BIN" tools/wait_for_vllm_endpoints.py \
    --endpoints "$SPECO_VLLM_ENDPOINTS" --timeout-seconds "$VLLM_READY_TIMEOUT_SECONDS"

# Run sequentially: all three jobs use the same four training GPUs.
for kind in baseline mla mamba; do
    kill -0 "$master_pid" "$teacher_pid"
    echo "$(date -Is) Starting $kind"
    setsid bash "examples/attention_comparison/train_${kind}.sh" \
        > "$EXPERIMENT_ROOT/logs/train_${kind}.log" 2>&1 &
    train_pid=$!
    pids+=("$train_pid")
    wait "$train_pid"
    pids=("$master_pid" "$teacher_pid")
    echo "$(date -Is) Completed $kind"
done
echo 'All three experiments completed, including checkpoint saving.'
