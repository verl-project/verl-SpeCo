#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Qwen3-8B: two TP1 teachers + two training GPUs by default.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export MODEL_PATH=${MODEL_PATH:-/nas/disk1/model_inference/Qwen3-8B}
export TRAIN_FILE=${TRAIN_FILE:-/nas/disk6/xyr/speco_paper/data/opb-cmb_zh-mix-qwen3-8b.jsonl}
export EXPERIMENT_ROOT=${EXPERIMENT_ROOT:-/model/ljh/speco_experiments/qwen3_8b_$(date +%Y%m%d_%H%M%S)}
export PYTHON_BIN=${PYTHON_BIN:-python3}
export VLLM_DEVICES=${VLLM_DEVICES:-4,5} VLLM_TP=${VLLM_TP:-1}
export TRAIN_DEVICES=${TRAIN_DEVICES:-6,7}
if ! [[ "$VLLM_TP" =~ ^[1-9][0-9]*$ ]]; then
    echo 'VLLM_TP must be a positive integer' >&2; exit 2
fi
if ! [[ "$VLLM_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ && "$TRAIN_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo 'Device lists must contain comma-separated GPU indices' >&2; exit 2
fi
IFS=',' read -r -a teacher_devices <<< "$VLLM_DEVICES"
IFS=',' read -r -a training_devices <<< "$TRAIN_DEVICES"
export TRAIN_GPUS=${TRAIN_GPUS:-${#training_devices[@]}}
if [[ "$TRAIN_GPUS" != "${#training_devices[@]}" ]] || (( ${#teacher_devices[@]} % VLLM_TP != 0 )); then
    echo 'TRAIN_GPUS must match TRAIN_DEVICES; teacher device count must divide by VLLM_TP' >&2; exit 2
fi
seen_devices=' '
for gpu in "${teacher_devices[@]}" "${training_devices[@]}"; do
    if [[ "$seen_devices" == *" $gpu "* ]]; then
        echo "Repeated or overlapping GPU index: $gpu" >&2; exit 2
    fi
    seen_devices+="$gpu "
done
export VLLM_SERVICE_COUNT=$(( ${#teacher_devices[@]} / VLLM_TP ))
export BATCH_SIZE_PER_GPU=2 DSPARK_NUM_ANCHORS=512 DATA_SOURCE=online
export DSPARK_NUM_TARGET_LAYERS=5
export MAX_STEPS=${MAX_STEPS:-20000}
if ! [[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]]; then
    echo 'MAX_STEPS must be a positive integer' >&2; exit 2
fi
export SAVE_INTERVAL_STEPS=0
export SAVE_FINAL_CHECKPOINT=true
# Inherit this in the freshly started teacher and all local training processes.
# Avoid reusing TCP sessions across successive experiment/client lifetimes.
export MC_TCP_ENABLE_CONNECTION_POOL=0
RUN_KINDS=${RUN_KINDS-baseline mla mamba}
read -r -a EXPERIMENT_KINDS <<< "${RUN_KINDS//,/ }"
if (( ${#EXPERIMENT_KINDS[@]} == 0 )); then
    echo 'RUN_KINDS must contain baseline, mla and/or mamba' >&2; exit 2
fi
selected_kinds=' '
for kind in "${EXPERIMENT_KINDS[@]}"; do
    case "$kind" in
        baseline|mla|mamba) ;;
        *) echo "Unsupported RUN_KINDS entry: $kind" >&2; exit 2 ;;
    esac
    if [[ "$selected_kinds" == *" $kind "* ]]; then
        echo "Duplicate RUN_KINDS entry: $kind" >&2; exit 2
    fi
    selected_kinds+="$kind "
done
# Bound production before the consumers have mounted their memory segments.
export PRODUCER_MAX_PENDING_SAMPLES=${PRODUCER_MAX_PENDING_SAMPLES:-12}
export SCHEDULER_LOW_WATERMARK_SAMPLES=${SCHEDULER_LOW_WATERMARK_SAMPLES:-8}
export SCHEDULER_HIGH_WATERMARK_SAMPLES=${SCHEDULER_HIGH_WATERMARK_SAMPLES:-12}
export VLLM_MAX_INFLIGHT_REQUESTS=${VLLM_MAX_INFLIGHT_REQUESTS:-$VLLM_SERVICE_COUNT}
export VLLM_PER_ENDPOINT_CONCURRENCY=${VLLM_PER_ENDPOINT_CONCURRENCY:-1}
export PRODUCER_INPUT_QUEUE_SIZE=${PRODUCER_INPUT_QUEUE_SIZE:-8}
export PRODUCER_PUBLISH_QUEUE_SIZE=${PRODUCER_PUBLISH_QUEUE_SIZE:-2}
export SPECO_VLLM_HIDDEN_STATES_MOONCAKE_GLOBAL_SEGMENT_BYTES=${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_GLOBAL_SEGMENT_BYTES:-17179869184}
export TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console"]'}
export VLLM_HOST=127.0.0.1
export VLLM_BASE_PORT=${VLLM_BASE_PORT:-8100}
export MOONCAKE_RPC_PORT=${MOONCAKE_RPC_PORT:-51051}
export SPECO_TQ_MOONCAKE_MASTER="127.0.0.1:${MOONCAKE_RPC_PORT}"
if ! [[ "$VLLM_BASE_PORT" =~ ^[0-9]+$ ]]; then
    echo 'VLLM_BASE_PORT must be an integer' >&2; exit 2
fi
teacher_endpoints=()
for ((i=0; i<VLLM_SERVICE_COUNT; i++)); do
    teacher_endpoints+=("http://127.0.0.1:$((VLLM_BASE_PORT + i))/v1")
done
export SPECO_VLLM_ENDPOINTS="[$(IFS=,; echo "${teacher_endpoints[*]}")]"
export VLLM_READY_TIMEOUT_SECONDS=${VLLM_READY_TIMEOUT_SECONDS:-1800}
export MEMORY_SAMPLE_INTERVAL=${MEMORY_SAMPLE_INTERVAL:-1}
# Force a fresh local Ray runtime instead of an inherited cluster address.
unset RAY_ADDRESS
export PYTHONUNBUFFERED=1
export TRANSFER_BACKEND=${TRANSFER_BACKEND:-mooncake}
case "$TRANSFER_BACKEND" in
    mooncake)
        source examples/attention_comparison/mooncake_env.sh
        unset SPECO_VLLM_SHARED_HIDDEN_STATES_ROOT
        command -v mooncake_master >/dev/null
        ;;
    file)
        export SPECO_VLLM_HIDDEN_STATES_STORE=file
        export SPECO_TQ_STORAGE_BACKEND=SimpleStorage
        ;;
    *) echo 'TRANSFER_BACKEND must be mooncake or file' >&2; exit 2 ;;
esac
command -v setsid >/dev/null
command -v nvidia-smi >/dev/null
nvidia-smi --id="$VLLM_DEVICES,$TRAIN_DEVICES" --query-gpu=index,memory.used --format=csv,noheader,nounits >/dev/null
mkdir -p "$EXPERIMENT_ROOT/logs"
export HIDDEN_STATES_DIR="$EXPERIMENT_ROOT/teacher_hidden_states"
if [[ "$TRANSFER_BACKEND" == file ]]; then
    # All processes are on this host; each teacher writes beneath service-N.
    export SPECO_VLLM_SHARED_HIDDEN_STATES_ROOT="$HIDDEN_STATES_DIR"
    mkdir -p "$HIDDEN_STATES_DIR"
fi

# Read the actual model depth; do not reuse the Qwen3-8B capture plan.
capture_plan=$("$PYTHON_BIN" - <<'PY'
import json, os, socket, shutil, math
from pathlib import Path
root = Path(os.environ['EXPERIMENT_ROOT'])
interval = float(os.environ['MEMORY_SAMPLE_INTERVAL'])
if not math.isfinite(interval) or interval <= 0:
    raise SystemExit('MEMORY_SAMPLE_INTERVAL must be a finite positive number')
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
base_port = int(os.environ['VLLM_BASE_PORT'])
ports = list(range(base_port, base_port + int(os.environ['VLLM_SERVICE_COUNT'])))
if os.environ['TRANSFER_BACKEND'] == 'mooncake':
    ports.append(int(os.environ['MOONCAKE_RPC_PORT']))
if not root.is_absolute():
    raise SystemExit('EXPERIMENT_ROOT must be an absolute path')
for port in ports:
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

# One query samples both GPU groups. Board-wide readings include other processes;
# they are neither PyTorch allocated bytes nor KV-cache-only measurements.
start_memory_sampler() {
    setsid "$PYTHON_BIN" - "$EXPERIMENT_ROOT/logs" "$1" "$VLLM_DEVICES" "$TRAIN_DEVICES" "$MEMORY_SAMPLE_INTERVAL" \
        > "$EXPERIMENT_ROOT/logs/memory_$1.sampler.log" 2>&1 <<'PY_MEMORY' &
import csv
import math
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone


def collect_memory(root, kind, teacher, training, interval, stop):
    groups = {'teacher': teacher.split(','), 'training': training.split(',')}
    devices = ','.join(groups['teacher'] + groups['training'])
    streams = {role: (Path(root) / f'memory_{kind}_{role}.csv').open('w', newline='') for role in groups}
    writers = {role: csv.writer(stream) for role, stream in streams.items()}
    for writer in writers.values():
        writer.writerow(['sample_id', 'elapsed_s', 'timestamp_utc', 'gpu_index', 'gpu_uuid',
                         'memory_used_mib', 'memory_total_mib', 'expected_gpu_count'])
    started = time.monotonic()
    sample = 0
    try:
        while not stop.is_set():
            tick = time.monotonic()
            try:
                result = subprocess.run(
                    ['nvidia-smi', '--id=' + devices,
                     '--query-gpu=index,uuid,memory.used,memory.total', '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, check=True, timeout=10,
                )
                elapsed = time.monotonic() - started
                timestamp = datetime.now(timezone.utc).isoformat()
                seen = set()
                for row in csv.reader(result.stdout.splitlines()):
                    if len(row) != 4:
                        raise ValueError(f'Invalid nvidia-smi row: {row}')
                    gpu, uuid, used, total = [value.strip() for value in row]
                    used, total = float(used), float(total)
                    if not (math.isfinite(used) and math.isfinite(total) and 0 <= used <= total):
                        raise ValueError(f'Invalid memory reading for GPU {gpu}')
                    seen.add(gpu)
                    for role, selected in groups.items():
                        if gpu in selected:
                            writers[role].writerow([sample, f'{elapsed:.6f}', timestamp, gpu, uuid,
                                                   used, total, len(selected)])
                missing = set(devices.split(',')) - seen
                if missing:
                    raise ValueError(f'Missing GPUs: {sorted(missing)}')
            except Exception as error:
                print(f'{datetime.now(timezone.utc).isoformat()} sample={sample} sampling failed: {error}',
                      file=sys.stderr, flush=True)
            finally:
                for stream in streams.values():
                    stream.flush()
            sample += 1
            stop.wait(max(0, interval - (time.monotonic() - tick)))
    finally:
        for stream in streams.values():
            stream.close()


if __name__ == '__main__':
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    collect_memory(*sys.argv[1:5], float(sys.argv[5]), stop)
PY_MEMORY
    sampler_pid=$!
    pids+=("$sampler_pid")
}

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
echo "Teacher: GPUs=$VLLM_DEVICES TP=$VLLM_TP services=$VLLM_SERVICE_COUNT endpoints=$SPECO_VLLM_ENDPOINTS"
if [[ "$TRANSFER_BACKEND" == mooncake ]]; then
    echo "Mooncake: $SPECO_TQ_MOONCAKE_MASTER"
fi
echo "Transfer: backend=$TRANSFER_BACKEND hidden_states=$SPECO_VLLM_HIDDEN_STATES_STORE TQ=$SPECO_TQ_STORAGE_BACKEND"
if [[ "$TRANSFER_BACKEND" == file ]]; then
    echo "Hidden-state files: $SPECO_VLLM_SHARED_HIDDEN_STATES_ROOT; Mooncake master disabled"
fi
echo "Model: $MODEL_PATH"
echo "Training: GPUs=$TRAIN_DEVICES batch/card=2 packing=true anchors=512 steps=$MAX_STEPS"
echo "Budget: global_batch=$((TRAIN_GPUS * BATCH_SIZE_PER_GPU)) steps=$MAX_STEPS; save=final_only"
echo "Experiments: ${EXPERIMENT_KINDS[*]}; MC_TCP_ENABLE_CONNECTION_POOL=$MC_TCP_ENABLE_CONNECTION_POOL"
echo "Capture: aux=$VLLM_AUX_HIDDEN_STATE_LAYER_IDS all=$VLLM_HIDDEN_STATE_LAYER_IDS"
echo "GPU memory: nvidia-smi board-wide samples every ${MEMORY_SAMPLE_INTERVAL}s; teacher/training CSVs per group"
cat > "$EXPERIMENT_ROOT/logs/memory_measurement.txt" <<EOF
Method: actual nvidia-smi memory.used and memory.total, units MiB, board-wide.
Experiments: ${EXPERIMENT_KINDS[*]}; MC_TCP_ENABLE_CONNECTION_POOL=$MC_TCP_ENABLE_CONNECTION_POOL.
Transfer: backend=$TRANSFER_BACKEND; hidden_states=$SPECO_VLLM_HIDDEN_STATES_STORE; TQ=$SPECO_TQ_STORAGE_BACKEND.
Teacher GPUs: $VLLM_DEVICES; training GPUs: $TRAIN_DEVICES.
Requested sampling interval: ${MEMORY_SAMPLE_INTERVAL}s; query duration can increase gaps.
Each group window starts before its training process and ends after process exit,
including initialization and final checkpoint saving; teacher startup is outside these windows.
Board memory includes other processes, contexts, allocator pools and library allocations.
Observed peak is a sampling lower bound, not a guaranteed instantaneous peak.
These measurements do not isolate KV cache. No draft inference KV/state measurement is collected.
Teacher vLLM KV block occupancy is in teacher.log; startup capacity is profiling/layout-derived.
Logical draft KV/state byte formulas in the separate offline tool are estimates, not these samples.
Sampling errors and missing GPUs are reported in memory_<group>.sampler.log.
EOF

service_pids=()
if [[ "$TRANSFER_BACKEND" == mooncake ]]; then
setsid mooncake_master --rpc_port="$MOONCAKE_RPC_PORT" > "$EXPERIMENT_ROOT/logs/mooncake.log" 2>&1 &
master_pid=$!
pids+=("$master_pid")
service_pids+=("$master_pid")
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
fi
# Call the original teacher directly: the comparison wrapper forces Mooncake.
export DEVICE_ENV=CUDA_VISIBLE_DEVICES
setsid bash tools/run_qwen3-8b_drafter_hidden_state_vllm.sh > "$EXPERIMENT_ROOT/logs/teacher.log" 2>&1 &
teacher_pid=$!
pids+=("$teacher_pid")
service_pids+=("$teacher_pid")
"$PYTHON_BIN" tools/wait_for_vllm_endpoints.py \
    --endpoints "$SPECO_VLLM_ENDPOINTS" --timeout-seconds "$VLLM_READY_TIMEOUT_SECONDS"

# Keep the original training entry and the same architecture settings as the
# comparison wrappers, without sourcing their forced Mooncake environment.
run_training() (
    local kind=$1
    export DSPARK_DRAFT_ATTN=null DSPARK_MLA_PRESET=null
    export DSPARK_MLA_Q_LORA_RANK=null DSPARK_MLA_KV_LORA_RANK=null
    case "$kind" in
        baseline) local draft_kind=gqa ;;
        mla)
            local draft_kind=mla
            export DSPARK_DRAFT_ATTN=mla DSPARK_MLA_PRESET=${MLA_PRESET:-default}
            export DSPARK_MLA_Q_LORA_RANK=${MLA_Q_LORA_RANK:-null}
            export DSPARK_MLA_KV_LORA_RANK=${MLA_KV_LORA_RANK:-null}
            ;;
        mamba) local draft_kind=mamba2_block; export DSPARK_DRAFT_ATTN=mamba2_block ;;
    esac
    export DRAFT_CKPTS_DIR="$EXPERIMENT_ROOT/$draft_kind"
    export EXP_NAME="${EXPERIMENT_NAME:-attention_comparison}_${draft_kind}"
    # The exec preserves the process-group leader used by cleanup.
    exec setsid bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
)

# Run only selected experiments, in the requested order, on the same four GPUs.
for kind in "${EXPERIMENT_KINDS[@]}"; do
    kill -0 "${service_pids[@]}"
    echo "$(date -Is) Starting $kind"
    start_memory_sampler "$kind"
    run_training "$kind" \
        > "$EXPERIMENT_ROOT/logs/train_${kind}.log" 2>&1 &
    train_pid=$!
    pids+=("$train_pid")
    wait "$train_pid"
    kill -TERM "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" || echo "Memory sampler failed for $kind; inspect logs/memory_$kind.sampler.log" >&2
    pids=("${service_pids[@]}")
    echo "$(date -Is) Completed $kind"
done
echo "Selected experiments completed, including checkpoint saving: ${EXPERIMENT_KINDS[*]}"
