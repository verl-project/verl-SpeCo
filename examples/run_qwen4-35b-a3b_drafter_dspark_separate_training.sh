#!/usr/bin/env bash
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
set -euo pipefail
set -x

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/.." && pwd)
cd "${repo_root}"

# Standalone DSpark draft-model training for Qwen4-35B-A3B
# (Qwen4MoeForConditionalGeneration / qwen4_moe, 40 text layers, head_dim=256,
# GDN+QSA+PLE+HyperConnection, no trailing final RMSNorm) using the
# TransferQueue / Ray reference data path on Ascend 910B.
#
# Key Qwen4-specific properties handled automatically by SpeCo:
#   - No target final norm: Qwen4 terminates in `hyper_connection_mixer` and
#     projects directly to `lm_head`, so SpeCo binds `verifier_norm = Identity`
#     instead of reading `model.norm.weight` (preventing false matches on
#     vision/MTP/per-layer norm keys).
#   - Explicit `text_config.head_dim=256` (distinct from `hidden_size //
#     num_attention_heads = 128`) and absent `text_config.intermediate_size`
#     are handled cleanly when initializing a fresh DSpark drafter.
#   - Root tokenizer uses custom `tokenization_qwen4.py` without an inline
#     Jinja chat template; when `<MODEL_PATH>/tokenizer-compat/chat_template.jinja`
#     exists, this script passes it via `--chat-template` and defaults
#     `TOKENIZER_PATH` to `<MODEL_PATH>/tokenizer-compat` unless overridden.
#
# Default 8-card Ascend 910B (64 GiB) layout:
#   - Cards 0-3: one BF16 target hidden-state vLLM replica (TP=4).
#   - Cards 4-7: DSpark drafter training (DDP, 4 ranks).
# Set `REUSE_EXTERNAL_VLLM=true` and `SPECO_VLLM_ENDPOINTS=...` to reuse an
# already-running target hidden-state service.
#
# Upstream vLLM serving boundary:
#   Serving the exported `Qwen3DSparkModel` drafter against a Qwen4Exp/Qwen4Moe
#   target requires a vLLM build with V2 Model Runner (`VLLM_USE_V2_MODEL_RUNNER=1`),
#   Qwen4 `block_input` auxiliary hidden-state capture (`EagleModelMixin`/`SupportsEagle3`),
#   `dspark`/`dflash` in the Qwen4 speculative-method allowlist, and adaptive
#   verification disabled until GDN backends support device-side query trimming.

project_name=${PROJECT_NAME:-verl_dspark_drafter}
exp_name=${EXP_NAME:-qwen4_35b_a3b_dspark_separate_training}

draft_train_gpus_per_node=${TRAIN_GPUS:-4}

# Save all stdout/stderr and TensorBoard event files under .logs/.
LOG_DIR=${LOG_DIR:-${repo_root}/.logs}
TENSORBOARD_DIR=${TENSORBOARD_DIR:-${LOG_DIR}/tensorboard}
LOG_FILE=${LOG_FILE:-${LOG_DIR}/${exp_name}_$(date +%Y%m%d_%H%M%S).log}
mkdir -p "${LOG_DIR}" "${TENSORBOARD_DIR}"
export TENSORBOARD_DIR
exec > >(tee -a "${LOG_FILE}") 2>&1
echo "Logging to ${LOG_FILE}"

MODEL_PATH=${MODEL_PATH:-<MODEL_PATH>}
# Ordinary verl prompt Parquet or JSONL is supported; target vLLM generates responses.
TRAIN_FILE=${TRAIN_FILE:-<TRAIN_FILE>}
# Optional. Leave empty to initialize a fresh 5-layer DSpark drafter from the
# target `text_config` geometry (hidden_size=2048, head_dim=256, 40 layers).
DRAFTER_PATH=${DRAFTER_PATH:-}
DRAFT_CKPTS_DIR=${DRAFT_CKPTS_DIR:-${repo_root}/dspark_draft_checkpoints}
TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-true}

# Prefer tokenizer-compat when shipped alongside the Qwen4 checkpoint so the
# Producer and vLLM chat endpoints have a standard fast tokenizer + Jinja template.
if [[ -z "${TOKENIZER_PATH:-}" ]]; then
    if [[ -d "${MODEL_PATH}/tokenizer-compat" ]]; then
        TOKENIZER_PATH="${MODEL_PATH}/tokenizer-compat"
    else
        TOKENIZER_PATH="${MODEL_PATH}"
    fi
fi
if [[ -z "${VLLM_CHAT_TEMPLATE:-}" && -f "${MODEL_PATH}/tokenizer-compat/chat_template.jinja" ]]; then
    VLLM_CHAT_TEMPLATE="${MODEL_PATH}/tokenizer-compat/chat_template.jinja"
else
    VLLM_CHAT_TEMPLATE=${VLLM_CHAT_TEMPLATE:-}
fi

# Target-model hidden-state vLLM: one BF16 TP=4 replica on cards 0-3 by default.
# Set VLLM_DEVICES_1 (and adjust VLLM_TP / TRAIN_DEVICES) if running multiple
# replicas on quantized or CPU-offloaded PLE deployments.
VLLM_DEVICES_0=${VLLM_DEVICES_0:-0,1,2,3}
VLLM_DEVICES_1=${VLLM_DEVICES_1:-}
VLLM_TP=${VLLM_TP:-4}
VLLM_HOST=${VLLM_HOST:-127.0.0.1}
VLLM_BASE_PORT=${VLLM_BASE_PORT:-8000}
VLLM_BASE_PORT_1=${VLLM_BASE_PORT_1:-8001}
VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.85}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-128}
VLLM_API_SERVER_COUNT=${VLLM_API_SERVER_COUNT:-4}
VLLM_RENDERER_NUM_WORKERS=${VLLM_RENDERER_NUM_WORKERS:-1}
# 5 auxiliary layers for 40-layer Qwen4-35B-A3B followed by final layer 40.
VLLM_HIDDEN_STATE_LAYER_IDS=${VLLM_HIDDEN_STATE_LAYER_IDS:-'[2,10,20,30,37,40]'}
HIDDEN_STATES_DIR=${HIDDEN_STATES_DIR:-/dev/shm/speco-vllm-hidden-states}
HIDDEN_STATES_STORE=${HIDDEN_STATES_STORE:-file}
export SPECO_VLLM_HIDDEN_STATES_STORE="${HIDDEN_STATES_STORE}"
SPECO_VLLM_HIDDEN_STATES_MOONCAKE_MASTER=${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_MASTER:-${SPECO_TQ_MOONCAKE_MASTER:-127.0.0.1:50051}}
SPECO_VLLM_HIDDEN_STATES_MOONCAKE_PROTOCOL=${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_PROTOCOL:-${SPECO_TQ_MOONCAKE_PROTOCOL:-tcp}}
export SPECO_VLLM_HIDDEN_STATES_MOONCAKE_MASTER
export SPECO_VLLM_HIDDEN_STATES_MOONCAKE_PROTOCOL

PYTHON_BIN=${PYTHON_BIN:-python3}
DEVICE_ENV=${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}
# Draft training owns cards 4-7 while the target replica owns cards 0-3.
TRAIN_DEVICES=${TRAIN_DEVICES:-4,5,6,7}
_default_vllm_endpoints="[http://${VLLM_HOST}:${VLLM_BASE_PORT}/v1"
if [[ -n "${VLLM_DEVICES_1}" ]]; then
    _default_vllm_endpoints+=",http://${VLLM_HOST}:${VLLM_BASE_PORT_1}/v1"
fi
_default_vllm_endpoints+="]"
SPECO_VLLM_ENDPOINTS=${SPECO_VLLM_ENDPOINTS:-"${_default_vllm_endpoints}"}
VLLM_READY_TIMEOUT_SECONDS=${VLLM_READY_TIMEOUT_SECONDS:-1800}
REUSE_EXTERNAL_VLLM=${REUSE_EXTERNAL_VLLM:-false}

# Producer -> vLLM concurrency and bounded queues.
VLLM_REQUEST_TIMEOUT=${VLLM_REQUEST_TIMEOUT:-900}
VLLM_MAX_INFLIGHT_REQUESTS=${VLLM_MAX_INFLIGHT_REQUESTS:-64}
VLLM_PER_ENDPOINT_CONCURRENCY=${VLLM_PER_ENDPOINT_CONCURRENCY:-16}
PRODUCER_INPUT_QUEUE_SIZE=${PRODUCER_INPUT_QUEUE_SIZE:-64}
PRODUCER_PUBLISH_QUEUE_SIZE=${PRODUCER_PUBLISH_QUEUE_SIZE:-64}
PRODUCER_MAX_PENDING_SAMPLES=${PRODUCER_MAX_PENDING_SAMPLES:-1024}
PRODUCER_PENDING_POLL_INTERVAL=${PRODUCER_PENDING_POLL_INTERVAL:-0.5}
PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-8192}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-$((PRODUCER_MAX_SEQUENCE_LENGTH + 1))}
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-8192}
VLLM_ENFORCE_EAGER=${VLLM_ENFORCE_EAGER:-false}
VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-2400}
export VLLM_ENGINE_READY_TIMEOUT_S
PRODUCER_MAX_FEATURE_LENGTH=${PRODUCER_MAX_FEATURE_LENGTH:-512}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-512}

# Standalone trainer.
MAX_STEPS=${MAX_STEPS:-10000}
SAVE_INTERVAL_STEPS=${SAVE_INTERVAL_STEPS:-10000}
SAVE_FINAL_CHECKPOINT=${SAVE_FINAL_CHECKPOINT:-true}
BATCH_SIZE_PER_GPU=${BATCH_SIZE_PER_GPU:-8}
LEARNING_RATE=${LEARNING_RATE:-3e-4}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-2}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-linear}
LR_DECAY_STEPS=${LR_DECAY_STEPS:-${MAX_STEPS}}
MIN_LR_RATIO=${MIN_LR_RATIO:-1e-7}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-true}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-true}
DRAFTER_STRATEGY=${DRAFTER_STRATEGY:-ddp}
FSDP_SHARD_SIZE=${FSDP_SHARD_SIZE:-1}

OPTIMIZER=${OPTIMIZER:-muon}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-2}
MUON_LR=${MUON_LR:-null}
MUON_MOMENTUM=${MUON_MOMENTUM:-0.95}
MUON_NESTEROV=${MUON_NESTEROV:-true}
MUON_WEIGHT_DECAY=${MUON_WEIGHT_DECAY:-0.1}
MUON_NS_STEPS=${MUON_NS_STEPS:-5}
MUON_ADJUST_LR_FN=${MUON_ADJUST_LR_FN:-match_rms_adamw}

# DSpark architecture, sampling and losses for 40-layer Qwen4-35B-A3B
# (vocab_size=248320, special tokens up to 248076 -> mask_token_id=248077).
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-8}
DSPARK_NUM_ANCHORS=${DSPARK_NUM_ANCHORS:-512}
DSPARK_MAX_WINDOW=${DSPARK_MAX_WINDOW:-512}
DSPARK_LOSS_MODE=${DSPARK_LOSS_MODE:-full_vocab}
DSPARK_SAMPLED_CE_NEGATIVES=${DSPARK_SAMPLED_CE_NEGATIVES:-0}
DSPARK_LOSS_DECAY_GAMMA=${DSPARK_LOSS_DECAY_GAMMA:-7}
DSPARK_NUM_TARGET_LAYERS=${DSPARK_NUM_TARGET_LAYERS:-5}
DSPARK_NUM_HIDDEN_LAYERS=${DSPARK_NUM_HIDDEN_LAYERS:-5}
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[2,10,20,30,37]'}
DSPARK_INTERMEDIATE_SIZE=${DSPARK_INTERMEDIATE_SIZE:-6144}
DSPARK_SLIDING_WINDOW=${DSPARK_SLIDING_WINDOW:-2048}
PACKING_ENABLE=${PACKING_ENABLE:-true}
PACKING_MAX_LEN=${PACKING_MAX_LEN:-0}
DSPARK_MASK_TOKEN_ID=${DSPARK_MASK_TOKEN_ID:-248077}
DSPARK_MARKOV_RANK=${DSPARK_MARKOV_RANK:-256}
DSPARK_MARKOV_HEAD_TYPE=${DSPARK_MARKOV_HEAD_TYPE:-vanilla}
DSPARK_CE_LOSS_ALPHA=${DSPARK_CE_LOSS_ALPHA:-0.1}
DSPARK_L1_LOSS_ALPHA=${DSPARK_L1_LOSS_ALPHA:-0.9}
DSPARK_L1_CHUNK_SIZE=${DSPARK_L1_CHUNK_SIZE:-512}
DSPARK_DISTRIBUTION_LOSS_IMPL=${DSPARK_DISTRIBUTION_LOSS_IMPL:-auto}
DSPARK_CONFIDENCE_HEAD_ALPHA=${DSPARK_CONFIDENCE_HEAD_ALPHA:-1.0}
DSPARK_CONFIDENCE_HEAD_WITH_MARKOV=${DSPARK_CONFIDENCE_HEAD_WITH_MARKOV:-true}
DSPARK_CONFIDENCE_LOSS_ALPHA=${DSPARK_CONFIDENCE_LOSS_ALPHA:-1.0}
DSPARK_DEBUG_LOG=${DSPARK_DEBUG_LOG:-false}
DSPARK_DEBUG_LOG_FIRST_N=${DSPARK_DEBUG_LOG_FIRST_N:-2}
DSPARK_DEBUG_LOG_INTERVAL=${DSPARK_DEBUG_LOG_INTERVAL:-100}

VLLM_AUX_HIDDEN_STATE=${VLLM_AUX_HIDDEN_STATE:-block_input}
SPECULATIVE_CONFIG=$(printf '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"aux_hidden_state":"%s","eagle_aux_hidden_state_layer_ids":%s}}}' "${VLLM_AUX_HIDDEN_STATE}" "${VLLM_HIDDEN_STATE_LAYER_IDS}")

VLLM_PIDS=()
cleanup_vllm() {
    for pid in "${VLLM_PIDS[@]}"; do
        if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
            continue
        fi
        kill -TERM -"${pid}" 2>/dev/null || kill -TERM "${pid}" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "${pid}" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "${pid}" 2>/dev/null; then
            kill -KILL -"${pid}" 2>/dev/null || kill -KILL "${pid}" 2>/dev/null || true
        fi
        wait "${pid}" 2>/dev/null || true
    done
}
trap cleanup_vllm EXIT INT TERM

if [[ "${REUSE_EXTERNAL_VLLM}" == "true" ]]; then
    echo "REUSE_EXTERNAL_VLLM=true: reusing ${SPECO_VLLM_ENDPOINTS}; not starting vLLM"
else
vllm_extra_args=()
if [[ "${TRUST_REMOTE_CODE}" == "true" ]]; then
    vllm_extra_args+=(--trust-remote-code)
fi
if [[ -n "${VLLM_CHAT_TEMPLATE}" ]]; then
    vllm_extra_args+=(--chat-template "${VLLM_CHAT_TEMPLATE}")
fi
if [[ "${VLLM_ENFORCE_EAGER}" == "true" ]]; then
    vllm_extra_args+=(--enforce-eager)
fi
if [[ -n "${VLLM_API_SERVER_COUNT}" && "${VLLM_API_SERVER_COUNT}" != "0" ]]; then
    vllm_extra_args+=(--api-server-count "${VLLM_API_SERVER_COUNT}")
fi
if [[ -n "${VLLM_RENDERER_NUM_WORKERS}" && "${VLLM_RENDERER_NUM_WORKERS}" != "0" ]]; then
    vllm_extra_args+=(--renderer-num-workers "${VLLM_RENDERER_NUM_WORKERS}")
fi

VLLM_REPLICA_DEVICES=("${VLLM_DEVICES_0}")
VLLM_REPLICA_PORTS=("${VLLM_BASE_PORT}")
if [[ -n "${VLLM_DEVICES_1}" ]]; then
    VLLM_REPLICA_DEVICES+=("${VLLM_DEVICES_1}")
    VLLM_REPLICA_PORTS+=("${VLLM_BASE_PORT_1}")
fi
for replica in "${!VLLM_REPLICA_DEVICES[@]}"; do
    replica_devices="${VLLM_REPLICA_DEVICES[${replica}]}"
    replica_port="${VLLM_REPLICA_PORTS[${replica}]}"
    service_hidden_states_dir="${HIDDEN_STATES_DIR}/service-${replica}"
    mkdir -p "${service_hidden_states_dir}"
    if [[ "${HIDDEN_STATES_STORE}" == "mooncake" ]]; then
        KV_TRANSFER_CONFIG=$(printf '{"kv_connector":"SpecoMooncakeHiddenStatesConnector","kv_connector_module_path":"verl_speco.mooncake_hidden_states_connector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake":{"local_hostname":"%s","metadata_server":"%s","master_server_address":"%s","global_segment_size":%s,"local_buffer_size":%s,"protocol":"%s","device_name":"%s","num_writer_threads":%s}}}' \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_LOCAL_HOSTNAME:-$(hostname -I 2>/dev/null | awk '{print $1}')}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_METADATA_SERVER:-P2PHANDSHAKE}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_MASTER}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_GLOBAL_SEGMENT_BYTES:-4294967296}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_LOCAL_BUFFER_BYTES:-2147483648}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_PROTOCOL}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_DEVICE_NAME:-${SPECO_TQ_MOONCAKE_DEVICE_NAME:-}}" \
            "${SPECO_VLLM_HIDDEN_STATES_MOONCAKE_WRITER_THREADS:-8}")
    else
        KV_TRANSFER_CONFIG=$(printf '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"%s","use_synchronization_lock":true}}' "${service_hidden_states_dir}")
    fi
    setsid env "${DEVICE_ENV}=${replica_devices}" VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "${MODEL_PATH}" \
        --host "${VLLM_HOST}" \
        --port "${replica_port}" \
        --tensor-parallel-size "${VLLM_TP}" \
        --gpu-memory-utilization "${VLLM_GPU_MEMORY_UTILIZATION}" \
        --max-num-seqs "${VLLM_MAX_NUM_SEQS}" \
        --max-model-len "${VLLM_MAX_MODEL_LEN}" \
        --max-num-batched-tokens "${VLLM_MAX_NUM_BATCHED_TOKENS}" \
        "${vllm_extra_args[@]}" \
        --speculative-config "${SPECULATIVE_CONFIG}" \
        --kv-transfer-config "${KV_TRANSFER_CONFIG}" \
        --enable-chunked-prefill \
        &
    VLLM_PIDS+=($!)
    echo "HIDDEN_STATE_VLLM_STARTED replica=${replica} pid=${VLLM_PIDS[${replica}]} devices=${replica_devices} tp=${VLLM_TP} endpoint=http://${VLLM_HOST}:${replica_port}/v1"
done
fi

export "${DEVICE_ENV}=${TRAIN_DEVICES}"
export SPECO_VLLM_ENDPOINTS
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

TQ_STORAGE_BACKEND=${TQ_STORAGE_BACKEND:-SimpleStorage}
SPECO_TQ_MOONCAKE_MASTER=${SPECO_TQ_MOONCAKE_MASTER:-127.0.0.1:50051}
export SPECO_TQ_STORAGE_BACKEND="${TQ_STORAGE_BACKEND}"
export SPECO_TQ_MOONCAKE_MASTER
export SPECO_TQ_PRODUCER_LINGER_SECONDS=${SPECO_TQ_PRODUCER_LINGER_SECONDS:-600}

if ! "${PYTHON_BIN}" tools/wait_for_vllm_endpoints.py \
    --endpoints "${SPECO_VLLM_ENDPOINTS}" \
    --timeout-seconds "${VLLM_READY_TIMEOUT_SECONDS}"; then
    echo "Timed out waiting for the Qwen4 hidden-state vLLM replica(s) (${SPECO_VLLM_ENDPOINTS})" >&2
    exit 1
fi

DATA_TRANSPORT=${DATA_TRANSPORT:-ray_reference}

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m verl_speco.standalone_tq_training_launcher \
    speco.draft_training.num_gpus_per_node=${draft_train_gpus_per_node} \
    speco.draft_training.nnodes=1 \
    speco.draft_training.standalone=True \
    speco.draft_training.runtime_backend=ray \
    speco.draft_training.data_transport=${DATA_TRANSPORT} \
    data.train_files=${TRAIN_FILE} \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.trust_remote_code=${TRUST_REMOTE_CODE} \
    actor_rollout_ref.actor.strategy=${DRAFTER_STRATEGY} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD} \
    actor_rollout_ref.rollout.drafter.training.fsdp_shard_size=${FSDP_SHARD_SIZE} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH} \
    actor_rollout_ref.rollout.drafter.checkpoint_path=${DRAFT_CKPTS_DIR} \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
    actor_rollout_ref.rollout.drafter.training.mode=offline \
    actor_rollout_ref.rollout.drafter.training.max_steps=${MAX_STEPS} \
    actor_rollout_ref.rollout.drafter.training.save_interval_steps=${SAVE_INTERVAL_STEPS} \
    actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=${SAVE_FINAL_CHECKPOINT} \
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.rollout.drafter.training.lr=${LEARNING_RATE} \
    actor_rollout_ref.rollout.drafter.training.lr_warmup_steps=${LR_WARMUP_STEPS} \
    actor_rollout_ref.rollout.drafter.training.lr_scheduler_type=${LR_SCHEDULER_TYPE} \
    actor_rollout_ref.rollout.drafter.training.lr_decay_steps=${LR_DECAY_STEPS} \
    actor_rollout_ref.rollout.drafter.training.min_lr_ratio=${MIN_LR_RATIO} \
    actor_rollout_ref.rollout.drafter.training.optimizer=${OPTIMIZER} \
    actor_rollout_ref.rollout.drafter.training.weight_decay=${WEIGHT_DECAY} \
    actor_rollout_ref.rollout.drafter.training.muon_lr=${MUON_LR} \
    actor_rollout_ref.rollout.drafter.training.muon_momentum=${MUON_MOMENTUM} \
    actor_rollout_ref.rollout.drafter.training.muon_nesterov=${MUON_NESTEROV} \
    actor_rollout_ref.rollout.drafter.training.muon_weight_decay=${MUON_WEIGHT_DECAY} \
    actor_rollout_ref.rollout.drafter.training.muon_ns_steps=${MUON_NS_STEPS} \
    actor_rollout_ref.rollout.drafter.training.muon_adjust_lr_fn=${MUON_ADJUST_LR_FN} \
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.dspark_block_size=${DSPARK_BLOCK_SIZE} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=${DSPARK_NUM_ANCHORS} \
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=${DSPARK_MAX_WINDOW} \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_mode=${DSPARK_LOSS_MODE} \
    actor_rollout_ref.rollout.drafter.training.dspark_sampled_ce_negatives=${DSPARK_SAMPLED_CE_NEGATIVES} \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_decay_gamma=${DSPARK_LOSS_DECAY_GAMMA} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_target_layers=${DSPARK_NUM_TARGET_LAYERS} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=${DSPARK_NUM_HIDDEN_LAYERS} \
    actor_rollout_ref.rollout.drafter.training.dspark_intermediate_size=${DSPARK_INTERMEDIATE_SIZE} \
    speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS} \
    speco.standalone_tq_producer.tokenizer_path=${TOKENIZER_PATH} \
    speco.standalone_tq_producer.trust_remote_code=${TRUST_REMOTE_CODE} \
    actor_rollout_ref.rollout.drafter.training.dspark_sliding_window=${DSPARK_SLIDING_WINDOW} \
    actor_rollout_ref.rollout.drafter.training.packing.enable=${PACKING_ENABLE} \
    actor_rollout_ref.rollout.drafter.training.packing.max_packed_len=${PACKING_MAX_LEN} \
    actor_rollout_ref.rollout.drafter.training.dspark_mask_token_id=${DSPARK_MASK_TOKEN_ID} \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_rank=${DSPARK_MARKOV_RANK} \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_head_type=${DSPARK_MARKOV_HEAD_TYPE} \
    actor_rollout_ref.rollout.drafter.training.dspark_ce_loss_alpha=${DSPARK_CE_LOSS_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_l1_loss_alpha=${DSPARK_L1_LOSS_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_l1_chunk_size=${DSPARK_L1_CHUNK_SIZE} \
    actor_rollout_ref.rollout.drafter.training.dspark_distribution_loss_impl=${DSPARK_DISTRIBUTION_LOSS_IMPL} \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_head_alpha=${DSPARK_CONFIDENCE_HEAD_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_head_with_markov=${DSPARK_CONFIDENCE_HEAD_WITH_MARKOV} \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_loss_alpha=${DSPARK_CONFIDENCE_LOSS_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log=${DSPARK_DEBUG_LOG} \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log_first_n=${DSPARK_DEBUG_LOG_FIRST_N} \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log_interval=${DSPARK_DEBUG_LOG_INTERVAL} \
    speco.standalone_tq_producer.request_timeout=${VLLM_REQUEST_TIMEOUT} \
    speco.standalone_tq_producer.max_inflight_requests=${VLLM_MAX_INFLIGHT_REQUESTS} \
    speco.standalone_tq_producer.per_endpoint_concurrency=${VLLM_PER_ENDPOINT_CONCURRENCY} \
    speco.standalone_tq_producer.input_queue_size=${PRODUCER_INPUT_QUEUE_SIZE} \
    speco.standalone_tq_producer.publish_queue_size=${PRODUCER_PUBLISH_QUEUE_SIZE} \
    speco.standalone_tq_producer.max_pending_samples=${PRODUCER_MAX_PENDING_SAMPLES} \
    speco.standalone_tq_producer.pending_poll_interval_seconds=${PRODUCER_PENDING_POLL_INTERVAL} \
    speco.standalone_tq_producer.max_sequence_length=${PRODUCER_MAX_SEQUENCE_LENGTH} \
    speco.standalone_tq_producer.max_feature_length=${PRODUCER_MAX_FEATURE_LENGTH} \
    speco.standalone_tq_producer.generation_max_tokens=${PRODUCER_GENERATION_MAX_TOKENS} \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${exp_name} \
    trainer.logger='["console","tensorboard"]' \
    "$@"
