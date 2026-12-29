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

# Standalone DSpark draft-model training using an already-running hidden-state
# vLLM. Start tools/run_qwen3-8b_drafter_hidden_state_vllm.sh in another terminal
# first. This process owns Ray/TQ, Producer and Consumer, but it must not own
# the target vLLM so inference and training can use different accelerators.

project_name=${PROJECT_NAME:-verl_dspark_drafter}
exp_name=${EXP_NAME:-qwen3_8b_dspark_separate_training}
TRAIN_LOGGERS=${TRAIN_LOGGERS:-'["console","swanlab"]'}
# Configure SWANLAB_API_KEY externally; SWANLAB_MODE=offline is also supported.

draft_train_gpus_per_node=${TRAIN_GPUS:-2}

DATA_SOURCE=${DATA_SOURCE:-online} # online | saved_hidden
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-8B}
# online: JSONL/Parquet input; saved_hidden: directory containing metadata.json and manifest.jsonl.
TRAIN_FILE=${TRAIN_FILE:-/path/to/train_file.jsonl}
# Optional. Leave empty to initialize DSpark from the target-model/config
# fallback; set it only when loading or resuming an existing drafter.
DRAFTER_PATH=${DRAFTER_PATH:-}
DRAFT_CKPTS_DIR=${DRAFT_CKPTS_DIR:-/path/to/dspark_draft_checkpoints}

PYTHON_BIN=${PYTHON_BIN:-python3}
DEVICE_ENV=${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}
TRAIN_DEVICES=${TRAIN_DEVICES:-2,3}
SPECO_VLLM_ENDPOINTS=${SPECO_VLLM_ENDPOINTS:-'[http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1]'}
VLLM_READY_TIMEOUT_SECONDS=${VLLM_READY_TIMEOUT_SECONDS:-120}
export SPECO_STANDALONE_LOG_LEVEL=${SPECO_STANDALONE_LOG_LEVEL:-INFO}

# Producer -> vLLM concurrency and bounded queues. MAX_INFLIGHT_REQUESTS is the
# process-wide request limit; PER_ENDPOINT_CONCURRENCY applies independently to
# every URL in SPECO_VLLM_ENDPOINTS.
VLLM_REQUEST_TIMEOUT=${VLLM_REQUEST_TIMEOUT:-120}
VLLM_MAX_INFLIGHT_REQUESTS=${VLLM_MAX_INFLIGHT_REQUESTS:-64}
VLLM_PER_ENDPOINT_CONCURRENCY=${VLLM_PER_ENDPOINT_CONCURRENCY:-32}
VLLM_SUCCESS_LOG_INTERVAL=${VLLM_SUCCESS_LOG_INTERVAL:-100}
PRODUCER_INPUT_QUEUE_SIZE=${PRODUCER_INPUT_QUEUE_SIZE:-32}
PRODUCER_PUBLISH_QUEUE_SIZE=${PRODUCER_PUBLISH_QUEUE_SIZE:-16}
PRODUCER_PUBLISH_WORKERS=${PRODUCER_PUBLISH_WORKERS:-4}
PRODUCER_PUBLISH_MAX_ATTEMPTS=${PRODUCER_PUBLISH_MAX_ATTEMPTS:-3}
PRODUCER_PUBLISH_RETRY_BACKOFF_SECONDS=${PRODUCER_PUBLISH_RETRY_BACKOFF_SECONDS:-0.5}
PRODUCER_MAX_PENDING_SAMPLES=${PRODUCER_MAX_PENDING_SAMPLES:-1024}
PRODUCER_PENDING_POLL_INTERVAL=${PRODUCER_PENDING_POLL_INTERVAL:-0.5}
PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-8192}
PRODUCER_MAX_FEATURE_LENGTH=${PRODUCER_MAX_FEATURE_LENGTH:-0}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-8192}
# Per-epoch input shuffle (speculators rng.permutation(seed, epoch) recipe).
# JSONL inputs shuffle through a byte-offset index; Parquet inputs have no
# bounded shuffled reader and the producer rejects shuffle=true for them, so
# the default stays sequential there. Set PRODUCER_SHUFFLE explicitly to
# override.
if [ -z "${PRODUCER_SHUFFLE:-}" ]; then
    case "${TRAIN_FILE,,}" in
        *.parquet|*.pq) PRODUCER_SHUFFLE=false ;;
        *) PRODUCER_SHUFFLE=true ;;
    esac
fi
PRODUCER_SHUFFLE_SEED=${PRODUCER_SHUFFLE_SEED:-42}

# Event-driven Ray scheduler watermarks. The low watermark defaults to half of
# Producer capacity; both values count global ready samples in TQ.
SCHEDULER_LOW_WATERMARK_SAMPLES=${SCHEDULER_LOW_WATERMARK_SAMPLES:-$((PRODUCER_MAX_PENDING_SAMPLES / 2))}
SCHEDULER_HIGH_WATERMARK_SAMPLES=${SCHEDULER_HIGH_WATERMARK_SAMPLES:-${PRODUCER_MAX_PENDING_SAMPLES}}

# Standalone trainer.
MAX_STEPS=${MAX_STEPS:-10000}
SAVE_INTERVAL_STEPS=${SAVE_INTERVAL_STEPS:-2000}
SAVE_INTERVAL_EPOCHS=${SAVE_INTERVAL_EPOCHS:-0}
SAVE_FINAL_CHECKPOINT=${SAVE_FINAL_CHECKPOINT:-true}
BATCH_SIZE_PER_GPU=${BATCH_SIZE_PER_GPU:-4}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
LR_SCHEDULER_TYPE=$(printf '%s' "${LR_SCHEDULER_TYPE:-cosine}" | tr '[:upper:]' '[:lower:]' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
if [[ "${LR_SCHEDULER_TYPE}" =~ ^(cosine|global_cosine|clamped_global_cosine)$ ]]; then
    # Leave the cosine plan unset on resume so the checkpoint supplies its values.
    if [[ -n "${DRAFTER_PATH}" && -f "${DRAFTER_PATH}/metadata.json" ]]; then
        LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-null}
        LR_DECAY_STEPS=${LR_DECAY_STEPS:-null}
        MIN_LR_RATIO=${MIN_LR_RATIO:-null}
    else
        LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-0}
        LR_DECAY_STEPS=${LR_DECAY_STEPS:-null}
    fi
fi
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-100}
LR_DECAY_STEPS=${LR_DECAY_STEPS:-10000}
MIN_LR_RATIO=${MIN_LR_RATIO:-0.1}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-false}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}

# DSpark architecture, sampling and losses. These are vLLM hidden-state output
# IDs; the launcher converts them to zero-based DSpark decoder-layer IDs.
DSPARK_BLOCK_SIZE=${DSPARK_BLOCK_SIZE:-8}
DSPARK_NUM_ANCHORS=${DSPARK_NUM_ANCHORS:-512}
# Optional trainer-side crop. Zero keeps the full feature sequence.
DSPARK_MAX_WINDOW=${DSPARK_MAX_WINDOW:-0}
DSPARK_LOSS_MODE=${DSPARK_LOSS_MODE:-full_vocab}
DSPARK_SAMPLED_CE_NEGATIVES=${DSPARK_SAMPLED_CE_NEGATIVES:-0}
DSPARK_LOSS_DECAY_GAMMA=${DSPARK_LOSS_DECAY_GAMMA:-4}
DSPARK_NUM_TARGET_LAYERS=${DSPARK_NUM_TARGET_LAYERS:-5}
DSPARK_NUM_HIDDEN_LAYERS=${DSPARK_NUM_HIDDEN_LAYERS:-5}
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[1,9,17,25,33]'}
DSPARK_MARKOV_RANK=${DSPARK_MARKOV_RANK:-256}
DSPARK_MARKOV_HEAD_TYPE=${DSPARK_MARKOV_HEAD_TYPE:-vanilla}
DSPARK_CE_LOSS_ALPHA=${DSPARK_CE_LOSS_ALPHA:-0.1}
DSPARK_L1_LOSS_ALPHA=${DSPARK_L1_LOSS_ALPHA:-0.45}
# auto selects the native CUDA/Ascend fused loss when its Triton backend is available.
DSPARK_DISTRIBUTION_LOSS_IMPL=${DSPARK_DISTRIBUTION_LOSS_IMPL:-auto}
DSPARK_L1_CHUNK_SIZE=${DSPARK_L1_CHUNK_SIZE:-0}
# Train the confidence head against the analytical acceptance rate
# alpha = sum_v min(p_v, q_v) = 1 - TV. The standalone producer collects the
# target final hidden state whenever either loss is enabled, so the head can be
# trained from the same dflash_aux_plus_last feature protocol.
DSPARK_CONFIDENCE_HEAD_ALPHA=${DSPARK_CONFIDENCE_HEAD_ALPHA:-1.0}
DSPARK_CONFIDENCE_HEAD_WITH_MARKOV=${DSPARK_CONFIDENCE_HEAD_WITH_MARKOV:-true}
DSPARK_CONFIDENCE_LOSS_ALPHA=${DSPARK_CONFIDENCE_LOSS_ALPHA:-1.0}
DSPARK_DEBUG_LOG=${DSPARK_DEBUG_LOG:-false}
DSPARK_DEBUG_LOG_FIRST_N=${DSPARK_DEBUG_LOG_FIRST_N:-2}
DSPARK_DEBUG_LOG_INTERVAL=${DSPARK_DEBUG_LOG_INTERVAL:-100}

export "${DEVICE_ENV}=${TRAIN_DEVICES}"
export SPECO_VLLM_ENDPOINTS

# Fail before entering the unified launcher when the separately managed vLLM
# is absent. Otherwise a localhost endpoint would make the launcher start its
# fallback vLLM inside the training process and on the training devices.
if [[ "${DATA_SOURCE}" == "online" ]]; then
    if ! "${PYTHON_BIN}" tools/wait_for_vllm_endpoints.py \
        --endpoints "${SPECO_VLLM_ENDPOINTS}" \
        --timeout-seconds "${VLLM_READY_TIMEOUT_SECONDS}"; then
        echo "Start tools/run_qwen3-8b_drafter_hidden_state_vllm.sh first" >&2
        exit 1
    fi
fi

# Choose epoch/token-budget or the original fixed-sample step mode.
if [[ -n "${NUM_EPOCHS:-}" ]]; then
    training_budget_args=(
        "actor_rollout_ref.rollout.drafter.training.num_epochs=${NUM_EPOCHS}"
        "actor_rollout_ref.rollout.drafter.training.max_packed_tokens=${MAX_PACKED_TOKENS:?Set MAX_PACKED_TOKENS for epoch training}"
        "actor_rollout_ref.rollout.drafter.training.prepared_metadata=${PREPARED_METADATA:-null}"
        "actor_rollout_ref.rollout.drafter.training.seed=${TRAIN_SEED:-42}"
        "actor_rollout_ref.rollout.drafter.training.in_order=${IN_ORDER:-true}"
    )
else
    training_budget_args=(
        "actor_rollout_ref.rollout.drafter.training.max_steps=${MAX_STEPS}"
        "actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${BATCH_SIZE_PER_GPU}"
    )
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m verl_speco.standalone_tq_training_launcher \
    speco.draft_training.runtime_backend=ray \
    speco.draft_training.num_gpus_per_node=${draft_train_gpus_per_node} \
    speco.draft_training.nnodes=1 \
    speco.draft_training.standalone=True \
    speco.draft_training.data_source=${DATA_SOURCE} \
    speco.draft_training.scheduler.low_watermark_samples=${SCHEDULER_LOW_WATERMARK_SAMPLES} \
    speco.draft_training.scheduler.high_watermark_samples=${SCHEDULER_HIGH_WATERMARK_SAMPLES} \
    data.train_files=${TRAIN_FILE} \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH} \
    actor_rollout_ref.rollout.drafter.checkpoint_path=${DRAFT_CKPTS_DIR} \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
    actor_rollout_ref.rollout.drafter.training.mode=offline \
    actor_rollout_ref.rollout.drafter.training.strategy=ddp \
    "${training_budget_args[@]}" \
    actor_rollout_ref.rollout.drafter.training.save_interval_steps=${SAVE_INTERVAL_STEPS} \
    actor_rollout_ref.rollout.drafter.training.save_interval_epochs=${SAVE_INTERVAL_EPOCHS} \
    actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=${SAVE_FINAL_CHECKPOINT} \
    actor_rollout_ref.rollout.drafter.training.packing.enable=true \
    actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_batch_workers=12 \
    actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_batches=12 \
    'actor_rollout_ref.rollout.drafter.training.adamw_betas=[0.9,0.999]' \
    actor_rollout_ref.rollout.drafter.training.lr=${LEARNING_RATE} \
    actor_rollout_ref.rollout.drafter.training.lr_warmup_steps=${LR_WARMUP_STEPS} \
    actor_rollout_ref.rollout.drafter.training.lr_scheduler_type=${LR_SCHEDULER_TYPE} \
    actor_rollout_ref.rollout.drafter.training.lr_decay_steps=${LR_DECAY_STEPS} \
    actor_rollout_ref.rollout.drafter.training.min_lr_ratio=${MIN_LR_RATIO} \
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.dspark_block_size=${DSPARK_BLOCK_SIZE} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=${DSPARK_NUM_ANCHORS} \
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=${DSPARK_MAX_WINDOW} \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_mode=${DSPARK_LOSS_MODE} \
    actor_rollout_ref.rollout.drafter.training.dspark_sampled_ce_negatives=${DSPARK_SAMPLED_CE_NEGATIVES} \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_decay_gamma=${DSPARK_LOSS_DECAY_GAMMA} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_target_layers=${DSPARK_NUM_TARGET_LAYERS} \
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=${DSPARK_NUM_HIDDEN_LAYERS} \
    speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS} \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_rank=${DSPARK_MARKOV_RANK} \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_head_type=${DSPARK_MARKOV_HEAD_TYPE} \
    actor_rollout_ref.rollout.drafter.training.dspark_ce_loss_alpha=${DSPARK_CE_LOSS_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_l1_loss_alpha=${DSPARK_L1_LOSS_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_distribution_loss_impl=${DSPARK_DISTRIBUTION_LOSS_IMPL} \
    actor_rollout_ref.rollout.drafter.training.dspark_l1_chunk_size=${DSPARK_L1_CHUNK_SIZE} \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_head_alpha=${DSPARK_CONFIDENCE_HEAD_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_target_mode=probabilistic \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_head_with_markov=${DSPARK_CONFIDENCE_HEAD_WITH_MARKOV} \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_loss_alpha=${DSPARK_CONFIDENCE_LOSS_ALPHA} \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log=${DSPARK_DEBUG_LOG} \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log_first_n=${DSPARK_DEBUG_LOG_FIRST_N} \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log_interval=${DSPARK_DEBUG_LOG_INTERVAL} \
    speco.standalone_tq_producer.request_timeout=${VLLM_REQUEST_TIMEOUT} \
    speco.standalone_tq_producer.max_inflight_requests=${VLLM_MAX_INFLIGHT_REQUESTS} \
    speco.standalone_tq_producer.per_endpoint_concurrency=${VLLM_PER_ENDPOINT_CONCURRENCY} \
    speco.standalone_tq_producer.vllm_success_log_interval=${VLLM_SUCCESS_LOG_INTERVAL} \
    speco.standalone_tq_producer.input_queue_size=${PRODUCER_INPUT_QUEUE_SIZE} \
    speco.standalone_tq_producer.publish_queue_size=${PRODUCER_PUBLISH_QUEUE_SIZE} \
    speco.standalone_tq_producer.publish_workers=${PRODUCER_PUBLISH_WORKERS} \
    speco.standalone_tq_producer.publish_max_attempts=${PRODUCER_PUBLISH_MAX_ATTEMPTS} \
    speco.standalone_tq_producer.publish_retry_backoff_seconds=${PRODUCER_PUBLISH_RETRY_BACKOFF_SECONDS} \
    speco.standalone_tq_producer.max_pending_samples=${PRODUCER_MAX_PENDING_SAMPLES} \
    speco.standalone_tq_producer.pending_poll_interval_seconds=${PRODUCER_PENDING_POLL_INTERVAL} \
    speco.standalone_tq_producer.max_sequence_length=${PRODUCER_MAX_SEQUENCE_LENGTH} \
    speco.standalone_tq_producer.max_feature_length=${PRODUCER_MAX_FEATURE_LENGTH} \
    speco.standalone_tq_producer.min_supervised_tokens=${PRODUCER_MIN_SUPERVISED_TOKENS:-1} \
    actor_rollout_ref.rollout.drafter.training.prepare_num_workers=${PREPARE_NUM_WORKERS:-8} \
    speco.standalone_tq_producer.generation_max_tokens=${PRODUCER_GENERATION_MAX_TOKENS} \
    speco.standalone_tq_producer.shuffle=${PRODUCER_SHUFFLE} \
    speco.standalone_tq_producer.shuffle_seed=${PRODUCER_SHUFFLE_SEED} \
    trainer.project_name=${project_name} \
    trainer.logger="${TRAIN_LOGGERS}" \
    trainer.experiment_name=${exp_name} \
    "$@"
