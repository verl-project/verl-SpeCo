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

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/.." && pwd)
cd "${repo_root}"

# GPU two-stage / standalone training example for a Qwen3-8B DFlare drafter
# (7 draft layers over 9 uniformly sampled target layers, block_size=16).
#
# Supports both:
#   - DATA_SOURCE=online       : stream hidden states from external vLLM serve endpoints
#   - DATA_SOURCE=saved_hidden : consume persisted Stage-1 raw hidden shards from disk
#
# Layer-ID convention (Qwen3-8B, 36 decoder layers):
#   vLLM 1-based aux output IDs [2,6,10,14,18,22,26,30,34] map to 0-based
#   decoder target_layer_ids [1,5,9,13,17,21,25,29,33].
DATA_SOURCE=${DATA_SOURCE:-online} # online | saved_hidden
MODEL_PATH=${MODEL_PATH:-/path/to/Qwen3-8B}
TRAIN_FILE=${TRAIN_FILE:-/path/to/train_file.jsonl}
DRAFTER_PATH=${DRAFTER_PATH:-}
DRAFT_CKPTS_DIR=${DRAFT_CKPTS_DIR:-/path/to/dflare_draft_checkpoints}
PYTHON_BIN=${PYTHON_BIN:-python3}
DEVICE_ENV=${DEVICE_ENV:-CUDA_VISIBLE_DEVICES}
TRAIN_DEVICES=${TRAIN_DEVICES:-0,1,2,3}
TRAIN_GPUS=${TRAIN_GPUS:-4}
SPECO_VLLM_ENDPOINTS=${SPECO_VLLM_ENDPOINTS:-'[http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1]'}
VLLM_AUX_HIDDEN_STATE_LAYER_IDS=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS:-'[2,6,10,14,18,22,26,30,34]'}

DFLARE_BLOCK_SIZE=${DFLARE_BLOCK_SIZE:-16}
DFLARE_NUM_ANCHORS=${DFLARE_NUM_ANCHORS:-512}
DFLARE_NUM_HIDDEN_LAYERS=${DFLARE_NUM_HIDDEN_LAYERS:-7}
DFLARE_NUM_TARGET_LAYERS=${DFLARE_NUM_TARGET_LAYERS:-9}
DFLARE_GAMMA_SCHEDULE=${DFLARE_GAMMA_SCHEDULE:-fixed} # fixed | linear | epoch_step
DFLARE_LOSS_DECAY_GAMMA=${DFLARE_LOSS_DECAY_GAMMA:-7.0}
DFLARE_MAX_WINDOW=${DFLARE_MAX_WINDOW:-0} # 0 keeps all feature rows
DFLARE_ACTIVATION_CHECKPOINTING=${DFLARE_ACTIVATION_CHECKPOINTING:-false}

PRODUCER_MAX_SEQUENCE_LENGTH=${PRODUCER_MAX_SEQUENCE_LENGTH:-8192}
PRODUCER_MAX_FEATURE_LENGTH=${PRODUCER_MAX_FEATURE_LENGTH:-0}
PRODUCER_GENERATION_MAX_TOKENS=${PRODUCER_GENERATION_MAX_TOKENS:-8192}
MAX_STEPS=${MAX_STEPS:-10000}
BATCH_SIZE_PER_GPU=${BATCH_SIZE_PER_GPU:-4}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
SAVE_INTERVAL_STEPS=${SAVE_INTERVAL_STEPS:-2000}
SCHEDULER_MAX_PENDING=${PRODUCER_MAX_PENDING_SAMPLES:-1024}
REFERENCE_OWNED_WINDOWS=${REFERENCE_OWNED_WINDOWS:-false}
CONSUMER_BATCH_WORKERS=${CONSUMER_BATCH_WORKERS:-12}
if [[ "${REFERENCE_OWNED_WINDOWS}" == "true" ]]; then
    CONSUMER_BATCH_WORKERS=0
fi
if [[ -z "${PRODUCER_SHUFFLE:-}" ]]; then
    case "${TRAIN_FILE,,}" in
        *.parquet|*.pq) PRODUCER_SHUFFLE=false ;;
        *) PRODUCER_SHUFFLE=true ;;
    esac
fi

export "${DEVICE_ENV}=${TRAIN_DEVICES}" SPECO_VLLM_ENDPOINTS
source_overrides=()
if [[ "${DATA_SOURCE}" == "online" ]]; then
    "${PYTHON_BIN}" tools/wait_for_vllm_endpoints.py \
        --endpoints "${SPECO_VLLM_ENDPOINTS}" \
        --timeout-seconds "${VLLM_READY_TIMEOUT_SECONDS:-120}"
    source_overrides+=(
        "speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=${VLLM_AUX_HIDDEN_STATE_LAYER_IDS}"
    )
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" -m verl_speco.standalone_tq_training_launcher \
    speco.draft_training.runtime_backend=ray \
    speco.draft_training.standalone=True \
    speco.draft_training.nnodes=1 \
    "speco.draft_training.num_gpus_per_node=${TRAIN_GPUS}" \
    "speco.draft_training.data_source=${DATA_SOURCE}" \
    "speco.draft_training.scheduler.low_watermark_samples=${SCHEDULER_LOW_WATERMARK_SAMPLES:-$((SCHEDULER_MAX_PENDING / 2))}" \
    "speco.draft_training.scheduler.high_watermark_samples=${SCHEDULER_HIGH_WATERMARK_SAMPLES:-${SCHEDULER_MAX_PENDING}}" \
    "data.train_files=${TRAIN_FILE}" \
    "actor_rollout_ref.model.path=${MODEL_PATH}" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLARE \
    "actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH}" \
    "actor_rollout_ref.rollout.drafter.checkpoint_path=${DRAFT_CKPTS_DIR}" \
    actor_rollout_ref.rollout.drafter.training.mode=offline \
    actor_rollout_ref.rollout.drafter.training.strategy=ddp \
    actor_rollout_ref.rollout.drafter.training.use_logits=False \
    actor_rollout_ref.rollout.drafter.training.packing.enable=true \
    "actor_rollout_ref.rollout.drafter.training.reference_owned_windows=${REFERENCE_OWNED_WINDOWS}" \
    "actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_batch_workers=${CONSUMER_BATCH_WORKERS}" \
    "actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_batches=${CONSUMER_PREFETCH_BATCHES:-12}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_block_size=${DFLARE_BLOCK_SIZE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_anchors=${DFLARE_NUM_ANCHORS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_hidden_layers=${DFLARE_NUM_HIDDEN_LAYERS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_num_target_layers=${DFLARE_NUM_TARGET_LAYERS}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_gamma_schedule=${DFLARE_GAMMA_SCHEDULE}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_loss_decay_gamma=${DFLARE_LOSS_DECAY_GAMMA}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_max_window=${DFLARE_MAX_WINDOW}" \
    "actor_rollout_ref.rollout.drafter.training.dflare_activation_checkpointing=${DFLARE_ACTIVATION_CHECKPOINTING}" \
    "actor_rollout_ref.rollout.drafter.training.max_steps=${MAX_STEPS}" \
    "actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${BATCH_SIZE_PER_GPU}" \
    "actor_rollout_ref.rollout.drafter.training.lr=${LEARNING_RATE}" \
    "actor_rollout_ref.rollout.drafter.training.lr_warmup_steps=${LR_WARMUP_STEPS:-100}" \
    "actor_rollout_ref.rollout.drafter.training.lr_scheduler_type=${LR_SCHEDULER_TYPE:-global_cosine}" \
    "actor_rollout_ref.rollout.drafter.training.lr_decay_steps=${LR_DECAY_STEPS:-10000}" \
    "actor_rollout_ref.rollout.drafter.training.min_lr_ratio=${MIN_LR_RATIO:-0.1}" \
    "actor_rollout_ref.rollout.drafter.training.save_interval_steps=${SAVE_INTERVAL_STEPS}" \
    actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=true \
    "speco.standalone_tq_producer.max_pending_samples=${SCHEDULER_MAX_PENDING}" \
    "speco.standalone_tq_producer.max_inflight_requests=${VLLM_MAX_INFLIGHT_REQUESTS:-64}" \
    "speco.standalone_tq_producer.per_endpoint_concurrency=${VLLM_PER_ENDPOINT_CONCURRENCY:-32}" \
    "speco.standalone_tq_producer.max_sequence_length=${PRODUCER_MAX_SEQUENCE_LENGTH}" \
    "speco.standalone_tq_producer.max_feature_length=${PRODUCER_MAX_FEATURE_LENGTH}" \
    "speco.standalone_tq_producer.generation_max_tokens=${PRODUCER_GENERATION_MAX_TOKENS}" \
    "speco.standalone_tq_producer.shuffle=${PRODUCER_SHUFFLE}" \
    "speco.standalone_tq_producer.shuffle_seed=${PRODUCER_SHUFFLE_SEED:-42}" \
    trainer.project_name=verl_dflare_drafter \
    trainer.experiment_name=qwen3_8b_dflare_separate_training \
    'trainer.logger=["console"]' \
    "${source_overrides[@]}" \
    "$@"
