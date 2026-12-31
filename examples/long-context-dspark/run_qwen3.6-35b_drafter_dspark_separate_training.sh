#!/usr/bin/env bash
# Long-context Qwen3.6-35B-A3B DSpark training with an external vLLM service.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../.." && pwd)

: "${MODEL_PATH:?Set MODEL_PATH to the target model directory}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the online training JSONL or Parquet file}"
: "${DRAFT_CKPTS_DIR:?Set DRAFT_CKPTS_DIR to the checkpoint directory}"
: "${SPECO_VLLM_ENDPOINTS:?Set SPECO_VLLM_ENDPOINTS to the running vLLM endpoint list}"

export DATA_SOURCE=online
export TRAIN_DEVICES=${TRAIN_DEVICES:-0,1,2,3}
export TRAIN_GPUS=4
export MAX_STEPS=100
export BATCH_SIZE_PER_GPU=2
export SAVE_FINAL_CHECKPOINT=false
export LEARNING_RATE=3e-4
export LR_WARMUP_STEPS=0
export VLLM_AUX_HIDDEN_STATE_LAYER_IDS='[2,10,20,30,37]'
export PRODUCER_MAX_SEQUENCE_LENGTH=81920
export TRAIN_LOGGERS='["console"]'

bash "${repo_root}/examples/run_qwen3-8b_drafter_dspark_separate_training.sh" \
    speco.standalone_tq_producer.vllm_model=Qwen3.6-35B-A3B \
    actor_rollout_ref.rollout.drafter.training.dspark_mask_token_id=248077 \
    actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_batch_workers=4 \
    actor_rollout_ref.rollout.drafter.training.transfer_queue.consumer_prefetch_batches=4 \
    actor_rollout_ref.rollout.drafter.training.strategy=fsdp2 \
    actor_rollout_ref.rollout.drafter.training.fsdp_shard_size=4 \
    "$@"
