#!/usr/bin/env bash
# Train the full draft or causal tail from Tencent DSpine2 verification traces.
set -euo pipefail

: "${DRAFTER_PATH:?Set DRAFTER_PATH to the original, local DSpine2-b8 checkpoint}"
: "${TRACE_DIR:?Set TRACE_DIR to the completed trace directory}"
: "${CKPTS_DIR:?Set CKPTS_DIR to the output directory}"

python3 -m verl_speco.draft_train_launcher \
    speco.draft_training.nproc_per_node="${DEVICES:-1}" \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPINE2 \
    "actor_rollout_ref.rollout.drafter.model_path=$DRAFTER_PATH" \
    "actor_rollout_ref.rollout.drafter.checkpoint_path=$CKPTS_DIR" \
    actor_rollout_ref.rollout.drafter.training.feature_store.type=dspine2_trace \
    "actor_rollout_ref.rollout.drafter.training.feature_store.path=$TRACE_DIR" \
    actor_rollout_ref.rollout.drafter.training.strategy=ddp \
    actor_rollout_ref.rollout.drafter.training.dspine2_mode="${DSPINE2_MODE:-tail}" \
    actor_rollout_ref.rollout.drafter.training.max_steps="${MAX_STEPS:-10}" \
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu="${BATCH_SIZE:-2}" \
    actor_rollout_ref.rollout.drafter.training.dspine2_chunk_rows="${CHUNK_ROWS:-2}" \
    "$@"
