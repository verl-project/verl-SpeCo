#!/usr/bin/env bash
# Fixed Qwen4-35B-A3B DSpine2-b8 draft. See docs/dspine2.md.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the complete Qwen4 target}"
: "${DRAFTER_PATH:?Set DRAFTER_PATH to the DSpine2-b8 checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the training parquet}"
: "${TEST_FILE:?Set TEST_FILE to the validation parquet}"

python3 -m verl_speco.main \
    algorithm.adv_estimator=grpo \
    "data.train_files=$TRAIN_FILE" \
    "data.val_files=$TEST_FILE" \
    data.train_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=sglang \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.load_format=auto \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP:-2}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=False \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPINE2 \
    "actor_rollout_ref.rollout.drafter.model_path=$DRAFTER_PATH" \
    actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=8 \
    actor_rollout_ref.rollout.drafter.rollout.spec_steps=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_topk=1 \
    trainer.device=cuda \
    trainer.n_gpus_per_node="${DEVICES:-8}" \
    trainer.nnodes=1 \
    trainer.project_name=speco_dspine2 \
    trainer.experiment_name=qwen4_dspine2_sglang \
    trainer.logger='["console"]' \
    trainer.val_before_train=False \
    trainer.total_training_steps=1 "$@"
