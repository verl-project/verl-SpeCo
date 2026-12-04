#!/usr/bin/env bash
set -euo pipefail

# Single-node V1 sync rollout, with one TP=1 replica per GPU.
# Set MODEL_PATH, DRAFTER_PATH, TRAIN_FILE and TEST_FILE before launching.
# Ray workers and the trainer must see the same export directory.
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=1
export SPECO_CAPTURE_PACK_CHUNKS=1
export SPECO_CAPTURE_FORWARD_AUDIT=0
export SPECO_CAPTURE_VERIFY_TRANSPORT=0
export SPECO_REFERENCE_PREFETCH_CAPACITY=${SPECO_REFERENCE_PREFETCH_CAPACITY:-8}
export SPECO_REFERENCE_PREFETCH_MAX_BYTES=${SPECO_REFERENCE_PREFETCH_MAX_BYTES:-268435456}
export SPECO_REFERENCE_MAX_BYTES=${SPECO_REFERENCE_MAX_BYTES:-1073741824}
# Disk budget for completed fallback chunks retained until consumer acknowledgement.
export SPECO_REFERENCE_CHUNK_MAX_BYTES=${SPECO_REFERENCE_CHUNK_MAX_BYTES:-268435456}

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3-8B target model}"
: "${DRAFTER_PATH:?Set DRAFTER_PATH to its matching DSpark block-7 drafter}"
: "${TRAIN_FILE:?Set TRAIN_FILE to the prompt-length-filtered training parquet}"
: "${TEST_FILE:?Set TEST_FILE to the validation parquet}"
CKPTS_DIR=${CKPTS_DIR:-checkpoints/qwen3_8b_dspark_rollout_reference}
if [[ -z ${SPECO_CAPTURE_EXPORT_ROOT:-} ]]; then
    SPECO_CAPTURE_EXPORT_ROOT=$(mktemp -d /tmp/speco-rollout-reference.XXXXXXXX)
fi
export SPECO_CAPTURE_EXPORT_ROOT
mkdir -p -- "$SPECO_CAPTURE_EXPORT_ROOT"
echo "Reference capture directory: $SPECO_CAPTURE_EXPORT_ROOT"

project_name='verl_grpo_example_dspark_drafter'
exp_name='qwen3_8b_dspark_drafter_vllm_rollout_reference'

gen_tp=1
train_sp=1
ray_num_cpus=${SPECO_RAY_NUM_CPUS:-64}
ray_worker_soft_limit=${SPECO_RAY_WORKER_SOFT_LIMIT:-8}

PYTHONUNBUFFERED=1 python3 -m verl_speco.main --config-name=speco_v1_trainer \
    algorithm.adv_estimator=grpo \
    "ray_kwargs.ray_init.num_cpus=${ray_num_cpus}" \
    +ray_kwargs.ray_init._system_config.prestart_worker_first_driver=false \
    +ray_kwargs.ray_init._system_config.num_workers_soft_limit=${ray_worker_soft_limit} \
    "data.train_files=${TRAIN_FILE}" \
    "data.val_files=${TEST_FILE}" \
    data.train_batch_size=32 \
    data.max_prompt_length=512 \
    data.max_response_length=8192 \
    data.filter_overlong_prompts=False \
    data.filter_overlong_prompts_workers=256 \
    data.truncation='error' \
    actor_rollout_ref.rollout.temperature=0.6 \
    "actor_rollout_ref.model.path=${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.calculate_entropy=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}" \
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size=${train_sp}" \
    "actor_rollout_ref.ref.ulysses_sequence_parallel_size=${train_sp}" \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.max_num_batched_tokens=12288 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    "actor_rollout_ref.rollout.drafter.model_path=${DRAFTER_PATH}" \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_sgl=False \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=False \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_vllm=True \
    actor_rollout_ref.rollout.drafter.training.vllm_capture_reference=True \
    actor_rollout_ref.rollout.drafter.training.vllm_capture_pending_policy=defer \
    actor_rollout_ref.rollout.drafter.training.max_collect_samples_per_step_per_replica=32 \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=512 \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_min_rows=512 \
    actor_rollout_ref.rollout.drafter.training.dspark_block_size=7 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=64 \
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=512 \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_mode=restricted_ce \
    actor_rollout_ref.rollout.drafter.training.dspark_loss_decay_gamma=7 \
    actor_rollout_ref.rollout.drafter.training.dspark_hard_sample_ratio=0.3 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_target_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_rank=256 \
    actor_rollout_ref.rollout.drafter.training.dspark_markov_head_type=vanilla \
    actor_rollout_ref.rollout.drafter.training.target_lm_head_row_restricted_sync=False \
    actor_rollout_ref.rollout.drafter.training.dspark_ce_loss_alpha=0.1 \
    actor_rollout_ref.rollout.drafter.training.dspark_l1_loss_alpha=0.9 \
    actor_rollout_ref.rollout.drafter.training.dspark_confidence_loss_alpha=0.0 \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log=True \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log_first_n=2 \
    actor_rollout_ref.rollout.drafter.training.dspark_debug_log_interval=100 \
    actor_rollout_ref.rollout.drafter.rollout.spec_steps=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_topk=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7 \
    actor_rollout_ref.rollout.drafter.training.step=20 \
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=2 \
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=2 \
    actor_rollout_ref.rollout.drafter.training.publish_async=True \
    actor_rollout_ref.rollout.drafter.training.publish_dtype=bf16 \
    actor_rollout_ref.rollout.drafter.training.draft_update_weights_bucket_megabytes=512 \
    actor_rollout_ref.rollout.drafter.training.draft_update_pause_generation=True \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_before=False \
    actor_rollout_ref.rollout.drafter.training.draft_update_flush_after=True \
    actor_rollout_ref.rollout.load_format="auto" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    algorithm.use_kl_in_reward=False \
    trainer.val_before_train=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    "trainer.project_name=${project_name}" \
    "trainer.experiment_name=${exp_name}" \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    "trainer.default_local_dir=${CKPTS_DIR}" \
    trainer.total_training_steps=20 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=6 "$@"
