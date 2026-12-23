#!/usr/bin/env bash
set -euo pipefail
# Two-step V1 sync smoke runs on the GPUs shared by actor, rollout and drafter.
# Keep the original server launch recipe; trailing overrides remain supported.
# The 16-row training window needs 17 response tokens for next-token alignment.
mode=${1:?draft-opd or specopd}; shift
if [[ -n ${CONDA_BIN:-} ]]; then export PATH="$CONDA_BIN:$PATH"; fi
: "${BASE_SCRIPT:?Set BASE_SCRIPT to your base training launch script}"
: "${DRAFTER_MODEL_PATH:?Set DRAFTER_MODEL_PATH to the DSpark block-7 checkpoint}"
[[ -f $BASE_SCRIPT ]] || { echo "Base script not found: $BASE_SCRIPT" >&2; exit 2; }
export SPECO_RAY_NUM_CPUS=16 SPECO_RAY_WORKER_SOFT_LIMIT=4 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export CKPTS_DIR=${CKPTS_DIR:-${SMOKE_OUTPUT_DIR:-./outputs/rar-smoke}/${mode}/checkpoints}
export ROLLOUT_DIR=${ROLLOUT_DIR:-${SMOKE_OUTPUT_DIR:-./outputs/rar-smoke}/${mode}/rollouts}
extra=()
if [[ $mode == draft-opd ]]; then
  extra+=(
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode=opd
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.capture=true
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.opd.loss=e2e_tv
  )
elif [[ $mode == specopd ]]; then
  extra+=(
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode=specopd
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.specopd.objective=tv
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.specopd.anchor_count=32
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.specopd.microbatch_trajectories=1
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.specopd.training_microbatch_trajectories=1
    actor_rollout_ref.rollout.drafter.training.rollout_feedback.specopd.max_collect_samples_per_step=4
  )
else exit 2; fi
bash "$BASE_SCRIPT" \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.rollout.agent.num_workers=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.25 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.v1.separate_async.parameter_sync_step=1 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=naive \
    data.train_batch_size=2 \
    data.max_prompt_length=128 \
    data.max_response_length=32 \
    data.truncation=left \
    data.filter_overlong_prompts_workers=1 \
    actor_rollout_ref.rollout.max_model_len=160 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.enforce_eager=true \
    actor_rollout_ref.rollout.max_num_seqs=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=512 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.fsdp_config.offload_policy=true \
    actor_rollout_ref.actor.use_torch_compile=false \
    actor_rollout_ref.model.use_remove_padding=false \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.model.use_fused_kernels=false \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    "actor_rollout_ref.rollout.drafter.model_path=$DRAFTER_MODEL_PATH" \
    actor_rollout_ref.rollout.drafter.training.dspark_num_hidden_layers=5 \
    actor_rollout_ref.rollout.drafter.training.dspark_num_anchors=4 \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=16 \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_min_rows=8 \
    actor_rollout_ref.rollout.drafter.training.dspark_max_window=32 \
    actor_rollout_ref.rollout.drafter.training.step=1 \
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.drafter.training.train_batches_per_cycle=1 \
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=1 \
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=1 \
    actor_rollout_ref.rollout.drafter.training.max_collect_samples_per_step_per_replica=4 \
    actor_rollout_ref.rollout.drafter.training.max_collect_tokens_per_step_per_replica=1024 \
    actor_rollout_ref.rollout.drafter.training.dspark_per_position_loss_weight=fixed_exp_decay \
    actor_rollout_ref.rollout.drafter.training.packing.enable=false \
    actor_rollout_ref.rollout.drafter.training.use_data_buffer=false \
    actor_rollout_ref.rollout.drafter.training.sample_last_n_steps=1 \
    actor_rollout_ref.rollout.drafter.training.scheduler.execution.strategy=sync \
 trainer.experiment_name=rar_${mode}_smoke trainer.total_training_steps=2 "${extra[@]}" "$@"
