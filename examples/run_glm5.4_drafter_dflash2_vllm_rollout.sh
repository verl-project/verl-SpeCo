#!/usr/bin/env bash
set -euo pipefail

# Online GRPO + DFlash2. Use a trainable GLM Loop checkpoint supported by
# both the actor and vLLM. A serving-only MXFP8 build is insufficient for FSDP.
: "${MODEL_PATH:?Set MODEL_PATH to a local GLM-5.4 actor/verifier directory}"
: "${DRAFTER_PATH:?Set DRAFTER_PATH to the converted Inferact draft directory}"
: "${TRAIN_FILE:?Set TRAIN_FILE to a training parquet}"
: "${TEST_FILE:?Set TEST_FILE to a validation parquet}"
: "${SPECO_CAPTURE_EXPORT_ROOT:?Set a job-specific directory visible to all workers}"
export SPECO_CAPTURE_EXPORT_ROOT
export VLLM_USE_V1=1
export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-1}
mkdir -p -- "$SPECO_CAPTURE_EXPORT_ROOT"

"${PYTHON:-python3}" - "$MODEL_PATH" "$DRAFTER_PATH" <<'PY'
import json
import sys
from pathlib import Path

from verl_speco.producer.target_config import resolve_num_hidden_layers_from_config

target, draft = (json.loads((Path(p) / "config.json").read_bytes()) for p in sys.argv[1:])
text = target.get("text_config") or target
if (text.get("model_type") != "glm_loop_text" or
        resolve_num_hidden_layers_from_config(text) != 106 or
        text.get("hidden_size") != 6144 or text.get("vocab_size") != 154880):
    sys.exit("Expected the GLM-5.4 Loop verifier with 106 executed layers")
cfg = draft.get("dflash_config") or {}
if ("DFlash2DraftModel" not in draft.get("architectures", []) or
        cfg.get("target_layer_ids") != [81, 87, 93, 99, 105] or
        cfg.get("block_size") != 8 or draft.get("sliding_window") != 2048 or
        not draft.get("query_relative_sliding_window")):
    sys.exit("Convert Inferact/GLM-5.4-DFlash2 with verl_speco.convert_speculators_dflash2 first")
PY

# The defaults are starting values for a multi-node run. Size TP and FSDP
# for the target precision and available memory. Pass Hydra overrides last.
exec "${PYTHON:-python3}" -m verl_speco.main --config-name=speco_v1_trainer \
    algorithm.adv_estimator=grpo \
    "data.train_files=$TRAIN_FILE" "data.val_files=$TEST_FILE" \
    data.train_batch_size=32 data.max_prompt_length=1024 data.max_response_length=4096 \
    data.filter_overlong_prompts=True data.truncation=error \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.load_format=auto \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP:-8}" \
    actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    "actor_rollout_ref.rollout.drafter.model_path=$DRAFTER_PATH" \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLASH2 \
    actor_rollout_ref.rollout.drafter.vllm.draft_tensor_parallel_size=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_steps=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_topk=1 \
    actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7 \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_sgl=False \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=False \
    actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_vllm=True \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample=512 \
    actor_rollout_ref.rollout.drafter.training.hidden_state_window_min_rows=64 \
    'actor_rollout_ref.rollout.drafter.training.dflash2_target_layer_ids=[81,87,93,99,105]' \
    actor_rollout_ref.rollout.drafter.training.dflash2_block_size=8 \
    actor_rollout_ref.rollout.drafter.training.dflash2_num_anchors=64 \
    actor_rollout_ref.rollout.drafter.training.dflash_loss_mode=full_vocab \
    actor_rollout_ref.rollout.drafter.training.target_lm_head_row_restricted_sync=False \
    actor_rollout_ref.rollout.drafter.training.collect_interval_steps=1 \
    actor_rollout_ref.rollout.drafter.training.training_interval_steps=1 \
    actor_rollout_ref.rollout.drafter.training.step=1 \
    actor_rollout_ref.rollout.drafter.training.scheduler.execution.strategy=sync \
    trainer.v1.trainer_mode=sync trainer.val_before_train=False \
    trainer.project_name=glm54_dflash2 trainer.experiment_name=glm54_vllm_rollout \
    'trainer.logger=["console"]' \
    "trainer.n_gpus_per_node=${GPUS_PER_NODE:-8}" "trainer.nnodes=${NNODES:-4}" \
    "trainer.default_local_dir=${CKPTS_DIR:-checkpoints/glm54_dflash2}" \
    trainer.total_training_steps=20 trainer.save_freq=10 trainer.test_freq=-1 "$@"
