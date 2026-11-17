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

# =============================================================================
# DeepSeek-V4.1-Flash DSpark standalone (offline) draft training on Ascend NPU
# =============================================================================
# DeepSeek-V4.1 reuses the DSV4_DSPARK algorithm but selects the ``v41`` variant,
# which differs from DeepSeek-V4 in:
#   - delayed mHC dataflow + no learned hc_head (last-FFN pre-mix collapse);
#   - a narrower draft MoE (128 experts / top-3 vs. the 384/6 target);
#   - no +1 aux layer-ID offset (dspark_target_layer_ids are read as inputs);
#   - hidden_size 5120, q_lora_rank 1280, moe_inter_dim 2304, rms_norm_eps 1e-20.
#
# Requires:
#   - Ascend 910 (A3), a recent CANN/torch_npu stack
#   - the DeepSeek-V4.1-Flash checkpoint (it embeds the ``mtp.*`` DSpark drafter)
#     at MODEL_PATH (bf16 or FP8/W8A8)
#   - a feature store at FEATURE_STORE_PATH (dflash_aux_plus_last layout)
#
# Usage:
#   bash examples/run_dsv41-flash_drafter_dspark_separate_training.sh
#
# For checkpoint loading (finetune the released drafter), keep INIT_ON_META=false
# and RANDOM_INIT=false. The variant is auto-detected from the checkpoint config,
# but ``dsv4_dspark_variant=v41`` is set explicitly so the aux layer-ID semantics
# are correct even before the checkpoint is read.
# =============================================================================

MODEL_PATH=${MODEL_PATH:-/home/model/DeepSeek-V4.1-Flash}
FEATURE_STORE_PATH=${FEATURE_STORE_PATH:-/tmp/dsv41_gsm8k_real_hs}
MAX_STEPS=${MAX_STEPS:-9}
NUM_ANCHORS=${NUM_ANCHORS:-4}
BATCH_SIZE=${BATCH_SIZE:-1}
INIT_ON_META=${INIT_ON_META:-false}
RANDOM_INIT=${RANDOM_INIT:-false}
ENABLE_EP=${ENABLE_EP:-true}
EP_NO_FSDP=${EP_NO_FSDP:-false}

export HCCL_BUFFSIZE=128 OMP_PROC_BIND=false OMP_NUM_THREADS=4
export DSPARK_MOE_BALANCE=1 DSPARK_MOE_BALANCE_RATE=1e-3
export DSPARK_RECOMPUTE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29726
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800

python -m verl_speco.draft_train_launcher \
    speco.draft_training.nproc_per_node=${NPROC:-8} speco.draft_training.standalone=true \
    actor_rollout_ref.rollout.drafter.enable=True \
    actor_rollout_ref.rollout.drafter.enable_drafter_training=True \
    actor_rollout_ref.rollout.drafter.speculative_algorithm=DSV4_DSPARK \
    actor_rollout_ref.rollout.drafter.model_path=${MODEL_PATH} \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.rollout.drafter.training.feature_store.path=${FEATURE_STORE_PATH} \
    actor_rollout_ref.rollout.drafter.training.feature_store.shuffle=True \
    actor_rollout_ref.rollout.drafter.training.feature_store.repeat=True \
    actor_rollout_ref.rollout.drafter.training.max_steps=${MAX_STEPS} \
    actor_rollout_ref.rollout.drafter.training.save_final_checkpoint=False \
    actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=${BATCH_SIZE} \
    actor_rollout_ref.rollout.drafter.training.init_on_meta=${INIT_ON_META} \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_random_init=${RANDOM_INIT} \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_variant=v41 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_hidden_size=5120 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_num_target_layers=3 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_num_hidden_layers=3 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_block_size=5 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_mask_token_id=128799 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_target_layer_ids=[37,38,39] \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_num_anchors=${NUM_ANCHORS} \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_loss_mode=full_vocab \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_loss_decay_gamma=4 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_ce_loss_alpha=0.1 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_tv_loss_alpha=1.8 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_l1_loss_alpha=0.0 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_l1_chunk_size=64 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_markov_rank=256 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_max_window=256 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_n_routed_experts=128 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_n_activated_experts=3 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_moe_inter_dim=2304 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_hc_mult=4 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_hc_sinkhorn_iters=20 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_num_heads=64 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_head_dim=512 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_rope_head_dim=64 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_q_lora_rank=1280 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_o_lora_rank=1024 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_o_groups=8 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_backbone_n_shared_experts=1 \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_enable_ep=${ENABLE_EP} \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_ep_no_fsdp=${EP_NO_FSDP} \
    actor_rollout_ref.rollout.drafter.training.dsv4_dspark_debug_log=False \
    actor_rollout_ref.rollout.drafter.training.lr=2e-4 \
    actor_rollout_ref.rollout.drafter.training.lr_scheduler_type=cosine \
    actor_rollout_ref.rollout.drafter.training.min_lr_ratio=0.0 \
    actor_rollout_ref.rollout.drafter.training.step=${MAX_STEPS} \
    actor_rollout_ref.actor.strategy=fsdp2 $@
