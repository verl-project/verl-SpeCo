#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Reuse the standalone Producer/Consumer launcher for DFlash or DSpark.
# MODEL_PATH, TRAIN_FILE, DRAFT_CKPTS_DIR and the feature service / saved_hidden
# settings are the same as run_qwen3-8b_drafter_dspark_separate_training.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
algorithm=${DRAFT_ALGORITHM:-dspark}
case "$algorithm" in
    dflash|dspark) ;;
    *) echo 'DRAFT_ALGORITHM must be dflash or dspark' >&2; exit 2 ;;
esac
attention=${DRAFT_ATTN:-gqa}
# Leave preset unset for target inheritance; explicit mla defaults internally.
preset=${MLA_PRESET:-null}
q_rank=${MLA_Q_LORA_RANK:-null}
kv_rank=${MLA_KV_LORA_RANK:-null}
training=actor_rollout_ref.rollout.drafter.training
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh \
    "actor_rollout_ref.rollout.drafter.speculative_algorithm=${algorithm^^}" \
    "$training.${algorithm}_draft_attn=$attention" \
    "$training.${algorithm}_mla_preset=$preset" \
    "$training.${algorithm}_mla_q_lora_rank=$q_rank" \
    "$training.${algorithm}_mla_kv_lora_rank=$kv_rank" \
    "$training.${algorithm}_num_hidden_layers=${DRAFT_LAYERS:-1}" \
    "$training.${algorithm}_num_target_layers=${CONTEXT_LAYERS:-5}" \
    "$training.${algorithm}_block_size=${BLOCK_SIZE:-8}" \
    "$training.${algorithm}_num_anchors=${NUM_ANCHORS:-32}" \
    "$@"
