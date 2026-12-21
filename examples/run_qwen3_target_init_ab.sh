#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Two independent runs must use the same data and seed for an A/B comparison.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
variant=${TARGET_INIT_VARIANT:-random}
case "${variant}" in
    random) enabled=false ;;
    inherited) enabled=true ;;
    *) echo "TARGET_INIT_VARIANT must be random or inherited" >&2; exit 2 ;;
esac
export EXP_NAME=${EXP_NAME:-qwen3_dspark_target_init_${variant}}
export TARGET_INIT_ENABLED=${TARGET_INIT_ENABLED:-${enabled}}
# Translate optional environment variables into overrides for the original script.
bash "${script_dir}/run_qwen3-8b_drafter_dspark_separate_training.sh" \
    actor_rollout_ref.rollout.drafter.model_path=null \
    actor_rollout_ref.rollout.drafter.training.dspark_draft_attn=gqa \
    "actor_rollout_ref.rollout.drafter.training.target_init.enabled=${TARGET_INIT_ENABLED}" \
    "actor_rollout_ref.rollout.drafter.training.target_init.modules=${TARGET_INIT_MODULES:-[attention]}" \
    "actor_rollout_ref.rollout.drafter.training.target_init.layer_map=${TARGET_INIT_LAYER_MAP:-top}" \
    "$@"
