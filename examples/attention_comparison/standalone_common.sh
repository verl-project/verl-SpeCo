#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Default online standalone training; only architecture/output differ.
set -euo pipefail
cd "$(dirname "$0")/../.."
kind=${1:?Expected gqa, mla or mamba2_block}
shift
case "$kind" in gqa|mla|mamba2_block) ;; *) exit 2 ;; esac
: "${MODEL_PATH:?Set MODEL_PATH}"
: "${TRAIN_FILE:?Set TRAIN_FILE to online JSONL/Parquet input}"
: "${EXPERIMENT_ROOT:?Set EXPERIMENT_ROOT}"
if [[ -n "${DATA_SOURCE:-}" && "$DATA_SOURCE" != online ]]; then
    echo 'This experiment uses the default online standalone flow' >&2; exit 2
fi
export DATA_SOURCE=online
source examples/attention_comparison/mooncake_env.sh
export DEVICE_ENV=CUDA_VISIBLE_DEVICES
export TRAIN_DEVICES=${TRAIN_DEVICES:-1,2}
IFS=',' read -r -a devices <<< "$TRAIN_DEVICES"
export TRAIN_GPUS=${TRAIN_GPUS:-${#devices[@]}}
[[ "$TRAIN_GPUS" == "${#devices[@]}" ]] || { echo 'TRAIN_GPUS must match TRAIN_DEVICES' >&2; exit 2; }
export DRAFT_CKPTS_DIR="$EXPERIMENT_ROOT/$kind"
export EXP_NAME="${EXPERIMENT_NAME:-attention_comparison}_${kind}"
# Baseline retains the original null/default GQA selection and all defaults.
export DSPARK_DRAFT_ATTN=null
export DSPARK_MLA_PRESET=null
export DSPARK_MLA_Q_LORA_RANK=null
export DSPARK_MLA_KV_LORA_RANK=null
extra=()
if [[ "$kind" == mla ]]; then
    export DSPARK_DRAFT_ATTN=mla
    export DSPARK_MLA_PRESET=${MLA_PRESET:-default}
    export DSPARK_MLA_Q_LORA_RANK=${MLA_Q_LORA_RANK:-null}
    export DSPARK_MLA_KV_LORA_RANK=${MLA_KV_LORA_RANK:-null}
elif [[ "$kind" == mamba2_block ]]; then
    export DSPARK_DRAFT_ATTN=mamba2_block
    echo 'Mamba currently requires packing=false; baseline/MLA keep original packing=true. This is a comparison limitation.' >&2
    extra+=(actor_rollout_ref.rollout.drafter.training.packing.enable=false)
fi
exec bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh "$@" "${extra[@]}"
