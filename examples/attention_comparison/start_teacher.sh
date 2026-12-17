#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/../.."
source examples/attention_comparison/mooncake_env.sh
if ! grep -q '_vllm_kv_transfer_config' tools/run_qwen3-8b_drafter_hidden_state_vllm.sh; then
    echo 'Teacher launcher lacks Mooncake support; sync tools/run_qwen3-8b_drafter_hidden_state_vllm.sh together with these wrappers' >&2
    exit 2
fi
export DEVICE_ENV=CUDA_VISIBLE_DEVICES
export VLLM_DEVICES=${VLLM_DEVICES:-0}
export VLLM_TP=${VLLM_TP:-1}
exec bash tools/run_qwen3-8b_drafter_hidden_state_vllm.sh "$@"
