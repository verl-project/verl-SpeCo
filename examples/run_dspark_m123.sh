#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TARGET:?Set TARGET to a local Qwen3 or dense Qwen3.5 directory}"
: "${TRAIN:?Set TRAIN to the training JSONL path}"
: "${EVAL:?Set EVAL to the held-out JSONL path}"
if [[ -n "${VERL_SPECO_UPSTREAM_ROOT:-}" ]]; then
    export PYTHONPATH="${VERL_SPECO_UPSTREAM_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec "${PYTHON:-python}" -m tools.compare_dspark_attention \
    --target "$TARGET" --train "$TRAIN" --eval "$EVAL" \
    --device "${DEVICE:-cuda:0}" --out "${OUT:-runs/dspark-$(date +%Y%m%d-%H%M%S)}" \
    --steps "${STEPS:-2}" --eval-samples "${EVAL_SAMPLES:-2}" \
    --block-size "${BLOCK_SIZE:-8}" --layers "${LAYERS:-2}" \
    --anchors "${ANCHORS:-4}" --max-length "${MAX_LENGTH:-2048}" \
    --seed "${SEED:-17}" --lr "${LR:-0.0001}"
