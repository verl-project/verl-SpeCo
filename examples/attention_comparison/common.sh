#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd "$(dirname "$0")/../.."
phase=${1:?Expected prepare, gqa, mla or mamba2_block}
shift
: "${OUT:?Set OUT to the shared experiment directory (new for prepare)}"
export PYTHONPATH="${VERL_SPECO_UPSTREAM_ROOT:+$VERL_SPECO_UPSTREAM_ROOT:}$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
args=(--out "$OUT" --device "${DEVICE:-cuda:0}")
case "$phase" in
    prepare)
        : "${TARGET:?Set TARGET to the local teacher directory}"
        : "${TRAIN:?Set TRAIN to training JSONL}"
        : "${EVAL:?Set EVAL to held-out JSONL}"
        args+=(--phase prepare --target "$TARGET" --train "$TRAIN" --eval "$EVAL"
            --steps "${STEPS:-100}" --eval-samples "${EVAL_SAMPLES:-20}"
            --anchors "${ANCHORS:-16}" --block-size "${BLOCK_SIZE:-8}"
            --max-length "${MAX_LENGTH:-2048}" --layers "${LAYERS:-2}"
            --seed "${SEED:-17}" --lr "${LR:-0.0001}"
            --mla-preset "${MLA_PRESET:-default}")
        [[ -z "${MLA_Q_LORA_RANK:-}" ]] || args+=(--mla-q-rank "$MLA_Q_LORA_RANK")
        [[ -z "${MLA_KV_LORA_RANK:-}" ]] || args+=(--mla-kv-rank "$MLA_KV_LORA_RANK")
        ;;
    gqa|mla|mamba2_block) args+=(--phase train --kind "$phase") ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac
exec "${PYTHON:-python}" -m tools.compare_dspark_attention "${args[@]}" "$@"
