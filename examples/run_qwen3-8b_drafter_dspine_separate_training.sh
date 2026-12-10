#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
python_bin=${PYTHON:-python}
stage=${1:-help}
if [[ "$stage" == help ]]; then
  echo "Stages: capture-server | extract | scratch | train | export | test"
  exit
fi
shift
if [[ "$stage" == test ]]; then
  cd "$root"
  exec "$python_bin" -m pytest -q tests/unit/test_dspine*.py tests/unit/test_target_feature_replay.py tests/integration/test_drafter_backend_factory_contract.py tests/integration/test_dspine_standalone.py "$@"
fi
if [[ "$stage" == export ]]; then
  : "${DRAFT:?set DRAFT to a complete DSpine checkpoint}" "${EXPORT_DIR:?set EXPORT_DIR to a new directory}"
  exec "$python_bin" -m verl_speco.models.dspine export "$DRAFT" "$EXPORT_DIR" "$@"
fi
: "${TARGET:?set TARGET to the local Qwen3 target directory}"
: "${DRAFT:?set DRAFT to the local DSpine config or checkpoint directory}"
[[ -f "$TARGET/config.json" && -f "$DRAFT/config.json" ]] || { echo 'Missing target/draft config.json' >&2; exit 2; }
d=actor_rollout_ref.rollout.drafter
t=$d.training
r=$t.target_feature_replay
common=("actor_rollout_ref.model.path=$TARGET" "$d.model_path=$DRAFT" "$d.speculative_algorithm=DSPINE")
case "$stage" in
  capture-server)
    export MODEL_PATH="$TARGET" VLLM_DEVICES=${CAPTURE_DEVICES:-0} VLLM_BASE_PORT=${PORT:-8000}
    export HIDDEN_STATES_DIR="${HIDDEN_DIR:?set shared absolute HIDDEN_DIR}"
    max_len=${MAX_LEN:-1024}
    [[ $max_len =~ ^[1-9][0-9]*$ ]] || { echo 'MAX_LEN must be a positive integer' >&2; exit 2; }
    # The replay client requests one output token after each teacher-forced prefix.
    engine_args=(--max-model-len "$((max_len + 1))" --no-enable-prefix-caching)
    if [[ ${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES} == ASCEND_RT_VISIBLE_DEVICES ]]; then
      export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-0}
      export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-1}
      export VLLM_GPU_MEMORY_UTILIZATION=${VLLM_GPU_MEMORY_UTILIZATION:-0.65}
      engine_args+=(--block-size 128 --dtype bfloat16 --enforce-eager)
    fi
    layers=$("$python_bin" -m verl_speco.models.dspine capture-layers "$TARGET" "$DRAFT")
    export VLLM_HIDDEN_STATE_LAYER_IDS="$layers"
    echo "vLLM capture outputs $layers"
    exec bash "$root/tools/run_qwen3-8b_drafter_hidden_state_vllm.sh" "${engine_args[@]}" "$@"
    ;;
  extract)
    : "${DATA:?set DATA to token JSONL}" "${FEATURES:?set FEATURES to a fresh output path}" "${HIDDEN_DIR:?set shared absolute HIDDEN_DIR}"
    # The shared writer appends. A fresh directory prevents duplicates on retry.
    mkdir -p "$(dirname "$FEATURES")"
    mkdir "$FEATURES"
    touch "$FEATURES/.extract-in-progress"
    "$python_bin" -m verl_speco.vllm_hidden_states_generate "${common[@]}" \
      "$t.feature_store.type=vllm_safetensors" "$t.feature_store.path=$FEATURES" \
      "$t.feature_store.tokenizer_path=$TARGET" "$t.feature_store.window_mode=front" "$t.feature_store.max_seq_len=${MAX_LEN:-1024}" \
      "$r.offline_generation.input_type=jsonl_token_replay" "$r.offline_generation.input_path=$DATA" \
      "$r.offline_generation.max_samples=${LIMIT:-32}" "$r.offline_generation.batch_size=${EXTRACT_BATCH:-2}" \
      "$r.hidden_states_store.file_root=$HIDDEN_DIR" "$r.vllm_endpoint=http://127.0.0.1:${PORT:-8000}/v1" "$@"
    rm "$FEATURES/.extract-in-progress"
    ;;
  scratch)
    : "${INIT_DIR:?set INIT_DIR to a separate initialization directory}"
    exec "$python_bin" -m verl_speco.models.dspine.scratch "$TARGET" "$DRAFT" "$INIT_DIR" --seed "${SEED:-42}" "$@"
    ;;
  train)
    : "${FEATURES:?set FEATURES}" "${RUN:?set RUN to a training output directory}"
    [[ ! -e "$FEATURES/.extract-in-progress" ]] || { echo 'Feature extraction has not completed' >&2; exit 2; }
    [[ -s "$FEATURES/manifest.jsonl" ]] || { echo 'Empty or missing feature manifest' >&2; exit 2; }
    "$python_bin" -m verl_speco.models.dspine check-resume "$RUN/offline" "$DRAFT"
    devices=${TRAIN_DEVICES:-0,1,2,3}
    export "${DEVICE_ENV:-ASCEND_RT_VISIBLE_DEVICES}=$devices"
    IFS=, read -ra ranks <<< "$devices"
    exec "$python_bin" -m verl_speco.draft_train_launcher "${common[@]}" \
      "speco.draft_training.nproc_per_node=${#ranks[@]}" "speco.draft_training.master_addr=127.0.0.1" \
      "speco.draft_training.master_port=${MASTER_PORT:-29500}" "$d.checkpoint_path=$RUN/offline" \
      "$t.strategy=ddp" "$t.ddp_find_unused_parameters=true" "$t.feature_store.type=${STORE_TYPE:-vllm_safetensors}" \
      "$t.feature_store.path=$FEATURES" "$t.feature_store.on_error=raise" "$t.feature_store.strict_token_alignment=strict" \
      "$t.max_steps=${STEPS:-4}" "$t.save_interval_steps=${SAVE_EVERY:-4}" "$t.dspine_schedule_steps=${SCHEDULE_STEPS:-100}" \
      "$t.seed=${SEED:-42}" "$t.deterministic_step_rng=true" "$t.batch_size_per_gpu=${BATCH_PER_RANK:-1}" "$t.dflash_num_anchors=${ANCHORS:-2}" \
      "$t.dflash_max_window=${MAX_LEN:-1024}" "$t.lr=${LR:-1e-5}" 'trainer.logger=["console"]' "$@"
    ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
