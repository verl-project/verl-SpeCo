#!/usr/bin/env bash
# Serve Qwen3.6 hidden states for the long-context DSpark example.
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the target model directory}"
: "${HIDDEN_TMP_DIR:?Set HIDDEN_TMP_DIR to a directory accessible to the trainer}"
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-4,5,6,7}
mkdir -p "${HIDDEN_TMP_DIR}"

kv_transfer_config=$(python3 -c 'import json, sys; print(json.dumps({"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": sys.argv[1], "use_synchronization_lock": True}}))' "${HIDDEN_TMP_DIR}")

python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_PATH}" \
    --served-model-name Qwen3.6-35B-A3B \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 4 \
    --max-model-len 81920 \
    --max-num-batched-tokens 81920 \
    --max-num-seqs 1 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code \
    --no-enable-chunked-prefill \
    --speculative-config '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":[2,10,20,30,37,40]}}}' \
    --kv-transfer-config "${kv_transfer_config}"
