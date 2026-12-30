#!/usr/bin/env bash
# Experimental. Requires matching vLLM and vLLM-Ascend DSpine2 development builds.
set -euo pipefail

export VLLM_USE_V2_MODEL_RUNNER=1
python3 -c 'from vllm_ascend.worker.v2.spec_decode.dspine2.speculator import AscendDSpine2Speculator'

# Reuse the fixed-draft GRPO settings. Hydra applies the last override for each key.
script_dir=$(cd "$(dirname "$0")" && pwd)
exec bash "$script_dir/run_qwen4-35b-a3b_drafter_dspine2_sglang.sh" \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.enforce_eager=True \
    trainer.device=npu \
    trainer.experiment_name=qwen4_dspine2_vllm_ascend "$@"
