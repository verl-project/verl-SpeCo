# Qwen4-35B-A3B rollout with a fixed DSpine2 b8 draft

Last updated: 12/22/2026

[Tencent DSpine](https://github.com/tencent/dspine/) uses the Qwen4 target's
sparse attention KV cache and Gated DeltaNet states. SpeCo configures the
rollout engine and routes actor updates to the target. Keep
`drafter.enable_drafter_training=False`. This integration does not train or
publish the draft, or refresh packed vocabulary weights after actor updates.

Set `drafter.speculative_algorithm=DSPINE2` and
`drafter.rollout.spec_verify_tokens=8` on both engines. The block contains
one anchor and seven proposals.

| Engine | Native configuration | Verification so far |
| --- | --- | --- |
| SGLang on CUDA | `DSPINE2`, 8 verification slots, `extra_buffer` | Tencent config parser and SpeCo launch arguments |
| Experimental vLLM-Ascend | `dspine2`, 7 proposals, MRV2, eager execution, greedy draft | SpeCo configuration tests against the development interface |

Neither path has been tested end to end on accelerators. Use a complete
Qwen4-35B-A3B checkpoint supported by both the verl actor and the rollout
engine. The examples enable remote model code, so use trusted checkpoints.

## SGLang

Install [SpeCo and verl](usage.md#installation) and the Tencent plugin on each
rollout node. The reference `sglang-dspine` 0.3.0 checkout pins SGLang 1.0.0,
PyTorch 2.14.1 and flashinfer-python 0.7.4.

```bash
uv pip install -e /path/to/DSpine
export MODEL_PATH=/models/Qwen4-35B-A3B
export DRAFTER_PATH=/models/Qwen4-35B-A3B-DSpine2-b8
export TRAIN_FILE=/data/train.parquet TEST_FILE=/data/test.parquet
bash examples/dspine2/run_qwen4-35b-a3b_drafter_dspine2_sglang.sh
```

The default run uses one GRPO step on eight devices with tensor parallelism
of two. Set `DEVICES` and `TP` to change these values. The plugin requires
PP=1 and supports TP of 1, 2, 4, 8 or 16. Look for
`Qwen4DSpine2DraftModel`, `block_size=8` and `proposals=7` in the launch log.
Run with `trainer.total_training_steps=2` to check generation and acceptance
after an actor update.

## Experimental vLLM-Ascend

Use a separate Ascend environment with matching development builds of vLLM
and vLLM-Ascend that implement DSpine2. The launcher checks that the Ascend
speculator imports before starting Ray. The development implementation
expects BF16 target vocabulary weights and BF16 or INT8 C8 QSA caches.
Use the same four path variables as above.

```bash
bash examples/dspine2/run_qwen4-35b-a3b_drafter_dspine2_vllm_npu.sh
```

## CPU reference check

The optional test executes the trusted Tencent configuration reader from
`$DSPINE2_REFERENCE_ROOT/DSpine/sglang_dspine/qwen4/config.py`. Place the
[model card's draft](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8)
and target configurations under `drafter/config.json` and `target/config.json`
in that same root. It checks layer types, vocabulary size and both engines'
token counts without loading weights.

```bash
DSPINE2_REFERENCE_ROOT=/path/to/reference python -m pytest -q tests/integration/test_dspine2_runtime.py
```
