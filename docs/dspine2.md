# Qwen4-35B-A3B DSpine2 b8 rollout and offline tail training

Last updated: 12/22/2026

[Tencent DSpine](https://github.com/tencent/dspine/) uses the Qwen4 target's
sparse attention KV cache and Gated DeltaNet states. SpeCo configures the
rollout engine and routes actor updates to the target. Keep
`drafter.enable_drafter_training=False` during rollout. The standalone trainer
can fine-tune the causal tail on verified traces from a fixed target. Online
draft training, hot publication and refreshing the draft's packed vocabulary
after actor updates are outside this integration.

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
Check that the actor environment can resolve `qwen4_moe`. Transformers 5.24.1
failed to resolve the local target config in our CPU environment. The offline
trainer reads local JSON directly and does not instantiate the target.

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

## Experimental offline training

The input is a verified DSpine2 block. It carries the frozen draft states,
predicted embeddings, recurrent spine, anchor, per-slot candidate IDs and
the target's committed prefix. A generic Qwen4 hidden-state dump lacks
these inputs. The target uses `hc_mix` taps at 20, 24, 28, 32, 34, 36 and 38,
with QSA sources at 23, 27, 31, 35 and 39 (zero-based).

### Capture a fixed target

Use a dedicated checkout of [Tencent DSpine 0.3.0](https://github.com/tencent/dspine/tree/63d70e56a381c0e11c648a1a57746f9bbdb273a7).
Run from the SpeCo repository with both packages installed in the server's
environment. Use local target and draft paths as above. Keep the trace
directory private and choose a fresh path. It contains token IDs, hidden
states and about 1.9 GiB of BF16 target embedding and output weights.

```bash
export DSPINE_ROOT=/path/to/DSpine
export TRACE_DIR=/data/private/dspine2-run-1
git -C "$DSPINE_ROOT" apply --check "$PWD/tools/dspine2_sglang_capture.patch"
git -C "$DSPINE_ROOT" apply "$PWD/tools/dspine2_sglang_capture.patch"
uv pip install -e "$DSPINE_ROOT"
SPECO_DSPINE2_TRACE="$TRACE_DIR" SGLANG_DSPINE2_SAMPLING_GRAPH=0 \
sglang serve --model-path "$MODEL_PATH" --tp-size 1 \
    --speculative-algorithm DSPINE2 --speculative-num-draft-tokens 8 \
    --speculative-draft-model-path "$DRAFTER_PATH" \
    --mamba-radix-cache-strategy extra_buffer \
    --cuda-graph-backend-decode disabled --trust-remote-code
```

Send representative requests from another terminal. For example, to
exercise greedy verification on the default port, run

```bash
curl -sS http://localhost:30000/generate -H 'Content-Type: application/json' \
    -d '{"text":"Explain how a solar eclipse occurs.","sampling_params":{"temperature":0,"max_new_tokens":128}}'
```

Stop the server before training. Confirm that `trace.json`, `vocab.safetensors`
and `block-*.safetensors` exist. Capture synchronously copies tensors to CPU
on each verification step. Leave the environment variable unset for normal
serving. The patch was applied and compiled on a source copy. CUDA capture
and end-to-end replay still need validation on hardware.

### Train, resume and reload

Keep `DRAFTER_PATH` pointed at the original checkpoint throughout training.
The trainer updates four bridge tensors and eleven tail tensors in FP32.
It teacher-forces the anchor and previous committed tokens, scoring each
valid slot against its actual pass-1 shortlist. Cross-entropy includes the
first rejected slot's target bonus if present in the shortlist. An eighth
bonus after seven accepted tokens is discarded. Coverage is the fraction
of eligible slots with a matching candidate. Top-1 accuracy is conditional
on coverage. These metrics do not measure speculative acceptance.

```bash
export CKPTS_DIR=/checkpoints/dspine2-run-1
script=examples/dspine2/run_qwen4-35b-a3b_drafter_dspine2_separate_training.sh
DEVICES=1 BATCH_SIZE=2 CHUNK_ROWS=2 MAX_STEPS=10 bash "$script"
DEVICES=1 BATCH_SIZE=2 CHUNK_ROWS=2 MAX_STEPS=20 bash "$script" \
    "actor_rollout_ref.rollout.drafter.training.dspine2_resume_from=$CKPTS_DIR/draft_step_10"
```

Use DDP with constant AdamW. Each rank reads the same immutable traces.
Candidate weight gathers are recomputed in backward for at most `CHUNK_ROWS`
positions at a time. Resume restores FP32 parameters, AdamW state and the
sample cursor from `resume.pt`. Keep the data, world size, batch size and
optimizer settings fixed. `MAX_STEPS` is the total number of updates.
Use `$CKPTS_DIR/draft_step_20` as the new draft path for a fresh rollout.
The serving file retains all frozen tensors and casts the trained tensors
back to their original dtype. Small updates can round away in BF16.
FP32 replay is an experimental training objective. Numerical parity with
the quantized kernels and changes in acceptance or throughput are unmeasured.

## CPU reference check

The optional test executes the trusted Tencent configuration reader from
`$DSPINE2_REFERENCE_ROOT/DSpine/sglang_dspine/qwen4/config.py`. Place the
[model card's draft](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8)
and target configurations under `drafter/config.json` and `target/config.json`
in that same root. It checks layer types, vocabulary size and both engines'
token counts without loading weights. When `drafter/model.safetensors` is
present, the optional training test runs a CPU update on the real draft
using synthetic features and vocabulary rows, then exports and reloads it.
Allow about 1.8 GB of temporary disk space for this test.

```bash
DSPINE2_REFERENCE_ROOT=/path/to/reference python -m pytest -q \
    tests/integration/test_dspine2_runtime.py tests/unit/test_dspine2_training.py
```
