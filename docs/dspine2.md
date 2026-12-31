# Qwen4-35B-A3B DSpine2 b8 rollout and offline training

Last updated: 12/23/2026

[Tencent DSpine](https://github.com/tencent/dspine/) uses the Qwen4 target's
sparse attention KV cache and Gated DeltaNet states. SpeCo configures the
rollout engine and routes actor updates to the target. Keep
`drafter.enable_drafter_training=False` during rollout. The standalone trainer
can fine-tune the full draft or its causal tail on verified traces from a fixed target. Online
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

Choose the same `DSPINE2_MODE` for capture and training. Each record describes
one verified block per request. Both modes freeze the target, its embedding
and LM head. Training starts from the released local draft checkpoint.

| Mode | Trace format | Trainable tensors on the b8 release |
| --- | --- | --- |
| `full` | 2, verifier prefix state and logits | 238, including all five draft layers, four QSP hops and the causal tail |
| `tail` (default) | 1, frozen draft features and pass-1 shortlists | 15, covering the innovation projections and causal tail |

Full capture reads the worker's staged hidden state, five auxiliary taps,
anchor position, selected QSA keys and values (layers 23, 27, 31, 35, 39),
Gated DeltaNet states and three preceding inputs (layers 34, 38) **before**
verification. It then records raw verifier logits before sampling adjustments
and the committed prefix. A tail trace or generic hidden-state dump lacks
these inputs. Recapture to change modes.

The current `drafter-new` export uses the static-gated minimal spine layout.
It has two QSP hops at layers 3 and 4, injects the spine before each MLP, uses
top-16 routing over the 8,192-token core and disables tail self-attention and
LM-head embedding input. The full trainer recomputes the draft from the anchor and frozen prefix.
The read-only GDN layer and the first updating layer independently read
layer 34. Both updating layers apply the seven-step delta rule to private
state. The current minimal spine routes through the core vocabulary and shifts
predicted embeddings by one slot. The legacy replay path still supports four
cluster-routed hops and query steering.
The immutable `bridge.core_ids` tensor is copied unchanged on export. Legacy
checkpoints with dynamic cluster metadata remain supported by the old replay
path, while the current checkpoint loader rejects mixed layouts.

### Training objective and reuse

The [DSpine training PR](https://github.com/verl-project/verl-SpeCo/pull/220)
and [speculators DSpine](https://github.com/vllm-project/speculators/tree/a72eda3825f0be9e865b681cb409f95202e9710b/src/speculators/models/dspine)
inform the full-mode objective. SpeCo's `token_total_variation` provides half
the L1 distance. The trainer uses twice that value and follows the chunked
projection and separate masks in #220. This implementation is independent
of the unmerged branch and uses DSpine2's own QSA/GDN decoder and QSP bridge.

* For each committed token, the current draft scores the full vocabulary.
  The base loss combines 0.1 hard-label CE and 0.9 L1 to the verifier.
* The tail rescores the current draft's top K using the true predecessor.
  The same mixture applies within the shortlist. CE requires label membership.
  L1 requires more than 1e-4 teacher probability mass and uses renormalized
  probabilities. Each term has its own global denominator.
* On sender slots 0 through 5, average cosine distance to the committed
  token's input embedding across the configured QSP hops. The legacy path adds
  gold-cluster CE for its discrete routers. Minimal-spine checkpoints omit
  cluster CE because their top-16 core routing is differentiable. These weights are
  experimental choices. All valid slots are
  equally weighted. This is an offline adaptation of the public inference
  model, with no claim to reproduce Tencent's original training recipe.

### Capture a fixed target

Use a dedicated checkout of [Tencent DSpine](https://github.com/tencent/dspine/)
matching the checkpoint export. The current local reference is `da98bf5`.
Run from the SpeCo repository with both packages installed in the server's
environment. Use local target and draft paths as above. Keep the trace
directory private and choose a fresh path. It contains token IDs, hidden
states and about 1.9 GiB of BF16 target embedding and output weights.
For full capture use TP=1 and an unpacked BF16, FP16, FP32 or E4M3FN KV
cache. Packed FP4 is unsupported. Budget roughly 30 MiB per request per
verification step with 2,048 selected BF16 slots and FP32 logits. Start with
a short run. Full replay also keeps about 3.8 GiB of frozen FP32 vocabulary
weights per rank, in addition to the model, gradients and AdamW states.

```bash
export DSPINE_ROOT=/path/to/DSpine
export TRACE_DIR=/data/private/dspine2-run-1
export DSPINE2_MODE=full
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
The tail-only mode uses CE on captured shortlists. Both modes teacher-force
the anchor and previous committed tokens. The first rejected slot's target
bonus is a label when it falls within the seven proposal positions. An eighth
bonus after seven accepted tokens is discarded. Coverage is the fraction
of eligible slots with a matching candidate. Top-1 accuracy is conditional
on coverage. These metrics do not measure speculative acceptance.

```bash
export CKPTS_DIR=/checkpoints/dspine2-run-1
export DSPINE2_MODE=full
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

### CUDA kernel parity

`tests/integration/test_dspine2_cuda_kernel_parity.py` calls Tencent's Triton
implementations directly and compares the fused entry, slot assembly and QSA
QKV/RoPE kernels with an FP32 reference. The checks run on CUDA only. Point
`DSPINE2_TENCENT_ROOT` at the DSpine checkout when it is outside the default
local path.

```bash
DSPINE2_TENCENT_ROOT=/path/to/DSpine python -m pytest -q \
    tests/integration/test_dspine2_cuda_kernel_parity.py
```

The current Windows development host has no CUDA runtime, so these checks are
expected to be skipped there. A CUDA CI job should run this suite before
claiming accelerator parity for the complete five-layer replay.

The new-weight contract test checks the 181 tensor names and shapes, verifies
the per-layer QSA/GDN/static-gate layout and rejects a mixed legacy/minimal
configuration. Set `DSPINE2_LOAD_REAL_CHECKPOINT=1` to additionally construct
the full model and perform a strict `load_state_dict` against the local
`drafter-new/model.safetensors`.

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
The separate full-backbone test needs about 7 GiB of free CPU memory.
It uses the released draft, synthetic three-slot prefixes, synthetic
vocabulary rows, a 2,048-class loss probe and a single SGD update. Tiny
fixtures exercise full-vocabulary AdamW, checkpoint resume and reload.

```bash
DSPINE2_REFERENCE_ROOT=/path/to/reference python -m pytest -q \
    tests/integration/test_dspine2_runtime.py tests/unit/test_dspine2_training.py
DSPINE2_BACKBONE_ROOT=/path/to/reference OMP_NUM_THREADS=2 python -m pytest -q \
    tests/unit/test_dspine2_backbone.py
```
