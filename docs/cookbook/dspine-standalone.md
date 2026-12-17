# Train a Qwen3-8B DSpine drafter on four Ascend 910Bs

Last updated: 2026-12-17

Use a frozen Qwen3-8B to capture features on one NPU, release that device, then train the drafter with four DDP ranks. The integration workflow saves after one optimizer update, resumes for one more update and exports BF16 serving weights. The final deployment check loads that export in a new process. The two updates exercise the training pipeline. Use a fully trained checkpoint for quality or throughput comparisons. [RFC #175](https://github.com/verl-project/verl-SpeCo/issues/175)

## Set up

Run the commands from the SpeCo repository root. Set the following absolute paths in **both** terminals. Use a fresh work directory for each independent run and a filesystem visible to all four ranks.

```bash
export ENTRY="$PWD/examples/run_qwen3-8b_drafter_dspine_separate_training.sh"
export TARGET=/models/Qwen3-8B
export DRAFT=/models/Qwen3-8B-DSpine-b16
export DATA=/data/train.tokens.jsonl
export WORK=/data/dspine-standalone-01
export FEATURES="$WORK/features" HIDDEN_DIR="$WORK/transfer" RUN="$WORK/training"
export MAX_LEN=1024 SEED=42 PORT=8000
mkdir -p "$WORK"
```

Use a training environment with SpeCo, verl, Transformers, Safetensors and a working PyTorch/torch-npu/HCCL stack. The capture process needs vLLM-Ascend with `extract_hidden_states` and `ExampleHiddenStatesConnector`. The replay client uses the OpenAI Python SDK. The four-card 910B reference deployment used verl 0.8.0, PyTorch/torch-npu 2.10.0, and vLLM / vLLM-Ascend source revisions `dc68bd8c` / `8214d19f`. Its DSpine **generation** support came from a separate runtime adapter. Training, capture and serving can use different environments with access to the same files.

Use the frozen target's tokenizer to prepare JSONL rows with equal-length `input_ids` and `loss_mask`. Give prompt tokens mask 0 and assistant response tokens mask 1. The capture window starts at the front of each row in this example. Include at least 32 rows with a pair of consecutive supervised tokens inside that window.

## Capture and check features

In terminal A, start the target on one allocated device.

```bash
CAPTURE_DEVICES=0 bash "$ENTRY" capture-server
```

In terminal B, wait until the health request succeeds, then replay the sequences.

```bash
curl --fail --silent --show-error "http://127.0.0.1:$PORT/v1/models"
LIMIT=32 EXTRACT_BATCH=2 bash "$ENTRY" extract
wc -l "$FEATURES/manifest.jsonl"
```

Expect 32 records for the input above. For a full dataset, run capture and extraction with a fresh feature directory and `LIMIT=0`, and set the same `MAX_LEN` in both terminals. Size the persistent store first. Six BF16 vectors of width 4,096 use about 48 KiB per retained token before file overhead. `HIDDEN_DIR` holds the connector's temporary tensors. `FEATURES` holds the complete training store, including token IDs and supervision masks. Keep this directory through resume. A retry of extraction needs a fresh `FEATURES` path.

For the released b16 configuration the extractor captures five intermediate layers in draft-config order. Decoder layer `i` is capture output `i + 1`. It also takes the target's last residual and applies the target final norm once. The training objective uses the saved feature at token position `t` to supervise the token at `t + 1`. The input masks use the original token positions.

In terminal A, stop the server with Ctrl+C to release NPU 0. When using a new target, capture configuration or runtime, use the following optional check in terminal B. It reloads the frozen target and compares the first two saved records with its intermediate residuals and final normalized states.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. python examples/dspine/check_features.py \
  --target "$TARGET" --draft "$DRAFT" --features "$FEATURES" \
  --data "$DATA" --device npu:0 --samples 2
```

Expect `FEATURE_CHECK_OK samples=2` on the last line. For every checked layer, the minimum per-token cosine similarity must be at least 0.99 and the maximum relative L2 error at most 0.10. A mismatch reports the failing layer and exits with an error.

## Train, save, and resume

The example below starts from the released draft. To initialize from scratch instead, run the following optional commands **before the first training step**. `scratch` uses the draft architecture and initializes the frozen token codebook from the target LM head on CPU. The new directory becomes the training input.

```bash
export INIT_DIR="$WORK/scratch-init"
bash "$ENTRY" scratch
export DRAFT="$INIT_DIR"
```

Run the following in terminal B. Each optimizer step uses one sequence per rank, four in total. Use the same feature store, target, device order, seed, batch size and schedule on restart.

```bash
export TRAIN_DEVICES=0,1,2,3 BATCH_PER_RANK=1 ANCHORS=2
export SCHEDULE_STEPS=100 SAVE_EVERY=1
STEPS=1 bash "$ENTRY" train
DRAFT="$RUN/offline/draft_step_1" STEPS=2 bash "$ENTRY" train
```

`STEPS` is the **total** number of optimizer updates. The second command should restore step 1 and finish at step 2. Each complete training checkpoint contains draft weights, optimizer state and the standalone data cursor. The target supplies the embeddings and output head. Keep the original checkpoint directory for each resume.

A DSpine checkpoint whose recipe records the older per-sequence alignment loss will fail the training-plan check. To initialize another run from its weights, export the draft into a separate directory and use it as `DRAFT` with a fresh `RUN`. The released b16 checkpoint can be used directly for initialization.

After capture and the optional feature check exit, DDP reads the saved store and uses devices 0–3. To measure peak memory with two sequences per rank, use a fresh output directory and a store with eight or more rows. Give each rank two different sequence lengths in its first batch.

```bash
RUN="$WORK/ragged-b2" BATCH_PER_RANK=2 STEPS=1 VERL_DRAFTER_MEMORY_DIAGNOSTICS=1 \
  bash "$ENTRY" train
```

Record `peak_allocated_bytes` from the `stage=standalone_update` log on each rank after the first optimizer step.

For a longer run, choose `SCHEDULE_STEPS`, `LR`, `ANCHORS`, `MAX_LEN` and `BATCH_PER_RANK` before starting. `SCHEDULE_STEPS` controls teacher-code replacement and must match on resume. Configure the learning-rate schedule separately. File training accepts the override `actor_rollout_ref.rollout.drafter.training.gradient_accumulation_steps=2` to group two loader batches per optimizer update. The alignment term uses a single detached CE across all ranks and microbatches in the update. Refinement uses each microbatch's own coverage and teacher-mass denominators. The structured `dspine/loss` metric reports the full objective per input sequence.

If the attention mask exceeds device memory, set `dspine_anchor_chunk` to split the sampled anchors into smaller groups. The default (`0`) processes all sampled anchors together. This example samples up to 512 anchors and processes at most 8 at a time.

```bash
RUN="$WORK/chunked" ANCHORS=512 bash "$ENTRY" train \
  actor_rollout_ref.rollout.drafter.training.dspine_anchor_chunk=8
```

Use the same chunk size when resuming. After an interrupted checkpoint write, set `DRAFT` to the highest complete step in the run and keep `RUN` and `FEATURES` unchanged.

## Export and cold-load on Ascend

Export to a new directory in the training environment.

```bash
export EXPORT_DIR="$WORK/export-bf16"
DRAFT="$RUN/offline/draft_step_2" bash "$ENTRY" export
```

The serving directory contains the Qwen3 DSpine configuration and drafter-owned tensors in the runtime layout, including the codebook and integer format markers. Use this export with the **same target** in a fresh serving process.

### Upstream serving check

The production 910B reference used a separately installed MRV1 adapter. Use the serving environment below to test the exported checkpoint with upstream MRV2. [vLLM-Ascend #21738](https://github.com/vllm-project/vllm-ascend/pull/21738) reports A3/A5 tests with Qwen3.8-27B. For the Qwen3-8B / 910B check, the candidate pair is vLLM `65ada0c4` (includes [#67094](https://github.com/vllm-project/vllm/pull/67094)) and vLLM-Ascend `cd7f0bef`. Record the revisions actually tested. This serving check can use a separate installation from feature capture and training.

For this Qwen3-8B recipe, start with the original export. The exporter records `code_bridge_second_pass` for the upstream all-layer causal layout using the checkpoint's draft depth and exact-sender candidate width. Older exports can omit this metadata. A fresh export from the same training checkpoint with this revision is the preferred way to test them. SpeCo training recipes using a subset of the feature layers remain outside this upstream serving layout. If the metadata check below fails, verify the producing recipe and weight layout first. For a separately validated compatibility directory, set `SERVE_DRAFT` to its absolute path and repeat the check. Preserve the source export and record both config hashes, any changed fields and the weight hashes so the PR identifies what actually loaded. [Upstream configuration check](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/worker/gpu/spec_decode/dspine/speculator.py#L41-L81)

Start the upstream server in a fresh shell without the deployment-specific MRV1 launcher. For a b16 checkpoint, configure 15 speculative tokens (one anchor and up to 15 proposals per block). The following commands exercise cold loading; use a longer context and response budget for benchmarking.

```bash
: "${TARGET:?set the frozen Qwen3-8B model directory}" "${EXPORT_DIR:?set the absolute serving export directory}"
unset VLLM_USE_V2_MODEL_RUNNER
export ASCEND_RT_VISIBLE_DEVICES=0
SERVE_DRAFT=${SERVE_DRAFT:-$EXPORT_DIR}
SPEC=$(python - "$SERVE_DRAFT" <<'PY'
import json
import sys
from pathlib import Path

directory = Path(sys.argv[1]).resolve()
cfg = json.loads((directory / "config.json").read_text())
draft = cfg.get("dflash_config", {})
depth = cfg.get("num_hidden_layers")
refine = draft.get("selected_prefix_last_write_refine", {})
topk = refine.get("head_topk")
if (cfg.get("architectures") != ["DSpineDraftModel"] or cfg.get("block_size") != 16
        or not isinstance(depth, int) or depth < 1 or refine.get("kind") != "exact_sender"
        or not isinstance(topk, int) or not 2 <= topk <= 64 or topk & (topk - 1)):
    sys.exit(f"{directory}: expected a b16 DSpine export with exact-sender refinement")
expected = {"mode": "serial_table", "first_exact": depth - 1, "head_topk": topk}
actual = cfg.get("code_bridge_second_pass")
if not isinstance(actual, dict) or any(actual.get(k) != v for k, v in expected.items()):
    sys.exit(f"{directory}: code_bridge_second_pass={actual!r}; expected {expected!r}. "
             "Set SERVE_DRAFT to a verified MRV2-compatible export.")
print(json.dumps({"method": "dflash", "model": str(directory), "num_speculative_tokens": 15,
                  "draft_sample_method": "greedy", "enable_adaptive_verification": False}))
PY
) && \
vllm serve "$TARGET" --served-model-name target --host 127.0.0.1 --port 8001 \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 512 --max-num-seqs 1 \
  --per-request-spec-decode-metrics summary --speculative-config "$SPEC"
```

From a second terminal, check a generation after the server is ready.

```bash
curl --fail --silent --show-error http://127.0.0.1:8001/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"target","prompt":"Explain why the Moon has phases.","temperature":0,"max_tokens":64}'
```

For a comparison, start a fresh target-only server with the same arguments, omitting `--speculative-config "$SPEC"`. Use identical prompts, sampling settings, warm-up and concurrency. Record the resolved draft architecture and serving revisions. If the engine logs the selected class, retain the `AscendDSpineSpeculator` line. Otherwise document the architecture, pinned MRV2 dispatch mapping and observed spec-decode counters, and identify dispatch as inferred. Preserve the per-request summaries and collect deltas in verification rounds, proposed draft tokens and accepted draft tokens across measured requests. Report **mean acceptance length** as `1 + accepted / rounds`, **draft acceptance rate** as `accepted / proposed`, and **output throughput** as generated tokens divided by elapsed generation time. For a greedy parity check, compare token IDs per prompt and report the first differing position if present.
