# Train a Qwen3-8B DSpine drafter on four Ascend 910Bs

Last updated: 2026-12-28

Use a frozen Qwen3-8B to capture features on one NPU, release that device, then train the drafter with four DDP ranks. The integration workflow saves after one optimizer update, resumes for one more update and exports BF16 serving weights. An optional serving check loads that export in a new process. The two updates exercise the training pipeline. Use a fully trained checkpoint for quality or throughput comparisons. [RFC #175](https://github.com/verl-project/verl-SpeCo/issues/175)

## Checkpoint attention layout

The Qwen3-8B example below uses full attention. For a causal DSpine checkpoint
with sliding attention at every layer, the trainer reads `use_sliding_window`,
`sliding_window` and `layer_types` from the draft configuration. Do not set
the DFlash training override. Mixed attention layers are unsupported.

For example, [Qwen3.8-27B-DSpine-b16](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16/blob/main/config.json)
uses five sliding layers with a window of 8,192 positions. A query at position
8,200 sees positions 9 through 8,200, including itself. The next query drops
position 9. Padding and other draft blocks stay hidden. The window limits
visibility, not the size of the dense attention mask.

Use features and embeddings from the matching target. Check the serving
runtime's support for the exported layout separately. The four-device
instructions below are specific to Qwen3-8B.

## Set up

Run the commands from the SpeCo repository root. Set the following absolute paths in **both** terminals. Use a fresh work directory for each independent run and a filesystem visible to all four ranks.

```bash
export ENTRY="$PWD/examples/run_qwen3-8b_drafter_dspine_separate_training.sh"
export TARGET=/models/Qwen3-8B
export DRAFT=/models/Qwen3-8B-DSpine-b16
export DATA=/data/train.tokens.jsonl
export WORK=/data/dspine-standalone-01
export FEATURES="$WORK/features" HIDDEN_DIR="$WORK/transfer" RUN="$WORK/training"
export SEED=42 PORT=8000
export MAX_LEN=1024 LIMIT=32       # Two-step smoke test
# export MAX_LEN=3072 LIMIT=224    # Four-card example with seven distinct batches
mkdir -p "$WORK"
```

Use a training environment with SpeCo, verl, Transformers, Safetensors and a working PyTorch/torch-npu/HCCL stack. The capture process needs vLLM-Ascend with `extract_hidden_states` and `ExampleHiddenStatesConnector`. The replay client uses the OpenAI Python SDK. The four-card 910B reference environment used verl 0.8.0, PyTorch/torch-npu 2.10.0, and vLLM / vLLM-Ascend source revisions `dc68bd8c` / `8214d19f` with a local adapter for DSpine generation. Training, capture and serving can use different environments with access to the same files.

Use the frozen target's tokenizer to prepare JSONL rows with equal-length `input_ids` and `loss_mask`. Give prompt tokens mask 0 and assistant response tokens mask 1. The capture window starts at the front of each row in this example. For the two-step smoke test, use 32 rows that each contain at least two consecutive supervised tokens inside that window. For the [larger training example](#four-card-training-example), uncomment the last export in both terminals **before capture** and use a fresh work directory. Prepare 224 usable rows for seven updates with 32 distinct sequences per update. Each row needs at least one supervised pair. Sampling all 512 anchors from a row requires at least 512 eligible adjacent pairs in its window.

### Target identity and relocation

Use the **same immutable checkpoint** for the vLLM server and the extractor. The extractor hashes the local config, tensor-to-shard mapping and weight bytes. It cannot verify the weights loaded by a remote server.

At training startup and resume, rank 0 computes the default digest and broadcasts it. Other ranks reuse it only when they can verify the same host, files, timestamps and shard mapping. Otherwise they hash their local files. All ranks must agree on the resulting training recipe.

- **Default.** A copy on a new mount works without overrides, including on resume. Hugging Face snapshot symlinks are resolved. Changing weights in place invalidates the features even when the path and config stay the same.
- **Optional full-cache verification.** Set `target_model_cache_content_identity=true` and a stable `target_model_logical_id` under `actor_rollout_ref.rollout.drafter.training` on both extraction and training. This mode hashes every file in the target directory on each rank and requires symlinks to be expanded. Keep the same mode and logical ID on resume.
- **Older features without a digest.** Recapture them to verify the weights or move the target. Only for trusted data with the original resolved path and matching config hash, training accepts `actor_rollout_ref.rollout.drafter.training.dspine_allow_legacy_features=true` with a warning. This cannot detect earlier in-place weight changes. An explicit digest mismatch always fails.

## Capture and check features

In terminal A, start the target on one allocated device.

```bash
CAPTURE_DEVICES=0 bash "$ENTRY" capture-server
```

In terminal B, wait until the health request succeeds, then replay the sequences.

```bash
curl --fail --silent --show-error "http://127.0.0.1:$PORT/v1/models" &&
  EXTRACT_BATCH=2 bash "$ENTRY" extract &&
  wc -l "$FEATURES/manifest.jsonl"
```

Check the manifest count against `LIMIT` and the number of usable input rows. For a full dataset, run capture and extraction with a fresh feature directory and `LIMIT=0`, and set the same `MAX_LEN` in both terminals. Size the persistent store first. Six BF16 vectors of width 4,096 use about 48 KiB per retained token before file overhead. `HIDDEN_DIR` holds the connector's temporary tensors. `FEATURES` holds the complete training store, including token IDs and supervision masks. Keep this directory through resume. A retry of extraction needs a fresh `FEATURES` path.

For the released b16 configuration the extractor captures five intermediate layers in draft-config order. Decoder layer `i` is capture output `i + 1`. It also takes the target's last residual and applies the target final norm once. The training objective uses the saved feature at token position `t` to supervise the token at `t + 1`. The input masks use the original token positions.

In terminal A, stop the server with Ctrl+C to release NPU 0. When using a new target, capture configuration or runtime, use the following optional check in terminal B. It reloads the frozen target and compares the first two saved records with its intermediate residuals and final normalized states.

```bash
ASCEND_RT_VISIBLE_DEVICES=0 PYTHONPATH=. python examples/dspine/check_features.py \
  --target "$TARGET" --draft "$DRAFT" --features "$FEATURES" \
  --data "$DATA" --device npu:0 --samples 2
```

Expect `FEATURE_CHECK_OK samples=2` on the last line. For every checked layer, the minimum per-token cosine similarity must be at least 0.99 and the maximum relative L2 error at most 0.10. A mismatch reports the failing layer and exits with an error.

## Train, save, and resume

DSpine requires complete offline feature records. This example uses `feature_store.type=vllm_safetensors` with target identity hashes and normalized final hidden states. Streaming `tq`, `ray_reference` and the raw `data_source=saved_hidden` workflow are unsupported.

DSpine training uses FlexAttention on CUDA and dense SDPA on CPU and NPU. The EAGLE3 and PEAGLE attention settings do not select a DSpine backend. Use a causal checkpoint with full attention, `int32` or `int64` token IDs and the default label-based full-vocabulary objective.

The example below starts from the released draft. To initialize from scratch instead, run the following optional commands **before the first training step**. `scratch` uses the draft architecture and initializes the frozen token codebook from the target LM head on CPU. The new directory becomes the training input.

```bash
export INIT_DIR="$WORK/scratch-init"
bash "$ENTRY" scratch && export DRAFT="$INIT_DIR"
```

Multi-rank DSpine requires `strategy=ddp`, which this launcher selects. The number of anchor groups can differ between ranks. Layer-sharded FSDP2 may require matching parameter gathers during forward and backward recomputation, so the trainer rejects multi-rank sharded strategies at startup.

For the two-step smoke test, run the following in terminal B. Each optimizer step uses one sequence per rank, four in total. Use the same feature store, target, device order, seed, batch size and schedule on restart.

```bash
export TRAIN_DEVICES=0,1,2,3 BATCH_PER_RANK=1 ANCHORS=2
export SCHEDULE_STEPS=100 SAVE_EVERY=1
unset CHECKPOINT
STEPS=1 bash "$ENTRY" train &&
  DRAFT="$RUN/offline/draft_step_1" STEPS=2 bash "$ENTRY" train &&
  export CHECKPOINT="$RUN/offline/draft_step_2"
```

`STEPS` is the **total** number of optimizer updates. The second command should restore step 1 and finish at step 2. Each complete training checkpoint contains draft weights, optimizer state and the standalone data cursor. The target supplies the embeddings and output head. Keep the original checkpoint directory for each resume.

Keep `standalone_resume.json` with the checkpoint. If the optimizer resumes but the file-store sidecar or cursor is missing, the loader warns and restarts at batch zero. This can repeat data. If any rank reports a restore error, a file-loader configuration mismatch or `read_errors_exact=false`, all ranks reject the resume.

A DSpine checkpoint whose recipe records the older per-sequence alignment loss will fail the training-plan check. To initialize another run from its weights, export the draft into a separate directory and use it as `DRAFT` with a fresh `RUN`. The released b16 checkpoint can be used directly for initialization.

After an interrupted checkpoint write, set `DRAFT` to the highest complete step in the run and keep `RUN` and `FEATURES` unchanged.

### Check two- or four-rank resume

The test creates a small Qwen3 target, drafter and features locally. Use a fresh output directory for each run. The Gloo option runs on CPU even when torch-npu is installed.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python tests/integration/test_dspine_dual_resume.py \
  --backend hccl --out "$WORK/dual-hccl"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python tests/integration/test_dspine_dual_resume.py \
  --backend hccl --world-size 4 --out "$WORK/quad-hccl"
# CPU alternative (run instead of the HCCL command)
# python tests/integration/test_dspine_dual_resume.py --backend gloo --out "$WORK/dual-gloo"
```

Even ranks sample 128 anchors and odd ranks sample 64, with a group size of 64. Each accumulates two single-sequence microbatches per optimizer update. The test compares two continuous updates against one update followed by a fresh process resuming for the second update. Look for `DUAL_OK` and `dual.json` or `QUAD_OK` and `quad.json`. It checks the losses, optimizer step, data cursor and exact equality of the reloaded BF16 exports.

### Training metrics and memory

The launcher sets `dspine_schedule_steps` from `SCHEDULE_STEPS` (default 100). The YAML default `null` uses `max_steps` for teacher replacement, independently of LR decay. Set a positive horizon explicitly for unbounded training. Resume checks the effective horizon, so keep it fixed when extending `max_steps`. Older recipes that recorded a null horizon fail this check. Start a fresh run from exported weights in that case.

Set `LR`, `ANCHORS`, `MAX_LEN` and `BATCH_PER_RANK` before training. The position decay `dflash_loss_decay_gamma` must be positive and finite. For file training, `actor_rollout_ref.rollout.drafter.training.gradient_accumulation_steps=2` groups two loader batches per optimizer update.

The three metrics below are weighted contributions per input sequence. Their sum is `dspine/loss` up to rounding.

| Metric | Contribution |
| --- | --- |
| `dspine/base_loss` | Full-vocabulary prediction, 0.1 × cross-entropy plus 0.9 × L1 |
| `dspine/alignment_loss` | Layer-wise feature alignment scaled by one detached cross-entropy across all ranks and microbatches in the update |
| `dspine/refinement_loss` | Last-write candidate rescoring with each microbatch's own coverage and teacher-mass denominators |

The launcher defaults to one sequence per rank, a 1,024-token window and at most two anchors. The shared defaults in `speco_base.yaml` are four sequences per rank, a 512-token window and at most 512 anchors. The number of eligible anchors depends on adjacent supervised tokens.

`ANCHORS` limits how many anchors are sampled per sequence. `actor_rollout_ref.rollout.drafter.training.dspine_anchor_chunk` limits how many of those anchors share one attention pass. Keep the same setting when resuming.

| Setting | Effect |
| --- | --- |
| `null` (default) | On NPU, cap each group at 32 if the configured anchor limit exceeds 32. Otherwise process all anchors together. Other devices use one group. |
| `0` | Explicitly disable chunking. |
| Positive integer | Override the group size, including values above 32. Multiple groups use activation recomputation in backward. |

### Four-card training example

Use a fresh run directory and features captured with `MAX_LEN=3072`. Stop the capture server before training.

This example uses four DDP ranks with eight sequences each, for a global batch of 32 with one microbatch per update. It sets the NPU group size explicitly to match the automatic setting at 512 anchors.

```bash
unset CHECKPOINT
TRAIN_DEVICES=0,1,2,3 RUN="$WORK/training-bs8" \
  MAX_LEN=3072 BATCH_PER_RANK=8 ANCHORS=512 STEPS=7 SAVE_EVERY=7 \
  VERL_DRAFTER_MEMORY_DIAGNOSTICS=1 bash "$ENTRY" train \
  actor_rollout_ref.rollout.drafter.training.dspine_anchor_chunk=32 &&
  export CHECKPOINT="$WORK/training-bs8/offline/draft_step_7"
```

**Memory reference.** A separate BF16 benchmark on four Ascend 910B3 devices used a frozen Qwen3-8B target and fixed-width synthetic inputs. With a 3,072-token window, block size 16, eight sequences per rank and 512 anchors per sequence, automatic grouping used 32 anchors per pass.

| Peak PyTorch memory per NPU | Maximum across ranks |
| --- | ---: |
| Allocated | 44.175 GiB |
| Reserved (includes allocated memory) | 51.857 GiB |

The run used two warm-up updates and five timed updates. The benchmark recorded `torch.npu.max_memory_allocated()` and `torch.npu.max_memory_reserved()` on each rank, including initialization and warm-up. On your own data, compare `peak_allocated_bytes` at `stage=standalone_update` across ranks and several updates. The training log reports current reserved memory in `reserved_bytes`. The reserved peak in the table comes from the separate benchmark.

**Choosing a group size.** With 512 anchors, groups of 32 require 16 attention passes, compared with 64 passes for groups of 8. One dense boolean attention mask uses `B × Q × (L + Q)` bytes, where `B` is the per-rank batch size, `L` is the padded context length and `Q` is the block size times the anchors in the current group. For the example above, a single mask uses 14 MiB at 32 anchors per group, 32 MiB at 64, or 704 MiB with chunking disabled.

Larger groups can improve throughput at the cost of a larger mask. The loss still needs outputs from all groups. Activations, attention workspaces and optimizer state also contribute to peak memory. If memory is tight, reduce `BATCH_PER_RANK` or `ANCHORS` and check several complete updates before scaling up.

## Export and cold-load on Ascend

In the training shell, export the completed checkpoint to a new directory. The smoke test sets `CHECKPOINT` to `$RUN/offline/draft_step_2` on success. The four-card example sets it to `$WORK/training-bs8/offline/draft_step_7`. If you start a new shell, set `ENTRY`, `WORK` and the absolute `CHECKPOINT` path first.

```bash
export EXPORT_DIR="$WORK/export-bf16"
DRAFT="${CHECKPOINT:?set CHECKPOINT to a completed training checkpoint}" bash "$ENTRY" export
```

The serving directory contains the Qwen3 DSpine configuration and drafter-owned tensors in the runtime layout, including the codebook and integer format markers. Use this export with the **same target** in a fresh serving process.

### Optional serving check on Ascend

Once the export is complete, you can optionally test generation. Use a serving environment with DSpine support in both [vLLM](https://github.com/vllm-project/vllm/pull/67094) and [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/pull/21738). The commands below target the upstream Model Runner V2 path. Verify the exported Qwen3-8B checkpoint on your 910B setup before benchmarking.

Start with the original export. The upstream loader expects the all-layer causal layout and `code_bridge_second_pass` metadata. If an older export lacks that field, re-export from the training checkpoint. Recipes that use a subset of the feature layers require separate validation. To test a separately validated conversion, set `SERVE_DRAFT` to its absolute path, keep the original export and record any changes to the configuration and weights. [Upstream configuration check](https://github.com/vllm-project/vllm/blob/65ada0c40e18d1100deee9c3deb351326a309e82/vllm/v1/worker/gpu/spec_decode/dspine/speculator.py#L41-L81)

Start the server in a fresh shell with `TARGET` and `EXPORT_DIR` set. For a b16 checkpoint, configure 15 speculative tokens (one anchor and up to 15 proposals per block). The short request checks cold loading. Use a longer context and response budget for benchmarking.

```bash
: "${TARGET:?set the frozen Qwen3-8B model directory}" "${EXPORT_DIR:?set the absolute serving export directory}"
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
if (cfg.get("is_causal") is False or not draft.get("draft_block_causal")
        or draft.get("selected_prefix_feature_layers") != list(range(1, depth + 1))
        or not draft.get("selected_prefix_feature_writes")
        or draft.get("selected_prefix_feature_write_mode") != "independent"
        or draft.get("selected_prefix_terminal") is not False
        or draft.get("selected_prefix_feature_next_token_rows", False)
        or draft.get("selected_prefix_feature_reliability") is not None):
    sys.exit(f"{directory}: expected independent causal writes at every draft layer")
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

From a second terminal, run a single request after the server is ready. Use the same request for the optional target-only comparison.

```bash
curl --fail --silent --show-error http://127.0.0.1:8001/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"target","prompt":"Explain why the Moon has phases.","temperature":0,"max_tokens":64,"n":1,"return_token_ids":true}'
```

### Optional comparison with target-only decoding

For a DSpine smoke test, keep both flags in the command above. To measure the speedup, run the same workload twice on the same hardware.

1. **DSpine.** Keep `--speculative-config "$SPEC"` to load the draft and `--per-request-spec-decode-metrics summary` to collect acceptance metrics. Save the results, then stop the server.
2. **Target-only baseline.** Restart Qwen3-8B without either flag. The per-request speculative metrics option requires speculative decoding. For the same short request as above, run the following command in the serving shell.

```bash
vllm serve "$TARGET" --served-model-name target --host 127.0.0.1 --port 8001 \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 512 --max-num-seqs 1
```

Keep prompts, sampling, context and output limits, warm-up and concurrency identical. Exclude warm-up requests. For each run, divide the total number of generated tokens by the elapsed generation time. Divide DSpine throughput by target-only throughput to get the throughput speedup. For a greedy comparison, compare `choices[0].token_ids` for each prompt and report the first mismatch, if any.

For the DSpine run only, record the draft architecture and serving revisions. If the engine logs `AscendDSpineSpeculator`, save that line. Otherwise, use the architecture, the serving revision’s Model Runner V2 dispatch mapping and the speculative decoding counters to identify the implementation, and label that identification as inferred.

For DSpine, send one prompt per request with `n=1`. Sum the values in `metrics.speculative_decoding` across measured responses. Use `num_spec_steps` for rounds, `num_draft_tokens` for proposed tokens and `num_accepted_draft_tokens` for accepted tokens. If you use cumulative server counters instead, take their deltas over the measurement interval. Compute **mean acceptance length** as `1 + accepted / rounds` and **draft acceptance rate** as `accepted / proposed` when the corresponding denominator is positive.
