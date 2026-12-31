# Synchronous GRPO with a DSpine drafter

Last updated 2026-12-30.

The [launcher](../../examples/dspine/grpo.py) uses one GRPO recipe on four Ascend 910B3 NPUs.
Choose what the rollout workers use while the Qwen3-8B actor learns.

- `target` runs native autoregressive generation without a drafter.
- `fixed` keeps DSpine weights frozen. Actor refreshes update the shared embedding and LM head
  and rebuild the tables derived from them. There are no draft publications.
- `cotrain` also trains the decoder and bridges. Each update uses hidden states captured during
  old-policy log-probability computation and read-only tables from the same pre-update actor.
  It reuses the [standalone](dspine-standalone.md) model, sampler, teacher schedule and loss.

## Runtime requirements

Use a private, single-node Ray cluster with four NPUs, at least 13 logical CPUs for the tested
launch, shared local paths and enough host RAM and `/dev/shm`. Keep the local IPC channel
inside a trusted job. The receiver stages a full CPU copy of the draft on each replica.

1. Install the legacy verl 0.8 trainer, [vLLM](https://github.com/vllm-project/vllm/commit/dc68bd8c4199b00631fe71eb37313f406cc66ac1)
   and [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend/commit/8214d19f8b505484b839469444887b404db2e3a8).
   Both modes require `AsyncLLM.reset_prefix_cache(reset_connector=True)` to return `True`.
   The server checks the signature at launch and the result on each reset. Online updates also
   require vLLM ≥ 0.12 for admission control during weight transfer.
2. For both DSpine modes, install the **external model runner V1 adapter** on top of those builds.
   Those commits alone lack it. The [public reference](https://github.com/vllm-project/vllm-ascend/pull/19682)
   uses different module paths. The tested backport registers `DSpineDraftModel` through the
   DFlash block interface and shares the live target tables. See the [receiver](../../verl_speco/integration/ascend_dspine_update.py).
3. Put the same adapter first on `PYTHONPATH` for the driver, Ray workers and engines.
   The launcher selects the legacy verl trainer (`trainer.use_v1=false`) and vLLM runner V1
   (`VLLM_USE_V2_MODEL_RUNNER=0`) independently. The driver checks module paths. Workers check
   `DSpineQwen3ForCausalLM`, `AscendDSpineProposer`, `load_weights` and `build_dspine_serial_tables`.

<details>
<summary>Tested adapter fingerprints and site setup</summary>

The following SHA-256 values identify the external files used for the benchmark.
This repository does not distribute the backport or site wrapper.

| File | SHA-256 |
| --- | --- |
| `vllm_ascend/models/dspine.py` | `1d4a21ddcbe46acf5d458f21f32d90ba61cb9c1f45a155b04b4a427eca5a4f52` |
| `vllm_ascend/spec_decode/dspine_proposer.py` | `30ae29dcf2d0504472474f848a26574a881ab6f7eee031c4d82865a389651aab` |
| Engine registration and dispatch patch (`hooks.patch`) | `c23b1c42deb07a148789befc37f2d519d4bdc66aadbbae527bc7273caa5949e3` |

On the benchmark image, a wrapper called `install_verl_npu_vllm_import_compat` before importing
SpeCo's entry point, propagated the adapter paths and runtime flags through Ray, and set
`worker_process_setup_hook` to `verl_speco.integration.verl_npu_vllm_compat.install_verl_npu_vllm_worker_process_compat`.
For AR it used the native receiver with actor-refresh logging and called
`install_verl_npu_checkpoint_reclaim` before saving an offloaded actor. The adapter also logged
proposal revisions. Verify the AR save path separately on images that require these hooks.

</details>

## Inputs and settings

Set `MODEL`, `DSPINE`, `TRAIN`, `TEST` and a fresh `RUN` directory. Use an unquantized actor and
a matching b16 draft with `config.json` and `model.safetensors`. Keep the selected-prefix
bridge and feature layer order. For online training preserve these `dflash_config` fields.

- `selected_prefix_feature_teacher_layers` must refer to `selected_prefix_feature_layers`.
- `selected_prefix_feature_gt_training` is boolean. `selected_prefix_feature_teacher_schedule`
  uses `block_bernoulli`, `0 <= hold_fraction < zero_fraction <= 1` and `0 <= peak_probability <= 1`.
- `selected_prefix_last_write_refine.head_topk` is a power of two from 2 to 64 within the vocabulary.
  Its `weight` is finite and nonnegative. A serving-only export may omit this training metadata.

Use separate chat Parquet files for training and validation. One example row is

```json
{"data_source":"math_dapo","prompt":[{"role":"user","content":"Compute 2 + 3."}],"reward_model":{"style":"rule","ground_truth":"5"},"extra_info":{"index":0}}
```

The benchmark used 17,391 deduplicated DAPO-Math-17K rows before prompt filtering and 30 AIME 2024
questions. Compare `dataset len:` and `filter dataset len:` in the logs.

| Setting | Value |
| --- | --- |
| GRPO | 32 prompts × 5 samples, seed 42, temperature 1, top-p 1, thinking off |
| Token limits | 512 prompt + 8,192 response = 8,704 context |
| Actor | FSDP2 offload, LR `1e-6`, PPO mini-batch 16, dynamic batching, low-variance KL coefficient 0.001 |
| Rollout | Four eager BF16 replicas, TP=1, memory fraction 0.40, up to 4 active sequences per replica |
| DSpine b16 | One known anchor + 15 draft positions per block |
| Online draft | FSDP2, LR `1e-5`, no warmup, full vocabulary, loss decay gamma 7, projection chunk 16 |
| Collection | Up to 16 fresh windows per replica per trigger, 512 tokens and up to 32 anchors per window |
| Update | Resample 4 windows per rank from that pool per optimizer step, 20 updates per trigger |

Leave `dspine_anchor_chunk=0` so every rank makes one draft forward call per batch even when
eligible anchor counts differ. The online drafter publishes every five GRPO steps after a
complete round. `dspine_schedule_steps=400` counts draft optimizer updates. Changing `--steps`
keeps this teacher schedule. A 20-step run uses the first 80 updates. A 100-step run uses all 400.

## Run from the repository root

Use Bash. Add `--dry-run` to a command to inspect its Hydra overrides without starting Ray.

```bash
set -euo pipefail
export VLLM_USE_V2_MODEL_RUNNER=0
export VERL_SPECO_VLLM_DRAFT_UPDATE_USE_SHM=true
common=(--model "$MODEL" --train "$TRAIN" --test "$TEST")
python examples/dspine/grpo.py cotrain "${common[@]}" --draft "$DSPINE" --output "$RUN/smoke" --smoke
```

Online DSpine needs the actor old-logprob forward pass. Leave
`algorithm.rollout_correction.bypass_mode` disabled, rollout feedback off and the full draft
trainable. Fixed DSpine refreshes the shared actor tables without publishing draft weights.

The smoke run uses the same window and batch sizes. It triggers on both steps (40 draft updates)
with saving and validation off. Before proceeding, check all four replicas for changed bridge
probes at step 1 and a proposal using that revision during the step 2 training rollout.

```bash
for arm in cotrain fixed; do
  python examples/dspine/grpo.py "$arm" "${common[@]}" --draft "$DSPINE" --output "$RUN/$arm" --steps 100
done
python examples/dspine/grpo.py target "${common[@]}" --output "$RUN/target" --steps 20
```

`--steps` defaults to 100. Online training needs at least five steps. For the three-way comparison
use steps 1–20 from both DSpine runs and all 20 AR steps. Report throughput as total generated
tokens divided by rollout seconds. Net RL time excludes evaluation and checkpoint writes.

## Checkpoints and verification

Training saves and validates every 20 steps and at the final step. Merge the model-only actor
shards in `<output>/actor-checkpoints/global_step_<N>/actor` for separate target-only greedy
evaluation. The online draft saves under `<output>/draft-checkpoints/draft_step_<N>`.
Runs start from the supplied weights with actor and draft resume disabled.

Use `[drafter loss]` and `optimizer_step_total` for online loss curves. DSpine normalizes its
loss by real sequences. The shared `loss_tokens` counter counts sequences for this backend.
In-loop validation can generate proposals too. Without request-type logs, count observed
revision use only. A final publication has no subsequent training step.

## Publication failures

Each replica pauses at an idle boundary and clears its KV cache. The receiver stages the
complete CPU snapshot and validates the two top-level int64 version markers. After loading,
it compares the live TP=1 weights and persistent bridge state to the snapshot in row chunks.
This includes separate Q/K/V and gate/up slices of the packed projections. Only after
verification, serial table rebuild and device synchronization does it advance the revision.

A local `DSPINE_ASCEND023_DRAFT_COMMITTED` entry records the source count, including the
markers, as `verified_source_tensors` and the readback time as `verify_s`. Check that the
count equals `tensors`. The trainer also checks every replica's revision, second cache reset,
step update and resume acknowledgement. Use `timing_s/drafter_publish_update_weights` for
the rollout update cost. Snapshot export is measured separately.

The trainer allows 300 seconds from dispatch until the whole rollout group acknowledges
the publication. Each replica shares one local budget across its control and transfer phases.
The optional `draft_update_shm_ack_timeout_s` (1–300 seconds) can shorten each sender wait.
A timeout stops the trainer from accepting the publication. It cannot undo device writes or
guarantee cancellation of a blocked worker. Some replicas may already have resumed.
Preserve the logs by step, rank and revision. Stop the entire job and its workers, without
retrying or manually resuming a partial publication. Check `npu-smi info` and `df -h /dev/shm`,
reclaim only resources owned by the stopped job and rerun the smoke check in a fresh directory.
