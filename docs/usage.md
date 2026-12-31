# verl-SpeCo Usage Guide

Last updated: 12/28/2026

Use the version and runtime guidance below to install SpeCo and run online co-training or standalone drafter training. For the project overview and architecture, see the [README](../README.md).

[Installation](#installation) · [Runtime compatibility](#runtime-compatibility) · [Online co-training](#quickstart) · [SpecOPD](#specopd) · [Standalone training](#separate-draft-model-training) · [Testing](#testing)

## Installation

Install the upstream `verl` release branch specified in
[`REQUIRED_VERL.txt`](.././REQUIRED_VERL.txt), which is mirrored in
[`verl_speco/config/speco_base.yaml`](.././verl_speco/config/speco_base.yaml).
By default, unsupported `verl` versions produce a warning. Set
`VERL_SPECO_STRICT_VERL=1` to fail closed when the importable `verl` does not
match the release/v0.8.0, release/v0.9.0, or V1-only API contract described below. The repository
keeps release/v0.8.0 as the default and CI baseline; release/v0.9.0 is an
additive compatibility path used by native vLLM MRV2 deployments.

One typical editable setup is:

```bash
git clone https://github.com/verl-project/verl.git
cd verl
git checkout release/v0.8.0  # or release/v0.9.0 for native MRV2
pip install -e .

cd ..
git clone https://github.com/verl-project/verl-SpeCo.git
cd verl-SpeCo
pip install -e .
```

The editable install exposes the `verl_speco` package without modifying
`PYTHONPATH`. It also installs the `verl-speco`, `verl-speco-draft-train`, and
`verl-speco-inspect-features` command-line entry points. Install the matching
GPU or NPU rollout runtime separately; `verl-SpeCo` intentionally does not let
pip replace accelerator-specific PyTorch, vLLM, SGLang, or vLLM-Ascend builds.

### Docker Images

You can also build GPU runtime images from the official `verlai/verl`
development images and then use an importable upstream `verl` checkout from a
supported branch. Separate `docker/verl0.8.0` and `docker/verl0.9.0`
Dockerfiles keep the selected dependency explicit. The Dockerfiles below target
GPU deployments; use the matching accelerator image for NPU or other runtimes.

For GPU vLLM-based examples, use this Dockerfile:

```dockerfile
# GPU vLLM runtime image.
FROM verlai/verl:vllm023.dev1

ARG VERL_REF=release/v0.8.0
ARG VERL_REPO=https://github.com/verl-project/verl.git

WORKDIR /workspace

RUN git clone ${VERL_REPO} /workspace/verl \
    && cd /workspace/verl \
    && git checkout ${VERL_REF} \
    && pip install -e .

COPY . /workspace/verl-SpeCo

WORKDIR /workspace/verl-SpeCo
RUN pip install -e .
```

Build it from the `verl-SpeCo` repository root:

```bash
docker build -f docker/verl0.8.0/Dockerfile.vllm \
  -t verl-speco:vllm023-verl080 .
```

For GPU SGLang-based examples, use the same layout with the SGLang base image:

```dockerfile
# GPU SGLang runtime image.
FROM verlai/verl:sgl0512.dev1

ARG VERL_REF=release/v0.8.0
ARG VERL_REPO=https://github.com/verl-project/verl.git

WORKDIR /workspace

RUN git clone ${VERL_REPO} /workspace/verl \
    && cd /workspace/verl \
    && git checkout ${VERL_REF} \
    && pip install -e .

COPY . /workspace/verl-SpeCo

WORKDIR /workspace/verl-SpeCo
RUN pip install -e .
```

Build it from the `verl-SpeCo` repository root:

```bash
docker build -f docker/verl0.8.0/Dockerfile.sglang \
  -t verl-speco:sgl0512-verl080 .
```

For verl 0.9, use the corresponding files under `docker/verl0.9.0`. The Ascend
Dockerfile also defaults to 0.8 and accepts
`--build-arg VERL_REF=release/v0.9.0` for an explicit 0.9 image.

Install the rollout engine and accelerator runtime that match the script you
intend to run, for example vLLM on GPU, SGLang on GPU, or vLLM-Ascend on NPU.
Those runtime packages are intentionally not pinned by this repository.

## Draft Model Support

| Draft model | Rollout engines | Training engine | Status |
| :---: | :---: | :---: | :---: |
| EAGLE-1 | vLLM | FSDP | Available |
| EAGLE-2 | vLLM | FSDP | Available |
| EAGLE3 | vLLM, SGLang | FSDP | Available |
| DFlash | vLLM, SGLang | FSDP | Available |
| DFlash2 | vLLM via DFlash, SGLang via DFLASH | FSDP | Available |
| DSpine (Qwen3-8B b16) | External DSpine-capable runtime | Standalone DDP | [Offline training and BF16 export](cookbook/dspine-standalone.md) |
| DSpark | vLLM, SGLang | FSDP | vLLM GPU and Ascend examples available; SGLang adapter tested, GPU rollout unverified on SGLang |
| Domino | vLLM, SGLang via DFlash | FSDP | Available |
| LiLiCorr | vLLM via DFlash | Standalone | Online hidden-state sampling |
| P-EAGLE | Not wired in this overlay | FSDP | Training only |

EAGLE-1 and EAGLE-2 share vLLM's native EAGLE draft method; EAGLE-2 adds the
dynamic-tree decoding policy over the same draft head.

Standalone GPU training smoke tests for EAGLE-1/EAGLE-2, Domino, and P-EAGLE
are kept under `tests/special_standalone/`. The scheduled/manual
`gpu_drafter_training_smoke` workflow runs them with a configurable target
model, optimizer step count, and learning rate.

Domino is trained with `speculative_algorithm=DOMINO`, but it is served as a
DFlash projector sub-mode. For rollout, use `speculative_algorithm=DFLASH`
with a Domino checkpoint on an engine version that supports the Domino
projector.

Domino training does not support LK loss. Keep `dflash_lk_loss_alpha` and
`dspark_lk_loss_alpha` at zero when selecting `DOMINO`; positive values are
rejected during layout resolution and backend initialization. Use the DFlash
or DSpark training backend for LK loss.

P-EAGLE training is available, but its vLLM parallel-drafting rollout runtime
is not wired into this overlay yet. Keep rollout drafter serving disabled and
train or serve the checkpoint separately.

## Runtime Compatibility

The runtime requirements are backend-specific. `REQUIRED_VERL.txt` only pins
the upstream `verl` version; install the matching rollout runtime for the
drafter backend you use.

| Draft model | vLLM | vLLM-Ascend | SGLang |
| :---: | :---: | :---: | :---: |
| EAGLE-1 / EAGLE-2 | Engine version with native EAGLE support | Runtime-specific | - |
| EAGLE3 | &gt;= 0.18.0 | &gt;= 0.18.0 | &gt;= 0.5.10 |
| DFlash | &gt;= 0.20.2 | &gt;= 0.20.2 | &gt;= 0.5.12 |
| DFlash2 | &gt;= 0.28.0 (served as DFlash) | - | [main](https://github.com/sgl-project/sglang) (served as DFLASH; no tagged release up to 0.5.18) |
| DSpark | GPU: [main](https://github.com/vllm-project/vllm/tree/main)<br>NPU: [`58d3918`](https://github.com/vllm-project/vllm/tree/58d3918e3ea0a544ffedadad2ba84559e9c51d8f) | NPU: [`6af9257`](https://github.com/vllm-project/vllm-ascend/tree/6af9257e449ca139ccd228f0d71ca7d2c09909c9)<br>NPU (MRV2): [`27a9476`](https://github.com/vllm-project/vllm-ascend/tree/27a94764b5ead50ed3e42ab52a257c2173032750) | [`76e06fe`](https://github.com/sgl-project/sglang/tree/76e06febab732d28a61b75a61b7835284568cdfb) (adapter-tested; GPU rollout unverified) |
| Domino | DFlash-compatible runtime with Domino projector support | Runtime-specific | Runtime-specific |
| P-EAGLE | Not wired | Not wired | Not wired |

An **EAGLE3 rollout** can require a newer engine even when draft training
is disabled. During co-training, the Llama EAGLE3 rollout model must also
match the trainer's input projection and state between predictions.

| Checkpoint setting | vLLM | vLLM-Ascend (with matching vLLM) | SGLang |
| --- | --- | --- | --- |
| FC input from fewer or more than three layers, even without normalization | 0.22.0 | 0.22.1rc1 | 0.5.12 |
| Top-level `norm_before_fc=true`, effective, three auxiliary layers | 0.18.0 | 0.18.0 | 0.5.17 |
| Effective `norm_before_fc=true`, other auxiliary layer counts | 0.22.0 | 0.22.1rc1 | 0.5.17 |
| Per-layer `fc_norm=true` | 0.22.0 | 0.22.1rc1 | 0.5.12 |
| Nested `eagle_config.norm_before_fc=true` with a false or missing top-level flag | 0.22.0 | 0.22.1rc1 | 0.5.17 |
| Nested `false` overriding top-level `true` | 0.22.0 | 0.22.1rc1 | 0.5.10 |
| `norm_output=true` | 0.22.0 | 0.22.1rc1 | 0.5.12 |

Apply the strictest requirement for the enabled features. Input normalization
requires auxiliary features. During online co-training, the trainer always
publishes the projection. Keep the EAGLE3 method, auxiliary features, layer
count, per-layer width, output width and `rms_norm_eps` aligned even for
output-only norms. Weight updates do not synchronize those settings.
Without online weight updates (rollout-only, offline or `collect_only`),
`norm_output` alone can run with `use_aux_hidden_state=false`. It normalizes
the recurrent state independently of the input projection. Engine support
is still required, and enabled auxiliary inputs must match the layer count.
Older vLLM and SGLang expect exactly three auxiliary layers at the FC input.
With two layers, for example, the checkpoint supplies twice the target
hidden size but the engine expects three times that size. SGLang
uses width to distinguish auxiliary features from recurrent states. If
`num_aux_hidden_states * target_hidden_size == hidden_size`, it skips the
projection on the first step. EAGLE3 rollout rejects this auxiliary layout
even with input normalization disabled. This check does not apply to the
recurrent state passed between draft predictions. SGLang 0.5.12 and later
also read the legacy `use_aux_norm` alias. SpeCo reads `fc_norm` only, so
enabling the alias alone is incompatible with online training.

The nested input flag takes precedence. Older vLLM reads only the top-level
flag, so a nested `false` can also require an upgrade. Older SGLang skips
input normalization entirely. With `norm_output=true`, prediction two uses
the **post-norm** state from prediction one. Comparing only the first
logits cannot detect a pre-norm handoff.

SpeCo checks projection and normalization requirements against the final local draft
`config.json`, including rollout overrides. On Ascend, it checks both
**vLLM** and **vLLM-Ascend** version floors. Pair [vLLM-Ascend 0.22.1rc1](https://github.com/vllm-project/vllm-ascend/blob/v0.22.1rc1/README.md#L89) with vLLM 0.22.1
or use the stable 0.23.0 pair or later for both features. Version floors
do not guarantee that every core and plugin combination works together.

A new draft built from the target uses its own normalization flags and
layer selection. Only a draft loaded from `model_path` supplies a saved
layout. A previous run's `checkpoint_path` cannot override a new draft.

EAGLE3 `vllm_file` replay uses output indices even when actor capture uses
forward hooks. Output 0 is the embedding. vLLM captures each output once
in model order, so replay requires strictly increasing layer IDs after
resolving negative indices. On a 12-layer target, `[4, -1]` selects
`[4, 12]`, while `[-1, 4]` and `[12, -1]` are rejected.

In file-only replay the last residual can serve as a raw auxiliary input
and, after the target final norm, as the teacher. When also collecting
old-logprob features, avoid the last auxiliary output because the two
sources normalize it differently.
Match the server's capture order to the requested layers, appending the
final residual only if it is not already selected. Replay rejects missing
or extra layers and ignores older EAGLE3 cache entries. An unnamed payload
cannot reveal a different selection with the same number of layers.

For old-logprob collection, set `training.eagle3_target_layer_ids` in the
order expected by the draft projection. For example, `[1, 4]` selects those
two hidden states followed by the final target state for the teacher.
For online co-training, use strictly increasing, distinct layer IDs.
Rollout collects each selected layer once in model order. A different order
changes the projection inputs even when the shapes match. Both checkpoints
must use the same explicit layer IDs or both use defaults. For SGLang with
old-logprob collection, use the default layer selection. The SGLang Llama
backend interprets explicit IDs as decoder indices, while old-logprob
collection uses output indices. For vLLM with old-logprob collection, select
intermediate layers. The final auxiliary state is captured before the target
norm in vLLM and after it in old-logprob. The teacher still uses the final
normalized output. Store IDs as a JSON array of integers in the rollout
checkpoint. Without explicit IDs, the engines collect three layers.
A single auxiliary layer in such a draft also triggers the SGLang width
restriction above. An existing draft must contain its active normalization
weights. Standalone training defaults to offline and needs no rollout engine.
For a remote ID or missing path outside online co-training, SpeCo warns
that it cannot verify the checkpoint or its engine requirements and leaves
resolution to the engine. Use a local snapshot to enable these checks.

For vLLM DFlash, the drafter checkpoint must use the DFlash draft model config
expected by the runtime.

For vLLM DFlash2, keep `speculative_algorithm=DFLASH2`: the overlay maps it onto
vLLM's DFlash method and the engine picks the DFlash2 draft (dynamic
convolutions plus candidate selector) from the checkpoint's `DFlash2DraftModel`
architecture, so both the drafter training loop and the rollout drafter run
DFlash2. The checkpoint must use the z-lab layout with the DFlash2 knobs under
`dflash_config`; `python -m verl_speco.convert_speculators_dflash2` rewrites a
speculators-format drafter (for example `mgoin/Qwen3-4B-speculator.dflash2`) into
it. vLLM sizes the convolution block as the bonus token plus
`rollout.spec_verify_tokens`, so set `spec_verify_tokens = dflash2_block_size - 1`
(see `examples/run_qwen3-8b_drafter_dflash2_vllm.sh`).

For SGLang DFlash2, also keep `speculative_algorithm=DFLASH2`: the overlay maps
it onto SGLang's DFLASH speculative worker, which builds the DFlash2 modules
from the checkpoint's `DFlash2DraftModel` architecture and `dflash_config`.
This needs an sglang build from main (no tagged release up to 0.5.18 ships the
DFlash2 draft). Note the block contract differs from vLLM: SGLang uses
`spec_verify_tokens` directly as the DFlash block size, so set
`spec_verify_tokens = dflash2_block_size` (8 by default; see
`examples/run_qwen3-8b_drafter_dflash2_sglang.sh`). sglang main also rejects
`return_hidden_states` for the DFLASH worker, so collect the training hidden
states from the old-logprob pass
(`training.collect_hidden_states_from_old_logprob=true`) rather than
`collect_hidden_states_from_sgl`.

LiLiCorr supports standalone training with `speculative_algorithm=LILICORR`,
`DATA_SOURCE=online`, and one optimizer step per scheduled batch. Serve the
checkpoint exported by that training run through vLLM's DFlash proposer, which
dispatches on the checkpoint's `LiLiCorrDraftModel` architecture. The
checkpoint must keep the full verifier vocabulary, use
`num_speculative_tokens = lilicorr_block_size - 1`, and run with eager mode
(forced by the overlay). SGLang does not ship a LiLiCorr speculator; the
overlay rejects that combination. For `saved_hidden`, use a
DSpark/DFlash/DFlash2/EAGLE3 saved-hidden recipe.

For a manually started Qwen3-8B capture service, pass
`VLLM_HIDDEN_STATE_LAYER_IDS='[2,10,18,26,34,36]'` to
`tools/run_qwen3-8b_drafter_hidden_state_vllm.sh`. The Producer checks the
ordered layer IDs recorded by this script alongside the captures. For an
external service that does not publish `speco_capture_layer_ids.json` beside
its captures, configure the same layer IDs on the service and verify them
before training.

For vLLM DSpark on GPU, use vLLM main. The NPU example uses vLLM's V1 engine
with the native vLLM-Ascend ModelRunnerV2 DSpark implementation. The pinned
pair above contains Qwen DSpark MRV2 support, FULL-graph support, and the
scheduler/runtime changes through
[vLLM-Ascend PR #13819](https://github.com/vllm-project/vllm-ascend/pull/13819).
Set `VLLM_USE_V1=1` and `VLLM_USE_V2_MODEL_RUNNER=1`; SpeCo then passes the
native `method=dspark` configuration instead of installing the legacy MRV1
DFlash compatibility patches.

The pinned MRV2 versions above are for fixed-length verification. Keep
`dspark_confidence_loss_alpha=0` and leave adaptive verification disabled on
that version pair. For confidence-based adaptive verification on a newer
vLLM-Ascend runtime, follow the [adaptive verification instructions](#dspark-adaptive-verification).
For the native Qwen DSpark path, the checkpoint must declare
`architectures=["Qwen3DSparkModel"]` and use `sample_from_anchor=true` (or omit
it for the native default). Set a positive verification budget no larger than
the checkpoint's training `block_size`.

For DSpark on this SGLang checkout, set `actor_rollout_ref.rollout.name=sglang`
and `actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK` with a
DSpark checkpoint in `drafter.model_path`. Keep `rollout.spec_steps=1` and
`rollout.spec_topk=1`. Set `rollout.spec_verify_tokens` to the trained DSpark
`block_size` (gamma); the adapter passes gamma + 1 to SGLang's
`speculative_num_draft_tokens`. Collect training hidden states through
`training.collect_hidden_states_from_old_logprob=true` as in the vLLM example.

### verl V1 runner (Phase 1)

On V1-only verl, SpeCo enables the V1 runner and TransferQueue before Ray
starts, including when the original recipe explicitly disables them. The
driver preserves the chosen rollout backend and drafter settings. For online
training, use `--config-name=speco_v1_trainer` with vLLM, or explicitly set
`actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=true`
in a compatible recipe. Disable SGL hidden-state collection and old-logprob
bypass. These collection requirements apply only to online drafter training.
SpecOPD requires the 0.9 V1 sync trainer.

On NPU, the vLLM import guard checks the installed verl patch for the legacy
`FusedMoE` symbol so downstream trainer shims do not select the patch. Online
drafter workers initialize MegatronAdaptor before receiving training RPCs when
the installed adapter provides its NVRx compatibility patch and NVRx is missing
its version attribute. This includes FSDP2 actors that pass Megatron objects.

The V1 API probe covers 0.x release lines starting at 0.10 (including dev and
RC builds). The tested baseline is verl
`499cbe6d3a741de605c6aaf495c4bd13c1ac1fff` with TransferQueue 0.1.12.
Hardware coverage is synchronous DSpark on vLLM with a fixed or online
drafter. Async modes, checkpoint restore, and later releases require separate
validation. Unknown major versions follow the standard warning/strict policy.

On `release/v0.9.0`, SPECO can now enter verl's native V1
`TransferQueue` trainer with `trainer.use_v1=true`. Fixed-drafter serving and
online DSpark drafter training support `sync`, `colocate_async`, and
`separate_async` with vLLM rollout. The adapter preserves the configured
agent-loop manager while wrapping vLLM actor workers with SPECO's runtime
compatibility and draft-weight publication hooks. It does not add Uni-Agent
fields.

Use the Phase 1 overlay from a checkout that exposes the `verl` config package:

```bash
export PYTHONPATH=/path/to/verl:/path/to/verl-SpeCo
python -m verl_speco.main --config-name=speco_v1_trainer \
  actor_rollout_ref.model.path=/path/to/target \
  data.train_files=/path/to/train.parquet \
  data.val_files=/path/to/val.parquet \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.drafter.model_path=/path/to/vllm-compatible-dspark-drafter \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  trainer.v1.trainer_mode=sync
```

This overlay enables DSpark training by default. Supply a DSpark checkpoint
compatible with the target and vLLM. Adjust the per-device microbatch sizes
and parallelism for your hardware before starting a training job.

For every supported V1 mode, online drafter training uses the same
old-logprob collector, scheduler, feature store, and weight-publication
protocol as the legacy trainer, with V1's `KVBatchMeta`/TransferQueue boundary
preserved. Start with ordinary single-turn PPO/GRPO batches and the existing
fixed feature window. Agent trajectories, per-turn masking, context-plus-
assistant layouts, and sliding-window-aware training are Phase 2 work; do not
enable those options with this overlay yet. Online drafter training requires
actor old-logprob inference, so it rejects
`algorithm.rollout_correction.bypass_mode=true`.

#### V1 async modes and partial rollout

V1 `colocate_async` and `separate_async` use verl's
`FullyAsyncLLMServerClient` and therefore partial rollout: when a weight
synchronization or async switch aborts an in-flight request, completed tokens
are retained and the unfinished trajectory is retried from the accumulated
prefix. A resumed trajectory can span multiple model versions. `sync` has no
partial rollout.

The legacy `verl.experimental.one_step_off_policy` trainer is not supported.
It has moved to `verl-recipe` (pinned to verl v0.9.1 with the V0 trainer), uses
the non-resuming `LLMServerClient`, and SpeCo provides no entrypoint or trainer
adapter for `OneStepOffRayTrainer`. Do not expect `--config-name=speco_trainer`
or a V1 `trainer_mode` to select it.

Draft-OPD supports both V1 async modes:

- Each abort/resume segment is treated as an additional turn. Empty aborts
  contribute no trace; nonempty turns must match the returned tokens and final
  trajectory prefix digest.
- Samples whose oldest token-producing segment exceeds
  `drafter_opd.max_policy_staleness` or `drafter_opd.max_drafter_staleness`
  (both default `0`) are excluded from collection and counted; replay checks
  both limits again against current versions. With a zero drafter limit,
  configure publication on every training cycle. The async Draft-OPD examples
  set `MAX_POLICY_STALENESS=1` by default.
- Track `opd/stale_samples_skipped_policy`, `opd/stale_samples_skipped_drafter`,
  `opd/policy_lag_max`, `opd/drafter_lag_max`, and `opd/mixed_revision_turns`.
- Draft-OPD async rejects
  `trainer.v1.separate_async.hybrid_rollout.enable_switch=true`, Bubble Time,
  `drafter_convergence_freeze`, multi-output agent loops, non-vLLM backends, and
  `packing.enable=true`. SpecOPD and V1 Bubble Time remain sync-only.
- CPU contract tests cover segment merging, abort/resume traces, staleness
  gating, and revision publication. Distributed GPU smoke validation of async
  sample retention and revision boundaries is still required.

For V1 vLLM rollout hidden-state capture, partial rollout must not be expected
to stitch a pre-abort prefix: an aborted segment is skipped, and a resumed
segment captures only the suffix relative to its augmented prompt. Misaligned
samples are rejected and counted as `drafter/rejected_response_mismatch` rather
than trained on; only a zero-token abort aligns naturally. See
[drafter_opd_gpu_implementation.md](drafter_opd_gpu_implementation.md) for the
Draft-OPD async implementation contract.

#### vLLM rollout hidden-state collection

The [DSpark GPU example](../examples/run_qwen3-8b_drafter_dspark_vllm_rollout.sh)
uses verl V1 and vLLM ModelRunnerV2 with TP=2. V1 trainer modes include
`sync`, `colocate_async` and `separate_async`. Asynchronous capture requires
`parameter_sync_step=1`, and V1 Bubble Time requires the synchronous trainer.

V1 vLLM rollout capture requires both DSpark hard sampling ratios to be zero.
Use Actor hidden-state collection for hard sampling. V1 SpecOPD cannot be
combined with vLLM rollout reference transport. These combinations are rejected
at startup.
The worker hooks support ModelRunnerV1 and ModelRunnerV2 where the installed
vLLM exposes the expected sampler API. Capture requires replicated full-width
hidden states, and only TP rank zero exports within each replica. Pipeline
parallel and prefill context parallel capture require size 1. Treat other
algorithm, version and hardware combinations as requiring separate validation.

Set `training.collect_hidden_states_from_vllm=true` and disable old-logprob
and SGLang hidden collection. The PPO actor still computes old log probabilities.
With `training.vllm_capture_reference=true`, set
`SPECO_CAPTURE_EXPORT_ROOT` to an absolute writable path visible to every
producer and consumer. For multiple hosts use a shared filesystem. Startup
creates a run-specific directory with `run.json`.

`training.hidden_state_window_tokens_per_sample` sets the maximum response window
size. `training.hidden_state_window_min_rows` sets the minimum number of captured
rows required to keep a sample. The GPU example uses a 512-row window and a
64-row minimum, so terminal short responses with enough rows can be retained.
The default minimum is 512 rows.

To check shared-filesystem visibility before co-training across hosts, set
`SPECO_CAPTURE_EXPORT_ROOT` on each host to the same dedicated shared directory.
From the repository root, run the writer on host A and pass the printed sample
ID to the reader on host B.

```bash
python -m tests.special_sanity.probe_rollout_shared_window write
python -m tests.special_sanity.probe_rollout_shared_window read SAMPLE_ID
```

The reader checks the 100-row short window and verifies that ACK releases its
reservation. This probe exercises storage visibility and recovery on the
selected hosts. It does not measure co-train throughput.

The worker exports accepted hidden rows into file-backed windows. TransferQueue
carries the reference. The trainer can prefetch it during actor old-logprob
compute and, with `training.vllm_capture_pending_policy=defer`, finish
collection before updating the actor. The consumer validates the sample and
records its collection outcome before ACK releases the window and reservation.
Recoverable per-sample export and I/O failures skip the auxiliary drafter sample.
Version and identity checks still apply.

| Setting | Default and scope |
| --- | --- |
| `SPECO_CAPTURE_EXPORT_MAX_BYTES` | 512 MiB per worker for in-flight export |
| `SPECO_CAPTURE_EXPORT_MAX_PENDING` | 256 per worker. An explicit value counts individual fragments |
| `SPECO_REFERENCE_MAX_BYTES` | 256 MiB for the run's fixed-window reservations |
| `SPECO_REFERENCE_SAMPLE_BYTES` | 64 MiB initial per-window reservation when width is unknown |
| `SPECO_REFERENCE_CHUNK_MAX_BYTES` | 256 MiB for chunk fallback reservations |
| `SPECO_REFERENCE_PREFETCH_CAPACITY` / `SPECO_REFERENCE_PREFETCH_MAX_BYTES` | 4 tasks / 256 MiB per prefetcher |
| `training.vllm_capture_gpu_window_max_bytes` | 0. A positive budget enables experimental CUDA V2 DSpark GPU window staging |
| `SPECO_ASYNC_HEAD_MAX_BYTES` | Disk storage defaults to a 32 GiB per-trainer snapshot cap. Allow room for the next snapshot as well as retained versions. An explicit 0 disables the cap for disk storage. Disk snapshots still check free space before publication. Memory storage requires a positive explicit budget. |
| `SPECO_ASYNC_HEAD_WRITE_MAX_BYTES` | Size limit for one in-memory snapshot awaiting background disk persistence (default 2 GiB). Zero disables background writes. Busy or oversized writes fall back to synchronous storage. If a background write fails, its in-memory snapshot remains readable and subsequent snapshots use synchronous storage until the failed snapshot is pruned. |

Async target-head snapshots use the system temporary directory (`TMPDIR` on
Linux). Size it for the retained full heads and the next snapshot. Memory
storage requires an explicit byte cap. Snapshot installation precedes publication
so a rollout cannot observe a serving version without its teacher head.

After stopping the associated run and all its writers, recover the specific
run directory containing `run.json`.

```bash
python -m verl_speco.integration.rollout_reference --recover-stopped --root /shared/capture/<run-id>
```

#### DSpark MRV2 Launch Examples

ModelRunnerV2 (MRV2) refers to the rollout engine. The V1 trainer is selected
separately with `--config-name=speco_v1_trainer`. The synchronous scripts
below use the legacy trainer. The V1 `sync` command is shown above.

| Execution | GPU example (Qwen3-4B) | Ascend NPU example (Qwen3-8B) |
| --- | --- | --- |
| Legacy synchronous | [GPU sync](../examples/dspark_mrv2/run_qwen3-4b_drafter_dspark_vllm.sh) | [NPU sync](../examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_vllm_npu.sh) |
| V1 `colocate_async` | [GPU colocated async](../examples/dspark_mrv2/run_qwen3-4b_drafter_dspark_colocate_async_vllm.sh) | [NPU colocated async](../examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_colocate_async_vllm_npu.sh) |
| V1 `separate_async` | [GPU separate async](../examples/dspark_mrv2/run_qwen3-4b_drafter_dspark_separate_async_vllm.sh) | [NPU separate async](../examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_separate_async_vllm_npu.sh) |

### VeOmni Actor Compatibility

VeOmni is an actor training engine in this integration; the drafter itself
continues to use SpeCo's FSDP2 trainer. Match Uni-Agent's current source
recommendation when installing VeOmni:

```bash
uv pip install --no-deps "git+https://github.com/ByteDance-Seed/VeOmni.git@main"
```

Use `--config-name=speco_veomni_trainer`. The adapter preserves verl's native
VeOmni handling for dense, MoE, and multimodal actors and adds the SpeCo
old-logprob hidden-state and lm-head synchronization paths. Ulysses SP, expert
parallelism, multi-node execution, and router replay remain controlled by
VeOmni/verl settings; for R3, rollout routing replay must also be enabled.

| VeOmni capability | SpeCo integration |
| --- | --- |
| Dense and MoE actor | Supported through verl's VeOmni engine |
| Ulysses SP | Selected hidden rows are merged over the VeOmni SP group |
| Expert parallelism | Preserved; lm-head export avoids expert state-dict materialization |
| Router replay R2 | Preserved through old-logprob and actor update |
| Router replay R3 | Supported when the rollout backend returns `routed_experts` |
| Qwen3-VL / Qwen3-Omni / Qwen3.5 text backbone | Explicit layer and final-norm discovery |
| Multi-node | Uses the distributed groups and Ray ObjectRef routing supplied by verl |

The GPU and NPU entrypoints are
`examples/run_qwen3-8b_actor_veomni_drafter_dspark_vllm.sh` and
`examples/run_qwen3-8b_actor_veomni_drafter_dspark_vllm_npu.sh`. Set
`VEOMNI_SP_SIZE`, `VEOMNI_EP_SIZE`, `VEOMNI_ROUTER_REPLAY_MODE`, `NNODES`,
`ROLLOUT_DP_SIZE`, and `ROLLOUT_EP_SIZE` to select the parallel layout. R3
automatically enables rollout routing replay in these scripts.
The NPU version pair listed in the DSpark compatibility table includes the
vLLM and vLLM-Ascend routed-experts capture path required by R3.

## Quickstart

For the NVIDIA GPU DSpark example, install a compatible vLLM runtime and set
the target model, vLLM-compatible drafter checkpoint, train/validation files,
and output checkpoint directory before launching from the repository root:

```bash
MODEL_PATH=/path/to/target DRAFTER_PATH=/path/to/drafter \
  TRAIN_FILE=/path/to/train.parquet TEST_FILE=/path/to/val.parquet \
  CKPTS_DIR=/path/to/checkpoints \
  bash examples/run_qwen3-8b_drafter_dspark_vllm.sh
```

The example defaults to one node with 16 GPUs. Before running on a smaller
node, edit `trainer.n_gpus_per_node` in the script to match the allocation
and check that the rollout and training parallelism settings fit it.

### EAGLE3 Examples

Start from one of the example scripts and replace the model, drafter, dataset,
and checkpoint paths:

```bash
bash examples/run_qwen3-8b_drafter_eagle3_vllm.sh
```

For NPU with vLLM-Ascend-style graph settings:

```bash
bash examples/run_qwen3-8b_drafter_eagle3_vllm_npu.sh
```

The vLLM-Ascend examples keep `FULL_DECODE_ONLY` and dense cudagraph capture
sizes in the launch script so graph behavior is explicit.

These online co-training examples launch the following entrypoint:

```bash
python -m verl_speco.main
```

The main drafter switches are:

```bash
actor_rollout_ref.rollout.drafter.enable=True
actor_rollout_ref.rollout.drafter.enable_drafter_training=True
actor_rollout_ref.rollout.drafter.model_path=/path/to/drafter
actor_rollout_ref.rollout.drafter.speculative_algorithm=EAGLE3
```

### DSpark response-window sampling

Set `actor_rollout_ref.rollout.drafter.training.dspark_response_window_sampling=true`
and `packing.enable=false` in the same training config. This option supports
DSpark. Each anchor sees at most 2,048 context tokens during training, and each
layer keeps any smaller window from its checkpoint. Serving follows the draft
checkpoint's attention settings. Use a checkpoint with attention windows at or
below 2,048 when training and serving must see the same context length. Short
response windows can use overlapping target blocks when the requested number of
anchors does not fit at the configured spacing.

For old-logprob capture, enable `collect_hidden_states_from_old_logprob` and set
`oldlogprob_prefix_context_rows` to 1–2,048. Set
`hidden_state_window_tokens_per_sample` to at least the prefix rows plus one
`dspark_block_size` response block. For example, a 2,144-token budget with a
2,048-token prefix leaves 96 supervised-window rows.

### DSpark Hard Sampling and Drafter Freeze

Set these options under `actor_rollout_ref.rollout.drafter.training`.

| Option | Behavior |
| --- | --- |
| `dspark_hard_candidate_ratio` | Fraction of scored requests with the lowest acceptance lengths eligible for the hard pool. |
| `dspark_hard_sample_ratio` | Target fraction of collected requests drawn from that pool. Either ratio at `0` leaves sampling uniform. |
| `dspark_collect_samples_per_step` | Shared collection budget for hard and uniform requests, default `80`. |
| `drafter_convergence_freeze.enabled` | Enables the freeze controller. Defaults to `false`. |
| `drafter_convergence_freeze.mode` | `shadow` reports freeze decisions while training continues. `active` pauses drafter training and hidden-state collection when the policy freezes. Rollouts continue with the current drafter, and the controller can resume updates on sustained degradation. |

Start in `shadow` mode and inspect the [freeze metrics](#what-is-monitored)
before enabling `active`. The [V1 NPU example](../examples/run_qwen3-8b_v1_hard_freeze_smoke_drafter_dspark_vllm_npu.sh)
exercises both options. Its thresholds are intended to trigger the smoke test.
For Bubble Time, keep `drafter_convergence_freeze.economics.enabled=false`.

### SpecOPD

SpecOPD distills the DSpark drafter from the full fixed-width proposals
generated during online co-training. Instead of training only on accepted
tokens, vLLM rollout records each proposal round, its accepted prefix, and its
rejected tail. The actor forwards the trajectory and its proposal branches
together during old-logprob to collect hidden states, and the drafter is
trained from those fixed histories with the synchronized target LM head. Each
collection group is consumed once, updated with
`specopd.optimizer_updates_per_collection` optimizer steps, and published at
the end of the synchronous step. SpecOPD is available on `main` after v0.2.1.

The [NPU Qwen3-8B DSpark SpecOPD example](../examples/run_qwen3-8b-specopd_drafter_dspark_vllm_npu.sh)
runs synchronous V1 co-training with vLLM-Ascend MRV2:

```bash
MODEL_PATH=/path/to/target DRAFTER_PATH=/path/to/drafter \
  TRAIN_FILE=/path/to/train.parquet TEST_FILE=/path/to/val.parquet \
  CKPTS_DIR=/path/to/checkpoints \
  bash examples/run_qwen3-8b-specopd_drafter_dspark_vllm_npu.sh
```

In addition to the required V1, vLLM DSpark, and old-logprob flags, the script
sets `dspark_block_size=7`, `step=10`, collection/training intervals of `5`,
`scheduler.execution.strategy=sync`, `specopd.enable=true`,
`specopd.objective=tv`, and `specopd.anchor_count=null`. The objective, anchor
mode, and numeric values are example choices; the requirements below still
apply.

Set `dspark_block_size`, `spec_verify_tokens`, and `specopd.proposal_width`
to the same block width. The final vLLM `num_speculative_tokens` must match
that resolved width; SpeCo rejects replacing it through
`engine_kwargs.vllm.speculative_config`. With `dspark_num_anchors=64` and
`specopd.anchor_count=null`, the example resolves to 48 proposal slots and 16
random trunk anchors at proposal width 7. The example also enables
`VERL_SPECO_V1_NATIVE_TRUNK_OLD_LOGPROB=1` so trajectories without collected
branches use native old-logprob, and forwards that variable together with
`VERL_SPECO_JOINT_PRESERVE_PV=1` through Ray's runtime environment.

#### SpecOPD requirements and limitations

- Use upstream verl `release/v0.9.0`; V1-only verl is rejected. SpecOPD
  requires the V1 trainer with `trainer.use_v1=true`,
  `trainer.v1.trainer_mode=sync`, and
  `trainer.v1.separate_async.parameter_sync_step=1`. V1
  `colocate_async`/`separate_async`, the legacy trainer
  (`trainer.use_v1=false`), the legacy one-step-off trainer, and Bubble Time
  are not supported.
- Use vLLM rollout with DSpark. With vLLM async scheduling enabled,
  ModelRunnerV2 is required (`VLLM_USE_V2_MODEL_RUNNER=1`); otherwise keep
  async scheduling disabled.
- Keep online hidden-state supervision (`training.mode=online`,
  `training.use_logits=false`) and collect hidden states from actor
  old-logprob inference with `collect_hidden_states_from_old_logprob=true`,
  `collect_hidden_states_from_sgl=false`, and
  `algorithm.rollout_correction.bypass_mode=false`. V1 SpecOPD rejects vLLM
  rollout reference capture (`collect_hidden_states_from_vllm=true` with
  `vllm_capture_reference=true`).
- Use FSDP or FSDP2, PPO/GAE or GRPO, `critic_warmup=0`, and a single-turn
  agent loop. Set `use_remove_padding=(ulysses_sequence_parallel_size > 1)`
  and `use_fused_kernels=false`.
- Keep collection and training intervals equal, use synchronous scheduler
  execution (`scheduler.execution.strategy=sync`), and use synchronous
  publication (`publish_async=false`, `publish_interval_steps` `0` or `1`,
  `use_data_buffer=false`).
- Keep the complete target LM head
  (`target_lm_head_row_restricted_sync=false`). SpecOPD is mutually exclusive
  with Draft-OPD, VAT, actor-side OPD (`distillation.enabled`), LoRA adapters,
  group-filter refill, adaptive schedule, drafter convergence freeze, and
  training quota.

#### SpecOPD objectives and anchors

`specopd.objective` selects the distillation loss:

- `e2e_tv` (default): end-to-end total-variation survival loss
  `1 - prod_i(1 - TV_i)` over each proposal prefix, without CE mixing.
- `tv`: the same end-to-end TV distribution loss, mixed with teacher
  cross-entropy using the existing `dspark_l1_loss_alpha` (distribution) and
  `dspark_ce_loss_alpha` (CE) weights.
- `l1`: position-wise `2 * TV` distribution loss, mixed with teacher
  cross-entropy using the same two weights.

For `tv` and `l1`, both weights must be finite, nonnegative, and not both zero.

`specopd.anchor_count` controls which positions are trained:

- `0`: legacy proposal-only mode; only captured verification rounds provide
  proposal anchors.
- `32` or `64`: mixed mode. One quarter (`anchor_count // 4`) of configured
  slots are reserved for random trunk positions inside the response collection
  window, and the rest are reserved for proposal anchors. Proposal anchors
  weight the first rejected position by `first_reject_weight`; trunk anchors
  use `random_position_decay_gamma`.
- `null`: inherit `dspark_num_anchors`, which must resolve to `32` or `64`.

In mixed mode, every eligible verification round has equal inclusion odds in a
bounded uniform reservoir within the request budget. Anchor positions must be
unique and fall inside the recorded collection window; when fewer proposal
anchors are available, random trunk anchors fill the remaining configured
slots. Requests excluded by `training.collection_sample_rate`, the per-replica
limit, or the global collection quota still receive trajectory old-logprob
but carry no SpecOPD proposals.

#### SpecOPD configuration

Options live under
`actor_rollout_ref.rollout.drafter.training.specopd` in
[`speco_base.yaml`](../verl_speco/config/speco_base.yaml). Unset (`null`)
values inherit the shared drafter settings shown below.

| Option | Default | Behavior |
| --- | --- | --- |
| `enable` | `false` | Enables SpecOPD collection, joint scoring, and training. |
| `objective` | `e2e_tv` | One of `e2e_tv`, `tv`, or `l1`. |
| `window_mode` | `null` | Inherits `training.hidden_state_window_mode` (`front`); accepts `front` or `random`. |
| `window_response_tokens` | `null` | Inherits `training.hidden_state_window_tokens_per_sample` (`512`); maximum response tokens captured per request. |
| `random_max_offset` | `null` | Inherits `training.hidden_state_random_max_offset`, then `512`; upper bound on the random window offset in `random` mode. |
| `anchor_count` | `0` | `0` for proposal-only, `32` or `64` for mixed anchors, or `null` to inherit `dspark_num_anchors`. See objectives and anchors above. |
| `random_anchor_count` | `null` | Derived: `anchor_count // 4` in mixed mode, `8` in legacy mode. |
| `max_branches_per_request` | `null` | Derived from `anchor_count` proposal slots, or `8` in legacy mode. |
| `proposal_width` | `null` | Inherits `drafter.rollout.spec_verify_tokens`; must equal `dspark_block_size` and the final `num_speculative_tokens`. |
| `max_proposal_tokens_per_request` | `null` | Defaults to `max_branches_per_request * proposal_width`. |
| `first_reject_weight` | `null` | Inherits `training.drafter_opd.first_reject_weight` (`2.0`); first-rejected-position weight in mixed mode. |
| `random_position_decay_gamma` | `null` | Inherits `training.dspark_loss_decay_gamma` (`7.0`); exponential decay for random trunk anchors in mixed mode. |
| `max_collect_samples_per_step` | `null` | Global per-step collection cap split across rollout replicas; `null` disables the global cap (the per-replica limit still applies). |
| `scoring_token_budget` | `9216` | Maximum packed tokens per joint actor scoring call; startup checks the worst-case trajectory. |
| `max_dense_mask_elements` | `84934656` | Maximum dense joint attention mask elements; startup checks the worst-case trajectory. |
| `max_wire_bytes` | `1048576` | Per-request proposal transport limit; cannot exceed 1 MiB. |
| `min_scored_positions_per_update` | `1` | Minimum collected scored positions required before training an optimizer group. |
| `microbatch_trajectories` | `1` | Trajectories per joint scoring microbatch. |
| `training_microbatch_trajectories` | `4` | Maximum trajectories per training microbatch. |
| `training_microbatch_token_budget` | `16384` | Token budget used to group training microbatches. |
| `training_input_cache_mib` | `64` | Budget for pre-staging prepared training batches on the device. |
| `actor_temperature`, `proposal_temperature`, `target_temperature` | `null` | Default to `rollout.temperature`; explicit values must match it. |
| `optimizer_updates_per_collection` | `training.step` | Optimizer updates per trained collection group; must equal `training.step`. |

`training.collection_sample_rate` (default `1.0`) and
`training.max_collect_samples_per_step_per_replica` (default `16`) also bound
which requests collect proposals before rollout generation.

#### SpecOPD lifecycle and metrics

At bootstrap, SpecOPD synchronizes the target LM head, publishes the initial
drafter, and acknowledges the serving revision and any configured per-replica
collection quota on every rollout server. On collection cycles
(`step % collect_interval_steps == 0`), vLLM records proposals during rollout,
the actor jointly forwards trajectories and branches during old-logprob, and
the drafter trains one one-use group at the actor-update boundary. At step end
it publishes any update and acknowledges the resulting serving revision and
quota. Non-collection steps use the normal old-logprob path. Missing proposal
channels, revision mismatches, oversized or mismatched proposal records, and
incomplete publication fail closed.

Key metrics include `specopd/update_due`, `specopd/trained`,
`specopd/published`, `specopd/optimizer_updates`, `specopd/scored_positions`,
`specopd/proposal_anchors`, `specopd/trunk_anchors`,
`specopd/actor_revision`, `specopd/drafter_revision`, and
`specopd/ack_actor_revision`/`specopd/ack_drafter_revision`. Joint-scoring
diagnostics include `specopd/model_forward_calls`, `specopd/logical_rows`,
`specopd/independent_rows`, and `specopd/actor_sp_size`, alongside
`timing_s/specopd_joint_oldlogprob` and `timing_s/specopd_train_rpc`.

### Bubble Time

Bubble Time runs drafter optimizer steps during idle rollout windows on the
legacy trainer. Use the [4-GPU Qwen3-8B + DSpark example](../examples/bubble_time/run_qwen3-8b_drafter_dspark_vllm.sh)
with `SPECO_TRAINING_MODE=bubble`. For the paired synchronous run, set
`SPECO_TRAINING_MODE=sync` and use a separate `CKPTS_DIR`. Keep the model,
data, and drafter optimizer quota matched. V1 Bubble Time requires the synchronous trainer.
See the [Bubble Time guide](bubble_time_drafter_training.md#paired-gpu-example)
for the launch commands and runtime requirements.

## Separate Draft Model Training

For DSpine, use the [four-device Qwen3-8B cookbook](cookbook/dspine-standalone.md) to capture features from a frozen target, train and resume with DDP, and export a BF16 drafter for serving.

verl-SpeCo supports standalone DSpark and DFlash2 draft-model training from a finite
verl-style prompt Parquet or prompt/response JSONL/Parquet file. For prompt-only
rows, a producer asks the target vLLM service to generate the response while
extracting prompt/output hidden states. By default the consumer receives
feature references through Ray and trains the drafter independently of PPO.

Quickstart:

For streaming training, start compatible target vLLM services and set
`SPECO_VLLM_ENDPOINTS` to their OpenAI-compatible base URLs. Supply the target
checkpoint, training file, and output directory when launching:

```bash
SPECO_VLLM_ENDPOINTS='[http://127.0.0.1:8000/v1,http://127.0.0.1:8001/v1]' \
  MODEL_PATH=/path/to/Qwen3-8B \
  TRAIN_FILE=/path/to/train.jsonl \
  DRAFT_CKPTS_DIR=/path/to/dspark-checkpoints \
  bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
```

If the target service uses a custom `--served-model-name`, pass its name as
`speco.standalone_tq_producer.vllm_model` when launching training:

```bash
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh \
  speco.standalone_tq_producer.vllm_model=my-served-qwen3
```

When omitted, the HTTP request model name defaults to `MODEL_PATH`.

For DFlash2, start the target vLLM services on devices 0 and 1 with the
auxiliary layer outputs used by the CE and candidate-selector objectives.

```bash
MODEL_PATH=/path/to/Qwen3-8B VLLM_DEVICES=0,1 \
  VLLM_HIDDEN_STATE_LAYER_IDS='[1,9,17,25,33]' \
  bash tools/run_qwen3-8b_drafter_hidden_state_vllm.sh
```

Start training on devices 2 and 3. Leave `DRAFTER_PATH` empty for a cold start.

```bash
MODEL_PATH=/path/to/Qwen3-8B TRAIN_FILE=/path/to/train.jsonl \
  DRAFT_CKPTS_DIR=/path/to/dflash2-checkpoints \
  bash examples/run_qwen3-8b_drafter_dflash2_separate_training.sh
```

To train DFlash2 from saved features, set `DATA_SOURCE=saved_hidden` and point
`TRAIN_FILE` at the raw hidden dataset directory. The launcher reads the layer
IDs from the capture metadata. Both sources use the same Ray scheduler,
Consumer prefetch and document-aware packing. On file-backed Ray references,
`REFERENCE_OWNED_WINDOWS=true` enables per-anchor window reads with separate
normalization for CE and selector loss.
For a fresh hidden capture against the DFlash2 service above, set
`INCLUDE_FINAL_HIDDEN=false` in `tools/run_standalone_data_generation.sh`.

Standalone input also accepts JSON arrays of records in `.json` files
(case-insensitive), including ShareGPT rows
with top-level `tools` and `conversations` containing `from`/`value` messages.
`human` is mapped to `user`, and the final assistant message supplies the
supervised response. Text such as `<tool_call>...</tool_call>` is preserved.
The tools schema is passed to the target tokenizer's chat template and, when
enabled, to the server-side `/render` boundary calls. Rows without `tools`
retain the existing rendering behavior. Both sequential and shuffled reading
support JSON arrays, including UTF-8 BOM files. `speco.standalone_tq_producer.max_json_array_bytes` optionally bounds the encoded
file size before parsing in both reading modes. It defaults to `0` (unlimited);
set `67108864` for a 64 MiB limit. Parsed Python objects
consume more memory than the encoded file. `max_indexed_records` additionally
limits shuffled array records after parsing; `max_jsonl_line_bytes` applies only
to JSONL. Convert larger datasets to JSONL or Parquet. `tools` requires a
chat-message prompt; string prompts with `tools` are rejected. Non-Parquet files
with other extensions, including files without
an extension, retain line-by-line JSONL parsing and its per-record error policy.

Streaming standalone training runs the Producer as a Ray actor and the Consumer
as a Ray WorkerGroup. `speco.draft_training.data_transport=ray_reference` is the
default: the scheduler assigns hidden-state references to Consumers. Set
`speco.draft_training.data_transport=tq` to transfer complete feature tensors
through TransferQueue while keeping the same Ray Producer/Consumer runtime.

The Qwen3-8B DSpark and DFlash2 standalone scripts default to two training
processes on Ascend devices `2,3`. `TRAIN_DEVICES` controls device visibility.
The scripts read the process count separately from `TRAIN_GPUS`, even on Ascend.
For one process per device, set both when changing the number of devices.

For example, to train on devices 2–5 with a local vLLM service on devices 0 and 1,
set `VLLM_DEVICES=0,1` when starting the service. The service script defaults to
devices 0–5. Changing `TRAIN_DEVICES` does not move a running service.
In the training terminal, set these variables before running either script:

```bash
export TRAIN_DEVICES=2,3,4,5
export TRAIN_GPUS=4
```

For CUDA, also set `DEVICE_ENV=CUDA_VISIBLE_DEVICES` and use a compatible GPU runtime.

The standalone `tq` path does not support Mooncake's Ascend transport for the
vLLM hidden-state handoff. The CPU-only Ray Producer reads and deletes the
temporary Mooncake samples, and Ascend transport requires a visible NPU in that
process. Use the file handoff or Mooncake TCP with `tq`.

Offline training from complete `torch_shard` or `vllm_safetensors` feature stores
remains available through `verl_speco.draft_train_launcher`. Token-only stores
must first be converted with `python -m verl_speco.vllm_hidden_states_generate`;
target-model replay and the in-process vLLM request pipeline are no longer
training modes. The subprocess Producer/Consumer runtime has been removed.

Set the same model, dataset, drafter, checkpoint, GPU, and optimization values
used by ordinary standalone training near the top of the script. Transport
identity, Ray/TQ connection settings, and the Producer/Consumer lifecycle are
derived and managed internally. The script defaults to local vLLM endpoints on
ports 8000 and 8001. Set `SPECO_VLLM_ENDPOINTS` to the services you started.

The main mode values are:

| Mode | Meaning |
| --- | --- |
| `online` | Default. Collects rollout features, trains the drafter inside the online PPO/Ray workflow, and can publish updated drafter weights back to the rollout engine. |
| `collect_only` | Collects rollout features into `feature_store.path` without running drafter training in the PPO/Ray workflow. |
| `offline` | Reads collected features from `feature_store.path` and trains the drafter with the standalone multi-GPU workflow. |

Offline training supports every drafter family the online workers support:
EAGLE-1, EAGLE-2, EAGLE-3, DFlash, DSpark, Domino and P-EAGLE.

DSpark offline training can additionally train the confidence head used for
dynamic draft-length thresholding. Set `dspark_confidence_loss_alpha>0` (for
example `0.2`) and the head is created automatically from the target's final
hidden state; `dspark_confidence_head_with_markov` keeps the Markov previous-token
embedding in the head input (default `true`). A positive value on either
`dspark_confidence_head_alpha` or `dspark_confidence_loss_alpha` enables the head,
while only `dspark_confidence_loss_alpha` weights its BCE term. The BCE target
tracks the served proposal mode via `dspark_confidence_target_mode`: `greedy`
(the serving default, one-hot draft) targets `p_target[argmax(p_draft)]`, while
`probabilistic` targets `1 - TV = sum_v min(p_draft_v, p_target_v)`. Training the
confidence head requires the target's final hidden state, so the DSpark hidden
state collection switches to `dflash_aux_plus_last` whenever either it or the L1
loss is enabled. The standalone scripts expose `DSPARK_CONFIDENCE_HEAD_ALPHA`,
`DSPARK_CONFIDENCE_HEAD_WITH_MARKOV`, and `DSPARK_CONFIDENCE_LOSS_ALPHA`.

Online co-training (`actor_rollout_ref.rollout.drafter.enable_drafter_training`)
trains and hot-publishes the same head on the MRV1 path. The checkpoint's
confidence topology is authoritative: the loader infers whether the head input
includes the Markov embedding from the checkpoint tensor shape, and a training
setting that disagrees (or a checkpoint carrying only half of
`confidence_head.proj.{weight,bias}`) fails closed instead of silently loading
an incompatible head. The vLLM engine registers the head only when the
checkpoint declares `enable_confidence_head` and sizes it from
`confidence_head_with_markov`, so any exported topology loads with the right
shape. The vLLM-Ascend confidence-thresholded dynamic verify budget
(`dynamic_spec_config.method=dspark`) assumes a Markov-fused head, so a
markov-less head (`dspark_confidence_head_with_markov=false` with
`dspark_markov_rank>0`) is rejected while that dynamic path is configured;
static serving and offline training (`...training.mode=offline`) may be
markov-less. The exported `config.json` always records the live topology, so a
head added while fine-tuning an older checkpoint survives a reload.

### DSpark Adaptive Verification

Enabling vLLM-Ascend's confidence-thresholded dynamic verify budget is
opt-in: on the V1 runner through
`rollout.engine_kwargs.vllm.additional_config.dynamic_spec_config.method=dspark`
(`VLLM_USE_V2_MODEL_RUNNER=0`, requires vllm-ascend#13216, and
`async_scheduling=False` — the V1 budget consumer is only called when async is
off), or on the MRV2 runner through
`rollout.drafter.vllm.speculative_config_overrides.enable_adaptive_verification=true`
(vllm-ascend#15098, async-compatible); see
`examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_vllm_npu.sh`.

Domino and P-EAGLE are training-time families with no engine-level speculative
method of their own (engines serve Domino as a DFlash projector sub-mode, and
P-EAGLE needs the parallel-drafting runtime), so the rollout stage collects
features with the engine algorithm whose hidden-state layout they consume, and
the offline stage trains them from that same feature store:

| Drafter to train | Stage 1 `speculative_algorithm` | Feature layout | Stage 2 `speculative_algorithm` |
| --- | --- | --- | --- |
| Domino | `DFLASH` | `dflash_aux` | `DOMINO` |
| P-EAGLE | `EAGLE3` | `eagle3_aux_plus_last` | `PEAGLE` |

```bash
DRAFT_ALGO=domino bash examples/run_qwen3-8b_drafter_domino_peagle_separate_training.sh
DRAFT_ALGO=peagle bash examples/run_qwen3-8b_drafter_domino_peagle_separate_training.sh
```

Feature stores collected with `speculative_algorithm=DOMINO` before Domino was
mapped to the DFlash layout carry `hidden_states_layout=eagle3_aux_plus_last`
in their sample metadata. DFlash preprocessing fails closed on that layout, so
those stores have to be collected again with `DFLASH`.

Collected feature stores can be inspected before offline training:

```bash
python -m verl_speco.inspect_feature_store /path/to/features \
  --max-samples 200 \
  --show-ok \
  --strict-exit
```

### Standalone response and hidden generation

`python -m verl_speco.standalone_data_generate` (or
`verl-speco-standalone-data-generate`) uses the independent
`standalone_data_generation.yaml` configuration. Start vLLM yourself and configure
one or more compatible served-model endpoints. This command never launches Ray,
TransferQueue, training workers, or vLLM servers.

Generate plain-text ShareGPT JSONL (no token IDs or hidden states):

```bash
python -m verl_speco.standalone_data_generate \
  standalone_data_generation.task=responses \
  standalone_data_generation.input_path=/data/source.jsonl \
  standalone_data_generation.output_path=/data/responses.jsonl \
  'standalone_data_generation.vllm.endpoints=[http://host1:8000/v1,http://host2:8000/v1]' \
  standalone_data_generation.vllm.model=Qwen3-8B \
  standalone_data_generation.vllm.concurrency=32 \
  standalone_data_generation.vllm.per_endpoint_concurrency=16 \
  standalone_data_generation.responses.max_tokens=4096
```

The last assistant answer is replaced; a prompt without an answer gets a new
assistant turn. Earlier history is retained. Rows contain `sample_id` and
`conversations` with `from`/`value` entries. Rows are written in completion order.
Temperature, top-p, seed, request timeout and response retry settings are configurable.
All endpoints must serve the same model and chat template.

Extract hidden features from existing answers, including the JSONL above:

```bash
python -m verl_speco.standalone_data_generate \
  standalone_data_generation.task=hidden \
  standalone_data_generation.input_path=/data/responses.jsonl \
  standalone_data_generation.output_path=/data/hidden \
  'standalone_data_generation.vllm.endpoints=[http://host1:8000/v1,http://host2:8000/v1]' \
  standalone_data_generation.vllm.model=Qwen3-8B \
  standalone_data_generation.hidden.target_model_path=/models/Qwen3-8B \
  'standalone_data_generation.hidden.vllm_aux_hidden_state_layer_ids=[1,9,17,25,33]'
```

Hidden extraction reuses Producer input parsing, tokenization, bounded asynchronous
vLLM prefill clients and retry policy. It never regenerates an
answer. Configure the connector's matching layer layout (including the final layer
when needed); its files must be visible locally, or configure the existing
`hidden.hidden_states_store` backend. The output is a versioned
`standalone_raw_hidden` dataset: each `.safetensors` preserves the connector's
`token_ids [T]` and unnormalized `hidden_states [T,K,H]` tensors, including their
original dtype. No auxiliary flattening, final norm, or tensor-window cropping
is applied during saving. `manifest.jsonl` retains the serialized Producer request
(token IDs, masks, feature positions) and feature contract needed to rebuild a
reference. Capture streams the checkpoint files once to record a content
fingerprint without deserializing the weights. The vLLM service must use that
same checkpoint. Capture settings describe the auxiliary output IDs and whether the
service also captures final hidden states (`hidden.include_final_hidden=true`).
There are no training algorithms, loss weights, block sizes, conversion dtypes or
training feature windows in the generation config. Full tokenized conversations
are saved up to `hidden.max_sequence_length`; over-limit samples follow `on_error`
rather than being silently cropped for a training recipe. The raw format is **not** a `vllm_safetensors`
normalized feature store. The Ray standalone launcher can consume this directory with
`speco.draft_training.data_source=saved_hidden` (see below).
Use a new output directory instead of appending to older normalized datasets.
The old `vllm_hidden_states_generate` entry remains available for token-replay inputs.

A bounded worker pool overlaps requests and file handling. Hidden extraction releases
HTTP request slots before file handling and uses twice as many workers as request
slots. The file backend moves the connector's original safetensors into the dataset;
large file work uses a dedicated executor capped by `hidden.file_concurrency`
(wrapper: `HIDDEN_FILE_CONCURRENCY=4`), independently of HTTP concurrency. Metadata
and error-log writes use a separate single-thread executor so large cross-filesystem
copies cannot starve commits or block the event loop. Cleanup/commit timing separates
thread queue wait from actual I/O; file concurrency can change when resuming.
same-filesystem moves avoid hidden-tensor loading and rewriting. Cross-filesystem
copies stage to a temporary output file before an atomic rename. Tokens, shapes and
capture layer counts are always checked; `hidden.validate_outputs=true` (wrapper:
`VALIDATE_HIDDEN_OUTPUTS=true`) additionally scans the full hidden tensor for NaN/Inf.
The Mooncake backend fetches and saves its payload in these same concurrent workers.
A single lightweight writer commits manifest records after files are in place.
It reuses one manifest handle, flushes each committed record, and closes the handle
on exit.
Timing logs report the first completed record, every `log_interval` records
(wrapper: `LOG_INTERVAL=20`, use `1` for each record), and the final tail.
Every `log_interval_seconds` seconds (wrapper: `LOG_INTERVAL_SECONDS=10`), a
heartbeat also reports active workers, live HTTP requests, queues and any completed
timing window, so a stalled first sample is visible.
They include per-stage average/maximum milliseconds, HTTP occupancy, queue lengths,
logical input tokens/s, payload MiB/s, and cross-filesystem copy counts. The logical
input rate includes cached prompt tokens and is not vLLM's scheduled-token rate.
`request` includes slot waits and retries; `http` is its HTTP portion. `file_total`
contains lock/header/validation/move times; `file_copy` is part of `file_move`.
`input_wait` and `result_wait` include queue backpressure plus residence. Overlapping
stage durations must not be added to estimate wall time. Timing configuration does
not change the dataset fingerprint or the on-disk format.
`resume=true` skips committed output records and verifies the input/config fingerprint
in `<output>.generation.json`; `max_samples` caps newly processed records. Use a
separate output for a new config. `generate()` returns
`{"written", "failed", "filtered", "resumed"}`. `on_error=skip` records
request/validation failures and filtered samples in a sibling `<output>.errors.jsonl`
(each record carries a `kind` field of `"failed"` or `"filtered"`) and retries those
records on the next run; disk write failures always abort. All standalone tasks
enforce single-writer exclusivity via a sibling `<output>.lock` file (left in place
on disk); if the filesystem reports that `flock` is unsupported (`ENOLCK`, `ENOSYS`,
`EOPNOTSUPP`/`ENOTSUP`) or on platforms without `fcntl`, a warning is logged and the
process falls back to an in-process lock (callers must then ensure a single writer
process per output path), while unexpected I/O errors still abort. Duplicate sample
IDs are rejected.

The editable wrapper `bash tools/run_standalone_data_generation.sh` defaults to the
Qwen3-8B standalone DSpark recipe: `MODEL_PATH=/path/to/Qwen3-8B`,
`SPECO_VLLM_ENDPOINTS`, `VLLM_MAX_INFLIGHT_REQUESTS=16`,
`VLLM_PER_ENDPOINT_CONCURRENCY=4`, `VLLM_REQUEST_TIMEOUT=120`,
`PRODUCER_MAX_SEQUENCE_LENGTH=8192`, and
`PRODUCER_GENERATION_MAX_TOKENS=512`. `VLLM_MODEL` defaults to `MODEL_PATH`,
matching services launched without `--served-model-name`.
Auxiliary vLLM output IDs are `[1,9,17,25,33]` (canonical decoder IDs
`[0,8,16,24,32]`); the existing 8B service additionally captures final layer `36`.
Match these capture IDs and `INCLUDE_FINAL_HIDDEN` to the service's output layer
plan. Optional server-rendered response boundaries use the same local-tokenizer
fallback. The dataset records capture metadata; training binds algorithm, conversion
dtype and loss-driven layout later, and applies the existing Producer feature-window
and minimum-supervision rules. Capturing a final layer permits both final-hidden
supervision and auxiliary-only training without regenerating the data.

Response regeneration accepts inline `<think>reasoning</think>answer`, the
missing-opening-tag form `reasoning</think>answer`, and separate string
`reasoning_content` / `reasoning` fields. It writes one complete
`<think>\nreasoning\n</think>\n\nanswer` into the assistant `value`; ordinary
answers remain unchanged. Duplicate reasoning is merged, conflicting fields are
rejected, and unfinished think blocks, reasoning without a final answer, tool
calls, refusals and unsupported content follow `on_error`. By default
`finish_reason=length` also follows `on_error`. Set
`standalone_data_generation.responses.allow_length_truncation=true` to accept
otherwise valid truncated responses. This client option is never sent to the server.
Official Qwen3-8B and GLM-5.3 templates both parse this complete think format;
local/custom templates must retain equivalent behavior. Existing response outputs
from before this normalization cannot be resumed into the new format: use a new
output path. Hidden extraction and training checkpoints are unaffected.

#### Standalone SGLang DFlash2 rollout-and-capture (Experimental)

`standalone_data_generation.task=sglang_rollout_hidden` collects aligned DFlash2
target auxiliary hidden states directly during native SGLang speculative rollout
and writes an append-safe `torch_shard` feature store consumable by
`verl_speco.draft_train_launcher`.

> **Experimental dependency**: This mode requires an SGLang build with DFlash2
> rejection-sampling support (`sgl-project/sglang#52791`, currently unmerged;
> tested against `qwen-optimize-dflash2-rs` @ `e65a541ea5` / `545e98b`)
> plus an opt-in prefill/verify trace-capture hook (`npu_dflash2_feature_capture`)
> that writes atomic `.tmp` -> `.pt` segment files under `DFLASH2_FEATURE_TRACE_DIR`
> synchronously before `/generate` returns.
>
> Match `sglang.trace_id_delivery` to the server capture hook you deploy:
> - `custom_params` (default): for hooks reading `sampling_params.custom_params.speco_dflash2_trace_id`
>   (e.g. `sglang-e65a541-dflash2-capture.patch`, attached/documented in
>   `https://github.com/verl-project/verl-SpeCo/pull/178`).
> - `rid`: for hooks matching the top-level request `rid` (`speco-feature-<32hex>`).
>   Pass `standalone_data_generation.sglang.trace_id_delivery=rid` when using a
>   `rid`-based capture hook.
>
> Until the capture hook is upstreamed into SGLang, treat this task as experimental.

Start one or more SGLang servers with synchronous scheduling, radix cache disabled,
and a shared `DFLASH2_FEATURE_TRACE_DIR` visible to the generator process. Set
`SGLANG_OPT_DFLASH_NPU_ROW_FALLBACK=1` when matching `expected_rs_filter=split_rows`
(leaving it unset reports `rs_filter=off`, in which case pass
`standalone_data_generation.sglang.expected_rs_filter=off`):

```bash
export DFLASH2_FEATURE_TRACE_DIR=/shared/sglang-dflash2-traces
export SGLANG_OPT_DFLASH_NPU_ROW_FALLBACK=1
mkdir -p "$DFLASH2_FEATURE_TRACE_DIR"

python -m sglang.launch_server \
  --model-path /models/Qwen3-8B \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /models/Qwen3-8B-DFlash2 \
  --speculative-num-draft-tokens 8 \
  --speculative-use-rejection-sampling \
  --disable-radix-cache \
  --disable-overlap-schedule \
  --host 0.0.0.0 --port 19811
```

Then run the standalone generator against those endpoints:

```bash
python -m verl_speco.standalone_data_generate \
  standalone_data_generation.task=sglang_rollout_hidden \
  standalone_data_generation.input_path=/data/prompts.jsonl \
  standalone_data_generation.output_path=/data/dflash2_store \
  standalone_data_generation.on_error=skip \
  'standalone_data_generation.sglang.endpoints=[http://host1:19811,http://host2:19811]' \
  standalone_data_generation.sglang.trace_dir=/shared/sglang-dflash2-traces \
  standalone_data_generation.sglang.target_model_path=/models/Qwen3-8B \
  standalone_data_generation.sglang.draft_model_path=/models/Qwen3-8B-DFlash2 \
  standalone_data_generation.sglang.expected_rs_filter=split_rows
```

Key configuration and operational notes:
- **Checkpoint contract**: `sglang.draft_model_path/config.json` is validated by
  the shared DFlash2 contract (`verl_speco.integration.dflash2_contract`): it must
  declare `architectures` containing `DFlash2DraftModel`, `target_layer_ids`,
  `block_size`, and the DFlash2 runtime keys (`conv_kernel_size`,
  `conv_group_size`, `selector_rank`, `selector_top_k`) either at the top level or
  under `dflash_config`. Top-level keys take precedence over `dflash_config`,
  matching `DFlash2Config.from_dflash2_pretrained` and the online vLLM/SGLang
  rollout validators. Standalone capture rejects conflicting declarations of
  all six fields (including types and layer order) before contacting SGLang.
  For SGLang revisions `e65a541` and `545e98b`, put all four runtime keys
  under `dflash_config`. The client accepts top-level-only values, but these
  servers read the nested runtime keys only.
  Omit unused declarations. Explicit JSON `null` is invalid at either level.
  Supply a boolean for `ignore_eos` and finite numbers for temperature and top-p.
  The four runtime keys and block size must be positive integers. Capture requires
  contiguous prefill coverage from token zero, even for chunked prefill.
- **Capability handshake**: On startup, the client validates `/server_info` on
  every endpoint (rejecting `dflash2_feature_capture: false`) and, when
  `sglang.probe_capture_on_start=true` (default), sends one real `/generate`
  prefill+verify probe per endpoint (visible in server metrics) to verify that the
  capture hook, `trace_id_delivery`, `expected_rs_filter`, and shared `trace_dir`
  mount all work before initializing output state or processing the dataset. The
  probe defaults to `input_ids=[1]`; set `sglang.probe_prompt_ids=[...]` if token
  `1` is special or rejected by a model, or set `sglang.probe_capture_on_start=false`
  to bypass the probe. If the server does not advertise capture support, this
  bypass logs a warning.
- **Failure policy**: Even with `on_error=skip`, missing or invalid captures,
  unhandled redirects, malformed responses (including decoding errors) and
  exhausted transport or HTTP 5xx retries abort the run. This also applies
  after a successful probe or partial writes. The final log counts newly
  committed samples after the writer closes
  and lists resumed samples separately. Fix the cause and resume from the same
  store. Valid shards are retained. Per-record input and tokenization errors,
  HTTP 4xx responses and filtered samples remain skippable.
  A published `capture_error.json` takes precedence over the verify-round filter.
  `meta_info.spec_verify_ct` must be a nonnegative integer. SGLang can omit
  it when prefill ends generation. For a single output token with integer
  `completion_tokens=1`, the client infers zero rounds only for a structured
  `stop` with EOS enabled or `length` with `max_new_tokens=1`. Explicit nulls
  remain invalid. Startup probes still require a positive round count.
- **ID delivery modes**: Use `sglang.trace_id_delivery=custom_params` (default)
  for capture patches reading `sampling_params.custom_params.speco_dflash2_trace_id`,
  or `rid` for legacy hooks matching the request `rid`.
- **Cross-container / mount paths**: `sglang.verify_server_paths=true` compares
  local checkpoint paths against `/server_info`. Set `verify_server_paths=false`
  when the generator and SGLang server run in different containers or mount
  namespaces. Changing `trace_dir`, `trace_id_delivery`, `trace_ready_timeout`,
  `probe_capture_on_start`, or `probe_prompt_ids` does not invalidate resume
  fingerprints.
- **Input schema and tokenizer preflight**: Inputs are parsed by
  `verl_speco.producer.input_reader`, so every row must carry a valid `prompt`
  string or `conversations` chat list (optionally with `tools`, which are rendered
  identically to `task=hidden`). Pre-tokenized `prompt_ids` are passed through
  directly when present alongside `prompt`/`conversations`; rows containing only
  `prompt_ids` without a prompt field are rejected by the input reader. When
  `sglang.tokenizer_path` is omitted, startup scans the selected uncommitted input
  records (skipping committed IDs and respecting `max_samples`) until it encounters
  a row lacking `prompt_ids` so pure-`prompt_ids` slices never load `AutoTokenizer`
  (note: all-pretokenized datasets incur one extra lightweight JSONL scan at startup).
- **Sidecar files and resume**: In addition to `<output>.generation.json`,
  `<output>.errors.jsonl`, and `<output>.lock`, `sglang_rollout_hidden` maintains
  a sibling `<output>.committed.jsonl` sidecar mapping flushed shards to committed
  sample IDs for fast resume. If `.committed.jsonl` is absent on resume, the
  loader falls back to scanning committed `.pt` shards with
  `torch.load(..., weights_only=True)` (this recovery path requires a PyTorch
  version supporting `weights_only=True`). Each scanned sample must have a
  nonempty string `metadata.sample_id`. Generation requires a positive integer
  `num_samples` on every manifest row because training uses it to enumerate
  samples. For a path-only manifest, restore a verified manifest or use a
  fresh output directory. Cancellation waits for pending fingerprint writes
  and recovery repairs before releasing the output lock.
  A leftover sidecar blocks a new run
  even when empty. On resume, a sidecar shard absent from the manifest aborts
  recovery before endpoint probes. The v2 fingerprint binds ordered layers,
  block size, target hidden size and layout. Use a fresh output directory for
  previous v1 captures or changed checkpoints, including weight-only changes
  that leave these fields unchanged. Training checks recorded fields against
  the effective DFlash2 configuration. Plain DFlash checks target width and
  available layer IDs without imposing the DFlash2 convolution block size.
  New samples carry `sglang_capture_version=2` in their own metadata. They
  require valid `target_layer_ids`, `target_hidden_size`, `block_size`, and
  `hidden_states_layout='dflash_aux'`. Unmarked samples retain checks on the
  fields they contain. This sample marker does not change the v2 resume
  fingerprint or store metadata.
- **Filtering, trace retention, and shard sizing**:
  - `sglang.max_sequence_length` defaults to `4096`. Samples exceeding the limit
    or finishing before `min_verify_rounds` / `min_supervised_tokens` raise
    `SampleFilteredError` without triggering HTTP retries. Under the default
    `on_error=raise`, this aborts the run before incrementing `filtered`; under
    `on_error=skip`, the sample is skipped, counted under `filtered`, and
    recorded with `"kind": "filtered"` in `.errors.jsonl`. Use `on_error=skip`
    on uncurated datasets so short or over-limit samples do not abort the run;
    set `ignore_eos=true` when fixed-length rollouts are desired to prevent
    early-EOS short completions.
  - `sglang.trace_ready_timeout` (default `2.0`s) tolerates brief shared-filesystem
    (NFS/Lustre) visibility lag while assuming synchronous atomic `.tmp` -> `.pt`
    writes on the server. If fewer verify segments are visible than the server
    reports in `spec_verify_ct`, the client waits until `trace_ready_timeout` and
    then aborts, even if all returned tokens are already covered. A hook that
    detects a nonzero first prefill prefix can atomically rename `capture_error.tmp`
    to `<trace_dir>/<capture_id>/capture_error.json` containing e.g.
    `{"code":"nonzero_first_prefix","prefix_len":8}`. This aborts polling
    immediately. Without a marker, the reader waits for a delayed first chunk.
    Later contiguous chunks may start above zero. Failed
    retry attempts clean up their prior `capture_id` directory; set
    `keep_failed_traces=false` (or periodically prune stale `speco-feature-*`
    folders, including any late-written directories from timed-out requests) on
    long-running jobs.
  - `sglang.max_samples_per_shard` defaults to `8` to balance append-safe
    resume granularity against shard memory footprint (at 4096 tokens on
    Qwen3-8B with 5 BF16 aux layers, 8 samples is ~1.28 GiB/shard, and the
    trainer caches `FEATURE_STORE_SHARD_CACHE_MAX=2` shards per rank).
  - Floating-point hidden dtypes `bfloat16` (recommended), `float16`, and
    `float32` are accepted as long as all segments of a sample share one dtype.
    Optional `validate_outputs` scans 256 rows at a time after concatenation.

  A Linux arm64 CPU smoke test (PyTorch 2.8, two threads) timed the trace
  reader through writer close for one synthetic 4096 × 25600 BF16 sample
  (two prefill files and one verify file) in each fresh process. Peak RSS
  includes imports and input setup. Single-sample timings include filesystem
  cache effects and cannot establish a speedup or a concurrency limit.

  | validate_outputs | Peak RSS (MiB) | Samples/s | Segment loads |
  |---|---:|---:|---:|
  | false | 862.3 | 6.003 | 3 |
  | true | 862.5 | 6.735 | 3 |


### Standalone training from saved raw hidden

Use the **directory**, not the manifest file, as `data.train_files`:

```bash
python -m verl_speco.standalone_tq_training_launcher \
  speco.draft_training.data_source=saved_hidden \
  speco.draft_training.data_transport=ray_reference \
  speco.draft_training.num_gpus_per_node=2 \
  data.train_files=/data/hidden \
  actor_rollout_ref.model.path=/path/to/Qwen3-8B \
  actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK \
  actor_rollout_ref.rollout.drafter.training.batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.drafter.training.max_steps=1000
```

The Qwen3-8B DSpark wrapper also supports the same source:

```bash
DATA_SOURCE=saved_hidden TRAIN_FILE=/data/hidden MODEL_PATH=/path/to/Qwen3-8B \
  bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
```

The launcher validates the raw format and feature contract, derives auxiliary IDs
from the manifest unless explicitly supplied, and skips vLLM/TQ/Mooncake service
startup and probes. Model/tokenizer identity and auxiliary layer selection must
match the capture. The selected training algorithm, dtype, losses and window are
resolved at training startup; required final hidden states must have been captured.
The model can be moved to another directory if its checkpoint files are
unchanged. Training and capture resume reject mismatched weights. Saved-hidden
datasets created before checkpoint fingerprinting need to be captured again
from the original checkpoint. Target configuration and training-side target
weights are still needed by the trainer. All Consumer nodes
must see the saved files at the same paths. The current Ray launcher remains
single-node and reference training requires gradient accumulation of one.

The existing Producer actor reads the manifest once and publishes ordinary file
references, obeying the existing scheduler pause/resume gate. For a finite
`max_steps`, it repeats the dataset until the remaining global-batch sample budget
is filled. It reuses the online per-epoch NumPy shuffle rule (`shuffle_seed + epoch`)
when Producer shuffle is enabled; `max_steps<=0` reads one pass. The same Consumer
process prefetch, CPU preparation, FIFO pinning, packing, H2D and forward-time final
norm are reused. No separate offline Consumer or training loop is introduced.

Saved references are persistent: completion, dropped tails and shutdown only
release control metadata, never the dataset files. A checkpoint records consumed
training-occurrence numbers and Producer shuffle settings; directory fingerprints
hash `metadata.json` and `manifest.jsonl`. Resume skips consumed occurrences and
rejects changed indexes or shuffle settings. Treat the dataset as immutable during
training; tensor files themselves are not content-hashed by this cursor. Supply an
existing drafter checkpoint through the usual drafter `model_path` to resume.

Content-verified model caches (`drafter.training.target_model_cache_content_identity=true`)
must be expanded local directories without symlinks. Standard HuggingFace
`snapshots/<revision>` trees link files into `blobs`; first copy the snapshot to a
separate local directory with `cp -rL <snapshot> <expanded-model>` and use that
directory as the target model path. Saved-hidden `metadata.json` and
`manifest.jsonl` must also be regular files without symlinks.

`speco.standalone_tq_producer.reference_lease_journal_path` is optional. On POSIX
it requires Linux with `/proc/self/fd` mounted. Put the SQLite file in an absolute,
symlink-free directory owned by the training user with exactly mode `0700`.
With the target vLLM service already running, create or secure a dedicated private
directory. Set `SPECO_VLLM_ENDPOINTS` to that service's actual host and port, and
pass the complete SQLite path together with reference credits and rank acknowledgements:

```bash
mkdir -p /tmp/speco-leases
chmod 700 /tmp/speco-leases
SPECO_VLLM_ENDPOINTS='[http://<host>:<port>/v1]' \
  MODEL_PATH=/path/to/Qwen3-8B \
  TRAIN_FILE=/path/to/train.jsonl \
  DRAFT_CKPTS_DIR=/path/to/dspark-checkpoints \
  bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh \
    speco.standalone_tq_producer.reference_lease_journal_path=/tmp/speco-leases/leases.sqlite \
    speco.standalone_tq_producer.max_published_references=1024 \
    speco.draft_training.scheduler.per_rank_reference_ack=true
```

Directly using `/tmp/leases.sqlite` or a group-readable shared job directory is
rejected. Create a private subdirectory instead of changing permissions on a shared directory.
Keep unresolved journals for fencing/reconciliation before reusing their paths.

### Epoch training with a token budget

The Ray Producer/Consumer launcher supports epoch-based, token-budget batching
for online text and offline `saved_hidden` data. Both use
`speco.draft_training.data_transport=ray_reference`. This is standalone training;
`DATA_SOURCE=online` here means requesting features from an existing target-model
service, rather than PPO co-training.

For the Qwen3-8B DSpark wrapper, set **both** `NUM_EPOCHS` and
`MAX_PACKED_TOKENS`:

```bash
export NUM_EPOCHS=2
export MAX_PACKED_TOKENS=8192
export TRAIN_SEED=42
export IN_ORDER=true
export PREPARED_METADATA=null
export PREPARE_NUM_WORKERS=8
export SAVE_INTERVAL_EPOCHS=1
export SAVE_INTERVAL_STEPS=0
export SAVE_FINAL_CHECKPOINT=true

# Online: the target feature-extraction service must already be running.
export DATA_SOURCE=online
export TRAIN_FILE=/data/responses.jsonl
export MODEL_PATH=/models/target
export SPECO_VLLM_ENDPOINTS='[http://127.0.0.1:8000/v1]'
export DRAFT_CKPTS_DIR=/checkpoints/drafter
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
```

Keep the model architecture, target hidden-state capture layers, loss settings,
and device allocation configured as in the ordinary standalone example. Online
epoch input must contain complete prompt/response samples; regenerate responses
before preparation if the source contains only prompts. Preparation uses the
local tokenizer, which must match the target service.

For offline training, use the same command with:

```bash
export DATA_SOURCE=saved_hidden
export TRAIN_FILE=/data/saved_hidden
export PREPARED_METADATA=null
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
```

The offline source must be a committed `standalone_raw_hidden` dataset containing
`metadata.json`, `manifest.jsonl`, and its referenced feature files. It does not
need a running target service. Target weights and configuration are still needed
for training. Saved feature files remain persistent across epochs and resume.

The wrapper automatically omits `max_steps` and `batch_size_per_gpu` when
`NUM_EPOCHS` is set. Do not append explicit `training.max_steps`, `training.step`,
`training.batch_size_per_gpu`, or Producer `max_samples` overrides in epoch mode.
Leave `gradient_accumulation_steps=1` and `packing.enable=true`.
Without `NUM_EPOCHS`, the wrapper retains its existing step-based behavior.

| Setting | Meaning |
| --- | --- |
| `NUM_EPOCHS` | Number of passes over the prepared dataset. |
| `MAX_PACKED_TOKENS` | Maximum packed context tokens per rank per training batch, including block-alignment padding. |
| `TRAIN_SEED` | Seed for the scheduler's epoch-specific sample permutation and deterministic training-step RNG. |
| `IN_ORDER=true` | Publish complete local batches in planned order. |
| `IN_ORDER=false` | Publish complete local batches as they become ready within an epoch; assign them to ranks at dispatch time. |
| `PREPARED_METADATA` | Existing prepared directory; `null` enables automatic preparation or cache reuse. |
| `PREPARE_NUM_WORKERS` | Parallel tokenizer processes for online preparation. |
| `SAVE_INTERVAL_EPOCHS` | Save every N completed epochs; `0` disables epoch-triggered saves. |

The scheduler constructs local batches from prepared sample lengths. A local
batch is not permanently assigned to a rank. An incomplete final set of local
batches is dropped so every training rank has work. The final optimizer-step
count is derived from these plans; it is not a fixed samples-per-rank count.

#### Manual and automatic preparation

To prepare online data manually:

```bash
python tools/prepare_data.py /data/responses.jsonl \
  --mode online \
  --tokenizer /models/target \
  --output /data/responses_prepared \
  --max-sequence-length 8192 \
  --num-workers 8 \
  --algorithm DSPARK \
  --block-size 8
```

For saved hidden states:

```bash
python tools/prepare_data.py /data/saved_hidden \
  --mode saved_hidden \
  --output /data/saved_hidden_prepared \
  --max-sequence-length 8192 \
  --algorithm DSPARK \
  --block-size 8
```

For DFlash-family models, set `--block-size` to the drafter training block size;
DSpark and DSV4 DSpark prepared data can be reused with a different block size. Run
`python tools/prepare_data.py --help` for all options. Preparation writes
`metadata.json`, `samples.jsonl`, and `index.jsonl` into the output directory.
It stores token requests and lengths, not a second copy of hidden-state tensors;
offline training still needs the original feature files.

To train with that output:

```bash
export PREPARED_METADATA=/data/responses_prepared
# Use /data/saved_hidden_prepared for the offline example.
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
```

With `PREPARED_METADATA=null`, startup prepares automatically into
`<source-name>_prepared` next to the source, or reuses an existing compatible
cache. The training configuration `prepared_cache_dir` can select another output
directory. Automatic preparation derives the preprocessing settings from the
Producer configuration, including `PRODUCER_MAX_SEQUENCE_LENGTH`.

The preparation length limit applies to each sample's prompt and response
combined. Longer samples are right-truncated; samples with insufficient remaining
supervision are filtered out. Automatic cache reuse checks the effective
preprocessing settings, including the Producer length limit and minimum
supervised tokens. If they differ from the existing cache, startup reports an
error. Choose a new cache directory or remove the existing cache to prepare
again. When `PREPARED_METADATA` explicitly selects prepared data, its saved
token window and filters remain authoritative. Online training still checks
tokenizer/template compatibility.

The prepared directory and its source data can be moved to new paths. For
offline data, preserve the manifest and the feature filenames; feature file
modification times do not affect reuse. Set `TRAIN_FILE` and either
`PREPARED_METADATA` or `prepared_cache_dir` to the new locations. Hidden tensor
contents are not hashed during preparation; token alignment and feature
contracts are checked when features are consumed.

`max_packed_tokens` is a separate batch budget. If a prepared sample exceeds it,
training uses the largest right-truncated context prefix that fits after block
alignment. Prefer preparing with a suitable per-sample limit so that truncating
to the batch budget does not remove the answer's supervision.
At startup, samples whose retained prefix has fewer supervised tokens than the
prepared minimum are excluded from the epoch plan. The number excluded is logged.
If too few samples remain to fill every training rank, startup reports an error.

#### Epoch checkpoints and resume

With `SAVE_INTERVAL_EPOCHS=1`, completed epoch checkpoints are named `epoch1`,
`epoch2`, and so on. Epoch and step save intervals cannot both be enabled; set
`SAVE_INTERVAL_STEPS=0` when using epoch-based saves. Step-based saves use
`draft_step_<step>` names. Keep the entire checkpoint directory,
including optimizer state and standalone resume metadata.

Resume through the same wrapper:

```bash
export DRAFTER_PATH=/checkpoints/drafter/epoch1
export NUM_EPOCHS=2
export MAX_PACKED_TOKENS=8192
export PREPARED_METADATA=/data/responses_prepared
bash examples/run_qwen3-8b_drafter_dspark_separate_training.sh
```

`NUM_EPOCHS` is the total target, not the number of additional epochs. Keep the
prepared dataset, seed, token budget, rank topology, and `IN_ORDER` setting
consistent with the checkpoint. Resume uses consumed occurrence IDs, including
noncontiguous IDs from out-of-order publication, to avoid repeating committed
local batches. Resume also checks each epoch's actual batch plan and NumPy
version. Older checkpoints created before plan fingerprints were added cannot
resume their data progress; their model weights can still be loaded for a fresh
training run. Online features not covered by the checkpoint may be requested
again. Training logs include `epoch` and `epoch_batch`; `local_batch` may move
backward when `IN_ORDER=false`.

## Configuration

SPECO-specific options live under:

```text
actor_rollout_ref.rollout.drafter.*
```

Important groups:

- `drafter.enable`: enables speculative decoding at rollout time.
- `drafter.enable_drafter_training`: enables online drafter trainer workers.
- `drafter.rollout.*`: controls speculative steps, top-k, and verify tokens.
- `drafter.training.*`: controls hidden-state collection, training interval,
  publish interval, update mode, and DFlash/DSpark-specific training options.
- `drafter.vllm.*`: contains vLLM-specific drafter overrides.

Shared SPECO and drafter defaults are in
[`verl_speco/config/speco_base.yaml`](.././verl_speco/config/speco_base.yaml).
The online PPO entrypoint composes them through
[`speco_trainer.yaml`](.././verl_speco/config/speco_trainer.yaml), while standalone
feature-store training uses
[`draft_trainer.yaml`](.././verl_speco/config/draft_trainer.yaml).

## Online Monitoring with RL-Insight

[RL-Insight](https://github.com/verl-project/rl-insight) can observe the drafter
co-training loop online. Enabling it is optional and non-invasive: when it is
off (or unavailable) every SPECO hook degrades to a no-op, so it never changes
training results or requires `rl_insight` at import time.

RL-Insight requires a verl release that provides `RLInsightLogger` and the
`rl_insight` tracking backend. Use `release/v0.9.0` or newer; the default
`release/v0.8.0` baseline in `REQUIRED_VERL.txt` does not support it, and SPECO
fails fast with an actionable error instead of the upstream `Tracking`
assertion.

### Enable

Start the RL-Insight server (Prometheus + Tempo + Grafana) on a reachable host
and follow the upstream
[`verl` integration guide](https://github.com/verl-project/verl/blob/main/docs/advance/rl_insight.md),
then point the training job at it:

```bash
export RL_INSIGHT_SERVER_URL="http://<server-ip>:18080"
python3 -m verl_speco.main \
    trainer.logger='["console","rl_insight"]' \
    actor_rollout_ref.rollout.disable_log_stats=False \
    ...
```

`verl` sets `VERL_RL_INSIGHT_ENABLE=1` and forwards it to all Ray workers as soon
as `rl_insight` is in `trainer.logger`. SPECO additionally forwards
`trainer.project_name`, `trainer.experiment_name`, the resolved
`trainer.rl_insight` overrides and the driver's `RL_INSIGHT_SERVER_URL` to every
Ray worker through the job runtime env, so per-rank worker metrics and traces
carry the same labels and use the same monitoring backend/namespace as the
trainer even on multi-node clusters. This means a server URL configured only
through `trainer.rl_insight.server.url` (without exporting
`RL_INSIGHT_SERVER_URL`) also reaches the workers. Keep `RL_INSIGHT_SERVER_URL`
exported in the driver environment (or add it to the runtime-env file passed to
`ray job submit`) when you prefer environment-based configuration; values are
only forwarded when present.

The EAGLE3 example scripts enable this automatically when
`RL_INSIGHT_SERVER_URL` is exported; leaving it unset keeps the default logging.

### What is monitored

Trainer-side scalars (exported as Prometheus gauges; `/` becomes `_`):

- drafter training: `drafter_trained`, `drafter_train_successful_steps_max`,
  `drafter_train_buffer_size_*`, `drafter_train_*_consistent`
- served and predicted acceptance: `drafter_spec_decode_mean_acceptance_length`,
  and the per-algorithm `*_mean_acceptance_length` / `*_simulated_acc_len`
- scheduler decisions: `drafter_schedule_launch`,
  `drafter_schedule_interval_matched`, `drafter_collection_plan_*`,
  `drafter_data_*`
- freeze/economics gate: `drafter_freeze_would_freeze`,
  `drafter_freeze_active_enforced`, `drafter_published`
- timing: `timing_s_drafter`, `timing_s_drafter_train_rpc`,
  `timing_s_drafter_publish_*`, `timing_s_drafter_outer_unaccounted`

Per-rank worker signals emitted from `SpecoWorker` (labels
`worker_rank`/`replica_rank`/`publish_leader`, prefix `speco_drafter_worker_`):

- drafter training metrics such as `speco_drafter_worker_<algo>_loss`,
  `_top1_acc`, `_mean_acceptance_length`, `_simulated_acc_len`
- phase wall times `speco_drafter_worker_training_loop_elapsed_sec`,
  `_publish_snapshot_elapsed_sec`, `_cleanup_elapsed_sec`

Trace timelines (Grafana/Tempo) use a lane per trainer
(`speco_trainer`) and per worker (`drafter_worker_<rank>`) for the phases
`drafter/collect`, `drafter/prepare`, `drafter/train`, `drafter/publish`,
`drafter/worker_train_loop`, `drafter/worker_publish_snapshot`, and
`drafter/worker_cleanup`. The trainer-side phases are emitted by both the
legacy `SpecoRayPPOTrainer` and the V1 trainer
(`trainer.use_v1=true`/`speco_v1_trainer`); V1 reports its old-logprob feature
collection as `drafter/collect`.

### Dashboard

The metrics and traces above are everything needed to build a Grafana dashboard.
A companion `verl-SpeCo Drafter Co-Training` dashboard is maintained with the
RL-Insight project (not bundled in this repository); panels cover acceptance
length, training activity, the freeze gate, collection/buffer state, the
per-rank loss/accuracy curves, phase timing, and bubble opportunity. Grafana
dashboard JSON is schema-versioned, so import the dashboard with the RL-Insight
revision that provides it (and a Grafana version compatible with that schema).
If your RL-Insight revision does not bundle it yet, the signals listed above are
sufficient to assemble the same panels.

## Testing

CPU-light contract tests can be run with:

```bash
pip install -r ci/requirements-ci.txt
pytest tests
```

Some tests require an upstream `verl` checkout. CI uses release/v0.8.0 from
`REQUIRED_VERL.txt`; the same contracts also recognize a release/v0.9.0
checkout. Set `VERL_SPECO_UPSTREAM_ROOT` to the selected checkout root:

```bash
export VERL_SPECO_UPSTREAM_ROOT=/path/to/verl
pytest tests/config/test_speco_config_overlay.py
```

### Hardware Smoke Tests

The [manual CI example registry](../ci/manual_examples.json) includes these
DSpark cases. Use runners with matching runtimes, checkpoints, and datasets.

| Workflow | CI runner | Example |
| --- | --- | --- |
| Online co-training | GPU | [Qwen3-8B + DSpark on vLLM](../examples/run_qwen3-8b_drafter_dspark_vllm.sh) |
| Online co-training | NPU | [Qwen3-8B + DSpark on vLLM-Ascend](../examples/run_qwen3-8b_drafter_dspark_vllm_npu.sh) |
| Standalone training | NPU | [Qwen3-8B + DSpark standalone](../examples/run_qwen3-8b_drafter_dspark_separate_training.sh) |
