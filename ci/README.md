# CI layers

The repository uses six CI workflow layers:

- `cpu_unit_tests.yml`: required PR checks without installing this repository or using accelerator runtimes.
- `gpu_drafter_training_smoke.yml`: manual-only standalone drafter training smoke tests on GPU.
- `npu_dspark_standalone_training.yml`: manual pretrained DSpark standalone training and checkpoint verification on NPU.
- `npu_vllm_unit_tests.yml`: PR, push, and manual NPU EAGLE3, DFlash and DSpark examples.
- `examples_e2e_manual.yml`: unified GPU/NPU manual entry for all 21 example scripts, automatically routed to its runner.
- `pr_e2e_comments.yml`: PR comment requests and maintainer approval for the unified manual entry.

The hardware workflows require self-hosted runner labels:

- GPU: `self-hosted`, `linux`, `x64`, `gpu`
- NPU vLLM and manual NPU end-to-end examples: `linux-aarch64-a2b3-8` (8 Ascend 910B3 devices)

The NPU vLLM workflow targets an 8-card NPU runner by default and sets
`SPECO_ACCELERATOR_COUNT=8` unless the GitHub environment variable or manual
workflow input overrides it.

NPU vLLM pull requests and pushes to `main` run three example lanes:

- FSDP2 + EAGLE3
- FSDP2 + DFlash
- FSDP2 + DSpark

The three example jobs start without a prerequisite smoke job. They run one at
a time (`max-parallel: 1`); a failure does not cancel the other examples.
NPU standalone EAGLE1/EAGLE2 training has no dedicated workflow for now.
Megatron + EAGLE3 runs through `examples_e2e_manual.yml` by selecting
`examples/run_qwen3-4b_actor_megatron_drafter_eagle3_vllm_npu.sh`;
provide compatible 4B model paths in `environment_json`.

NPU trigger paths list the example runner, result checker, and shared profile
explicitly; changes only to CPU CI requirements do not trigger NPU tests.
Online GPU and NPU examples upload result JSON, combined stdout/stderr logs, and elapsed-time/
exit-code JSON even on failure. `pipefail` preserves example failure through
`tee`. These timings cover the example and its result check; container startup
is outside this measurement. Existing per-step metrics provide training and
publication timings. Initialization substages are not separately instrumented.

NPU SGLang remains manual-only through `examples_e2e_manual.yml`; select a
compatible runtime image and verify the model cache. No NPU runs are scheduled.

Online GPU and NPU example runs clear their result file before launch and write versioned JSON
via `SPECO_CI_RESULT_PATH`. Training lanes require a completed run, at least one
successful optimizer step and publication, and no activation, training, or
worker-consistency failures. Worker errors retain their type and message across
retries. Generation-only lanes require a completed run with a logged training
iteration and do not require drafter training or publication. Missing or malformed
results fail closed. Result artifacts upload even on failure; initialization
failures before `fit()` produce no result and cannot pass. Publication runs
synchronously by default; enable async publication only with an appropriate
completion check. The contract does not inspect arbitrary log text.

Online drafter training is enabled for all NPU vLLM drafters. The EAGLE3 job
sets `SPECO_EAGLE3_DISABLE_TORCH_COMPILE=true` to avoid the EAGLE3 NPU
`torch.compile` training path that can fail with Ascend vector-core exceptions,
while still exercising online drafter collect/train/publish in CI.

Like verl's CI, the hardware workflows assume the runner image has the runtime
stack and a small default model cache. Most workflows default to:

- `/home/runner/models`
- `/home/runner/models/hf_data`

The default paths are intentionally tiny-runner friendly and can be overridden
with GitHub environment variables or manual workflow inputs.

The NPU vLLM workflow follows verl's Ascend CI layout. Its image provides the
accelerator runtime plus pre-cached model assets under
`/root/.cache/huggingface/hub`. It checks out the pull-request revision and runs
`pip install --no-deps -e .`, then verifies that `verl_speco` imports from the
current GitHub workspace rather than the image's preinstalled copy.

Before launching the example script, the NPU vLLM workflow checks that the
selected target model directory and selected draft model directory exist. Its
default datasets are local parquet files inside the pre-cached Hugging Face
snapshot directories. The workflow uses
`HF_ENDPOINT=https://hf-mirror.com` and disables `hf_transfer` for more stable
downloads on the NPU runner. Override the defaults with GitHub environment
variables or manual inputs when the image uses different paths or dataset ids.

The CPU workflow runs on pull requests, pushes to `main`, and manual dispatch.
It keeps three jobs:

- Lightweight contracts: collect all of `tests/compat`, `tests/config`,
  `tests/examples`, and `tests/integration` with the minimal CI dependencies.
- CPU unit suite: collect the entire `tests/unit` directory plus the existing
  CPU/Gloo distributed regression. New unit test files are included automatically.
  CPU PyTorch and `ci/requirements-unit.txt` supply runtime, dataset, and
  checkpoint dependencies. `-ra` reports skipped tests in the CI log; directory
  collection does not override dependency or platform skips inside tests.
- Model/checkpoint integrations: keep the existing targeted integration tests
  with their runtime dependencies and existing explicit deselection.

Jobs that use upstream verl set `VERL_SPECO_UPSTREAM_ROOT` and add the
checkout from `REQUIRED_VERL.txt` to `PYTHONPATH`. The full unit suite has a
40-minute timeout. GPU/NPU hardware smoke scripts remain separate workflows;
there are no hardware markers to migrate in the current unit suite.

The vLLM and SGLang hardware workflows call `ci/run_example_test.sh`, which
selects one of the repository-owned scripts in `examples/` and passes CI
variables as Hydra overrides.

The GPU drafter training workflow directly runs the standalone tests under
`tests/special_standalone/` for EAGLE-1, EAGLE-2, Domino, and P-EAGLE. Its
default target model is `/home/runner/models/Qwen/Qwen3-4B`, and it runs three
optimizer steps per matrix entry. Configure these defaults with
`SPECO_TRAINING_SMOKE_TARGET_MODEL`, `SPECO_TRAINING_SMOKE_STEPS`, and
`SPECO_TRAINING_SMOKE_LR`.

Configure CI variables in the `speco-gpu-ci` and `speco-npu-ci` GitHub
environments, or pass them as manual workflow inputs where available:

- `SPECO_MODEL_ROOT`
- `SPECO_DATA_ROOT`
- `SPECO_TARGET_MODEL`
- `SPECO_TRAINING_SMOKE_TARGET_MODEL`
- `SPECO_TRAINING_SMOKE_STEPS`
- `SPECO_TRAINING_SMOKE_LR`
- `SPECO_EAGLE3_DRAFT_MODEL`
- `SPECO_DFLASH_DRAFT_MODEL`
- `SPECO_DSPARK_DRAFT_MODEL`
- `SPECO_TRAIN_FILE`
- `SPECO_TEST_FILE`
- `SPECO_CKPT_DIR`
- `SPECO_ACCELERATOR_COUNT`
- `SPECO_TENSOR_PARALLEL_SIZE`
- `SPECO_SEQUENCE_PARALLEL_SIZE`
- `SPECO_ENABLE_TRAINING`
- `SPECO_EAGLE3_DISABLE_TORCH_COMPILE`
- `SPECO_SPEC_STEPS`
- `SPECO_SPEC_TOPK`
- `SPECO_SPEC_VERIFY_TOKENS`
- `SPECO_DFLASH_NUM_ANCHORS`
- `SPECO_DFLASH_MAX_WINDOW`
- `SPECO_DSPARK_BLOCK_SIZE`
- `SPECO_DSPARK_SPEC_STEPS`
- `SPECO_DSPARK_SPEC_VERIFY_TOKENS`
- `SPECO_DSPARK_NUM_ANCHORS`
- `SPECO_DSPARK_MAX_WINDOW`
- `SPECO_TOTAL_TRAINING_STEPS`
- `SPECO_TRAIN_MAX_SAMPLES`
- `SPECO_VAL_MAX_SAMPLES`
- `SPECO_DATALOADER_NUM_WORKERS`
- `SPECO_EXTRA_HYDRA_ARGS`

For NPU runs, `ci/run_example_test.sh` generates
`ASCEND_RT_VISIBLE_DEVICES=0,...,N-1` from `SPECO_ACCELERATOR_COUNT` when the
caller has not already set `ASCEND_RT_VISIBLE_DEVICES`. If the caller provides
`ASCEND_RT_VISIBLE_DEVICES`, the script preserves it and checks that
`SPECO_ACCELERATOR_COUNT` does not exceed the visible device count.

NPU vLLM smoke jobs use lightweight fallback settings for pull requests, pushes,
and manual runs:

- `SPECO_TOTAL_TRAINING_STEPS=2`
- `SPECO_MAX_RESPONSE_LENGTH=512`
- `SPECO_TRAIN_BATCH_SIZE=64`
- `SPECO_TRAIN_MAX_SAMPLES=128`
- `SPECO_VAL_MAX_SAMPLES=32`
- `SPECO_PPO_MINI_BATCH_SIZE=8`
- `SPECO_DRAFTER_TRAINING_STEPS=1`
- `SPECO_DRAFTER_BATCH_SIZE_PER_GPU=1`
- `SPECO_TRAIN_BATCHES_PER_CYCLE=1`
- `SPECO_COLLECT_INTERVAL_STEPS=1`
- `SPECO_TRAINING_INTERVAL_STEPS=1`
- `SPECO_PUBLISH_INTERVAL_STEPS=1`
- `SPECO_DATALOADER_NUM_WORKERS=0`

The NPU vLLM smoke batch uses sixty-four samples so the generation batch can be
split evenly across the eight NPU agent-loop workers while giving the drafter
owner buckets enough candidates to form at least one training batch even when
only a subset of rollout samples pass the hidden-state collection filters. The
PPO mini-batch uses eight samples so actor updates split evenly across the
eight data-parallel workers. These training-oriented defaults apply to the NPU
vLLM jobs that enable online drafter training.

The runner image is responsible for providing the matching verl, vLLM/SGLang,
PyTorch accelerator runtime, and model files. Hardware workflows deliberately
fail closed when required models or datasets are absent.

Fork pull requests execute repository code on the NPU self-hosted runner.
Keep the `speco-npu-ci` environment free of privileged secrets, require review
before first-time contributors can run workflows, and use isolated or
ephemeral runners where possible.

## Testing CI locally

Run the CPU layer checks from the repository root:

```bash
python -m compileall verl_speco
bash -n examples/*.sh
bash -n ci/run_example_test.sh
python -m pytest tests/compat tests/config tests/examples tests/integration -q
```

On Windows, prefer Git for Windows bash when WSL is not installed:

```powershell
D:\git\bin\bash.exe -n examples/*.sh
D:\git\bin\bash.exe -n ci/run_example_test.sh
python -m pytest tests/compat tests/config tests/examples tests/integration -q
```

You can inspect the selected script and Hydra overrides without launching a
model by setting `SPECO_DRY_RUN=true`:

```bash
SPECO_DRY_RUN=true \
SPECO_TARGET_MODEL=/models/target \
SPECO_DSPARK_DRAFT_MODEL=/models/dspark \
SPECO_TRAIN_FILE=/data/train.parquet \
SPECO_TEST_FILE=/data/test.parquet \
SPECO_CKPT_DIR=/tmp/speco \
bash ci/run_example_test.sh npu vllm dspark
```

To test the hardware workflows on GitHub, open Actions and choose one of:

- `examples_e2e_manual` (individual GPU/NPU examples)
- `gpu_drafter_training_smoke` (standalone GPU training)
- `npu_vllm_unit_tests` (NPU vLLM example matrix)

Run the selected workflow without inputs after preparing the default paths
above. Fill the manual inputs only when you want to override the defaults for
one run.

## Manual end-to-end examples

Use Actions -> `examples_e2e_manual` -> Run workflow. Select the exact script;
`ci/manual_examples.json` determines the hardware. This does not add PR jobs.
`environment_json` accepts string-valued environment variables. Existing
placeholder defaults are now overridable without editing scripts. Missing
model/data/drafter paths are reported before launch. Checkpoint and feature-store
placeholder directories default to a job-local directory under `runner.temp`.
Only logs and result/status JSON are uploaded, not large checkpoint files.

For an online example, supply e.g.:

```json
{"MODEL_PATH":"/models/Qwen3-8B","DRAFTER_PATH":"/models/matching-drafter","TRAIN_FILE":"/data/train.parquet","TEST_FILE":"/data/test.parquet"}
```

`hydra_args` takes one argument per line (no shell evaluation). Online examples
use the strict training/publication result check; disable drafter training
explicitly via the corresponding Hydra override for generation-only checks.
Separate-training examples keep their script's stage behavior and are checked
for process failure, not online weight publication. Supply stage settings such
as `RUN_STAGE`, `DRAFT_ALGO` (Domino/P-EAGLE), `MAX_STEPS`, `TRAIN_GPUS`,
`TRAIN_DEVICES`, and `SAVE_INTERVAL_STEPS` via `environment_json` as applicable.
Two-stage examples may have different Hydra trees; use environment variables
for shared paths rather than passing incompatible overrides to both stages.

EAGLE3 separate training requires an existing compatible hidden-state vLLM
endpoint (`SPECO_VLLM_ENDPOINTS`); DSpark scripts start or reuse a target
service depending on their configuration. Target and training devices must be
disjoint for simultaneous service/training. Runner environments still need
VeOmni, Megatron, SGLang, or native MRV2 as required by the selected script;
this workflow installs the source checkouts, not those accelerator stacks.
Select `npu_image` and `verl_ref` to match the runtime when needed; GPU examples
use the preconfigured GPU runner environment.
The 35B case needs sufficient hardware and a cached matching model.

Online GPU vLLM/SGLang and NPU SGLang workflows now install both source
checkouts using uv and assert import locations and the upstream release before
launch. Manual E2E uses the same verification for the selected supported
release. The shared runner enforces training/publication or generation-only
results and uploads logs/timings on both GPU and NPU. Separate-training runner
branches, scripts, result protocols, and checkpoint tests are unchanged by this
online-workflow update.

Compatible manual online Qwen3-8B examples default to the same target model,
EAGLE3/DFlash/DSpark drafters, DAPO training data and AIME validation data as
NPU PR CI, including the corresponding SPECO_* repository/environment variable
overrides. Explicit environment_json values take precedence. GPU runners must
have these assets at the configured paths, or callers must override their paths.
The 4B Megatron target and DFlash2 drafter require explicitly matching assets;
no incompatible 8B target or DFlash drafter is substituted. Separate-training
defaults are unaffected.

## Run a selected example for a PR

After this workflow is available on the default branch, a user with Actions
write permission can open Actions -> examples_e2e_manual -> Run workflow,
choose a case, and fill in `pr_number`. Use a trusted workflow branch (normally
main). The resolver accepts only an open PR in this repository and pins its
head repository and SHA, including forks. Blank PR number preserves selected-
branch testing. PR updates need a new manual run; an old run reports only to
its original SHA. The target checkout must contain the CI result instrumentation
and runner files introduced by this CI update.

Pending and final commit statuses named `manual-e2e/<example path>` link back
to the workflow on the PR head commit. A separate GitHub-hosted reporting job
has status-write permission; hardware jobs retain contents-read permission and
checkout the target without persisted credentials. Existing speco-gpu-ci and
speco-npu-ci environments apply. Configure required reviewers in repository
settings if hardware execution must await maintainer approval; this workflow
does not configure those settings. External PR authors without repository
Actions permission ask a maintainer to dispatch with their PR number. PR comment commands are described below.

## PR author requests and maintainer approval

After `pr_e2e_comments.yml` and the manual workflow are on the default branch,
the PR author comments `/ci run eagle3` (or `dflash` / `dspark`). The bot replies
with `/ci approve <request-comment-id>`. A maintainer with write, maintain, or
admin permission posts that approval command. This dispatches the selected
manual E2E case using trusted default-branch workflow definitions. Request
comments alone never start hardware tests. Fork authors do not need Actions
write permission. The controller runs only on GitHub-hosted runners and never
checks out PR code or executes comment text as shell commands.

`ci/comment_cases.json` lists aliases for all example scripts. An unknown alias
returns the available names. Other scripts use descriptive GPU/NPU aliases.
The approved SHA is checked again by the dispatched workflow: new commits,
edited requests, closed PRs, and duplicate approvals cannot silently start a
new run. A failed dispatch requires a new request. Results appear on the pinned
PR commit as in manual dispatch. If environment reviewers are configured,
the existing hardware environment approval still applies in addition.

Maintainers may configure `SPECO_CI_CASE_SETTINGS_JSON` as a repository variable:

```json
{"eagle3":{"environment":{"MODEL_PATH":"/models/Qwen3-8B"}}}
```

Each alias can specify `environment` (string-valued variables), `hydra_args`,
`npu_image`, and `verl_ref`. These settings are trusted maintainer configuration;
PR comments select only allowlisted aliases, never arbitrary images or commands.
Specialized cases still require compatible runtime/model/service settings;
separate-training behavior is not changed by this request mechanism.

## Shared online smoke parameters

Automatic NPU online examples and the unified manual/comment entry use
`ci/online_smoke_profile.json`: 2 total training steps, 1 epoch, collection /
drafter training / publication every step, 1 drafter optimizer step per cycle,
64 training samples per batch, 128/32 train/validation sample limits, PPO mini
batch 8, prompt/response limits 256/512 and hidden-state windows 32/32.
Publication is synchronous; periodic checkpoint saving and evaluation are off.
Explicit environment overrides win over repository/environment variables, then
the shared defaults apply. Explicit manual Hydra overrides are appended last.
Algorithm-specific scripts, device topology and runtime selection are preserved.
Separate-training profiles and checkpoint tests remain unchanged.


The standard NPU vLLM EAGLE3, DFlash and DSpark manual/comment cases reuse
`ci/run_example_test.sh`, just like automatic PR runs. Their defaults are eight
NPUs, rollout TP=1 and actor/ref SP=1, with the same algorithm-specific overrides,
communication setup and strict result checks. GitHub SPECO variables supply
configuration; `environment_json` overrides variables and explicit `hydra_args`
are applied last. Other examples retain their own backend-specific settings;
4B, DFlash2 and separate-training cases still require compatible assets.

Automatic and manual runners share SPECO variable resolution: nonempty process
values take priority over GitHub variables, and explicit manual environment
settings take priority over both. Result validation uses the final Hydra training
switch, including overrides supplied through `hydra_args`.

# DSpark standalone NPU training

`npu_dspark_standalone_training.yml` is a manual workflow using the same NPU
runner, container, verl release, Qwen3-8B snapshot, pretrained DSpark snapshot,
and DAPO-Math-17k prompt Parquet as the NPU vLLM cotrain workflow. Inputs override
the shared `SPECO_TARGET_MODEL`, `SPECO_DSPARK_DRAFT_MODEL`, and `SPECO_TRAIN_FILE`
repository/environment variables. Defaults are two optimizer steps and batch
size one per training device (global batch two, no gradient accumulation).

The workflow calls `ci/run_dspark_standalone_training.sh`. It starts the existing
hidden-state vLLM script on NPUs 0,1 with TP=2, block size 128, prefix caching
disabled, chunked prefill disabled, and piecewise graph capture sizes [1,2,4,8].
`SPECO_STANDALONE_COMPILATION_CONFIG` can override the compilation JSON for a
different vLLM build when running the shell runner directly. The initial DSpark
checkpoint determines the auxiliary layer plan by directly calling the formal
trainer's existing source-field readers: explicit output IDs take precedence over decoder IDs.
CI uses the same plan on both sides.
The existing standalone DSpark example trains on NPUs 2,3. Prompt-only rows use
`on_missing_response=generate`: generate a response, then prefill the complete
sequence to extract hidden states. File-backed hidden states use `ray_reference` transport;
no Mooncake service is required. TransferQueue 0.1.10 is installed with
`--no-deps`, retaining the container's existing dependency versions. Both editable
checkouts use the same pip installation commands as the NPU cotrain workflow.
CI disables learning-rate warmup and sets confidence loss to 1.0 in both training
and checkpoint verification. The runner label matches the NPU cotrain workflow.
The environment precheck requires vLLM >= 0.23.0 and fails before model loading
or service startup when the installed version is older.

Only the final step is saved to reduce checkpoint I/O. A separate verifier checks
checkpoint completeness, actual optimizer step count, finite logged training
losses, changed trainable parameter fingerprints, and strict coverage of saved
trainable weights through the backend loader. It reloads the checkpoint in a new
process and runs a synthetic small training forward on one NPU. This checks
backend compatibility, not vLLM checkpoint serving, quality improvements, or full
optimizer-state resume. Starting from the public drafter tests pretrained-weight
fine-tuning; random initialization is not covered.

Every run gets a fresh output directory under `runner.temp`. Logs, layer settings,
baseline fingerprints and the verification report are uploaded even on failure;
model weights are not uploaded. The shell runner cleans up only its own vLLM
process group. Hardware workflows sharing the same physical host must be
scheduled without overlapping device allocations; workflow concurrency only
serializes this workflow on the same ref.
