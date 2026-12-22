# RAR refactoring server smoke test

Validated on 2026-12-22 using code commit `9bff8c4` from
`vx120/verl-SpeCo`, branch `RAR_refactoring`. Both two-step runs exited with
status 0 and performed real drafter optimization and acknowledged publication.

| Run | Step 1 loss | Step 2 loss | Optimizer updates | Final rollout drafter revision |
| --- | --- | --- | --- | --- |
| Draft-OPD, `e2e_tv` | 0.945830 | 0.929361 | 2 | 2 |
| SpecOPD, `tv` | 0.6841 | 0.4863 | 2 | 3 (includes initial publication) |

Draft-OPD collected four trajectories and 68 hidden-state rows per step. Its
planner used three trace anchors and one random anchor per training batch.
SpecOPD scored 405 and 386 positions; both steps reported `trained=1`,
`optimizer_updates=1`, and `published=1`. Both TP ranks acknowledged each final
drafter revision. These short runs establish execution correctness, not quality
or convergence.

## Reproduction

The original run used a server-local `/root/co-train-test.sh`, which is not
included in this repository. The wrapper requires an equivalent base training
recipe that supplies the actor model, dataset, and GPU topology; it is not a
standalone reproduction script. To use it with your environment:

```bash
export BASE_SCRIPT=/path/to/base-training-script.sh
export DRAFTER_MODEL_PATH=/path/to/dspark-block7-checkpoint
export SMOKE_OUTPUT_DIR=./outputs/rar-smoke
bash tools/run_v1_opd_smoke.sh draft-opd
# Wait for completion before starting the other run.
bash tools/run_v1_opd_smoke.sh specopd
```

`BASE_SCRIPT` and `DRAFTER_MODEL_PATH` are required. `CONDA_BIN` optionally
selects a Python binary directory. `SMOKE_OUTPUT_DIR` defaults to
`./outputs/rar-smoke`; `CKPTS_DIR` and `ROLLOUT_DIR` override individual output
directories. Additional Hydra overrides can be appended to either command.
The original server entry point `/root/rar-smoke.sh` retains the exact launch
settings used for the successful runs.

Shared settings: V1 `sync`, two shared actor/rollout/drafter GPUs, rollout TP=2,
train batch 2, two responses per prompt, prompt length 128, response length 32,
model length 160, actor microbatch 1, one drafter update per step, window 16,
and disabled packing. Actor parameters use BF16 and FSDP2 CPU offload. KL
reference is disabled, agent workers are limited to two, and rollout memory
utilization is 0.25. The installed environment uses the `naive` actor weight
checkpoint backend because the NCCL backend requires an unavailable `cupy`.

Draft-OPD uses `verify_trace.mode=opd`, capture enabled, and
`use_remove_padding=true`. SpecOPD uses `verify_trace.mode=off`,
`specopd.enable=true`, `anchor_count=32`, `use_remove_padding=false`, and sync
step 1. SDPA is used for actor attention in both cases.

Models and data:

- Target: `/root/model/Qwen3-4B`.
- Existing five-layer drafter: `/root/model/dspark_qwen3_4b_block7`.
- Dataset: `/root/dataset/aime-2024.parquet`.
- Environment: Python 3.12, PyTorch `2.13.0+cu130`, vLLM `0.30.0`, installed verl
  `0.9.1`, two 32GB NVIDIA GPUs. The installed verl version emits a compatibility
  warning; results apply to this tested environment and V1 sync configuration.

## Fix discovered during testing

With FSDP2 CPU offload, model parameters can reside on CPU after forward while
the returned logits remain on CUDA. Joint scoring previously built readout
indices and labels on the parameter device, causing CUDA `index_select` to
fail. Commit `9bff8c4` creates them on the logits device. The added CUDA
regression compares scoring with CPU-resident wrapper parameters against direct
CUDA scoring, including branch log-normalizers.

Earlier attempts also established that the capture window needs an extra
next-token row: a 32-row window cannot collect from a response capped at 32.
Zero-sample runs were excluded from the successful results above. Retaining a
KL reference caused host memory to exceed Ray's 95% threshold; the final recipe
removes the reference to stay within the container's 124GiB memory limit.

## Regression checks

All three groups ran on the server: **506 passed**, including the CUDA regression.

```bash
python -m pytest -q tests/unit/test_verify_trace_config.py \
  tests/unit/test_drafter_opd.py tests/v1/test_drafter_opd_v1.py \
  tests/examples/test_v1_draft_opd_examples.py
# 211 passed

python -m pytest -q tests/unit/test_specopd_contracts.py \
  tests/unit/test_opd_review_regressions.py \
  tests/integration/test_dspark_trainer_backend.py tests/examples/test_example_scripts.py
# 278 passed

python -m pytest -q tests/unit/test_joint_scoring.py \
  tests/integration/test_specopd_forward.py
# 17 passed
```

Server logs:

- `/root/rar-draft-opd-run9.log`, `/root/rar-draft-opd-run9.exit`.
- `/root/rar-specopd-run4.log`, `/root/rar-specopd-run4.exit`.
- `/root/rar-unit-tests.log`, `/root/rar-more-tests.log`, `/root/rar-joint-tests.log`.
- Generated trajectories: `/root/autodl-tmp/rar-smoke/{draft-opd,specopd}/rollouts/`.

Local log copies are retained under `.codex-runtime/logs/` (excluded from Git).
The initial branch was pulled directly from GitHub. When subsequent GitHub
connections timed out, the already-pushed fix was transferred as an incremental
Git bundle and pulled with `--ff-only`; server and local code hashes matched.
Both repositories retain only `https://github.com/vx120/verl-SpeCo.git` as origin.
