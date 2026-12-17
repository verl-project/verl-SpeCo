# Uni-Agent V1 rollout window prefetch on Ascend

Last updated: 12/14/2026

This opt-in DSpark recipe uses two Ascend A3 nodes with 16 dies each,
Actor TP4/PP1/CP2 and vLLM-Ascend TP4. The reference deployment uses
verl 0.9.1, Uni-Agent's `AgentFrameworkRolloutAdapter`, the
`uni_agent.framework.task_runner.run_task` task runner and the MRV2 model
runner. The capture path expects five auxiliary layers and one final
layer, each 5,120 elements wide in BF16.

## Launch setup

Provide the model, compatible DSpark checkpoint and dataset through the
Uni-Agent launcher. On each node, stage private copies of the Uni-Agent
and verl Python packages before importing either one. Point the following
command at the package directories on the job's Python path.

```bash
python -m verl_speco.integration.uni_agent_rollout_bridge \
  --uni-agent "$UNI_AGENT_ROOT/uni_agent" --verl "$VERL_ROOT/verl"
```

The helper edits the staged session and vLLM server sources. It carries
the session ID into the trajectory and binds each request to the target
revision at admission. It checks both source layouts before writing.
An unsupported layout reports the file fingerprint, the affected hook and
the number of matching blocks. Check the staged dependency revisions if a
hook is missing or ambiguous.
Use a job-specific directory on node-local storage with the same path on
both nodes. Set `SPECO_ONLINE_ROLLOUT_HIDDEN_DIR` to this path in the
driver and Ray worker environments. The reference image also uses
deployment-specific verl gradient scaling, TransferQueue storage and
vLLM-Ascend compatibility patches.

Use V1 `colocate_async` with `parameter_sync_step=1`, PPO vanilla loss,
`algorithm.rollout_correction.bypass_mode=false`, rollout log probabilities
and prefix caching enabled. Enable online DSpark training and set these
keys under `actor_rollout_ref.rollout.drafter.training`.

```yaml
collect_hidden_states_from_rollout: true
collect_hidden_states_from_old_logprob: false
collect_hidden_states_from_vllm: false
rollout_hidden_node_local: true
use_data_buffer: true
sample_last_n_steps: 1
collect_interval_steps: 1
training_interval_steps: 2
hidden_state_window_tokens_per_sample: 2144
hidden_state_window_min_rows: 16
packing:
  enable: false
dspark_block_size: 16
dspark_max_window: 2145
step: 1
lr: 5.0e-5
fsdp_shard_size: 4
park_hccl_after_drafter_training: true
dspark_collect_samples_per_step: 80
max_collect_samples_per_step_per_replica: 20
max_collect_tokens_per_step_per_replica: 51220
batch_size_per_gpu: 8
publish_interval_steps: 0
npu_publish_numpy_transport: true
draft_update_shm_ack_timeout_s: 180
draft_update_weights_bucket_megabytes: 256
```

For the reference checkpoint, set `drafter.rollout.spec_verify_tokens=7`.
Its training block has 16 positions. Allow one extra position beyond the
2,144 captured rows for the shifted labels. Set the following variables
in the driver and all Ray workers, using a fresh job ID for both paths.

```bash
export SPECO_ONLINE_ROLLOUT_HIDDEN_DIR="/tmp/speco-${JOB_ID:?}/windows"
export SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS=2144
export SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL=1
export SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS=10
export SPECO_VLLM_ACCEPTANCE_SHM_DIR="/dev/shm/speco-${JOB_ID:?}"
```

Set `drafter.vllm.acceptance_sidecar_enabled=false` for these node-local
counters. Each node needs its own writable shared-memory mount visible to
the local rollout and collection processes. Do not share it across nodes.
The spool expects exactly `trainer.nnodes` live Ray nodes advertising
`NPU` equal to `trainer.n_gpus_per_node`. Each store checks its capture path
against the driver's path. The acceptance counters require rollout PP=DP=1
and a TP size that divides the devices per node.

## What to verify

Each collector exports at most two files per session and target revision.
The trainer admits at most two windows per session with disjoint supervision
spans. `drafter/rollout_hidden_rejected_sessions` counts sessions with files
but no valid window. Verification runs after trajectory completion, when
the collector can no longer recapture that response.

A window retains up to 2,048 prefix rows and 96 response rows. On a prefix-cache
hit, it uses the contiguous prompt hidden rows computed after the hit.
Late decode capture requires 2,048 context rows, a 16-row block and its
last label. Requests with a known insufficient token budget skip allocation.
The trainer checks the prompt digest, token IDs, labels and target revision
against the committed trajectory. Node-local Ray workers validate windows while the
Actor computes PPO old log probabilities. The trainer admits one window
per session before filling spare capacity with second windows.

With `sample_last_n_steps=1`, samples from the current and preceding step
can participate in a two-step update. Replicas can supply windows collected
on either step of that update. Each sample uses the teacher head
for its source revision. Check `drafter/rollout_hidden_collected` and
`timing_s/green_spool_verify_tail`, then check `drafter/trained` and
`drafter/published` on the first scheduled update. With enough eligible windows,
step 2 trains and publishes revision 1. Verify the worker commits on both
nodes and check that the following rollout uses that revision. For this
TP4 layout, expect eight reporting replicas across the job. Treat partial
counter coverage as missing data when comparing acceptance length.

With FSDP2 on Ascend, HCCL parking requires all global ranks to participate
in drafter training. Set rollout PP and DP to 1 to enable parking.

This integration builds on Chen Runping's work in
[#115](https://github.com/verl-project/verl-SpeCo/pull/115).
