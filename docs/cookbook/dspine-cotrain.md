# Synchronous GRPO with a DSpine drafter

Last updated 2026-12-28.

This follow-up to [RFC #175](https://github.com/verl-project/verl-SpeCo/issues/175)
adds rollout for a frozen DSpine and an online update path. To prepare a draft
checkpoint separately, see [standalone training](dspine-standalone.md).

## Runtime contract

This recipe targets one node with four Ascend NPUs, verl 0.8's legacy trainer,
an unquantized FSDP2 Qwen3-8B actor and four colocated vLLM replicas.
Each replica uses TP=1, BF16, eager execution, model runner V1 and a resident KV cache without prefix
caching. Use a private Ray cluster with sufficient shared memory for weight
transport. All workers need access to the same local filesystem. For the
four-NPU run, the preflight check required Ray to advertise at least 13
logical CPUs and four NPUs.

The [launcher](../../examples/dspine/grpo.py) sets two independent switches
for every profile. It passes `trainer.use_v1=false` to select the legacy
**verl trainer** and sets `VLLM_USE_V2_MODEL_RUNNER=0` in the child environment
to select **vLLM model runner V1**. The printed command shows the trainer
override. Set the environment variable yourself when replaying that command.

A **DSpine-capable vLLM-Ascend build is required**. The reference environment
uses vLLM `dc68bd8c4` and vLLM-Ascend `8214d19f8` with a separate MRV1
adapter. Those two revisions alone lack the adapter. The external engine must route
a DSpineDraftModel on the DFlash block interface to AscendDSpineProposer and
DSpineQwen3ForCausalLM, share the live target embedding and output head, and
support rebuilding serial tables when the target changes. The interface follows
the model runner V1 implementation in
[vllm-ascend #19682](https://github.com/vllm-project/vllm-ascend/pull/19682)
with support for full weight reloads. See
[the worker adapter](../../verl_speco/integration/ascend_dspine_update.py)
for the precise hooks. SpeCo does not install this engine. A stock DFlash
proposer or a model runner V2 installation alone cannot serve this recipe.

The field runs also used a separate launch wrapper for NPU worker setup,
a checkpoint offload guard on the native target-only path and additional
proposal logging. This example constructs the SpeCo command. It does not
install those environment-specific hooks. Check the target-only path through
a checkpoint save in your environment before starting a long run.

## Check the draft and input data

Use a local b16 draft directory with a `DSpineDraftModel` configuration in
`config.json` and matching weights in `model.safetensors`. The block contains
one known anchor and 15 draft positions. Keep the selected-prefix code bridge
and feature layer order in `dflash_config`. For online training, also retain
the following training metadata from the original checkpoint.

- `selected_prefix_feature_teacher_layers` lists integer IDs from `selected_prefix_feature_layers`.
- `selected_prefix_feature_gt_training` is a boolean.
- `selected_prefix_feature_teacher_schedule` uses `kind=block_bernoulli`,
  `0 <= hold_fraction < zero_fraction <= 1` and `0 <= peak_probability <= 1`.
- `selected_prefix_last_write_refine` requires an integer `head_topk` that is
  a power of two from 2 to 64 and at most the vocabulary size. Its training
  `weight` must be finite and non-negative.

Some serving exports omit training metadata. The training model validates
these fields at initialization. To run the same metadata checks for `long`
before allocating devices, set `DSPINE` to the local draft directory and run
this from the repository root. This check builds the model on the meta device.
It skips weight loading, target compatibility and engine checks.

```bash
python - "$DSPINE" <<'PY'
import sys
import torch
from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel
from verl_speco.backends.dspine_trainer_backend import DSpineTrainingModel

cfg = DSpineConfig.from_pretrained(sys.argv[1], local_files_only=True)
with torch.device("meta"):
    DSpineTrainingModel(DSpineDraftModel(cfg), {"mode": "online", "dspine_schedule_steps": 400})
print("Training metadata OK")
PY
```

For example, a negative refinement weight raises
`ValueError: selected_prefix_last_write_refine.weight must be finite and >= 0`.
Use the training configuration that matches the checkpoint.

Provide separate train and validation Parquet files with chat prompts, a
supported reward source and ground truth. This JSON example shows the
nested fields in one `math_dapo` row.

```json
{
  "data_source": "math_dapo",
  "prompt": [{"role": "user", "content": "Compute 2 + 3."}],
  "reward_model": {"style": "rule", "ground_truth": "5"},
  "extra_info": {"index": 0}
}
```

The long run used 17,391 deduplicated DAPO-Math-17K examples **before**
prompt filtering and 30 AIME 2024 validation questions. Record the counts
for both splits from the verl console log. `dataset len:` gives the input
count and `filter dataset len:` gives the retained count. The prompt limit
depends on the profile. Check skipped samples before comparing runs.

## What changes between arms

- **target** uses native verl target-only generation.
- **fixed** keeps draft parameters frozen while refreshing the actor and
  actor-dependent tables.
- **cotrain** captures hidden states during old-policy log-probability computation.
  Each batch uses input embeddings, output weights and layer metadata from the
  same actor step. The full draft (decoder and bridges) trains with FSDP2.
  The actor embedding and output head stay frozen during the draft update.
  Standalone and online training share the model, anchor sampler, teacher-code
  schedule, loss and checkpoint conversion. Online runs use live actor snapshots.
  Standalone runs retain their feature and target identity checks.

DSpine shards the draft across the data-parallel group of TP=1 rollout
replicas. Other backends retain their own sharding policy.

## Choose a profile

All profiles use 32 prompts per RL step, temperature 1, thinking disabled
and seed 42 for the data and actor. Each replica allows four active sequences
by default. This limits concurrency. The rollout still produces 128 responses
per step for `short` and 160 for the long-context profiles.

| Profile family | Prompt cap | Response cap | Responses per prompt | Actor LR | Draft LR | Windows per rank per draft update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `short` (default) | 1,024 | 4,096 | 4 | 1e-6 | 1e-6 | 1 |
| All other profiles | 512 | 8,192 | 5 | 1e-6 | 1e-5 | 4 |

Only `cotrain` trains and publishes a DSpine draft. A trigger collects fresh
windows and runs one or more draft optimizer steps, followed by one
synchronous publication on success. The table assumes enough valid samples
at every trigger. The interval counts RL steps. Window and anchor limits
are per sample.

| Profile | RL steps | Window tokens | Anchor cap | Interval | Triggers | Updates per trigger | Planned updates | `dspine_schedule_steps` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `short` | 20 | 32 | 2 | 1 | 20 | 1 | 20 | 200 |
| `smoke128` | 2 | 128 | 8 | 1 | 2 | 20 | 40 | 400 |
| `smoke512` | 2 | 512 | 32 | 1 | 2 | 20 | 40 | 400 |
| `long` | 100 | 512 | 32 | 5 | 20 | 20 | 400 | 400 |
| `week20-smoke128` | 2 | 128 | 8 | 1 | 2 | 20 | 40 | 80 |
| `week20-smoke512` | 2 | 512 | 32 | 1 | 2 | 20 | 40 | 80 |
| `week20` | 20 | 512 | 32 | 5 | 4 | 20 | 80 | 80 |

The launcher supplies `dspine_schedule_steps` explicitly. It sets the
denominator for teacher-code scheduling in **draft optimizer steps**.
For example, `smoke512` runs the first 40 updates of a 400-update schedule.
`short --steps 2 --no-save` plans two updates with denominator 200.
When composing Hydra overrides directly, supply a positive integer.
Select `--profile long` explicitly to use its schedule and batching.
Changing lengths and step count alone leaves the `short` defaults in place.

Each collection takes up to 16 windows per replica. Short responses can
lack enough rows for the window and its shifted label. Each optimizer step
samples from the current actor step only, using four windows globally for
`short` or 16 for long context. Multiple updates can reuse the same pool.
Changing `rollout.n` leaves the draft batch size unchanged.

The online backend uses full-vocabulary loss, gamma 7, projection chunk 16
and one draft decoder forward per rank per minibatch. To keep FSDP2
collectives aligned, it accepts `dspine_anchor_chunk` set to `null`, `0` or
at least `dflash_num_anchors`. The number of eligible anchors can vary by
rank. Ranks without scored pairs still participate with masked contributions.

## Run from the repository root

Install the engine adapter on all workers. In Bash, set `MODEL`, `DSPINE`,
`TRAIN`, `TEST` and `RUN` to absolute paths. Use a new output directory for
each experiment. The example dry run prints the `long` Hydra command
without starting Ray or loading checkpoints. Run this setup once in the
shell you will use for your chosen comparison.

```bash
set -euo pipefail
export VLLM_USE_V2_MODEL_RUNNER=0
export VERL_SPECO_VLLM_DRAFT_UPDATE_USE_SHM=true
common=(--model "$MODEL" --train "$TRAIN" --test "$TEST")
run_arm() {
  python examples/dspine/grpo.py "$2" "${common[@]}" --draft "$DSPINE" \
    --profile "$1" --output "$RUN/$1/$2"
}
printf 'VLLM_USE_V2_MODEL_RUNNER=%s\n' "$VLLM_USE_V2_MODEL_RUNNER"
python examples/dspine/grpo.py cotrain "${common[@]}" --draft "$DSPINE" \
  --profile long --output "$RUN/long/cotrain" --dry-run
```

### Short comparison

Run these checks for `short`. For longer contexts, go straight to [long-context GRPO](#long-context-grpo-on-four-npus).

```bash
for arm in cotrain fixed; do
  python examples/dspine/grpo.py "$arm" "${common[@]}" --draft "$DSPINE" \
    --output "$RUN/smoke/$arm" --steps 2 --no-save
done
```

Check both logs before running the three arms sequentially in the same shell.
Use the same initial actor and `--max-seqs` for each arm.

```bash
for arm in target fixed cotrain; do
  draft=()
  if [[ "$arm" != target ]]; then
    draft=(--draft "$DSPINE")
  fi
  python examples/dspine/grpo.py "$arm" "${common[@]}" "${draft[@]}" \
    --steps 20 --output "$RUN/short/$arm"
done
```

## Long-context GRPO on four NPUs

These profiles use the Qwen3-8B NPU [DFlash](../../examples/run_qwen3-8b_drafter_dflash_vllm_npu.sh)
and [DSpark](../../examples/run_qwen3-8b_drafter_dspark_vllm_npu.sh) examples as references.
Choose one comparison. For a 100-step run, start with the checks below.
For a shorter run, use the [20-step profiles](#four-device-20-step-comparison-at-8704-tokens).
Each check starts from the original models with saving and validation disabled.

```bash
run_arm smoke128 cotrain
run_arm smoke512 cotrain
run_arm smoke512 fixed
```

Check all three logs, including the [four-replica publication checks](#check-before-benchmarking)
for both online runs. Then run the two arms in fresh directories. Each arm trains for 100 RL steps.
The fixed arm updates the actor and keeps the initial draft frozen.

```bash
run_arm long cotrain
run_arm long fixed
```

The long-context profiles use TP=1, SP=1, FSDP2 offload, eager execution
and a default rollout memory fraction of 0.40. The actor uses PPO mini-batch
size 16, dynamic batching, low-variance KL loss with coefficient 0.001, zero
entropy coefficient and no KL reward. Actor, reference and log-probability
micro-batches are set to 10 per device with a dynamic budget of 8,704 tokens.

The online draft uses AdamW with zero warmup and a configured hard sampling
ratio of 0.3. The sampler fills the batch at random when difficulty scores
are unavailable, so the observed share of hard samples can differ.
The reference scripts use different hardware, drafter objectives and
publication settings. Record the profile and actual update counts with results.

### Four-device 20-step comparison at 8,704 tokens

Use the shell setup above. These profiles share the long run's PPO mini-batch
size, token limits, KL loss, learning rates and draft batch size.

```bash
run_arm week20-smoke128 cotrain
run_arm week20-smoke512 cotrain
run_arm week20-smoke512 fixed
```

Inspect the smoke logs for both profiles before starting the two fresh training jobs.

```bash
run_arm week20 cotrain
run_arm week20 fixed
```

## Saving, restarting and evaluation

| Profile | In-loop validation at RL steps | Checkpoints at RL steps |
| --- | --- | --- |
| `short` | Off | Final step unless `--no-save` |
| `smoke128`, `smoke512` and both `week20-smoke*` profiles | Off | Off |
| `long` | 20, 40, 60, 80, 100 | 20, 40, 60, 80, 100 |
| `week20` | 5, 10, 15, 20 | 20 |

- **Actor.** `actor.checkpoint.save_contents=[model]` saves model shards under
  `<output>/actor-checkpoints/global_step_<N>/actor`. These omit optimizer
  state. `trainer.resume_mode=disable` starts each run from the supplied actor.
- **Online draft.** With `save_full_drafter_checkpoint=true` (the default),
  SpeCo also saves a draft checkpoint including optimizer state under
  `<output>/draft-checkpoints/draft_step_<N>`. Both paths use the RL step `N`.
  The launcher sets `resume_trainer_state_from_checkpoint=false` to load only
  the initial draft weights. These settings do not support an exact GRPO
  restart. Standalone resume defaults are unchanged.
- **Evaluation.** The launcher skips validation before training. Each in-loop
  round generates one greedy answer per retained question. Five rounds with
  all 30 AIME questions yield 150 scored responses per arm. Read `timing_s/testing`
  for validation time. Evaluate saved actors separately with target-only
  greedy decoding. Label step 20 of `long` separately from `week20` because
  their validation intervals and teacher schedules differ.

## Synchronous publication and failure handling

Each worker pauses generation and confirms a KV cache reset. The sender
checks that the expected online TP=1 receiver is ready. The transfer uses
contiguous CPU tensors in shared memory, casting floating tensors to BF16
and preserving non-floating dtypes. The receiver rejects stale steps,
loads a complete snapshot and rebuilds its serial tables. The sender checks
the acknowledged step, tensor count and positive revision. Generation resumes
after a second successful cache reset and step update. A
`DSPINE_ASCEND023_DRAFT_COMMITTED` event confirms a local weight load.
The final cache reset and resume can still fail.

Both peers set 300-second ZMQ send and receive timeouts per socket operation
and zero linger. The optional
`actor_rollout_ref.rollout.drafter.training.draft_update_shm_ack_timeout_s`
sets a positive integer timeout in seconds for each sender ACK wait in this
recipe. With this option the sender polls for each ACK and keeps the send
timeout. Neither setting bounds the entire publication. Ray RPCs and cache
resets can still stall. Use a job deadline in the external scheduler for
unattended runs.

If publication fails after pausing, the affected worker stays paused.
Do not retry a partial update or manually resume generation.

1. Preserve the driver and replica logs. Find the first error and compare
   `publish_step`, `revision`, `worker_pid`, `replica_rank`, `tensors` and
   `bridge_probes_changed` across the four workers. The probe count is
   diagnostic. Check for missing acknowledgements and cache reset failures.
2. Stop the failed job and its Ray and vLLM workers through the job launcher.
   Check device PIDs with `npu-smi info` and shared memory with `df -h /dev/shm`.
   A crash may leave shared memory allocated. Reclaim only resources confirmed
   to belong to the stopped job. Avoid cluster-wide cleanup on shared hosts.
3. Restart from the supplied models in a fresh output directory. Check the
   two-step smoke run before starting a longer job.

Asynchronous publication, historical sample replay, LoRA and OPD are outside
this recipe.

## Check before benchmarking

Set `LOG` to a captured console log. Check worker logs separately if the
launcher routes them to different files. With `set -e`, run these searches
in a separate shell so an absent marker cannot interrupt a running script.

```bash
grep -E 'dataset len:|Error processing one of the samples' "$LOG"
grep -E 'DSPINE_ASCEND023_(TARGET_REFRESH|DRAFT_COMMITTED)|generation remains paused|acknowledgement' "$LOG"
```

Check actor refreshes on all four replicas. For `fixed`, expect speculative
proposals on every worker and zero draft publications. For `cotrain`, group
commit records by publication step and replica. To verify consumption,
the external adapter must also log the loaded revision at proposal time.

- **Validation off.** In a two-step online smoke run, check that all four
  replicas propose with the revision published at step 1 during the step 2
  training rollout. The default `short` profile also publishes at step 1.
- **Validation on.** In `long` and `week20`, expect a publication every five
  RL steps. Look for a proposal with the new revision on each replica before
  the next publication. Record request type and RL step in the adapter to
  distinguish training from validation. Without those fields, report only
  observed revision use. Exclude the final publication from checks requiring
  a subsequent training step, leaving 19 eligible revisions for `long` and
  three for `week20`.

For online loss curves, use the leader's `[drafter loss]` entries with
`optimizer_step_total` on the horizontal axis. Multiple optimizer steps can
share one RL step. At a training trigger, `dspine/loss`, `dspine/base_loss`,
`dspine/alignment_loss` and `dspine/refinement_loss` report the objective
and its contributions per real sequence across the updates. Keep these
separate from per-position cross-entropy and the actor's policy loss.
A fixed drafter has no optimizer loss.

Report generated tokens, truncation, tokens per generation second, generation
time, full training time and held-out accuracy separately. Use the same prompt
order and sampling budget for comparisons. A common seed does not force equal
response lengths across decoding methods. Evaluate the initial and final
actors using target-only greedy decoding under the same protocol.
