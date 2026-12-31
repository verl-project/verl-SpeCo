# Dynamic K and Adaptive Verification in verl-SpeCo

Last updated: 2026-12-29

This guide covers Dynamic K and Adaptive Verification for verl-SpeCo rollouts
using native DSpark on the vLLM V2 model runner (MRV2). It explains how to
configure both features and measure their impact on generation and training
step time.

## How it works

| Feature | Scope | What it controls |
| --- | --- | --- |
| Dynamic K | Per rollout engine, by batch-size range | The upper limit on speculative width for the current batch |
| Adaptive Verification | Per request, inside the rollout engine | The draft prefix length sent to the target model for verification, based on DSpark confidence |
| verl online optimizer | Training-side rollout feedback | The batch-size-to-K schedule published to the rollout engine |

When both features are enabled, Dynamic K sets the batch-level limit and
Adaptive Verification can shorten the verified prefix for individual requests.
Batch size (BS) refers to the batch scheduled by the rollout engine.

Each schedule row is an inclusive range, `[min_bs, max_bs, k]`. The rows must
cover BS=1 through `max_num_seqs` without gaps or overlaps. For capacity 256 and
maximum K=7, an explicit initial schedule is `[[1,256,7]]`. If the optimizer
later selects K=3 for BS 249–256, the schedule becomes
`[[1,248,7],[249,256,3]]`. Feedback and execution graph coverage determine the
actual boundaries and publication step. When an explicit schedule is omitted,
the startup policy supplies the initial schedule.

## Online optimization

1. **Collect comparable feedback.** Workers record sampled execution time,
   verification and acceptance lengths, and effective output tokens by actual
   BS, K, and execution shape. The first valid training step can contribute
   data. Publication requires enough samples, timings, and controls.
2. **Build range and K candidates.** Within each current schedule range, the
   optimizer groups observed batch sizes into buckets such as 1–8, 9–16,
   17–32, and 33–64. Observed batch sizes determine the candidate endpoints.
   Execution graph coverage can split a candidate further. Sample counts,
   timed rounds, share of execution time, and control coverage determine
   eligibility.
3. **Estimate the benefit.** Dynamic K uses acceptance lengths to propose
   values and evaluates execution cost and effective token progress. With
   Adaptive Verification enabled, the optimizer aggregates verification and
   acceptance histograms, uses a verification length quantile to guide the
   search, and checks how often requests hit the cap. It weighs verification
   savings against potential loss of token progress. Historical execution
   shape costs and current model acceptance statistics are tracked separately.
4. **Publish and monitor.** Measured improvements in disjoint ranges can be
   published together. For candidates without measured costs, the optimizer
   probes one range at a time. Asynchronous training tracks publication and
   acknowledgement per rollout replica. After publication, matched samples
   are used to monitor the affected ranges and end-to-end timing. A range
   with insufficient feedback can stay under observation while another
   eligible range changes. A safety rollback restores the affected range
   while preserving changes in other ranges.

Publication and benefit confirmation are separate events. Check generation
time and total training step time as well as verification counts and K.

Routine rollback uses matched interval cost per effective output token. The
token-normalized generation guard also requires matched observations. Raw
generation, step, and student decode durations can rise when a rollout has
longer samples. They remain available for end-to-end confirmation and act as
an emergency rollback guard if two consecutive observations each exceed the
baseline by at least the larger of 30% and three times `max_regression`.

## Usage

Add these Hydra overrides to an existing
[DSpark MRV2 launch script](../examples/dspark_mrv2/). This example uses
a capacity of 256 and a maximum speculative width of 7. Adjust the schedule
endpoint and K for other limits.

### Use a manually configured schedule

To serve a fixed batch-size-to-K schedule, use `strategy=static`. In this
example, the engine uses K=7 for BS 1–248 and K=3 for BS 249–256.

```bash
actor_rollout_ref.rollout.max_num_seqs=256 \
actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7 \
actor_rollout_ref.rollout.drafter.workload_aware.enabled=true \
actor_rollout_ref.rollout.drafter.workload_aware.strategy=static \
actor_rollout_ref.rollout.drafter.workload_aware.dynamic_k=true \
actor_rollout_ref.rollout.drafter.workload_aware.adaptive_verification=false \
'actor_rollout_ref.rollout.drafter.workload_aware.matrix=[[1,248,7],[249,256,3]]'
```

With `static`, the engine still selects K by batch size, and the schedule
stays fixed throughout the run. To start from the same schedule and allow
online updates, change `strategy` to `auto`. The optimizer then treats the
manual schedule as its starting point.

### Dynamic K

```bash
actor_rollout_ref.rollout.max_num_seqs=256 \
actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7 \
actor_rollout_ref.rollout.drafter.workload_aware.enabled=true \
actor_rollout_ref.rollout.drafter.workload_aware.strategy=auto \
actor_rollout_ref.rollout.drafter.workload_aware.dynamic_k=true \
actor_rollout_ref.rollout.drafter.workload_aware.adaptive_verification=false \
'actor_rollout_ref.rollout.drafter.workload_aware.matrix=[[1,256,7]]'
```

### Dynamic K with Adaptive Verification

Use the same overrides and set the following value to `true`. The schedule
continues to set the K limit for each batch-size range.

```bash
actor_rollout_ref.rollout.drafter.workload_aware.adaptive_verification=true
```

If the launch script explicitly sets `enable_adaptive_verification` in
`drafter.vllm.speculative_config_overrides`, align it with the experiment.
Configure the initial schedule in one place. Setting both
`workload_aware.matrix` and the vLLM
`num_speculative_tokens_per_batch_size` override causes a startup error.

| `strategy` | Behavior |
| --- | --- |
| `static` | Use the startup schedule and disable feedback and optimization. For a fixed-K baseline, use a single range and disable Adaptive Verification. |
| `observe` | Collect feedback while serving the startup schedule. |
| `recommend` | Collect feedback and recommend changes while serving the startup schedule. |
| `auto` | Continually evaluate valid feedback and publish eligible changes. |

`auto` and `recommend` require positive `profile_interval` and
`metrics_interval` values. With an explicit strategy and the default
`profile_interval`, timing is sampled every eight batches. On GPU MRV2
DSpark, `capture_all_k=true` can prepare execution graphs for K=1 through
the maximum K. Candidates still need to pass the graph coverage checks.

### Compatibility

- Automatic Dynamic K requires native MRV2 DSpark, vLLM 0.30.0 or later,
  compatible speculative decoding configuration fields, and SpecOPD disabled.
  The capability check recognizes DSPARK and DSV4_DSPARK.
- Synchronous training and v1 trainer colocate/separate asynchronous modes
  are eligible when the topology and runtime capability checks pass.
  The v1 trainer is the training-side component. MRV2 refers to the vLLM
  execution-side model runner.
- On Ascend, the installed runtime must expose the relevant Dynamic K and
  Adaptive Verification fields. For Adaptive Verification alone, see the
  [Ascend launch example](../examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_vllm_npu.sh).
  The combined mode also depends on runtime schedule updates and execution
  graph coverage.

## Evaluate an experiment

Run three configurations with the same hardware, launch template, models,
seed, data, sampling settings, resource limits, and graph preparation policy.

| Run | Strategy | Initial schedule | Adaptive Verification |
| --- | --- | --- | --- |
| Fixed K | `static` | `[[1,256,7]]` | Off |
| Dynamic K | `auto` | `[[1,256,7]]` | Off |
| Dynamic K with Adaptive Verification | `auto` | `[[1,256,7]]` | On |

Start with a short run to check publication and feedback. Then compare total
generation time and total step time over the same number of steps. Include
steps with exploration, publication, and rollback. Check generated token
counts and response lengths to assess whether the runs did comparable work.
Extend the runs if the new schedule serves only a few steps. Comparing
Dynamic K with and without Adaptive Verification shows the incremental
end-to-end effect of enabling Adaptive Verification.

Use `speculation_optimizer/trial_started` to identify publication. Check
`policy_version` and the serving schedule to verify that subsequent
rollouts used the new policy. `speculation_optimizer/confirmed` indicates
benefit confirmation, and `speculation_optimizer/rolled_back` indicates
a safety rollback. Enable `workload_aware.detailed_metrics=true` temporarily
to investigate sample coverage, graph coverage, or verification lengths.
Use the same logging settings across timed runs.
