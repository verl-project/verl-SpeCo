# SpeCo speculation feedback

Last updated: 12/22/2026

Configure the following under `actor_rollout_ref.rollout.drafter` for vLLM DSpark MRV2.

```yaml
workload_aware:
  enabled: true
  dynamic_k: true
  capture_all_k: true
  adaptive_verification: false
  metrics_interval: 128
  profile_interval: 16
```

The master switch defaults to false. Set both policy switches to false and keep
the master switch enabled to measure a fixed-K baseline. Remove explicit engine
schedules and AV overrides for that baseline, as those take precedence.
Automatic scheduling requires GPU MRV2 DSpark, TP only (DP=PP=1), no SpecOPD
and vLLM 0.30.0 or later. Sync uses a single engine and the training batch
size times rollout.n. V1 `colocate_async` and `separate_async` use the
per-engine max_num_seqs as their startup load estimate. Colocated TP replicas
share the trainer pool. Separate replicas use rollout.nnodes and
rollout.n_gpus_per_node. The same initial table covers each replica.

For V1 async, set `workload_aware.enabled=true` and
`workload_aware.optimizer.enabled=true`. Use rollout.enforce_eager=false
to test graph capture. With capacity 8 and K=7 the table is
`[[1,1,7],[2,3,6],[4,8,4]]`. Explicit schedules still take precedence.
The default optimizer publication mode is recommend. Set
`workload_aware.optimizer.publication=online` for per-replica trials.
Each worker retains separate evidence, policy versions and cooldowns.
The trainer polls one outstanding snapshot group for up to 50 ms per step.
A late result reports `spec_decode/snapshot_pending` until collected.
`spec_decode/snapshot_step` identifies the request step used for warmup.
A pending final result may not be consumed. Check
`speculation_optimizer/recommend_only` and the probe/hold/recommend counts.
Enabling AV passes the request to vLLM. Check engine compatibility separately.

With an active Dynamic K table, GPU MRV2 DSpark prepares all positive K
values through the configured maximum at startup. For example, a table using
only 7, 6 and 4 still requests query widths 2 through 8 for single-base-token
decode. The scheduler continues to use the original table. AV can share
variable-length graphs across widths. Native graph mode, token limits and
explicit capture sizes still apply. Budget for extra startup time and device
memory. Set `capture_all_k: false` to restore native graph planning.

## Collection

TP rank zero reduces local counters every `metrics_interval` draft batches
and at sleep. Zero disables the hook. Counters and histograms accumulate by
batch size, proposal cap and layout within one version. A version change or
Trainer snapshot seals the aggregate. The next cursor acknowledges delivery
and frees consumed snapshots. Retries reuse the same sequence. The 64-entry
limit applies to unacknowledged snapshots, not local reductions. Optimizer
history counts sealed aggregates. A sequence gap discards incomplete evidence
and blocks new trials. See `speculation_optimizer/skip_reason/*` for decisions. Check `spec_decode/missed_windows` before using
the results. After a restart the worker receives a fresh ID.

Legacy and V1 trainers forward numeric values to their configured tracking
backend. The controller keeps the latest observations split by worker,
actor sync count, draft revision, policy revision, batch size, known proposal
limit and mixed batches. Policy revision defaults to zero for the startup table.
Actor sync count is worker-local and does not identify an RL step.
The training scheduler stores execution feedback separately from quality inputs.

## Reading spec_decode metrics

| Field | Meaning |
|---|---|
| `planned_k_histogram/j` | Requests in batches with a known common proposal limit j from the previous round |
| `scheduled_k_histogram/j` | Requests with j scheduled candidates before verification |
| `verify_k_histogram/j`, `accepted_k_histogram/j` | Actual verified and accepted draft counts, including zero |
| `verify_k_p90`, `verify_k_p95` | Nearest-rank quantiles from merged request counts |
| `cap_hit_rate` | Fraction of fully scheduled requests reaching their known proposal limit |
| `effective_output_tokens` | Sampler output count in observed batches, including correction or bonus tokens, before any frontend truncation |
| `round_time_ms` | Mean sampled device-event span from execute_model to sample_tokens completion |
| `ms_per_output_token` | Total sampled milliseconds divided by outputs from those same rounds |
| `timing_coverage` | Timed rounds divided by observed draft batches |

The same metrics under `bs_le_64/`, for example, cover 33–64 active requests.
Missing limits, layouts or timing samples leave dependent metrics unavailable.
Check `invalid_layout_rows` and `mixed_steps` before comparing windows.
Setting `profile_interval` to zero disables timing only. Device spans can include
instrumentation and overlapping work. Compare end-to-end generation and step
times separately. Only online publication can change the running schedule.

## P2 schedule recommendations

Under `actor_rollout_ref.rollout.drafter`, enable the following options. Set
`adaptive_verification` to false to collect a standard-verification baseline.

```yaml
workload_aware:
  enabled: true
  dynamic_k: true
  adaptive_verification: true
  capture_all_k: true
  metrics_interval: 128
  profile_interval: 16
  optimizer:
    enabled: true
    mode: auto
    publication: recommend
    save_json: false
    history_windows: 32
    min_samples: 256
    min_timed_rounds: 8
    verification_quantile: 0.95
    output_retention: 0.98
    cap_hit_threshold: 0.8
    min_improvement: 0.03
```

The optimizer defaults to disabled. Search trainer logs for
`[SpeculationOptimizer]`. Set `optimizer.save_json: true` to additionally write
`trainer.default_local_dir/speculation_recommendations.json`. Existing files
are left untouched when saving is disabled. Check the step and worker IDs.
Each worker has its own recommendation. In recommend mode the scheduler
keeps its initial table.

* **hold** keeps current settings. The optimizer excludes mixed prefill, unknown
  limits, truncated proposals and inconsistent histograms. Samples must match
  the exact verification batch size B and K. A change in model revisions,
  policy, engine configuration or a sequence gap resets the evidence window.
* **probe** provides a candidate table to benchmark. In `auto` mode the worker's
  actual AV manager selects the method. With AV, use the nearest-rank P95 of
  verified lengths, floored at one. Without AV, select the smallest k for which
  the sum of 1 + min(accepted, k) retains 98% of observed advancement. This
  assumes comparable linear prefixes. When the current limit binds frequently,
  suggest probing maximum K. With AV disabled, use the fully accepted fraction
  for that test because every scheduled position is verified.
* **recommend** requires at least two measured K values at the same B, with
  sufficient samples and timed rounds for both. Compare total sampled device
  milliseconds divided by output tokens in those rounds. A new K must improve
  this cost by at least 3%. `measured_region_gain` covers only changed rows,
  weighted by baseline output volume. It does not predict training-step speedup.

`current`, `candidate` and `recommended` are inclusive [first B, last B, K]
tables. The candidate may combine probes and measured changes. Only measured
changes enter the recommended table. Untested B values keep the current K.
The optimizer searches all observed positive K values, merges adjacent equal
intervals and allows non-monotonic schedules. No unseen cost is inferred from
graph availability. With only one K observed per B, expect probes or holds.
For a candidate outside the current graph set, verify support before a new run.

## P3 online trials

In the preceding configuration, replace the optimizer block with the following.

```yaml
optimizer:
  enabled: true
  publication: online
  save_json: false
  allow_probes: true
  trial_steps: 3
  cooldown_steps: 5
  min_improvement: 0.03
  max_regression: 0.05
```

The publisher consumes the controller's in-memory result at the Trainer
feedback boundary. No report is read from disk. Use one sync engine or
V1 async replicas running GPU MRV2 DSpark, TP only, with a positive startup Dynamic K schedule,
profiling enabled and no SpecOPD. A manual startup table also participates
when online publication is explicitly enabled. The AV setting stays fixed.

### V1 async delivery

Each replica has at most one outstanding Ray update. The trainer polls for
acknowledgement without waiting for generation to stop. The server allows
up to five seconds for natural idle, then rechecks admission and EngineCore.
A busy replica may defer updates indefinitely under sustained load. No active
request is aborted. On busy, a new proposal requires fresh evidence and a
pending rollback retries on a later step. A trial starts on acknowledgement.
Pre-change snapshots cannot confirm a trial. During V1 cleanup after request
drain, unresolved trials are restored. An ambiguous acknowledgement or
unverified restoration raises a publication error.

Look for `speculation_optimizer/worker_<id>/publication_pending`,
`trial_started`, `observing`, `confirmed`, `rollback_pending` and `rolled_back`.
The single-worker case also exposes the original unprefixed decision keys.

Each trial changes one exact batch size with a measured baseline. Measured
improvements take priority. Set `allow_probes: false` to skip exploratory
changes. At idle, EngineCore checks the expected table and revision, verifies
the requested graph on each TP rank, swaps the dense lookup, and checks the
worker acknowledgements and scheduler readback. A busy engine defers a change.
Partial failures restore the old table. An ambiguous commit raises a publication
error. Rollback advances the policy version so the trial and restored baseline
remain distinct.

The trial compares sampled milliseconds per output token at the changed B.
When model revisions change, the median cost ratio on unchanged comparable
B/K pairs serves as a drift adjustment. Without controls, the result remains
inconclusive. A regression of at least 5% triggers early rollback. At the
deadline an improvement of at least 3% confirms the change. Insufficient
evidence or smaller gains restore the old schedule. The cooldown follows
confirmation or rollback. Check `[SpeculationPublisher]` and
`speculation_optimizer/` metrics for decisions. This is a local performance
test. Verify end-to-end training speed and quality separately.

Trial state and active overrides are process-local. A fresh engine and Trainer
start from the configured schedule. The diagnostic JSON is not a checkpoint.

## Lightweight cost checks

With the optimizer enabled, `optimizer.robust_cost` defaults to true. Toggle
it off for a matched legacy-cost run. Use the same profile interval and
workload for comparisons. Worker and trainer should run matching code.

Every local reduction with positive timed output contributes one cost
observation per B/K and layout. CPU-only Welford summaries in bounded sparse
logarithmic bins retain counts, means, squared deviations, total time and
outputs. Counts and variance are merged over comparable model and policy
versions. Median and MAD are approximated from bin means. No additional
device events, forward passes, synchronization or RPC calls are requested.
The snapshot payload grows with occupied bins.

Defaults require five inlier windows (`min_cost_windows`) and at least 80%
retention. The cutoff is `outlier_threshold=3.5` times the larger of scaled
MAD and 5% of median cost. The inlier price is total inlier milliseconds
divided by inlier output tokens. Both relative scaled MAD and the relative
raw-to-inlier price difference must be within `max_cost_dispersion=0.25`.
Sparse or unstable baselines cannot start a trial. Check the window counts
before increasing the reduction interval or lowering the sampling rate.

When actor or drafter versions change, require `min_control_groups=3`
unchanged, stable B/K groups from the same worker. Reject large changes
in AV mean verification length. Use a weighted median cost ratio favoring
nearby batch sizes and more windows. Dispersed controls and uncertain gains
can extend a trial within the existing limit. Confirmation requires adjusted
gain minus a heuristic noise margin to clear the configured gain threshold.
This margin is not a statistical confidence interval. Stable regressions
retain the early rollback path. A uniform slowdown across all baseline
windows may remain undetected.

* `spec_decode/cost_worker_ms` sums CPU accumulation time in this delivery.
* `speculation_optimizer/cost_eval_ms` sums distribution evaluation time.
  `decision_eval_ms` measures the trial comparison. These are component
  timers, not end-to-end overhead. On async replicas inspect worker keys.
* Inspect `cost_windows`, `cost_outliers`, `unstable_buckets`, baseline and
  trial window counts and variances, `raw_gain`, `control_count`,
  `control_ratio`, `control_dispersion`, `adjusted_gain` and `gain_margin`.
  Missing controls do not produce an adjusted gain. Uncertain trials expose
  `extension_reason/*` or `rollback_reason/*`.

## Load-aware trial selection

For each exact batch size, divide sampled GPU milliseconds at the current K
by the sum across eligible current-policy buckets. Rank measured changes by
this time share times predicted relative gain. Rank probes separately by
time share after measured changes. When available, graph masks exclude
uncovered (B, K) pairs before ranking. TP validation still runs at commit.

A measured candidate from cooldown can be reconsidered at the first eligible
step with matching worker, model versions, policy, schedule and AV mode.
Check current baseline cost, graph availability and gain again before use.
A version change invalidates saved measurements.

The following defaults apply independently to each publisher.

* `probe_window_steps=10` and `max_probes=2` bound acknowledged exploration
  starts. Regression halves this allowance (minimum one) for a window.
  Confirmation clears the penalty. Measured improvements bypass this budget.
* `failure_backoff_steps=4` skips a failed B/old K/new K/AV choice for two
  steps on inconclusive evidence, four on insufficient gain and eight on
  regression. Consecutive failures double the delay up to eight times.
* `max_trial_extension=2` permits two extra steps only for under-sampled
  trials with fresh feedback. Finalization and early regression take priority.

Inspect `speculation_optimizer/time_share`, `is_probe`, `graph_filtered`,
`deferred_recommendations`, `trial_extended`, and `skip_reason/candidate_backoff`
or `skip_reason/probe_budget`. Keep workloads identical when comparing runs.

For a separate confidence-training experiment, the three Qwen3 4B GPU
scripts accept `SPECO_CONFIDENCE_ALPHA` (default 0.0). A positive value sets
both head and loss weights. Use compatible confidence-head checkpoints and
check loaded weights and training loss. This does not change the AV switch.
Both trainer paths release reachable DataLoader workers before Ray teardown.
A persistent SIGKILL still warrants checking host and container memory logs.

## Long-run diagnostics

With `optimizer.warmup_steps: 0` (default), the first valid step counts toward
the baseline. With three consecutive valid steps, auto can publish a trial
after step 3 for use in step 4. A positive warmup excludes those initial steps
from optimization, JSON export and publication while metrics and cursors advance.

* `[SpeculationPublisher]` logs both tables, measured costs in ms/output token
  and gain when available. Check `speculation_optimizer/rollback_reason/<reason>`.
  Missing feedback, insufficient samples and missing controls do not prove a slowdown.
* `spec_decode/planned_k_<K>/` groups rows with a known common proposal cap.
  Clip and acceptance rates use scheduled drafts as denominator. Verification
  efficiency uses verified drafts. Compare verification histograms within K.
* Compare `spec_decode/av_active`, `spec_decode/confidence_loss_enabled` and
  training-side `confidence_pred_mean` when confidence targets exist. The latter
  does not measure serving confidence. `[DSparkConfidence]` counts named head
  parameters loaded during IPC updates without comparing weight values.
* The first runtime snapshot checks graph dispatch for batch sizes 1 through
  max_num_seqs per K on the reporting rank without LoRA. Publication still
  checks all TP ranks.

## Diagnostics at reporting boundaries

With verification metrics enabled, each nonempty worker snapshot carries one
diagnostic sample from the reporting TP rank. No extra RPC or decode callback
is required. For multiple workers, keys include `worker_<id>/` after the prefix.

* `spec_diag/policy_version` is the worker version at collection time. Compare
  it with the version in the decode rows and the later publication acknowledgement.
  Async reports can refer to an earlier `spec_decode/snapshot_step`.
* `spec_diag/{timings,details,pending,history}_{before,after}` counts event pairs,
  detail buckets, pending aggregates and retained windows around snapshot flush
  and cursor acknowledgement. Nonzero history is expected until acknowledged.
  `pending_caps` and `graphs` count retained request limits and captured graphs.
* `spec_diag/snapshot_ms` times local snapshot collection. `gpu_query_ms` measures
  the separate GPU query, including first-use initialization. Allocator readings
  `allocated_mib` and `reserved_mib` are process-local. With a UUID-matched NVML
  handle (`nvml_available=1`), supported device readings include `sm_mhz`,
  `temperature_c`, `power_w`, `gpu_util_pct` and `device_used_mib`. Missing readings
  are omitted. Boundary samples can reflect idle or sleeping GPUs and cannot
  establish peak load, throttling or interference during generation.
* `speculation_optimizer/publication_wait_ms` measures server admission time.
  `publication_core_ms` measures the EngineCore call including TP checks.
  A busy attempt can have only a wait time. These exclude trainer RPC transit
  and async polling delay. `publication_rollback` indicates the requested
  direction and `publication_applied` indicates successful application.

## P6–P8 interval policy

Select a preset under `actor_rollout_ref.rollout.drafter.workload_aware`.
Omitting `strategy` preserves the individual legacy switches and the original
single-BS optimizer. Explicit presets take precedence over optimizer.enabled and
optimizer.publication. No JSON output is required.

```yaml
workload_aware:
  enabled: true
  strategy: auto
  # Optional starting table for max_num_seqs=256 and Kmax >= 7
  # matrix: [[1, 8, 7], [9, 32, 6], [33, 256, 4]]
```

| Preset | Behavior |
| --- | --- |
| static | Keep the table, select K per round, disable verification metrics |
| observe | Return verification and device metrics only |
| recommend | Report an unvalidated interval candidate, no publication |
| auto | Run bounded trials and confirm or restore the previous table |

Default presets sample timing every 8 rounds and flush every 128 rounds.
The legacy timing default remains 16. Explicit interval overrides are honored
except in static mode. A manual matrix must use contiguous inclusive rows from
one through engine capacity. Do not also configure a native schedule override.
A zero K tier opts the table out of online interval trials. AV remains optional.

### Decision and timing boundaries

Each engine starts with up to two calibration probes. The controller compares
recent distributions, matched acceptance, verification, cap hits and costs over
three observations. Sustained changes allow early reevaluation. Otherwise
recheck after 5, 10, 20, then 40 feedback ticks. Existing cooldown, probe
budget and failure backoff still apply. Only the most recent eligible frame per
worker from a reporting boundary is scored. Exact per-token prices expire on
model revision. Without AV, execution time per round may be reused for the
same worker, BS and K within the configured history. Drift, graph changes and
expiry invalidate cached shapes. Current acceptance histograms price shorter
prefixes. For larger K, only full-prefix hits can contribute extra tokens.
The optional `fixed_max_shape_low/high` bounds assume unchanged round costs. The trigger and trial retain separate bounded
summaries. No new per-token hooks or per-round RPCs are required.

Within each existing K tier the planner groups BS by powers of two, starting
with 1–8. It clips to observed endpoints and may split a dominant region to
leave controls. Every changed BS must pass runtime graph checks. Adjacent K
probes use load share, acceptance, AV clipping, saturation and recent outcomes.
A candidate is exploratory. Historical gains affect ranking for at most 40
observations and never authorize a commit by themselves.

Each trial compares matched BS costs per timed output token with the pretrial
snapshot. Require at least 60% matched target baseline time and at least two
distinct matched control BS values, including after AV compatibility filtering.
Three or more controls use the capped weighted median ratio across BS. A pair must agree within
the local improvement threshold and uses the smaller ratio with a safety margin.
Without normalized Gen timing, a pair cannot increase the apparent benefit.
A single control never suffices, even with many timed rounds.

For synchronous auto trials, require Gen time, Step time and Gen time per token
in the baseline. Compare each against its baseline median. Include slowest
student decode time when available. Two successive observations at
or above max_regression veto a trial. Positive median regression or insufficient
follow-up readings block confirmation. Async workers never use unrelated trainer
wall times. Their cost comparisons remain proxies.

Pool histograms by request before computing the AV verification quantile and
its successor or the non-AV prefix retention hint. For non-AV K >= 6 include
a half-width probe and a midpoint refinement alongside adjacent K. Rank unknown
reductions using concurrency, width reduction and prefix loss. Treat these
estimates as exploratory. The second calibration favors another untested
interval with at least half the top candidate's priority.

A reporting step without valid evidence
cannot vote. The decision uses median corrected gains and median absolute
deviations. The default local floor is 3% and the estimated net floor is 1.5%.
The latter projects matched time savings from the sampling interval, deducts
measured snapshot, device and server publication costs, and uses the larger
of projected execution time and available synchronous Gen time as a denominator.
Async and multi-window reports use a decode proxy. These estimates omit
unmeasured costs and do not establish end-to-end speedup. Compare repeated
static, observe and auto runs at comparable output volume and quality.

Inspect `speculation_optimizer/trigger/*`, `candidate_bs_min/max`,
`target_bs_min/max`, `trial_valid_windows`, `control_count`, `adjusted_gain`,
`estimated_net_gain`, `net_gain_floor`, `gen_time_available`, and rollback
reasons. An engine can retain its initial schedule if evidence is insufficient.
Async acknowledgements are per replica. After two busy replies or on rollback,
the policy gate can defer new requests for up to five seconds while outstanding
requests finish. This does not reopen a closed weight-sync gate. Busy engines
still reject in-flight schedule changes.

### Ascend

The native DSpark MRV2 contract requires vLLM >= 0.30, a compatible
vllm-ascend runner, a Dynamic K schema, actual scheduler lookup and proposal
caps, and one TP engine per replica with DP=PP=1. The worker binds the NPU
runner directly and uses device events and optional torch.npu readings.
Graph mode needs native dispatch and graph readback on all ranks. The common
query-length hook is used where available. Legacy CUDA-only capture hooks
are skipped on Ascend. Explicit NPU eager mode needs no graph preflight.
Missing schema, metrics, caps, coverage or a busy scheduler can prevent
optimization. Validate actual cap changes, timing coverage, AV availability
and restoration on the deployed backend before relying on auto mode.


### Adaptive interval evaluation

Automatic Dynamic K starts with a single scheduler row covering the engine
capacity at maximum K, e.g. `[[1, 256, 7]]` for 256 slots and K=7. Explicit
matrices take precedence. Graph capture is independent of the initial lookup.

After warmup, auto and recommend collect `optimizer.baseline_steps` consecutive
snapshots (default 3). A sequence gap, changed policy, schedule, AV mode,
capacity, maximum K or sampling interval starts a new baseline. Each BS must
appear in the latest snapshot and a majority of the window. Cost, timed load,
gen per token and tail latency use medians. Model revisions may advance during
training. Inspect `speculation_optimizer/baseline_model_pairs` to detect this.

Candidate scores divide projected savings by the full generation duration
(or sampled execution time if larger). For unmeasured increases without AV,
the screening estimate assumes unchanged round cost and prefix acceptance.
It credits at most one extra output token per additional draft position.
`unprofitable_candidates` counts rejections below the 1.5% gain floor.
`fixed_max_supported` indicates graph eligibility. `fixed_max_gain` is absent
when any observed changed BS lacks a recent price for the same model pair.
A favorable fixed maximum is tested one supported interval at a time so
unchanged BS remain available for comparison.

Controls use a weighted median with capped weights based on timed rounds
and baseline time. If normalized gen improves by at least `max_regression`
but local gain is inconclusive, `extension_reason/conflicting_gain` identifies
additional observations up to `max_trial_extension`. An unresolved conflict
restores the old schedule. Repeated gen or tail regressions retain their veto.


### Reading Gen and Step savings

For jobs up to `short_run_steps` (20 by default), the cooldown is capped at
`short_cooldown_steps` (2). Set the run threshold to zero to disable this cap.
With a known horizon the controller subtracts monitoring, two switches at the
last measured cost (zero until observed), and a trial regression reserve from
projected savings. A nonpositive projection skips the probe. The logged
`projected_remaining_net_s` uses a heuristic when a measured price is missing.

Only matched valid windows contribute to confirmation. Gen and Step must both
save time in aggregate versus repeating their baseline medians. A Step saving
must also exceed the measured switch cost. Unmatched windows can still veto a
trial after repeated regressions. Async feedback does not claim trainer savings.

Under `speculation_optimizer/`, `gen_observed_gain` and `step_observed_gain`
are fractions (positive means faster). The corresponding `*_observed_saved_s`
sum differences over valid trial steps. These are local before/after comparisons.
`total_gen_s`, `total_step_s` and `timed_steps` accumulate reported sync timings
in this trainer process. Check the count for gaps, including after a restart.

For a complete comparison use the same initial weights, data order, seed,
hardware, graph coverage, sampling interval and training length in two runs.
Use K=7, no explicit matrix, workload awareness enabled and strategy `observe`
for the fixed baseline, then `auto` for the trial. A three-step smoke run is
too short. Use 20 or more steps and separate output directories. Compare all
steps including failed probes and cooldowns with the following command.

```bash
uv run --no-sync python tools/compare_speculation_time.py fixed7.log auto.log
```

A ZIP with one log is also accepted. Verify output volume and response quality.
Step already includes Gen. Do not add the two savings together.


### Adaptive verification trials

With AV enabled the baseline pools complete request histograms over comparable
snapshots, including zero verification. The verification quantile sets a lower
bound on downward probes. At 80% cap pressure only larger caps are considered.
Skip reductions saving under 5% of verified slots or losing over 2% of expected
output advancement. These are prefix estimates. AV can redistribute budgets.

For timed pure decode, device query offsets give the actual unpadded position
count. The worker transfers the sampled counts with the normal histogram flush.
Cache round time by worker, batch size, proposal cap and position count. Matching
the projected average shape is a ranking estimate, not a measurement of the
counterfactual distribution. Missing prices permit only budgeted probes and
produce no projected savings. Trial validation compares verification distributions
at their common cap and excludes excessive total variation. Gen and Step gates
still apply. Inspect zero_verify_ratio, rounds_per_1k_tokens, wasted_verify_tokens,
av_drifted_bs, cap_pressure, advance_loss and verification_saving.

For a separate confidence experiment, keep AV enabled and strategy observe,
with the same confidence-head checkpoint, sampling method and training inputs.
Compare SPECO_CONFIDENCE_ALPHA=0 and SPECO_CONFIDENCE_ALPHA=0.1 in the
DSpark MRV2 sync example, overriding trainer.total_training_steps=20 and
using separate output directories. The second value is an experimental weight.
Set dspark_confidence_target_mode to greedy for greedy proposals or probabilistic
for sampled proposals. The training confidence_calibration_bias is weighted
mean prediction minus target, not an online acceptance measurement. It is
available only when confidence loss has valid tokens. Compare overall Gen,
Step, output volume and quality before selecting a weight.
