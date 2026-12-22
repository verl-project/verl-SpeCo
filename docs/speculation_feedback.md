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
Automatic scheduling retains the original three tiers and requires synchronous
single-engine GPU DSpark, TP only, no SpecOPD and vLLM 0.30.0 or later.
Enabling AV passes the request to vLLM. Check engine compatibility separately.

With an active Dynamic K table, GPU MRV2 DSpark prepares all positive K
values through the configured maximum at startup. For example, a table using
only 7, 6 and 4 still requests query widths 2 through 8 for single-base-token
decode. The scheduler continues to use the original table. AV can share
variable-length graphs across widths. Native graph mode, token limits and
explicit capture sizes still apply. Budget for extra startup time and device
memory. Set `capture_all_k: false` to restore native graph planning.

## Collection

TP rank zero seals a window every `metrics_interval` batches with scheduled
drafts, on model version changes, at sleep and on trainer snapshot requests.
Zero disables the metrics hook. A worker retains 64 sealed windows. Trainer RPCs
request newer sequences only. Check `spec_decode/missed_windows` before using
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
feedback boundary. No report is read from disk. Use one synchronous vLLM
GPU MRV2 DSpark engine, TP only, with a positive startup Dynamic K schedule,
profiling enabled and no SpecOPD. A manual startup table also participates
when online publication is explicitly enabled. The AV setting stays fixed.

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
