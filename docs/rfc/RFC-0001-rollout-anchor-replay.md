# RFC-0001: Rollout Anchor Replay (RAR) for DSpark Co-Training

- Status: Draft
- Authors: verl-SpeCo maintainers
- Created: 2026-12-06
- Last updated: 2026-12-12
- Target release: TBD (post v0.2.1)
- Duplicate-work check: completed via public API + web (see §14); re-run with `gh`
  once `GITHUB_TOKEN` is valid.
- Related: `docs/drafter_scheduler.md`, `docs/adaptive_drafter_schedule.md`

---

## 1. Summary

Add **Rollout Anchor Replay (RAR)** as a standalone training option for the DSpark
drafter. RAR records, during rollout, the exact draft-block anchor positions where
speculative decoding actually occurred, and samples *training* anchor positions
exclusively (or mostly) from that recorded set, instead of uniformly across the
sequence. The supervision objective stays the **standard DSpark block loss**; only
the *anchor sampling distribution* changes.

This addresses the distribution mismatch described by MiniMax Forge V2: draft
tokens are rejected disproportionately at high-entropy positions, so rollout
anchors are skewed; uniform anchor sampling wastes supervision budget on easy,
low-entropy positions.

This RFC is **Route B**: decouple anchor replay from the existing Draft-OPD
objective so that RAR can be used with the vanilla DSpark loss.

---

## 2. Motivation

### 2.1 Problem

Naive online co-training of the drafter (update weights every RL step, sync to
rollout) does not reliably stop expected-acceptance-length (EAL) decay, because
the *anchor distribution* used for drafter training does not match the anchor
distribution seen during speculative rollout:

- During rollout, a draft block starts at the last committed token. When the
  target rejects a draft at a high-entropy position, the next block starts there.
- Real rollout anchors therefore cluster near rejection / high-entropy points and
  are heavily skewed.
- Uniformly sampling anchors over the full sequence spends most of the anchor
  budget on low-entropy, already-easy positions.

### 2.2 Current state in verl-SpeCo

- Co-training, collect → train → publish, sync / Bubble / V1 async: implemented.
- Anchor sampling for DSpark/DFlash: **uniform random** over valid positions
  (`verl_speco/backends/dspark_trainer_backend.py:235` `_sample_anchor_positions`).
- A **verification trace** exists and is captured on the vLLM path
  (`verl_speco/integration/verify_trace.py`, hooked in
  `verl_speco/integration/vllm_runtime.py:3149`).
- A trace-based **anchor planner** already exists, but only inside the
  **Draft-OPD** objective
  (`verl_speco/backends/drafter_opd.py:81` `DraftOPDObjective.plan`,
  planners `random|trace|mixed`). Draft-OPD also replaces the loss with a
  verification-aware prefix-survival TV objective
  (`drafter_opd.py:149`), which is not the vanilla DSpark loss.

### 2.3 Gap

There is no way to get "replay rollout anchors" while keeping the standard
DSpark loss. RAR is currently only reachable as a by-product of Draft-OPD.
This RFC makes anchor replay a first-class, independently toggleable behavior.

---

## 3. Goals

- G1: Enable training anchors to be drawn from recorded rollout anchors
  (`planner=trace`), or a mix of recorded + uniform (`planner=mixed`), with the
  **standard DSpark block loss unchanged**.
- G2: Make trace capture independently enableable (not gated behind
  `drafter_opd.enable`).
- G3: Preserve fail-closed behavior: malformed or missing evidence must not
  silently change the anchor policy unless explicitly configured.
- G4: Keep the `import verl only` contract: **no verl source modifications**.

## 4. Non-Goals

- N1: Engine-native "first failed position" reporting. RAR uses the existing
  count-based reconstruction (`accepted = len(sampled)-1`, contiguous-prefix
  assumption). We do not change vLLM/SGLang engines.
- N2: SGLang trace capture. SGLang currently exposes only aggregate counters
  (`verl_speco/integration/sglang_runtime.py:138`); per-step capture is a
  separate effort. RAR is vLLM-only in this RFC.
- N3: New loss terms. RAR does not add rejection weighting or distillation; it
  only changes which anchors are sampled. (Draft-OPD remains the place for
  verification-aware losses.)
- N4: Scheduler changes. The collect→train→publish lifecycle is unchanged.

---

## 5. Definitions

- **Anchor**: the last committed token position from which a speculative draft
  block is proposed. `anchor = prompt_len + committed_before - 1` (verified in
  `verify_trace.py:52`).
- **Trace step**: one verification round. Fields: `anchor`, `commit`, `drafts`,
  `accepted`, `raw_generated`, `truncated` (`verify_trace.py:52`).
- **accepted / visible / reject**: reconstruction per anchor:
  `accepted = raw_generated - 1`; `visible = min(commit, drafts, remaining)`;
  `reject = accepted < drafts` (`drafter_opd.py:36`).
- **Trace plan**: dense per-position tensor `[seq, 3] = [accepted, visible,
  is_reject]` with `-1` where no verification occurred
  (`drafter_opd.py:15` `preprocess_trace`).
- **Recorded anchor set**: positions with `visible > 0` in the trace plan.

---

## 6. Design

### 6.1 Data flow (unchanged transport)

```
vLLM Scheduler.update_from_output (monkeypatched)
  -> snapshot_verify_step / finish_verify_step   (verify_trace.py)
  -> request trace (TRACE_KEY)
  -> EngineCoreOutput.trace_headers              (vllm_runtime.py:3219)
  -> RequestState -> make_request_output         (vllm_runtime.py:3309)
  -> output.extra_fields[TRACE_KEY]              (verl-native extra_fields)
  -> DataProto.non_tensor_batch[TRACE_KEY]       (V1: speco_mixin.py:1457;
                                                   legacy: verl rollout adapter)
  -> feature sample metadata[TRACE_KEY]          (speco_worker.py:1047)
  -> training batch item[TRACE_KEY]              (base_trainer.py:4784,4839)
  -> preprocess to trace plan                    (NEW: anchor_replay.py)
  -> anchor selection for standard DSpark loss   (NEW: backend hook)
```

Transport and capture already exist. This RFC only adds (a) an independent
capture gate, (b) an anchor selector, (c) a backend hook that overrides anchors
without changing the loss, and (d) collection gating.

### 6.2 Configuration

Add under `actor_rollout_ref.rollout.drafter.training` (defaults in
`verl_speco/config/speco_base.yaml`, near `drafter_opd:`, line 409):

```yaml
rar:
  enable: false
  # Independent of drafter_opd; unify via resolve_capture_verify_trace().
  capture_verify_trace: false
  anchor_planner: trace        # trace | mixed | random
  random_anchor_ratio: 0.0     # only used by mixed
  missing_trace_policy: error   # error | uniform | skip_sample
```

- `num_anchors` is inherited from the per-algorithm setting
  (`dspark_num_anchors`, `dspark_trainer_backend.py:1946`).
- Interactions:
  - `rar.enable` and `drafter_opd.enable` are mutually exclusive for the same
    run (both want to own anchor selection). Validate and fail if both set.
  - `capture_verify_trace` resolution order:
    `rar.capture_verify_trace or drafter_opd.capture_verify_trace` via a shared
    helper `resolve_capture_verify_trace(training_cfg)`. `capture_verify_trace`
    is an independent opt-in and still captures when `rar.enable=false` (for
    trace collection/diagnostics). `anchor_planner=random` does not consume the
    trace, so capture is disabled/ignored for that baseline unless Draft-OPD
    opts in.
  - Trace-based planners require `rollout.spec_verify_tokens ==
    training.dspark_block_size`, `training.packing.enable=false`, and
    `drafter.enable=true`; all are checked at startup.

### 6.3 Trace capture gate (minimal change)

`verl_speco/integration/vllm_runtime.py:3150` currently computes:

```python
capture = opd_cfg.get("training", {}).get("drafter_opd", {}).get("capture_verify_trace", False)
```

Replace with:

```python
capture = resolve_capture_verify_trace(opd_cfg.get("training", {}))
```

The existing guards stay unchanged:
- `num_sampled_tokens_per_step == 1` assert (`vllm_runtime.py:3159`).
- `validate_verify_trace` fail-closed (`verify_trace.py:67`).

### 6.4 Anchor selector (new module)

New module `verl_speco/backends/anchor_replay.py`:

```python
@dataclass(frozen=True)
class RarConfig:
    planner: str            # trace | mixed | random
    random_ratio: float     # used by mixed
    missing_trace_policy: str  # error | uniform | skip_sample

@dataclass(frozen=True)
class AnchorSelection:
    anchors: torch.Tensor   # [B, num_anchors] long
    keep: torch.Tensor      # [B, num_anchors] bool
    accepted: torch.Tensor  # [B, num_anchors] long  (-1 => uniform slot)
    visible: torch.Tensor   # [B, num_anchors] long
    reject: torch.Tensor    # [B, num_anchors] bool
    missing_rows: int       # rows with no usable trace (honored by policy)
    skipped_rows: int       # rows dropped via skip_sample

def build_trace_plan(
    item, *, start, end, layout, capacity, device, aligned_next_tokens,
    allow_missing,
) -> torch.Tensor | None:
    """Thin wrapper over preprocess_trace; returns None when missing and allowed."""

def select_replay_anchors(
    *, anchors, keep, trace_plan, cfg, seq_len
) -> AnchorSelection:
    """Choose anchors: trace-only (planner=trace), trace+uniform (mixed),
    or uniform (random). Enforces unique anchors per row and keeps the same
    [B, num_anchors] budget; short traces leave unused slots rather than
    backfilling with uniform anchors."""
```

Implementation notes:
- Reuse candidate selection from `DraftOPDObjective.plan`
  (`drafter_opd.py:97-124`) so "trace means trace-only" semantics are identical
  (verified by `tests/unit/test_drafter_opd.py:229`).
- `missing_trace_policy`:
  - `error`: raise (current Draft-OPD behavior; see
    `test_missing_trace_fails_instead_of_changing_anchor_policy`).
  - `uniform`: fall back to `base_anchors` for that row (record metric).
  - `skip_sample`: mark `keep=False` for that row (record metric).
- A *malformed* trace still raises under every policy; the policy only decides
  what to do when the trace is absent or has no candidate with `visible > 0`.
- Preserve uniqueness and the per-row budget; downstream DSpark is invariant to
  anchor order, so the selector does not re-sort.
- `seq_len` is the cropped training-window length. Anchors outside
  `[0, seq_len)` or duplicated within a row are rejected.

### 6.5 Backend integration (DSpark; DFlash optional)

In `verl_speco/backends/dspark_trainer_backend.py`:

1. Preprocess (near `preprocess_individual_items`, `:2122`):
   - If `rar_needs_trace` is set, build the each item's trace plan via
     `build_trace_plan(...)` and append it to the existing `res["opd_trace"]`
     list (the tensor slot is shared; only the objective differs).
   - Gate the existing `opd_trace` build (`:2163`) so Draft-OPD and RAR each
     build their own plan but never both.

2. `compute_loss` (`:880` onward):
   - Compute `base_anchors, base_keep` via existing
     `_sample_anchor_positions` (or `preselected`, `:980-998`).
   - If `rar_cfg` is set:
     ```python
     sel = select_replay_anchors(
         anchors=anchor_positions, keep=block_keep_mask,
         trace_plan=opd_trace, cfg=rar_cfg, seq_len=seq_len,
     )
     anchor_positions, block_keep_mask = sel.anchors, sel.keep
     ```
   - **Do not** call `opd_objective.plan`; continue with the standard DSpark
     forward/loss using the new anchors.
   - Validate the overridden anchors with RAR's own check
     (`_rar_anchor_first_label_mask`), not `_validate_preselected_anchors`:
     a replay anchor may be the last prompt token, so requiring the anchor
     token itself to be supervised would reject the first rollout block.
     DSpark's first label is at `anchor + 1` (or `anchor` for aligned
     next-token labels); that label must be inside the loss mask. Also fail on
     out-of-window or duplicate anchors.
   - Emit RAR metrics (Section 6.8).

3. DFlash (`dflash_trainer_backend.py:546/703/1803`): mirror the same hook if
   DFlash RAR is in scope; otherwise restrict `rar.enable` to
   `speculative_algorithm=DSPARK` and error otherwise.

### 6.6 Collection gating

In `verl_speco/trainer/speco_ray_trainer.py`:

- Read `rar.enable` / `anchor_planner` / `missing_trace_policy` from the
  drafter training config.
- Old-logprob collection trace attach (`:5804`, currently `if opd_enabled:`)
  becomes `if opd_enabled or rar_enabled:`. The same trace must be attached for
  the batch that RAR trains on; keep the existing explicit error when trace is
  missing and policy is `error`.
- Generation-source collection (`:5958`) is SGLang-only for hidden states;
  vLLM RAR goes through the old-logprob path, so no change beyond the gate.
- Do **not** reuse Draft-OPD's loss-mask override for RAR: in
  `speco_worker.py:928`, the trace-based `response_mask` override of the loss
  mask is OPD-specific. Guard it so it only applies to `drafter_opd`, not `rar`.

### 6.7 Validation and fail-closed

Reuse:
- `verify_trace.validate_verify_trace` per step (layout/capacity, anchor
  contiguity, `raw == accepted+1` when `drafts>0`, `truncated == commit<raw`).
- `token_digest` / `merge_turn_traces` for multi-turn agent trajectories.
- `align_trace_to_prompt` for left padding.

Add:
- `select_replay_anchors` raises on: zero anchor budget, non-`[B, seq, 3]`
  trace plan, trace width != training sequence, anchor outside the window,
  duplicate anchors in a row. Trace slots are only drawn from `visible>0`
  positions by construction.
- `_rar_anchor_first_label_mask` drops when a kept anchor's first supervised
  DSpark label is outside the loss mask (empty block / trace-mask mismatch);
  the drop count is reported as `rar/first_label_dropped`.
- If `missing_trace_policy=error` and any participating row lacks trace, raise
  before dispatch (consistent with current behavior). A malformed trace always
  raises; only an absent trace is downgraded by `uniform` / `skip_sample`.

### 6.8 Metrics

- `rar/anchor_total`, `rar/anchors_from_trace`, `rar/anchors_random` (counts).
- `rar/trace_rejected`, `rar/trace_visible_sum`.
- `rar/missing_rows`, `rar/skipped_rows`.
- Derived: `rar/mean_visible = trace_visible_sum / anchors_from_trace`,
  `rar/reject_fraction = trace_rejected / anchors_from_trace`.
- Reuse `drafter/mean_accept_len` (EAL) and existing acceptance metrics for the
  blog-style RAR vs frozen comparison.

### 6.9 Checkpoint / resume

RAR is stateless per batch: the trace is carried with the sample / feature
store, and anchors are re-drawn for each batch. No new checkpoint state is
required. The adaptive scheduler state (`adaptive_schedule.json`) is unaffected.

---

## 7. File-by-file change list

| File | Change |
| --- | --- |
| `verl_speco/config/speco_base.yaml` | Add `training.rar` block. |
| `verl_speco/backends/anchor_replay.py` | **New.** `RarConfig`, `AnchorSelection`, `build_trace_plan`, `select_replay_anchors`. |
| `verl_speco/backends/dspark_trainer_backend.py` | Build `rar_cfg`; build the shared trace plan; override anchors in `compute_loss`; RAR label validation; metrics. |
| `verl_speco/backends/factory.py` | Fail fast when `rar.enable` is used with a non-DSPARK algorithm. |
| `verl_speco/integration/vllm_runtime.py` | Shared capture gate via `resolve_capture_verify_trace`; startup validation. |
| `verl_speco/integration/verify_trace.py` | `resolve_capture_verify_trace`, `output_req_id_map` (vLLM `req_ids` fallback). |
| `verl_speco/integration/specopd_async.py`, `specopd_vllm.py` | Use the shared request-index helper. |
| `verl_speco/trainer/speco_ray_trainer.py` | Extend trace-attach gate to RAR; tolerate missing traces per policy. |
| `verl_speco/trainer/base_trainer.py` | Align trace for RAR; keep the OPD-only loss-mask override; map RAR metrics. |
| `verl_speco/workers/speco_worker.py` | Guard trace-based loss-mask override to OPD only. |
| `tests/unit/test_rar_anchor.py` | **New.** Planner/quota/missing-policy/validation tests. |
| `examples/run_qwen3-8b_rar_drafter_dspark_vllm.sh` | **New.** Example mirroring the OPD script without Draft-OPD loss. |
| `docs/usage.md` | Document RAR config, trace→window mapping, short traces, and the RAR vs Draft-OPD distinction. |

---

## 8. Compatibility and constraints

- **verl**: no source change. RAR relies on verl-native `extra_fields` transport.
  Add a startup check: when `rar.enable`, if `TRACE_KEY` is absent in the batch
  at collection, fail with an actionable message (points to capture/transport).
- **Engine**: vLLM only (CUDA and Ascend MRV2 share the vLLM path). Requires
  `num_sampled_tokens_per_step == 1` (already asserted). SGLang unsupported
  (N2).
- **Versions**: supported verl release/v0.8.0, release/v0.9.0, and V1
  (`>=0.10,<1`) per `REQUIRED_VERL.txt`. Legacy vs V1 transport must both carry
  `extra_fields`; V1 is covered by `speco_mixin.py`; legacy must be confirmed on
  the target verl build.
- **Mutual exclusion**: `rar.enable` XOR `drafter_opd.enable`.

---

## 9. Edge cases and risks

| Case | Behavior / mitigation |
| --- | --- |
| chunked prefill / failed KV load | Excluded from trace (`verify_trace.py:14`); no false anchor. Covered by `test_chunked_prefill_and_failed_kv_load_produce_no_false_verify_step`. |
| stop/grammar/EOS truncation | `truncated=True`; `commit < raw_generated`; `accepted` is raw (`raw-1`) and may exceed `commit`; `visible=min(commit,...)` bounds training. Covered by `test_scheduler_snapshot_preserves_raw_acceptance_after_stop_and_grammar`. |
| invalid spec tokens | `drafts -= num_invalid_spec_tokens` (`verify_trace.py:28`). |
| Multi-turn / agent rewriting | `token_digest` + `merge_turn_traces` raise on mismatch (`verify_trace.py:116`). |
| Trace outside the cropped window | `preprocess_trace` maps absolute anchors to `index = anchor - (feature_start + window_start - token_offset)`; steps with `index` outside `[0, window)` are dropped. |
| Too few usable anchors | Keep only the usable trace anchors; leave the rest of the per-row budget unused (`keep=False`). No uniform backfill. For `mixed`, the random quota is still drawn first. |
| Missing trace | `missing_trace_policy` (error default). |
| Malformed trace | Always raises, even with `uniform` / `skip_sample`. |
| First supervised label masked | `_rar_anchor_first_label_mask` drops the anchor (would train an empty block); `rar/first_label_dropped` counts it. |
| `num_sampled_tokens_per_step != 1` | Hard `raise` (`vllm_runtime.py:3159`). |
| vLLM internal field drift | Capture is opt-in and version-coupled; fail-closed validation prevents training on malformed evidence. |
| `accepted` reconstruction (not engine-native) | Documented limitation; valid under contiguous-prefix acceptance. Not used by pure-RAR loss; only by trace `visible`. |

Residual risk: the "first failed position" is inferred (`accepted = raw-1`), not
reported by the engine. Pure RAR only needs the recorded anchor set + validity,
so this is acceptable; reject/visible are observability only.

---

## 10. Testing plan

Unit (`tests/unit/test_rar_anchor.py`):
- `planner=trace` samples only recorded anchors; `random` samples uniform;
  `mixed` splits by `random_anchor_ratio`.
- Quota/fixed-budget behavior, including a short trace that leaves slots unused
  (mirror `test_drafter_opd.py:229`).
- Missing trace under each `missing_trace_policy`.
- Invalid inputs (out-of-window, duplicate, zero budget, trace-width mismatch)
  raise.
- `resolve_capture_verify_trace` and the vLLM `req_ids` fallback
  (`output_req_id_map`).

Integration / E2E (not yet landed):
- Trace transport with `rar.capture_verify_trace`.
- DSpark `compute_loss` preserves the standard loss while anchors change.
- A matched-budget comparison of `random`, `trace`, and `mixed` with acceptance
  length (issue #192 requirement) is reported in §11.5. Step time from the mixed
  host is not comparable because it needed NCCL/offload workarounds.

---

## 11. Milestones

1. M1: trace capture gate decoupled; config + mutual-exclusion validation.
2. M2: `anchor_replay.py` + unit tests.
3. M3: DSpark backend hook (integration tests pending).
4. M4: collection gating + worker mask guard + metrics.
5. M5: example script + docs + matched-budget `random`/`trace`/`mixed`
   comparison (§11.5; mixed 0.25 did not beat the baselines).
6. M6 (optional): DFlash mirror; SGLang capture (separate RFC).

Implementation status (2026-12-10): M1–M4 code landed (including RAR metrics,
trace→window documentation, short-trace behavior, and RAR-specific label
validation). M5 has the example, usage docs, and the matched-budget
`random`/`trace`/`mixed` comparison in §11.5 (mixed 0.25 underperformed).

- `verl_speco/backends/anchor_replay.py` — new `RarConfig`, `build_trace_plan`,
  `select_replay_anchors` (with trace/random/missing-row counts).
- `verl_speco/integration/verify_trace.py` — `resolve_capture_verify_trace`
  (shared by RAR and Draft-OPD) and `output_req_id_map`.
- `verl_speco/integration/vllm_runtime.py` — capture gate via the resolver;
  startup validation for DSPARK/capacity/packing.
- `verl_speco/backends/dspark_trainer_backend.py` — `rar_config` init/validation,
  forward anchor override, short-trace handling, RAR label validation, trace
  plan build; RAR XOR Draft-OPD.
- `verl_speco/backends/factory.py` — fail-fast when RAR is enabled for a
  non-DSPARK algorithm.
- `verl_speco/trainer/speco_ray_trainer.py` / `workers/speco_worker.py` —
  trace attach gated by `opd or rar`; trace-based loss-mask override stays
  Draft-OPD-only; missing-trace policy honored.
- `verl_speco/trainer/base_trainer.py` — `collect_online_data` aligns the trace
  for RAR but keeps the agent-`response_mask` loss-mask override Draft-OPD-only;
  `_pack_training_diagnostics` maps `rar/*` metrics.
- `verl_speco/config/speco_base.yaml` — `training.rar` defaults.
- `docs/usage.md` — "Rollout Anchor Replay (RAR)" section, including the
  trace→cropped-window formula and the too-few-anchors behavior.
- `tests/unit/test_rar_anchor.py` — planner/quota/missing-policy/validation.
- `examples/run_qwen3-8b_rar_drafter_dspark_vllm.sh` — example.

Verification: `python -m py_compile`, `ruff check --select E4,E7,E9,F`, and
`ruff format --check` pass on all changed modules; `bash -n` on the example
passes. The RAR unit tests and related trace/SpecOPD unit tests were run in a
temporary CPU venv (`tests/unit/test_rar_anchor.py`: 24 passed;
`test_drafter_opd.py` + `test_specopd_async.py`: 42 passed). The DSpark backend
integration test is skipped without upstream `verl`; run it in the project env:
`python -m pytest -q tests/integration/test_dspark_trainer_backend.py -k rar`.

---

## 11.5 Matched-budget experiment (random / trace / mixed)

2026-12-11, CodeContests hard, 100 co-train steps, training seed 42, same
data/batch/optimizer budget for all arms. `mixed` used
`random_anchor_ratio=0.25` (16 uniform + up to 48 trace anchors per sample).
Pure-inference acceptance used the step-100 checkpoint, val32, temperature 1.0,
greedy draft, and sampling seeds 42/43/44.

| Arm | MAL (mean ± sd) | AL | accept rate |
| --- | --- | --- | --- |
| uniform (`random`) | 3.8094 ± 0.0139 | 4.0708 | 0.4387 |
| trace (`RAR`) | 3.9396 ± 0.0792 | 4.1517 | 0.4502 |
| mixed (0.25) | 3.6678 ± 0.0264 | 3.9631 | 0.4233 |

Paired by sampling seed, mixed is below both baselines on all 3 seeds:
MAL vs uniform `-0.1416` (t = -6.13, df = 2), vs trace `-0.2718`
(t = -7.89). Training-side last-10 MAL/AL show the same ordering
(3.780/3.994 mixed vs 3.797/4.011 uniform vs 3.896/4.096 trace).
Step time from the mixed run is not comparable: the rented host required
`NCCL_SHM_DISABLE=1` and `gpu_model_offload_reuse=false`, so its step time is
inflated by the environment workaround.

Conclusion at this budget: `random_anchor_ratio=0.25` does **not** improve over
random or trace, and trace remains the strongest arm. Other mixed ratios
(0.5/0.75) were not tested. Figures and raw artifacts are kept with the
experiment run and are intentionally not included in this code PR.

---

## 12. Alternatives considered

- **A. Reuse Draft-OPD with `anchor_planner=trace`.** Zero code, but changes the
  loss to Draft-OPD's prefix-survival TV + first-reject weighting. Does not
  isolate "anchor replay only." Rejected as the primary route; kept as a quick
  validation path.
- **B. Engine-native first-fail position.** Would require patching vLLM/SGLang
  internals to report per-position acceptance. Unnecessary: RAR needs only the
  recorded anchor set and validity, both reconstructable from counts. Rejected.
- **C. Request-level hard-sample mixing only** (existing `hard_sample_selection`).
  Coarser than position-level anchors and does not match RAR. Rejected as
  insufficient.

---

## 13. Open questions

1. Should `capture_verify_trace` be unified under `training.capture_verify_trace`
   (shared by Draft-OPD and RAR), with `drafter_opd.capture_verify_trace`
   honored for backward compatibility? (Proposed: yes.)
2. For `mixed`, should the random quota be sampled from all valid positions or
   only from positions *not* in the recorded set? (Proposed: all valid
   positions, matching Draft-OPD's `mixed` semantics.)
3. Should RAR apply to DFlash in the same release, or DSpark only? (Proposed:
   DSpark first; DFlash behind the same flag but validated separately.)
4. Default `missing_trace_policy`: `error` (fail-closed) vs `uniform`
   (robustness). (Proposed: `error` to avoid silent policy change.)

---

## 14. Duplicate-work check (AGENTS.md §1)

AGENTS.md requires duplicate-work checks before proposing a PR. `gh` in the dev
environment has an invalid `GITHUB_TOKEN`, so checks were run with the public
GitHub search API and PR web pages. **The submitter must re-run the `gh` commands
below after authenticating** (`gh auth login` or a valid token) before opening a
PR, including `gh issue view --comments`.

Commands (to re-run when authenticated):

```bash
gh issue list  --repo verl-project/verl-SpeCo --state all --search "anchor replay"
gh pr    list  --repo verl-project/verl-SpeCo --state all --search "anchor replay"
gh pr    list  --repo verl-project/verl-SpeCo --state all --search "drafter_opd"
gh pr    list  --repo verl-project/verl-SpeCo --state all --search "verification trace"
gh pr    list  --repo verl-project/verl-SpeCo --state all --search "RAR"
gh pr    list  --repo verl-project/verl         --state open --search "anchor replay"
```

Results (public API / web, 2026-12-06):

| Query (repo / keywords) | Matches | Relevance |
| --- | --- | --- |
| verl-SpeCo / `RAR` | 0 | No existing RAR work. |
| verl-SpeCo / `anchor replay` | 9 | Unrelated drafter backends (XPress #191, LiLiCorr #168/#165, DSpine #175, roadmap #128). No RAR. |
| verl-SpeCo / `verification trace` | 5 | Draft-OPD/VAT work (#159, #150, #155). Shared infra, not RAR. |
| verl-SpeCo / `drafter_opd` | 2 | #181 (NPU TV loss), #168. Not RAR. |
| verl-SpeCo / `DSpark anchor` | 20 | #183 (online training window sampling) is the closest. |
| verl / `anchor replay` | 18 | Unrelated (rollout trajectory cache replay). |

Closest related work and why this is not a duplicate:

| Ref | Title / scope | Why not duplicate | Interaction |
| --- | --- | --- | --- |
| **#183** (open) | `fix(dspark): update online training window sampling` — selects the *context window* and *anchor spacing* for DSpark training (prefix ≤2048 before first anchor, response-mask checks, reduced spacing on short responses; flag `dspark_response_window_sampling`). | It resamples anchors/windows by **segment-uniform spacing over the response**, **not** from recorded rollout anchors. It does not read the verification trace. RAR changes *which positions are eligible* to be the **actual rollout draft-block anchors**. | Adjacent: both touch DSpark anchor selection. Coordinate on the anchor sampler and avoid conflicting `dspark_response_window_sampling` semantics. A P2 review note on #183 (anchors concentrating at the response tail) confirms it is a spacing/balance policy, orthogonal to RAR (which intentionally biases toward recorded rollout anchors). Keep the two independently selectable. |
| **#159** (open) | `feat(v1): adapt Draft-OPD to sync and async co-training` — captures/transports L1 verification traces through vLLM, agent loops, and TransferQueue; padding/abort handling. | Delivers the **trace transport** RAR depends on; it does not implement anchor replay with the standard DSpark loss (it carries Draft-OPD/VAT objectives). | RAR **builds on** #159's trace provenance; do not duplicate capture/transport. Gate capture through a shared resolver; reuse the L1 trace. |
| **#150** (closed) | `Add Draft-OPD and verification-aware training for DFlash and DSpark` — origin of `drafter_opd`. | Draft-OPD changes the objective (prefix-survival TV + first-reject weighting); RAR keeps the standard DSpark loss and only changes anchor sampling. | Reuse `preprocess_trace`/planner semantics; keep RAR decoupled via `rar.enable` XOR `drafter_opd.enable`. |
| **#128** (roadmap) | Q4 roadmap: "Improve replay and batching: … anchor / window budgets", "Exploratory: … Draft-OPD / VAT". | RAR is not listed. It is substantive, not busywork. | Add a roadmap line item for RAR (position-level rollout-anchor replay, standard loss) and link this RFC. |

Conclusion: **not a duplicate and not low-value busywork**, so the fail-closed
gate does not apply. Before opening the PR, coordinate with #183 (anchor/window
sampling) and #159 (trace transport), and link this RFC from #128.

Tracking issue: **#192** — https://github.com/verl-project/verl-SpeCo/issues/192
Q4 roadmap #128 updated with a short claim comment:
https://github.com/verl-project/verl-SpeCo/issues/128#issuecomment-7459117060

---

## 15. Contribution compliance (AGENTS.md §2)

- Environment: `uv venv --python 3.12`, `uv pip install -e .`, `pre-commit install`.
- Every commit includes attribution trailers, e.g.
  `Co-authored-by: <agent>` / `Assisted-by:` / `Generated-by:` plus
  `Signed-off-by: <human>`.
- A human submitter must review every changed line and run the tests; pure
  code-agent PRs are not allowed.
- The PR description MUST include:
  1. Why this is not duplicating an existing PR (cite §14 and #183/#159).
  2. Test commands run and results (unit/integration/E2E, see §10).
  3. A clear statement that AI assistance was used.
- Verify agent/bot review comments against the current code before applying.

---

## 16. References

- MiniMax Forge V2.0 — "DSpark Co-Training and Rollout Anchor Replay":
  https://huggingface.co/blog/MiniMaxAI/forge-v2#dspark-co-training-and-rollout-anchor-replay
- `verl_speco/integration/verify_trace.py` — trace capture/validation.
- `verl_speco/integration/vllm_runtime.py:3149` — scheduler monkeypatch.
- `verl_speco/backends/drafter_opd.py` — existing trace anchor planner.
- `verl_speco/backends/dspark_trainer_backend.py:235/1001` — anchor sampling and
  OPD override.
- `docs/drafter_scheduler.md` — collect → train → publish lifecycle.
- PR #159 — `feat(v1): adapt Draft-OPD to sync and async co-training` (L1
  verification trace capture/transport; dependency for RAR).
  https://github.com/verl-project/verl-SpeCo/pull/159
- PR #183 — `fix(dspark): update online training window sampling` (adjacent
  anchor/window sampling; coordinate).
  https://github.com/verl-project/verl-SpeCo/pull/183
- Issue #192 — tracking issue for this RFC.
  https://github.com/verl-project/verl-SpeCo/issues/192
- Issue #128 — verl-SpeCo 2026 Q4 roadmap (short claim comment posted).
  https://github.com/verl-project/verl-SpeCo/issues/128
