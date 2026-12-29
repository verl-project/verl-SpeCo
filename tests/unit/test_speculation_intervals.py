# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace as NS
import asyncio
import pytest

from verl_speco.speculation.config import WorkloadConfig
from verl_speco.speculation.controller import SpeculationController
from verl_speco.integration.rollout_admission import RolloutAdmission
from verl_speco.integration.speculation_device import npu_stats
from verl_speco.integration.vllm_publication import worker_schedule


class SpeculationController(SpeculationController):
    def observe(self, windows, **kwargs):
        from verl_speco.speculation.optimizer.cost import accumulate

        for w in windows:
            if w.get("fixture_timing", True):
                for row in w["rows"]:
                    if "cost_bins" not in row:
                        for _ in range(5):
                            accumulate(row, dict(row["counts"]))
        return super().observe(windows, **kwargs)


def config(strategy="auto", **kwargs):
    return WorkloadConfig.from_drafter(
        {"workload_aware": dict(enabled=True, strategy=strategy, **kwargs)}
    )


class SingleChangeController(SpeculationController):
    """Replay a single policy transition for isolated monitoring tests."""

    def observe(self, windows, **kwargs):
        metrics = super().observe(windows, **kwargs)
        if windows and windows[0]["versions"][-1]:
            for report in self.optimizer.recommendations.values():
                report["changes"] = []
        return metrics


def window(seq, version=0, target=4, ratio=1, controls=True, av=False):
    rows = []
    for b in [4, 12, 20, 33, 34, 35, 36]:
        trial = b >= 33
        if not controls and not trial:
            continue
        k = target if trial else 4
        n = b * 16
        tokens = 3 * n
        v = k - 1 if av else k
        ms = (100 if trial else 30) * (ratio if trial else 1) * (1 + seq / 10)
        rows.append(
            dict(
                batch_size=b,
                cap=k,
                mixed=False,
                counts=dict(
                    steps=16,
                    active=n,
                    draft_requests=n,
                    cap_samples=n,
                    cap_hits=n if not av else 0,
                    draft_tokens=n * k,
                    verified_tokens=n * v,
                    accepted_tokens=2 * n,
                    timed_rounds=16,
                    timed_ms=ms,
                    timed_output_tokens=tokens,
                    effective_output_tokens=tokens,
                ),
                accepted_k={2: n},
                verify_k={v: n},
                scheduled_k={k: n},
            )
        )
        if av:
            # A small tail crosses the P95 cap without losing accepted tokens.
            tail = n // 20
            high = tail if k == 4 else 0
            row = rows[-1]
            row["verify_k"] = {0: n - 3 * tail, 3: 3 * tail - high}
            if high:
                row["verify_k"][4] = high
            row["accepted_k"] = {0: n - 3 * tail, 2: 3 * tail}
            row["counts"].update(
                cap_hits=high if k == 4 else 3 * tail,
                verified_tokens=9 * tail + high,
                accepted_tokens=6 * tail,
                effective_output_tokens=n + 6 * tail,
                timed_output_tokens=n + 6 * tail,
            )
    return dict(
        worker="worker",
        sequence=seq,
        versions=(seq, seq // 2, version),
        runtime=dict(
            capacity=40,
            maximum=5,
            av=av,
            schedule=[[1, 32, 4], [33, 36, target], [37, 40, 4]],
        ),
        rows=rows,
    )


def apply(req):
    return dict(status="applied", schedule=req["target"], version=req["version"] + 1)


@pytest.mark.parametrize("av", [True, False])
def test_interval_trial(av):
    c = SingleChangeController(config())
    p = c.publisher
    c.observe([window(1, av=av)])
    assert p.advance(1, c.optimizer, apply)["speculation_optimizer/trial_started"]
    assert p.trial.new == [[1, 32, 4], [33, 36, 3], [37, 40, 4]]
    p.advance(2, c.optimizer, apply, fresh=False)
    assert not p.trial.evidence.seen
    for seq in (2, 3, 4):
        c.observe([window(seq, 1, 3, 0.8, av=av)])
        result = p.advance(seq + 1, c.optimizer, apply)
        assert result["speculation_optimizer/trial_valid_windows"] == seq - 1
    assert result["speculation_optimizer/confirmed"]
    assert result["speculation_optimizer/adjusted_gain"] == pytest.approx(0.2)
    assert result["speculation_optimizer/net_gain_floor"] > 0.1


def test_interval_missing_controls_keeps_schedule():
    c = SpeculationController(config())
    c.observe([window(1)])
    c.publisher.advance(1, c.optimizer, apply)
    for seq in range(2, 7):
        c.observe([window(seq, 1, 3, 0.8, False)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/observing"]
    assert c.publisher.trial.reason == "missing_control"


def test_modes_and_matrix():
    assert config("static").metrics_interval == 0
    assert not config("observe").optimizer.enabled
    assert config("recommend").optimizer.publication == "recommend"
    assert config(matrix=[[1, 8, 4]]).schedule(8, 4) == [[1, 8, 4]]
    with pytest.raises(ValueError):
        config(matrix=[[1, 2, 3], [4, 8, 2]]).schedule(8, 4)
    with pytest.raises(ValueError):
        config(matrix=[[1, 8, 7]]).schedule(8, 4)


def test_npu():
    data = {}
    npu_stats(
        "npu:0", data, NS(is_initialized=lambda: True, memory_allocated=lambda _: 2**20)
    )
    assert data["allocated_mib"] == 1
    runner = NS(device="npu:0", vllm_config=NS(model_config=NS(enforce_eager=True)))
    assert worker_schedule(runner, "prepare", 0, [[1, 8, 4]], [[2, 3]])
    runner.vllm_config.model_config.enforce_eager = False
    assert not worker_schedule(runner, "prepare", 0, [[1, 8, 4]], [[2, 3]])


def test_drain_keeps_weight_gate_closed():
    async def run():
        gate = RolloutAdmission()

        async def drain():
            async with gate.policy_boundary(drain=True) as ok:
                assert ok and not gate.active_requests

        async with gate.request():
            task = asyncio.create_task(drain())
            await asyncio.sleep(0)
            gate.close()
        await task
        assert not gate._open.is_set()

    asyncio.run(run())


def test_static_and_graph_holes():
    c = SpeculationController(config("recommend"))
    w = window(1)
    w["runtime"]["graph_masks"] = {"3": hex(1 << 32), "5": "0"}
    c.observe([w])
    report = c.optimizer.recommendations["worker"]
    assert report["candidate"] == [[1, 32, 4], [33, 33, 3], [34, 40, 4]]
    assert report["graph_filtered"] and report["graph_subranges"] == 1
    assert (
        dict(
            start=33,
            end=36,
            k=3,
            missing=3,
            first_missing=34,
            missing_sample_ms=pytest.approx(330),
        )
        in report["graph_gaps"]
    )
    assert c.publisher is None
    assert config("auto").profile_interval == 8


def test_async_trial_only_counts_post_ack_feedback(monkeypatch):
    import sys
    from verl_speco.integration.async_publication import AsyncPublication

    monkeypatch.setitem(
        sys.modules,
        "ray",
        NS(wait=lambda refs, timeout: (refs, []), get=lambda ref, timeout: ref),
    )
    server = NS(speco_publish_schedule=NS(remote=apply))
    c = SingleChangeController(config())
    pub = AsyncPublication(c.config.optimizer)

    def run(step, w):
        c.observe([w])
        return pub.advance(step, 40, c.optimizer, {"worker": 0}, [server])

    prefix = "speculation_optimizer/"
    assert run(1, window(1))[prefix + "publication_pending"]
    assert run(2, window(2))[prefix + "trial_started"]
    run(3, window(3))
    for seq in (4, 5, 6):
        result = run(seq, window(seq, 1, 3, 0.8))
        assert result[prefix + "trial_valid_windows"] == seq - 3
    assert result[prefix + "confirmed"]


def test_regression_rolls_back_early():
    c = SingleChangeController(config())
    for seq in (1, 2, 3):
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 1.2)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/performance_regression"]
    assert c.publisher.trial is None


def test_stable_then_drift():
    from verl_speco.speculation.optimizer.workload import Workload

    state = Workload()
    for _ in range(2):
        assert (
            state.observe(
                {1: dict(steps=10, k=2, advance=1, hit=0, verify=1, cost=1)},
                (False, 8, 4),
            )
            == "bootstrap"
        )
        state.started((1, 1, 2, 1))
        state.finish(None, None, False)
    assert not state.observe(
        {1: dict(steps=10, k=2, advance=1, hit=0, verify=1, cost=1)}, (False, 8, 4)
    )
    assert not state.observe(
        {8: dict(steps=10, k=2, advance=1, hit=0, verify=1, cost=1)}, (False, 8, 4)
    )
    assert (
        state.observe(
            {8: dict(steps=10, k=2, advance=1, hit=0, verify=1, cost=1)}, (False, 8, 4)
        )
        == "workload"
    )


def test_global_floor_rejects_small_gen_savings():
    c = SingleChangeController(config())
    for seq in range(1, 7):
        c.optimizer.gen_s = 100
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/observing"]
    assert not c.publisher.trial.confirmed
    assert result["speculation_optimizer/net_gain_floor"] < 0.015


def test_manual_config_through_runtime():
    from verl_speco.integration.vllm_runtime import _configure_dynamic_k

    table = [[1, 4, 4], [5, 8, 2]]
    draft = {"workload_aware": {"enabled": True, "strategy": "static", "matrix": table}}
    spec = {"num_speculative_tokens": 4}
    _configure_dynamic_k({}, draft, {"max_num_seqs": 8}, spec, {})
    assert spec["num_speculative_tokens_per_batch_size"] == table
    with pytest.raises(ValueError, match="one Dynamic K"):
        _configure_dynamic_k({}, draft, {"max_num_seqs": 8}, spec, {})


@pytest.mark.parametrize("av", [True, False])
def test_isolated_slow_control_cannot_confirm(av):
    c = SingleChangeController(config())
    for seq in range(1, 7):
        w = window(seq, int(seq > 1), 3 if seq > 1 else 4, av=av)
        for row in w["rows"]:
            row["counts"]["timed_ms"] /= 1 + seq / 10
        if seq > 1:
            w["rows"] = [r for r in w["rows"] if r["batch_size"] not in (12, 20)]
            w["rows"][0]["counts"]["timed_ms"] *= 1.3
        c.observe([w])
        result = c.publisher.advance(seq, c.optimizer, apply)
        assert "speculation_optimizer/confirmed" not in result
    assert c.publisher.trial.reason == "missing_control"


def test_normalized_gen_regression_vetoes_local_gain():
    c = SpeculationController(config())
    for seq in range(1, 4):
        c.optimizer.gen_unit = 1 if seq == 1 else 1.1
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/gen_regression"]


def test_sparse_controls_precheck():
    c = SpeculationController(config())
    w = window(1)
    w["rows"] = [r for r in w["rows"] if r["batch_size"] not in (12, 20)]
    c.observe([w])
    assert not c.optimizer.recommendations["worker"]["changes"]


def test_interval_hints_pool_requests_and_ignore_zero_as_candidate():
    from verl_speco.speculation.optimizer.buckets import targets

    points = {
        33: dict(n=99, hit=0, verified={0: 5, 3: 94}, accepted={2: 99}),
        34: dict(n=1, hit=1, verified={7: 1}, accepted={7: 1}),
    }
    assert targets(points, [33, 34], 7, True, config().optimizer) == [3, 4, 5, 6]
    assert 2 in targets(points, [33, 34], 7, False, config().optimizer)
    points[33]["verified"] = {0: 99}
    assert 0 not in targets(points, [33, 34], 7, True, config().optimizer)


def test_conflicting_pair_cannot_confirm():
    c = SpeculationController(config())
    for seq in range(1, 7):
        w = window(seq, int(seq > 1), 3 if seq > 1 else 4, 0.8)
        w["rows"] = [r for r in w["rows"] if r["batch_size"] != 20]
        if seq > 1:
            w["rows"][0]["counts"]["timed_ms"] *= 1.3
        c.observe([w])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert c.publisher.trial.reason == "unstable_controls"


def test_tail_veto():
    c = SpeculationController(config())
    for seq in range(1, 4):
        c.optimizer.tail_s = 10 if seq == 1 else 14
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/tail_regression"]


def test_two_controls_alone_cannot_create_gain_without_gen():
    c = SingleChangeController(config())
    for seq in range(1, 5):
        w = window(seq, int(seq > 1), 3 if seq > 1 else 4)
        w["rows"] = [r for r in w["rows"] if r["batch_size"] != 20]
        for r in w["rows"]:
            r["counts"]["timed_ms"] /= 1 + seq / 10
            if seq > 1 and r["batch_size"] < 33:
                r["counts"]["timed_ms"] *= 1.3
        c.observe([w])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/observing"]
    assert not c.publisher.trial.confirmed
    assert result["speculation_optimizer/adjusted_gain"] == pytest.approx(0)


def test_second_calibration_covers_another_hot_region():
    c = SpeculationController(config("recommend", optimizer={"min_samples": 32}))
    for seq in (1, 2):
        w = window(seq)
        for r in w["rows"]:
            if r["batch_size"] == 20:
                r["counts"]["timed_ms"] = 330
        c.observe([w])
        choice = c.optimizer.recommendations["worker"]["changes"][0]
        assert choice["batch_size"] == (33 if seq == 1 else 20)


@pytest.mark.parametrize("av", [True, False])
def test_graph_split_unobserved_hole(av):
    c = SpeculationController(config("auto"))
    w = window(1, av=av)
    w["rows"] = [r for r in w["rows"] if r["batch_size"] != 34]
    w["runtime"]["graph_masks"] = {"3": hex(0b1101 << 32)}
    metrics = c.observe([w])
    report = c.optimizer.recommendations["worker"]
    assert report["candidate"] == [[1, 34, 4], [35, 36, 3], [37, 40, 4]]
    assert report["changes"][0]["time_share"] == pytest.approx(200 / 390)
    assert metrics["speculation_optimizer/graph_subranges"] == 2
    c.publisher.advance(1, c.optimizer, apply)
    assert c.publisher.trial.new == report["candidate"]


def test_graph_no_coverage_or_insufficient_samples():
    for masks in ({}, {"3": "8"}):
        c = SpeculationController(config())
        w = window(1)
        w["runtime"]["graph_masks"] = masks
        c.observe([w])
        report = c.optimizer.recommendations["worker"]
        assert report["graph_filtered"] and not report["changes"]


def test_interval_cost_diagnostics():
    from verl_speco.speculation.optimizer.cost import accumulate

    c = SpeculationController(config())
    w = window(1)
    w["fixture_timing"] = False
    for row, bad in zip(w["rows"][:2], [1, 2], strict=True):
        counts = row["counts"]
        for i in range(6):
            accumulate(
                row, dict(counts, timed_ms=counts["timed_ms"] * (10 if i < bad else 1))
            )
    metrics = c.observe([w])
    for name, value in dict(
        cost_windows=12, cost_outliers=3, unstable_buckets=1, sparse_buckets=5
    ).items():
        assert metrics["speculation_optimizer/" + name] == value
    assert metrics["speculation_optimizer/cost_eval_ms"] > 0
    assert c.optimizer.recommendations["worker"]["supported_batch_sizes"] == 6


def test_default_baseline_median_and_policy_reset():
    cfg = WorkloadConfig.from_drafter(
        {
            "workload_aware": {
                "enabled": True,
                "strategy": "auto",
            }
        }
    )
    c = SpeculationController(cfg)
    for seq in range(1, 5):
        c.optimizer.gen_unit = 10 if seq == 4 else 1
        w = window(seq, int(seq > 1))
        if seq == 4:
            for r in w["rows"]:
                r["counts"]["timed_ms"] *= 10
        metrics = c.observe([w])
        assert metrics["speculation_optimizer/baseline_observations"] == (
            1 if seq == 1 else seq - 1
        )
        if seq < 4:
            continue
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/trial_started"]
    evidence = c.publisher.trial.evidence
    assert evidence.gen_unit == 1
    assert evidence.reference[33]["ms"] == pytest.approx(130)


@pytest.mark.parametrize("sparse", [False, True], ids=["no_bins", "partial_bins"])
def test_automatic_baseline_waits_for_evidence_without_fixed_step_count(sparse):
    from verl_speco.speculation.optimizer.cost import accumulate

    c = SpeculationController(config())
    for seq in (1, 2):
        w = window(seq)
        w["fixture_timing"] = False
        if sparse:
            for row in w["rows"]:
                stable = row["batch_size"] == 33
                row["counts"]["timed_ms"] = 50.0 if stable else 200.0
                for _ in range(5 if stable else 2):
                    accumulate(row, dict(row["counts"]))
        c.observe([w])
        rec = c.optimizer.recommendations["worker"]
        if seq == 1:
            assert rec["reason"] == "insufficient_baseline"
        else:
            assert rec["baseline_observations"] == 2
            assert rec["changes"]


def test_automatic_baseline_accepts_stable_independent_cost_windows():
    from verl_speco.speculation.optimizer.cost import accumulate

    c = SpeculationController(config())
    w = window(1)
    for row in w["rows"]:
        for _ in range(6):
            accumulate(row, dict(row["counts"]))
    c.observe([w])
    assert c.optimizer.recommendations["worker"]["changes"]


def test_small_region_skipped_before_publish():
    c = SpeculationController(config())
    c.optimizer.gen_s = 1000
    c.observe([window(1)])
    result = c.publisher.advance(1, c.optimizer, lambda _: pytest.fail("published"))
    assert result["speculation_optimizer/skip_reason/insufficient_projected_gain"]


def test_conflicting_gain_holds_current_schedule():
    c = SingleChangeController(config())
    for seq in range(1, 7):
        c.optimizer.gen_unit = 1 if seq == 1 else 0.74
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 1.0086)])
        result = c.publisher.advance(seq, c.optimizer, apply)
        if seq >= 4:
            assert result["speculation_optimizer/observing"]
            assert c.publisher.trial.reason == "conflicting_gain"
            assert not c.publisher.trial.rollback


def test_control_factor_limits_outlier_and_discounts_sparse_groups():
    from verl_speco.speculation.optimizer.monitor import control_factor

    assert control_factor([(1, 100, 10), (1, 100, 10), (2, 1e9, 100)]) == 1
    assert control_factor([(0.5, 1, 1), (0.6, 1, 1), (1, 100, 10), (1, 100, 10)]) == 1


def test_fixed_max_scored_only_with_matching_prices():
    c = SpeculationController(config("recommend"))
    first = window(1, target=5)
    first["runtime"]["schedule"] = [[1, 40, 5]]
    for r in first["rows"]:
        r["cap"] = 5
        n = r["counts"]["active"]
        r["scheduled_k"] = {5: n}
        r["verify_k"] = {5: n}
        r["counts"].update(draft_tokens=n * 5, verified_tokens=n * 5)
        r["counts"]["timed_ms"] *= 0.5
    c.observe([first])
    second = window(2)
    second["versions"] = (1, 0, 1)
    metrics = c.observe([second])
    assert metrics["speculation_optimizer/fixed_max_gain"] == pytest.approx(
        1 - 0.55 / 1.2
    )
    assert c.optimizer.recommendations["worker"]["changes"][0]["k"] == 5
    metrics = c.observe([window(3)])
    assert "speculation_optimizer/fixed_max_gain" not in metrics


def test_invalid_windows_cannot_confirm_gen_gain():
    c = SingleChangeController(config())
    for seq, unit in enumerate([1, 0.8, 0.8, 1.04, 1.04, 0.99], 1):
        c.optimizer.gen_unit = unit
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8, seq > 3)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/observing"]
    assert not c.publisher.trial.confirmed
    assert result["speculation_optimizer/trial_valid_windows"] == 3
    assert result["speculation_optimizer/gen_regression"] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "step_s,decision",
    [(9.5, "confirmed"), (10.02, "observing"), (11, "observing"), (14, "rolled_back")],
)
def test_wall_clock_gates_and_metrics(step_s, decision):
    c = SingleChangeController(config())
    c.optimizer.require_timings = True
    for seq in range(1, 7):
        c.optimizer.gen_unit = 1 if seq == 1 else 0.9
        c.optimizer.gen_s = 5 if seq == 1 else 4.5
        c.optimizer.step_s = 10 if seq == 1 else step_s
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply, total_steps=20)
        if not c.publisher.trial or c.publisher.trial.confirmed:
            break
    prefix = "speculation_optimizer/"
    assert result[prefix + decision]
    assert result[prefix + "effective_cooldown_steps"] == 0
    assert c.publisher.resume_step <= seq + 1
    if decision == "confirmed":
        assert result[prefix + "gen_observed_gain"] == pytest.approx(0.1)
        assert result[prefix + "step_observed_gain"] == pytest.approx(0.05)
        assert result[prefix + "step_observed_saved_s"] == pytest.approx(1.5)
    if step_s == 14:
        assert seq == 3 and result[prefix + "rollback_reason/step_time_regression"]


def test_guard_still_uses_unmatched_windows():
    c = SpeculationController(config())
    for seq in (1, 2, 3):
        c.optimizer.step_s = 10 if seq == 1 else 14
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8, False)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/step_time_regression"]


def test_longer_rollout_does_not_veto_stable_token_cost():
    c = SingleChangeController(config())
    for seq in (1, 2, 3, 4):
        c.optimizer.gen_unit = 1
        c.optimizer.gen_s = 10 if seq == 1 else 12
        c.optimizer.step_s = 20 if seq == 1 else 22
        c.optimizer.tail_s = 8 if seq == 1 else 9.6
        frame = window(seq, int(seq > 1), 3 if seq > 1 else 4)
        for row in frame["rows"]:
            row["counts"]["timed_ms"] /= 1 + seq / 10
        c.observe([frame])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/observing"]
    assert result["speculation_optimizer/window_local_gain"] == pytest.approx(0)
    assert result["speculation_optimizer/gen_time_regression"] == pytest.approx(0.2)
    assert c.publisher.trial.version == 1


def test_sync_requires_baseline_timings():
    c = SpeculationController(config())
    c.optimizer.require_timings = True
    c.observe([window(1)])
    assert c.optimizer.recommendations["worker"]["reason"] == "missing_baseline_timings"


def test_remaining_budget_charges_switch_and_monitor():
    c = SpeculationController(config())
    c.observe([window(1)])
    c.publisher.switch_ms = 1000
    result = c.publisher.advance(1, c.optimizer, apply, total_steps=4)
    assert result["speculation_optimizer/skip_reason/insufficient_payback"]
    c.observe([window(2)])
    result = c.publisher.advance(2, c.optimizer, apply, total_steps=50)
    assert result["speculation_optimizer/projected_remaining_net_s"] > 0
    assert result["speculation_optimizer/effective_cooldown_steps"] == 0


def test_bootstrap_explores_when_prior_is_uninformative(monkeypatch):
    from verl_speco.speculation.optimizer import buckets

    monkeypatch.setattr(buckets, "probe_prior", lambda *args: 0.0)
    c = SpeculationController(config())
    c.observe([window(1)])
    result = c.publisher.advance(1, c.optimizer, apply, total_steps=20)
    assert result["speculation_optimizer/trial_started"]
    assert "speculation_optimizer/projected_remaining_net_s" not in result
    assert c.publisher.trial.new != c.publisher.trial.old


def test_av_p90_probe_when_p95_is_censored():
    from verl_speco.speculation.optimizer.buckets import targets

    p = {64: dict(n=100, hit=0.08, verified={3: 92, 7: 8})}
    assert targets(p, [64], 7, True, config().optimizer) == [3, 4, 5, 6]
    p[64]["hit"] = 0.9
    assert targets(p, [64], 7, True, config().optimizer) == [8]


def test_cross_version_round_cache_and_shape_drift():
    c = SpeculationController(config())
    c.observe([window(1, target=5)])
    c.observe([window(2, 1, 3)])
    h = c.optimizer.history["worker"]
    assert (33, 5) in h.round_prices and (33, 5) not in h.prices
    # Current BS 4/12/20 never used K5, so no full-table estimate.
    assert "fixed_max_shape_low" not in c.optimizer.recommendations["worker"]
    c.observe([window(3, 1, 3, 3)])
    assert (33, 5) not in h.round_prices


def test_coarse_probe_respects_acceptance_and_graphs():
    from verl_speco.speculation.optimizer.buckets import probe_prior, targets

    points = {
        40: dict(n=100, accepted={2: 100}, advance=3, ms=100, k=7, hit=0),
        150: dict(n=100, accepted={2: 100}, advance=3, ms=100, k=7, hit=0),
    }
    h = NS(baseline_points=points, signature=(None, False), round_prices={})

    def score(b):
        return probe_prior(h, 3, [(b, points[b])])

    assert {3, 5, 6}.issubset(targets(points, [150], 7, False, config().optimizer))
    assert score(150) > score(40) > 0
    points[150].update(accepted={7: 100}, advance=8, hit=1)
    assert score(150) < 0


def test_sync_feedback_reports_actual_cost_and_confirmed_savings(monkeypatch):
    import sys
    from verl_speco.integration.speculation_feedback import collect_feedback

    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, **kwargs: refs))
    c = SingleChangeController(config())
    server = NS(speco_publish_schedule=NS(remote=apply))
    trainer = NS(
        config={},
        _speco_speculation_controller=c,
        llm_server_manager=NS(server_handles=[server]),
        total_training_steps=20,
    )
    for seq in range(1, 5):
        w = window(seq) if seq == 1 else window(seq, 1, 3, 0.8)
        server.speco_verification_snapshots = NS(remote=lambda cursors, w=w: [[w]])
        result = collect_feedback(
            trainer,
            seq,
            5 if seq == 1 else 4.5,
            step_s=10 if seq == 1 else 9.5,
            gen_unit=1 if seq == 1 else 0.9,
        )
    prefix = "speculation_optimizer/"
    assert result[prefix + "confirmed"]
    assert result[prefix + "total_gen_s"] == 18.5
    assert result[prefix + "total_step_s"] == 38.5
    assert result[prefix + "gen_observed_gain"] == pytest.approx(0.1)
    assert result[prefix + "step_observed_gain"] == pytest.approx(0.05)


def test_compare_complete_logs(tmp_path):
    from tools.compare_speculation_time import load, summarize

    raw = "step:{} - timing_s/gen:5 - timing_s/step:10 - spec_decode/effective_output_tokens:1000\n"
    log = tmp_path / "trial.log"
    log.write_text(raw.format(1) + raw.format(2))
    totals = summarize(load(log))
    assert totals["timing_s/gen"] == 10 and totals["timing_s/step"] == 20
    assert totals["gen_s_per_M_tokens"] == 5000
    for end in (1, 3):
        log.write_text(raw.format(1) + raw.format(end))
        with pytest.raises(ValueError):
            load(log)


@pytest.mark.parametrize("length", [0, 2, 4])
def test_av_no_savings_or_saturation_keeps_max(length):
    c = SpeculationController(config())
    w = window(1, av=True)
    w["runtime"]["maximum"] = 4
    for row in w["rows"]:
        counts = row["counts"]
        n = counts["active"]
        row.update(verify_k={length: n}, accepted_k={0: n})
        counts.update(
            verified_tokens=n * length,
            cap_hits=n if length == 4 else 0,
            accepted_tokens=0,
            effective_output_tokens=n,
            timed_output_tokens=n,
        )
    metrics = c.observe([w])
    assert not c.optimizer.recommendations["worker"]["changes"]
    if length == 4:
        assert metrics["speculation_optimizer/av_cap_blocked"] > 0
    assert metrics["spec_decode/av_zero_verify_warning"] == int(length == 0)


def test_av_pool_shape_cache_and_drift():
    c = SpeculationController(config())
    for seq in range(1, 4):
        w = window(seq, av=True)
        for r in w["rows"]:
            if seq == 1:
                r["shape_times"] = {"50": [40.0, 10]}
        c.observe([w])
    h = c.optimizer.history["worker"]
    p = h.baseline_points[33]
    assert (
        p["n"]
        == 3 * 33 * 16
        == sum(p["verified"].values())
        == sum(p["accepted"].values())
    )
    assert h.round_prices[33, 4, 50][1] == 4
    assert (
        c.optimizer.recommendations["worker"]["changes"][0]["probe_gain_prior"] is None
    )
    c.publisher.advance(3, c.optimizer, apply, total_steps=20)
    w = window(4, 1, 3, 0.8, av=True)
    for r in w["rows"]:
        if r["batch_size"] < 33:
            n = r["counts"]["active"]
            r.update(verify_k={3: n})
            r["counts"].update(verified_tokens=n * 3)
    c.observe([w])
    result = c.publisher.advance(4, c.optimizer, apply, total_steps=20)
    assert result["speculation_optimizer/av_drifted_bs"] == 3
    assert not c.publisher.trial.evidence.gains


def test_av_cache_uses_positions_and_progress():
    from verl_speco.speculation.optimizer.cost import av_estimate

    p = dict(
        n=100,
        verified={1: 95, 7: 5},
        accepted={1: 95, 5: 5},
        advance=2.2,
        hit=0.05,
        ms=100,
        rounds=10,
        k=7,
    )
    score = av_estimate([(100, p)], 3, {(100, 3, 210): (1, 8, 10)}, config().optimizer)
    assert score["shape_gain"] == pytest.approx(1 - 0.8 * 2.2 / 2.1)
    assert score["advance_loss"] > config().optimizer.max_advance_loss


@pytest.mark.parametrize("av", [True, False])
def test_compact_metrics_preserve_controller_inputs(av):
    compact = SpeculationController(config())
    detailed = SpeculationController(config(detailed_metrics=True))
    short = compact.observe([window(1, av=av)])
    full = detailed.observe([window(1, av=av)])
    assert compact.state.latest == detailed.state.latest
    assert (
        compact.optimizer.recommendations["worker"]["changes"]
        == detailed.optimizer.recommendations["worker"]["changes"]
    )
    assert short["speculation_optimizer/candidate_k"] == 3
    assert (
        short["spec_decode/effective_output_tokens"]
        == full["spec_decode/effective_output_tokens"]
    )
    assert short["spec_decode/verify_k_p95"] == full["spec_decode/verify_k_p95"]
    assert all("_histogram/" not in k and "/bs_le_" not in k for k in short)
    assert f"spec_decode/bs_le_64/verify_k_histogram/{3 if av else 4}" in full


def _cost_point(accepted, ms):
    n = sum(accepted.values())
    return {
        "k": 7,
        "n": n,
        "rounds": 20,
        "ms": ms,
        "advance": 1 + sum(j * count for j, count in accepted.items()) / n,
        "hit": accepted[7] / n,
        "accepted": accepted,
    }


def test_probe_prior_uses_observed_bs_latency_scaling():
    from verl_speco.speculation.optimizer.buckets import probe_prior

    accepted = {0: 250, 1: 180, 2: 140, 3: 110, 4: 90, 5: 80, 6: 70, 7: 80}
    low = _cost_point(accepted, 160.0)
    high = _cost_point(accepted, 800.0)
    history = NS(baseline_points={16: low, 160: high}, round_prices={})
    p3 = probe_prior(history, 3, [(160, high)])
    p5 = probe_prior(history, 5, [(160, high)])
    p6 = probe_prior(history, 6, [(160, high)])
    assert p3 > p5 > p6 > 0
    assert probe_prior(history, 3, [(16, low)]) <= 0


def test_evidence_interval_pool_fallback_and_bs_drift_guard():
    from verl_speco.speculation.optimizer.monitor import Evidence

    options = config().optimizer
    ref = {
        4: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        12: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        20: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        70: dict(k=7, ms=100.0, rounds=6, cost=0.20),
        74: dict(k=7, ms=100.0, rounds=6, cost=0.20),
        78: dict(k=7, ms=100.0, rounds=6, cost=0.20),
    }
    trial = NS(
        batch=69,
        k=3,
        av=False,
        baseline=0.20,
        price=None,
        rollback=False,
        diagnostics={},
        new=[[1, 68, 7], [69, 89, 3], [90, 256, 7]],
    )
    ev = Evidence(ref, 89, 1, None)

    # Disjoint intermediate BS (71, 75, 79) with comparable mean BS (~75 vs 74)
    # should pool across [69, 89] and record the 20% cost reduction.
    cur_comparable = {
        4: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        12: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        20: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        71: dict(k=3, ms=100.0, rounds=6, cost=0.16),
        75: dict(k=3, ms=100.0, rounds=6, cost=0.16),
        79: dict(k=3, ms=100.0, rounds=6, cost=0.16),
    }
    history = NS(
        sequence=2,
        points=cur_comparable,
        sample_interval=1,
        monitor_ms=0.0,
        duration_ms=1000.0,
        has_gen=False,
        gen_unit=None,
        tail_s=None,
        gen_s=None,
        step_s=None,
    )
    ev.observe(trial, history, options)
    assert len(ev.gains) == 1
    assert ev.gains[0] == pytest.approx(0.2)

    # Shifting mean BS by >10% (88-89 vs 74) must not pool.
    cur_drifted = {
        4: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        12: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        20: dict(k=7, ms=100.0, rounds=10, cost=0.10),
        88: dict(k=3, ms=150.0, rounds=8, cost=0.16),
        89: dict(k=3, ms=150.0, rounds=8, cost=0.16),
    }
    history_drifted = NS(
        sequence=3,
        points=cur_drifted,
        sample_interval=1,
        monitor_ms=0.0,
        duration_ms=1000.0,
        has_gen=False,
        gen_unit=None,
        tail_s=None,
        gen_s=None,
        step_s=None,
    )
    gain2, reason2 = ev.observe(trial, history_drifted, options)
    assert gain2 is None
    assert reason2 == "insufficient_samples"
    assert len(ev.gains) == 1


def test_warmup_window_and_missing_timing_frame_do_not_poison_baseline():
    c = SpeculationController(config())
    c.optimizer.require_timings = True

    # Step 1 mirrors real vLLM startup: a 1-step warmup window (actor_version=0)
    # precedes the full rollout window (actor_version=1) for the same worker.
    warmup = window(1)
    warmup["versions"] = (0, 0, 0)
    warmup["rows"] = [warmup["rows"][0]]
    warmup["rows"][0]["counts"]["steps"] = 1
    warmup["rows"][0]["counts"]["active"] = 4
    warmup["rows"][0]["counts"]["draft_requests"] = 4
    warmup["rows"][0]["counts"]["cap_samples"] = 4
    warmup["rows"][0]["counts"]["draft_tokens"] = 16
    warmup["rows"][0]["counts"]["verified_tokens"] = 16
    warmup["rows"][0]["counts"]["accepted_tokens"] = 8
    warmup["rows"][0]["counts"]["effective_output_tokens"] = 12
    warmup["rows"][0]["counts"]["timed_output_tokens"] = 12
    warmup["rows"][0]["accepted_k"] = {2: 4}
    warmup["rows"][0]["verify_k"] = {4: 4}
    warmup["rows"][0]["scheduled_k"] = {4: 4}

    rollout = window(2)
    rollout["versions"] = (1, 0, 0)

    c.optimizer.gen_s = 112.0
    c.optimizer.step_s = 290.0
    c.optimizer.gen_unit = 0.11
    c.optimizer.tail_s = 105.0
    c.observe([warmup, rollout])
    report = c.optimizer.recommendations["worker"]
    assert report["reason"] != "missing_baseline_timings"
    assert report["changes"]

    # Separately verify an earlier untimed frame cannot poison later timed frames.
    c2 = SpeculationController(config())
    c2.optimizer.require_timings = True
    c2.observe([window(1)])
    assert (
        c2.optimizer.recommendations["worker"]["reason"] == "missing_baseline_timings"
    )
    c2.optimizer.gen_s = 120.0
    c2.optimizer.step_s = 300.0
    c2.optimizer.gen_unit = 0.12
    c2.observe([window(2)])
    assert (
        c2.optimizer.recommendations["worker"]["reason"] != "missing_baseline_timings"
    )
    assert c2.optimizer.recommendations["worker"]["changes"]


def test_no_graph_regression_allows_uncovered_high_bs_and_blocks_regression():
    from verl_speco.speculation.optimizer.buckets import graph_ranges
    from verl_speco.speculation.optimizer.history import History

    # Real vLLM 512-token capture profile: K=7 covers B=1..64; K=3 covers even B up to 128.
    mask_k7 = hex((1 << 64) - 1)
    mask_k3 = hex(sum(1 << (b - 1) for b in range(1, 129) if b % 2 == 0))

    hist = History(8)
    w = window(1)
    w["runtime"]["graph_masks"] = {"7": mask_k7, "3": mask_k3}
    hist.append(w)

    points = {b: dict(ms=100.0) for b in range(1, 161)}
    report = dict(graph_filtered=0, graph_gaps=[])

    # High BS 65..128: baseline K=7 has NO captured FULL graph -> entire contiguous
    # interval is allowed for K=3 (zero graph regression; even BS actually upgrade!).
    high_ranges = list(
        graph_ranges(hist, points, list(range(65, 129)), 3, report, current_k=7)
    )
    assert high_ranges == [list(range(65, 129))]
    assert report["graph_filtered"] == 0

    # Low/mid BS 33..40: baseline K=7 HAS a FULL graph -> odd BS missing K=3 graph
    # MUST still be filtered to prevent regressing from graph to eager.
    low_ranges = list(
        graph_ranges(hist, points, list(range(33, 41)), 3, report, current_k=7)
    )
    assert all(b % 2 == 0 for r in low_ranges for b in r)
    assert report["graph_filtered"] == 1

    # Verify worker_schedule enforces the identical No-Graph-Regression invariant.
    captured = {(b, 7) for b in range(1, 65)} | {(b, 3) for b in range(2, 129, 2)}
    runner = NS(
        cudagraph_manager=NS(
            _graphs_captured=True,
            graphs={("g", b, k): 1 for b, k in captured},
            dispatch=lambda num_reqs, max_query_len, **kw: (
                "g",
                num_reqs,
                max_query_len - 1,
            ),
        )
    )
    schedule = [[1, 256, 7]]
    # High BS 65..128 switching 7->3 (including odd BS 65, 67 without K=3 graph): allowed!
    assert worker_schedule(runner, "prepare", 0, schedule, [[65, 3], [66, 3], [67, 3]])
    # Low BS 33 switching 7 (captured) -> 3 (uncaptured): blocked!
    assert not worker_schedule(runner, "prepare", 0, schedule, [[33, 3]])
    # Low BS 34 switching 7 (captured) -> 3 (captured): allowed!
    assert worker_schedule(runner, "prepare", 0, schedule, [[34, 3]])


def test_probe_prior_discounts_mid_bs_kv_bandwidth_scaling():
    from verl_speco.speculation.optimizer.buckets import probe_prior

    # Realistic Qwen3-4B acceptance (mean accepted ~2.43, L(7)=3.43, L(3)=2.70).
    accepted = {0: 250, 1: 200, 2: 150, 3: 110, 4: 80, 5: 70, 6: 60, 7: 80}
    low = _cost_point(accepted, 200.0)
    mid = _cost_point(accepted, 340.0)
    high = _cost_point(accepted, 700.0)
    history = NS(
        baseline_points={16: low, 42: mid, 128: high, 160: high}, round_prices={}
    )
    assert probe_prior(history, 3, [(42, mid)]) <= 0
    assert probe_prior(history, 3, [(128, high)]) > 0


def test_bootstrap_rejects_negative_prior(monkeypatch):
    from verl_speco.speculation.optimizer import buckets

    monkeypatch.setattr(buckets, "probe_prior", lambda *args: -0.05)
    c = SpeculationController(config())
    c.observe([window(1)])
    rec = c.optimizer.recommendations["worker"]
    assert rec["decision"] == "hold"
    assert rec["unprofitable_candidates"] > 0
    assert not rec["changes"]


def test_graph_upgrade_splits_cliff_and_beats_eager_to_eager():
    from verl_speco.speculation.optimizer.buckets import graph_ranges
    from verl_speco.speculation.optimizer.history import History

    # Simulate max_cudagraph_capture_size=768: K=7 covers 1..96, K=5 covers 1..128,
    # K=3 covers 1..192.
    mask_k7 = hex((1 << 96) - 1)
    mask_k5 = hex((1 << 128) - 1)
    mask_k3 = hex((1 << 192) - 1)
    hist = History(8)
    w = window(1)
    w["runtime"]["graph_masks"] = {"7": mask_k7, "5": mask_k5, "3": mask_k3}
    hist.append(w)

    points = {b: dict(ms=100.0) for b in range(65, 129)}
    report = dict(graph_filtered=0, graph_gaps=[])
    ranges = list(
        graph_ranges(hist, points, list(range(65, 129)), 3, report, current_k=7)
    )
    # Cleanly splits in-graph baseline 65..96 from eager baseline 97..128.
    assert ranges == [list(range(65, 97)), list(range(97, 129))]
    assert report["graph_filtered"] == 0

    # End-to-end ranking at B=132..139 (K=7 eager): K=3 upgrades into FULL graph,
    # while K=5 stays eager -> K=3 must be prioritized over K=5.
    accepted = {0: 250, 1: 200, 2: 150, 3: 110, 4: 80, 5: 70, 6: 60, 7: 80}
    n = sum(accepted.values())

    def make_row(bs, ms_per_round):
        rounds = 20
        n_req = rounds * bs
        scale = n_req / n
        acc = {k: max(1, int(round(v * scale))) for k, v in accepted.items()}
        acc[0] += n_req - sum(acc.values())
        tot_acc = sum(k * v for k, v in acc.items())
        tot_eff = n_req + tot_acc
        ms = rounds * ms_per_round
        return dict(
            batch_size=bs,
            cap=7,
            mixed=False,
            counts=dict(
                steps=rounds,
                active=n_req,
                draft_requests=n_req,
                draft_tokens=7 * n_req,
                verified_tokens=7 * n_req,
                accepted_tokens=tot_acc,
                effective_output_tokens=tot_eff,
                cap_samples=n_req,
                cap_hits=acc[7],
                timed_rounds=rounds,
                timed_ms=ms,
                timed_output_tokens=tot_eff,
            ),
            accepted_k=acc,
            verify_k={7: n_req},
            scheduled_k={7: n_req},
        )

    rows = [make_row(b, 12.0) for b in (8, 16, 24, 32)]
    rows.extend(make_row(b, 38.0) for b in range(132, 140))
    frame = dict(
        worker="worker",
        sequence=1,
        versions=(1, 0, 0),
        runtime=dict(
            capacity=256,
            maximum=7,
            av=False,
            schedule=[[1, 256, 7]],
            graph_masks={"7": mask_k7, "5": mask_k5, "3": mask_k3},
        ),
        rows=rows,
    )
    c = SpeculationController(config("auto"))
    c.observe([frame])
    rec = c.optimizer.recommendations["worker"]
    assert rec["decision"] == "probe"
    assert rec["changes"][0]["k"] == 3
    assert rec["changes"][0]["batch_size"] == 132


def test_single_step_severe_regression_fast_rollback():
    def multi_ctrl_window(seq, version=0, target=4, treated_scale=1.0):
        controls = [4, 8, 12, 16, 20, 24]
        rows = []
        for bs in controls:
            n = bs * 20
            rows.append(
                dict(
                    batch_size=bs,
                    cap=4,
                    mixed=False,
                    counts=dict(
                        steps=20,
                        active=n,
                        draft_requests=n,
                        draft_tokens=4 * n,
                        verified_tokens=4 * n,
                        accepted_tokens=2 * n,
                        effective_output_tokens=3 * n,
                        cap_samples=n,
                        cap_hits=n,
                        timed_rounds=20,
                        timed_ms=30.0,
                        timed_output_tokens=3 * n,
                    ),
                    accepted_k={2: n},
                    verify_k={4: n},
                    scheduled_k={4: n},
                )
            )
        for bs in (33, 34, 35, 36):
            n = bs * 20
            rows.append(
                dict(
                    batch_size=bs,
                    cap=target,
                    mixed=False,
                    counts=dict(
                        steps=20,
                        active=n,
                        draft_requests=n,
                        draft_tokens=target * n,
                        verified_tokens=target * n,
                        accepted_tokens=2 * n,
                        effective_output_tokens=3 * n,
                        cap_samples=n,
                        cap_hits=n,
                        timed_rounds=20,
                        timed_ms=100.0 * treated_scale,
                        timed_output_tokens=3 * n,
                    ),
                    accepted_k={2: n},
                    verify_k={target: n},
                    scheduled_k={target: n},
                )
            )
        return dict(
            worker="worker",
            sequence=seq,
            versions=(seq, 0, version),
            runtime=dict(
                capacity=40,
                maximum=5,
                av=False,
                schedule=[[1, 32, 4], [33, 36, target], [37, 40, 4]],
            ),
            rows=rows,
        )

    c = SpeculationController(config("auto"))
    p = c.publisher
    c.observe([multi_ctrl_window(1)])
    assert p.advance(1, c.optimizer, apply)["speculation_optimizer/trial_started"]
    # Single trial step with -25% regression (cost 1.33x worse) and 6 stable controls
    # must trigger immediate rollback instead of burning more trial steps.
    c.observe([multi_ctrl_window(2, version=1, target=3, treated_scale=1.33)])
    result = p.advance(2, c.optimizer, apply)
    assert result["speculation_optimizer/rolled_back"] == 1
    assert result["speculation_optimizer/adjusted_gain"] <= -0.15
    assert p.trial is None


def test_single_long_response_step_does_not_veto_confirmed_gain():
    c = SingleChangeController(config())
    c.optimizer.require_timings = True
    # Baseline step 1: gen_s=165s, step_s=445s, gen_unit=0.102 ms/tok.
    # Trial steps 2..4: token-normalized gen_unit improves -8.5% on all 3 steps,
    # 2 of 3 steps are faster in raw gen_s (152s, 161s), while 1 step has a longer
    # response batch (196s -> +18.8% raw gen_s, pushing raw sum(gen_time) > 0).
    timings = [
        (1, 0.102, 5.0, 10.0),
        (2, 0.093, 4.6, 9.2),
        (3, 0.094, 4.85, 9.5),
        (4, 0.095, 5.9, 10.3),
    ]
    for seq, gen_unit, gen_s, step_s in timings:
        c.optimizer.gen_unit = gen_unit
        c.optimizer.gen_s = gen_s
        c.optimizer.step_s = step_s
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply, total_steps=20)
    assert result["speculation_optimizer/confirmed"] == 1
    assert result["speculation_optimizer/gen_regression"] < 0
    assert result["speculation_optimizer/gen_time_regression"] < 0


@pytest.mark.parametrize(
    "step_ratio,expected", [(0.99, True), (1.0, False), (1.01, False)]
)
def test_small_interval_needs_end_to_end_savings(step_ratio, expected):
    from verl_speco.speculation.optimizer.monitor import Evidence

    reference = {
        b: dict(k=7, cost=1, ms=110 if b == 256 else 290, rounds=32)
        for b in (32, 64, 128, 256)
    }
    trial = NS(batch=256, k=3, av=False, baseline=1, time_share=0.11258)
    evidence = Evidence(reference, 256, 0, None, gen_unit=1, gen_s=1, step_s=3)
    for seq in range(1, 6):
        points = dict(reference)
        points[256] = dict(k=3, cost=0.89, ms=100, rounds=32)
        history = _gain_frame(seq, points, duration=990)
        history.step_s = 3 * step_ratio
        gain, reason = evidence.observe(trial, history, config().optimizer)
    assert 0.01 < trial.diagnostics["net_gain_floor"] < 0.015
    assert (gain is not None) == expected
    assert reason == ("" if expected else "uncertain_gain")


@pytest.mark.parametrize("lose_progress", [False, True])
def test_censored_av_probes_adjacent_cap_only_when_progress_is_safe(lose_progress):
    c = SpeculationController(config())
    w = window(1, av=True)
    w["runtime"]["maximum"] = 4
    for row in w["rows"]:
        counts = row["counts"]
        n = counts["active"]
        high = 3 * n // 10
        row["verify_k"] = {2: n - high, 4: high}
        row["accepted_k"] = {2: n - high, 4: high} if lose_progress else {2: n}
        accepted = 2 * n + (2 * high if lose_progress else 0)
        counts.update(
            cap_hits=high,
            verified_tokens=2 * n + 2 * high,
            accepted_tokens=accepted,
            effective_output_tokens=n + accepted,
            timed_output_tokens=n + accepted,
        )
    metrics = c.observe([w])
    changes = c.optimizer.recommendations["worker"]["changes"]
    if lose_progress:
        assert not changes
        assert metrics["speculation_optimizer/av_prefix_blocked"] > 0
    else:
        assert changes[0]["k"] == 3
        assert changes[0]["advance_loss"] == 0


def test_repeat_probes_require_changed_evidence_not_elapsed_steps():
    from verl_speco.speculation.optimizer.buckets import unchanged_probe, targets

    signal = (0.1, 20, 3, 7, 0.2)
    state = NS(probe_signals={(248, 256, 7, 3): signal})
    assert unchanged_probe(state, (247, 256, 7, 3), signal, 0)
    assert not unchanged_probe(state, (247, 256, 7, 4), signal, 0)
    assert not unchanged_probe(state, (94, 100, 7, 3), signal, 0)
    assert not unchanged_probe(state, (247, 256, 7, 3), (0.1, 14, 3, 7, 0.2), 0)
    points = {256: dict(n=100, hit=1, accepted={2: 100})}
    assert {3, 4, 5, 6} <= set(targets(points, [256], 7, False, config().optimizer))


def test_exploration_backoff_scope_and_drift_recovery():
    from verl_speco.speculation.optimizer.workload import Workload

    state = Workload()
    point = dict(steps=10, k=7, advance=3, hit=0.3, verify=4, cost=1)
    context = (True, 256, 7)
    for _ in range(3):
        state.observe({256: point}, context)
    state.bootstrap = 0
    assert state.record_failure(8, 2, 50) == 2
    assert state.probe_limits(8) == (True, 0)
    assert state.probe_limits(6) == (False, 0)
    assert state.record_failure(8, 2, 25) == 4
    assert state.probe_limits(8) == (True, 75)
    assert state.record_failure(8, 2, 10) == 8
    state.record_failure(0, 2, 20)
    assert state.probe_limits(6)[0]
    state.observe({32: point}, context)
    assert state.probe_limits(8)[0]
    assert state.observe({32: point}, context) == "workload"
    assert state.probe_limits(8) == (False, 0)


@pytest.mark.parametrize("priced", [True, False])
def test_repeated_losses_limit_further_exploration(priced):
    c = SpeculationController(config())
    c.observe([window(1)])
    monitor = c.optimizer.history["worker"].workload
    change = c.optimizer.recommendations["worker"]["changes"][0]
    change["predicted_global_gain"] = 0.05 if priced else None
    change["probe_gain_prior"] = None
    for _ in range(2):
        monitor.record_failure(0, 2, 5000)
    monitor.tick += 5
    result = c.publisher.advance(1, c.optimizer, apply, total_steps=20)
    reason = "insufficient_payback" if priced else "exploration_budget"
    assert result["speculation_optimizer/skip_reason/" + reason]
    assert c.publisher.trial is None


def test_confirmation_clears_prior_loss_for_same_region():
    c = SingleChangeController(config())
    c.observe([window(1)])
    monitor = c.optimizer.history["worker"].workload
    monitor.record_failure(6, 2, 50)
    monitor.tick += 3
    c.publisher.advance(1, c.optimizer, apply, total_steps=20)
    for seq in (2, 3, 4):
        c.observe([window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply, total_steps=20)
    assert result["speculation_optimizer/confirmed"]
    assert not monitor.backoffs


def _gain_frame(seq, points, duration=1000, monitor=0):
    return NS(
        sequence=seq,
        points=points,
        gen_unit=0.98,
        gen_s=0.99,
        step_s=2.95,
        tail_s=None,
        sample_interval=1,
        monitor_ms=monitor,
        duration_ms=duration,
        has_gen=True,
    )


@pytest.mark.parametrize("first_net,accept", [(-0.00013747242, True), (-0.002, False)])
def test_noise_vote_and_extension_accounting(first_net, accept):
    from verl_speco.speculation.optimizer.monitor import Evidence

    # Synthetic costs reproducing the first three reported medians and MADs.
    # The raw BS windows were not logged. Continue past the first decision
    # to check that a later loss of confidence would still block confirmation.
    reference = {
        b: {"k": 7, "cost": 1, "ms": 100, "rounds": 32} for b in (32, 64, 128, 256)
    }
    trial = NS(batch=256, k=3, av=False, baseline=1, time_share=0.10290266)
    ev = Evidence(
        reference, 256, 0, None, gen_unit=1, gen_s=1, step_s=3, overhead_ms=0.3
    )
    local = [0.14236545, 0.02960987, 0.09487062, -0.03, 0.03392194]
    net = [first_net, 0.00497148, 0.00624167, -0.001, 0.00286812]
    for seq, (gain, target) in enumerate(zip(local, net, strict=True), 1):
        # Old schedule at this output mix would take 1000 ms overall.
        gross = target * 1000 + 0.1 + (3 if seq == 1 else 0)
        current = gross * (1 - gain) / gain
        points = dict(reference)
        points[256] = {"k": 3, "cost": 1 - gain, "ms": current, "rounds": 32}
        frame = _gain_frame(seq, points, 1000 - gross, 3 if seq == 1 else 0)
        result, reason = ev.observe(trial, frame, config().optimizer)
        d = trial.diagnostics
        if seq == 3:
            assert d["positive_windows"] == 2
            assert d["net_gain_floor"] == pytest.approx(0.00370129)
            assert (result is not None) == accept
            if not accept:
                assert d["gain_blocked/window_consistency"]
        if seq == 5:
            assert result is None and reason == "uncertain_gain"
            assert d["gain_blocked/local_dispersion"]
            assert d["cumulative_net_ms"] == pytest.approx(sum(net) * 1000 + 0.2)
            assert d["window_net_gain"] == pytest.approx(net[-1] + 0.00004)


def test_trial_prices_both_schedules_at_current_output_mix():
    from verl_speco.speculation.optimizer.monitor import Evidence

    ref = {
        b: {"k": 7, "cost": 1, "ms": 10, "rounds": 32} for b in (8, 16, 32, 255, 256)
    }
    ref[255]["ms"] = 90
    points = dict(ref)
    points[255] = {"k": 3, "cost": 0.8, "ms": 8, "rounds": 32}
    points[256] = {"k": 3, "cost": 1.1, "ms": 99, "rounds": 32}
    trial = NS(batch=255, k=3, av=False, baseline=1, time_share=0.1)
    ev = Evidence(ref, 256, 0, None)
    frame = _gain_frame(1, points, duration=1007)
    ev.observe(trial, frame, config().optimizer)
    d = trial.diagnostics
    assert d["reference_mix_gain"] == pytest.approx(0.17)
    assert d["window_local_gain"] == pytest.approx(-0.07)
    assert d["window_net_gain"] == pytest.approx(-0.007)


def serving_window(seq, version, matrix):
    frame = window(seq, version)
    frame["runtime"]["schedule"] = matrix
    for row in frame["rows"]:
        b = row["batch_size"]
        k = next(k for lo, hi, k in matrix if lo <= b <= hi)
        n = row["counts"]["active"]
        accepted = min(2, k)
        row.update(cap=k, scheduled_k={k: n}, verify_k={k: n}, accepted_k={accepted: n})
        row["counts"].update(
            draft_tokens=k * n,
            verified_tokens=k * n,
            accepted_tokens=accepted * n,
            timed_output_tokens=(1 + accepted) * n,
            effective_output_tokens=(1 + accepted) * n,
            timed_ms=(100 if b >= 33 else 30)
            * (1 if k == 4 else 0.92)
            * (1 + accepted)
            / 3,
        )
    return frame


def test_online_replans_from_serving_matrix_without_routine_rollback():
    c = SpeculationController(config())
    version, matrix = 0, [[1, 40, 4]]
    published = []

    def server(req):
        nonlocal matrix, version
        assert not req["rollback"]
        assert req["version"] == version and req["current"] == matrix
        matrix, version = req["target"], version + 1
        published.append((seq, matrix))
        return apply(req)

    for seq in range(1, 10):
        frame = serving_window(seq, version, matrix)
        c.observe([frame])
        report = c.optimizer.recommendations["worker"]
        assert report["current"] == matrix and report["trigger"]
        result = c.publisher.advance(seq, c.optimizer, server, total_steps=9)
        assert "speculation_optimizer/trial_extended" not in result
    assert published[0][0] == 1
    assert published[1][0] < 5
    assert published[0][1] != published[1][1]
    assert version >= 2 and c.publisher.trial is None


def test_missing_interval_feedback_allows_disjoint_switch_and_selective_rollback():
    c = SpeculationController(config())
    p = c.publisher
    c.observe([window(1)])
    assert p.advance(1, c.optimizer, apply)["speculation_optimizer/trial_started"]
    frame = serving_window(2, 1, p.trial.new)
    frame["rows"] = [row for row in frame["rows"] if row["batch_size"] < 33]
    c.observe([frame])
    c.optimizer.recommendations["worker"]["changes"] = [
        dict(
            batch_size=20,
            end=20,
            current_k=4,
            k=3,
            time_share=0.2,
            priority=1,
            reason="interval_probe",
            predicted_global_gain=None,
            probe_gain_prior=None,
        )
    ]
    result = p.advance(2, c.optimizer, apply)
    assert result["speculation_optimizer/trial_started"]
    assert result["speculation_optimizer/observed_policy_version"] == 1
    assert len(p.monitors) == 2
    matrix = p.trial.new
    for seq in (3, 4):
        frame = serving_window(seq, 2, matrix)
        for row in frame["rows"]:
            if row["batch_size"] >= 33:
                row["counts"]["timed_ms"] *= 1.6
        c.observe([frame])
        c.optimizer.recommendations["worker"]["changes"] = []
        result = p.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rolled_back"]
    assert p.trial.new == [[1, 19, 4], [20, 20, 3], [21, 40, 4]]
    assert p.trial.version == 3


def test_online_measured_disjoint_switches_are_atomic():
    c = SpeculationController(config(optimizer={"allow_probes": False}))
    for seq, k in ((1, 3), (2, 4)):
        frame = window(seq, seq - 1, k)
        frame["versions"] = (1, 1, seq - 1)
        frame["runtime"]["schedule"] = [[1, 40, k]]
        for row in frame["rows"]:
            n = row["counts"]["active"]
            row.update(cap=k, scheduled_k={k: n}, verify_k={k: n})
            row["counts"].update(draft_tokens=n * k, verified_tokens=n * k)
            if seq == 1 and row["batch_size"] >= 20:
                row["counts"]["timed_ms"] *= 0.6
        c.observe([frame])
    report = c.optimizer.recommendations["worker"]
    assert len(report["changes"]) == 2
    assert all(x["reason"] == "measured" for x in report["changes"])
    calls = []

    def server(req):
        calls.append(req)
        return apply(req)

    result = c.publisher.advance(2, c.optimizer, server, total_steps=3)
    assert result["speculation_optimizer/changed_intervals"] == 2
    assert len(calls) == 1 and calls[0]["target"] == report["candidate"]
    assert not c.publisher.trial.probe
    assert c.publisher.trial.new == [
        [1, 19, 4],
        [20, 20, 3],
        [21, 32, 4],
        [33, 36, 3],
        [37, 40, 4],
    ]


def test_online_uncertain_wall_time_keeps_current_k_past_old_deadline():
    c = SingleChangeController(config())
    for seq in range(1, 9):
        c.optimizer.gen_unit = 1 if seq == 1 else 0.97
        c.optimizer.gen_s = 5 if seq == 1 else 5.01
        c.optimizer.step_s = 10 if seq == 1 else 10.27
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.95)])
        result = c.publisher.advance(seq, c.optimizer, apply, total_steps=20)
        assert "speculation_optimizer/rolled_back" not in result
    assert c.publisher.trial.new[1] == [33, 36, 3]
    assert result["speculation_optimizer/positive_windows"] == 7
    assert result["speculation_optimizer/gain_blocked/signal"]


def test_online_confirmed_schedule_still_detects_late_regression():
    c = SingleChangeController(config())
    for seq in range(1, 7):
        w = window(1) if seq == 1 else window(seq, 1, 3, 0.8 if seq <= 4 else 1.2)
        c.observe([w])
        result = c.publisher.advance(seq, c.optimizer, apply)
        if seq == 4:
            assert result["speculation_optimizer/confirmed"]
        if seq == 5:
            assert c.publisher.trial and not c.publisher.trial.rollback
    assert result["speculation_optimizer/rollback_reason/performance_regression"]
    assert c.publisher.trial is None


def test_async_close_does_not_undo_applied_online_matrix(monkeypatch):
    import sys
    from verl_speco.integration.async_publication import ReplicaPublisher

    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda ref, timeout: ref))
    requests = []

    def remote(req):
        requests.append(req)
        return apply(req)

    server = NS(speco_publish_schedule=NS(remote=remote))
    c = SpeculationController(config())
    pub = ReplicaPublisher(c.config.optimizer)
    c.observe([window(1)])
    pub.advance(1, c.optimizer, server)
    assert pub.pending
    pub.close(server)
    assert len(requests) == 1 and not requests[0]["rollback"]
    assert pub.acknowledged_version == 1 and not pub.pending
