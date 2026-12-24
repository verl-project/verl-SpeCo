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


def config(strategy="auto", **kwargs):
    # Single-frame fixtures isolate trial and transport behavior.
    kwargs.setdefault("optimizer", {}).setdefault("baseline_steps", 1)
    return WorkloadConfig.from_drafter(
        {"workload_aware": dict(enabled=True, strategy=strategy, **kwargs)}
    )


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
    c = SpeculationController(config())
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


def test_interval_missing_controls_restores():
    c = SpeculationController(config())
    c.observe([window(1)])
    c.publisher.advance(1, c.optimizer, apply)
    for seq in range(2, 7):
        c.observe([window(seq, 1, 3, 0.8, False)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/missing_control"]
    assert result["speculation_optimizer/rolled_back"]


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
    c = SpeculationController(config())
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
    c = SpeculationController(config())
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
    c = SpeculationController(config())
    for seq in range(1, 7):
        c.optimizer.gen_s = 100
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rolled_back"]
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
    c = SpeculationController(config())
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
    assert result["speculation_optimizer/rollback_reason/missing_control"]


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
    assert result["speculation_optimizer/rollback_reason/unstable_controls"]


def test_tail_veto():
    c = SpeculationController(config())
    for seq in range(1, 4):
        c.optimizer.tail_s = 10 if seq == 1 else 12
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/tail_regression"]


def test_two_controls_alone_cannot_create_gain_without_gen():
    c = SpeculationController(config())
    for seq in range(1, 5):
        w = window(seq, int(seq > 1), 3 if seq > 1 else 4)
        w["rows"] = [r for r in w["rows"] if r["batch_size"] != 20]
        for r in w["rows"]:
            r["counts"]["timed_ms"] /= 1 + seq / 10
            if seq > 1 and r["batch_size"] < 33:
                r["counts"]["timed_ms"] *= 1.3
        c.observe([w])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rolled_back"]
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
        {"workload_aware": {"enabled": True, "strategy": "auto"}}
    )
    c = SpeculationController(cfg)
    for seq in range(1, 5):
        c.optimizer.gen_unit = 10 if seq == 4 else 1
        w = window(seq, int(seq > 1))
        if seq == 4:
            for r in w["rows"]:
                r["counts"]["timed_ms"] *= 10
        metrics = c.observe([w])
        assert metrics["speculation_optimizer/baseline_steps"] == (
            1 if seq == 1 else seq - 1
        )
        result = c.publisher.advance(seq, c.optimizer, apply)
        if seq < 4:
            assert result["speculation_optimizer/skip_reason/insufficient_baseline"]
    assert result["speculation_optimizer/trial_started"]
    evidence = c.publisher.trial.evidence
    assert evidence.gen_unit == 1
    assert evidence.reference[33]["ms"] == pytest.approx(130)


def test_small_region_skipped_before_publish():
    c = SpeculationController(config())
    c.optimizer.gen_s = 1000
    c.observe([window(1)])
    result = c.publisher.advance(1, c.optimizer, lambda _: pytest.fail("published"))
    assert result["speculation_optimizer/skip_reason/insufficient_projected_gain"]


def test_conflict_extends_then_restores():
    c = SpeculationController(config())
    for seq in range(1, 7):
        c.optimizer.gen_unit = 1 if seq == 1 else 0.74
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 1.0086)])
        result = c.publisher.advance(seq, c.optimizer, apply)
        if seq in (4, 5):
            assert result["speculation_optimizer/extension_reason/conflicting_gain"]
    assert result["speculation_optimizer/rollback_reason/conflicting_gain"]
    assert result["speculation_optimizer/rolled_back"]


def test_control_factor_limits_outlier_and_discounts_sparse_groups():
    from verl_speco.speculation.optimizer.trial import control_factor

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
    c = SpeculationController(config())
    for seq, unit in enumerate([1, 0.8, 0.8, 1.04, 1.04, 0.99], 1):
        c.optimizer.gen_unit = unit
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8, seq > 3)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rolled_back"]
    assert result["speculation_optimizer/trial_valid_windows"] == 3
    assert result["speculation_optimizer/gen_regression"] == pytest.approx(0.04)


@pytest.mark.parametrize(
    "step_s,decision", [(9.5, "confirmed"), (10.02, "rolled_back"), (11, "rolled_back")]
)
def test_wall_clock_gates_and_metrics(step_s, decision):
    c = SpeculationController(config())
    c.optimizer.require_timings = True
    for seq in range(1, 7):
        c.optimizer.gen_unit = 1 if seq == 1 else 0.9
        c.optimizer.gen_s = 5 if seq == 1 else 4.5
        c.optimizer.step_s = 10 if seq == 1 else step_s
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8)])
        result = c.publisher.advance(seq, c.optimizer, apply, total_steps=20)
        if not c.publisher.trial:
            break
    prefix = "speculation_optimizer/"
    assert result[prefix + decision]
    assert result[prefix + "effective_cooldown_steps"] == 2
    assert c.publisher.resume_step == seq + 3
    if decision == "confirmed":
        assert result[prefix + "gen_observed_gain"] == pytest.approx(0.1)
        assert result[prefix + "step_observed_gain"] == pytest.approx(0.05)
        assert result[prefix + "step_observed_saved_s"] == pytest.approx(1.5)
    if step_s == 11:
        assert seq == 3 and result[prefix + "rollback_reason/step_time_regression"]


def test_guard_still_uses_unmatched_windows():
    c = SpeculationController(config())
    for seq in (1, 2, 3):
        c.optimizer.step_s = 10 if seq == 1 else 12
        c.observe([window(1) if seq == 1 else window(seq, 1, 3, 0.8, False)])
        result = c.publisher.advance(seq, c.optimizer, apply)
    assert result["speculation_optimizer/rollback_reason/step_time_regression"]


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
    assert result["speculation_optimizer/effective_cooldown_steps"] == 5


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
    c = SpeculationController(config(optimizer={"baseline_steps": 3}))
    server = NS(speco_publish_schedule=NS(remote=apply))
    trainer = NS(
        config={},
        _speco_speculation_controller=c,
        llm_server_manager=NS(server_handles=[server]),
        total_training_steps=20,
    )
    for seq in range(1, 7):
        w = window(seq) if seq <= 3 else window(seq, 1, 3, 0.8)
        server.speco_verification_snapshots = NS(remote=lambda cursors, w=w: [[w]])
        result = collect_feedback(
            trainer,
            seq,
            5 if seq <= 3 else 4.5,
            step_s=10 if seq <= 3 else 9.5,
            gen_unit=1 if seq <= 3 else 0.9,
        )
    prefix = "speculation_optimizer/"
    assert result[prefix + "confirmed"]
    assert result[prefix + "total_gen_s"] == 28.5
    assert result[prefix + "total_step_s"] == 58.5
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
    assert metrics["spec_decode/av_zero_verify_warning"] == int(length == 0)


def test_av_pool_shape_cache_and_drift():
    c = SpeculationController(config(optimizer={"baseline_steps": 3}))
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
