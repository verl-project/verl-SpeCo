# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import copy
from types import SimpleNamespace as NS

import pytest

from verl_speco.speculation.config import OptimizerConfig, WorkloadConfig
from verl_speco.speculation.controller import SpeculationController
from verl_speco.speculation.optimizer.matrix import compress, expand


def controller(**kw):
    options = {"robust_cost": False, "min_samples": 4, "min_timed_rounds": 2, **kw}
    return SpeculationController(
        WorkloadConfig.from_drafter(
            {
                "workload_aware": {
                    "enabled": True,
                    "optimizer": {"enabled": True, **options},
                }
            }
        )
    )


def row(b=4, k=7, verify=3, accepted=2, price=None, steps=2):
    n = b * steps
    outputs = n * (accepted + 1)
    return dict(
        batch_size=b,
        cap=k,
        mixed=False,
        scheduled_k={str(k): n},
        verify_k={str(verify): n},
        accepted_k={str(accepted): n},
        counts=dict(
            active=n,
            steps=steps,
            draft_requests=n,
            cap_samples=n,
            cap_hits=n if verify == k else 0,
            draft_tokens=k * n,
            verified_tokens=verify * n,
            accepted_tokens=accepted * n,
            effective_output_tokens=outputs,
            timed_rounds=steps if price else 0,
            timed_output_tokens=outputs if price else 0,
            timed_ms=outputs * price if price else 0,
        ),
    )


def window(*rows, seq=1, av=True, worker="a", versions=(1, 2, 0), schedule=()):
    return dict(
        worker=worker,
        sequence=seq,
        versions=versions,
        rows=list(rows),
        runtime=dict(av=av, maximum=7, capacity=8, schedule=schedule),
    )


def observe(c, *windows):
    c.observe(windows)
    return c.optimizer.recommendations["a"]


def test_av_preserves_unseen_and_no_publication():
    c = controller()
    w = window(row(4), row(5), row(6, verify=0, accepted=0))
    original = copy.deepcopy(w)
    r = observe(c, w)
    assert r["candidate"] == [[1, 3, 7], [4, 5, 3], [6, 6, 1], [7, 8, 7]]
    assert r["recommended"] == r["current"] == [[1, 8, 7]]
    assert r["decision"] == "probe" and "measured_region_gain" not in r
    assert w == original
    assert c.observe([w]) == {}


def test_empirical_prefix_and_trigger():
    w = window(
        row(4, verify=7),
        row(5, k=3, verify=3, accepted=3),
        av=False,
        schedule=[[1, 4, 7], [5, 8, 3]],
    )
    r = observe(controller(), w)
    assert r["mode"] == "empirical"
    assert r["candidate"] == [[1, 3, 7], [4, 4, 2], [5, 5, 7], [6, 8, 3]]
    assert [d["reason"] for d in r["changes"]] == [
        "prefix_retention",
        "probe_larger_cap",
    ]


@pytest.mark.parametrize("av", [True, False])
def test_best_measured_cost_threshold_and_probe(av):
    r = observe(
        controller(),
        window(
            row(3, verify=3 if av else 7, price=1),
            row(3, 3, price=0.9),
            row(3, 4, verify=4, price=0.8),
            row(4, verify=3 if av else 7, price=1),
            row(4, 3, price=0.99),
            row(4, 2, 2, price=1.1),
            row(6, verify=3 if av else 7),
            av=av,
        ),
    )
    assert r["recommended"] == [[1, 2, 7], [3, 3, 4], [4, 8, 7]]
    assert r["decision"] == "recommend"
    assert r["measured_region_gain"] == pytest.approx(0.2)
    assert r["candidate"] != r["recommended"]


def test_cost_weighted_probes_and_sparse_graph_masks():
    w = window(row(2, price=1), row(8, price=1), row(5, price=2))
    w["runtime"]["graph_masks"] = {"3": hex((1 << 1) | (1 << 7)), "7": "0xff"}
    r = observe(controller(), w)
    assert [c["batch_size"] for c in r["changes"]] == [8, 2]
    assert r["changes"][0]["time_share"] == pytest.approx(8 / 20)
    assert r["graph_filtered"] == 1
    assert expand(8, 7, r["candidate"])[4] == 7


def test_measured_sort_uses_weighted_gain():
    r = observe(
        controller(),
        window(
            row(2, price=1),
            row(2, k=3, price=0.8),
            row(8, price=1),
            row(8, k=3, price=0.9),
        ),
    )
    assert [c["batch_size"] for c in r["changes"]] == [8, 2]
    assert r["changes"][0]["priority"] == pytest.approx(0.08)


def applied(req):
    return dict(status="applied", version=req["version"] + 1, schedule=req["target"])


@pytest.mark.parametrize("changed", [False, True])
def test_deferred_measurements_require_identical_versions(changed):
    c = controller(publication="online", history_windows=1, allow_probes=False)
    c.publisher.resume_step = 2
    schedule = [[1, 8, 7]]
    observe(c, window(row(price=1), row(k=3, price=0.8), schedule=schedule))
    result = c.publisher.advance(1, c.optimizer, applied)
    assert result["speculation_optimizer/deferred_recommendations"] == 1
    observe(
        c,
        window(
            row(price=1), schedule=schedule, seq=2, versions=(1 + int(changed), 2, 0)
        ),
    )
    c.publisher.advance(2, c.optimizer, applied)
    assert bool(c.publisher.trial) is not changed


def test_trial_extension_backoff_and_probe_budget():
    c = controller(
        publication="online",
        trial_steps=1,
        max_trial_extension=1,
        cooldown_steps=0,
        max_probes=1,
        probe_window_steps=10,
    )
    schedule = [[1, 8, 7]]
    observe(c, window(row(price=1), schedule=schedule))
    c.publisher.advance(1, c.optimizer, applied)
    trial = c.publisher.trial
    for seq in (2, 3):
        observe(
            c,
            window(
                row(4, 3, price=1, steps=1),
                seq=seq,
                schedule=trial.new,
                versions=(seq, 2, 1),
            ),
        )
        result = c.publisher.advance(seq, c.optimizer, applied)
        assert (
            result[
                "speculation_optimizer/"
                + ("trial_extended" if seq == 2 else "rolled_back")
            ]
            == 1
        )
    observe(c, window(row(price=1), seq=4, schedule=schedule, versions=(4, 2, 2)))
    assert (
        c.publisher.advance(4, c.optimizer, applied)[
            "speculation_optimizer/skip_reason/candidate_backoff"
        ]
        == 1
    )
    observe(c, window(row(5, price=1), seq=5, schedule=schedule, versions=(5, 2, 2)))
    assert (
        c.publisher.advance(5, c.optimizer, applied)[
            "speculation_optimizer/skip_reason/probe_budget"
        ]
        == 1
    )
    assert (
        c.publisher.advance(11, c.optimizer, applied)[
            "speculation_optimizer/trial_started"
        ]
        == 1
    )


def test_regression_throttles_probes_but_allows_measured_gain():
    c = controller(publication="online", cooldown_steps=0)
    schedule = [[1, 8, 7]]
    observe(c, window(row(price=1), schedule=schedule))
    c.publisher.advance(1, c.optimizer, applied)
    observe(
        c,
        window(
            row(k=3, price=1.4),
            seq=2,
            schedule=c.publisher.trial.new,
            versions=(1, 2, 1),
        ),
    )
    assert (
        c.publisher.advance(2, c.optimizer, applied)[
            "speculation_optimizer/rolled_back"
        ]
        == 1
    )
    observe(c, window(row(5, price=1), seq=3, schedule=schedule, versions=(1, 2, 2)))
    assert (
        c.publisher.advance(3, c.optimizer, applied)[
            "speculation_optimizer/skip_reason/probe_budget"
        ]
        == 1
    )
    observe(
        c, window(row(5, k=3, price=0.7), seq=4, schedule=schedule, versions=(1, 2, 2))
    )
    assert (
        c.publisher.advance(4, c.optimizer, applied)["speculation_optimizer/is_probe"]
        == 0
    )


def priced(b, k, values, verify=3):
    from verl_speco.speculation.optimizer.cost import accumulate

    item = row(b, k, verify=verify, price=sum(values) / len(values), steps=len(values))
    for value in values:
        accumulate(item, dict(timed_ms=value * b * 3, timed_output_tokens=b * 3))
    return item


def test_unstable_baseline_is_not_published():
    c = controller(robust_cost=True, publication="online")
    r = observe(c, window(priced(4, 7, [0.3] * 6 + [1.91]), schedule=[[1, 8, 7]]))
    assert r["cost_windows"] == 7 and r["cost_outliers"] == 1
    assert not r["changes"]
    assert (
        c.publisher.advance(1, c.optimizer, applied)[
            "speculation_optimizer/skip_reason/unstable_baseline"
        ]
        == 1
    )


@pytest.mark.parametrize(
    "values,control_prices,decision",
    [
        ([0.9] * 6, [1.1] * 3, "confirmed"),
        ([0.9] * 6, [1.1] * 2, "trial_extended"),
        ([1.4] * 6, [1.1] * 3, "rolled_back"),
        ([0.8] * 5 + [4.0], [1.1] * 3, "trial_extended"),
        ([0.9] * 6, [0.4, 1.0, 1.7], "trial_extended"),
    ],
)
def test_robust_controlled_trial(values, control_prices, decision):
    c = controller(robust_cost=True, publication="online", trial_steps=1)
    base = [priced(b, 7, [1.0] * 6, verify=7) for b in (2, 3, 5)]
    observe(c, window(priced(4, 7, [1.0] * 6), *base, schedule=[[1, 8, 7]]))
    c.publisher.advance(1, c.optimizer, applied)
    assert c.publisher.trial.batch == 4
    controls = [
        priced(b, 7, [p] * 6, verify=7) for b, p in zip((2, 3, 5), control_prices)
    ]
    observe(
        c,
        window(
            priced(4, 3, values),
            *controls,
            seq=2,
            versions=(2, 3, 1),
            schedule=c.publisher.trial.new,
        ),
    )
    result = c.publisher.advance(2, c.optimizer, applied)
    prefix = "speculation_optimizer/"
    assert result[prefix + decision] == 1
    assert result[prefix + "control_count"] == len(controls)
    if decision == "confirmed":
        assert result[prefix + "raw_gain"] == pytest.approx(0.1)
        assert result[prefix + "adjusted_gain"] == pytest.approx(1 - 0.9 / 1.1)


def test_robust_no_av_uncertain_gain_extends():
    c = controller(robust_cost=True, publication="online", trial_steps=1)
    observe(
        c, window(priced(4, 7, [1.0] * 6, verify=7), av=False, schedule=[[1, 8, 7]])
    )
    c.publisher.advance(1, c.optimizer, applied)
    t = c.publisher.trial
    observe(
        c,
        window(
            priced(4, t.k, [0.85, 0.89, 0.93, 0.98, 1.02, 1.07], verify=t.k),
            av=False,
            seq=2,
            versions=(1, 2, 1),
            schedule=t.new,
        ),
    )
    result = c.publisher.advance(2, c.optimizer, applied)
    assert result["speculation_optimizer/trial_extended"] == 1
    assert t.reason == "uncertain_gain"


def test_version_isolation_window_limits_and_workers():
    c = controller(min_samples=16, history_windows=2)
    r = observe(c, window(row()), window(row(), worker="b"))
    assert r["decision"] == "hold"
    assert observe(c, window(row(), seq=2))["decision"] == "probe"
    assert observe(c, window(row(5), seq=3))["decision"] == "hold"
    assert observe(c, window(row(5), seq=4, versions=(2, 2, 0)))["decision"] == "hold"
    gap = c.observe([window(row(5), seq=6, versions=(2, 2, 0))])
    assert gap["speculation_optimizer/incomplete_feedback"] == 1
    assert not c.optimizer.recommendations
    assert (
        observe(c, window(row(5, verify=7), seq=7, av=False, versions=(2, 2, 0)))[
            "decision"
        ]
        == "hold"
    )


def test_reject_mixed_invalid_and_truncated():
    mixed = row()
    mixed["mixed"] = True
    corrupt = row()
    corrupt["counts"]["invalid_layout_rows"] = 1
    clipped = row()
    clipped["counts"]["cap_samples"] -= 1
    assert (
        observe(controller(), window(mixed, corrupt, clipped))["supported_batch_sizes"]
        == 0
    )


def test_matrix_manual_zero_and_gaps():
    assert compress(expand(8, 7, [(1, 2, 9), (4, 4, 0), (6, 6, 1)])) == [
        [1, 3, 7],
        [4, 5, 0],
        [6, 8, 1],
    ]
    with pytest.raises(ValueError):
        expand(4, 7, [(1, 3, 7), (3, 4, 1)])


def test_runtime_mismatch_and_defaults():
    assert (
        observe(controller(mode="empirical"), window(row()))["reason"]
        == "runtime_mode_mismatch"
    )
    assert SpeculationController(WorkloadConfig(enabled=True)).optimizer is None
    with pytest.raises(ValueError):
        OptimizerConfig(publication="invalid")
    with pytest.raises(ValueError):
        OptimizerConfig(verification_quantile=0)


def test_snapshot_metadata_from_actual_runner():
    from verl_speco.integration.vllm_runtime import SpecoVLLMColocateWorkerExtension

    w = window(row())
    del w["runtime"]
    cfg = NS(
        speculative_config=NS(
            num_speculative_tokens=7, enable_adaptive_verification=True
        ),
        scheduler_config=NS(max_num_seqs=8),
    )
    runner = NS(
        vllm_config=cfg,
        adaptive_verification=None,
        _speco_verification_metrics=NS(snapshots=lambda cursors: [w]),
    )
    result = SpecoVLLMColocateWorkerExtension.speco_verification_snapshots(
        NS(model_runner=runner)
    )
    assert result[0]["runtime"] == dict(av=False, capacity=8, maximum=7, schedule=[])
    assert "runtime" not in w


def test_trainer_writes_recommendation(tmp_path, monkeypatch):
    import json
    import sys
    from verl_speco.integration.speculation_feedback import collect_feedback

    source = window(row())
    server = NS(speco_verification_snapshots=NS(remote=lambda cursors: [[source]]))
    trainer = NS(
        config={"trainer": {"default_local_dir": str(tmp_path)}},
        _speco_speculation_controller=controller(save_json=True),
        llm_server_manager=NS(server_handles=[server]),
    )
    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, timeout: refs))
    assert collect_feedback(trainer, 8)["speculation_optimizer/probe_engines"] == 1
    path = tmp_path / "speculation_recommendations.json"
    payload = json.loads(path.read_text())
    assert payload["step"] == 8
    assert payload["workers"]["a"]["candidate"] == [[1, 3, 7], [4, 4, 3], [5, 8, 7]]
    assert collect_feedback(trainer, 9) == {}
    assert json.loads(path.read_text()) == payload


def test_nearest_rank_uses_counts_and_preserves_unmeasured_regions():
    sample = row(4, steps=25)
    sample["verify_k"] = {"2": 94, "3": 1, "7": 5}
    sample["counts"].update(verified_tokens=226, cap_hits=5)
    r = observe(controller(), window(sample))
    assert r["changes"][0]["k"] == 3
    sample["counts"]["verified_tokens"] += 1
    assert observe(controller(), window(sample))["decision"] == "hold"
