# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0

from types import SimpleNamespace as NS

import pytest

from verl_speco.integration import speculation_diagnostics as diag


def test_snapshot_boundary(monkeypatch):
    def fail(*args):
        raise RuntimeError("no GPU")

    monkeypatch.setattr(diag, "_gpu", fail)
    history = [{"worker": "a"}, {"worker": "a"}]
    metrics = NS(history=history, timings=[1, 2], pending={1: 1})

    def read(cursors):
        assert cursors == {"a": 1}
        metrics.timings.clear()
        metrics.pending.clear()
        return history

    metrics.snapshots = read
    runner = NS(_speco_policy_version=3, cudagraph_manager=NS(graphs={1: 1}))
    windows = diag.snapshots(runner, metrics, {"a": 1})
    assert all("diagnostics" not in w for w in history)
    assert "diagnostics" not in windows[0]
    report = diag.snapshot_metrics(windows)
    assert report["spec_diag/timings_before"] == 2
    assert report["spec_diag/timings_after"] == 0
    assert report["spec_diag/pending_after"] == 0
    assert report["spec_diag/graphs"] == 1
    assert report["spec_diag/policy_version"] == 3
    assert report["spec_diag/nvml_available"] == 0
    windows.append({"worker": "b", "diagnostics": {"graphs": 2}})
    assert diag.snapshot_metrics(windows)["spec_diag/worker_b/graphs"] == 2
    metrics.snapshots = fail
    with pytest.raises(RuntimeError, match="no GPU"):
        diag.snapshots(runner, metrics, {})


def test_nvml_uses_uuid_and_skips_unsupported_queries(monkeypatch):
    import torch

    handles = []
    api = NS(
        nvmlDeviceGetHandleByUUID=lambda name: handles.append(name) or 1,
        nvmlDeviceGetPowerUsage=lambda handle: 265000,
    )
    monkeypatch.setattr(diag, "_nvml", lambda: api)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 2**20)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 2**21)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: NS(uuid="GPU-test")
    )
    data = {}
    diag._handle.cache_clear()
    try:
        diag._gpu("cuda:0", data)
        diag._gpu("cuda:0", data)
        assert handles == ["GPU-test"]
        assert data["power_w"] == 265
        assert data["reserved_mib"] == 2
        assert "sm_mhz" not in data
    finally:
        diag._handle.cache_clear()


@pytest.mark.parametrize(
    "payload,match",
    [
        ([[{"worker": "a", "sequence": 1, "rows": []}]], None),
        ([[{"worker": "a", "sequence": 1, "rows": []}], []], None),
        (
            [{"worker": "a", "sequence": 1, "rows": []}],
            "Expected snapshot list for replica 0 worker 0, got dict",
        ),
        (
            [[[{"worker": "a", "sequence": 1, "rows": []}], []]],
            "Expected snapshot dict for replica 0 worker 0 item 0, got list",
        ),
        (
            [[{"worker": "a"}]],
            "Expected snapshot dict for replica 0 worker 0 item 0, got dict",
        ),
    ],
)
def test_read_snapshots_validates_nested_shape(monkeypatch, payload, match):
    import sys
    from verl_speco.integration.speculation_adapter import VLLMSpeculationAdapter

    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, timeout=None: refs))
    if match is None:
        routes = {}
        windows = VLLMSpeculationAdapter.read_snapshots([payload], routes=routes)
        assert len(windows) == 1
        assert windows[0]["worker"] == "a"
        assert routes == {"a": 0}
    else:
        with pytest.raises(TypeError, match=match):
            VLLMSpeculationAdapter.read_snapshots([payload])


def test_collect_feedback_logs_to_stderr_when_root_logger_suppressed(
    monkeypatch, capsys
):
    import logging
    import sys
    from verl_speco.integration import speculation_feedback as fb

    root = logging.getLogger()
    old_level = root.level
    old_handlers = list(fb.logger.handlers)
    old_propagate = fb.logger.propagate
    old_fb_level = fb.logger.level
    try:
        root.setLevel(logging.CRITICAL)
        fb.logger.handlers.clear()
        fb.logger.propagate = True
        fb.logger.setLevel(logging.NOTSET)

        bad_server = NS(
            speco_verification_snapshots=NS(
                remote=lambda cursors: [{"worker": "a", "sequence": 1, "rows": []}]
            )
        )
        trainer = NS(
            config={
                "actor_rollout_ref": {
                    "rollout": {
                        "name": "vllm",
                        "drafter": {
                            "enable": True,
                            "speculative_algorithm": "DSPARK",
                            "workload_aware": {
                                "enabled": True,
                                "strategy": "auto",
                            },
                        },
                    }
                }
            },
            llm_server_manager=NS(server_handles=[bad_server]),
            total_training_steps=20,
        )
        monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, timeout=None: refs))
        metrics = fb.collect_feedback(trainer, 1, 10.0, step_s=20.0)
        assert metrics == {"speculation_optimizer/skip_reason/snapshot_error": 1}
        err = capsys.readouterr().err
        assert "[SpeculationPublisher] step=1 skipped=snapshot_error" in err
        assert "Expected snapshot list for replica 0 worker 0, got dict" in err

        # Outer unexpected exception should also be logged visibly to stderr.
        trainer._speco_speculation_controller.observe = lambda *a, **kw: (
            1 / 0
        )
        good_server = NS(
            speco_verification_snapshots=NS(
                remote=lambda cursors: [[{"worker": "a", "sequence": 1, "rows": []}], []]
            )
        )
        trainer.llm_server_manager = NS(server_handles=[good_server])
        assert fb.collect_feedback(trainer, 2, 10.0, step_s=20.0) == {}
        err2 = capsys.readouterr().err
        assert (
            "[SpeculationFeedback] step=2 failed to collect speculation feedback" in err2
        )
        assert "ZeroDivisionError" in err2
    finally:
        root.setLevel(old_level)
        fb.logger.handlers[:] = old_handlers
        fb.logger.propagate = old_propagate
        fb.logger.setLevel(old_fb_level)


def test_publisher_transitions_log_to_stderr_when_root_logger_suppressed(capsys):
    import logging
    from verl_speco.integration.speculation_feedback import (
        _ensure_visible_warning_logger,
    )
    from verl_speco.speculation.config import OptimizerConfig
    from verl_speco.speculation.publication import OnlinePublisher, Trial

    pub_logger = logging.getLogger("verl_speco.speculation.publication")
    root = logging.getLogger()
    old_root = root.level
    old_handlers = list(pub_logger.handlers)
    old_propagate = pub_logger.propagate
    old_level = pub_logger.level
    try:
        root.setLevel(logging.CRITICAL)
        pub_logger.handlers.clear()
        pub_logger.propagate = True
        pub_logger.setLevel(logging.NOTSET)
        _ensure_visible_warning_logger(pub_logger)

        pub = OnlinePublisher(OptimizerConfig(enabled=True, publication="online"))
        pub.last_step = 4
        trial = Trial(
            worker="w0",
            version=1,
            old=[[1, 256, 7]],
            new=[[1, 64, 7], [65, 128, 3], [129, 256, 7]],
            batch=65,
            k=3,
            started=4,
            baseline=0.12,
            versions=(0, 0, 0),
            controls={},
        )
        pub._decision("observing", trial)
        assert capsys.readouterr().err == ""

        pub._decision("trial_started", trial)
        err = capsys.readouterr().err
        assert "[SpeculationPublisher] step=4 decision=trial_started" in err
        assert "baseline=[[1, 256, 7]]" in err
        assert "trial=[[1, 64, 7], [65, 128, 3], [129, 256, 7]]" in err
    finally:
        root.setLevel(old_root)
        pub_logger.handlers[:] = old_handlers
        pub_logger.propagate = old_propagate
        pub_logger.setLevel(old_level)
