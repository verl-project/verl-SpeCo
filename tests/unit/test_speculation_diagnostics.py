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
