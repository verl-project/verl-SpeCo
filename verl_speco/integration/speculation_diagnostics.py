# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Best-effort diagnostics at existing reporting and publication boundaries."""

from functools import lru_cache
from .speculation_device import graph_manager
from time import perf_counter


@lru_cache(maxsize=1)
def _nvml():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml
    except Exception:
        return None


@lru_cache(maxsize=8)
def _handle(uuid):
    # CUDA_VISIBLE_DEVICES may reorder devices. Never guess the physical index.
    try:
        name = str(uuid)
        if not name.startswith(("GPU-", "MIG-")):
            name = "GPU-" + name
        return _nvml().nvmlDeviceGetHandleByUUID(name)
    except Exception:
        return None


def _gpu(device, data):
    import torch

    if str(device).split(":")[0] == "npu":
        from .speculation_device import npu_stats

        return npu_stats(device, data, getattr(torch, "npu", None))
    if device is None or torch.device(device).type == "cpu":
        return
    cuda = torch.get_device_module(device)
    if not cuda.is_initialized() or not hasattr(cuda, "get_device_properties"):
        return
    data["allocated_mib"] = cuda.memory_allocated(device) / 2**20
    data["reserved_mib"] = cuda.memory_reserved(device) / 2**20
    uuid = getattr(cuda.get_device_properties(device), "uuid", None)
    api = _nvml()
    if not uuid or api is None or (handle := _handle(uuid)) is None:
        return
    data["nvml_available"] = 1
    queries = {
        "sm_mhz": lambda: api.nvmlDeviceGetClockInfo(handle, api.NVML_CLOCK_SM),
        "temperature_c": lambda: api.nvmlDeviceGetTemperature(
            handle, api.NVML_TEMPERATURE_GPU
        ),
        "power_w": lambda: api.nvmlDeviceGetPowerUsage(handle) / 1000,
        "gpu_util_pct": lambda: api.nvmlDeviceGetUtilizationRates(handle).gpu,
        "device_used_mib": lambda: api.nvmlDeviceGetMemoryInfo(handle).used / 2**20,
    }
    for key, read in queries.items():
        try:
            data[key] = float(read())
        except Exception:
            continue


def _counts(metrics, suffix):
    return {
        name + suffix: len(getattr(metrics, name, ()))
        for name in ("timings", "details", "pending", "history")
    }


def snapshots(runner, metrics, cursors):
    """Keep snapshot errors visible. Diagnostics never modify retained windows."""
    try:
        data = _counts(metrics, "_before")
    except Exception:
        data = {}
    start = perf_counter()
    windows = metrics.snapshots(cursors)
    if not windows:
        return windows
    try:
        data["snapshot_ms"] = (perf_counter() - start) * 1000
        data.update(_counts(metrics, "_after"))
        data["pending_caps"] = len(getattr(runner, "_speco_pending_caps", None) or ())
        data["graphs"] = len(getattr(graph_manager(runner), "graphs", None) or ())
        data["policy_version"] = getattr(runner, "_speco_policy_version", 0)
        data["nvml_available"] = 0
        start = perf_counter()
        try:
            _gpu(getattr(runner, "device", None), data)
        except Exception:
            pass
        data["gpu_query_ms"] = (perf_counter() - start) * 1000
        return [*windows[:-1], dict(windows[-1], diagnostics=data)]
    except Exception:
        return windows


def snapshot_metrics(windows):
    result = {}
    multiple = len({w["worker"] for w in windows}) > 1
    for window in windows:
        values = window.get("diagnostics")
        if not isinstance(values, dict):
            continue
        prefix = (
            "spec_diag/" if not multiple else f"spec_diag/worker_{window['worker']}/"
        )
        result.update({prefix + key: value for key, value in values.items()})
    return result


def publication_metrics(reply, rollback):
    return {
        "speculation_optimizer/" + key: value
        for key, value in {
            "publication_rollback": int(rollback),
            "publication_applied": int(reply.get("status") == "applied"),
            **{
                k: reply[k]
                for k in ("publication_wait_ms", "publication_core_ms")
                if k in reply
            },
        }.items()
    }
