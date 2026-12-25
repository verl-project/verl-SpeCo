# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Backend-specific MRV2 bindings. Do not initialize devices on the trainer."""

from importlib import import_module


def runner_class(ascend):
    if ascend:
        return import_module("vllm_ascend.worker.v2.model_runner").NPUModelRunner
    return import_module("vllm.v1.worker.gpu.model_runner").GPUModelRunner


def graph_manager(runner):
    return getattr(runner, "aclgraph_manager", None) or getattr(
        runner, "cudagraph_manager", None
    )


def npu_eager(runner):
    config = getattr(getattr(runner, "vllm_config", None), "model_config", None)
    return str(getattr(runner, "device", "")).split(":")[0] == "npu" and bool(
        getattr(config, "enforce_eager", False)
    )


def npu_stats(device, data, api):
    if api is None or not api.is_initialized():
        return
    data["npu_available"] = 1
    for key, name in (
        ("allocated_mib", "memory_allocated"),
        ("reserved_mib", "memory_reserved"),
        ("npu_util_pct", "utilization"),
        ("temperature_c", "temperature"),
    ):
        try:
            value = getattr(api, name)(device)
            data[key] = float(value) / (2**20 if key.endswith("mib") else 1)
        except Exception:
            continue
