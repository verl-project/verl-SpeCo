# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Device-agnostic accelerator helpers for CUDA/NPU/CPU paths."""

from __future__ import annotations

import torch

__all__ = [
    "accelerator_type",
    "current_stream_sync",
    "device_module",
    "device_name",
    "empty_cache",
    "is_accelerator_device",
    "mem_get_info",
    "synchronize",
]


def accelerator_type() -> str:
    """Return the current accelerator backend type without assuming one vendor."""
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None:
        try:
            is_available = bool(accelerator.is_available())
        except (AttributeError, RuntimeError):
            is_available = False
        if is_available:
            try:
                device = accelerator.current_accelerator()
            except (AttributeError, RuntimeError):
                device = None
            if device is not None:
                return str(getattr(device, "type", device))
    npu = getattr(torch, "npu", None)
    if npu is not None and callable(getattr(npu, "is_available", None)):
        try:
            if npu.is_available():
                return "npu"
        except RuntimeError:
            pass
    return "cpu"


def device_module(device: torch.device | str | None = None):
    """Return the torch device module (``torch.npu``, ``torch.xpu``, ...)."""
    if isinstance(device, torch.device):
        kind = device.type
    elif isinstance(device, str) and device:
        kind = device.split(":", 1)[0]
    else:
        kind = accelerator_type()
    if kind == "cpu":
        return torch
    try:
        return torch.get_device_module(kind)
    except (AttributeError, RuntimeError, ValueError):
        return getattr(torch, kind, torch)


def _normalize_device(device: torch.device | str | None) -> torch.device | None:
    if isinstance(device, str):
        return torch.device(device)
    return device


def is_accelerator_device(device: torch.device | str | None) -> bool:
    """Return whether the device resolves to a non-CPU accelerator."""
    device = _normalize_device(device)
    if isinstance(device, torch.device):
        return device.type != "cpu"
    return accelerator_type() != "cpu"


def synchronize(device: torch.device | str | None = None) -> None:
    device = _normalize_device(device)
    module = device_module(device)
    sync = getattr(module, "synchronize", None)
    if callable(sync):
        sync(device) if device is not None else sync()


def current_stream_sync(device: torch.device | str) -> None:
    device = _normalize_device(device)
    module = device_module(device)
    current_stream = getattr(module, "current_stream", None)
    if callable(current_stream):
        stream = current_stream(device)
        stream_sync = getattr(stream, "synchronize", None)
        if callable(stream_sync):
            stream_sync()
            return
    synchronize(device)


def mem_get_info(device: torch.device | str | None = None) -> tuple[int, int]:
    device = _normalize_device(device)
    module = device_module(device)
    getter = getattr(module, "mem_get_info", None)
    if not callable(getter):
        raise RuntimeError(f"{module.__name__} does not expose mem_get_info")
    return getter(device) if device is not None else getter()


def empty_cache(device: torch.device | str | None = None) -> None:
    module = device_module(device)
    clearer = getattr(module, "empty_cache", None)
    if callable(clearer):
        clearer()


def device_name(device: torch.device | str | None = None) -> str:
    device = _normalize_device(device)
    module = device_module(device)
    getter = getattr(module, "get_device_name", None)
    if callable(getter):
        return str(getter(device) if device is not None else getter())
    if isinstance(device, torch.device):
        return device.type
    return accelerator_type()
