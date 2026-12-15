# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Bounded host-buffer reuse; callers release only after D2H and serialization."""

import threading
import time


class CaptureBufferPool:
    def __init__(self, max_bytes=64 << 20):
        self.max_bytes = max_bytes
        self._bytes = 0
        self._free = {}
        self._events = {}
        self._lock = threading.Lock()

    def _take(self, shape, dtype):
        key = (shape, dtype)
        with self._lock:
            entries = self._free.get(key)
            if not entries:
                return None
            result = entries.pop()
            self._bytes -= result.numel() * result.element_size()
            if not entries:
                del self._free[key]
            return result

    def acquire(self, tensor, *, stats=None):
        cached = self._take(tuple(tensor.shape), tensor.dtype)
        if cached is not None:
            if stats is not None:
                stats["pool_hits"] += 1
            return cached
        return self._allocate(tensor, stats)

    @staticmethod
    def _allocate(tensor, stats):
        import torch

        started = time.perf_counter() if stats is not None else None
        result = torch.empty_like(tensor, device="cpu", pin_memory=True)
        if stats is not None:
            stats["pool_allocations"] += 1
            stats["pool_alloc_host_s"] += time.perf_counter() - started
        return result

    def acquire_rows(self, tensor, queue, stats=None):
        """Borrow a larger cached slab only if its unused rows fit the export budget."""
        rows = tensor.shape[0]
        exact = self._take(tuple(tensor.shape), tensor.dtype)
        if exact is not None:
            if stats is not None:
                stats["pool_hits"] += 1
            return exact, 0
        capacity = 1 << (rows - 1).bit_length()
        if 0 < rows < capacity:
            slab = self._take((capacity, *tensor.shape[1:]), tensor.dtype)
            if slab is not None:
                extra = (slab.numel() - tensor.numel()) * tensor.element_size()
                if queue.reserve_failure(extra, new_task=False) is None:
                    if stats is not None:
                        stats["pool_larger_hits"] += 1
                    return slab, extra
                self.release([slab])
        return self._allocate(tensor, stats), 0

    def release(self, tensors):
        with self._lock:
            for tensor in tensors:
                size = tensor.numel() * tensor.element_size()
                if self._bytes + size <= self.max_bytes:
                    key = (tuple(tensor.shape), tensor.dtype)
                    self._free.setdefault(key, []).append(tensor)
                    self._bytes += size

    def acquire_event(self, device, timing=False):
        import torch

        key = (str(device), timing)
        with self._lock:
            events = self._events.get(key)
            if events:
                return events.pop()
        return torch.get_device_module(device).Event(enable_timing=timing)

    def release_events(self, device, events, timing=False):
        key = (str(device), timing)
        with self._lock:
            target = self._events.setdefault(key, [])
            target.extend(events[: max(0, 64 - len(target))])
