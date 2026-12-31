# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Inclusive Batch Size intervals. A K=0 region is an explicit opt-out."""


def expand(capacity, maximum, schedule):
    if min(capacity, maximum) < 1:
        raise ValueError("invalid speculation limits")
    values = [maximum] * capacity
    last = 0
    for start, end, k in sorted(schedule):
        if start <= last or start > end or k < 0:
            raise ValueError("invalid or overlapping K intervals")
        if not last and start != 1:
            raise ValueError("K schedule must start at one")
        if start > capacity:
            break
        # vLLM carries the most recent value through gaps and the tail.
        values[start - 1 :] = [min(k, maximum)] * (capacity - start + 1)
        last = end
    return values


def compress(values):
    result = []
    for b, k in enumerate(values, 1):
        if result and result[-1][2] == k:
            result[-1][1] = b
        else:
            result.append([b, b, k])
    return result


def dynamic_k_schedule(requests: int, capacity: int, k: int) -> list[list[int]]:
    """Start every batch at maximum K until measured trials justify a change."""
    if min(requests, capacity, k) < 1:
        raise ValueError("requests, capacity and K must be positive")
    return [[1, capacity, k]]
