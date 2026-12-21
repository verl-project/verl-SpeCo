# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""CPU layout policy for one packed batch. All ranges are half-open."""

from collections import Counter
from heapq import heapify, heappop, heappush

import numpy as np


def plan_cp_groups(ranks_per_node: int, nodes: int, size: int, method: str):
    """One logical replica per group. Its first rank owns the worker pool."""
    if type(size) is not int or size < 1 or ranks_per_node % size:
        raise ValueError(
            "context_parallel_size must be positive and divide nproc_per_node"
        )
    if size > 1 and method not in ("ulysses", "split_kv"):
        raise ValueError("context_parallel_method must be ulysses or split_kv")
    return tuple(
        tuple(range(start, start + size))
        for start in range(0, ranks_per_node * nodes, size)
    )


def _equal_ranges(count: int, size: int, minimum: int = 0):
    width = max(minimum, (count + size - 1) // size)
    return tuple((i * width, (i + 1) * width) for i in range(size))


def plan_block_ranges(num_blocks: int, size: int):
    """Indices past num_blocks are dummy blocks with keep=False."""
    return _equal_ranges(num_blocks, size, minimum=1)


def plan_ulysses_chunks(context_length: int, size: int):
    """Return one contiguous range per rank, including tail padding."""
    return _equal_ranges(context_length, size)


def estimate_chunk_costs(
    chunks, anchors, document_starts, keep, block_size: int, windows=(None,)
):
    """Count visible query/key pairs per chunk using one start per anchor.

    Provide one window per layer (None for full attention). No token-sized mask.
    """
    starts, ends = np.asarray(chunks, dtype=np.int64).T
    valid = np.asarray(keep, dtype=bool).reshape(-1)
    right = np.asarray(anchors, dtype=np.int64).reshape(-1)[valid, None]
    left = np.asarray(document_starts, dtype=np.int64).reshape(-1)[valid, None]
    stop = np.minimum(right, ends)
    costs = np.zeros_like(starts)
    for window, layers in Counter(windows).items():
        begin = left if window is None else np.maximum(left, right - window)
        overlap = np.maximum(0, stop - np.maximum(begin, starts))
        costs += overlap.sum(axis=0) * block_size * layers
    return costs.tolist()


def plan_split_kv_chunks(
    context_length: int,
    size: int,
    *,
    anchors,
    document_starts,
    keep,
    block_size: int,
    windows=(None,),
):
    """Return each rank's context ranges in original position order."""
    width = (context_length + size - 1) // size
    per_rank = next(n for n in range(8, 0, -1) if width % n == 0)
    chunks = _equal_ranges(width * size, size * per_rank)
    costs = estimate_chunk_costs(
        chunks, anchors, document_starts, keep, block_size, windows
    )
    # Break equal-load ties by occupancy so zero-cost chunks spread evenly.
    available = [(0, 0, rank) for rank in range(size)]
    heapify(available)
    assigned = [[] for _ in range(size)]
    for index in sorted(range(len(chunks)), key=costs.__getitem__, reverse=True):
        load, count, rank = heappop(available)
        assigned[rank].append(chunks[index])
        if count + 1 < per_rank:
            heappush(available, (load + costs[index], count + 1, rank))
    return tuple(tuple(sorted(group)) for group in assigned)
