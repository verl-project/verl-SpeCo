# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""CPU layout policy for one packed batch. All ranges are half-open."""


def plan_cp_groups(ranks_per_node: int, nodes: int, size: int, method: str):
    """One logical replica per group. Its first rank owns the worker pool."""
    if type(size) is not int or size < 1 or ranks_per_node % size:
        raise ValueError(
            "context_parallel_size must be positive and divide nproc_per_node"
        )
    if size > 1 and method != "ulysses":
        raise ValueError("context_parallel_method must be ulysses")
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
