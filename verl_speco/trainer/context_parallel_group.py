# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Process groups for standalone context parallel training."""

import socket

import torch.distributed as dist


def build_context_parallel_group(cp_size: int, rank: int, world_size: int):
    """Create every CP group in the same order after checking actual hosts."""
    if type(cp_size) is not int or cp_size < 1 or world_size % cp_size:
        raise ValueError("context_parallel_size must divide the training world size")
    if cp_size == 1:
        return None
    if not dist.is_initialized():
        raise RuntimeError("Context parallelism requires distributed initialization")

    hosts = [None] * world_size
    dist.all_gather_object(hosts, socket.gethostname())
    groups = [range(start, start + cp_size) for start in range(0, world_size, cp_size)]
    if any(len({hosts[member] for member in group}) != 1 for group in groups):
        raise ValueError("Each context parallel group must be on one host")
    local_group = None
    for ranks in groups:
        group = dist.new_group(ranks=list(ranks))
        if rank in ranks:
            local_group = group
    return local_group
