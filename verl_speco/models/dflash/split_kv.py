# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Small-tensor Split-KV reference, with differentiable distributed merging."""

import math

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn


def split_kv_attention(q, k, v, allowed, group):
    """Merge local K/V contributions. Q is already gathered across the group.

    This dense reference is for correctness testing, not long-sequence training.
    """
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(
        q.shape[-1]
    )
    scores = scores.masked_fill(~allowed, -torch.inf)
    local_max = scores.amax(dim=-1)
    valid = torch.isfinite(local_max)
    safe_max = torch.where(valid, local_max, torch.zeros_like(local_max))
    exp_scores = torch.exp(scores - safe_max.unsqueeze(-1))
    exp_scores = torch.where(allowed, exp_scores, torch.zeros_like(exp_scores))
    local_sum = exp_scores.sum(dim=-1)
    local_out = torch.matmul(exp_scores, v.float())
    global_max = local_max.detach().clone()
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)
    global_max = torch.where(
        torch.isfinite(global_max), global_max, torch.zeros_like(global_max)
    )
    factor = torch.where(
        valid, torch.exp(safe_max - global_max), torch.zeros_like(safe_max)
    )
    denominator = dist_nn.all_reduce(local_sum * factor, group=group)
    numerator = dist_nn.all_reduce(local_out * factor.unsqueeze(-1), group=group)
    return (numerator / denominator.clamp_min(1e-20).unsqueeze(-1)).to(q.dtype)
