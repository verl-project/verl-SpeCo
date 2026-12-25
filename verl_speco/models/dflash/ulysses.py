# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Differentiable sequence/head exchange for DFlash Ulysses."""

import torch
import torch.distributed as dist


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, scatter_dim, gather_dim, group):
        ctx.scatter_dim, ctx.gather_dim, ctx.group = scatter_dim, gather_dim, group
        size = dist.get_world_size(group)
        if tensor.shape[scatter_dim] % size:
            raise ValueError("Ulysses exchange dimension must divide CP size")
        send = torch.stack(torch.chunk(tensor, size, dim=scatter_dim)).contiguous()
        received = torch.empty_like(send)
        dist.all_to_all_single(received, send, group=group)
        return torch.cat(received.unbind(0), dim=gather_dim).contiguous()

    @staticmethod
    def backward(ctx, grad):
        return (
            _Exchange.apply(grad, ctx.gather_dim, ctx.scatter_dim, ctx.group),
            None,
            None,
            None,
        )


def exchange(tensor, scatter_dim, gather_dim, group):
    return _Exchange.apply(tensor, scatter_dim, gather_dim, group)
