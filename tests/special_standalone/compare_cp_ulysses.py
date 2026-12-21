# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare Ulysses attention and loss math with a full-sequence reference.

Run with torchrun --standalone --nproc-per-node=2 tests/special_standalone/compare_cp_ulysses.py
Use --device npu --backend hccl on an Ascend host.
"""

import argparse
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from verl_speco.backends.dflash_trainer_backend import (
    _create_dflash_dense_attention_mask,
)
from verl_speco.backends.lk_loss import negative_log_acceptance_loss
from verl_speco.models.dflash.modeling_dflash import DFlashAttention
from verl_speco.trainer.context_parallel_loss import cp_loss_sum


def compare(name, actual, expected, atol, rtol, rank):
    actual, expected = actual.detach().float(), expected.detach().float()
    error = (actual - expected).abs().max().item()
    ok = torch.allclose(actual, expected, atol=atol, rtol=rtol)
    if rank == 0:
        print(f"{name}: max_abs={error:.8g} {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        raise AssertionError(f"{name} differs (rank={rank}, max_abs={error})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(args.device, local_rank)
    getattr(torch, args.device).set_device(device)
    dist.init_process_group(
        args.backend or ("nccl" if args.device == "cuda" else "hccl")
    )
    size = dist.get_world_size()
    if size not in (2, 4):
        raise ValueError("Use 2 or 4 ranks")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    atol = (
        args.atol
        if args.atol is not None
        else (2e-5 if dtype == torch.float32 else 3e-2)
    )
    rtol = (
        args.rtol
        if args.rtol is not None
        else (2e-4 if dtype == torch.float32 else 3e-2)
    )
    torch.manual_seed(22)
    config = SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )
    reference = DFlashAttention(config).to(device=device, dtype=dtype)
    parallel = DFlashAttention(config).to(device=device, dtype=dtype)
    parallel.load_state_dict(reference.state_dict())
    context_length, block_size, blocks = 16, 2, size * 2
    context = torch.randn(1, context_length, 32, device=device, dtype=dtype)
    draft = torch.randn(1, blocks * block_size, 32, device=device, dtype=dtype)
    anchors = torch.arange(2, 2 + blocks, device=device).unsqueeze(0)
    keep = torch.ones_like(anchors, dtype=torch.bool)
    keep[:, -1] = False
    docs = torch.zeros((1, context_length), device=device, dtype=torch.long)
    mask = _create_dflash_dense_attention_mask(
        anchors, keep, context_length, block_size, document_ids=docs
    )
    positions = (
        anchors.unsqueeze(-1) + torch.arange(block_size, device=device)
    ).flatten(1)
    context_positions = torch.arange(context_length, device=device).unsqueeze(0)
    full_out = reference(
        draft, context, positions, context_positions, dense_attention_mask=mask
    )
    local_blocks = blocks // size
    start, end = (
        rank * local_blocks * block_size,
        (rank + 1) * local_blocks * block_size,
    )
    cstart, cend = rank * context_length // size, (rank + 1) * context_length // size
    layout = {
        "method": "ulysses",
        "group": dist.group.WORLD,
        "block_size": block_size,
        "global_anchor_positions": anchors,
    }
    local_out = parallel(
        draft[:, start:end],
        context[:, cstart:cend],
        positions[:, start:end],
        context_positions[:, cstart:cend],
        dense_attention_mask=mask,
        cp_layout=layout,
    )
    compare("attention output", local_out, full_out[:, start:end], atol, rtol, rank)

    # Synthetic labels and teacher distributions exercise the same CE, L1, LK
    # and cp_loss_sum math, without claiming to run a full training backend.
    torch.manual_seed(23)
    head = torch.randn(32, 11, device=device, dtype=torch.float32)
    teacher = torch.softmax(
        torch.randn(1, blocks * block_size, 11, device=device), dim=-1
    )
    labels = torch.randint(0, 11, (1, blocks * block_size), device=device)
    weights = keep.repeat_interleave(block_size, dim=1).float()
    weights[:, ::3] *= 0.5

    def terms(output, target, label, weight):
        logits = output.float() @ head
        probs = logits.softmax(dim=-1)
        ce = F.cross_entropy(
            logits.flatten(0, 1), label.flatten(), reduction="none"
        ).view_as(weight)
        l1 = (probs - target).abs().sum(-1)
        lk = negative_log_acceptance_loss(probs, target)
        return tuple((value * weight).sum() for value in (ce, l1, lk))

    full_terms = terms(full_out, teacher, labels, weights)
    local_terms = terms(
        local_out, teacher[:, start:end], labels[:, start:end], weights[:, start:end]
    )
    local_den = weights[:, start:end].sum()
    full_den = weights.sum()
    coefficients = (1.0, 0.3, 0.2)
    local_num = cp_loss_sum(
        local_terms, (local_den,) * 3, coefficients, dist.group.WORLD
    )
    reference_loss = sum(
        c * n / full_den for c, n in zip(coefficients, full_terms, strict=True)
    )
    global_num = local_num.detach().clone()
    dist.all_reduce(global_num)
    compare("combined loss", global_num / full_den, reference_loss, atol, rtol, rank)
    for name, local, full in zip(
        ("CE", "L1", "LK"), local_terms, full_terms, strict=True
    ):
        total = local.detach().clone()
        dist.all_reduce(total)
        compare(name, total / full_den, full / full_den, atol, rtol, rank)
    reference_loss.backward()
    (local_num / full_den).backward()
    for (name, expected), (_, actual) in zip(
        reference.named_parameters(), parallel.named_parameters(), strict=True
    ):
        dist.all_reduce(actual.grad)
        compare(f"gradient {name}", actual.grad, expected.grad, atol, rtol, rank)
    if rank == 0:
        print("PASS: attention and synthetic loss comparison", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
