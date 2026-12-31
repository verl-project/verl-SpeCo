# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare real DFlash2 CE/selector and FSDP2 updates on two or four devices.

PYTHONPATH=. torchrun --standalone --nproc-per-node=2 \
    tests/special_standalone/compare_dflash2_cp_training.py --device npu
"""

import argparse
import copy
import os

import torch
import torch.distributed as dist
from compare_cp_training import check, full
from torch.distributed.fsdp import fully_shard

from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
from verl_speco.backends.target_hidden import gather_aligned_target_hidden
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "npu"), default="npu")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--rtol", type=float, default=None)
    args = parser.parse_args()
    if args.device == "npu":
        import torch_npu  # noqa: F401

    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(args.device, local_rank)
    getattr(torch, args.device).set_device(device)
    dist.init_process_group(
        args.backend or ("hccl" if args.device == "npu" else "nccl")
    )
    rank, size = dist.get_rank(), dist.get_world_size()
    if size not in (2, 4):
        raise ValueError("Use 2 or 4 ranks")
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    atol = (
        args.atol
        if args.atol is not None
        else (3e-5 if dtype == torch.float32 else 5e-2)
    )
    rtol = (
        args.rtol
        if args.rtol is not None
        else (3e-4 if dtype == torch.float32 else 5e-2)
    )

    for case, coverage, empty_rank, tiny_weight, dpace, adaptive in (
        ("full coverage", "full", False, False, False, False),
        ("no coverage", "none", False, False, False, False),
        ("uneven coverage", "uneven", False, False, False, False),
        ("empty rank", "full", True, False, False, False),
        ("tiny weights", "full", False, True, False, False),
        ("D-PACE+selector", "full", False, False, True, False),
        ("adaptive LK+selector", "full", False, False, False, True),
        ("D-PACE+adaptive LK+selector empty rank", "full", True, False, True, True),
    ):
        torch.manual_seed(712)
        config = DFlash2Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=32,
            num_target_layers=4,
            num_context_layers=1,
            target_hidden_size=32,
            target_num_hidden_layers=4,
            target_layer_ids=[1],
            mask_token_id=31,
            block_size=2,
            conv_group_size=4,
            selector_rank=8,
            selector_top_k=32 if coverage == "full" else 2,
        )
        model = DFlash2TrainingModel(
            DFlash2DraftModel(config),
            block_size=2,
            num_anchors=size * 2,
            selector_loss_weight=0.7,
            front_position_count=1 if tiny_weight else 0,
            front_position_weight=1e-8 if tiny_weight else 1.0,
            per_position_loss_weight="dpace" if dpace else "fixed_exp_decay",
            lk_loss_alpha=0.4 if adaptive else 0.0,
            lk_loss_type="adaptive_hybrid" if adaptive else "alpha",
        ).to(device=device, dtype=dtype)
        reference = copy.deepcopy(model)
        parallel = fully_shard(model)
        optimizer = torch.optim.SGD(parallel.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        length = 16
        tokens = torch.randint(0, 31, (1, length), device=device)
        features = torch.randn(1, length, 32, device=device, dtype=dtype)
        target = torch.randn(1, length, 32, device=device, dtype=dtype)
        head = torch.randn(32, 32, device=device, dtype=dtype)
        if coverage != "full":
            head.zero_()
            candidates = (
                torch.zeros(32, device=device, dtype=dtype)
                .topk(2, sorted=False)
                .indices.tolist()
            )
            hit = candidates[0]
            tokens.fill_(next(token for token in range(32) if token not in candidates))
            if coverage == "uneven":
                tokens[:, 5] = hit
        docs = torch.zeros((1, length), device=device, dtype=torch.long)
        anchors = torch.arange(2, 2 + size * 2, device=device).unsqueeze(0)
        if dpace:
            docs[:, 7:] = 1
            anchors = torch.tensor(
                [[1, 2, 3, 7] if size == 2 else [0, 1, 2, 3, 4, 7, 8, 9]], device=device
            )
        keep = torch.ones_like(anchors, dtype=torch.bool)
        if empty_rank:
            keep[:, :2] = False
            anchors[:, :2] = 0
        b0, b1 = rank * 2, (rank + 1) * 2
        c0, c1 = rank * length // size, (rank + 1) * length // size
        common = {
            "input_ids": tokens,
            "loss_mask": torch.ones_like(tokens),
            "lm_head_weight": head,
            "document_ids": docs,
        }
        expected = reference(
            **common,
            hidden_states_list=[features],
            target_last_hidden_states=target,
            preselected_anchor_positions=anchors,
            preselected_anchor_keep_mask=keep,
        )
        layout = {
            "method": "ulysses",
            "group": dist.group.WORLD,
            "context_indices": torch.arange(c0, c1, device=device).unsqueeze(0),
            "global_anchor_positions": anchors,
            "global_anchor_keep_mask": keep,
            "block_start": b0,
            "document_ids": docs,
        }
        actual = parallel(
            **common,
            hidden_states_list=[features[:, c0:c1]],
            preselected_anchor_positions=anchors[:, b0:b1],
            preselected_anchor_keep_mask=keep[:, b0:b1],
            cp_aligned_target_hidden=gather_aligned_target_hidden(
                target,
                anchors[:, b0:b1].unsqueeze(-1) + torch.arange(2, device=device),
                keep[:, b0:b1],
            ),
            cp_prepared=True,
            cp_group=dist.group.WORLD,
            cp_layout=layout,
        )
        denominator = actual[5]["ce_weighted_token_count"].clone()
        dist.all_reduce(denominator)
        denominator = torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
        total_loss = actual[0].detach().clone()
        dist.all_reduce(total_loss)
        check(f"{case} loss", total_loss / denominator, expected[0], rank, atol, rtol)
        expected[0].backward()
        (actual[0] * size / denominator).backward()
        ref_params = dict(reference.named_parameters())
        for name, param in parallel.named_parameters():
            ref = ref_params[name]
            if param.grad is None and ref.grad is None:
                continue
            if param.grad is None or ref.grad is None:
                raise AssertionError(f"{case} {name}: gradient missing")
            check(
                f"{case} gradient {name}", full(param.grad), ref.grad, rank, atol, rtol
            )
        optimizer.step()
        reference_optimizer.step()
        for name, param in parallel.named_parameters():
            check(
                f"{case} update {name}", full(param), ref_params[name], rank, atol, rtol
            )
        dist.barrier()
    if rank == 0:
        print(
            "PASS: DFlash2 Ulysses/FSDP2 CE, selector, D-PACE and adaptive LK",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
