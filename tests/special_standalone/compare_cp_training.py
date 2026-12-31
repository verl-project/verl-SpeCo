# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare DSpark full-batch and CP/FSDP2 training on synthetic data.

PYTHONPATH=. torchrun --standalone --nproc-per-node=2 tests/special_standalone/compare_cp_training.py
"""

import argparse
import copy
import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.backends.target_hidden import gather_aligned_target_hidden
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def full(tensor):
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def check(name, actual, expected, rank, atol, rtol):
    actual, expected = actual.detach().float(), expected.detach().float()
    delta = (actual - expected).abs().max().item()
    passed = torch.allclose(actual, expected, atol=atol, rtol=rtol)
    if rank == 0:
        print(f"{name}: max_abs={delta:.8g} {'PASS' if passed else 'FAIL'}", flush=True)
    if not passed:
        raise AssertionError(f"{name} mismatch on rank {rank}: {delta}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    parser.add_argument("--backend", default=None)
    parser.add_argument("--method", choices=("ulysses",), default="ulysses")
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
        args.backend or ("nccl" if args.device == "cuda" else "hccl")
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
    cases = (
        ("CE", 0.0, 0.0, None, False, False, False),
        ("CE+L1", 0.7, 0.0, None, False, False, False),
        ("CE+LK", 0.0, 0.7, None, False, False, False),
        ("CE+confidence-greedy", 0.0, 0.0, "greedy", False, False, False),
        ("CE+L1+confidence-probabilistic", 0.7, 0.0, "probabilistic", False, False, False),
        ("CE+confidence-empty-rank", 0.0, 0.0, "greedy", True, False, False),
        ("D-PACE+L1+confidence", 0.7, 0.0, "greedy", False, True, False),
        ("D-PACE+LK-empty-rank", 0.0, 0.7, None, True, True, False),
        ("adaptive-LK+L1", 0.7, 0.7, None, False, False, True),
        ("D-PACE+adaptive-LK+confidence", 0.7, 0.7, "greedy", True, True, True),
    )
    for case, l1, lk, confidence_mode, empty_rank, dpace, adaptive in cases:
        torch.manual_seed(712)
        config = DSparkConfig(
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
            enable_confidence_head=confidence_mode is not None,
            confidence_head_with_markov=True,
        )
        model = DSparkTrainingModel(
            DSparkDraftModel(config),
            block_size=2,
            num_anchors=size * 2,
            ce_loss_alpha=1.0,
            l1_loss_alpha=l1,
            lk_loss_alpha=lk,
            lk_loss_type="adaptive_hybrid" if adaptive else "alpha",
            confidence_head_alpha=0.5 if confidence_mode else 0.0,
            confidence_target_mode=confidence_mode or "greedy",
            per_position_loss_weight="dpace" if dpace else "fixed_exp_decay",
            distribution_loss_impl="eager",
        ).to(device=device, dtype=dtype)
        reference = copy.deepcopy(model)
        parallel = fully_shard(model)
        attention_outputs = {}

        def save_attention(name, outputs=attention_outputs):
            def hook(_module, _inputs, output):
                outputs[name] = output.detach()

            return hook

        reference.draft_model.layers[0].self_attn.register_forward_hook(
            save_attention("reference")
        )
        parallel.draft_model.layers[0].self_attn.register_forward_hook(
            save_attention("parallel")
        )
        optimizer = torch.optim.SGD(parallel.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        length, block_size, block_count = 16, 2, size * 2
        tokens = torch.randint(0, 31, (1, length), device=device)
        features = torch.randn(1, length, 32, device=device, dtype=dtype)
        target = torch.randn(1, length, 32, device=device, dtype=dtype)
        head = torch.randn(32, 32, device=device, dtype=dtype)
        mask = torch.ones((1, length), device=device)
        docs = torch.zeros((1, length), device=device, dtype=torch.long)
        anchors = torch.arange(2, 2 + block_count, device=device).unsqueeze(0)
        if dpace:
            docs[:, 7:] = 1
            values = [1, 2, 3, 7] if size == 2 else [0, 1, 2, 3, 4, 7, 8, 9]
            anchors = torch.tensor([values], device=device)
        keep = torch.ones_like(anchors, dtype=torch.bool)
        if empty_rank:
            keep[:, :2] = False
            anchors[:, :2] = 0
        b0, b1 = rank * 2, (rank + 1) * 2
        c0, c1 = rank * length // size, (rank + 1) * length // size
        common = {
            "input_ids": tokens,
            "loss_mask": mask,
            "lm_head_weight": head,
            "document_ids": docs,
        }
        ref = reference(
            **common,
            hidden_states_list=[features],
            target_last_hidden_states=target,
            preselected_anchor_positions=anchors,
            preselected_anchor_keep_mask=keep,
        )
        local_anchors, local_keep = anchors[:, b0:b1], keep[:, b0:b1]
        labels = (
            local_anchors.unsqueeze(-1) + torch.arange(block_size, device=device) + 1
        )
        aligned = gather_aligned_target_hidden(target, labels, local_keep)
        layout = {
            "method": args.method,
            "group": dist.group.WORLD,
            "context_indices": torch.arange(c0, c1, device=device).unsqueeze(0),
            "global_anchor_positions": anchors,
            "global_anchor_keep_mask": keep,
            "block_start": b0,
            "document_ids": docs,
        }
        result = parallel(
            **common,
            hidden_states_list=[features[:, c0:c1]],
            preselected_anchor_positions=local_anchors,
            preselected_anchor_keep_mask=local_keep,
            cp_prepared=True,
            cp_aligned_target_hidden=aligned,
            cp_group=dist.group.WORLD,
            cp_layout=layout,
        )
        check(
            f"{case} attention output",
            attention_outputs["parallel"],
            attention_outputs["reference"][:, b0 * block_size : b1 * block_size],
            rank,
            atol,
            rtol,
        )
        local_loss, ref_loss = result[0], ref[0]
        local_den = result[5]["ce_weighted_token_count"]
        total_den = local_den.clone()
        dist.all_reduce(total_den)
        training_den = torch.where(total_den > 0, total_den, torch.ones_like(total_den))
        total_loss = local_loss.detach().clone()
        dist.all_reduce(total_loss)
        check(
            f"{case} loss",
            total_loss / training_den,
            ref_loss,
            rank,
            atol,
            rtol,
        )
        ref_loss.backward()
        (local_loss * size / training_den).backward()
        ref_parameters = dict(reference.named_parameters())
        for name, parameter in parallel.named_parameters():
            expected = ref_parameters[name]
            if parameter.grad is None and expected.grad is None:
                continue
            if parameter.grad is None or expected.grad is None:
                raise AssertionError(f"{case} {name}: gradient missing")
            check(
                f"{case} gradient {name}",
                full(parameter.grad),
                expected.grad,
                rank,
                atol,
                rtol,
            )
        optimizer.step()
        reference_optimizer.step()
        for name, parameter in parallel.named_parameters():
            check(
                f"{case} update {name}",
                full(parameter),
                ref_parameters[name],
                rank,
                atol,
                rtol,
            )
        dist.barrier()
    if rank == 0:
        print("PASS: DSpark CP/FSDP2 loss, gradients and optimizer update", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
