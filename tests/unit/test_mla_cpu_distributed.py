# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise real MLA training with two CPU processes and Gloo."""

from copy import deepcopy

import pytest
import torch
import torch.distributed as dist

from standalone_test_utils import collect_gloo_workers, gloo_process_group
from verl_speco.models.dflash.draft_attention.mla import DFlashMLAAttention
from verl_speco.models.dspark import DSparkConfig


def _mla_worker(rank, port, strategy, results):
    torch.set_num_threads(1)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=45):
        torch.manual_seed(17)
        config = DSparkConfig(
            draft_attn="mla",
            hidden_size=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            max_position_embeddings=32,
        )
        raw = DFlashMLAAttention(config)
        reference = deepcopy(raw)
        hidden = torch.randn(2, 3, 16)
        context = torch.randn(2, 4, 16)
        draft_positions = torch.arange(4, 7).expand(2, -1)
        context_positions = torch.arange(4).expand(2, -1)
        reference(
            hidden, context, draft_positions, context_positions
        ).square().mean().backward()

        if strategy == "ddp":
            model = torch.nn.parallel.DistributedDataParallel(
                raw, broadcast_buffers=False
            )
        else:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            fully_shard(raw, mesh=init_device_mesh("cpu", (2,)))
            model = raw

        local = slice(rank, rank + 1)
        model(
            hidden[local],
            context[local],
            draft_positions[local],
            context_positions[local],
        ).square().mean().backward()

        def full(tensor):
            return tensor.full_tensor() if strategy == "fsdp2" else tensor

        gradient_error = 0.0
        for parameter, expected in zip(
            raw.parameters(), reference.parameters(), strict=True
        ):
            assert parameter.grad is not None
            gradient = full(parameter.grad)
            assert torch.isfinite(gradient).all()
            gradient_error = max(
                gradient_error, (gradient - expected.grad).abs().max().item()
            )

        torch.optim.SGD(model.parameters(), lr=0.1).step()
        torch.optim.SGD(reference.parameters(), lr=0.1).step()
        parameter_error = 0.0
        for parameter, expected in zip(
            raw.parameters(), reference.parameters(), strict=True
        ):
            parameter_error = max(
                parameter_error, (full(parameter) - expected).abs().max().item()
            )
        results.put((rank, gradient_error, parameter_error))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
def test_mla_cpu_two_ranks_match_single_process(strategy):
    rows = collect_gloo_workers(
        _mla_worker,
        lambda rank, port, results: (rank, port, strategy, results),
        timeout=90,
    )
    for _, gradient_error, parameter_error in rows:
        assert gradient_error < 1e-5
        assert parameter_error < 1e-5


def _mla_training_worker(rank, port, strategy, confidence, results, algorithm="dspark"):
    from mla_test_utils import make_mla_training_model, mla_training_inputs

    torch.set_num_threads(1)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=60):
        torch.manual_seed(101)
        raw = make_mla_training_model(confidence=confidence, algorithm=algorithm)
        reference = deepcopy(raw)
        if strategy == "ddp":
            model = torch.nn.parallel.DistributedDataParallel(
                raw, broadcast_buffers=False
            )
        else:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import fully_shard

            mesh = init_device_mesh("cpu", (2,))
            for layer in raw.draft_model.layers:
                fully_shard(layer, mesh=mesh)
            fully_shard(raw, mesh=mesh)
            model = raw
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        gradient_error = parameter_error = 0.0

        def full(tensor):
            return tensor.full_tensor() if strategy == "fsdp2" else tensor

        for step in range(2):
            torch.manual_seed(201 + step)
            inputs = mla_training_inputs()
            rng = torch.get_rng_state()
            reference_optimizer.zero_grad(set_to_none=True)
            reference(**inputs)[0].backward()
            torch.set_rng_state(rng)
            optimizer.zero_grad(set_to_none=True)
            if rank == 1:
                inputs["loss_mask"] = torch.zeros_like(inputs["loss_mask"])
            result = model(**inputs)
            assert torch.isfinite(result[0])
            if rank == 1:
                assert result[0].item() == 0.0
            count = result[5]["ce_weighted_token_count"].detach().clone()
            global_count = count.clone()
            dist.all_reduce(global_count)
            assert global_count.item() > 0
            (result[0] * count * dist.get_world_size() / global_count).backward()
            for parameter, expected in zip(
                raw.parameters(), reference.parameters(), strict=True
            ):
                if not parameter.requires_grad:
                    continue
                assert parameter.grad is not None
                gradient = full(parameter.grad)
                assert torch.isfinite(gradient).all()
                gradient_error = max(
                    gradient_error, (gradient - expected.grad).abs().max().item()
                )
            optimizer.step()
            reference_optimizer.step()
            for parameter, expected in zip(
                raw.parameters(), reference.parameters(), strict=True
            ):
                parameter_error = max(
                    parameter_error, (full(parameter) - expected).abs().max().item()
                )
        results.put((rank, gradient_error, parameter_error))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
@pytest.mark.parametrize("confidence", [False, True])
def test_mla_full_training_zero_supervision_rank(strategy, confidence):
    rows = collect_gloo_workers(
        _mla_training_worker,
        lambda rank, port, results: (rank, port, strategy, confidence, results),
        timeout=120,
    )
    for _, gradient_error, parameter_error in rows:
        assert gradient_error < 1e-5
        assert parameter_error < 1e-5


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
def test_dflash_mla_training_zero_supervision_rank(strategy):
    rows = collect_gloo_workers(
        _mla_training_worker,
        lambda rank, port, results: (rank, port, strategy, False, results, "dflash"),
        timeout=120,
    )
    for _, gradient_error, parameter_error in rows:
        assert gradient_error < 1e-5
        assert parameter_error < 1e-5
