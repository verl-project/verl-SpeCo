# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Distributed regression tests for the online DDP drafter path.

`_full_training_group` must span every rank that holds a drafter replica
(DP x SP), not just the SP group. Wrapping DDP over the SP group alone leaves
the rollout replicas diverged and makes the `reduce_world_size` loss scaling
wrong. The trainer state-dict export must also recognize the DDP wrapper
instead of routing it through the FSDP2 state-dict API.
"""

from __future__ import annotations

import os
import socket

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")

from verl_speco.trainer.base_trainer import (  # noqa: E402
    DrafterBaseTrainer,
    _DrafterOptimizerState,
)

WORLD_SIZE = 4


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run(rank: int, world_size: int, port: int, checkpoint_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))

        trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        trainer.training_device_mesh = mesh
        trainer.training_process_group = mesh["sp"].get_group()
        trainer.training_group_world_size = mesh["sp"].size()

        # The DDP sync domain must cover both DP replicas and SP ranks.
        full_group = trainer._full_training_group()
        assert dist.get_world_size(full_group) == world_size
        assert trainer._full_training_world_size() == world_size

        model = torch.nn.Linear(4, 4, bias=False)
        ddp_model = torch.nn.parallel.DistributedDataParallel(
            model, process_group=full_group, broadcast_buffers=False
        )
        trainer.model = ddp_model

        # Each rank contributes a different loss; after backward the grads must
        # agree across all ranks, including across the DP dimension.
        local_input = torch.full((1, 4), float(rank + 1))
        loss = (ddp_model(local_input) ** 2).sum()
        loss.backward()
        grad = model.weight.grad
        assert grad is not None
        gathered = [torch.empty_like(grad) for _ in range(world_size)]
        dist.all_gather(gathered, grad, group=full_group)
        for other in gathered[1:]:
            assert torch.allclose(gathered[0], other, atol=1e-6)

        # State-dict export must take the DDP branch, not the FSDP2 helper.
        state_dict = trainer._get_full_model_state_dict()
        assert set(state_dict) == {"weight"}
        assert set(trainer._get_full_export_state_dict()) == {"weight"}

        # Optimizer checkpointing must also avoid the FSDP-only DCP API.
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
        loss = (ddp_model(local_input) ** 2).sum()
        loss.backward()
        optimizer.step()
        adapter = _DrafterOptimizerState(ddp_model, optimizer)
        assert adapter._is_ddp()
        optimizer_state = adapter.state_dict()
        assert set(optimizer_state) == {"state", "param_groups"}
        adapter.load_state_dict(optimizer_state)

        # A real DCP round-trip through the guarded adapter.
        import torch.distributed.checkpoint as dcp

        checkpoint_id = os.path.join(checkpoint_dir, "optimizer.incomplete")
        dcp.save({"optimizer": adapter}, checkpoint_id=checkpoint_id)
        for group in optimizer.param_groups:
            for param in group["params"]:
                optimizer.state[param]["step"] = torch.tensor(123.0)
        dcp.load({"optimizer": adapter}, checkpoint_id=checkpoint_id)
        restored_steps = {
            float(optimizer.state[param]["step"])
            for group in optimizer.param_groups
            for param in group["params"]
        }
        assert restored_steps == {1.0}, restored_steps
    finally:
        dist.destroy_process_group()


def test_ddp_synchronizes_over_full_training_mesh(tmp_path) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo backend is required for the DDP regression test")
    import torch.multiprocessing as mp

    port = _free_port()
    checkpoint_dir = str(tmp_path / "checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)
    mp.spawn(
        _run,
        args=(WORLD_SIZE, port, checkpoint_dir),
        nprocs=WORLD_SIZE,
        join=True,
    )


def _run_bucket_view_and_bf16_hook(rank: int, world_size: int, port: int) -> None:
    from copy import deepcopy

    from verl_speco.trainer.base_trainer import ddp_bf16_allreduce_comm_hook

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0)
        raw = torch.nn.Sequential(
            torch.nn.Linear(8, 8, bias=False),
            torch.nn.Linear(8, 4, bias=False),
        )
        # Distinct, non-collinear per-rank inputs so a skipped AllReduce cannot
        # be masked by subsequent gradient norm clipping.
        inputs_by_rank = []
        for r in range(world_size):
            gen = torch.Generator().manual_seed(100 + r)
            inputs_by_rank.append(torch.randn(2, 8, generator=gen))

        # Independently compute per-rank local FP32 gradients and the exact
        # BF16-compressed mean expected from bf16_compress_hook.
        local_grads_by_rank: list[list[torch.Tensor]] = []
        for r in range(world_size):
            ref = deepcopy(raw)
            ref_loss = (ref(inputs_by_rank[r]) ** 2).sum()
            ref_loss.backward()
            local_grads_by_rank.append(
                [p.grad.detach().clone() for p in ref.parameters()]
            )

        # Sanity-check that per-rank gradient directions genuinely differ.
        g0 = local_grads_by_rank[0][0]
        g1 = local_grads_by_rank[1][0]
        assert not torch.allclose(g0 / g0.norm(), g1 / g1.norm(), atol=1e-2), (
            "test inputs must produce non-collinear per-rank gradients"
        )

        expected_grads = []
        for param_idx in range(len(local_grads_by_rank[0])):
            reduced_bf16 = sum(
                (local_grads_by_rank[r][param_idx].to(torch.bfloat16) / world_size)
                for r in range(world_size)
            )
            expected_grads.append(reduced_bf16.to(torch.float32))

        ddp_model = torch.nn.parallel.DistributedDataParallel(
            raw,
            process_group=dist.group.WORLD,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=64.0,
        )
        ddp_model.register_comm_hook(
            state=dist.group.WORLD,
            hook=ddp_bf16_allreduce_comm_hook,
        )
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)

        loss = (ddp_model(inputs_by_rank[rank]) ** 2).sum()
        loss.backward()

        # Verify exact pre-clip BF16-reduced gradients across ranks before clipping.
        for param_idx, param in enumerate(raw.parameters()):
            assert param.grad is not None
            assert param.grad.dtype == torch.float32
            assert torch.allclose(
                param.grad, expected_grads[param_idx], atol=1e-6, rtol=0.0
            )
            assert not torch.allclose(
                param.grad, local_grads_by_rank[rank][param_idx], atol=1e-2
            )
            gathered = [torch.empty_like(param.grad) for _ in range(world_size)]
            dist.all_gather(gathered, param.grad)
            for other in gathered[1:]:
                assert torch.allclose(gathered[0], other, atol=0.0, rtol=0.0)

        grad_norm = torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0)
        assert torch.isfinite(grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


def test_ddp_bucket_view_and_bf16_comm_hook_synchronize() -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo backend is required for the DDP regression test")
    import torch.multiprocessing as mp

    port = _free_port()
    mp.spawn(
        _run_bucket_view_and_bf16_hook,
        args=(2, port),
        nprocs=2,
        join=True,
    )


def _run_bf16_accumulation_no_sync(
    rank: int, world_size: int, port: int, param_dtype: torch.dtype
) -> None:
    import asyncio
    from types import MethodType

    import verl_speco.trainer.base_trainer as base_trainer
    from verl_speco.trainer.base_trainer import (
        DrafterBaseTrainer,
        ddp_bf16_allreduce_comm_hook,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        base_trainer.device_name = "cpu"

        class _ScaleModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.0], dtype=param_dtype))

            def forward(self, factor: torch.Tensor) -> torch.Tensor:
                return (self.weight * factor).sum()

        sync_flags = []

        class _Backend:
            model_type = "test"

            def compute_loss(self, model, batch, _pad_size):
                sync_flags.append(model.require_backward_grad_sync)
                total = model(batch["factor"])
                return {
                    "total_local_vloss": total * 0.0,
                    "total_local_ploss": total,
                    "local_num_tokens": batch["tokens"].float(),
                    "v_weight": 0.0,
                    "p_weight": 1.0,
                }

        raw = _ScaleModel()
        ddp_model = torch.nn.parallel.DistributedDataParallel(
            raw,
            process_group=dist.group.WORLD,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        ddp_model.register_comm_hook(
            state=dist.group.WORLD,
            hook=ddp_bf16_allreduce_comm_hook,
        )

        trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        trainer.model = ddp_model
        trainer.backend = _Backend()
        trainer.optimizer = torch.optim.SGD(ddp_model.parameters(), lr=1.0)
        trainer.lr_scheduler = None
        trainer.use_ulysses_sp = False
        trainer.training_steps = 0
        trainer.optimizer_steps_total = 0
        trainer._bubble_time_enabled = False
        trainer.rollout_dp_rank = 0
        trainer.rank = rank
        trainer._current_pad_size = 0
        trainer._current_accumulation_valid_tokens = 0.0
        trainer._current_accumulation_vloss_sum = 0.0
        trainer._current_accumulation_ploss_sum = 0.0
        trainer._last_optimizer_valid_tokens = 0
        trainer.record_training_timing = lambda *_a, **_kw: None
        trainer._record_dflash_training_metrics = lambda *_a, **_kw: None
        trainer._get_sp_group = lambda: None
        trainer._get_sp_local_rank = lambda: 0
        trainer._is_ep_active = lambda: False
        trainer._clip_training_grad_norm = lambda: torch.nn.utils.clip_grad_norm_(
            ddp_model.parameters(), max_norm=float("inf")
        )
        trainer._reduce_loss_metrics = MethodType(
            lambda _self, l_v, l_p, l_n: (
                l_v * world_size,
                l_p * world_size,
                l_n * world_size,
                world_size,
            ),
            trainer,
        )

        # Loss scaling by world_size gives local gradients 256, 1, 1. no_sync()
        # defers compression, so FP32 gradients reach 258. BF16 gradients round
        # 256 + 1 back to 256 twice, even when communication is deferred.
        factors = [128.0, 0.5, 0.5]
        sums = [256, 257, 258] if param_dtype == torch.float32 else [256, 256, 256]
        expected_grad = torch.tensor([sums[-1] / 6.0], dtype=param_dtype)

        def check_step_grad(_optimizer, _args, _kwargs):
            # The trainer divides by six valid tokens and clears grads after SGD.
            torch.testing.assert_close(raw.weight.grad, expected_grad, rtol=0, atol=0)

        trainer.optimizer.register_step_pre_hook(check_step_grad)

        async def _run_accum() -> None:
            for idx, factor in enumerate(factors):
                ok = await trainer._training_step_on_batch(
                    {
                        "factor": torch.tensor([factor], dtype=torch.float32),
                        "tokens": torch.tensor(1.0, dtype=torch.float32),
                    },
                    step=1,
                    accumulation_steps=len(factors),
                    accumulation_index=idx,
                )
                assert ok is True
                if idx < len(factors) - 1:
                    torch.testing.assert_close(
                        raw.weight.grad,
                        torch.tensor([sums[idx]], dtype=param_dtype),
                        rtol=0,
                        atol=0,
                    )

        asyncio.run(_run_accum())

        assert sync_flags == [False, False, True]
        torch.testing.assert_close(raw.weight, -expected_grad, rtol=0, atol=0)
        assert ddp_model.require_backward_grad_sync is True
    finally:
        dist.destroy_process_group()


def test_ddp_bf16_hook_gradient_accumulation_uses_no_sync_fp32() -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo backend is required for the DDP regression test")
    import torch.multiprocessing as mp

    port = _free_port()
    mp.spawn(
        _run_bf16_accumulation_no_sync,
        args=(2, port, torch.float32),
        nprocs=2,
        join=True,
    )


def test_ddp_bf16_hook_bf16_params_accumulate_in_bf16() -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo backend is required for the DDP regression test")
    import torch.multiprocessing as mp

    mp.spawn(
        _run_bf16_accumulation_no_sync,
        args=(2, _free_port(), torch.bfloat16),
        nprocs=2,
        join=True,
    )
