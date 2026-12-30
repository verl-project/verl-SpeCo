# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import socket
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl_speco.trainer import context_parallel_loss as cp


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("loss_mode", "sampled_ce"),
        ("per_position_loss_weight", "vat"),
        ("opd_objective", object()),
        ("vat_objective", object()),
        ("response_window_sampling", True),
    ],
)
def test_unsupported_cp_loss_modes_are_rejected(field, value):
    model = SimpleNamespace(
        loss_mode="full_vocab", per_position_loss_weight="fixed_exp_decay",
        lk_loss_alpha=1, lk_loss_type="alpha",
    )
    cp.validate_cp_loss_model(model)
    setattr(model, field, value)
    with pytest.raises(ValueError, match="CP"):
        cp.validate_cp_loss_model(model)


def test_cp_accepts_confidence_loss():
    model = SimpleNamespace(
        loss_mode="full_vocab", per_position_loss_weight="fixed_exp_decay",
        lk_loss_alpha=0, confidence_loss_enabled=True,
    )
    cp.validate_cp_loss_model(model)


def test_cp_accepts_dpace():
    cp.validate_cp_loss_model(SimpleNamespace(loss_mode="full_vocab", per_position_loss_weight="dpace"))


def test_cp_accepts_adaptive_hybrid():
    cp.validate_cp_loss_model(SimpleNamespace(
        loss_mode="full_vocab", per_position_loss_weight="dpace",
        lk_loss_alpha=1, lk_loss_type="adaptive_hybrid",
    ))


def test_cp_accepts_selector_with_dpace_and_lk():
    model = SimpleNamespace(loss_mode="full_vocab", per_position_loss_weight="fixed_exp_decay",
                            lk_loss_alpha=0, selector_loss_weight=1.0)
    cp.validate_cp_loss_model(model)
    model.per_position_loss_weight = "dpace"
    cp.validate_cp_loss_model(model)
    model.lk_loss_alpha = 1
    model.lk_loss_type = "adaptive_hybrid"
    cp.validate_cp_loss_model(model)


def test_cp_loss_uses_each_global_denominator_and_keeps_gradients(monkeypatch):
    def all_reduce(tensor, *, op, group):
        tensor.add_(torch.tensor([1.0, 3.0]))

    monkeypatch.setattr(cp.dist, "all_reduce", all_reduce)
    ce = torch.tensor(9.0, requires_grad=True)
    other = torch.tensor(4.0, requires_grad=True)
    result = cp.cp_loss_sum(
        (ce, other), (torch.tensor(9.0), torch.tensor(1.0)), (1.0, 0.5), object()
    )
    assert result.item() == 14.0
    result.backward()
    assert ce.grad.item() == 1.0
    assert other.grad.item() == 1.25


def test_empty_cp_group_has_zero_loss_and_gradient(monkeypatch):
    monkeypatch.setattr(cp.dist, "all_reduce", lambda tensor, **kwargs: None)
    value = torch.tensor(0.0, requires_grad=True)
    result = cp.cp_loss_sum((value,), (torch.tensor(0.0),), (1.0,), object())
    result.backward()
    assert result.item() == 0.0
    assert value.grad.item() == 0.0


def _check_distributed_loss(rank, port):
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        parameter = torch.tensor(1.0, requires_grad=True)
        local_ce = (9.0, 3.0)[rank] * parameter
        local_other = (4.0, 6.0)[rank] * parameter
        numerator = cp.cp_loss_sum(
            (local_ce, local_other),
            (torch.tensor((9.0, 1.0)[rank]), torch.tensor((1.0, 3.0)[rank])),
            (1.0, 0.5),
            dist.group.WORLD,
        )
        # The trainer compensates the FSDP gradient average by world size.
        (numerator * 2 / 10).backward()
        dist.all_reduce(parameter.grad)
        parameter.grad.div_(2)
        torch.testing.assert_close(parameter.grad, torch.tensor(2.45))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="Gloo TCPStore requires libuv")
def test_cp_loss_matches_global_mean_with_two_ranks():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    mp.spawn(_check_distributed_loss, args=(port,), nprocs=2, join=True)
