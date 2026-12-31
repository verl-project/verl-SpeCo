# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import importlib.util
from pathlib import Path

import torch


def test_exchange_backward_uses_inverse_layout(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "verl_speco/models/dflash/ulysses.py"
    spec = importlib.util.spec_from_file_location("cp_ulysses_exchange", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(
        module.dist, "all_to_all_single", lambda out, value, group: out.copy_(value)
    )
    values = torch.arange(16.0).reshape(1, 4, 4, 1).requires_grad_()
    exchanged = module.exchange(values, 2, 1, object())
    assert exchanged.shape == (1, 8, 2, 1)
    restored = module.exchange(exchanged, 1, 2, object())
    torch.testing.assert_close(restored, values)
    restored.square().sum().backward()
    torch.testing.assert_close(values.grad, 2 * values.detach())
