# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import importlib.util
from pathlib import Path

import torch


def test_local_reference_matches_dense_attention_and_gradients(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "verl_speco/models/dflash/split_kv.py"
    spec = importlib.util.spec_from_file_location("split_kv_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.dist, "all_reduce", lambda value, **kwargs: None)
    monkeypatch.setattr(module.dist_nn, "all_reduce", lambda value, **kwargs: value)
    torch.manual_seed(4)
    q = torch.randn(1, 2, 3, 4, requires_grad=True)
    k = torch.randn(1, 2, 5, 4, requires_grad=True)
    v = torch.randn(1, 2, 5, 4, requires_grad=True)
    allowed = torch.tensor(
        [
            [
                [
                    [True, True, False, False, False],
                    [True, True, True, False, False],
                    [False, True, True, True, True],
                ]
            ]
        ]
    )
    result = module.split_kv_attention(q, k, v, allowed, object())
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=allowed
    )
    torch.testing.assert_close(result, expected)
    grad = torch.randn_like(result)
    actual_grads = torch.autograd.grad(result, (q, k, v), grad, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (q, k, v), grad)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
