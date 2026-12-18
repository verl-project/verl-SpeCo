# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""EAGLE-1/2 projects only supervised positions onto the target vocabulary."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
BATCH, SEQ, HIDDEN, VOCAB = 2, 7, 5, 11


def _load_function(path, name, **bindings):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    namespace = dict(torch=torch, F=torch.nn.functional, logging=logging,
                     logger=logging.getLogger(__name__), **bindings)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


class _Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(HIDDEN, VOCAB, bias=False).requires_grad_(False)
        self.rows = []

    def forward(self, hidden_states):
        self.rows.append(hidden_states.reshape(-1, HIDDEN).shape[0])
        return self.fc(hidden_states)


def _reference_token_loss(predicted, target, loss_mask, head):
    """Project every position, then mask: the definition the backend must match."""
    logits = head.fc(predicted).float()
    probs = torch.softmax(head.fc(target).float(), dim=-1)
    valid = (loss_mask > 0) & torch.isfinite(predicted).all(-1) & torch.isfinite(target).all(-1)
    logits = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
    probs = torch.where(valid.unsqueeze(-1), probs, torch.zeros_like(probs))
    return -(probs * torch.log_softmax(logits, dim=-1)).sum(), valid


@pytest.mark.parametrize("debug_log", [False, True])
@pytest.mark.parametrize("mask_kind", ["partial", "full", "empty", "non_finite"])
def test_eagle1_token_loss_projects_supervised_rows_only(mask_kind, debug_log, caplog):
    caplog.set_level(logging.DEBUG if debug_log else logging.INFO, logger=__name__)
    torch.manual_seed(0)
    helper = _load_function("verl_speco/backends/eagle3_trainer_backend.py", "_masked_soft_cross_entropy")
    compute = _load_function("verl_speco/backends/eagle1_trainer_backend.py", "compute_loss",
                             _masked_soft_cross_entropy=helper)

    loss_mask = torch.zeros(BATCH, SEQ)
    loss_mask[0, 2:5] = 1
    loss_mask[1, 4:] = 1
    if mask_kind == "full":
        loss_mask[:] = 1
    elif mask_kind == "empty":
        loss_mask[:] = 0

    target_hidden = torch.randn(BATCH, SEQ, HIDDEN)
    values = torch.randn(BATCH, SEQ, HIDDEN)
    if mask_kind == "non_finite":
        values[0, 0, 0] = float("nan")  # unsupervised
        values[0, 3, 1] = float("inf")  # supervised
        target_hidden[1, 5, 2] = float("nan")  # supervised
    predicted = torch.nn.Parameter(values)

    head = _Head()
    backend = SimpleNamespace(
        config=SimpleNamespace(rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))),
        criterion=torch.nn.SmoothL1Loss(reduction="none"),
        target_model=head,
    )

    class Draft:
        training = False

        def __call__(self, **kwargs):
            return predicted

    batch = dict(input_ids=torch.zeros(BATCH, SEQ, dtype=torch.long), hidden_states=torch.zeros(BATCH, SEQ, HIDDEN),
                 last_hidden_states=target_hidden, attention_mask=None, position_ids=None, loss_mask=loss_mask)
    result = compute(backend, Draft(), batch, None)

    assert head.rows == [int(loss_mask.sum())] * 2
    reference, valid = _reference_token_loss(predicted, target_hidden, loss_mask, head)
    assert result["local_num_tokens"].item() == valid.sum().item()
    torch.testing.assert_close(result["total_local_ploss"], reference)

    (grad,) = torch.autograd.grad(result["total_local_ploss"], predicted)
    (reference_grad,) = torch.autograd.grad(reference, predicted)
    torch.testing.assert_close(grad, reference_grad)
