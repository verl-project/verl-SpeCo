# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Checks for optional DSpark fused loss and logits optimizations."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from verl_speco.backends import dspark_trainer_backend as dspark_backend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.ops import dspark_fused_loss

ROOT = Path(__file__).resolve().parents[2]


class _CpuInplaceCeLoss(torch.autograd.Function):
    """CPU reference mimicking _FusedLoss with real in-place logits overwrite in backward."""

    @staticmethod
    def forward(ctx, logits, labels, inplace, records):
        loss = F.cross_entropy(logits.float(), labels, reduction="none")
        ctx.save_for_backward(logits, labels)
        ctx.inplace = inplace
        ctx.records = records
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        logits, labels = ctx.saved_tensors
        probs = torch.softmax(logits.float(), dim=-1)
        probs.scatter_add_(
            -1, labels.unsqueeze(-1), torch.full_like(labels.unsqueeze(-1), -1.0, dtype=probs.dtype)
        )
        grad_val = (grad_output.float().unsqueeze(-1) * probs).to(logits.dtype)
        if ctx.inplace:
            orig_ptr = logits.data_ptr()
            grad_buf = logits.detach()
            grad_buf.copy_(grad_val)
            ctx.records.append(("ce", True, grad_buf.data_ptr() == orig_ptr))
            return grad_buf, None, None, None
        ctx.records.append(("ce", False, False))
        return grad_val, None, None, None


class _CpuInplaceTvLoss(torch.autograd.Function):
    """CPU reference mimicking fused TV with real in-place logits overwrite in backward."""

    @staticmethod
    def forward(ctx, logits, target_logits, inplace, records):
        dp = torch.softmax(logits.float(), dim=-1)
        tp = torch.softmax(target_logits.detach().float(), dim=-1)
        tv = 0.5 * (dp - tp).abs().sum(dim=-1)
        ctx.save_for_backward(logits, target_logits.detach())
        ctx.inplace = inplace
        ctx.records = records
        return tv

    @staticmethod
    def backward(ctx, grad_output):
        logits, target_logits = ctx.saved_tensors
        dp = torch.softmax(logits.float(), dim=-1)
        tp = torch.softmax(target_logits.float(), dim=-1)
        selected = (dp <= tp).to(dp.dtype)
        draft_small = (selected * dp).sum(dim=-1, keepdim=True)
        grad_val = (
            grad_output.float().unsqueeze(-1) * (-dp * (selected - draft_small))
        ).to(logits.dtype)
        if ctx.inplace:
            orig_ptr = logits.data_ptr()
            grad_buf = logits.detach()
            grad_buf.copy_(grad_val)
            ctx.records.append(("tv", True, grad_buf.data_ptr() == orig_ptr))
            return grad_buf, None, None, None
        ctx.records.append(("tv", False, False))
        return grad_val, None, None, None


class _CpuInplaceJointCeTvLoss(torch.autograd.Function):
    """CPU reference mimicking joint fused CE+TV with real in-place logits overwrite."""

    @staticmethod
    def forward(ctx, logits, target_logits, labels, inplace, records):
        ce = F.cross_entropy(logits.float(), labels, reduction="none")
        dp = torch.softmax(logits.float(), dim=-1)
        tp = torch.softmax(target_logits.detach().float(), dim=-1)
        tv = 0.5 * (dp - tp).abs().sum(dim=-1)
        ctx.save_for_backward(logits, target_logits.detach(), labels)
        ctx.inplace = inplace
        ctx.records = records
        return tv, ce

    @staticmethod
    def backward(ctx, tv_grad_output, ce_grad_output):
        logits, target_logits, labels = ctx.saved_tensors
        dp = torch.softmax(logits.float(), dim=-1)
        grad_f32 = torch.zeros_like(dp)
        if tv_grad_output is not None:
            tp = torch.softmax(target_logits.float(), dim=-1)
            selected = (dp <= tp).to(dp.dtype)
            draft_small = (selected * dp).sum(dim=-1, keepdim=True)
            grad_f32 = grad_f32 + tv_grad_output.float().unsqueeze(-1) * (
                -dp * (selected - draft_small)
            )
        if ce_grad_output is not None:
            ce_term = dp.clone()
            ce_term.scatter_add_(
                -1,
                labels.unsqueeze(-1),
                torch.full_like(labels.unsqueeze(-1), -1.0, dtype=ce_term.dtype),
            )
            grad_f32 = grad_f32 + ce_grad_output.float().unsqueeze(-1) * ce_term
        grad_val = grad_f32.to(logits.dtype)
        if ctx.inplace:
            orig_ptr = logits.data_ptr()
            grad_buf = logits.detach()
            grad_buf.copy_(grad_val)
            ctx.records.append(("joint", True, grad_buf.data_ptr() == orig_ptr))
            return grad_buf, None, None, None, None
        ctx.records.append(("joint", False, False))
        return grad_val, None, None, None, None


def _dspark_model(**kwargs) -> DSparkTrainingModel:
    cfg = DSparkConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[0, 2],
        mask_token_id=31,
        block_size=kwargs.pop("block_size", 2),
        num_anchors=kwargs.pop("num_anchors", 4),
        markov_rank=4,
        markov_head_type="vanilla",
        enable_confidence_head=kwargs.pop("enable_confidence_head", False),
        confidence_head_with_markov=True,
    )
    draft = DSparkDraftModel(cfg)
    return DSparkTrainingModel(
        draft_model=draft,
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        **kwargs,
    )


def _exact_top5_hit(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    target_logit = logits.gather(-1, labels.unsqueeze(-1))
    cols = torch.arange(logits.size(-1), device=logits.device).unsqueeze(0)
    higher = (logits > target_logit) | (
        (logits == target_logit) & (cols < labels.unsqueeze(-1))
    )
    return higher.sum(dim=-1) < 5


def _eager_joint_label_ce_tv(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    average_ties: bool = False,
    validate_labels: bool = True,
    return_metrics: bool = True,
    return_top5: bool = True,
):
    del average_ties, validate_labels
    ce = F.cross_entropy(draft_logits.float(), labels, reduction="none")
    dp = torch.softmax(draft_logits.float(), dim=-1)
    tp = torch.softmax(target_logits.detach().float(), dim=-1)
    tv = 0.5 * (dp - tp).abs().sum(dim=-1)
    if not return_metrics:
        return tv, ce, {}
    lse_t = torch.logsumexp(target_logits.detach().float(), dim=-1)
    metrics: dict[str, torch.Tensor] = {
        "lse_t": lse_t,
        "draft_argmax": draft_logits.argmax(dim=-1),
        "top5_hit": _exact_top5_hit(draft_logits, labels),
    }
    if not return_top5:
        del metrics["top5_hit"]
    return tv, ce, metrics


def _eager_joint_teacher_ce_tv(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    average_ties: bool = False,
    return_metrics: bool = True,
):
    del average_ties
    teacher = target_logits.detach().argmax(dim=-1)
    ce = F.cross_entropy(draft_logits.float(), teacher, reduction="none")
    dp = torch.softmax(draft_logits.float(), dim=-1)
    tp = torch.softmax(target_logits.detach().float(), dim=-1)
    tv = 0.5 * (dp - tp).abs().sum(dim=-1)
    lse_t = torch.logsumexp(target_logits.detach().float(), dim=-1)
    metrics: dict[str, torch.Tensor] = {"target_argmax": teacher, "lse_t": lse_t}
    if return_metrics:
        metrics["draft_argmax"] = draft_logits.argmax(dim=-1)
        metrics["top5_hit"] = _exact_top5_hit(draft_logits, teacher)
    return tv, ce, metrics


def _eager_ce_with_metrics(
    logits: torch.Tensor, labels: torch.Tensor, *, validate_labels: bool = True
):
    del validate_labels
    ce = F.cross_entropy(logits.float(), labels, reduction="none")
    return ce, {
        "draft_argmax": logits.argmax(dim=-1),
        "top5_hit": _exact_top5_hit(logits, labels),
    }


@pytest.mark.parametrize("ce_target_source", ["labels", "target_argmax"])
@pytest.mark.parametrize("confidence_target_mode", ["probabilistic", "greedy"])
@pytest.mark.parametrize("chunk_size", [0, 3, 512])
def test_dspark_fused_joint_ce_tv_and_fast_metrics_match_baseline(
    monkeypatch, ce_target_source, confidence_target_mode, chunk_size
):
    torch.manual_seed(17)
    model = _dspark_model(
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=0.5,
        enable_confidence_head=True,
        ce_target_source=ce_target_source,
        confidence_target_mode=confidence_target_mode,
        distribution_loss_impl="eager",
    )
    ids = torch.randint(0, 30, (2, 8))
    mask = torch.tensor(
        [[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]]
    )
    h1 = torch.randn(2, 8, 8)
    h2 = torch.randn(2, 8, 8)
    target_h = torch.randn(2, 8, 8)
    if ce_target_source == "target_argmax":
        # Every sampled teacher row in this sequence contains a nonfinite feature.
        target_h[0, :, 0] = float("nan")
    lm_head = torch.randn(32, 8)

    # Baseline eager run (all new switches OFF).
    model.zero_grad(set_to_none=True)
    torch.manual_seed(101)
    base_out = model(
        input_ids=ids,
        hidden_states_list=[h1, h2],
        loss_mask=mask,
        lm_head_weight=lm_head,
        target_last_hidden_states=target_h,
    )
    base_out[0].backward()
    base_grads = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    # Joint fused CE+TV + fast metrics run.
    calls = {"joint_label": 0, "joint_teacher": 0, "softmax": 0}

    def wrapped_label(*args, **kwargs):
        calls["joint_label"] += 1
        return _eager_joint_label_ce_tv(*args, **kwargs)

    def wrapped_teacher(*args, **kwargs):
        calls["joint_teacher"] += 1
        return _eager_joint_teacher_ce_tv(*args, **kwargs)

    def forbid_separate(*args, **kwargs):
        pytest.fail("Separate fused CE/TV kernels must not run when joint CE+TV is active")

    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(
        dspark_backend, "fused_total_variation_and_label_ce_with_metrics", wrapped_label
    )
    monkeypatch.setattr(
        dspark_backend,
        "fused_total_variation_and_teacher_ce_with_metrics",
        wrapped_teacher,
    )
    monkeypatch.setattr(dspark_backend, "fused_total_variation", forbid_separate)
    monkeypatch.setattr(dspark_backend, "fused_label_cross_entropy", forbid_separate)

    model.fused_joint_ce_tv = True
    model.l1_chunk_size = chunk_size
    model.fast_logits_metrics = True
    model.zero_grad(set_to_none=True)
    torch.manual_seed(101)
    opt_out = model(
        input_ids=ids,
        hidden_states_list=[h1, h2],
        loss_mask=mask,
        lm_head_weight=lm_head,
        target_last_hidden_states=target_h,
    )
    opt_out[0].backward()
    opt_grads = {
        name: p.grad.clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    rows = int(base_out[5]["active_target_count"].item())
    expected_calls = (rows + chunk_size - 1) // chunk_size if chunk_size else 1
    assert calls["joint_label"] == (expected_calls if ce_target_source == "labels" else 0)
    assert calls["joint_teacher"] == (expected_calls if ce_target_source == "target_argmax" else 0)

    for actual, expected in zip(opt_out[:5], base_out[:5]):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    for key in (
        "ce_loss_sum",
        "l1_loss_sum",
        "confidence_loss_sum",
        "confidence_accept_rate_sum",
        "confidence_pred_mean_sum",
        "top1_correct_count",
        "top5_correct_count",
        "accepted_length_sum",
    ):
        torch.testing.assert_close(
            opt_out[5][key], base_out[5][key], atol=1e-5, rtol=1e-5
        )
    assert opt_grads.keys() == base_grads.keys()
    for name in base_grads:
        torch.testing.assert_close(opt_grads[name], base_grads[name], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("loss_mode", ["full_vocab", "restricted_ce"])
def test_dspark_fast_logits_metrics_matches_baseline_in_eager_and_fused_ce(
    monkeypatch, loss_mode
):
    torch.manual_seed(23)
    model = _dspark_model(
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        loss_mode=loss_mode,
        distribution_loss_impl="eager",
    )
    ids = torch.randint(0, 30, (2, 7))
    mask = torch.ones(2, 7)
    h1, h2 = torch.randn(2, 7, 8), torch.randn(2, 7, 8)
    lm_head = torch.randn(32, 8)

    torch.manual_seed(55)
    base_out = model(ids, [h1, h2], mask, lm_head)

    # Eager fast metrics: should match exact metrics including argmax tie-breaking.
    model.fast_logits_metrics = True
    torch.manual_seed(55)
    eager_fast_out = model(ids, [h1, h2], mask, lm_head)
    for key in ("top1_correct_count", "top5_correct_count", "accepted_length_sum"):
        torch.testing.assert_close(eager_fast_out[5][key], base_out[5][key])

    # Fused pure-CE with fast metrics: should use fused_label_cross_entropy_with_metrics.
    fused_calls = []

    def wrapped_ce_metrics(logits, labels, *, validate_labels=True):
        fused_calls.append(validate_labels)
        return _eager_ce_with_metrics(logits, labels, validate_labels=validate_labels)

    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(
        dspark_backend, "fused_label_cross_entropy_with_metrics", wrapped_ce_metrics
    )
    torch.manual_seed(55)
    fused_fast_out = model(ids, [h1, h2], mask, lm_head)
    assert fused_calls == [True]
    for vocab in (32, 33):
        model(ids, [h1, h2], mask, lm_head, validated_label_vocab_size=vocab)
    assert fused_calls[1:] == [loss_mode != "full_vocab", True]
    torch.testing.assert_close(fused_fast_out[0], base_out[0], atol=1e-5, rtol=1e-5)
    for key in ("top1_correct_count", "top5_correct_count", "accepted_length_sum"):
        torch.testing.assert_close(fused_fast_out[5][key], base_out[5][key])


@pytest.mark.parametrize("joint", [False, True])
def test_target_argmax_excludes_batch_without_finite_teacher_rows(monkeypatch, joint):
    model = _dspark_model(ce_target_source="target_argmax", fused_joint_ce_tv=joint)
    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: joint)
    ids = torch.arange(4).unsqueeze(0)
    hidden = torch.randn(1, 4, 8)
    teacher = hidden.clone()
    teacher[:, :, 0] = float("nan")
    loss, *_, diagnostics = model(
        ids, [hidden, hidden], torch.ones_like(ids), torch.randn(32, 8),
        target_last_hidden_states=teacher,
    )
    loss.backward()
    assert loss.item() == 0
    assert diagnostics["ce_weighted_token_count"].item() == 0
    assert diagnostics["quality_token_count"].item() == 0


def test_fused_joint_label_ce_tv_wrapper_handles_return_metrics_false(monkeypatch):
    """Verify wrapper matches _FusedLoss.forward's 2-tuple return when return_metrics=False."""
    draft = torch.randn(3, 16, requires_grad=True)
    target = torch.randn(3, 16)
    labels = torch.tensor([1, 5, 10], dtype=torch.long)

    class _StubFusedLoss:
        calls: list[tuple[bool, bool]] = []

        @staticmethod
        def apply(
            logits, targets, lbls, op, average_ties, return_metrics, store_target_label, inplace, return_top5, compute_tv
        ):
            _StubFusedLoss.calls.append((return_metrics, store_target_label))
            tv = torch.full((logits.size(0),), 0.25, dtype=torch.float32)
            ce = torch.full((logits.size(0),), 1.5, dtype=torch.float32)
            if not return_metrics and not store_target_label:
                return tv, ce
            argmax = logits.detach().argmax(dim=-1)
            top5 = torch.ones(logits.size(0), dtype=torch.int32)
            empty_i64 = torch.empty(0, dtype=torch.long)
            lse_t = torch.logsumexp(targets.float(), dim=-1)
            return tv, ce, argmax, top5, empty_i64, lse_t

    monkeypatch.setattr(dspark_fused_loss, "_validate_logits", lambda logits, name: None)
    monkeypatch.setattr(dspark_fused_loss, "_FusedLoss", _StubFusedLoss, raising=False)
    monkeypatch.setattr(
        dspark_fused_loss,
        "_OP_TV_LABEL_CE",
        SimpleNamespace(value=3),
        raising=False,
    )

    tv_no_m, ce_no_m, metrics_no_m = dspark_fused_loss.fused_total_variation_and_label_ce_with_metrics(
        draft, target, labels, return_metrics=False
    )
    assert metrics_no_m == {}
    assert tv_no_m.shape == (3,)
    assert ce_no_m.shape == (3,)

    tv_m, ce_m, metrics_m = dspark_fused_loss.fused_total_variation_and_label_ce_with_metrics(
        draft, target, labels, return_metrics=True
    )
    assert set(metrics_m.keys()) == {"lse_t", "draft_argmax", "top5_hit"}
    assert metrics_m["top5_hit"].dtype == torch.bool
    torch.testing.assert_close(tv_m, tv_no_m)
    torch.testing.assert_close(ce_m, ce_no_m)
    assert _StubFusedLoss.calls == [(False, False), (True, False)]


def test_dspark_fused_joint_ce_tv_alone_matches_baseline(monkeypatch):
    """Enabling only dspark_fused_joint_ce_tv (default labels, no confidence, fast metrics off)."""
    torch.manual_seed(61)
    model = _dspark_model(
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=0.0,
        enable_confidence_head=False,
        ce_target_source="labels",
        distribution_loss_impl="eager",
    )
    ids = torch.randint(0, 30, (2, 7))
    mask = torch.ones(2, 7)
    h1, h2 = torch.randn(2, 7, 8), torch.randn(2, 7, 8)
    target_h = torch.randn(2, 7, 8)
    lm_head = torch.randn(32, 8)

    model.zero_grad(set_to_none=True)
    torch.manual_seed(111)
    base_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    base_out[0].backward()
    base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    seen_return_metrics: list[bool] = []

    def wrapped_label(*args, **kwargs):
        seen_return_metrics.append(bool(kwargs.get("return_metrics", True)))
        return _eager_joint_label_ce_tv(*args, **kwargs)

    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(
        dspark_backend, "fused_total_variation_and_label_ce_with_metrics", wrapped_label
    )

    model.fused_joint_ce_tv = True
    model.fast_logits_metrics = False
    model.reduce_host_device_sync = False
    model.zero_grad(set_to_none=True)
    torch.manual_seed(111)
    opt_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    opt_out[0].backward()
    opt_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    assert seen_return_metrics == [False]
    for actual, expected in zip(opt_out[:5], base_out[:5]):
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    for name in base_grads:
        torch.testing.assert_close(opt_grads[name], base_grads[name], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("loss_mode", ["full_vocab", "restricted_ce"])
@pytest.mark.parametrize("target_id", [0, 4, 5])
def test_dspark_eager_fast_logits_metrics_preserves_argmax_tie_breaking(
    monkeypatch, loss_mode, target_id
):
    """All-tied logits must pick the smallest index (matching argmax and fused kernel)."""
    vocab = 5000
    assert torch.zeros(1, vocab).argmax(dim=-1).item() == 0
    torch.manual_seed(71)
    cfg = DSparkConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=vocab,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[0, 2],
        mask_token_id=vocab - 1,
        block_size=2,
        num_anchors=4,
        markov_rank=4,
        markov_head_type="vanilla",
        enable_confidence_head=False,
    )
    draft = DSparkDraftModel(cfg)
    with torch.no_grad():
        for p in draft.parameters():
            p.zero_()
    model = DSparkTrainingModel(
        draft_model=draft,
        block_size=cfg.block_size,
        num_anchors=cfg.num_anchors,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        loss_mode=loss_mode,
        distribution_loss_impl="eager",
    )
    if loss_mode == "restricted_ce":
        # Ensure the restricted vocab itself spans all 5000 tied entries.
        monkeypatch.setattr(
            model,
            "_build_restricted_vocab",
            lambda input_ids, ce_targets, vocab_size: torch.arange(
                vocab, device=input_ids.device, dtype=torch.long
            ),
        )
    ids = torch.full((1, 8), target_id, dtype=torch.long)
    mask = torch.ones(1, 8)
    h1, h2 = torch.zeros(1, 8, 8), torch.zeros(1, 8, 8)
    lm_head = torch.zeros(vocab, 8)

    model.fast_logits_metrics = False
    torch.manual_seed(123)
    base_out = model(ids, [h1, h2], mask, lm_head)

    model.fast_logits_metrics = True
    torch.manual_seed(123)
    fast_out = model(ids, [h1, h2], mask, lm_head)

    assert base_out[5]["sampled_vocab_size"].item() == vocab
    count = base_out[5]["quality_token_count"].item()
    assert count > 0
    assert base_out[5]["top1_correct_count"].item() == (count if target_id == 0 else 0)
    # Eager topk can choose any five tied indices, depending on the backend.
    expected_ids = torch.zeros(int(count), vocab).topk(5, dim=-1).indices
    assert base_out[5]["top5_correct_count"].item() == expected_ids.eq(target_id).sum().item()
    for key in ("top1_correct_count", "top5_correct_count", "accepted_length_sum"):
        torch.testing.assert_close(fast_out[5][key], base_out[5][key])
    torch.testing.assert_close(fast_out[1], base_out[1])


def test_fused_loss_wrappers_forward_inplace_flag(monkeypatch):
    draft = torch.randn(3, 16, requires_grad=True)
    target = torch.randn(3, 16)
    labels = torch.tensor([1, 5, 10], dtype=torch.long)

    recorded: list[tuple[int, bool]] = []

    class _StubFusedLoss:
        @staticmethod
        def apply(*args):
            op = args[3]
            inplace_arg = args[7] if len(args) > 7 else False
            recorded.append((op, bool(inplace_arg)))
            rows = args[0].size(0)
            loss = torch.zeros(rows, dtype=torch.float32)
            joint = op in (2, 3)
            return_metrics = args[5] if len(args) > 5 else False
            store_target_label = args[6] if len(args) > 6 else False
            if not return_metrics and not store_target_label:
                return (loss, loss.clone()) if joint else loss
            argmax = torch.zeros(rows, dtype=torch.long)
            top5 = torch.ones(rows, dtype=torch.int32)
            lse_t = torch.zeros(rows, dtype=torch.float32)
            if joint:
                return loss, loss.clone(), argmax, top5, argmax.clone(), lse_t
            return loss, argmax, top5, argmax.clone(), lse_t

    monkeypatch.setattr(dspark_fused_loss, "_validate_logits", lambda logits, name: None)
    monkeypatch.setattr(dspark_fused_loss, "_FusedLoss", _StubFusedLoss, raising=False)
    for name, val in (
        ("_OP_LABEL_CE", 0),
        ("_OP_TV", 1),
        ("_OP_TV_CE", 2),
        ("_OP_TV_LABEL_CE", 3),
    ):
        monkeypatch.setattr(dspark_fused_loss, name, SimpleNamespace(value=val), raising=False)

    dspark_fused_loss.fused_label_cross_entropy(draft, labels, inplace=False)
    dspark_fused_loss.fused_label_cross_entropy(draft, labels, inplace=True)
    dspark_fused_loss.fused_label_cross_entropy_with_metrics(draft, labels, inplace=True)
    dspark_fused_loss.fused_total_variation(draft, target, inplace=True)
    dspark_fused_loss.fused_total_variation_and_teacher_ce(draft, target, inplace=True)
    dspark_fused_loss.fused_total_variation_and_teacher_ce_with_metrics(
        draft, target, inplace=True
    )
    dspark_fused_loss.fused_total_variation_and_label_ce_with_metrics(
        draft, target, labels, return_metrics=False, inplace=True
    )
    dspark_fused_loss.fused_total_variation_and_label_ce_with_metrics(
        draft, target, labels, return_metrics=True, inplace=True
    )

    assert recorded == [
        (0, False),
        (0, True),
        (0, True),
        (1, True),
        (2, True),
        (2, True),
        (3, True),
        (3, True),
    ]


@pytest.mark.parametrize("ce_target_source", ["labels", "target_argmax"])
@pytest.mark.parametrize("fast_metrics", [False, True])
def test_dspark_inplace_logits_grad_joint_ce_tv_matches_baseline(
    monkeypatch, ce_target_source, fast_metrics
):
    torch.manual_seed(91)
    model = _dspark_model(
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        confidence_head_alpha=0.5,
        enable_confidence_head=True,
        ce_target_source=ce_target_source,
        confidence_target_mode="greedy",
        distribution_loss_impl="eager",
    )
    ids = torch.randint(0, 30, (2, 8))
    mask = torch.ones(2, 8)
    h1, h2 = torch.randn(2, 8, 8), torch.randn(2, 8, 8)
    target_h = torch.randn(2, 8, 8)
    lm_head = torch.randn(32, 8)

    model.zero_grad(set_to_none=True)
    torch.manual_seed(201)
    base_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    base_out[0].backward()
    base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    records: list[tuple[str, bool, bool]] = []

    def stub_joint_label(
        draft_logits,
        target_logits,
        labels,
        *,
        average_ties=False,
        validate_labels=True,
        return_metrics=True,
        return_top5=True,
        inplace=False,
    ):
        assert return_top5 == fast_metrics
        del average_ties, validate_labels
        tv, ce = _CpuInplaceJointCeTvLoss.apply(
            draft_logits, target_logits, labels, inplace, records
        )
        if not return_metrics:
            return tv, ce, {}
        return tv, ce, {
            "lse_t": torch.logsumexp(target_logits.detach().float(), dim=-1),
            "draft_argmax": draft_logits.detach().argmax(dim=-1),
            "top5_hit": _exact_top5_hit(draft_logits.detach(), labels),
        }

    def stub_joint_teacher(
        draft_logits,
        target_logits,
        *,
        average_ties=False,
        return_metrics=True,
        return_top5=True,
        inplace=False,
    ):
        assert return_top5 == fast_metrics
        del average_ties
        teacher = target_logits.detach().argmax(dim=-1)
        tv, ce = _CpuInplaceJointCeTvLoss.apply(
            draft_logits, target_logits, teacher, inplace, records
        )
        metrics = {
            "target_argmax": teacher,
            "lse_t": torch.logsumexp(target_logits.detach().float(), dim=-1),
        }
        if return_metrics:
            metrics["draft_argmax"] = draft_logits.detach().argmax(dim=-1)
            metrics["top5_hit"] = _exact_top5_hit(draft_logits.detach(), teacher)
        return tv, ce, metrics

    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(
        dspark_backend, "fused_total_variation_and_label_ce_with_metrics", stub_joint_label
    )
    monkeypatch.setattr(
        dspark_backend, "fused_total_variation_and_teacher_ce_with_metrics", stub_joint_teacher
    )

    model.fused_joint_ce_tv = True
    model.fast_logits_metrics = fast_metrics
    model.inplace_logits_grad = True
    model.zero_grad(set_to_none=True)
    torch.manual_seed(201)
    opt_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    opt_out[0].backward()
    opt_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    assert records == [("joint", True, True)]
    torch.testing.assert_close(opt_out[0], base_out[0], atol=1e-5, rtol=1e-5)
    for name in base_grads:
        torch.testing.assert_close(opt_grads[name], base_grads[name], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("loss_mode,l1_alpha", [("full_vocab", 0.0), ("restricted_ce", 0.9)])
def test_dspark_inplace_logits_grad_pure_ce_and_restricted_ce(monkeypatch, loss_mode, l1_alpha):
    torch.manual_seed(97)
    model = _dspark_model(
        ce_loss_alpha=0.2,
        l1_loss_alpha=l1_alpha,
        loss_mode=loss_mode,
        distribution_loss_impl="eager",
    )
    ids = torch.randint(0, 30, (2, 7))
    mask = torch.ones(2, 7)
    h1, h2 = torch.randn(2, 7, 8), torch.randn(2, 7, 8)
    target_h = torch.randn(2, 7, 8)
    lm_head = torch.randn(32, 8)

    model.zero_grad(set_to_none=True)
    torch.manual_seed(211)
    base_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    base_out[0].backward()
    base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    records: list[tuple[str, bool, bool]] = []

    def stub_ce(logits, labels, *, validate_labels=True, inplace=False):
        del validate_labels
        return _CpuInplaceCeLoss.apply(logits, labels, inplace, records)

    def stub_tv(draft_logits, target_logits, *, average_ties=False, inplace=False):
        del average_ties
        return _CpuInplaceTvLoss.apply(draft_logits, target_logits, inplace, records)

    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(dspark_backend, "fused_label_cross_entropy", stub_ce)
    monkeypatch.setattr(dspark_backend, "fused_total_variation", stub_tv)

    model.inplace_logits_grad = True
    model.zero_grad(set_to_none=True)
    torch.manual_seed(211)
    opt_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    opt_out[0].backward()
    opt_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    if loss_mode == "full_vocab":
        assert records == [("ce", True, True)]
    else:
        assert set(records) == {("ce", True, True), ("tv", True, True)}
    torch.testing.assert_close(opt_out[0], base_out[0], atol=1e-5, rtol=1e-5)
    for name in base_grads:
        torch.testing.assert_close(opt_grads[name], base_grads[name], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "case_name,model_kwargs",
    [
        (
            "separate_ce_tv",
            {"fused_joint_ce_tv": False, "l1_loss_alpha": 0.9, "l1_chunk_size": 0},
        ),
        (
            "lk_loss",
            {"fused_joint_ce_tv": True, "l1_loss_alpha": 0.5, "lk_loss_alpha": 0.5},
        ),
        (
            "vat_objective",
            {
                "fused_joint_ce_tv": True,
                "l1_loss_alpha": 0.9,
                "enable_confidence_head": True,
                "per_position_loss_weight": "vat",
                "vat_config": {"kd_weight": 0.5, "accept_head_weight": 1.0},
            },
        ),
    ],
)
def test_dspark_inplace_logits_grad_guarded_off_for_shared_logits(
    monkeypatch, caplog, case_name, model_kwargs
):
    torch.manual_seed(103)
    model = _dspark_model(
        ce_loss_alpha=0.1,
        inplace_logits_grad=True,
        distribution_loss_impl="eager",
        **model_kwargs,
    )
    if case_name == "vat_objective":
        assert model.vat_objective is not None
    ids = torch.randint(0, 30, (2, 7))
    mask = torch.ones(2, 7)
    h1, h2 = torch.randn(2, 7, 8), torch.randn(2, 7, 8)
    target_h = torch.randn(2, 7, 8)
    lm_head = torch.randn(32, 8)

    # Baseline with inplace disabled.
    model.inplace_logits_grad = False
    model.zero_grad(set_to_none=True)
    torch.manual_seed(223)
    base_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
    base_out[0].backward()
    base_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    seen_inplace: list[tuple[str, bool]] = []

    def stub_ce(logits, labels, *, validate_labels=True, inplace=False):
        del validate_labels
        seen_inplace.append(("ce", inplace))
        return _CpuInplaceCeLoss.apply(logits, labels, inplace, [])

    def stub_tv(draft_logits, target_logits, *, average_ties=False, inplace=False):
        del average_ties
        seen_inplace.append(("tv", inplace))
        return _CpuInplaceTvLoss.apply(draft_logits, target_logits, inplace, [])

    def stub_joint_label(
        draft_logits,
        target_logits,
        labels,
        *,
        average_ties=False,
        validate_labels=True,
        return_metrics=True,
        inplace=False,
    ):
        del average_ties, validate_labels
        seen_inplace.append(("joint", inplace))
        tv, ce = _CpuInplaceJointCeTvLoss.apply(
            draft_logits, target_logits, labels, inplace, []
        )
        if not return_metrics:
            return tv, ce, {}
        return tv, ce, {
            "lse_t": torch.logsumexp(target_logits.detach().float(), dim=-1),
            "draft_argmax": draft_logits.detach().argmax(dim=-1),
            "top5_hit": _exact_top5_hit(draft_logits.detach(), labels),
        }

    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(dspark_backend, "fused_label_cross_entropy", stub_ce)
    monkeypatch.setattr(dspark_backend, "fused_total_variation", stub_tv)
    monkeypatch.setattr(
        dspark_backend, "fused_total_variation_and_label_ce_with_metrics", stub_joint_label
    )

    model.inplace_logits_grad = True
    model.zero_grad(set_to_none=True)
    with caplog.at_level(logging.WARNING, logger="verl_speco.backends.dspark_trainer_backend"):
        torch.manual_seed(223)
        opt_out = model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h)
        opt_out[0].backward()
    opt_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    assert seen_inplace, "expected at least one fused loss call"
    assert all(flag is False for _, flag in seen_inplace), f"unexpected inplace=True: {seen_inplace}"
    torch.testing.assert_close(opt_out[0], base_out[0], atol=1e-5, rtol=1e-5)
    for name in base_grads:
        torch.testing.assert_close(opt_grads[name], base_grads[name], atol=1e-5, rtol=1e-5)


def test_fused_backward_kernel_source_uses_single_pointer_when_inplace():
    source = (ROOT / "verl_speco" / "ops" / "dspark_fused_loss.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    kernel_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_loss_backward_kernel":
            kernel_fn = node
            break
    assert kernel_fn is not None
    arg_names = [arg.arg for arg in kernel_fn.args.args]
    assert "INPLACE" in arg_names
    assert "None if ctx.inplace_grad else grad_logits" in source
    assert "dspark_inplace_logits_grad: false" in (
        ROOT / "verl_speco" / "config" / "speco_base.yaml"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["greedy", "probabilistic"])
def test_joint_confidence_excludes_nonfinite_draft_before_projection(monkeypatch, mode):
    torch.manual_seed(5)
    model = _dspark_model(
        enable_confidence_head=True, confidence_head_alpha=0.5, confidence_target_mode=mode,
    )
    ids = torch.arange(8).view(1, 8)
    hidden, teacher, head = torch.randn(1, 8, 8), torch.randn(1, 8, 8), torch.randn(32, 8)
    forward = model._forward_anchor_blocks

    def inject_nan(*args, **kwargs):
        result = forward(*args, **kwargs).clone()
        result.view(-1, 8)[0, 0] = float("nan")
        return result

    monkeypatch.setattr(model, "_forward_anchor_blocks", inject_nan)
    monkeypatch.setattr(dspark_backend, "fused_total_variation_and_label_ce_with_metrics",
                        _eager_joint_label_ce_tv)

    def run(joint):
        model.zero_grad(set_to_none=True)
        model.fused_joint_ce_tv = joint
        monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: joint)
        torch.manual_seed(51)
        out = model(ids, [hidden, hidden], torch.ones_like(ids), head, target_last_hidden_states=teacher)
        out[0].backward()
        assert out[5]["sanitized_rows"].item() == 1
        return [out[0], out[5]["confidence_accept_rate_sum"], out[5]["confidence_pred_mean_sum"],
                *(p.grad.clone() for p in model.draft_model.confidence_head.parameters())]

    torch.testing.assert_close(run(True), run(False))


def test_zero_weight_nan_acceptance_has_finite_gradient():
    model = _dspark_model(enable_confidence_head=True, confidence_head_alpha=0.5)
    hidden = torch.randn(2, 8, requires_grad=True)
    loss, den, accept, pred = model._compute_confidence_loss_terms(
        hidden_chunk=hidden, prev_chunk=torch.tensor([1, 2]), weights_chunk=torch.tensor([0., 1.]),
        acceptance_target=torch.tensor([float("nan"), 0.3]), expected_shape=(2,),
    )
    loss.backward()
    assert den.item() == 1
    assert accept.item() == pytest.approx(0.3)
    assert torch.isfinite(pred) and torch.isfinite(hidden.grad).all()
    assert torch.count_nonzero(hidden.grad[0]) == 0
    assert all(torch.isfinite(p.grad).all() for p in model.draft_model.confidence_head.parameters())


@pytest.mark.parametrize("top5", [False, True])
@pytest.mark.parametrize("mode", ["greedy", "probabilistic"])
def test_confidence_only_omits_unused_joint_work(monkeypatch, top5, mode):
    torch.manual_seed(445)
    model = _dspark_model(
        l1_loss_alpha=0, enable_confidence_head=True, confidence_head_alpha=0.5,
        confidence_target_mode=mode, fused_joint_ce_tv=True, fast_logits_metrics=top5,
    )
    ids = torch.arange(8).view(1, 8)
    hidden, teacher, head = torch.randn(1, 8, 8), torch.randn(1, 8, 8), torch.randn(32, 8)
    flags = []

    def joint(draft, target, labels, *, compute_tv=True, return_top5=True, **kwargs):
        flags.append((compute_tv, kwargs["return_metrics"], return_top5, kwargs.get("validate_labels", True)))
        tv, ce, metrics = _eager_joint_label_ce_tv(draft, target, labels, return_top5=return_top5, **kwargs)
        return tv if compute_tv else None, ce, metrics

    monkeypatch.setattr(dspark_backend, "fused_total_variation_and_label_ce_with_metrics", joint)

    def run(fused):
        model.zero_grad(set_to_none=True)
        monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: fused)
        torch.manual_seed(79)
        out = model(ids, [hidden, hidden], torch.ones_like(ids), head,
                    target_last_hidden_states=teacher, validated_label_vocab_size=32)
        out[0].backward()
        return [out[0], out[5]["confidence_accept_rate_sum"],
                *(p.grad.clone() for p in model.parameters() if p.grad is not None)]

    torch.testing.assert_close(run(True), run(False), rtol=1e-5, atol=1e-5)
    assert flags == [(mode != "greedy", top5 or mode == "greedy", top5 or mode != "greedy", False)]


@pytest.mark.parametrize("chunk", [0, 2])
def test_next_token_labels_cannot_use_input_validation(monkeypatch, chunk):
    model = _dspark_model(fused_joint_ce_tv=True, l1_chunk_size=chunk, block_size=1)
    ids = torch.arange(8).view(1, 8)
    hidden = torch.randn(1, 8, 8)
    monkeypatch.setattr(model, "_use_fused_distribution_loss", lambda device: True)
    monkeypatch.setattr(dspark_fused_loss, "_validate_logits", lambda *args: None)
    with pytest.raises(ValueError, match="outside the vocabulary"):
        model(ids, [hidden, hidden], torch.ones_like(ids), torch.randn(32, 8),
              target_last_hidden_states=hidden, validated_label_vocab_size=32,
              next_token_ids=torch.full_like(ids, 32), next_token_loss_mask=torch.ones_like(ids))
