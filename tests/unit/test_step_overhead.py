# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Execute production methods without the optional verl training stack."""
import ast
import asyncio
import logging
import time
from contextlib import nullcontext
from pathlib import Path
from queue import Queue
from threading import Event, current_thread, get_ident
from types import SimpleNamespace
from typing import Any, Optional, cast

import pytest
import torch

from verl_speco.trainer.standalone_batch_finalize import AsyncBatchFinalizer
from verl_speco.trainer.tq_retry import retry_io
from verl_speco.trainer.tq_sample_source import TQFeatureDataLoader, TQPrefetchIterator

ROOT = Path(__file__).resolve().parents[2]


def _trainer():
    path = ROOT / "verl_speco/trainer/base_trainer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DrafterBaseTrainer")
    names = {
        "_pack_training_diagnostics", "_accumulate_training_diagnostics", "_summarize_step_metrics",
        "_record_dflash_training_metrics",
        "_reduce_training_metric", "_reduce_loss_statistics", "_reduce_loss_metrics",
        "_reduce_standalone_step_statistics", "_training_step_on_batch", "_clip_training_grad_norm",
        "_sanitize_sequence_tensor", "_mask_loss_for_bad_inputs", "_sanitize_training_batch",
    }
    cls.bases = []
    cls.body = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    calls = []

    def reduce(value, group=None):
        calls.append((group, value.dtype))
        value.mul_(2)

    namespace = dict(torch=torch, logging=logging, logger=logging.getLogger("overhead-test"),
                     Any=Any, Optional=Optional, cast=cast, time=time, device_name="cpu",
                     dist=SimpleNamespace(all_reduce=reduce))
    constants = [n for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id in {"_VAT_METRIC_KEYS", "_OPD_METRIC_KEYS"} for t in n.targets)]
    exec(compile(ast.Module(body=[*constants, cls], type_ignores=[]), str(path), "exec"), namespace)
    trainer = namespace[cls.name]()
    trainer._training_metric_sums, trainer._training_metric_steps = {}, 0
    trainer.training_device_mesh = None
    trainer._get_sp_group = lambda: "sp"
    trainer._get_dp_group = lambda: "dp"
    trainer._get_sp_world_size = trainer._get_dp_world_size = lambda: 2
    trainer._block_drafter_metric_prefix = lambda: "dspark"
    return trainer, calls


@pytest.mark.parametrize("dtype,expected_calls", [(torch.float32, 2), (torch.float64, 4)])
def test_combined_statistics_preserve_values_groups_and_precision(dtype, expected_calls):
    legacy, legacy_calls = _trainer()
    combined, calls = _trainer()
    values = [torch.tensor(v, dtype=dtype, requires_grad=True) for v in (2., 3., 5.)]
    data = dict(zip(("total_local_vloss", "total_local_ploss", "local_num_tokens"), values))
    data["diagnostics"] = {"correct_count": torch.tensor(2.),
                           "loss_sum_per_position": torch.tensor([1., 2., 3.])}
    legacy._record_dflash_training_metrics(data)
    expected = legacy._reduce_loss_metrics(*values)
    result = combined._reduce_standalone_step_statistics(data)
    assert len(legacy_calls) == 4 and len(calls) == expected_calls
    assert [group for group, _ in calls] == ["sp", "dp"] * (expected_calls // 2)
    assert result[3] == expected[3] == 4
    for actual, old in zip(result[:3], expected[:3]):
        assert actual.dtype == dtype and not actual.requires_grad
        torch.testing.assert_close(actual, old)
    assert combined._training_metric_steps == legacy._training_metric_steps == 1
    assert combined._training_metric_sums == legacy._training_metric_sums


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize("skip", ["nan", "empty"])
def test_dspine_skipped_batch_does_not_pollute_loss_breakdown(combined, skip):
    trainer, _ = _trainer()
    trainer.rank = 0
    trainer.model = torch.nn.Linear(2, 1, bias=False)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
    trainer.lr_scheduler = None
    trainer.training_steps = trainer.optimizer_steps_total = 0
    trainer.combine_standalone_metrics = combined
    trainer._ulysses_group_context = nullcontext
    trainer.record_training_timing = lambda *args: None
    trainer._is_checkpoint_leader = trainer._is_ep_active = lambda: False
    trainer._block_drafter_metric_prefix = lambda: "dspine"

    def compute_loss(model, batch, pad):
        bad = batch["bad"]
        total = model.weight.sum() * 0 + (float("nan") if bad and skip == "nan" else 16.0)
        return {
            "total_local_vloss": torch.tensor(0.0),
            "total_local_ploss": total,
            "local_num_tokens": torch.tensor(0.0 if bad and skip == "empty" else 4.0),
            "v_weight": 0.0,
            "p_weight": 1.0,
            "diagnostics": {
                "base_contribution": total.detach() - 4,
                "alignment_contribution": torch.tensor(1.0),
                "refinement_contribution": torch.tensor(3.0),
            },
        }

    trainer.backend = SimpleNamespace(
        model_type="dspine", compute_loss=compute_loss, enable_standalone_training_metrics=True
    )
    assert asyncio.run(trainer._training_step_on_batch({"bad": False}, 1))
    before = trainer._training_metric_sums.copy()
    assert before["dspine/base_contribution"] / before["dspine/loss_sequences"] == 3
    assert not asyncio.run(trainer._training_step_on_batch({"bad": True}, 2))
    assert trainer._training_metric_sums == before
    assert trainer._training_metric_steps == trainer.optimizer_steps_total == 1


def test_combined_statistics_preserve_actual_optimizer_update():
    trainers = [_trainer()[0], _trainer()[0]]
    for index, trainer in enumerate(trainers):
        trainer.model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            trainer.model.weight.fill_(0.25)
        trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
        trainer.lr_scheduler = None
        trainer.training_steps = trainer.optimizer_steps_total = 0
        trainer.combine_standalone_metrics = bool(index)
        trainer._ulysses_group_context = nullcontext
        trainer.record_training_timing = lambda *args: None
        trainer._is_checkpoint_leader = lambda: False
        # EP helpers are out of scope for this AST-extracted harness.
        trainer._is_ep_active = lambda: False
        trainer._sync_non_expert_grads = lambda: None

        def compute_loss(model, batch, pad):
            loss = model(batch["hidden_states"]).float().square().sum()
            return {"total_local_vloss": loss, "total_local_ploss": loss * 0,
                    "local_num_tokens": torch.tensor(3.), "v_weight": 1., "p_weight": 0.,
                    "diagnostics": {"ce_loss_sum": loss.detach(), "correct_count": torch.tensor(2.)}}

        trainer.backend = SimpleNamespace(model_type="dspark", compute_loss=compute_loss,
                                          enable_standalone_training_metrics=True)
        for step in range(3):
            assert asyncio.run(trainer._training_step_on_batch({"hidden_states": torch.ones(3, 2)}, step))
    torch.testing.assert_close(trainers[0].model.weight, trainers[1].model.weight, rtol=0, atol=0)
    assert trainers[0]._training_metric_sums == trainers[1]._training_metric_sums


def test_sanitizing_does_not_read_debug_counters_back_to_cpu(monkeypatch):
    trainer, _ = _trainer()
    trainer.backend = SimpleNamespace(model_type="dspark")
    trainer._get_hidden_state_clip_value = lambda: None
    trainer.rank = 0
    batch = {"hidden_states": torch.tensor([[[float("nan"), 1.], [2., 3.]]]),
             "target_last_hidden_states": torch.tensor([[[1., 1.], [float("inf"), 2.]]]),
             "loss_mask": torch.ones(1, 2), "attention_mask": torch.ones(1, 2)}
    logger = logging.getLogger("overhead-test")
    monkeypatch.setattr(logger, "isEnabledFor", lambda level: False)

    def forbidden(*args, **kwargs):
        pytest.fail("DEBUG counters must not synchronize with CPU when DEBUG is disabled")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", forbidden)
        patch.setattr(torch.Tensor, "item", forbidden)
        result = trainer._sanitize_training_batch(batch)
    assert torch.isfinite(result["hidden_states"]).all()
    assert torch.isfinite(result["target_last_hidden_states"]).all()
    assert result["loss_mask"].tolist() == [[0., 0.]]
    assert result["attention_mask"].tolist() == [[0., 1.]]


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.bfloat16),
        ("cpu", torch.float16),
        ("cpu", torch.float32),
        ("cpu", torch.float64),
        ("npu", torch.bfloat16),
    ],
)
@pytest.mark.parametrize("clip_value", [None, 100.25])
def test_hidden_row_sanitization_matches_full_precision_scan(device, dtype, clip_value):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU unavailable")

    trainer, _ = _trainer()
    trainer.rank = 0
    features = torch.ones((2, 5, 2, 3), device=device, dtype=dtype).transpose(-1, -2)
    features[0, 1, 0, 0] = float("nan")
    features[0, 2, 1, 0] = float("inf")
    features[0, 3, 0, 1] = float("-inf")
    features[0, 4, 2, 0] = 102.0
    features[1, 0, 0, 0] = -103.0
    features[1, 1, 0, 0] = 100.25
    features[1, 2, 1, 1] = -100.25
    original = features.clone()
    expected_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    expected = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_value is not None:
        expected_bad |= (
            expected.float().abs().flatten(start_dim=2).amax(dim=-1) > clip_value
        )
        expected = expected.clamp(-clip_value, clip_value)

    actual, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", clip_value
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_bad, expected_bad)
    torch.testing.assert_close(features, original, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("layout", ["contiguous", "transpose", "slice", "expand"])
@pytest.mark.parametrize("clip_value", [None, 0.0, 1.0, 100.25])
def test_hidden_row_sanitization_matches_legacy_for_layouts_and_thresholds(
    layout, clip_value
):
    trainer, _ = _trainer()
    trainer.rank = 0

    base = torch.tensor(
        [
            [
                [[float("nan"), 1.0, -2.0], [3.0, 100.25, -100.25]],
                [[float("inf"), -float("inf"), 0.0], [10000.0, -10000.0, 1.0]],
            ],
            [
                [[100.25, -100.25, 9.0], [-9.0, 0.0, 4.0]],
                [[float("nan"), float("inf"), -float("inf")], [0.0, 0.0, 0.0]],
            ],
        ],
        dtype=torch.float32,
    )
    features = {
        "contiguous": base,
        "transpose": base.transpose(-1, -2),
        "slice": base[:, :, :, :2],
        "expand": base[:, :, :, :1].expand(-1, -1, -1, 3),
    }[layout]
    original = features.clone()

    old_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    expected = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if clip_value is not None:
        old_bad |= (
            expected.detach().float().abs().flatten(start_dim=2).amax(dim=-1)
            > clip_value
        )
        expected = expected.clamp(-clip_value, clip_value)

    actual, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", clip_value
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_bad, old_bad)
    torch.testing.assert_close(features, original, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_hidden_row_sanitization_bf16_production_width_noncontiguous(
    device, monkeypatch
):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU unavailable")
    trainer, _ = _trainer()
    trainer.rank = 0
    features = torch.ones(
        (1, 513, 6, 4096), device=device, dtype=torch.bfloat16
    ).transpose(-1, -2)
    assert features.numel() > 8 * 1024 * 1024
    assert features.dim() > 3 and not features.is_contiguous()
    above_threshold = torch.nextafter(
        torch.tensor(1.0e4, dtype=torch.bfloat16),
        torch.tensor(float("inf"), dtype=torch.bfloat16),
    ).item()
    features[0, 0, 0, 0] = float("nan")
    features[0, 1, 2, 0] = float("inf")
    features[0, 2, 4, 0] = -20000.0
    features[0, 3, 1, 0] = 10000.0
    features[0, 4, 3, 0] = -10000.0
    features[0, 5, 5, 0] = above_threshold
    original = features.clone()
    expected_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    expected = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    expected_bad |= expected.float().abs().flatten(start_dim=2).amax(dim=-1) > 1.0e4
    expected = expected.clamp(-1.0e4, 1.0e4)
    assert bool(expected_bad[0, 2]) and bool(expected_bad[0, 5])

    # The reduction branch follows the contiguity of the buffer returned by
    # nan_to_num, not the input layout. Derive the expectation the same way
    # instead of asserting an allocator-specific flattening behaviour.
    sanitized = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    sanitized_is_noncontiguous = not sanitized.is_contiguous()
    del sanitized
    reductions = []
    original_aminmax = torch.aminmax
    original_amin, original_amax = torch.amin, torch.amax

    def tracked_aminmax(*args, **kwargs):
        reductions.append("aminmax")
        return original_aminmax(*args, **kwargs)

    def tracked_amin(*args, **kwargs):
        reductions.append("amin")
        return original_amin(*args, **kwargs)

    def tracked_amax(*args, **kwargs):
        reductions.append("amax")
        return original_amax(*args, **kwargs)

    monkeypatch.setattr(torch, "aminmax", tracked_aminmax)
    monkeypatch.setattr(torch, "amin", tracked_amin)
    monkeypatch.setattr(torch, "amax", tracked_amax)
    actual, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 1.0e4
    )
    assert reductions == (
        ["amin", "amax"] if sanitized_is_noncontiguous else ["aminmax"]
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_bad, expected_bad)
    torch.testing.assert_close(features, original, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hidden_row_sanitization_uses_large_tensor_path(device, dtype):
    # Keep both the element count and flattened feature width above their
    # gates so the allocation-reduced threshold path is exercised.
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU unavailable")

    trainer, _ = _trainer()
    trainer.rank = 0
    features = torch.ones((1, 257, 8, 4096), device=device, dtype=dtype).transpose(
        -1, -2
    )
    assert features.numel() > 8 * 1024 * 1024
    above_threshold = torch.nextafter(
        torch.tensor(1.0e4, dtype=dtype), torch.tensor(float("inf"), dtype=dtype)
    ).item()
    below_threshold = torch.nextafter(
        torch.tensor(-1.0e4, dtype=dtype), torch.tensor(float("-inf"), dtype=dtype)
    ).item()
    features[0, 0, 0, 0] = float("nan")
    features[0, 1, 0, 1] = float("inf")
    features[0, 2, 0, 2] = -float("inf")
    features[0, 3, 0, 3] = above_threshold
    features[0, 4, 1, 0] = below_threshold
    features[0, 5, 2, 0] = above_threshold
    original = features.clone()

    expected_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    expected = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    expected_bad |= expected.float().abs().flatten(start_dim=2).amax(dim=-1) > 1.0e4
    expected = expected.clamp(-1.0e4, 1.0e4)
    assert bool(expected_bad[0, 3]) and bool(expected_bad[0, 4]) and bool(expected_bad[0, 5])

    actual, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 1.0e4
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_bad, expected_bad)
    torch.testing.assert_close(features, original, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("feature_width", [1, 1024, 4095])
def test_large_narrow_tensor_sanitization_retains_legacy_path(
    monkeypatch, feature_width
):
    trainer, _ = _trainer()
    trainer.rank = 0
    token_rows = 8 * 1024 * 1024 // feature_width + 1
    features = torch.ones((1, token_rows, feature_width), dtype=torch.bfloat16)
    assert features.numel() > 8 * 1024 * 1024
    above_threshold = torch.nextafter(
        torch.tensor(1.0e4, dtype=torch.bfloat16),
        torch.tensor(float("inf"), dtype=torch.bfloat16),
    ).item()
    below_threshold = torch.nextafter(
        torch.tensor(-1.0e4, dtype=torch.bfloat16),
        torch.tensor(float("-inf"), dtype=torch.bfloat16),
    ).item()
    features[0, 0, 0] = float("nan")
    features[0, 1, 0] = above_threshold
    features[0, 2, 0] = below_threshold
    original = features.clone()

    expected_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    expected = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    expected_bad |= expected.float().abs().flatten(start_dim=2).amax(dim=-1) > 1.0e4
    expected = expected.clamp(-1.0e4, 1.0e4)
    assert bool(expected_bad[0, 1]) and bool(expected_bad[0, 2])

    def fail_large_tensor_path(*args, **kwargs):
        pytest.fail("narrow features must retain the legacy reduction path")

    monkeypatch.setattr(torch, "aminmax", fail_large_tensor_path)
    actual, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 1.0e4
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_bad, expected_bad)
    torch.testing.assert_close(features, original, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize(
    "dtype,token_rows,expect_aminmax",
    [
        (torch.bfloat16, 8 * 1024 * 1024 // 4096, False),
        (torch.bfloat16, 8 * 1024 * 1024 // 4096 + 1, True),
        (torch.float16, 8 * 1024 * 1024 // 4096, False),
        (torch.float16, 8 * 1024 * 1024 // 4096 + 1, True),
        (torch.float32, 8 * 1024 * 1024 // 4096 + 1, False),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_large_tensor_sanitization_gate_boundaries(
    device, dtype, token_rows, expect_aminmax, monkeypatch
):
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU unavailable")

    trainer, _ = _trainer()
    trainer.rank = 0
    features = torch.ones((1, token_rows, 4096), device=device, dtype=dtype)
    if expect_aminmax:
        assert features.numel() > 8 * 1024 * 1024
    else:
        assert features.numel() <= 8 * 1024 * 1024 or dtype is torch.float32
    above_threshold = torch.nextafter(
        torch.tensor(1.0e4, dtype=dtype), torch.tensor(float("inf"), dtype=dtype)
    ).item()
    below_threshold = torch.nextafter(
        torch.tensor(-1.0e4, dtype=dtype), torch.tensor(float("-inf"), dtype=dtype)
    ).item()
    features[0, 0, 0] = float("nan")
    features[0, 1, 0] = above_threshold
    features[0, 2, 0] = below_threshold
    original = features.clone()

    expected_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    expected = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    expected_bad |= expected.float().abs().flatten(start_dim=2).amax(dim=-1) > 1.0e4
    expected = expected.clamp(-1.0e4, 1.0e4)
    assert bool(expected_bad[0, 1]) and bool(expected_bad[0, 2])

    original_aminmax = torch.aminmax
    calls = 0

    def tracked_aminmax(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_aminmax(*args, **kwargs)

    monkeypatch.setattr(torch, "aminmax", tracked_aminmax)
    actual, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 1.0e4
    )
    assert (calls > 0) is expect_aminmax
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual_bad, expected_bad)
    torch.testing.assert_close(features, original, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_large_tensor_sanitization_preserves_gradients(dtype):
    trainer, _ = _trainer()
    trainer.rank = 0
    features = torch.ones((2, 1025, 4096), dtype=dtype, requires_grad=True)
    assert features.numel() > 8 * 1024 * 1024
    above = torch.nextafter(
        torch.tensor(10000.0, dtype=dtype),
        torch.tensor(float("inf"), dtype=dtype),
    ).item()
    below = torch.nextafter(
        torch.tensor(-10000.0, dtype=dtype),
        torch.tensor(float("-inf"), dtype=dtype),
    ).item()
    assert abs(above) > 10000.0 and abs(below) > 10000.0
    with torch.no_grad():
        features[0, 0, 0] = float("nan")
        features[1, 1, 1] = above
        features[1, 2, 2] = below

    reference = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    reference_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    reference_bad |= (
        reference.detach().float().abs().flatten(start_dim=2).amax(dim=-1) > 10000.0
    )
    # The sanitizer's contract is value clipping, not row-level loss masking.
    # Those masks are applied by ``_mask_loss_for_bad_inputs`` afterward.
    (expected_grad,) = torch.autograd.grad(
        reference.clamp(-10000.0, 10000.0).sum(), features
    )

    sanitized, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 10000.0
    )
    torch.testing.assert_close(actual_bad, reference_bad)
    (actual_grad,) = torch.autograd.grad(sanitized.sum(), features)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    assert actual_grad[1, 1, 1] == 0 and actual_grad[1, 2, 2] == 0


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_large_noncontiguous_sanitization_preserves_gradients(device, dtype):
    # The feature-transposed input exercises the non-contiguous reduction
    # branch on CPU, and the same transposed layout through the contiguous
    # buffer returned by nan_to_num on Ascend NPU.
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("Ascend NPU unavailable")
    trainer, _ = _trainer()
    trainer.rank = 0
    base = torch.ones(
        (1, 513, 6, 4096), device=device, dtype=dtype, requires_grad=True
    )
    features = base.transpose(-1, -2)
    assert features.numel() > 8 * 1024 * 1024
    assert not features.is_contiguous()
    above = torch.nextafter(
        torch.tensor(1.0e4, dtype=dtype, device=device),
        torch.tensor(float("inf"), dtype=dtype, device=device),
    ).item()
    below = torch.nextafter(
        torch.tensor(-1.0e4, dtype=dtype, device=device),
        torch.tensor(float("-inf"), dtype=dtype, device=device),
    ).item()
    with torch.no_grad():
        features[0, 0, 0, 0] = float("nan")
        features[0, 1, 1, 0] = above
        features[0, 2, 2, 0] = below
        features[0, 3, 3, 0] = 5.0
    original = base.detach().clone()

    reference = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    reference_bad = ~torch.isfinite(features).flatten(start_dim=2).all(dim=-1)
    reference_bad |= (
        reference.detach().float().abs().flatten(start_dim=2).amax(dim=-1) > 1.0e4
    )
    (expected_grad,) = torch.autograd.grad(
        reference.clamp(-1.0e4, 1.0e4).sum(), base
    )

    sanitized, actual_bad = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 1.0e4
    )
    torch.testing.assert_close(actual_bad, reference_bad)
    (actual_grad,) = torch.autograd.grad(sanitized.sum(), base)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)
    torch.testing.assert_close(
        base.detach(), original, atol=0, rtol=0, equal_nan=True
    )
    assert actual_grad[0, 1, 0, 1] == 0 and actual_grad[0, 2, 0, 2] == 0
    assert actual_grad[0, 3, 0, 3] == 1


def test_sanitization_preserves_gradients_for_trainable_inputs():
    trainer, _ = _trainer()
    trainer.rank = 0
    features = torch.tensor([[[-101.0, 50.0, 100.0, float("nan")]]], requires_grad=True)
    reference = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).clamp(
        -100.0, 100.0
    )
    (expected_grad,) = torch.autograd.grad(reference.sum(), features)

    sanitized, _ = trainer._sanitize_sequence_tensor(features, "hidden_states", 100.0)
    (actual_grad,) = torch.autograd.grad(sanitized.sum(), features)
    torch.testing.assert_close(actual_grad, expected_grad, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_sanitization_preserves_nan_bit_patterns(dtype):
    trainer, _ = _trainer()
    trainer.rank = 0
    bits = {
        torch.bfloat16: (0x7FC1, 0xFFC1),
        torch.float16: (0x7E01, 0xFE01),
    }[dtype]
    features = torch.ones((1, 2049, 4096), dtype=dtype)
    assert features.numel() > 8 * 1024 * 1024
    feature_bits = features.view(torch.uint16)
    feature_bits[0, 0, :2] = torch.tensor(bits, dtype=torch.uint16)
    original = feature_bits.clone()

    sanitized, bad_rows = trainer._sanitize_sequence_tensor(
        features, "hidden_states", 1.0e4
    )

    assert bad_rows[0, 0]
    assert not bad_rows[0, 1:].any()
    assert sanitized[0, 0, :2].tolist() == [0.0, 0.0]
    torch.testing.assert_close(feature_bits, original, atol=0, rtol=0)


def _metrics_function():
    path = ROOT / "verl_speco/trainer/draft_training_loop.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_submit_standalone_metrics")
    namespace = dict(retry_io=lambda op, **kw: retry_io(op, **dict(kw, initial_backoff=0, max_backoff=0)),
                     put_queue=lambda queue, event, **kw: queue.put(event), logger=logging.getLogger(__name__))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name]


def test_metrics_use_existing_background_executor_and_preserve_every_snapshot():
    started, release = Event(), Event()
    order, threads = [], []
    caller = get_ident()

    class Events:
        def put(self, event):
            threads.append(get_ident())
            started.set()
            assert release.wait(5)
            order.append(event["step"])

    finalizer = AsyncBatchFinalizer(3)
    try:
        finalizer.submit(lambda: order.append("ack"))
        send = _metrics_function()
        for step in (1, 2):
            send(finalizer, Events(), {"kind": "training_metrics", "step": step}, {})
        assert started.wait(5) and order == ["ack"]
        release.set()
        finalizer.drain()
        assert order == ["ack", 1, 2]
        assert len(set(threads)) == 1 and threads[0] != caller
    finally:
        release.set()
        finalizer.close()


def test_metrics_retry_and_report_permanent_failure():
    attempts, events = [], Queue()

    class Events:
        def put(self, event):
            if event["kind"] == "training_metrics":
                attempts.append(1)
                raise TimeoutError("metrics queue unavailable")
            events.put(event)

    finalizer = AsyncBatchFinalizer(2)
    _metrics_function()(finalizer, Events(), {"kind": "training_metrics", "step": 9}, {})
    with pytest.raises(TimeoutError):
        finalizer.drain()
    with pytest.raises(TimeoutError):
        finalizer.close()
    assert len(attempts) == 3
    assert events.get_nowait() == {"kind": "finalization_failed", "phase": "metrics", "step": 9}


def test_pin_thread_limits_its_threads_without_changing_main_thread(monkeypatch):
    before = torch.get_num_threads()
    calls = []
    original = torch.set_num_threads

    def set_threads(count):
        calls.append((current_thread().name, count))
        original(count)

    monkeypatch.setattr(torch, "set_num_threads", set_threads)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
    commands = Queue()
    commands.put({"kind": "batch", "assignments": [[{"key": "k", "tag": {"sequence_no": 0}}]],
                  "global_keys": ["k"], "global_sequence_nos": [0]})
    commands.put({"kind": "stop"})
    store = SimpleNamespace(connect=lambda: None, owner_ready=lambda: True)
    loader = TQFeatureDataLoader(store, batch_size=1, rank=0, world_size=1, scheduled_commands=commands,
                                 prepare_batch=lambda entries, **kw: {"hidden_states": torch.ones(1)})
    source = TQPrefetchIterator(loader, 2, pin_memory=True, prepare_workers=0)
    try:
        assert next(source).prepared_batch is not None
    finally:
        source.close()
    assert ("file-pin-0", 1) in calls
    assert torch.get_num_threads() == before


@pytest.mark.parametrize("dtype,expected_calls", [(torch.float32, 2), (torch.float64, 4)])
@pytest.mark.parametrize("has_graph", [False, True])
def test_combined_statistics_include_missing_gradient_graph_without_extra_reduction(dtype, expected_calls, has_graph):
    trainer, calls = _trainer()
    local_loss = torch.tensor(3.0, dtype=dtype, requires_grad=has_graph)
    data = {"total_local_vloss": torch.tensor(0.0, dtype=dtype),
            "total_local_ploss": local_loss, "local_num_tokens": torch.tensor(5.0, dtype=dtype),
            "v_weight": 0.0, "p_weight": 1.0,
            "diagnostics": {"correct_count": torch.tensor(2.0)}}
    result = trainer._reduce_standalone_step_statistics(data, check_grad_graph=True)
    assert len(calls) == expected_calls
    assert result[2].item() == 20.0
    assert trainer._standalone_missing_grad_graph is not has_graph
    assert trainer._training_metric_sums["dspark/correct_count"] == 8.0


@pytest.mark.parametrize("single_step,steps,expected", [
    (True, "1", [[1, 0, 1, 1]]), (False, "2", [[1, 0, 0, 1]]),
])
def test_eagle_bad_row_masks_prediction_window(single_step, steps, expected):
    trainer, _ = _trainer()
    trainer.backend = SimpleNamespace(model_type="eagle3", single_step_prediction=single_step)
    trainer.config = SimpleNamespace(rollout=SimpleNamespace(
        drafter=SimpleNamespace(training={"ttt_length": steps})))
    bad = torch.tensor([[False, True, False, False]])
    loss, attention = trainer._mask_loss_for_bad_inputs(torch.ones(1, 4), bad, torch.ones(1, 4))
    assert loss.tolist() == expected
    assert attention.tolist() == [[1, 0, 1, 1]]
