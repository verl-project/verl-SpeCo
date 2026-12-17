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
"""DFlash-family vocabulary loss parity and replay routing."""

from __future__ import annotations

import logging
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel
from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def _case(device, dtype, *, dflash2=False, adaptive=False, dspark=False):
    torch.manual_seed(0)
    model_kwargs = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        max_position_embeddings=64,
    )
    if dspark:
        config = DSparkConfig(
            **model_kwargs, block_size=4, num_anchors=3, markov_rank=4
        )
        draft = DSparkDraftModel(config)
        wrapper = DSparkTrainingModel
    elif dflash2:
        config = DFlash2Config(
            **model_kwargs,
            block_size=4,
            num_anchors=3,
            conv_kernel_size=2,
            conv_group_size=4,
            selector_rank=6,
            selector_top_k=12,
        )
        draft = DFlash2DraftModel(config)
        wrapper = DFlash2TrainingModel
    else:
        config = DFlashConfig(**model_kwargs)
        draft = DFlashDraftModel(config)
        wrapper = DFlashTrainingModel

    model = wrapper(
        draft_model=draft,
        block_size=4,
        num_anchors=3,
        loss_decay_gamma=2.0,
        loss_chunk_size=4,
        loss_recompute_min_rows=0,
        **({"l1_loss_alpha": 0.0, "ce_loss_alpha": 1.0} if dspark else {}),
        **(
            {
                "per_position_loss_weight": "dpace",
                "lk_loss_alpha": 0.5,
                "lk_loss_type": "adaptive_hybrid",
                "lk_chunk_size": 4,
            }
            if adaptive
            else {}
        ),
    ).to(device=device, dtype=dtype)
    inputs = {
        "input_ids": torch.randint(0, config.vocab_size, (1, 16), device=device),
        "hidden_states_list": [
            torch.randn((1, 16, 16), device=device, dtype=dtype) for _ in range(2)
        ],
        "loss_mask": torch.ones((1, 16), device=device),
        "lm_head_weight": torch.randn((32, 16), device=device, dtype=dtype),
        "preselected_anchor_positions": torch.tensor([[0, 4, 8]], device=device),
        "preselected_anchor_keep_mask": torch.ones(
            (1, 3), device=device, dtype=torch.bool
        ),
    }
    if adaptive:
        inputs["target_last_hidden_states"] = torch.randn(
            (1, 16, 16), device=device, dtype=dtype
        )
    return model, inputs


def _assert_loss_replay_parity(
    device, dtype, *, dflash2=False, adaptive=False, dspark=False
):
    baseline, inputs = _case(
        device, dtype, dflash2=dflash2, adaptive=adaptive, dspark=dspark
    )
    replay = deepcopy(baseline)
    replay.loss_recompute = True
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
    ):
        expected = baseline(**inputs)
        with patch(
            "verl_speco.backends.dflash_trainer_backend.F.linear",
            wraps=torch.nn.functional.linear,
        ) as linear:
            actual = replay(**inputs)
    if not adaptive:
        vocabulary_projections = [
            call.args[0].size(0)
            for call in linear.call_args_list
            if call.args[1] is inputs["lm_head_weight"]
        ]
        assert vocabulary_projections == ([4, 4, 4] if dspark else [4, 4, 1])

    expected_diagnostics, actual_diagnostics = expected[-1], actual[-1]
    assert actual_diagnostics.keys() == expected_diagnostics.keys()
    if dflash2:
        assert actual_diagnostics["selector_token_count"].item() > 0
        assert "selector_weight_count" in actual_diagnostics
    # BF16 GEMMs can round differently when the number of rows changes.
    tolerance = (
        {"rtol": 1e-2, "atol": 2e-3}
        if dtype == torch.bfloat16
        else {"rtol": 1e-5, "atol": 1e-6}
    )
    for actual_tensor, expected_tensor in zip(actual[:-1], expected[:-1], strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, **tolerance)
    for name, expected_value in expected_diagnostics.items():
        actual_value = actual_diagnostics[name]
        if isinstance(expected_value, torch.Tensor):
            torch.testing.assert_close(
                actual_value,
                expected_value,
                msg=lambda msg: f"{name}: {msg}",
                **tolerance,
            )
        else:
            assert actual_value == expected_value

    if dspark:
        with patch(
            "torch.nn.functional.linear", wraps=torch.nn.functional.linear
        ) as linear:
            actual[0].backward()
        assert [
            call.args[0].size(0)
            for call in linear.call_args_list
            if call.args[1] is inputs["lm_head_weight"]
        ] == [4, 4, 4]
    else:
        actual[0].backward()
    expected[0].backward()
    expected_parameters = dict(baseline.named_parameters())
    for name, parameter in replay.named_parameters():
        torch.testing.assert_close(
            parameter.grad,
            expected_parameters[name].grad,
            msg=lambda msg: f"{name}: {msg}",
            **tolerance,
        )


def test_dspark_loss_replay():
    _assert_loss_replay_parity(torch.device("cpu"), torch.float32, dspark=True)


def test_dspark_reuses_full_distribution_when_l1_is_enabled(caplog):
    model, inputs = _case(torch.device("cpu"), torch.float32, dspark=True)
    model.loss_recompute = True
    model.l1_loss_alpha = 0.9
    inputs["target_last_hidden_states"] = torch.randn(1, 16, 16)
    with patch.object(model, "_replay_dspark_ce") as replay:
        model(**inputs)[0].backward()
    replay.assert_not_called()
    assert "DSpark distribution losses" in caplog.text


@pytest.mark.parametrize(
    ("dflash2", "adaptive"), [(False, False), (True, False), (False, True)]
)
def test_loss_replay_preserves_objectives_and_diagnostics(dflash2, adaptive):
    _assert_loss_replay_parity(
        torch.device("cpu"), torch.float32, dflash2=dflash2, adaptive=adaptive
    )


@pytest.mark.parametrize(
    "fallback",
    [
        "disabled",
        "evaluation",
        "no_grad",
        "threshold",
        "single_chunk",
        "restricted_vocab",
    ],
)
def test_loss_replay_fallback_uses_one_projection(fallback):
    model, inputs = _case(torch.device("cpu"), torch.float32)
    model.loss_recompute = fallback != "disabled"
    if fallback == "evaluation":
        model.eval()
    if fallback == "threshold":
        model.loss_recompute_min_rows = 10
    if fallback == "single_chunk":
        model.loss_chunk_size = 9
    if fallback == "restricted_vocab":
        model.loss_mode = "restricted_ce"
    with (
        torch.set_grad_enabled(fallback != "no_grad"),
        patch.object(model, "_replay_ce_chunks") as replay,
        patch(
            "verl_speco.backends.dflash_trainer_backend.F.linear",
            wraps=torch.nn.functional.linear,
        ) as linear,
    ):
        model(**inputs)
    replay.assert_not_called()
    if fallback != "restricted_vocab":
        assert (
            sum(
                call.args[1] is inputs["lm_head_weight"]
                for call in linear.call_args_list
            )
            == 1
        )


def test_loss_recompute_requires_a_positive_chunk_size():
    model, _ = _case(torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError, match="positive loss_chunk_size"):
        DFlashTrainingModel(
            draft_model=model.draft_model, loss_recompute=True, loss_chunk_size=0
        )


def test_replayed_projection_can_differentiate_the_head():
    torch.manual_seed(23)
    hidden = torch.randn(7, 8, requires_grad=True)
    head = torch.randn(17, 8, requires_grad=True)
    targets = torch.randint(17, (7,))
    expected = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(hidden, head), targets, reduction="none"
    )
    actual, _, _, selector_inputs = DFlashTrainingModel._replay_ce_chunks(
        hidden, targets, head, chunk_size=3, selector_top_k=4
    )
    torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(expected.mean(), (hidden, head))
    actual_grads = torch.autograd.grad(actual.mean(), (hidden, head))
    torch.testing.assert_close(actual_grads, expected_grads)
    assert all(not item.requires_grad for item in selector_inputs)


def test_replay_backward_skips_diagnostics_and_selector_topk():
    torch.manual_seed(29)
    hidden = torch.randn(7, 8, requires_grad=True)
    head = torch.randn(17, 8, requires_grad=True)
    targets = torch.randint(17, (7,))
    calls = {"argmax": 0, "topk": 0, "linear": 0, "cross_entropy": 0}
    original_argmax = torch.Tensor.argmax
    original_topk = torch.Tensor.topk
    original_linear = torch.nn.functional.linear
    original_cross_entropy = torch.nn.functional.cross_entropy

    def counting_argmax(tensor, *args, **kwargs):
        calls["argmax"] += 1
        return original_argmax(tensor, *args, **kwargs)

    def counting_topk(tensor, *args, **kwargs):
        calls["topk"] += 1
        return original_topk(tensor, *args, **kwargs)

    def counting_linear(*args, **kwargs):
        calls["linear"] += 1
        return original_linear(*args, **kwargs)

    def counting_cross_entropy(*args, **kwargs):
        calls["cross_entropy"] += 1
        return original_cross_entropy(*args, **kwargs)

    with (
        patch.object(torch.Tensor, "argmax", counting_argmax),
        patch.object(torch.Tensor, "topk", counting_topk),
        patch(
            "verl_speco.backends.dflash_trainer_backend.F.linear",
            counting_linear,
        ),
        patch(
            "verl_speco.backends.dflash_trainer_backend.F.cross_entropy",
            counting_cross_entropy,
        ),
    ):
        actual, _, _, selector_inputs = DFlashTrainingModel._replay_ce_chunks(
            hidden, targets, head, chunk_size=3, selector_top_k=4
        )
        assert calls == {
            "argmax": 3,
            "topk": 6,
            "linear": 3,
            "cross_entropy": 3,
        }
        actual.mean().backward()
    assert calls == {
        "argmax": 3,
        "topk": 6,
        "linear": 6,
        "cross_entropy": 6,
    }
    assert selector_inputs is not None
    assert all(not item.requires_grad for item in selector_inputs)


def test_loss_chunk_size_without_recompute_warns(caplog):
    with caplog.at_level(logging.WARNING):
        _case(torch.device("cpu"), torch.float32)
    assert any(
        "loss_recompute is disabled" in record.getMessage() for record in caplog.records
    )


def test_replay_requested_below_threshold_warns_once(caplog):
    model, inputs = _case(torch.device("cpu"), torch.float32)
    model.loss_recompute = True
    model.loss_recompute_min_rows = 10_000
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model(**inputs)
        model(**inputs)
    inactive = [
        record
        for record in caplog.records
        if "vocabulary loss replay is inactive" in record.getMessage()
    ]
    assert len(inactive) == 1
    assert "loss_recompute_min_rows" in inactive[0].getMessage()


def test_active_replay_emits_no_inactive_warning(caplog):
    model, inputs = _case(torch.device("cpu"), torch.float32)
    model.loss_recompute = True
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        model(**inputs)
    assert not any(
        "vocabulary loss replay is inactive" in record.getMessage()
        for record in caplog.records
    )


def test_replay_below_min_bytes_warns_and_falls_back(caplog):
    model, inputs = _case(torch.device("cpu"), torch.float32)
    model.loss_recompute = True
    model.loss_recompute_min_bytes = 10**12
    caplog.clear()
    with (
        caplog.at_level(logging.WARNING),
        patch.object(model, "_replay_ce_chunks") as replay,
    ):
        model(**inputs)
    replay.assert_not_called()
    messages = [
        record.getMessage()
        for record in caplog.records
        if "vocabulary loss replay is inactive" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "loss_recompute_min_bytes" in messages[0]


def test_estimate_logit_bytes_counts_logits_and_fp32_softmax():
    _, inputs = _case(torch.device("cpu"), torch.float32)
    weight = inputs["lm_head_weight"]
    rows = 7
    assert DFlashTrainingModel._estimate_logit_bytes(rows, weight) == (
        rows * weight.size(0) * (weight.element_size() + 4)
    )


def test_estimate_logit_bytes_uses_autocast_dtype_for_fp32_weight():
    # FP32 LM head + BF16 autocast emits BF16 logits, so the logits term is 2,
    # not the weight's 4; only the FP32 log-softmax adds 4. Regression guard for
    # a byte threshold set between the two estimates.
    _, inputs = _case(torch.device("cpu"), torch.float32)
    weight = inputs["lm_head_weight"]
    assert weight.element_size() == 4
    rows = 7
    with torch.autocast("cpu", dtype=torch.bfloat16):
        estimate = DFlashTrainingModel._estimate_logit_bytes(rows, weight)
    assert estimate == rows * weight.size(0) * (2 + 4)


def test_benchmark_reports_training_trigger_conditions():
    from tools.benchmark_loss_recompute import run_case

    common = dict(
        device=torch.device("cpu"),
        hidden_size=8,
        vocab_size=16,
        rows=6,
        chunk_size=2,
        dtype=torch.bfloat16,
        warmup=0,
        repeats=1,
    )
    below_rows = run_case(**common, min_rows=10, min_bytes=0)
    trigger = below_rows["training_trigger"]
    assert trigger["rows_gate_met"] is False
    assert trigger["chunk_gate_met"] is True
    assert trigger["benchmark_forces_replay"] is True
    assert trigger["would_replay_in_training"] is False

    below_bytes = run_case(**common, min_rows=1, min_bytes=10**9)
    trigger = below_bytes["training_trigger"]
    assert trigger["bytes_gate_met"] is False
    assert trigger["would_replay_in_training"] is False

    active = run_case(**common, min_rows=1, min_bytes=0)
    trigger = active["training_trigger"]
    assert trigger["rows_gate_met"] is True
    assert trigger["bytes_gate_met"] is True
    assert trigger["chunk_gate_met"] is True
    assert trigger["would_replay_in_training"] is True


def test_replay_warns_on_pathologically_small_chunk(caplog):
    base, _ = _case(torch.device("cpu"), torch.float32)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        DFlashTrainingModel(
            draft_model=base.draft_model,
            loss_recompute=True,
            loss_chunk_size=4,
        )
    assert any(
        "loss_chunk_size=4" in record.getMessage()
        and "backward recompute" in record.getMessage()
        for record in caplog.records
    )
