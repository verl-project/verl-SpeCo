# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from verl_speco.backends.dspark_trainer_backend import (
    DSparkTrainerBackend,
    DSparkTrainingModel,
)
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


@pytest.mark.parametrize(
    ("sample_windows", "packing"),
    [(True, True), (True, False), (False, True), (True, None)],
)
def test_backend_validates_response_window_packing_at_initialization(
    sample_windows, packing
):
    training = {"dspark_response_window_sampling": sample_windows}
    if packing is not None:
        training["packing"] = {"enable": packing}
    config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training))
    )

    if sample_windows and packing:
        with pytest.raises(ValueError, match=r"packing\.enable=false"):
            DSparkTrainerBackend(config, None)
    else:
        assert DSparkTrainerBackend(config, None).config is config


def test_dsv4_rejects_response_window_sampling():
    from verl_speco.backends.dsv4_dspark_trainer_backend import DSV4DSparkTrainerBackend

    training = {"dspark_response_window_sampling": True}
    config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training))
    )
    with pytest.raises(ValueError, match="dsv4_dspark does not support"):
        DSV4DSparkTrainerBackend(config, None)


def training_model(block_size=4, num_anchors=4, **config_overrides):
    config_values = dict(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        markov_rank=4,
    )
    config = DSparkConfig(**(config_values | config_overrides))
    return DSparkTrainingModel(
        draft_model=DSparkDraftModel(config),
        block_size=block_size,
        num_anchors=num_anchors,
        confidence_head_alpha=0.0,
        l1_loss_alpha=0.0,
        ce_loss_alpha=1.0,
        response_window_sampling=True,
    )


@pytest.mark.parametrize("prompt_length", [3, 2050])
def test_forward_uses_available_prefix_and_full_response_block(
    prompt_length, monkeypatch
):
    model = training_model()
    masks = []
    context_positions = []
    draft_forward = model.draft_model.forward

    def record_attention_mask(*args, **kwargs):
        masks.append(kwargs["dense_attention_mask"])
        context_positions.append(kwargs["context_position_ids"][0])
        return draft_forward(*args, **kwargs)

    monkeypatch.setattr(model.draft_model, "forward", record_attention_mask)
    rows = prompt_length + 5
    ids = torch.arange(rows).unsqueeze(0) % 31
    loss_mask = torch.zeros_like(ids, dtype=torch.float32)
    loss_mask[:, prompt_length:] = 1
    loss, *_ = model(
        input_ids=ids,
        hidden_states_list=[torch.randn(1, rows, 8) for _ in range(2)],
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(32, 8),
    )

    assert torch.isfinite(loss)
    positions = context_positions[0]
    visible_context = (
        masks[0].reshape(-1, masks[0].shape[-1])[:, : positions.numel()].any(dim=0)
    )
    assert positions[visible_context].tolist() == list(
        range(max(0, prompt_length - 2048), prompt_length)
    )


@pytest.mark.parametrize("tokens", [[1, 1, 0, 1, 1], [1] * 4])
def test_rejects_masked_or_incomplete_blocks(tokens):
    model = training_model()
    mask = torch.tensor([tokens])
    _, keep = model._sample_anchor_positions(mask.size(1), mask, mask.device)
    assert not keep.any()


@pytest.mark.parametrize(
    ("rows", "block_size", "num_anchors", "expected"),
    [(8, 4, 4, [0, 1, 2, 3]), (13, 4, 3, [0, 4, 8]), (512, 256, 2, None)],
)
def test_anchor_gap(rows, block_size, num_anchors, expected):
    model = training_model(block_size, num_anchors)
    mask = torch.ones((1, rows))
    anchors, keep = model._sample_anchor_positions(rows, mask, mask.device)
    if expected is None:
        assert keep.sum().item() == 1
    else:
        assert anchors[keep].tolist() == expected


def test_preselected_anchor_must_also_have_a_full_response_block():
    model = training_model()
    with pytest.raises(ValueError, match="violates loss"):
        model._validate_preselected_anchors(
            torch.tensor([[0]]),
            torch.tensor([[True]]),
            seq_len=5,
            label_mask=torch.tensor([[1, 1, 1, 0, 1]]),
            document_ids=None,
            next_token_loss_mask=None,
        )


def test_long_response_covers_all_quartiles():
    model = training_model(block_size=7, num_anchors=32)
    mask = torch.ones((8, 4096))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        anchors, keep = model._sample_anchor_positions(4096, mask, mask.device)

    assert keep.all()
    assert (anchors.diff(dim=1) >= 7).all()
    for start in range(0, 4096, 1024):
        counts = ((anchors >= start) & (anchors < start + 1024)).sum(dim=1)
        assert ((counts >= 7) & (counts <= 9)).all()


def test_each_anchor_uses_its_own_prefix_and_layer_limit(monkeypatch):
    model = training_model(
        num_anchors=2,
        num_hidden_layers=2,
        use_sliding_window=True,
        sliding_window=512,
        layer_types=["sliding_attention", "full_attention"],
    )
    masks = []
    context_positions = []
    draft_forward = model.draft_model.forward

    def record_attention_mask(*args, **kwargs):
        masks.extend(kwargs["dense_attention_mask"])
        context_positions.append(kwargs["context_position_ids"][0])
        return draft_forward(*args, **kwargs)

    monkeypatch.setattr(model.draft_model, "forward", record_attention_mask)
    rows = 2310
    ids = torch.arange(rows).unsqueeze(0) % 31
    loss_mask = torch.zeros_like(ids, dtype=torch.float32)
    loss_mask[:, 2100:] = 1
    positions = [2100, 2300]
    loss, *_ = model(
        input_ids=ids,
        hidden_states_list=[torch.randn(1, rows, 8) for _ in range(2)],
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(32, 8),
        preselected_anchor_positions=torch.tensor([positions]),
        preselected_anchor_keep_mask=torch.ones((1, 2), dtype=torch.bool),
    )

    assert torch.isfinite(loss)
    assert len(masks) == 2
    context = context_positions[0]
    for mask, window in zip(masks, [512, 2048], strict=True):
        visible_context = mask.reshape(-1, mask.shape[-1])[:, : context.numel()]
        for block, anchor in enumerate(positions):
            query = visible_context[block * model.block_size]
            assert context[query].tolist() == list(range(anchor - window, anchor))
