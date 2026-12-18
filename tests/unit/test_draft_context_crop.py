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
from copy import deepcopy

import pytest
import torch

from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


def _training_model(algorithm, **overrides):
    config = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=64,
        num_context_layers=2,
        target_hidden_size=64,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=63,
        max_position_embeddings=32,
        use_sliding_window=True,
        sliding_window=12,
        layer_types=["sliding_attention"] * 2,
    )
    config.update(overrides)
    if algorithm == "dflash":
        return DFlashTrainingModel(
            DFlashDraftModel(DFlashConfig(**config)), block_size=4, num_anchors=3
        )
    return DSparkTrainingModel(
        DSparkDraftModel(DSparkConfig(**config, markov_rank=8)),
        block_size=4,
        num_anchors=3,
        l1_loss_alpha=0.5,
        ce_loss_alpha=0.5,
    )


def _devices_and_dtypes():
    cases = [("cpu", torch.float32)]
    if hasattr(torch, "npu") and torch.npu.is_available():
        cases.extend([("npu", torch.float32), ("npu", torch.bfloat16)])
    return cases


@pytest.mark.parametrize("algorithm", ["dflash", "dspark"])
@pytest.mark.parametrize("device,dtype", _devices_and_dtypes())
@pytest.mark.parametrize("layout", ["unpacked", "packed", "trailing_label"])
def test_context_crop_preserves_training_outputs_and_gradients(
    algorithm, device, dtype, layout, monkeypatch
):
    torch.manual_seed(42)
    model = _training_model(algorithm).to(device)
    reference = deepcopy(model)
    monkeypatch.setattr(reference, "_context_crop_start", lambda *args: 0)
    bsz, seq_len = 2, 96
    ids = torch.randint(0, 63, (bsz, seq_len), device=device)
    hidden = [
        torch.randn(bsz, seq_len, 64, device=device, dtype=dtype) for _ in range(2)
    ]
    target = torch.randn(bsz, seq_len, 64, device=device, dtype=dtype)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    mask[:, 45:78] = 1
    anchors = torch.tensor([[50, 0, 64], [45, 0, 0]], device=device)
    keep = torch.tensor([[True, False, True], [True, False, False]], device=device)
    kwargs = dict(
        input_ids=ids,
        hidden_states_list=hidden,
        loss_mask=mask,
        lm_head_weight=torch.randn(64, 64, device=device) / 8,
        target_last_hidden_states=target,
        preselected_anchor_positions=anchors,
        preselected_anchor_keep_mask=keep,
    )
    if layout == "packed":
        docs = torch.zeros_like(ids)
        docs[:, 32:80] = 1
        docs[:, 80:] = -1
        kwargs["document_ids"] = docs
    elif layout == "trailing_label":
        kwargs["label_ids"] = torch.cat([ids, ids[:, :1]], dim=1)
        kwargs["label_mask"] = torch.cat([mask, mask[:, :1]], dim=1)
        kwargs["target_last_hidden_states"] = torch.cat([target, target[:, :1]], dim=1)

    seen = {}

    def record_forward(module, args, inputs, output):
        seen["input"] = inputs
        seen["output"] = output.detach()

    handle = model.draft_model.register_forward_hook(record_forward, with_kwargs=True)

    def record_reference(module, args, output):
        seen["reference_output"] = output.detach()

    reference_handle = reference.draft_model.register_forward_hook(record_reference)
    try:
        with torch.autocast(
            device, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16
        ):
            expected = reference(**kwargs)
            actual = model(**kwargs)
        expected[0].backward()
        actual[0].backward()
    finally:
        handle.remove()
        reference_handle.remove()

    assert model._context_crop_start(anchors, keep, seq_len) == 33
    inputs = seen["input"]
    assert inputs["context_feature"].shape[1] == 63
    assert inputs["context_start"] == 33
    torch.testing.assert_close(
        inputs["context_position_ids"],
        torch.arange(33, seq_len, device=device).expand(bsz, -1),
    )
    expected_draft_positions = (
        anchors.unsqueeze(-1) + torch.arange(4, device=device)
    ).flatten(1)
    torch.testing.assert_close(inputs["draft_position_ids"], expected_draft_positions)
    for layer in model.draft_model.layers:
        assert (
            layer.self_attn.rotary_emb.max_seq_len_cached
            >= seq_len + anchors.shape[1] * 4
        )

    # Verify the complete set of visible keys, including dummy query rows,
    # for both dense SDPA masks and CUDA FlexAttention mask_mod predicates.
    from verl_speco.backends.dflash_trainer_backend import (
        _create_dflash_dense_attention_mask,
        _create_dflash_mask_mod,
    )

    full_mask = _create_dflash_dense_attention_mask(
        anchors,
        keep,
        seq_len,
        4,
        sliding_window=12,
        document_ids=kwargs.get("document_ids"),
    )
    assert not full_mask[..., :33].any()
    torch.testing.assert_close(inputs["dense_attention_mask"], full_mask[..., 33:])
    mask_anchors = torch.where(keep, anchors - 33, 0)
    cropped_docs = kwargs["document_ids"][:, 33:] if "document_ids" in kwargs else None
    mask_mod = _create_dflash_mask_mod(
        mask_anchors,
        keep,
        seq_len - 33,
        4,
        sliding_window=12,
        document_ids=cropped_docs,
    )
    q_idx = torch.arange(anchors.shape[1] * 4, device=device).view(1, -1, 1)
    kv_idx = torch.arange((seq_len - 33) + anchors.shape[1] * 4, device=device).view(
        1, 1, -1
    )
    b_idx = torch.arange(bsz, device=device).view(-1, 1, 1)
    flex_equivalent = mask_mod(b_idx, 0, q_idx, kv_idx).unsqueeze(1)
    torch.testing.assert_close(flex_equivalent, full_mask[..., 33:])

    output_tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-5
    active_queries = keep.unsqueeze(-1).expand(-1, -1, 4).flatten(1)
    torch.testing.assert_close(
        seen["output"][active_queries],
        seen["reference_output"][active_queries],
        rtol=output_tolerance,
        atol=output_tolerance,
    )
    torch.testing.assert_close(actual[4], expected[4], rtol=0, atol=0)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
    tolerance = 2e-3 if dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(actual[0], expected[0], rtol=tolerance, atol=tolerance)
    torch.testing.assert_close(actual[2], expected[2], rtol=tolerance, atol=tolerance)
    squared_diff = 0.0
    squared_ref = 0.0
    for (name, p), (ref_name, q) in zip(
        model.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == ref_name
        assert (p.grad is None) == (q.grad is None)
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            squared_diff += (p.grad.float() - q.grad.float()).square().sum().item()
            squared_ref += q.grad.float().square().sum().item()
    assert squared_ref > 0
    limit = 0.015 if dtype == torch.bfloat16 else 2e-4
    assert (squared_diff / squared_ref) ** 0.5 < limit


@pytest.mark.parametrize("algorithm", ["dflash", "dspark"])
def test_context_crop_guard_keeps_full_context(algorithm, monkeypatch):
    model = _training_model(algorithm)
    anchors = torch.tensor([[50, 0, 64], [45, 0, 0]])
    keep = torch.tensor([[True, False, True], [True, False, False]])
    assert model._context_crop_start(anchors, keep, 96) == 33
    assert model._context_crop_start(anchors, torch.zeros_like(keep), 96) == 0
    assert model._context_crop_start(torch.zeros_like(anchors), keep, 96) == 0
    assert model._context_crop_start(anchors, keep, 12) == 0
    with monkeypatch.context() as patch:
        patch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert model._context_crop_start(anchors, keep, 96) == 0
    with monkeypatch.context() as patch:
        patch.setattr(torch.jit, "is_tracing", lambda: True)
        assert model._context_crop_start(anchors, keep, 96) == 0
    model.draft_model.config.layer_types = ["sliding_attention", "full_attention"]
    assert model._context_crop_start(anchors, keep, 96) == 0
    model.draft_model.config.layer_types = ["sliding_attention"] * 2
    model.draft_model.config.sliding_window = 0
    assert model._context_crop_start(anchors, keep, 96) == 0
    model.draft_model.config.sliding_window = -4
    assert model._context_crop_start(anchors, keep, 96) == 0
    model.draft_model.config.sliding_window = 12
    model.draft_model.config.use_sliding_window = False
    assert model._context_crop_start(anchors, keep, 96) == 0


def test_context_crop_supports_dspark_response_window_and_tensor_input(monkeypatch):
    from verl_speco.backends.dspark_trainer_backend import (
        DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS,
    )

    torch.manual_seed(7)
    model = DSparkTrainingModel(
        DSparkDraftModel(
            DSparkConfig(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=32,
                vocab_size=64,
                num_context_layers=2,
                target_hidden_size=64,
                target_num_hidden_layers=4,
                target_layer_ids=[1, 3],
                mask_token_id=63,
                max_position_embeddings=256,
                use_sliding_window=False,
                sliding_window=None,
                layer_types=["full_attention"] * 2,
                markov_rank=8,
            )
        ),
        block_size=4,
        num_anchors=2,
        l1_loss_alpha=0.5,
        ce_loss_alpha=0.5,
        response_window_sampling=True,
    )
    reference = deepcopy(model)
    monkeypatch.setattr(reference, "_context_crop_start", lambda *args: 0)
    seq_len = DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS + 96
    anchors = torch.tensor([[seq_len - 16, seq_len - 8]])
    keep = torch.tensor([[True, True]])
    expected_start = (seq_len - 16) - DSPARK_RESPONSE_WINDOW_CONTEXT_TOKENS
    assert model._context_crop_start(anchors, keep, seq_len) == expected_start

    ids = torch.randint(0, 63, (1, seq_len))
    hidden = [torch.randn(1, seq_len, 64) for _ in range(2)]
    target = torch.randn(1, seq_len, 64)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    mask[:, -32:] = 1
    weight = torch.randn(64, 64) / 8
    expected = reference(
        input_ids=ids,
        hidden_states_list=hidden,
        loss_mask=mask,
        lm_head_weight=weight,
        target_last_hidden_states=target,
        preselected_anchor_positions=anchors,
        preselected_anchor_keep_mask=keep,
    )
    actual = model(
        input_ids=ids,
        hidden_states_list=hidden,
        loss_mask=mask,
        lm_head_weight=weight,
        target_last_hidden_states=target,
        preselected_anchor_positions=anchors,
        preselected_anchor_keep_mask=keep,
    )
    torch.testing.assert_close(actual[0], expected[0], rtol=2e-5, atol=2e-5)

    # Forward-compatible with pre-concatenated 3D tensor inputs (#215 / #233).
    concatenated = torch.cat(hidden, dim=-1)
    sliced = []
    monkeypatch.setattr(
        model.draft_model,
        "extract_context_feature",
        lambda tensor: sliced.append(tensor) or tensor[..., :64],
    )
    _, start = model._extract_context_feature_for_anchors(
        concatenated, anchors, keep, seq_len
    )
    assert start == expected_start
    assert len(sliced) == 1 and isinstance(sliced[0], torch.Tensor)
    assert sliced[0].shape == (1, seq_len - expected_start, 128)
    torch.testing.assert_close(sliced[0], concatenated[:, expected_start:])
