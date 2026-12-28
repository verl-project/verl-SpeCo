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
from __future__ import annotations

import importlib.util
import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl_speco.backends.dflash_trainer_backend import (
    _create_dflash_dense_attention_mask,
)
from verl_speco.models.dflash import (
    DFlashConfig,
    DFlashDraftModel,
    DFlashRMSNorm,
    build_dflash_split_attention_spec,
    build_dflash_split_attention_specs,
    dflash_split_attention,
    should_use_dflash_split_attention,
)
from verl_speco.models.dflash import modeling_dflash
from verl_speco.models.dflash import npu_attention as npu_attn_mod
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel
from verl_speco.models.domino import DominoConfig, DominoDraftModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel


def _reference_dense_attention(
    q: torch.Tensor,
    k_ctx: torch.Tensor,
    v_ctx: torch.Tensor,
    k_draft: torch.Tensor,
    v_draft: torch.Tensor,
    *,
    anchors: torch.Tensor,
    keep: torch.Tensor,
    block_size: int,
    sliding_window: int | None,
    document_ids: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    ctx_len = k_ctx.shape[1]
    groups = q.shape[2] // k_ctx.shape[2]
    dense_mask = _create_dflash_dense_attention_mask(
        anchors,
        keep,
        ctx_len,
        block_size,
        sliding_window=sliding_window,
        document_ids=document_ids,
    )
    q_bn = q.transpose(1, 2)
    k_bn = (
        torch.cat([k_ctx, k_draft], dim=1)
        .transpose(1, 2)
        .repeat_interleave(groups, dim=1)
    )
    v_bn = (
        torch.cat([v_ctx, v_draft], dim=1)
        .transpose(1, 2)
        .repeat_interleave(groups, dim=1)
    )
    out_bn = F.scaled_dot_product_attention(
        q_bn, k_bn, v_bn, attn_mask=dense_mask, scale=scale
    )
    return out_bn.transpose(1, 2).contiguous()


@pytest.mark.parametrize("enable_per_doc", [False, True])
@pytest.mark.parametrize("sliding_window", [None, 5, 0])
@pytest.mark.parametrize("nq,nkv", [(8, 2), (4, 4)])
def test_split_attention_matches_dense_sdpa_packed_b1(
    enable_per_doc: bool,
    sliding_window: int | None,
    nq: int,
    nkv: int,
) -> None:
    torch.manual_seed(17)
    bsz, ctx_len, num_blocks, block_size, head_dim = 1, 30, 8, 4, 16
    draft_len = num_blocks * block_size
    scale = 1.0 / math.sqrt(head_dim)

    # 3 packed docs with internal -1 hole and trailing padding, anchor at doc
    # start (0 context keys), valid mid-doc anchors, an internal dummy block
    # inside doc 1 (exercising all_have_ctx=False), and trailing dummy blocks.
    document_ids = torch.tensor(
        [
            [
                0,
                0,
                0,
                -1,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                1,
                -1,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                2,
                -1,
                -1,
                -1,
            ]
        ]
    )
    anchors = torch.tensor([[0, 4, 9, 0, 13, 19, 24, 0]])
    keep = torch.tensor([[True, True, True, False, True, True, True, False]])

    q_ref = torch.randn(bsz, draft_len, nq, head_dim, requires_grad=True)
    kc_ref = torch.randn(bsz, ctx_len, nkv, head_dim, requires_grad=True)
    vc_ref = torch.randn(bsz, ctx_len, nkv, head_dim, requires_grad=True)
    kd_ref = torch.randn(bsz, draft_len, nkv, head_dim, requires_grad=True)
    vd_ref = torch.randn(bsz, draft_len, nkv, head_dim, requires_grad=True)

    q_sp = q_ref.detach().clone().requires_grad_(True)
    kc_sp = kc_ref.detach().clone().requires_grad_(True)
    vc_sp = vc_ref.detach().clone().requires_grad_(True)
    kd_sp = kd_ref.detach().clone().requires_grad_(True)
    vd_sp = vd_ref.detach().clone().requires_grad_(True)

    out_ref = _reference_dense_attention(
        q_ref,
        kc_ref,
        vc_ref,
        kd_ref,
        vd_ref,
        anchors=anchors,
        keep=keep,
        block_size=block_size,
        sliding_window=sliding_window,
        document_ids=document_ids,
        scale=scale,
    )
    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=sliding_window,
        document_ids=document_ids,
        enable_per_doc_context=enable_per_doc,
    )
    if enable_per_doc and sliding_window == 0:
        assert spec.doc_slices == ()
    elif enable_per_doc:
        assert spec.doc_slices is not None and len(spec.doc_slices) == 3
        assert spec.doc_slices[0].all_have_ctx is True
        assert spec.doc_slices[1].all_have_ctx is False
        assert spec.doc_slices[2].all_have_ctx is True
        assert spec.ctx_atten_mask is None
    else:
        assert spec.doc_slices is None
        assert spec.ctx_atten_mask is not None

    out_sp = dflash_split_attention(
        q_sp,
        kc_sp,
        vc_sp,
        kd_sp,
        vd_sp,
        spec=spec,
        scale=scale,
    )

    grad_out = torch.randn_like(out_ref)
    (out_ref * grad_out).sum().backward()
    (out_sp * grad_out).sum().backward()

    torch.testing.assert_close(out_sp, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q_sp.grad, q_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kc_sp.grad, kc_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vc_sp.grad, vc_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kd_sp.grad, kd_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vd_sp.grad, vd_ref.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("block_size", [1, 4])
def test_split_attention_batched_and_all_dummy_and_zero_ctx(block_size: int) -> None:
    torch.manual_seed(23)
    bsz, ctx_len, num_blocks, nq, nkv, head_dim = 2, 16, 4, 4, 2, 8
    draft_len = num_blocks * block_size
    scale = 1.0 / math.sqrt(head_dim)

    # Batch row 0 has normal + dummy blocks; batch row 1 is ALL dummy blocks.
    anchors = torch.tensor([[0, 5, 11, 0], [0, 0, 0, 0]])
    keep = torch.tensor([[True, True, True, False], [False, False, False, False]])
    docs = torch.tensor([[0] * 8 + [1] * 8, [0] * 16])

    q_ref = torch.randn(bsz, draft_len, nq, head_dim, requires_grad=True)
    kc_ref = torch.randn(bsz, ctx_len, nkv, head_dim, requires_grad=True)
    vc_ref = torch.randn(bsz, ctx_len, nkv, head_dim, requires_grad=True)
    kd_ref = torch.randn(bsz, draft_len, nkv, head_dim, requires_grad=True)
    vd_ref = torch.randn(bsz, draft_len, nkv, head_dim, requires_grad=True)

    q_sp = q_ref.detach().clone().requires_grad_(True)
    kc_sp = kc_ref.detach().clone().requires_grad_(True)
    vc_sp = vc_ref.detach().clone().requires_grad_(True)
    kd_sp = kd_ref.detach().clone().requires_grad_(True)
    vd_sp = vd_ref.detach().clone().requires_grad_(True)

    out_ref = _reference_dense_attention(
        q_ref,
        kc_ref,
        vc_ref,
        kd_ref,
        vd_ref,
        anchors=anchors,
        keep=keep,
        block_size=block_size,
        sliding_window=4,
        document_ids=docs,
        scale=scale,
    )
    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=4,
        document_ids=docs,
        enable_per_doc_context=True,
    )
    assert spec.doc_slices is None  # B == 2 uses batched full-context path.
    out_sp = dflash_split_attention(
        q_sp, kc_sp, vc_sp, kd_sp, vd_sp, spec=spec, scale=scale
    )

    grad_out = torch.randn_like(out_ref)
    (out_ref * grad_out).sum().backward()
    (out_sp * grad_out).sum().backward()

    for got, exp in (
        (out_sp, out_ref),
        (q_sp.grad, q_ref.grad),
        (kc_sp.grad, kc_ref.grad),
        (vc_sp.grad, vc_ref.grad),
        (kd_sp.grad, kd_ref.grad),
        (vd_sp.grad, vd_ref.grad),
    ):
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, exp, rtol=1e-5, atol=1e-5)

    # Row 1 (all dummy) must contribute zero gradient to context KV.
    assert torch.count_nonzero(kc_sp.grad[1]) == 0
    assert torch.count_nonzero(vc_sp.grad[1]) == 0

    # Also test ctx_len == 0 cleanly (forward + backward).
    spec_zero = build_dflash_split_attention_spec(
        anchor_positions=torch.zeros(1, 2, dtype=torch.long),
        block_keep_mask=torch.tensor([[True, False]]),
        ctx_len=0,
        block_size=block_size,
    )
    qz = torch.randn(1, 2 * block_size, nq, head_dim, requires_grad=True)
    kcz = torch.empty(1, 0, nkv, head_dim, requires_grad=True)
    vcz = torch.empty(1, 0, nkv, head_dim, requires_grad=True)
    kdz = torch.randn(1, 2 * block_size, nkv, head_dim, requires_grad=True)
    vdz = torch.randn(1, 2 * block_size, nkv, head_dim, requires_grad=True)
    oz = dflash_split_attention(qz, kcz, vcz, kdz, vdz, spec=spec_zero, scale=scale)
    oz.sum().backward()
    assert torch.isfinite(oz).all()
    assert torch.isfinite(qz.grad).all()
    assert kcz.grad.shape == kcz.shape


def test_per_doc_planner_falls_back_on_interleaved_unsorted_single_or_many_docs() -> (
    None
):
    # 1. Single doc -> None (single launch).
    spec_single = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[2, 6]]),
        block_keep_mask=torch.tensor([[True, True]]),
        ctx_len=10,
        block_size=2,
        document_ids=torch.zeros(1, 10, dtype=torch.long),
        enable_per_doc_context=True,
    )
    assert spec_single.doc_slices is None

    # 2. Interleaved document ids -> None (fallback, still exact).
    docs_interleaved = torch.tensor([[0, 1, 0, 1, 0, 1, 0, 1]])
    anchors_interleaved = torch.tensor([[2, 5, 6, 7]])
    keep_interleaved = torch.tensor([[True, True, True, True]])
    spec_interleaved = build_dflash_split_attention_spec(
        anchor_positions=anchors_interleaved,
        block_keep_mask=keep_interleaved,
        ctx_len=8,
        block_size=2,
        document_ids=docs_interleaved,
        enable_per_doc_context=True,
    )
    assert spec_interleaved.doc_slices is None

    # 3. Unsorted anchors across docs -> None (fallback, still exact).
    docs_contig = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    anchors_unsorted = torch.tensor([[2, 6, 3, 7]])
    keep_unsorted = torch.tensor([[True, True, True, True]])
    spec_unsorted = build_dflash_split_attention_spec(
        anchor_positions=anchors_unsorted,
        block_keep_mask=keep_unsorted,
        ctx_len=8,
        block_size=2,
        document_ids=docs_contig,
        enable_per_doc_context=True,
    )
    assert spec_unsorted.doc_slices is None

    # Verify unsorted fallback matches dense SDPA exactly.
    q = torch.randn(1, 8, 4, 8, requires_grad=True)
    kc = torch.randn(1, 8, 2, 8, requires_grad=True)
    vc = torch.randn(1, 8, 2, 8, requires_grad=True)
    kd = torch.randn(1, 8, 2, 8, requires_grad=True)
    vd = torch.randn(1, 8, 2, 8, requires_grad=True)
    out_ref = _reference_dense_attention(
        q,
        kc,
        vc,
        kd,
        vd,
        anchors=anchors_unsorted,
        keep=keep_unsorted,
        block_size=2,
        sliding_window=None,
        document_ids=docs_contig,
        scale=1.0 / math.sqrt(8),
    )
    out_sp = dflash_split_attention(
        q, kc, vc, kd, vd, spec=spec_unsorted, scale=1.0 / math.sqrt(8)
    )
    torch.testing.assert_close(out_sp, out_ref, rtol=1e-5, atol=1e-5)

    # 4. >16 tiny docs -> falls back to single launch to avoid launch overhead.
    num_tiny_docs = 20
    docs_many = torch.arange(num_tiny_docs).repeat_interleave(2).unsqueeze(0)
    anchors_many = (torch.arange(num_tiny_docs) * 2 + 1).unsqueeze(0)
    keep_many = torch.ones(1, num_tiny_docs, dtype=torch.bool)
    spec_many = build_dflash_split_attention_spec(
        anchor_positions=anchors_many,
        block_keep_mask=keep_many,
        ctx_len=num_tiny_docs * 2,
        block_size=2,
        document_ids=docs_many,
        enable_per_doc_context=True,
    )
    assert spec_many.doc_slices is None


@pytest.mark.parametrize("model_kind", ["dflash", "dspark", "dflash2"])
@pytest.mark.parametrize("windows", [[None, None], [4, None]])
@pytest.mark.parametrize("enable_per_doc", [False, True])
def test_full_draft_model_split_matches_dense_output_and_grads(
    model_kind: str,
    windows: list[int | None],
    enable_per_doc: bool,
) -> None:
    torch.manual_seed(101)
    common = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        sliding_window=4,
        use_sliding_window=any(w is not None for w in windows),
        layer_types=["sliding_attention" if w else "full_attention" for w in windows],
    )
    if model_kind == "dflash":
        model_ref = DFlashDraftModel(DFlashConfig(**common))
    elif model_kind == "dspark":
        model_ref = DSparkDraftModel(
            DSparkConfig(**common, markov_rank=4, markov_head_type="vanilla")
        )
    else:
        model_ref = DFlash2DraftModel(
            DFlash2Config(**common, block_size=4, conv_kernel_size=2, conv_group_size=4)
        )
    model_sp = deepcopy(model_ref)

    # Checkpoint & vLLM weight-sync contract: k_proj / v_proj stay separate modules.
    state_keys = set(model_sp.state_dict().keys())
    assert "layers.0.self_attn.k_proj.weight" in state_keys
    assert "layers.0.self_attn.v_proj.weight" in state_keys

    ctx_len, block_size = 20, 4
    docs = torch.tensor([[0] * 10 + [1] * 10])
    anchors = torch.tensor([[0, 5, 10, 16, 0]])
    keep = torch.tensor([[True, True, True, True, False]])
    draft_len = anchors.shape[1] * block_size

    ctx_pos = torch.arange(ctx_len).unsqueeze(0)
    draft_pos = (anchors.unsqueeze(-1) + torch.arange(block_size).view(1, 1, -1)).view(
        1, draft_len
    )
    hiddens_ref = [torch.randn(1, ctx_len, 16, requires_grad=True) for _ in range(2)]
    hiddens_sp = [h.detach().clone().requires_grad_(True) for h in hiddens_ref]
    noise_ref = torch.randn(1, draft_len, 16, requires_grad=True)
    noise_sp = noise_ref.detach().clone().requires_grad_(True)

    dense_masks = [
        _create_dflash_dense_attention_mask(
            anchors, keep, ctx_len, block_size, sliding_window=w, document_ids=docs
        )
        for w in windows
    ]
    split_specs = build_dflash_split_attention_specs(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        windows=windows,
        document_ids=docs,
        enable_per_doc_context=enable_per_doc,
    )

    out_ref = model_ref(
        draft_input_ids=None,
        context_feature=model_ref.extract_context_feature(hiddens_ref),
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
        dense_attention_mask=dense_masks,
        noise_embedding=noise_ref,
    )
    out_sp = model_sp(
        draft_input_ids=None,
        context_feature=model_sp.extract_context_feature(hiddens_sp),
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
        split_attention_spec=split_specs,
        noise_embedding=noise_sp,
    )

    torch.testing.assert_close(out_sp, out_ref, rtol=2e-5, atol=2e-5)

    loss_w = torch.randn_like(out_ref)
    (out_ref * loss_w).sum().backward()
    (out_sp * loss_w).sum().backward()

    torch.testing.assert_close(noise_sp.grad, noise_ref.grad, rtol=2e-5, atol=2e-5)
    for h_sp, h_ref in zip(hiddens_sp, hiddens_ref, strict=True):
        torch.testing.assert_close(h_sp.grad, h_ref.grad, rtol=2e-5, atol=2e-5)
    for (name, p_ref), (_, p_sp) in zip(
        model_ref.named_parameters(), model_sp.named_parameters(), strict=True
    ):
        assert (p_ref.grad is None) == (p_sp.grad is None), name
        if p_ref.grad is not None:
            torch.testing.assert_close(p_sp.grad, p_ref.grad, rtol=2e-5, atol=2e-5)


def test_split_attention_and_conflicting_masks_rejected() -> None:
    cfg = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=1,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
    )
    model = DFlashDraftModel(cfg)
    anchors = torch.tensor([[2]])
    keep = torch.tensor([[True]])
    dense_mask = _create_dflash_dense_attention_mask(anchors, keep, 8, 2)
    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors, block_keep_mask=keep, ctx_len=8, block_size=2
    )
    with pytest.raises(ValueError, match="conflicting attention mask"):
        model(
            draft_input_ids=torch.zeros(1, 2, dtype=torch.long),
            context_feature=torch.randn(1, 8, 16),
            draft_position_ids=torch.tensor([[2, 3]]),
            context_position_ids=torch.arange(8).unsqueeze(0),
            dense_attention_mask=dense_mask,
            split_attention_spec=spec,
        )


@pytest.mark.parametrize(
    "device_type,input_dtype,weight_dtype,autocast_dtype",
    [
        (device, ac, torch.float32, ac)
        for device in ("cpu", "cuda")
        for ac in (torch.bfloat16, torch.float16)
    ]
    + [
        ("npu", input_dtype, torch.float32, ac)
        for input_dtype in (torch.bfloat16, torch.float16, torch.float32)
        for ac in (torch.bfloat16, torch.float16)
    ]
    + [
        (device, torch.float32, weight, torch.bfloat16)
        for device in ("cpu", "cuda", "npu")
        for weight in (torch.float16, torch.bfloat16)
    ]
    + [
        ("npu", torch.float64, torch.float32, torch.bfloat16),
        ("npu", torch.float32, torch.bfloat16, torch.float16),
    ],
)
def test_extract_context_feature_avoids_fp32_upcast_under_autocast(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    input_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    autocast_dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    cfg = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
    )
    model = DFlashDraftModel(cfg)
    model.fc.to(weight_dtype)
    hiddens = [torch.randn(1, 8, 16, dtype=input_dtype) for _ in range(2)]
    hiddens[0][0, 0, 0] = 1.00395
    for hidden in hiddens:
        hidden.requires_grad_()

    if device_type != "cpu":
        resolve = modeling_dflash._resolve_linear_input_dtype
        device = SimpleNamespace(type=device_type)
        monkeypatch.setattr(
            modeling_dflash,
            "_resolve_linear_input_dtype",
            lambda _, weight_dtype, input_dtype=None: resolve(
                device, weight_dtype, input_dtype
            ),
        )
        monkeypatch.setattr(
            torch, "is_autocast_enabled", lambda kind: kind == device_type
        )
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: autocast_dtype)
        # CPU autocast rejects cat of FP16 inputs under BF16 (and vice versa).
        # Emulate accelerator autocast on the linear operation alone.
        monkeypatch.setattr(
            model.fc,
            "forward",
            torch.autocast("cpu", dtype=autocast_dtype)(model.fc.forward),
        )

    seen: list[torch.Tensor] = []
    with torch.autocast("cpu", dtype=autocast_dtype, enabled=device_type == "cpu"):
        with model.fc.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
            actual = model.extract_context_feature(hiddens)
        eager_input = torch.cat(hiddens, dim=-1).to(weight_dtype)
        expected = model.hidden_norm(model.fc(eager_input))

    skip_fp32 = (
        device_type == "npu"
        and weight_dtype == torch.float32
        and input_dtype != torch.float64
    )
    expected_input = eager_input.to(autocast_dtype) if skip_fp32 else eager_input
    torch.testing.assert_close(seen[0], expected_input, rtol=0, atol=0)
    if weight_dtype == torch.float16:
        assert seen[0][0, 0, 0].bfloat16().item() == 1.0
        assert hiddens[0][0, 0, 0].bfloat16().item() == 1.0078125

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = [*hiddens, model.fc.weight, model.hidden_norm.weight]
    grad = torch.randn_like(expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, inputs, grad),
        rtol=0,
        atol=0,
    )


def test_linear_and_split_attention_dtype_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    npu = SimpleNamespace(type="npu")
    resolve = modeling_dflash._resolve_linear_input_dtype
    split = modeling_dflash._resolve_split_attention_dtype
    cpu = torch.device("cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert split(cpu, torch.float32) == torch.bfloat16
        assert split(cpu, torch.float16) == torch.float16
    assert split(cpu, torch.float32) == torch.float32

    def unsupported_device(kind: str) -> bool:
        raise RuntimeError(f"Unsupported device type: {kind}")

    monkeypatch.setattr(torch, "is_autocast_enabled", unsupported_device)
    assert resolve(npu, torch.float32) == torch.float32
    assert split(npu, torch.float32) == torch.float32

    monkeypatch.setattr(torch, "is_autocast_enabled", lambda kind: False)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: torch.bfloat16)
    assert resolve(npu, torch.float32) == torch.float32
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda kind: kind == "npu")
    assert resolve(npu, torch.float32) == torch.bfloat16
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda kind: torch.float64)
    assert resolve(npu, torch.float32) == torch.float32
    assert split(npu, torch.float32) == torch.float32


def test_bf16_split_attention_handles_fp32_grad_output() -> None:
    torch.manual_seed(7)
    bsz, ctx_len, num_blocks, block_size, nq, nkv, head_dim = 1, 12, 3, 4, 4, 2, 16
    draft_len = num_blocks * block_size
    anchors = torch.tensor([[0, 4, 8]])
    keep = torch.tensor([[True, True, False]])
    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
    )
    q = torch.randn(
        bsz, draft_len, nq, head_dim, dtype=torch.bfloat16, requires_grad=True
    )
    kc = torch.randn(
        bsz, ctx_len, nkv, head_dim, dtype=torch.bfloat16, requires_grad=True
    )
    vc = torch.randn(
        bsz, ctx_len, nkv, head_dim, dtype=torch.bfloat16, requires_grad=True
    )
    kd = torch.randn(
        bsz, draft_len, nkv, head_dim, dtype=torch.bfloat16, requires_grad=True
    )
    vd = torch.randn(
        bsz, draft_len, nkv, head_dim, dtype=torch.bfloat16, requires_grad=True
    )

    out = dflash_split_attention(
        q, kc, vc, kd, vd, spec=spec, scale=1.0 / math.sqrt(head_dim)
    )
    assert out.dtype == torch.bfloat16
    # Deliberately pass FP32 upstream grad to verify backward casts safely.
    out.backward(torch.randn(out.shape, dtype=torch.float32))
    for g in (q.grad, kc.grad, vc.grad, kd.grad, vd.grad):
        assert g.dtype == torch.bfloat16
        assert torch.isfinite(g).all()


@pytest.mark.parametrize("grad_tuple_len", [4, 5])
def test_mocked_torch_npu_fusion_attention_contract(
    monkeypatch, grad_tuple_len: int
) -> None:
    """Verify exact CANN 8.5/9.0 kwargs & return unpacking for npu_fusion_attention[_grad]."""
    fwd_calls: list[dict] = []
    bwd_calls: list[dict] = []

    def fake_fa_fwd(q, k, v, head_num, input_layout, **kwargs):
        assert input_layout == "BSND"
        assert kwargs["sparse_mode"] == 1
        assert kwargs["inner_precise"] == 0
        assert kwargs["keep_prob"] == 1.0
        assert kwargs["pre_tockens"] == 2147483647
        assert kwargs["next_tockens"] == 2147483647
        assert "sink" not in kwargs
        assert "softmax_layout" not in kwargs
        atten_mask = kwargs["atten_mask"]
        assert atten_mask.dtype == torch.bool
        # No all-True row allowed when inner_precise=0.
        assert not bool(atten_mask.all(dim=-1).any())
        fwd_calls.append({"head_num": head_num, "layout": input_layout, **kwargs})
        out, m, s = npu_attn_mod._context_attention_forward(
            q, k, v, atten_mask, kwargs["scale"], "eager_ref"
        )
        m8 = m.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        s8 = s.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        return (out, m8, s8, torch.empty(0), 0, 0, 0)

    def fake_fa_grad(q, k, v, dy, head_num, input_layout, **kwargs):
        assert input_layout == "BSND"
        assert "scale_value" in kwargs and "scale" not in kwargs
        assert kwargs["sparse_mode"] == 1
        assert kwargs["inner_precise"] == 0
        assert kwargs["keep_prob"] == 1.0
        assert kwargs["softmax_max"].shape[-1] == 8
        assert kwargs["softmax_sum"].shape[-1] == 8
        assert kwargs["softmax_max"].dtype == torch.float32
        assert kwargs["softmax_sum"].dtype == torch.float32
        assert kwargs["attention_in"].shape == q.shape
        assert "sink" not in kwargs
        assert "softmax_layout" not in kwargs
        bwd_calls.append({"head_num": head_num, "layout": input_layout, **kwargs})
        dq, dk, dv = npu_attn_mod._context_attention_backward(
            q,
            k,
            v,
            dy,
            kwargs["attention_in"],
            kwargs["atten_mask"],
            kwargs["softmax_max"][..., 0],
            kwargs["softmax_sum"][..., 0],
            kwargs["scale_value"],
            "eager_ref",
        )
        extras = (torch.empty(0),) * (grad_tuple_len - 3)
        return (dq, dk, dv, *extras)

    fake_torch_npu = SimpleNamespace(
        npu_fusion_attention=fake_fa_fwd,
        npu_fusion_attention_grad=fake_fa_grad,
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)

    torch.manual_seed(9)
    bsz, ctx_len, num_blocks, block_size, nq, nkv, head_dim = 1, 16, 4, 4, 8, 2, 16
    draft_len = num_blocks * block_size
    scale = 1.0 / math.sqrt(head_dim)
    docs = torch.tensor([[0] * 8 + [1] * 8])
    anchors = torch.tensor([[0, 5, 12, 0]])
    keep = torch.tensor([[True, True, True, False]])

    q = torch.randn(bsz, draft_len, nq, head_dim, requires_grad=True)
    kc = torch.randn(bsz, ctx_len, nkv, head_dim, requires_grad=True)
    vc = torch.randn(bsz, ctx_len, nkv, head_dim, requires_grad=True)
    kd = torch.randn(bsz, draft_len, nkv, head_dim, requires_grad=True)
    vd = torch.randn(bsz, draft_len, nkv, head_dim, requires_grad=True)

    q_ref = q.detach().clone().requires_grad_(True)
    kc_ref = kc.detach().clone().requires_grad_(True)
    vc_ref = vc.detach().clone().requires_grad_(True)
    kd_ref = kd.detach().clone().requires_grad_(True)
    vd_ref = vd.detach().clone().requires_grad_(True)

    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        document_ids=docs,
        enable_per_doc_context=True,
    )
    out_npu = dflash_split_attention(
        q,
        kc,
        vc,
        kd,
        vd,
        spec=spec,
        scale=scale,
        context_backend="npu",
    )
    out_ref = _reference_dense_attention(
        q_ref,
        kc_ref,
        vc_ref,
        kd_ref,
        vd_ref,
        anchors=anchors,
        keep=keep,
        block_size=block_size,
        sliding_window=None,
        document_ids=docs,
        scale=scale,
    )

    grad_out = torch.randn_like(out_ref)
    (out_npu * grad_out).sum().backward()
    (out_ref * grad_out).sum().backward()

    assert len(fwd_calls) == 2  # 2 active docs with has_ctx=True
    assert len(bwd_calls) == 2
    torch.testing.assert_close(out_npu, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kc.grad, kc_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vc.grad, vc_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(kd.grad, kd_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(vd.grad, vd_ref.grad, rtol=1e-5, atol=1e-5)


def test_should_use_dflash_split_attention_gating(monkeypatch) -> None:
    fake_torch_npu = SimpleNamespace(
        npu_fusion_attention=lambda *a, **k: None,
        npu_fusion_attention_grad=lambda *a, **k: None,
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)
    monkeypatch.delenv("VERL_SPECO_DFLASH_NPU_ATTENTION", raising=False)

    cfg = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=1,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
    )
    dflash = DFlashDraftModel(cfg)
    dspark = DSparkDraftModel(
        DSparkConfig(
            **{
                k: getattr(cfg, k)
                for k in (
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "vocab_size",
                    "num_target_layers",
                    "num_context_layers",
                    "target_hidden_size",
                    "target_num_hidden_layers",
                    "target_layer_ids",
                )
            },
            markov_rank=4,
            markov_head_type="vanilla",
        )
    )
    domino = DominoDraftModel(
        DominoConfig(
            **{
                k: getattr(cfg, k)
                for k in (
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "vocab_size",
                    "num_target_layers",
                    "num_context_layers",
                    "target_hidden_size",
                    "target_num_hidden_layers",
                    "target_layer_ids",
                )
            },
        )
    )
    dflash2 = DFlash2DraftModel(
        DFlash2Config(
            **{
                k: getattr(cfg, k)
                for k in (
                    "hidden_size",
                    "intermediate_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "vocab_size",
                    "num_target_layers",
                    "num_context_layers",
                    "target_hidden_size",
                    "target_num_hidden_layers",
                    "target_layer_ids",
                )
            },
            block_size=4,
            conv_kernel_size=2,
            conv_group_size=4,
        )
    )

    class _DenseOnlySubclass(DFlashDraftModel):
        """Subclass that inherits _supports_dflash_split_attention=True but drops the kwarg."""

        def forward(
            self,
            draft_input_ids,
            context_feature,
            draft_position_ids,
            context_position_ids,
            block_mask=None,
            dense_attention_mask=None,
            noise_embedding=None,
        ):
            return super().forward(
                draft_input_ids,
                context_feature,
                draft_position_ids,
                context_position_ids,
                block_mask=block_mask,
                dense_attention_mask=dense_attention_mask,
                noise_embedding=noise_embedding,
            )

    dense_only_sub = _DenseOnlySubclass(cfg)
    ddp_wrapped = SimpleNamespace(module=dflash)
    compiled_wrapped = SimpleNamespace(_orig_mod=dflash)

    npu_dev = SimpleNamespace(type="npu")
    cpu_dev = torch.device("cpu")

    assert should_use_dflash_split_attention(dflash, npu_dev) is True
    assert should_use_dflash_split_attention(dspark, npu_dev) is True
    assert should_use_dflash_split_attention(domino, npu_dev) is True
    assert should_use_dflash_split_attention(dflash2, npu_dev) is True
    assert should_use_dflash_split_attention(ddp_wrapped, npu_dev) is True
    assert should_use_dflash_split_attention(compiled_wrapped, npu_dev) is True
    assert should_use_dflash_split_attention(dense_only_sub, npu_dev) is False
    assert should_use_dflash_split_attention(dflash, cpu_dev) is False

    monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_ATTENTION", "0")
    assert should_use_dflash_split_attention(dflash, npu_dev) is False


def test_should_use_dflash_split_attention_rejects_real_dsv4(monkeypatch) -> None:
    dsv4_models = pytest.importorskip("verl_speco.models.dsv4_dspark")
    fake_torch_npu = SimpleNamespace(
        npu_fusion_attention=lambda *a, **k: None,
        npu_fusion_attention_grad=lambda *a, **k: None,
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)
    monkeypatch.delenv("VERL_SPECO_DFLASH_NPU_ATTENTION", raising=False)

    dsv4_cfg = dsv4_models.DSV4DSparkConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[5, 6],
        mask_token_id=127,
        block_size=4,
        num_anchors=2,
        markov_rank=8,
        markov_head_type="vanilla",
        dsv4_num_heads=4,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=2,
        dsv4_window_size=128,
        dsv4_rope_theta=10000.0,
        dsv4_rope_factor=16.0,
        dsv4_original_seq_len=65536,
        dsv4_beta_fast=32.0,
        dsv4_beta_slow=1.0,
        dsv4_n_routed_experts=4,
        dsv4_n_shared_experts=1,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_score_func="sqrtsoftplus",
        dsv4_route_scale=1.5,
        dsv4_swiglu_limit=10.0,
        dsv4_hc_mult=2,
        dsv4_hc_sinkhorn_iters=20,
        dsv4_hc_eps=1e-6,
    )
    dsv4 = dsv4_models.DSV4DSparkDraftModel(dsv4_cfg)
    npu_dev = SimpleNamespace(type="npu")

    assert dsv4._supports_dflash_split_attention is False
    assert should_use_dflash_split_attention(dsv4, npu_dev) is False
    assert (
        should_use_dflash_split_attention(SimpleNamespace(module=dsv4), npu_dev)
        is False
    )


def test_block_local_backward_fp16_large_grad_and_bf16_k1_zero_grad() -> None:
    """Regression: block-local dp_blk & delta_global must accumulate in FP32."""
    spec = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=0,
        block_size=1,
        sliding_window=None,
    )
    scale = 1.0 / math.sqrt(128)

    # 1) FP16 K=1 with large upstream gradient (e.g. GradScaler): output == V,
    #    so exact dQ = dK = 0 and dV = grad_out without FP16 overflow to inf.
    k_ctx_fp16 = torch.empty(1, 0, 2, 128, dtype=torch.float16)
    v_ctx_fp16 = torch.empty(1, 0, 2, 128, dtype=torch.float16)
    for v_fill in (1.0, 128.0):
        q = torch.ones(1, 1, 2, 128, dtype=torch.float16, requires_grad=True)
        kd = torch.ones(1, 1, 2, 128, dtype=torch.float16, requires_grad=True)
        vd = torch.full((1, 1, 2, 128), v_fill, dtype=torch.float16, requires_grad=True)
        out = dflash_split_attention(
            q, k_ctx_fp16, v_ctx_fp16, kd, vd, spec=spec, scale=scale
        )
        grad_out = torch.full_like(out, 1024.0)
        out.backward(grad_out)

        assert torch.isfinite(q.grad).all()
        assert torch.isfinite(kd.grad).all()
        assert torch.isfinite(vd.grad).all()
        assert torch.equal(q.grad, torch.zeros_like(q.grad))
        assert torch.equal(kd.grad, torch.zeros_like(kd.grad))
        torch.testing.assert_close(vd.grad, grad_out, rtol=0.0, atol=0.0)

    # 2) BF16 random K=1 with GQA: dp_blk and delta_global both accumulate in FP32,
    #    eliminating BF16 truncation drift that produced ~O(1e-2) spurious dQ/dK.
    torch.manual_seed(0)
    q_bf = torch.randn(1, 1, 8, 128, dtype=torch.bfloat16, requires_grad=True)
    kd_bf = torch.randn(1, 1, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    vd_bf = torch.randn(1, 1, 2, 128, dtype=torch.bfloat16, requires_grad=True)
    k_ctx_bf = torch.empty(1, 0, 2, 128, dtype=torch.bfloat16)
    v_ctx_bf = torch.empty(1, 0, 2, 128, dtype=torch.bfloat16)
    out_bf = dflash_split_attention(
        q_bf, k_ctx_bf, v_ctx_bf, kd_bf, vd_bf, spec=spec, scale=scale
    )
    out_bf.backward(torch.randn_like(out_bf))
    assert torch.isfinite(q_bf.grad).all()
    assert torch.isfinite(kd_bf.grad).all()
    assert q_bf.grad.abs().max().item() < 1e-5
    assert kd_bf.grad.abs().max().item() < 1e-5

    # 3) FP16 K=4 with GradScaler-sized upstream gradient stays finite and accurate.
    spec_k4 = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=0,
        block_size=4,
        sliding_window=None,
    )
    torch.manual_seed(1)
    q_k4 = torch.randn(1, 4, 4, 128, dtype=torch.float16, requires_grad=True)
    kd_k4 = torch.randn(1, 4, 2, 128, dtype=torch.float16, requires_grad=True)
    vd_k4 = torch.randn(1, 4, 2, 128, dtype=torch.float16, requires_grad=True)
    grad_k4 = torch.randn(1, 4, 4, 128, dtype=torch.float16) * 1024.0
    out_k4 = dflash_split_attention(
        q_k4, k_ctx_fp16, v_ctx_fp16, kd_k4, vd_k4, spec=spec_k4, scale=scale
    )
    out_k4.backward(grad_k4)

    q_ref = q_k4.detach().float().requires_grad_(True)
    kd_ref = kd_k4.detach().float().requires_grad_(True)
    vd_ref = vd_k4.detach().float().requires_grad_(True)
    out_ref = dflash_split_attention(
        q_ref,
        k_ctx_fp16.float(),
        v_ctx_fp16.float(),
        kd_ref,
        vd_ref,
        spec=spec_k4,
        scale=scale,
    )
    out_ref.backward(grad_k4.float())
    assert torch.isfinite(q_k4.grad).all()
    assert torch.isfinite(kd_k4.grad).all()
    assert torch.isfinite(vd_k4.grad).all()
    torch.testing.assert_close(q_k4.grad.float(), q_ref.grad, rtol=2e-2, atol=2.0)
    torch.testing.assert_close(kd_k4.grad.float(), kd_ref.grad, rtol=2e-2, atol=2.0)
    torch.testing.assert_close(vd_k4.grad.float(), vd_ref.grad, rtol=2e-2, atol=2.0)


def test_block_local_backward_fp16_k2_intermediate_overflow_matches_sdpa_math() -> None:
    """Regression: FP16 intermediate |ds_blk| > 65504 must not overflow before Q/K bmm."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    spec = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=0,
        block_size=2,
        sliding_window=None,
    )
    scale = 1.0 / math.sqrt(128)

    for dtype in (torch.float16, torch.bfloat16):
        k_ctx = torch.empty(1, 0, 2, 128, dtype=dtype)
        v_ctx = torch.empty(1, 0, 2, 128, dtype=dtype)
        q = torch.full((1, 2, 2, 128), 0.125, dtype=dtype, requires_grad=True)
        kd = torch.full((1, 2, 2, 128), 0.125, dtype=dtype, requires_grad=True)
        vd = torch.ones((1, 2, 2, 128), dtype=dtype)
        vd[:, 1] = -1.0
        vd.requires_grad_(True)
        grad_out = torch.full((1, 2, 2, 128), 16384.0, dtype=dtype)

        out = dflash_split_attention(q, k_ctx, v_ctx, kd, vd, spec=spec, scale=scale)
        out.backward(grad_out)

        q_ref = q.detach().clone().requires_grad_(True)
        kd_ref = kd.detach().clone().requires_grad_(True)
        vd_ref = vd.detach().clone().requires_grad_(True)
        with sdpa_kernel(SDPBackend.MATH):
            out_ref = F.scaled_dot_product_attention(
                q_ref.transpose(1, 2),
                kd_ref.transpose(1, 2),
                vd_ref.transpose(1, 2),
                scale=scale,
            ).transpose(1, 2)
            out_ref.backward(grad_out)

        assert torch.isfinite(out).all()
        assert torch.isfinite(q.grad).all()
        assert torch.isfinite(kd.grad).all()
        assert torch.isfinite(vd.grad).all()
        torch.testing.assert_close(out, out_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(q.grad, q_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kd.grad, kd_ref.grad, rtol=1e-2, atol=32.0)
        torch.testing.assert_close(vd.grad, vd_ref.grad, rtol=0.0, atol=0.0)


def test_block_local_backward_inside_fp16_autocast_preserves_fp32_guard() -> None:
    """Regression: active FP16 autocast during backward must not downcast FP32 bmms."""
    scale = 1.0 / math.sqrt(128)
    k_ctx = torch.empty(1, 0, 2, 128, dtype=torch.float16)
    v_ctx = torch.empty(1, 0, 2, 128, dtype=torch.float16)

    # Case 1: K=1, grad_out=1024 inside FP16 autocast.
    spec1 = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=0,
        block_size=1,
        sliding_window=None,
    )
    q1 = torch.ones(1, 1, 2, 128, dtype=torch.float16, requires_grad=True)
    kd1 = torch.ones(1, 1, 2, 128, dtype=torch.float16, requires_grad=True)
    vd1 = torch.ones(1, 1, 2, 128, dtype=torch.float16, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        out1 = dflash_split_attention(
            q1, k_ctx, v_ctx, kd1, vd1, spec=spec1, scale=scale
        )
        out1.backward(torch.full_like(out1, 1024.0))
    assert torch.isfinite(q1.grad).all()
    assert torch.isfinite(kd1.grad).all()
    assert torch.equal(q1.grad, torch.zeros_like(q1.grad))
    assert torch.equal(kd1.grad, torch.zeros_like(kd1.grad))

    # Case 2: K=2, Q=K=0.125, V=[+1, -1], grad_out=16384 inside FP16 autocast.
    spec2 = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=0,
        block_size=2,
        sliding_window=None,
    )
    q2 = torch.full((1, 2, 2, 128), 0.125, dtype=torch.float16, requires_grad=True)
    kd2 = torch.full((1, 2, 2, 128), 0.125, dtype=torch.float16, requires_grad=True)
    vd2 = torch.ones((1, 2, 2, 128), dtype=torch.float16)
    vd2[:, 1] = -1.0
    vd2.requires_grad_(True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        out2 = dflash_split_attention(
            q2, k_ctx, v_ctx, kd2, vd2, spec=spec2, scale=scale
        )
        out2.backward(torch.full_like(out2, 16384.0))
    assert torch.isfinite(q2.grad).all()
    assert torch.isfinite(kd2.grad).all()
    assert torch.equal(q2.grad, torch.zeros_like(q2.grad))
    expected_dk = torch.full((1, 2, 2, 128), 23168.0, dtype=torch.float16)
    expected_dk[:, 1] = -23168.0
    torch.testing.assert_close(kd2.grad, expected_dk, rtol=1e-2, atol=32.0)


def test_fp16_split_backward_merges_cancelling_dq_in_fp32(monkeypatch) -> None:
    """Regression: FP16 context + draft dQ must merge in FP32 before casting to FP16."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    ctx_len = 18
    block_size = 8
    docs = torch.tensor([[0] * 9 + [1] * 9], dtype=torch.long)
    anchors = torch.tensor([[8, 17]], dtype=torch.long)
    keep = torch.tensor([[True, True]], dtype=torch.bool)
    scale = 1.0 / math.sqrt(128)
    grad_out = torch.full((1, 16, 1, 128), 16384.0, dtype=torch.float16)

    # Independent dense MATH SDPA reference.
    dense_mask = _create_dflash_dense_attention_mask(
        anchors, keep, ctx_len, block_size, sliding_window=None, document_ids=docs
    )
    q_ref = torch.full((1, 16, 1, 128), 0.125, dtype=torch.float16, requires_grad=True)
    kc_ref = torch.ones((1, ctx_len, 1, 128), dtype=torch.float16, requires_grad=True)
    vc_ref = torch.ones((1, ctx_len, 1, 128), dtype=torch.float16, requires_grad=True)
    kd_ref = torch.ones((1, 16, 1, 128), dtype=torch.float16, requires_grad=True)
    vd_ref = torch.full((1, 16, 1, 128), -1.0, dtype=torch.float16, requires_grad=True)
    with sdpa_kernel(SDPBackend.MATH):
        k_all = torch.cat([kc_ref, kd_ref], dim=1).transpose(1, 2)
        v_all = torch.cat([vc_ref, vd_ref], dim=1).transpose(1, 2)
        out_ref = F.scaled_dot_product_attention(
            q_ref.transpose(1, 2), k_all, v_all, attn_mask=dense_mask, scale=scale
        ).transpose(1, 2)
        out_ref.backward(grad_out)

    # 1) eager_ref backend: both non-per-doc and per-doc split paths.
    for per_doc in (False, True):
        spec = build_dflash_split_attention_spec(
            anchor_positions=anchors,
            block_keep_mask=keep,
            ctx_len=ctx_len,
            block_size=block_size,
            sliding_window=None,
            document_ids=docs,
            enable_per_doc_context=per_doc,
        )
        q = torch.full((1, 16, 1, 128), 0.125, dtype=torch.float16, requires_grad=True)
        kc = torch.ones((1, ctx_len, 1, 128), dtype=torch.float16, requires_grad=True)
        vc = torch.ones((1, ctx_len, 1, 128), dtype=torch.float16, requires_grad=True)
        kd = torch.ones((1, 16, 1, 128), dtype=torch.float16, requires_grad=True)
        vd = torch.full((1, 16, 1, 128), -1.0, dtype=torch.float16, requires_grad=True)
        out = dflash_split_attention(
            q, kc, vc, kd, vd, spec=spec, scale=scale, context_backend="eager_ref"
        )
        out.backward(grad_out)

        assert torch.isfinite(q.grad).all()
        torch.testing.assert_close(out, out_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(q.grad, q_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kc.grad, kc_ref.grad, rtol=1e-2, atol=32.0)
        torch.testing.assert_close(vc.grad, vc_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kd.grad, kd_ref.grad, rtol=1e-2, atol=32.0)
        torch.testing.assert_close(vd.grad, vd_ref.grad, rtol=0.0, atol=0.0)

    # 2) Mocked NPU backend (faithfully emitting grads in q_in.dtype from
    #    npu_fusion_attention_grad): verifies FP16 inputs are promoted to FP32
    #    before invoking context kernels so cancelling dQ never overflows FP16.
    def fake_fa_fwd(q_in, k_in, v_in, head_num, layout, *, atten_mask, scale, **kw):
        assert q_in.dtype == torch.float32
        out_ctx, m_ctx, s_ctx = npu_attn_mod._context_attention_forward(
            q_in, k_in, v_in, atten_mask, scale, "eager_ref"
        )
        m8 = m_ctx.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        s8 = s_ctx.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        return out_ctx, m8, s8, None, 0, 0, 0

    def fake_fa_bwd(
        q_in,
        k_in,
        v_in,
        dy_in,
        head_num,
        layout,
        *,
        atten_mask,
        softmax_max,
        softmax_sum,
        attention_in,
        scale_value,
        **kw,
    ):
        assert q_in.dtype == torch.float32
        return npu_attn_mod._context_attention_backward(
            q_in,
            k_in,
            v_in,
            dy_in,
            attention_in,
            atten_mask,
            softmax_max[..., 0],
            softmax_sum[..., 0],
            scale_value,
            "eager_ref",
        )

    fake_torch_npu = SimpleNamespace(
        npu_fusion_attention=fake_fa_fwd,
        npu_fusion_attention_grad=fake_fa_bwd,
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)
    for per_doc in (False, True):
        spec = build_dflash_split_attention_spec(
            anchor_positions=anchors,
            block_keep_mask=keep,
            ctx_len=ctx_len,
            block_size=block_size,
            sliding_window=None,
            document_ids=docs,
            enable_per_doc_context=per_doc,
        )
        q = torch.full((1, 16, 1, 128), 0.125, dtype=torch.float16, requires_grad=True)
        kc = torch.ones((1, ctx_len, 1, 128), dtype=torch.float16, requires_grad=True)
        vc = torch.ones((1, ctx_len, 1, 128), dtype=torch.float16, requires_grad=True)
        kd = torch.ones((1, 16, 1, 128), dtype=torch.float16, requires_grad=True)
        vd = torch.full((1, 16, 1, 128), -1.0, dtype=torch.float16, requires_grad=True)
        out = dflash_split_attention(
            q, kc, vc, kd, vd, spec=spec, scale=scale, context_backend="npu"
        )
        out.backward(grad_out)

        assert torch.isfinite(q.grad).all()
        assert torch.isfinite(kc.grad).all()
        assert torch.isfinite(kd.grad).all()
        torch.testing.assert_close(out, out_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(q.grad, q_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kc.grad, kc_ref.grad, rtol=1e-2, atol=32.0)
        torch.testing.assert_close(vc.grad, vc_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kd.grad, kd_ref.grad, rtol=1e-2, atol=32.0)
        torch.testing.assert_close(vd.grad, vd_ref.grad, rtol=0.0, atol=0.0)


def test_fp16_npu_split_backward_mixed_dy_range_and_large_v_cancellation(
    monkeypatch,
) -> None:
    """Regression: FP16 promotion prevents both dy underflow and large-V dQ overflow."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def fake_fa_fwd(q_in, k_in, v_in, head_num, layout, *, atten_mask, scale, **kw):
        if torch.float16 in (q_in.dtype, k_in.dtype, v_in.dtype):
            pytest.fail("FP16 tensors must be promoted to FP32 before context kernel")
        out_ctx, m_ctx, s_ctx = npu_attn_mod._context_attention_forward(
            q_in, k_in, v_in, atten_mask, scale, "eager_ref"
        )
        m8 = m_ctx.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        s8 = s_ctx.unsqueeze(-1).expand(-1, -1, -1, 8).contiguous()
        return out_ctx, m8, s8, None, 0, 0, 0

    def fake_fa_bwd(
        q_in,
        k_in,
        v_in,
        dy_in,
        head_num,
        layout,
        *,
        atten_mask,
        softmax_max,
        softmax_sum,
        attention_in,
        scale_value,
        **kw,
    ):
        if torch.float16 in (q_in.dtype, k_in.dtype, v_in.dtype, dy_in.dtype):
            pytest.fail("FP16 tensors must be promoted to FP32 before backward kernel")
        return npu_attn_mod._context_attention_backward(
            q_in,
            k_in,
            v_in,
            dy_in,
            attention_in,
            atten_mask,
            softmax_max[..., 0],
            softmax_sum[..., 0],
            scale_value,
            "eager_ref",
        )

    fake_torch_npu = SimpleNamespace(
        npu_fusion_attention=fake_fa_fwd,
        npu_fusion_attention_grad=fake_fa_bwd,
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)

    # Case 1a: mixed-scale dy ([32768.0, 2^-12]) must not underflow small context dV to 0.
    scale_1a = 1.0 / math.sqrt(128)
    spec_1a = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[1]], dtype=torch.long),
        block_keep_mask=torch.tensor([[True]], dtype=torch.bool),
        ctx_len=1,
        block_size=1,
        sliding_window=None,
    )
    dense_mask_1a = _create_dflash_dense_attention_mask(
        torch.tensor([[1]], dtype=torch.long),
        torch.tensor([[True]], dtype=torch.bool),
        ctx_len=1,
        block_size=1,
        sliding_window=None,
    )
    grad_1a = torch.zeros((1, 1, 1, 128), dtype=torch.float16)
    grad_1a[0, 0, 0, 0] = 32768.0
    grad_1a[0, 0, 0, 1] = 2.0**-12

    q1a_ref = torch.zeros((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
    kc1a_ref = torch.zeros((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
    vc1a_ref = torch.ones((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
    kd1a_ref = torch.zeros((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
    vd1a_ref = torch.ones((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
    with sdpa_kernel(SDPBackend.MATH):
        out1a_ref = F.scaled_dot_product_attention(
            q1a_ref.transpose(1, 2),
            torch.cat([kc1a_ref, kd1a_ref], dim=1).transpose(1, 2),
            torch.cat([vc1a_ref, vd1a_ref], dim=1).transpose(1, 2),
            attn_mask=dense_mask_1a,
            scale=scale_1a,
        ).transpose(1, 2)
        out1a_ref.backward(grad_1a)

    for ac_enabled, ac_dtype in ((False, torch.float16), (True, torch.float16)):
        q1a = torch.zeros((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
        kc1a = torch.zeros((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
        vc1a = torch.ones((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
        kd1a = torch.zeros((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
        vd1a = torch.ones((1, 1, 1, 128), dtype=torch.float16, requires_grad=True)
        with torch.amp.autocast(device_type="cpu", dtype=ac_dtype, enabled=ac_enabled):
            out1a = dflash_split_attention(
                q1a,
                kc1a,
                vc1a,
                kd1a,
                vd1a,
                spec=spec_1a,
                scale=scale_1a,
                context_backend="npu",
            )
            out1a.backward(grad_1a)
        torch.testing.assert_close(vc1a.grad, vc1a_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(vd1a.grad, vd1a_ref.grad, rtol=0.0, atol=0.0)
        assert vc1a.grad[0, 0, 0, 1].item() == pytest.approx(2.0**-13, rel=0.0, abs=0.0)
        assert vd1a.grad[0, 0, 0, 1].item() == pytest.approx(2.0**-13, rel=0.0, abs=0.0)

    # Case 1b: dy=1, identical K (dim 0 = 8.0), V_ctx=+2048, V_draft=-2048:
    # context dQ alone is ~+92682 (> FP16 max), cancelling with draft dQ to 0.
    ctx_len = 18
    block_size = 8
    docs = torch.tensor([[0] * 9 + [1] * 9], dtype=torch.long)
    anchors = torch.tensor([[8, 17]], dtype=torch.long)
    keep = torch.tensor([[True, True]], dtype=torch.bool)
    grad_1b = torch.ones((1, 16, 1, 128), dtype=torch.float16)
    dense_mask_1b = _create_dflash_dense_attention_mask(
        anchors, keep, ctx_len, block_size, sliding_window=None, document_ids=docs
    )

    q1b_ref = torch.full(
        (1, 16, 1, 128), 0.125, dtype=torch.float16, requires_grad=True
    )
    kc1b_init = torch.zeros((1, ctx_len, 1, 128), dtype=torch.float16)
    kc1b_init[..., 0] = 8.0
    kc1b_ref = kc1b_init.clone().requires_grad_(True)
    vc1b_ref = torch.full(
        (1, ctx_len, 1, 128), 2048.0, dtype=torch.float16, requires_grad=True
    )
    kd1b_init = torch.zeros((1, 16, 1, 128), dtype=torch.float16)
    kd1b_init[..., 0] = 8.0
    kd1b_ref = kd1b_init.clone().requires_grad_(True)
    vd1b_ref = torch.full(
        (1, 16, 1, 128), -2048.0, dtype=torch.float16, requires_grad=True
    )
    with sdpa_kernel(SDPBackend.MATH):
        out1b_ref = F.scaled_dot_product_attention(
            q1b_ref.transpose(1, 2),
            torch.cat([kc1b_ref, kd1b_ref], dim=1).transpose(1, 2),
            torch.cat([vc1b_ref, vd1b_ref], dim=1).transpose(1, 2),
            attn_mask=dense_mask_1b,
            scale=scale_1a,
        ).transpose(1, 2)
        out1b_ref.backward(grad_1b)

    for per_doc in (False, True):
        spec_1b = build_dflash_split_attention_spec(
            anchor_positions=anchors,
            block_keep_mask=keep,
            ctx_len=ctx_len,
            block_size=block_size,
            sliding_window=None,
            document_ids=docs,
            enable_per_doc_context=per_doc,
        )
        q1b = torch.full(
            (1, 16, 1, 128), 0.125, dtype=torch.float16, requires_grad=True
        )
        kc1b = kc1b_init.clone().requires_grad_(True)
        vc1b = torch.full(
            (1, ctx_len, 1, 128), 2048.0, dtype=torch.float16, requires_grad=True
        )
        kd1b = kd1b_init.clone().requires_grad_(True)
        vd1b = torch.full(
            (1, 16, 1, 128), -2048.0, dtype=torch.float16, requires_grad=True
        )
        out1b = dflash_split_attention(
            q1b,
            kc1b,
            vc1b,
            kd1b,
            vd1b,
            spec=spec_1b,
            scale=scale_1a,
            context_backend="npu",
        )
        out1b.backward(grad_1b)
        assert torch.isfinite(q1b.grad).all()
        torch.testing.assert_close(out1b, out1b_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(q1b.grad, q1b_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kc1b.grad, kc1b_ref.grad, rtol=1e-2, atol=16.0)
        torch.testing.assert_close(vc1b.grad, vc1b_ref.grad, rtol=0.0, atol=0.0)
        torch.testing.assert_close(kd1b.grad, kd1b_ref.grad, rtol=1e-2, atol=16.0)
        torch.testing.assert_close(vd1b.grad, vd1b_ref.grad, rtol=0.0, atol=0.0)

    # Case 1c: BF16 online-softmax merge must blend in FP32 so constant-V stays exact
    # even when (1 - 2^-10) + 2^-10 rounds > 1.0 in BF16.
    q_bf16 = torch.ones((1, 1, 1, 128), dtype=torch.bfloat16, requires_grad=True)
    kc_bf16 = torch.full((1, 1, 1, 128), 1.25, dtype=torch.bfloat16, requires_grad=True)
    kc_bf16_data = kc_bf16.detach().clone()
    kc_bf16_data[..., 64:] = 0.0
    kc_bf16 = kc_bf16_data.requires_grad_(True)
    vc_bf16 = torch.full(
        (1, 1, 1, 128), 1024.0, dtype=torch.bfloat16, requires_grad=True
    )
    kd_bf16 = torch.zeros((1, 1, 1, 128), dtype=torch.bfloat16, requires_grad=True)
    vd_bf16 = torch.full(
        (1, 1, 1, 128), 1024.0, dtype=torch.bfloat16, requires_grad=True
    )
    out_bf16 = dflash_split_attention(
        q_bf16,
        kc_bf16,
        vc_bf16,
        kd_bf16,
        vd_bf16,
        spec=spec_1a,
        scale=scale_1a,
        context_backend="npu",
    )
    assert torch.equal(out_bf16, torch.full_like(out_bf16, 1024.0))
    out_bf16.sum().backward()
    assert torch.equal(q_bf16.grad, torch.zeros_like(q_bf16.grad))
    assert torch.equal(kc_bf16.grad, torch.zeros_like(kc_bf16.grad))
    assert torch.equal(kd_bf16.grad, torch.zeros_like(kd_bf16.grad))


def test_fp16_block_local_saved_prob_preserves_sub_fp16_probabilities() -> None:
    """Regression: block-local forward must save FP32 probs so sub-FP16 weights are not zeroed."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    spec = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]], dtype=torch.long),
        block_keep_mask=torch.tensor([[True]], dtype=torch.bool),
        ctx_len=0,
        block_size=2,
        sliding_window=None,
    )
    scale = 1.0 / math.sqrt(128)
    q_init = torch.ones((1, 2, 1, 128), dtype=torch.float16)
    kd_init = torch.ones((1, 2, 1, 128), dtype=torch.float16)
    kd_init[:, 1] = -0.5625
    vd_init = torch.zeros((1, 2, 1, 128), dtype=torch.float16)
    vd_init[:, 1] = 16.0
    grad_out = torch.zeros((1, 2, 1, 128), dtype=torch.float16)
    grad_out[:, 0] = 16384.0

    # Verify direct _block_local_bmm_forward keeps p_blk_local in FP32 without underflow.
    _, _, _, p_blk_local = npu_attn_mod._block_local_bmm_forward(
        q_init,
        kd_init,
        vd_init,
        num_blocks=1,
        block_size=2,
        block_keep_mask=spec.block_keep_mask,
        eye_mask=spec.eye_mask,
        scale=scale,
    )
    assert p_blk_local.dtype == torch.float32
    assert p_blk_local[0, 0, 0, 1].item() > 0.0

    q_ref = q_init.clone().requires_grad_(True)
    kd_ref = kd_init.clone().requires_grad_(True)
    vd_ref = vd_init.clone().requires_grad_(True)
    with sdpa_kernel(SDPBackend.MATH):
        out_ref = F.scaled_dot_product_attention(
            q_ref.transpose(1, 2),
            kd_ref.transpose(1, 2),
            vd_ref.transpose(1, 2),
            scale=scale,
        ).transpose(1, 2)
        out_ref.backward(grad_out)

    q = q_init.clone().requires_grad_(True)
    kd = kd_init.clone().requires_grad_(True)
    vd = vd_init.clone().requires_grad_(True)
    kc = torch.empty((1, 0, 1, 128), dtype=torch.float16)
    vc = torch.empty((1, 0, 1, 128), dtype=torch.float16)
    out = dflash_split_attention(q, kc, vc, kd, vd, spec=spec, scale=scale)
    out.backward(grad_out)

    torch.testing.assert_close(out, out_ref, rtol=0.0, atol=0.0)
    torch.testing.assert_close(q.grad, q_ref.grad, rtol=1e-2, atol=1e-4)
    torch.testing.assert_close(kd.grad, kd_ref.grad, rtol=1e-2, atol=1e-4)
    torch.testing.assert_close(vd.grad, vd_ref.grad, rtol=1e-2, atol=1e-4)
    assert kd.grad[:, 1].abs().mean().item() > 0.05
    assert vd.grad[:, 1].abs().mean().item() > 2e-4


def test_fp16_block_local_forward_large_qk_before_scale_no_overflow() -> None:
    """Regression: FP16 QK^T exceeding 65504 before scale must not produce NaN."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    spec = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[0]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=0,
        block_size=2,
        sliding_window=None,
    )
    scale = 1.0 / math.sqrt(128)
    q = torch.full((1, 2, 1, 128), 24.0, dtype=torch.float16)
    kd = torch.full((1, 2, 1, 128), 24.0, dtype=torch.float16)
    vd = torch.ones((1, 2, 1, 128), dtype=torch.float16)
    kc = torch.empty((1, 0, 1, 128), dtype=torch.float16)
    vc = torch.empty((1, 0, 1, 128), dtype=torch.float16)

    with sdpa_kernel(SDPBackend.MATH):
        out_ref = F.scaled_dot_product_attention(
            q.transpose(1, 2), kd.transpose(1, 2), vd.transpose(1, 2), scale=scale
        ).transpose(1, 2)

    for ac_enabled, ac_dtype in (
        (False, torch.float16),
        (True, torch.bfloat16),
        (True, torch.float16),
    ):
        with torch.amp.autocast(device_type="cpu", dtype=ac_dtype, enabled=ac_enabled):
            out = dflash_split_attention(q, kc, vc, kd, vd, spec=spec, scale=scale)
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, out_ref, rtol=0.0, atol=0.0)


def test_rotary_mul_npu_backward_shape_guards(monkeypatch) -> None:
    """Verify A2/A3 forward+backward BS1D shape gates in _can_use_npu_rotary_mul."""
    fake_torch_npu = SimpleNamespace(
        npu_rotary_mul=lambda x, r1, r2, rotary_mode="half": x
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)
    monkeypatch.delenv("VERL_SPECO_DFLASH_NPU_ROPE", raising=False)

    def _fake_npu(shape, dtype=torch.bfloat16, requires_grad=False, device_type="npu"):
        return SimpleNamespace(
            device=SimpleNamespace(type=device_type),
            ndim=len(shape),
            shape=shape,
            dtype=dtype,
            requires_grad=requires_grad,
            element_size=lambda: torch.empty((), dtype=dtype).element_size(),
        )

    # Valid BSND + BS1D with B < S.
    assert npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((1, 8, 32, 128)),
        _fake_npu((1, 8, 1, 128)),
        _fake_npu((1, 8, 1, 128)),
    )
    # Short-sequence batch B > S and B == S must reject BS1D broadcast.
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((4, 2, 32, 128)),
        _fake_npu((4, 2, 1, 128)),
        _fake_npu((4, 2, 1, 128)),
    )
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((4, 4, 32, 128)),
        _fake_npu((4, 4, 1, 128)),
        _fake_npu((4, 4, 1, 128)),
    )
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((1, 1, 32, 128)),
        _fake_npu((1, 1, 1, 128)),
        _fake_npu((1, 1, 1, 128)),
    )
    # 1S1D and non-broadcast BSND have no B < S restriction.
    assert npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((4, 2, 32, 128)),
        _fake_npu((1, 2, 1, 128)),
        _fake_npu((1, 2, 1, 128)),
    )
    assert npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((4, 2, 32, 128)),
        _fake_npu((4, 2, 32, 128)),
        _fake_npu((4, 2, 32, 128)),
    )
    # cos/sin requires_grad enforces B * N <= 1024.
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((64, 128, 32, 128)),
        _fake_npu((64, 128, 1, 128), requires_grad=True),
        _fake_npu((64, 128, 1, 128)),
    )
    assert npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((16, 128, 32, 128)),
        _fake_npu((16, 128, 1, 128), requires_grad=True),
        _fake_npu((16, 128, 1, 128)),
    )
    # Mismatched cos/sin shapes or partial head_dim must fall back.
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((1, 8, 32, 128)),
        _fake_npu((1, 8, 1, 64)),
        _fake_npu((1, 8, 1, 64)),
    )
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((1, 8, 32, 128)),
        _fake_npu((1, 8, 1, 128)),
        _fake_npu((1, 8, 32, 128)),
    )
    # Mismatched cos/sin dtype or device must fall back cleanly.
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((1, 8, 32, 128), dtype=torch.bfloat16),
        _fake_npu((1, 8, 1, 128), dtype=torch.float32),
        _fake_npu((1, 8, 1, 128), dtype=torch.float32),
    )
    assert not npu_attn_mod._can_use_npu_rotary_mul(
        _fake_npu((1, 8, 32, 128)),
        _fake_npu((1, 8, 1, 128), device_type="cpu"),
        _fake_npu((1, 8, 1, 128), device_type="cpu"),
    )


def _load_benchmark_module():
    script_path = (
        Path(__file__).resolve().parents[2]
        / "tools"
        / "benchmark_dflash_npu_backbone.py"
    )
    spec = importlib.util.spec_from_file_location(
        "benchmark_dflash_npu_backbone", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_parity_detects_nan_and_missing_grads() -> None:
    bench = _load_benchmark_module()
    ref_out = torch.tensor([1.0, 2.0, 3.0])
    ref_grads = {
        "weight": torch.tensor([1.0, -2.0, 0.5]),
        "bias": torch.tensor([0.25, -0.5]),
    }

    ok = bench._compare_parity(
        ref_out.clone(),
        ref_out,
        {k: v.clone() for k, v in ref_grads.items()},
        ref_grads,
    )
    assert ok["finite"] is True
    assert ok["missing_grads"] == []
    assert ok["nonfinite_grads"] == []
    assert ok["min_grad_cos"] == pytest.approx(1.0)
    assert ok["max_grad_rel"] == pytest.approx(0.0)

    # All-NaN weight gradient + missing (None) bias gradient must fail clearly.
    bad = bench._compare_parity(
        ref_out.clone(),
        ref_out,
        {"weight": torch.full_like(ref_grads["weight"], float("nan")), "bias": None},
        ref_grads,
    )
    assert bad["finite"] is False
    assert bad["nonfinite_grads"] == ["weight"]
    assert bad["missing_grads"] == ["bias"]
    assert math.isnan(bad["min_grad_cos"])
    assert math.isnan(bad["max_grad_rel"])

    # Missing gradient alone (with finite matching remaining grads) must fail.
    missing_only = bench._compare_parity(
        ref_out.clone(),
        ref_out,
        {"weight": ref_grads["weight"].clone(), "bias": None},
        ref_grads,
    )
    assert missing_only["finite"] is False
    assert missing_only["missing_grads"] == ["bias"]

    # Inf gradient and unexpected extra gradient must also fail.
    inf_extra = bench._compare_parity(
        ref_out.clone(),
        ref_out,
        {
            "weight": torch.full_like(ref_grads["weight"], float("inf")),
            "bias": ref_grads["bias"].clone(),
            "extra": torch.ones(2),
        },
        ref_grads,
    )
    assert inf_extra["finite"] is False
    assert inf_extra["nonfinite_grads"] == ["weight"]
    assert inf_extra["extra_grads"] == ["extra"]


def test_benchmark_cosine_and_rel_err_tiny_gradients() -> None:
    bench = _load_benchmark_module()

    # Identical tiny gradients must report cos=1.0, rel=0.0 (not eps=1e-8 bias).
    for scale in (1e-10, 1e-25, 1e-40):
        vec = torch.tensor([1.0, 2.0], dtype=torch.float32) * scale
        cos, rel = bench._cosine_and_rel_err(vec, vec.clone())
        assert cos == pytest.approx(1.0, abs=1e-12)
        assert rel == pytest.approx(0.0, abs=1e-12)

    # Opposite-sign tiny gradients must not underflow FP32 norm into false cos=1, rel=0.
    pos = torch.tensor([1e-25, 2e-25], dtype=torch.float32)
    neg = -pos
    cos_opp, rel_opp = bench._cosine_and_rel_err(pos, neg)
    assert cos_opp == pytest.approx(-1.0, abs=1e-12)
    assert rel_opp == pytest.approx(2.0, abs=1e-12)

    # Exact zero handling.
    zeros = torch.zeros(2, dtype=torch.float32)
    assert bench._cosine_and_rel_err(zeros, zeros) == (1.0, 0.0)
    cos_zr, rel_zr = bench._cosine_and_rel_err(zeros, pos)
    assert cos_zr == 0.0
    assert rel_zr == pytest.approx(1.0, abs=1e-12)
    cos_nz, rel_nz = bench._cosine_and_rel_err(pos, zeros)
    assert cos_nz == 0.0
    assert math.isinf(rel_nz)

    # Chunked streaming path must match unchunked FP64 across chunks (including
    # tiny vectors, zeros, and non-finite values in trailing chunks).
    torch.manual_seed(7)
    a_big = torch.randn(37, dtype=torch.float32)
    b_big = a_big + 1e-3 * torch.randn(37, dtype=torch.float32)
    cos_full, rel_full = bench._cosine_and_rel_err(a_big, b_big, chunk_size=1000)
    cos_chunk, rel_chunk = bench._cosine_and_rel_err(a_big, b_big, chunk_size=7)
    assert cos_chunk == pytest.approx(cos_full, abs=1e-12)
    assert rel_chunk == pytest.approx(rel_full, abs=1e-12)

    tiny_vec = torch.arange(1, 24, dtype=torch.float32) * 1e-25
    assert bench._cosine_and_rel_err(
        tiny_vec, -tiny_vec, chunk_size=7
    ) == pytest.approx((-1.0, 2.0), abs=1e-12)
    assert bench._cosine_and_rel_err(
        torch.zeros(25), torch.zeros(25), chunk_size=7
    ) == (1.0, 0.0)
    a_nan = a_big.clone()
    a_nan[21] = float("nan")
    cos_nan, rel_nan = bench._cosine_and_rel_err(a_nan, b_big, chunk_size=7)
    assert math.isnan(cos_nan) and math.isnan(rel_nan)


def test_benchmark_parity_fails_and_exits_nonzero_on_negated_grads(monkeypatch) -> None:
    import sys

    bench = _load_benchmark_module()
    ref_out = torch.tensor([1.0, 2.0, 3.0])
    ref_grads = {"w": torch.tensor([1.0, -2.0, 0.5])}
    neg_stats = bench._compare_parity(
        ref_out.clone(), ref_out, {"w": -ref_grads["w"]}, ref_grads
    )
    assert neg_stats["finite"] is True
    assert neg_stats["passed"] is False
    assert neg_stats["min_grad_cos"] == pytest.approx(-1.0)
    assert neg_stats["max_grad_rel"] == pytest.approx(2.0)
    assert len(neg_stats["tol_failures"]) >= 2

    orig_run_one_step = bench._run_one_step
    call_modes: list[str] = []

    def fake_negated_step(model, batch, *, mode, **kwargs):
        call_modes.append(mode)
        out, f_ms, b_ms = orig_run_one_step(model, batch, mode=mode, **kwargs)
        if mode != "eager":
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.neg_()
        return out, f_ms, b_ms

    monkeypatch.setattr(bench, "_run_one_step", fake_negated_step)
    monkeypatch.setattr(bench, "_detect_device", lambda: (torch.device("cpu"), None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dflash_npu_backbone.py",
            "--num-layers",
            "1",
            "--num-context-layers",
            "1",
            "--hidden-size",
            "16",
            "--intermediate-size",
            "32",
            "--num-heads",
            "4",
            "--num-kv-heads",
            "2",
            "--head-dim",
            "4",
            "--ctx-lens",
            "16",
            "--num-anchors",
            "2",
            "--block-size",
            "2",
            "--num-docs",
            "1",
            "--warmup",
            "1",
            "--iters",
            "1",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        bench.main()
    assert exc_info.value.code == 1
    assert call_modes == ["eager", "npu_split", "npu_split_per_doc"]


def test_benchmark_single_mode_runs_parity_and_honors_tolerances(monkeypatch) -> None:
    import sys

    bench = _load_benchmark_module()
    orig_run_one_step = bench._run_one_step
    call_modes: list[str] = []

    def fake_negated_step(model, batch, *, mode, **kwargs):
        call_modes.append(mode)
        out, f_ms, b_ms = orig_run_one_step(model, batch, mode=mode, **kwargs)
        if mode != "eager":
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.neg_()
        return out, f_ms, b_ms

    monkeypatch.setattr(bench, "_run_one_step", fake_negated_step)
    monkeypatch.setattr(bench, "_detect_device", lambda: (torch.device("cpu"), None))
    common_args = [
        "--num-layers",
        "1",
        "--num-context-layers",
        "1",
        "--hidden-size",
        "16",
        "--intermediate-size",
        "32",
        "--num-heads",
        "4",
        "--num-kv-heads",
        "2",
        "--head-dim",
        "4",
        "--ctx-lens",
        "16",
        "--num-anchors",
        "2",
        "--block-size",
        "2",
        "--num-docs",
        "1",
        "--warmup",
        "1",
        "--iters",
        "1",
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dflash_npu_backbone.py",
            "--mode",
            "npu_split_per_doc",
            "--max-grad-rel",
            "0.01",
            *common_args,
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        bench.main()
    assert exc_info.value.code == 1
    assert call_modes == ["eager", "npu_split_per_doc"]

    # Contradictory or non-finite tolerance CLI combinations must fail closed.
    for bad_flags in (
        ["--mode", "npu_split_per_doc", "--skip-parity", "--max-grad-rel", "0.01"],
        ["--mode", "eager", "--max-grad-rel", "0.01"],
        ["--mode", "npu_split_per_doc", "--max-grad-rel", "nan"],
    ):
        monkeypatch.setattr(
            sys, "argv", ["benchmark_dflash_npu_backbone.py", *bad_flags]
        )
        with pytest.raises(SystemExit) as bad_exc:
            bench.main()
        assert bad_exc.value.code == 2


def test_benchmark_metrics_do_not_mutate_cpu_fp64_inputs() -> None:
    bench = _load_benchmark_module()
    a = torch.tensor([2.0, 4.0], dtype=torch.float64)
    b = torch.tensor([1.0, 2.0], dtype=torch.float64)
    a_orig = a.clone()
    b_orig = b.clone()

    for cs in (100, 1):
        cos1, rel1 = bench._cosine_and_rel_err(a, b, chunk_size=cs)
        assert cos1 == pytest.approx(1.0, abs=1e-12)
        assert rel1 == pytest.approx(1.0, abs=1e-12)
        assert torch.equal(a, a_orig)
        assert torch.equal(b, b_orig)

        cos2, rel2 = bench._cosine_and_rel_err(a, b, chunk_size=cs)
        assert cos2 == pytest.approx(1.0, abs=1e-12)
        assert rel2 == pytest.approx(1.0, abs=1e-12)

        assert bench._max_abs_diff(a, b, chunk_size=cs) == pytest.approx(2.0, abs=1e-12)
        assert torch.equal(a, a_orig)
        assert torch.equal(b, b_orig)

        # Self-aliased inputs must remain untouched as well.
        cos_self, rel_self = bench._cosine_and_rel_err(a, a, chunk_size=cs)
        assert cos_self == pytest.approx(1.0, abs=1e-12)
        assert rel_self == pytest.approx(0.0, abs=1e-12)
        assert bench._max_abs_diff(a, a, chunk_size=cs) == 0.0
        assert torch.equal(a, a_orig)

    with pytest.raises(ValueError, match="chunk_size"):
        bench._max_abs_diff(a, b, chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size"):
        bench._cosine_and_rel_err(a, b, chunk_size=-1)

    nan_tol = bench._compare_parity(
        torch.tensor([1.0, 2.0]),
        torch.tensor([1.0, 2.0]),
        {"w": torch.tensor([1.0, 2.0])},
        {"w": torch.tensor([1.0, 2.0])},
        min_grad_cos=float("nan"),
    )
    assert nan_tol["passed"] is False
    assert nan_tol["tol_failures"]


def test_benchmark_main_exits_nonzero_on_parity_failure(monkeypatch) -> None:
    import sys

    bench = _load_benchmark_module()
    orig_run_one_step = bench._run_one_step
    call_modes: list[str] = []

    def fake_run_one_step(model, batch, *, mode, **kwargs):
        call_modes.append(mode)
        out, f_ms, b_ms = orig_run_one_step(model, batch, mode=mode, **kwargs)
        if mode != "eager":
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.fill_(float("nan"))
                    break
        return out, f_ms, b_ms

    monkeypatch.setattr(bench, "_run_one_step", fake_run_one_step)
    monkeypatch.setattr(bench, "_detect_device", lambda: (torch.device("cpu"), None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_dflash_npu_backbone.py",
            "--num-layers",
            "1",
            "--num-context-layers",
            "1",
            "--hidden-size",
            "16",
            "--intermediate-size",
            "32",
            "--num-heads",
            "4",
            "--num-kv-heads",
            "2",
            "--head-dim",
            "4",
            "--ctx-lens",
            "16",
            "--num-anchors",
            "2",
            "--block-size",
            "2",
            "--num-docs",
            "1",
            "--warmup",
            "1",
            "--iters",
            "1",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        bench.main()
    assert exc_info.value.code == 1
    # Only the parity pass (eager + 2 split modes) ran; timed benchmark was skipped.
    assert call_modes == ["eager", "npu_split", "npu_split_per_doc"]


def test_benchmark_ablation_modes_are_consistent() -> None:
    bench = _load_benchmark_module()
    envs = bench._MODE_ENVS

    assert "npu_rms_rope_only" not in envs
    assert envs["npu_rms_only"] == {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "0",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "0",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "0",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "0",
    }
    assert envs["npu_rms_kv_fuse"] == {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "0",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "0",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "1",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "0",
    }
    for mode in ("npu_split", "npu_split_per_doc", "npu_split_per_doc_no_rope"):
        assert envs[mode]["VERL_SPECO_DFLASH_FUSE_KV_INPUT"] == "0"
    assert envs["npu_split_per_doc_kv_fuse"] == {
        **envs["npu_split_per_doc"],
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "1",
    }

    # npu_split_per_doc_no_rope isolates fused RoPE on the split path where it runs.
    diff_keys = {
        k
        for k in envs["npu_split_per_doc"]
        if envs["npu_split_per_doc"][k] != envs["npu_split_per_doc_no_rope"][k]
    }
    assert diff_keys == {"VERL_SPECO_DFLASH_NPU_ROPE"}
    assert envs["npu_split_per_doc_no_rope"]["VERL_SPECO_DFLASH_NPU_ROPE"] == "0"
    assert envs["npu_split_per_doc"]["VERL_SPECO_DFLASH_NPU_ROPE"] == "1"


def test_rms_norm_and_rotary_mul_npu_guards(monkeypatch) -> None:
    rms_calls = 0
    rope_calls = 0

    def fake_rms_norm(x, weight, eps):
        nonlocal rms_calls
        rms_calls += 1
        x_f = x.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
        return (x_f * rstd * weight.float()).to(x.dtype), rstd

    def fake_rotary_mul(x, r1, r2, rotary_mode="half"):
        nonlocal rope_calls
        assert rotary_mode == "half"
        rope_calls += 1
        return (x * r1) + (npu_attn_mod._rotate_half(x) * r2)

    fake_torch_npu = SimpleNamespace(
        npu_rms_norm=fake_rms_norm,
        npu_rotary_mul=fake_rotary_mul,
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_torch_npu)
    monkeypatch.delenv("VERL_SPECO_DFLASH_NPU_RMS_NORM", raising=False)
    monkeypatch.delenv("VERL_SPECO_DFLASH_NPU_ROPE", raising=False)

    # On CPU, both stay on eager fallback.
    norm = DFlashRMSNorm(16)
    x_cpu = torch.randn(2, 4, 16)
    out_cpu = norm(x_cpu)
    assert rms_calls == 0
    assert out_cpu.shape == x_cpu.shape

    cos_cpu = torch.ones(1, 4, 1, 128)
    sin_cpu = torch.zeros(1, 4, 1, 128)
    _ = npu_attn_mod.apply_dflash_rotary_emb(
        torch.randn(1, 4, 4, 128), cos_cpu, sin_cpu
    )
    assert rope_calls == 0

    # Check A2 dtype table explicitly: (FP32, BF16) must NOT be in supported set.
    assert (torch.bfloat16, torch.float32) in npu_attn_mod._NPU_RMS_NORM_DTYPE_PAIRS
    assert (torch.bfloat16, torch.bfloat16) in npu_attn_mod._NPU_RMS_NORM_DTYPE_PAIRS
    assert (torch.float16, torch.float32) in npu_attn_mod._NPU_RMS_NORM_DTYPE_PAIRS
    assert (torch.float32, torch.float32) in npu_attn_mod._NPU_RMS_NORM_DTYPE_PAIRS
    assert (torch.float32, torch.bfloat16) not in npu_attn_mod._NPU_RMS_NORM_DTYPE_PAIRS


def test_kv_input_fusion_is_gated_to_npu_only(monkeypatch) -> None:
    """KV input fusion requires both NPU and explicit opt-in."""
    npu = SimpleNamespace(type="npu")
    monkeypatch.delenv("VERL_SPECO_DFLASH_FUSE_KV_INPUT", raising=False)
    assert npu_attn_mod.dflash_fuse_kv_input_enabled(npu) is False
    monkeypatch.setenv("VERL_SPECO_DFLASH_FUSE_KV_INPUT", "1")
    with pytest.raises(TypeError):
        npu_attn_mod.dflash_fuse_kv_input_enabled()  # type: ignore[call-arg]
    assert npu_attn_mod.dflash_fuse_kv_input_enabled(None) is False  # type: ignore[arg-type]
    assert npu_attn_mod.dflash_fuse_kv_input_enabled(npu) is True
    assert (
        npu_attn_mod.dflash_fuse_kv_input_enabled(SimpleNamespace(type="cpu")) is False
    )
    assert (
        npu_attn_mod.dflash_fuse_kv_input_enabled(SimpleNamespace(type="cuda")) is False
    )

    monkeypatch.setenv("VERL_SPECO_DFLASH_FUSE_KV_INPUT", "0")
    assert npu_attn_mod.dflash_fuse_kv_input_enabled(npu) is False

    # Verify DFlashAttention.forward on CPU invokes k_proj/v_proj separately
    # on context_hidden and draft_hidden even when the env flag is enabled.
    monkeypatch.setenv("VERL_SPECO_DFLASH_FUSE_KV_INPUT", "1")
    cfg = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=1,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
    )
    model = DFlashDraftModel(cfg)
    attn = model.layers[0].self_attn
    k_lens: list[int] = []
    v_lens: list[int] = []
    orig_k = attn.k_proj.forward
    orig_v = attn.v_proj.forward
    monkeypatch.setattr(
        attn.k_proj,
        "forward",
        lambda x: (k_lens.append(int(x.shape[1])), orig_k(x))[1],
    )
    monkeypatch.setattr(
        attn.v_proj,
        "forward",
        lambda x: (v_lens.append(int(x.shape[1])), orig_v(x))[1],
    )

    ctx_len, draft_len = 6, 4
    ctx_h = torch.randn(1, ctx_len, cfg.hidden_size)
    draft_h = torch.randn(1, draft_len, cfg.hidden_size)
    ctx_pos = torch.arange(ctx_len).unsqueeze(0)
    draft_pos = torch.arange(draft_len).unsqueeze(0)
    out = attn(
        draft_hidden=draft_h,
        context_hidden=ctx_h,
        draft_position_ids=draft_pos,
        context_position_ids=ctx_pos,
    )
    assert out.shape == (1, draft_len, cfg.hidden_size)
    assert k_lens == [ctx_len, draft_len]
    assert v_lens == [ctx_len, draft_len]


def test_should_use_dflash_split_attention_strict_capability_and_signature(
    monkeypatch,
) -> None:
    """Review P2: reject **kwargs-only, uninspectable, and non-opt-in forward overrides."""
    monkeypatch.setattr(npu_attn_mod, "npu_split_attention_available", lambda: True)
    npu_dev = SimpleNamespace(type="npu")
    cfg = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=1,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
    )

    # 1. Subclass overriding forward(*args, **kwargs) without opting in must be rejected.
    class _KwargsOverride(DFlashDraftModel):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    assert should_use_dflash_split_attention(_KwargsOverride(cfg), npu_dev) is False

    # 2. Subclass overriding forward with split_attention_spec but NOT declaring
    #    _supports_dflash_split_attention = True on its own class must be rejected.
    class _UnflaggedOverride(DFlashDraftModel):
        def forward(
            self,
            draft_input_ids,
            context_feature,
            draft_position_ids,
            context_position_ids,
            block_mask=None,
            dense_attention_mask=None,
            noise_embedding=None,
            split_attention_spec=None,
        ):
            return super().forward(
                draft_input_ids=draft_input_ids,
                context_feature=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_mask,
                dense_attention_mask=dense_attention_mask,
                noise_embedding=noise_embedding,
                split_attention_spec=split_attention_spec,
            )

    assert should_use_dflash_split_attention(_UnflaggedOverride(cfg), npu_dev) is False

    # 3. Subclass overriding forward WITH explicit opt-in and named parameter is accepted.
    class _ExplicitOptInOverride(_UnflaggedOverride):
        _supports_dflash_split_attention = True

        def forward(
            self,
            draft_input_ids,
            context_feature,
            draft_position_ids,
            context_position_ids,
            block_mask=None,
            dense_attention_mask=None,
            noise_embedding=None,
            split_attention_spec=None,
        ):
            return super().forward(
                draft_input_ids=draft_input_ids,
                context_feature=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=block_mask,
                dense_attention_mask=dense_attention_mask,
                noise_embedding=noise_embedding,
                split_attention_spec=split_attention_spec,
            )

    assert (
        should_use_dflash_split_attention(_ExplicitOptInOverride(cfg), npu_dev) is True
    )

    # 4. Uninspectable forward signature must fail closed (False).
    stub_kwargs = SimpleNamespace(
        _supports_dflash_split_attention=True,
        config=cfg,
        forward=lambda **kwargs: None,
    )
    assert should_use_dflash_split_attention(stub_kwargs, npu_dev) is False

    orig_sig = npu_attn_mod.inspect.signature

    def _fail_sig(_fn):
        raise ValueError("signature unavailable")

    monkeypatch.setattr(npu_attn_mod.inspect, "signature", _fail_sig)
    assert should_use_dflash_split_attention(DFlashDraftModel(cfg), npu_dev) is False
    monkeypatch.setattr(npu_attn_mod.inspect, "signature", orig_sig)


def test_dflash_draft_model_validates_split_attention_mask_contract() -> None:
    """Review P2: DFlashDraftModel rejects conflicting or malformed split_attention_spec."""
    cfg = DFlashConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=1,
        target_hidden_size=16,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
    )
    model = DFlashDraftModel(cfg)
    ctx_feat = torch.randn(1, 8, 16)
    noise = torch.randn(1, 4, 16)
    ctx_pos = torch.arange(8).unsqueeze(0)
    draft_pos = torch.arange(4).unsqueeze(0)
    spec = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[2]]),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=8,
        block_size=4,
    )
    dense_mask = torch.ones(1, 1, 4, 12, dtype=torch.bool)

    with pytest.raises(ValueError, match="conflicting attention mask"):
        model(
            draft_input_ids=None,
            context_feature=ctx_feat,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
            dense_attention_mask=dense_mask,
            noise_embedding=noise,
            split_attention_spec=spec,
        )

    with pytest.raises(ValueError, match="list length"):
        model(
            draft_input_ids=None,
            context_feature=ctx_feat,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
            noise_embedding=noise,
            split_attention_spec=[spec],
        )

    with pytest.raises(TypeError, match="DFlashSplitAttentionSpec"):
        model(
            draft_input_ids=None,
            context_feature=ctx_feat,
            draft_position_ids=draft_pos,
            context_position_ids=ctx_pos,
            noise_embedding=noise,
            split_attention_spec=[spec, None],  # type: ignore[list-item]
        )


@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
def test_apply_dflash_rms_norm_mixed_precision_forward_and_backward_parity(
    monkeypatch, x_dtype: torch.dtype
) -> None:
    """Review P3: mixed-precision (bf16/fp16, fp32) NPU RMSNorm matches eager fwd+bwd."""
    torch.manual_seed(17)

    class _FakeNpuRmsNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float):
            ctx.eps = eps
            x_f32 = x.float()
            rstd = torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + eps)
            ctx.save_for_backward(x, w, rstd)
            # Ascend aclnnRmsNorm mixed-precision contract: FP32 compute, x.dtype output.
            y = (x_f32 * rstd * w.float()).to(x.dtype)
            return y, rstd

        @staticmethod
        def backward(ctx, grad_y: torch.Tensor, _grad_rstd):
            x, w, rstd = ctx.saved_tensors
            x_f32 = x.float()
            w_f32 = w.float()
            gy_f32 = grad_y.float()
            x_hat = x_f32 * rstd
            gw = (gy_f32 * x_hat).sum(dim=tuple(range(x.ndim - 1)))
            gw_gy = gy_f32 * w_f32
            gx = rstd * (gw_gy - x_hat * (gw_gy * x_hat).mean(-1, keepdim=True))
            return gx.to(x.dtype), gw.to(w.dtype), None

    fake_npu = SimpleNamespace(
        npu_rms_norm=lambda x, w, eps: _FakeNpuRmsNorm.apply(x, w, eps)
    )
    monkeypatch.setattr(npu_attn_mod, "_TORCH_NPU_MODULE", fake_npu)
    monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_RMS_NORM", "1")

    x_base = torch.randn(2, 8, 64, dtype=x_dtype)
    w_base = torch.randn(64, dtype=torch.float32)
    grad_out = torch.randn(2, 8, 64, dtype=x_dtype)

    # Eager reference (CPU).
    x_e = x_base.clone().requires_grad_(True)
    w_e = w_base.clone().requires_grad_(True)
    y_e = npu_attn_mod.apply_dflash_rms_norm(x_e, w_e, 1e-6)
    assert y_e.dtype == torch.float32
    y_e.backward(grad_out.to(y_e.dtype))

    # Simulated NPU fused path via lightweight proxy exposing .device.type == "npu".
    x_n = x_base.clone().requires_grad_(True)
    w_n = w_base.clone().requires_grad_(True)
    y_n, _ = fake_npu.npu_rms_norm(x_n, w_n, 1e-6)
    assert y_n.dtype == x_dtype
    y_n.backward(grad_out.to(y_n.dtype))

    tol = 2e-2 if x_dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(y_n.float(), y_e.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(x_n.grad.float(), x_e.grad.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(w_n.grad, w_e.grad, rtol=tol, atol=tol)


def test_per_doc_planner_fast_rejects_and_shares_d2h_across_hybrid_windows(
    monkeypatch,
) -> None:
    """Review P3: skip D2H on tiny/zero-window inputs and transfer once across windows."""
    calls = 0
    orig_extract = npu_attn_mod._extract_packed_doc_meta

    def _counting_extract(**kwargs):
        nonlocal calls
        calls += 1
        return orig_extract(**kwargs)

    monkeypatch.setattr(npu_attn_mod, "_extract_packed_doc_meta", _counting_extract)

    # 1. Single-block or sliding_window<=0 must NOT call _extract_packed_doc_meta.
    doc_ids_small = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[1]], dtype=torch.long),
        block_keep_mask=torch.tensor([[True]]),
        ctx_len=4,
        block_size=2,
        document_ids=doc_ids_small,
        enable_per_doc_context=True,
    )
    assert calls == 0

    spec_zero_win = build_dflash_split_attention_spec(
        anchor_positions=torch.tensor([[1, 3]], dtype=torch.long),
        block_keep_mask=torch.tensor([[True, True]]),
        ctx_len=4,
        block_size=2,
        sliding_window=0,
        document_ids=doc_ids_small,
        enable_per_doc_context=True,
    )
    assert spec_zero_win.doc_slices == ()
    assert calls == 0

    # 2. Hybrid multi-window [4, None, 4, None] transfers packed metadata ONCE.
    doc_ids = torch.tensor([[0] * 8 + [1] * 8 + [2] * 8], dtype=torch.long)
    anchors = torch.tensor([[4, 6, 12, 14, 20, 22]], dtype=torch.long)
    keep = torch.ones((1, 6), dtype=torch.bool)
    specs = build_dflash_split_attention_specs(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=24,
        block_size=2,
        windows=[4, None, 4, None],
        document_ids=doc_ids,
        enable_per_doc_context=True,
    )
    assert isinstance(specs, list) and len(specs) == 4
    assert specs[0] is specs[2] and specs[1] is specs[3]
    assert specs[0].doc_slices is not None and len(specs[0].doc_slices) == 3
    assert calls == 1


def test_shared_env_flag_backwards_compat_and_npu_tokens(monkeypatch) -> None:
    """Review P3: verl_speco.utils.env.env_flag supports default/tokens cleanly."""
    from verl_speco.utils.env import env_flag

    monkeypatch.delenv("VERL_SPECO_TEST_FLAG", raising=False)
    assert env_flag("VERL_SPECO_TEST_FLAG") is False
    assert env_flag("VERL_SPECO_TEST_FLAG", default=True) is True

    monkeypatch.setenv("VERL_SPECO_TEST_FLAG", "yes")
    assert env_flag("VERL_SPECO_TEST_FLAG") is True

    monkeypatch.setenv("VERL_SPECO_TEST_FLAG", "eager")
    assert env_flag("VERL_SPECO_TEST_FLAG") is False
    assert npu_attn_mod._env_flag_enabled("VERL_SPECO_TEST_FLAG", default=True) is False

    monkeypatch.setenv("VERL_SPECO_TEST_FLAG", "auto")
    assert npu_attn_mod._env_flag_enabled("VERL_SPECO_TEST_FLAG", default=False) is True


@pytest.mark.parametrize("sliding_window", [None, 3])
def test_split_attention_preserves_anchor_at_context_end_without_document_ids(
    sliding_window,
) -> None:
    """Parity with dflash_attention_masks when document_ids is None and anchor == ctx_len."""
    torch.manual_seed(77)
    ctx_len = 8
    block_size = 3
    anchors = torch.tensor([[5, 8]], dtype=torch.long)
    keep = torch.tensor([[True, True]], dtype=torch.bool)
    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=sliding_window,
        document_ids=None,
    )
    assert spec.block_keep_mask.tolist() == [[True, True]]

    q = torch.randn(1, 6, 4, 16)
    kc = torch.randn(1, ctx_len, 2, 16)
    vc = torch.randn(1, ctx_len, 2, 16)
    kd = torch.randn(1, 6, 2, 16)
    vd = torch.randn(1, 6, 2, 16)
    scale = 1.0 / math.sqrt(16)

    out_split = dflash_split_attention(
        q, kc, vc, kd, vd, spec=spec, scale=scale, context_backend="eager_ref"
    )
    out_dense = _reference_dense_attention(
        q,
        kc,
        vc,
        kd,
        vd,
        anchors=anchors,
        keep=keep,
        block_size=block_size,
        sliding_window=sliding_window,
        document_ids=None,
        scale=scale,
    )
    torch.testing.assert_close(out_split, out_dense, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("enable_per_doc", [False, True])
@pytest.mark.parametrize("keep_oos", [True, False])
@pytest.mark.parametrize("oos_anchor", [-1, 12, 20])
def test_split_attention_out_of_range_anchor_with_documents_and_extra_doc_cols(
    enable_per_doc, keep_oos, oos_anchor
) -> None:
    """Parity with dflash_attention_masks for out-of-range anchors & document_ids[:, :ctx_len]."""
    torch.manual_seed(91)
    ctx_len = 12
    block_size = 2
    # Wider than ctx_len (simulating document_ids covering context + extra cols).
    docs = torch.tensor([[0] * 6 + [1] * 6 + [2, 2, 2]], dtype=torch.long)
    anchors = torch.tensor([[4, 10, oos_anchor]], dtype=torch.long)
    keep = torch.tensor([[True, True, keep_oos]], dtype=torch.bool)

    specs = build_dflash_split_attention_specs(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        windows=[4, None],
        document_ids=docs,
        enable_per_doc_context=enable_per_doc,
    )
    assert isinstance(specs, list) and len(specs) == 2
    spec = specs[1]
    assert spec.block_keep_mask.tolist() == [[True, True, False]]

    q = torch.randn(1, 6, 4, 16)
    kc = torch.randn(1, ctx_len, 2, 16)
    vc = torch.randn(1, ctx_len, 2, 16)
    kd = torch.randn(1, 6, 2, 16)
    vd = torch.randn(1, 6, 2, 16)
    scale = 1.0 / math.sqrt(16)

    out_split = dflash_split_attention(
        q, kc, vc, kd, vd, spec=spec, scale=scale, context_backend="eager_ref"
    )
    out_dense = _reference_dense_attention(
        q,
        kc,
        vc,
        kd,
        vd,
        anchors=anchors,
        keep=keep,
        block_size=block_size,
        sliding_window=None,
        document_ids=docs,
        scale=scale,
    )
    torch.testing.assert_close(out_split, out_dense, rtol=1e-5, atol=1e-5)


def test_split_spec_validates_inputs_and_extract_context_tensor_path(
    monkeypatch,
) -> None:
    anchors = torch.tensor([[0]], dtype=torch.long)
    keep = torch.tensor([[True]], dtype=torch.bool)
    with pytest.raises(ValueError, match="block_size"):
        build_dflash_split_attention_spec(
            anchor_positions=anchors, block_keep_mask=keep, ctx_len=2, block_size=0
        )
    with pytest.raises(ValueError, match="ctx_len"):
        build_dflash_split_attention_spec(
            anchor_positions=anchors, block_keep_mask=keep, ctx_len=-1, block_size=2
        )
    with pytest.raises(ValueError, match="document_ids"):
        build_dflash_split_attention_spec(
            anchor_positions=anchors,
            block_keep_mask=keep,
            ctx_len=4,
            block_size=2,
            document_ids=torch.zeros(1, 2, dtype=torch.long),
        )

    # Merged #215 Tensor path + #224 _resolve_linear_input_dtype compatibility.
    cfg = DFlashConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        target_hidden_size=32,
        num_target_layers=6,
        num_context_layers=3,
    )
    model = DFlashDraftModel(cfg).eval()
    per_layer = [
        torch.randn(1, 5, cfg.target_hidden_size) for _ in range(cfg.num_context_layers)
    ]
    concat_tensor = torch.cat(per_layer, dim=-1)
    torch.testing.assert_close(
        model.extract_context_feature(concat_tensor),
        model.extract_context_feature(per_layer),
        rtol=0.0,
        atol=0.0,
    )
    with pytest.raises(ValueError, match="Expected concatenated auxiliary hidden states"):
        model.extract_context_feature(concat_tensor[..., :-1])

    seen_dtypes: list[torch.dtype] = []
    monkeypatch.setattr(
        modeling_dflash,
        "_resolve_linear_input_dtype",
        lambda device, weight_dtype, input_dtype=None: (
            seen_dtypes.append(input_dtype) or weight_dtype
        ),
    )
    _ = model.extract_context_feature(concat_tensor.to(torch.bfloat16))
    assert seen_dtypes == [torch.bfloat16]

    # DSpineDraftModel overrides forward without split_attention_spec and must opt out.
    from verl_speco.models.dspine.modeling_dspine import DSpineDraftModel

    assert DSpineDraftModel._supports_dflash_split_attention is False
    assert (
        npu_attn_mod._model_declares_split_attention_support(
            object.__new__(DSpineDraftModel)
        )
        is False
    )
