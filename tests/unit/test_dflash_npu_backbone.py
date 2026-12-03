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

import math
from copy import deepcopy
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


@pytest.mark.parametrize("block_impl", ["bmm", "fa"])
@pytest.mark.parametrize("enable_per_doc", [False, True])
@pytest.mark.parametrize("sliding_window", [None, 5, 0])
@pytest.mark.parametrize("nq,nkv", [(8, 2), (4, 4)])
def test_split_attention_matches_dense_sdpa_packed_b1(
    block_impl: str,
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
        block_impl=block_impl,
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


def test_extract_context_feature_avoids_fp32_upcast_under_autocast() -> None:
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
    model = DFlashDraftModel(cfg)  # FP32 weights (DDP layout)
    seen_fc_input_dtypes: list[torch.dtype] = []

    def _hook(_mod, inputs):
        seen_fc_input_dtypes.append(inputs[0].dtype)

    handle = model.fc.register_forward_pre_hook(_hook)
    try:
        hiddens = [torch.randn(1, 8, 16, dtype=torch.bfloat16) for _ in range(2)]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ctx = model.extract_context_feature(hiddens)
        assert seen_fc_input_dtypes == [torch.bfloat16]
        assert torch.isfinite(ctx).all()
    finally:
        handle.remove()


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


@pytest.mark.parametrize("block_impl", ["bmm", "fa"])
@pytest.mark.parametrize("grad_tuple_len", [4, 5])
def test_mocked_torch_npu_fusion_attention_contract(
    monkeypatch, block_impl: str, grad_tuple_len: int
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
        block_impl=block_impl,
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

    expected_calls = 3 if block_impl == "fa" else 2
    assert len(fwd_calls) == expected_calls  # 2 active docs (+ 1 block FA if fa)
    assert len(bwd_calls) == expected_calls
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
    dsv4_like = SimpleNamespace(
        config=cfg
    )  # Does not declare _supports_dflash_split_attention

    npu_dev = SimpleNamespace(type="npu")
    cpu_dev = torch.device("cpu")

    assert should_use_dflash_split_attention(dflash, npu_dev) is True
    assert should_use_dflash_split_attention(dspark, npu_dev) is True
    assert should_use_dflash_split_attention(domino, npu_dev) is True
    assert should_use_dflash_split_attention(dsv4_like, npu_dev) is False
    assert should_use_dflash_split_attention(dflash, cpu_dev) is False

    monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_ATTENTION", "0")
    assert should_use_dflash_split_attention(dflash, npu_dev) is False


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
