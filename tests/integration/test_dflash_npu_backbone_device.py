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

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from verl_speco.models.dflash import (  # noqa: E402
    DFlashConfig,
    DFlashDraftModel,
    DFlashRMSNorm,
    build_dflash_split_attention_spec,
    build_dflash_split_attention_specs,
    dflash_split_attention,
)
from verl_speco.models.dflash.npu_attention import (  # noqa: E402
    apply_dflash_rotary_emb,
    dflash_fuse_kv_input_enabled,
    npu_split_attention_available,
)


def _require_npu_device() -> torch.device:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("Ascend NPU (torch_npu) is unavailable")
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("Ascend NPU device is unavailable")
    if not npu_split_attention_available():
        pytest.skip("NPU split attention kernels are unavailable or disabled")
    return torch.device("npu:0")


def _dense_mask(
    anchors: torch.Tensor,
    keep: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None,
    document_ids: torch.Tensor | None,
) -> torch.Tensor:
    bsz, num_blocks = anchors.shape
    device = anchors.device
    draft_len = num_blocks * block_size
    q_idx = torch.arange(draft_len, device=device)
    q_blk = q_idx // block_size
    q_anc = anchors.index_select(1, q_blk)
    q_val = keep.index_select(1, q_blk)

    c_idx = torch.arange(ctx_len, device=device)
    c_ok = c_idx.view(1, 1, ctx_len) < q_anc.unsqueeze(-1)
    if sliding_window is not None:
        c_ok = c_ok & (
            c_idx.view(1, 1, ctx_len) >= (q_anc - sliding_window).unsqueeze(-1)
        )
    if document_ids is not None:
        q_doc = torch.gather(document_ids, 1, q_anc.clamp(min=0, max=ctx_len - 1))
        c_ok = (
            c_ok
            & (document_ids.unsqueeze(1) == q_doc.unsqueeze(-1))
            & (document_ids.unsqueeze(1) >= 0)
        )

    d_blk = torch.arange(draft_len, device=device) // block_size
    d_ok = (q_blk.view(1, draft_len, 1) == d_blk.view(1, 1, draft_len)).expand(
        bsz, -1, -1
    )
    allowed = torch.cat([c_ok, d_ok], dim=-1)
    total_len = ctx_len + draft_len
    k_idx = torch.arange(total_len, device=device)
    safe_self = k_idx.view(1, 1, total_len) == (ctx_len + q_idx).view(1, draft_len, 1)
    allowed = torch.where(q_val.unsqueeze(-1), allowed, safe_self)
    return allowed.unsqueeze(1)


def _cos_and_rel(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    b_norm = float(bf.norm().item())
    if b_norm == 0.0:
        return (1.0, 0.0) if float(af.norm().item()) == 0.0 else (0.0, float("inf"))
    rel = float((af - bf).norm().item()) / b_norm
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), eps=1e-12).item())
    return cos, rel


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("per_doc", [False, True])
@pytest.mark.parametrize("sliding_window", [None, 32])
def test_npu_split_attention_matches_dense_sdpa_forward_and_backward(
    dtype: torch.dtype, per_doc: bool, sliding_window: int | None
) -> None:
    """Verify real Ascend npu_fusion_attention[_grad] split path matches dense SDPA."""
    device = _require_npu_device()
    torch.manual_seed(11)

    ctx_len = 96
    block_size = 8
    nq, nkv, head_dim = 8, 2, 128
    groups = nq // nkv
    scale = 1.0 / math.sqrt(head_dim)

    # 3 packed documents with trailing -1 padding, doc-start empty-context anchors, and a dummy block.
    doc_ids = torch.full((1, ctx_len), -1, dtype=torch.long, device=device)
    doc_ids[0, 0:30] = 0
    doc_ids[0, 30:62] = 1
    doc_ids[0, 62:92] = 2
    anchors = torch.tensor(
        [[0, 12, 22, 30, 48, 62, 80, 0]], dtype=torch.long, device=device
    )
    keep = torch.tensor(
        [[True, True, True, True, True, True, True, False]],
        dtype=torch.bool,
        device=device,
    )
    draft_len = anchors.shape[1] * block_size

    q_init = (torch.randn(1, draft_len, nq, head_dim, device=device) * 0.3).to(dtype)
    kc_init = (torch.randn(1, ctx_len, nkv, head_dim, device=device) * 0.3).to(dtype)
    vc_init = (torch.randn(1, ctx_len, nkv, head_dim, device=device) * 0.3).to(dtype)
    kd_init = (torch.randn(1, draft_len, nkv, head_dim, device=device) * 0.3).to(dtype)
    vd_init = (torch.randn(1, draft_len, nkv, head_dim, device=device) * 0.3).to(dtype)
    grad_out = (torch.randn(1, draft_len, nq, head_dim, device=device) * 0.3).to(dtype)

    # Dense SDPA reference.
    dense_mask = _dense_mask(
        anchors, keep, ctx_len, block_size, sliding_window, doc_ids
    )
    q_ref = q_init.clone().requires_grad_(True)
    kc_ref = kc_init.clone().requires_grad_(True)
    vc_ref = vc_init.clone().requires_grad_(True)
    kd_ref = kd_init.clone().requires_grad_(True)
    vd_ref = vd_init.clone().requires_grad_(True)
    k_all = (
        torch.cat([kc_ref, kd_ref], dim=1)
        .transpose(1, 2)
        .repeat_interleave(groups, dim=1)
    )
    v_all = (
        torch.cat([vc_ref, vd_ref], dim=1)
        .transpose(1, 2)
        .repeat_interleave(groups, dim=1)
    )
    out_ref = F.scaled_dot_product_attention(
        q_ref.transpose(1, 2), k_all, v_all, attn_mask=dense_mask, scale=scale
    ).transpose(1, 2)
    out_ref.backward(grad_out)

    # Split NPU attention path (context_backend="auto" resolves to "npu" on NPU).
    spec = build_dflash_split_attention_spec(
        anchor_positions=anchors,
        block_keep_mask=keep,
        ctx_len=ctx_len,
        block_size=block_size,
        sliding_window=sliding_window,
        document_ids=doc_ids,
        enable_per_doc_context=per_doc,
    )
    if per_doc:
        assert spec.doc_slices is not None and len(spec.doc_slices) == 3

    q = q_init.clone().requires_grad_(True)
    kc = kc_init.clone().requires_grad_(True)
    vc = vc_init.clone().requires_grad_(True)
    kd = kd_init.clone().requires_grad_(True)
    vd = vd_init.clone().requires_grad_(True)
    out = dflash_split_attention(
        q, kc, vc, kd, vd, spec=spec, scale=scale, context_backend="auto"
    )
    out.backward(grad_out)

    assert out.dtype == dtype
    max_rel = 1e-3 if dtype == torch.float32 else 2e-2
    min_cos = 0.9999 if dtype == torch.float32 else 0.999
    for label, got, ref in (
        ("out", out, out_ref),
        ("dQ", q.grad, q_ref.grad),
        ("dK_ctx", kc.grad, kc_ref.grad),
        ("dV_ctx", vc.grad, vc_ref.grad),
        ("dK_draft", kd.grad, kd_ref.grad),
        ("dV_draft", vd.grad, vd_ref.grad),
    ):
        assert got is not None and ref is not None
        assert torch.isfinite(got).all(), f"{label} non-finite"
        cos, rel = _cos_and_rel(got, ref)
        assert cos >= min_cos, f"{label} cos={cos:.6f} < {min_cos}"
        assert rel <= max_rel, f"{label} rel={rel:.3e} > {max_rel}"


def test_npu_rms_norm_and_rotary_mul_match_eager_forward_and_backward(
    monkeypatch,
) -> None:
    """Verify real npu_rms_norm and npu_rotary_mul (plus BS1D B>=S fallback) match eager."""
    device = _require_npu_device()
    torch.manual_seed(23)

    # 1) DFlashRMSNorm on DDP mixed-precision (bf16/fp16, fp32) and FSDP2 (bf16, bf16) pairs.
    for x_dtype, w_dtype in (
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ):
        x_base = torch.randn(2, 16, 128, device=device, dtype=x_dtype)
        grad_out = torch.randn(2, 16, 128, device=device, dtype=x_dtype)
        w_init = torch.randn(128, device=device, dtype=w_dtype)

        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_RMS_NORM", "0")
        norm_eager = DFlashRMSNorm(128).to(device=device, dtype=w_dtype)
        norm_eager.weight.data.copy_(w_init)
        x_e = x_base.clone().requires_grad_(True)
        y_e = norm_eager(x_e)
        y_e.backward(grad_out.to(y_e.dtype))

        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_RMS_NORM", "1")
        norm_npu = DFlashRMSNorm(128).to(device=device, dtype=w_dtype)
        norm_npu.weight.data.copy_(w_init)
        x_n = x_base.clone().requires_grad_(True)
        y_n = norm_npu(x_n)
        y_n.backward(grad_out.to(y_n.dtype))

        cos_y, rel_y = _cos_and_rel(y_n, y_e)
        cos_dx, rel_dx = _cos_and_rel(x_n.grad, x_e.grad)
        cos_dw, rel_dw = _cos_and_rel(norm_npu.weight.grad, norm_eager.weight.grad)
        assert cos_y >= 0.9999 and rel_y <= 2e-2
        assert cos_dx >= 0.9995 and rel_dx <= 3e-2
        assert cos_dw >= 0.9995 and rel_dw <= 3e-2

    # 2) apply_dflash_rotary_emb: valid BS1D (B < S) fused path AND short-seq B >= S fallback.
    for bsz, seq_len in ((1, 32), (4, 2)):
        x_base = torch.randn(bsz, seq_len, 8, 128, device=device, dtype=torch.bfloat16)
        angles = torch.randn(bsz, seq_len, 1, 128, device=device, dtype=torch.float32)
        cos = angles.cos().to(torch.bfloat16)
        sin = angles.sin().to(torch.bfloat16)
        grad_out = torch.randn_like(x_base)

        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_ROPE", "0")
        x_e = x_base.clone().requires_grad_(True)
        y_e = apply_dflash_rotary_emb(x_e, cos, sin)
        y_e.backward(grad_out)

        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_ROPE", "1")
        x_n = x_base.clone().requires_grad_(True)
        y_n = apply_dflash_rotary_emb(x_n, cos, sin)
        y_n.backward(grad_out)

        cos_y, rel_y = _cos_and_rel(y_n, y_e)
        cos_dx, rel_dx = _cos_and_rel(x_n.grad, x_e.grad)
        assert cos_y >= 0.9999 and rel_y <= 2e-2
        assert cos_dx >= 0.9999 and rel_dx <= 2e-2


def _draft_config() -> DFlashConfig:
    return DFlashConfig(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        num_target_layers=12,
        num_context_layers=2,
        target_hidden_size=512,
        target_num_hidden_layers=12,
        target_layer_ids=[2, 8],
    )


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_npu_extract_context_feature_autocast(weight_dtype: torch.dtype) -> None:
    device = _require_npu_device()
    torch.manual_seed(41)
    cfg = _draft_config()
    model = DFlashDraftModel(cfg).to(device)
    model.fc.to(weight_dtype)
    input_dtype = torch.bfloat16 if weight_dtype == torch.float32 else torch.float32
    hiddens = [
        torch.randn(1, 8, cfg.hidden_size, dtype=input_dtype, device=device)
        for _ in range(cfg.num_context_layers)
    ]
    hiddens[0][0, 0, 0] = 1.00395
    for hidden in hiddens:
        hidden.requires_grad_()

    seen: list[torch.Tensor] = []
    with torch.amp.autocast(device.type, dtype=torch.bfloat16):
        with model.fc.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
            actual = model.extract_context_feature(hiddens)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16):
        eager_input = torch.cat(hiddens, dim=-1).to(weight_dtype)
        expected = model.hidden_norm(model.fc(eager_input))

    if weight_dtype == torch.float16:
        assert seen[0].dtype == torch.float16
        assert seen[0][0, 0, 0].bfloat16().item() == 1.0
        assert hiddens[0][0, 0, 0].bfloat16().item() == 1.0078125
    else:
        assert seen[0].dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = [*hiddens, model.fc.weight, model.hidden_norm.weight]
    grad = torch.randn_like(expected)
    actual_grads = torch.autograd.grad(actual, inputs, grad)
    expected_grads = torch.autograd.grad(expected, inputs, grad)
    torch.testing.assert_close(actual_grads[:-1], expected_grads[:-1], rtol=0, atol=0)
    # Ascend aclnnRmsNormGrad uses a nondeterministic atomic FP32 reduction for dgamma.
    torch.testing.assert_close(
        actual_grads[-1], expected_grads[-1], rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("fuse_kv", [False, True])
@pytest.mark.parametrize("precision_mode", ["fp32_autocast_bf16", "bf16"])
@pytest.mark.parametrize("per_doc", [False, True])
def test_npu_full_dflash_draft_model_split_matches_eager(
    monkeypatch: pytest.MonkeyPatch, precision_mode: str, per_doc: bool, fuse_kv: bool
) -> None:
    """Verify full multi-layer DFlashDraftModel on Ascend NPU matches eager dense SDPA."""
    device = _require_npu_device()
    torch.manual_seed(37)

    monkeypatch.delenv("VERL_SPECO_DFLASH_FUSE_KV_INPUT", raising=False)
    assert not dflash_fuse_kv_input_enabled(device)
    cfg = _draft_config()
    base_model = DFlashDraftModel(cfg)
    use_autocast = precision_mode == "fp32_autocast_bf16"
    if precision_mode == "bf16":
        base_model = base_model.to(torch.bfloat16)

    ctx_len = 96
    block_size = 8
    doc_ids = torch.full((1, ctx_len), -1, dtype=torch.long, device=device)
    doc_ids[0, 0:32] = 0
    doc_ids[0, 32:64] = 1
    doc_ids[0, 64:92] = 2
    anchors = torch.tensor(
        [[0, 16, 32, 48, 64, 80, 0]], dtype=torch.long, device=device
    )
    keep = torch.tensor(
        [[True, True, True, True, True, True, False]], dtype=torch.bool, device=device
    )
    draft_len = anchors.shape[1] * block_size
    ctx_pos = torch.arange(ctx_len, device=device).unsqueeze(0)
    draft_pos = (
        anchors.unsqueeze(-1) + torch.arange(block_size, device=device).view(1, 1, -1)
    ).view(1, draft_len)
    hidden_list = [
        torch.randn(1, ctx_len, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        for _ in range(cfg.num_context_layers)
    ]
    noise_emb = torch.randn(
        1, draft_len, cfg.hidden_size, device=device, dtype=torch.bfloat16
    )
    grad_out = torch.randn(
        1, draft_len, cfg.hidden_size, device=device, dtype=torch.bfloat16
    )

    def _run(use_npu_fast: bool):
        val = "1" if use_npu_fast else "0"
        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_ATTENTION", val)
        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_RMS_NORM", val)
        monkeypatch.setenv("VERL_SPECO_DFLASH_NPU_ROPE", val)
        enable_fusion = use_npu_fast and fuse_kv
        monkeypatch.setenv(
            "VERL_SPECO_DFLASH_FUSE_KV_INPUT", "1" if enable_fusion else "0"
        )
        assert dflash_fuse_kv_input_enabled(device) == enable_fusion
        monkeypatch.setenv(
            "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT",
            "1" if (use_npu_fast and per_doc) else "0",
        )
        model = deepcopy(base_model).to(device)
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast
        ):
            ctx_feat = model.extract_context_feature(hidden_list)
            if use_npu_fast:
                spec = build_dflash_split_attention_specs(
                    anchor_positions=anchors,
                    block_keep_mask=keep,
                    ctx_len=ctx_len,
                    block_size=block_size,
                    windows=[None, None],
                    document_ids=doc_ids,
                    enable_per_doc_context=per_doc,
                )
                out = model(
                    draft_input_ids=None,
                    context_feature=ctx_feat,
                    draft_position_ids=draft_pos,
                    context_position_ids=ctx_pos,
                    split_attention_spec=spec,
                    noise_embedding=noise_emb,
                )
            else:
                dense_mask = _dense_mask(
                    anchors, keep, ctx_len, block_size, None, doc_ids
                )
                out = model(
                    draft_input_ids=None,
                    context_feature=ctx_feat,
                    draft_position_ids=draft_pos,
                    context_position_ids=ctx_pos,
                    dense_attention_mask=dense_mask,
                    noise_embedding=noise_emb,
                )
        (out * grad_out.to(out.dtype)).mean().backward()
        grads = {
            k: p.grad.detach().clone()
            for k, p in model.named_parameters()
            if p.grad is not None
        }
        return out.detach(), grads

    out_ref, grads_ref = _run(use_npu_fast=False)
    out_npu, grads_npu = _run(use_npu_fast=True)

    assert torch.isfinite(out_npu).all()
    out_cos, out_rel = _cos_and_rel(out_npu, out_ref)
    assert out_cos >= 0.999 and out_rel <= 3e-2
    assert set(grads_npu.keys()) == set(grads_ref.keys())
    for name in grads_ref:
        assert torch.isfinite(grads_npu[name]).all(), f"non-finite grad {name}"
        g_cos, g_rel = _cos_and_rel(grads_npu[name], grads_ref[name])
        assert g_cos >= 0.995, f"{name} grad cos={g_cos:.6f}"
        assert g_rel <= 8e-2, f"{name} grad rel={g_rel:.3e}"
