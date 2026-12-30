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
"""CUDA parity checks against Tencent's DSpine2 Triton kernels.

These tests intentionally call the kernels shipped in the local Tencent
reference checkout. They are skipped on CPU-only development machines and
when the reference checkout is unavailable. A CUDA CI job can enable them
with ``DSPINE2_TENCENT_ROOT`` pointing at the DSpine checkout.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
import torch


_DEFAULT_ROOT = Path(r"D:\05_read\0502_dspine2\DSpine")
_ROOT = Path(os.environ.get("DSPINE2_TENCENT_ROOT", _DEFAULT_ROOT))
_KERNEL_FILE = _ROOT / "sglang_dspine" / "qwen4" / "kernels.py"


def _load_tencent_kernels():
    if not torch.cuda.is_available():
        pytest.skip("DSpine2 CUDA parity requires a CUDA device")
    if not _KERNEL_FILE.is_file():
        pytest.skip(f"Tencent DSpine2 kernel checkout is missing: {_KERNEL_FILE}")
    if importlib.util.find_spec("triton") is None:
        pytest.skip("DSpine2 CUDA parity requires Triton")
    spec = importlib.util.spec_from_file_location(
        "tencent_dspine2_qwen4_kernels", _KERNEL_FILE
    )
    if spec is None or spec.loader is None:
        pytest.fail(f"Could not import Tencent kernels from {_KERNEL_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bf16_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual.float(), expected.float(), atol=3e-2, rtol=3e-2)


def test_tencent_entry_rmsnorm_kernel_parity():
    """Check the fused five-context RMSNorm used before layer 0."""
    kernels = _load_tencent_kernels()
    device = torch.device("cuda")
    batch, hidden = 2, 2048
    eps = 1e-6
    torch.manual_seed(101)
    aux = torch.randn(batch, 5, hidden, device=device, dtype=torch.bfloat16)
    valid = torch.tensor([True, False], device=device)
    weights = torch.randn(5, hidden, device=device, dtype=torch.bfloat16)
    actual = torch.empty_like(aux)

    kernels._aux5_rmsnorm_kernel[(batch, 5)](
        aux, valid, weights, actual, eps, D=hidden, num_warps=8
    )
    expected = (
        aux.float()
        * torch.rsqrt(aux.float().square().mean(-1, keepdim=True) + eps)
        * weights.float()[None]
    )
    expected[~valid] = 0
    _bf16_close(actual, expected)


def test_tencent_entry_slot_kernel_parity():
    """Check the fused entry and seven-slot assembly kernels."""
    kernels = _load_tencent_kernels()
    device = torch.device("cuda")
    batch, hidden = 2, 2048
    eps = 1e-6
    torch.manual_seed(102)
    ea = torch.randn(batch, hidden, device=device, dtype=torch.bfloat16)
    hf = torch.randn_like(ea)
    valid = torch.tensor([True, False], device=device)
    mtp_ew, mtp_hw, si_ew, si_hw = [
        torch.randn(hidden, device=device, dtype=torch.bfloat16) for _ in range(4)
    ]
    mtp_cat = torch.empty(batch, 2 * hidden, device=device, dtype=torch.bfloat16)
    si_cat = torch.empty_like(mtp_cat)
    anc_rms = torch.empty(batch, device=device, dtype=torch.float32)
    kernels._entry_dual_eh_norm_kernel[(batch,)](
        ea,
        hf,
        valid,
        mtp_ew,
        mtp_hw,
        si_ew,
        si_hw,
        mtp_cat,
        si_cat,
        anc_rms,
        eps,
        D=hidden,
        num_warps=8,
    )
    ea_f, hf_f = ea.float(), hf.float()
    ea_inv = torch.rsqrt(ea_f.square().mean(-1, keepdim=True) + eps)
    hf_inv = torch.rsqrt(hf_f.square().mean(-1, keepdim=True) + eps)
    expected_mtp = torch.cat(
        (ea_f * ea_inv * mtp_ew.float(), hf_f * hf_inv * mtp_hw.float()), -1
    )
    expected_si = torch.cat(
        (ea_f * ea_inv * si_ew.float(), hf_f * hf_inv * si_hw.float()), -1
    )
    expected_mtp[~valid, hidden:] = 0
    expected_si[~valid, hidden:] = 0
    _bf16_close(mtp_cat, expected_mtp)
    _bf16_close(si_cat, expected_si)
    torch.testing.assert_close(
        anc_rms, ea_f.square().mean(-1).clamp_min(1e-6).sqrt(), atol=1e-5, rtol=1e-5
    )

    tail = 7
    mtp_delta = torch.randn_like(ea)
    tail_delta = torch.randn(batch, 6, hidden, device=device, dtype=torch.bfloat16)
    slot_embed = torch.randn(6, hidden, device=device, dtype=torch.bfloat16)
    ctx0 = torch.randn_like(ea)
    in_norm = torch.randn(hidden, device=device, dtype=torch.bfloat16)
    h_out = torch.empty(batch, tail, hidden, device=device, dtype=torch.bfloat16)
    hn_out = torch.empty_like(h_out)
    kernels._slot_init_assemble_with_ctx0_kernel[(batch, tail)](
        ea,
        mtp_delta,
        tail_delta,
        slot_embed,
        anc_rms,
        valid,
        ctx0,
        in_norm,
        h_out,
        hn_out,
        eps,
        D=hidden,
        num_warps=8,
    )
    expected_h = torch.empty_like(h_out, dtype=torch.float32)
    expected_h[:, 0] = ea.float() + mtp_delta.float() * valid[:, None]
    expected_h[:, 1:] = anc_rms[:, None, None] * (
        slot_embed[None] + tail_delta.float() * valid[:, None, None]
    )
    expected_h += ctx0[:, None] * valid[:, None, None]
    expected_hn = (
        expected_h
        * torch.rsqrt(expected_h.square().mean(-1, keepdim=True) + eps)
        * in_norm.float()
    )
    _bf16_close(h_out, expected_h)
    _bf16_close(hn_out, expected_hn)


def test_tencent_qsa_qkv_prep_kernel_parity():
    """Check the per-layer QSA QKV/RoPE preparation kernel."""
    kernels = _load_tencent_kernels()
    device = torch.device("cuda")
    batch = 1
    q_heads, kv_heads, group, head_dim = 16, 2, 8, 256
    rows = batch * 7
    eps = 1e-6
    torch.manual_seed(103)
    q_in = torch.randn(
        rows, q_heads * 2 * head_dim, device=device, dtype=torch.bfloat16
    )
    kv_in = torch.randn(
        rows, kv_heads * 2 * head_dim, device=device, dtype=torch.bfloat16
    )
    positions = torch.tensor([37], device=device, dtype=torch.int64)
    inv_freq = torch.rand(32, device=device, dtype=torch.float32) * 0.01
    q_norm = torch.rand(head_dim, device=device, dtype=torch.float32) + 0.5
    q_scale = torch.rand(q_heads, head_dim, device=device, dtype=torch.float32) + 0.5
    k_norm = torch.rand(head_dim, device=device, dtype=torch.float32) + 0.5
    q_out = torch.empty(
        batch, kv_heads, 7 * group, head_dim, device=device, dtype=torch.bfloat16
    )
    k_out = torch.empty(
        batch, kv_heads, 7, head_dim, device=device, dtype=torch.bfloat16
    )
    v_out = torch.empty_like(k_out)
    kernels._qsa_qkv_exact_prep_kernel[(rows, q_heads + kv_heads)](
        q_in,
        kv_in,
        positions,
        inv_freq,
        q_norm,
        q_scale,
        k_norm,
        q_out,
        k_out,
        v_out,
        q_in.stride(0),
        kv_in.stride(0),
        0,
        eps,
        N_QH=q_heads,
        N_KVH=kv_heads,
        G_PER_KV=group,
        M_GRP=7 * group,
    )
    # The kernel writes the first 64 rotary coordinates after the normalized
    # values, so reproduce its BF16 rounding order explicitly.
    for row in range(rows):
        req, slot = divmod(row, 7)
        angle = positions[req].float() + slot
        cos_v, sin_v = torch.cos(angle * inv_freq), torch.sin(angle * inv_freq)
        for qh in range(q_heads):
            qf = q_in[row, qh * 512 : (qh + 1) * 512].float()[:head_dim]
            q_inv = torch.rsqrt(qf.square().mean() + eps)
            qn = (qf * q_inv * q_norm).to(torch.bfloat16)
            qn = qn * q_scale[qh].to(torch.bfloat16)
            x1 = (qf[:32] * q_inv * q_norm[:32]).to(torch.bfloat16).float()
            x2 = (qf[32:64] * q_inv * q_norm[32:64]).to(torch.bfloat16).float()
            qn[:32] = (x1 * cos_v - x2 * sin_v).to(torch.bfloat16) * q_scale[
                qh, :32
            ].to(torch.bfloat16)
            qn[32:64] = (x2 * cos_v + x1 * sin_v).to(torch.bfloat16) * q_scale[
                qh, 32:64
            ].to(torch.bfloat16)
            kvh, gsub = divmod(qh, group)
            _bf16_close(q_out[req, kvh, slot * group + gsub], qn)
        for kvh in range(kv_heads):
            kf = kv_in[row, kvh * head_dim : (kvh + 1) * head_dim].float()
            vf = kv_in[
                row,
                kv_heads * head_dim + kvh * head_dim : kv_heads * head_dim
                + (kvh + 1) * head_dim,
            ]
            k_inv = torch.rsqrt(kf.square().mean() + eps)
            kn = (kf * k_inv * k_norm).to(torch.bfloat16)
            x1 = (kf[:32] * k_inv * k_norm[:32]).to(torch.bfloat16).float()
            x2 = (kf[32:64] * k_inv * k_norm[32:64]).to(torch.bfloat16).float()
            kn[:32] = (x1 * cos_v - x2 * sin_v).to(torch.bfloat16)
            kn[32:64] = (x2 * cos_v + x1 * sin_v).to(torch.bfloat16)
            _bf16_close(k_out[req, kvh, slot], kn)
            _bf16_close(v_out[req, kvh, slot], vf)


def test_tencent_gdn_conv_prep_kernel_parity():
    """Check the per-layer GDN convolution, WY feature and gate preparation."""
    kernels = _load_tencent_kernels()
    device = torch.device("cuda")
    batch, q_heads, v_heads, head_dim = 1, 16, 32, 128
    k_dim, v_dim = q_heads * head_dim, v_heads * head_dim
    kv_width = k_dim + 2 * v_dim + 2 * v_heads
    bnd_width = 2 * k_dim + v_dim
    torch.manual_seed(104)
    q_draft = torch.randn(batch, 7, k_dim, device=device, dtype=torch.bfloat16)
    kvzab = torch.randn(batch, 7, kv_width, device=device, dtype=torch.bfloat16)
    qkv_bnd = torch.randn(batch, 3, bnd_width, device=device, dtype=torch.bfloat16)
    bnd_valid = torch.ones(batch, 3, device=device, dtype=torch.bool)
    conv_w = torch.randn(
        2 * q_heads * head_dim + v_dim, 4, device=device, dtype=torch.bfloat16
    )
    dt_bias = torch.randn(v_heads, device=device, dtype=torch.float32)
    a_log = torch.randn(v_heads, device=device, dtype=torch.float32)
    q_out = torch.empty(batch, v_heads, 7, head_dim, device=device, dtype=torch.float32)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    g_out = torch.empty(batch, v_heads, 7, device=device, dtype=torch.float32)
    beta_out = torch.empty_like(g_out)
    kernels._gdn_conv4_silu_l2norm_prep_kernel[(batch, v_heads)](
        q_draft,
        kvzab,
        qkv_bnd,
        bnd_valid,
        conv_w,
        dt_bias,
        a_log,
        q_out,
        k_out,
        v_out,
        g_out,
        beta_out,
        q_draft.stride(1),
        kvzab.stride(1),
        qkv_bnd.stride(1),
        0,
        IS_WY=True,
        N_HV=v_heads,
        N_HK=q_heads,
    )

    for hv in range(v_heads):
        hk = hv // 2
        q_col = hk * head_dim
        q_w = conv_w[q_col : q_col + head_dim].float()
        q_hist = [qkv_bnd[0, i, q_col : q_col + head_dim].float() for i in range(3)]
        k_col = k_dim + hk * head_dim
        v_col = 2 * k_dim + hv * head_dim
        k_w = conv_w[k_col : k_col + head_dim].float()
        v_w = conv_w[v_col : v_col + head_dim].float()
        k_hist = [qkv_bnd[0, i, k_col : k_col + head_dim].float() for i in range(3)]
        v_hist = [qkv_bnd[0, i, v_col : v_col + head_dim].float() for i in range(3)]
        for slot in range(7):
            q_cur = q_draft[0, slot, q_col : q_col + head_dim].float()
            qc = (
                q_w[:, 3] * q_cur
                + q_w[:, 2] * q_hist[2]
                + q_w[:, 1] * q_hist[1]
                + q_w[:, 0] * q_hist[0]
            )
            q_silu = qc * torch.sigmoid(qc)
            expected_q = q_silu * torch.rsqrt(q_silu.square().sum() + 1e-6)
            _bf16_close(q_out[0, hv, slot], expected_q)
            k_cur = kvzab[0, slot, k_col : k_col + head_dim].float()
            kc = (
                k_w[:, 3] * k_cur
                + k_w[:, 2] * k_hist[2]
                + k_w[:, 1] * k_hist[1]
                + k_w[:, 0] * k_hist[0]
            )
            k_silu = kc * torch.sigmoid(kc)
            expected_k = k_silu * torch.rsqrt(k_silu.square().sum() + 1e-6)
            v_cur = kvzab[0, slot, v_col : v_col + head_dim].float()
            vc = (
                v_w[:, 3] * v_cur
                + v_w[:, 2] * v_hist[2]
                + v_w[:, 1] * v_hist[1]
                + v_w[:, 0] * v_hist[0]
            )
            _bf16_close(k_out[0, hv, slot], expected_k)
            _bf16_close(v_out[0, hv, slot], vc * torch.sigmoid(vc))
            a = kvzab[0, slot, 3 * k_dim + 2 * v_dim + hv].float()
            b = kvzab[0, slot, 3 * k_dim + 2 * v_dim + v_heads + hv].float()
            torch.testing.assert_close(
                g_out[0, hv, slot],
                -torch.exp(a_log[hv]) * torch.nn.functional.softplus(a + dt_bias[hv]),
                atol=3e-5,
                rtol=3e-5,
            )
            torch.testing.assert_close(
                beta_out[0, hv, slot], torch.sigmoid(b), atol=3e-5, rtol=3e-5
            )
            q_hist = [q_hist[1], q_hist[2], q_cur]
            k_hist = [k_hist[1], k_hist[2], k_cur]
            v_hist = [v_hist[1], v_hist[2], v_cur]
