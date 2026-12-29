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
"""Pure-CPU regression tests for DSV4 runtime hardening."""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")

from verl_speco.models.dsv4_dspark.backbone.hyper import place  # noqa: E402
from verl_speco.models.dsv4_dspark.backbone.rotary import (  # noqa: E402
    precompute_freqs_cis,
)


def _ref_mhc_post(
    out: torch.Tensor,
    streams: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    compute_dtype = torch.promote_types(comb.dtype, streams.dtype)
    if compute_dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    # Independent broadcast-sum reference (no einsum/autocast).
    comb_ref = comb.to(dtype=compute_dtype).unsqueeze(-1)
    streams_ref = streams.to(dtype=compute_dtype).unsqueeze(-2)
    mixed = torch.sum(comb_ref * streams_ref, dim=-3)
    placed = (
        post.to(dtype=compute_dtype).unsqueeze(-1)
        * out.to(dtype=compute_dtype).unsqueeze(-2)
    )
    return (mixed + placed).type_as(out)


def test_place_matches_serving_post_reference() -> None:
    torch.manual_seed(4)
    batch, seq, hc, hidden = 2, 3, 4, 24
    out = torch.randn(batch, seq, hidden)
    streams = torch.randn(batch, seq, hc, hidden)
    post = torch.rand(batch, seq, hc) * 2.0
    comb = torch.softmax(torch.randn(batch, seq, hc, hc) * 3.0, dim=-1)
    assert not torch.allclose(comb, comb.transpose(-1, -2))

    placed = place(out, streams, post, comb)
    reference = _ref_mhc_post(out, streams, post, comb)
    torch.testing.assert_close(placed, reference, atol=1e-5, rtol=1e-5)

    placed3 = place(out[0], streams[0], post[0], comb[0])
    reference3 = _ref_mhc_post(out[0], streams[0], post[0], comb[0])
    torch.testing.assert_close(placed3, reference3, atol=1e-5, rtol=1e-5)


def test_place_equivalent_to_legacy_broadcast_on_production_layout() -> None:
    torch.manual_seed(9)
    batch, seq, hc, hidden = 2, 3, 4, 16
    streams = torch.randn(batch, seq, hc, hidden)
    comb = torch.softmax(torch.randn(batch, seq, hc, hc) * 3.0, dim=-1)

    legacy = torch.sum(comb.unsqueeze(-1) * streams.unsqueeze(-2), dim=2)
    explicit = torch.einsum("...ij,...ih->...jh", comb, streams)
    torch.testing.assert_close(explicit, legacy, atol=1e-5, rtol=1e-5)


def test_rope_table_cache_is_bounded() -> None:
    assert precompute_freqs_cis.cache_info().maxsize == 2


def test_place_backward_matches_serving_reference() -> None:
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(11)
        batch, seq, hc, hidden = 2, 3, 4, 16
        out = torch.randn(batch, seq, hidden, dtype=dtype, requires_grad=True)
        streams = torch.randn(batch, seq, hc, hidden, dtype=dtype, requires_grad=True)
        post = torch.rand(batch, seq, hc, dtype=torch.float32, requires_grad=True) * 2.0
        comb = torch.softmax(
            torch.randn(batch, seq, hc, hc, dtype=torch.float32) * 2.0, dim=-1
        ).requires_grad_(True)
        grad_out = torch.randn(batch, seq, hc, hidden, dtype=dtype)

        placed = place(out, streams, post, comb)
        ref = _ref_mhc_post(out, streams, post, comb)
        torch.testing.assert_close(placed, ref, atol=1e-5, rtol=1e-5)

        grads = torch.autograd.grad(
            (placed * grad_out).sum(), (out, streams, post, comb)
        )
        ref_grads = torch.autograd.grad(
            (ref * grad_out).sum(), (out, streams, post, comb)
        )
        for actual, expected in zip(grads, ref_grads):
            torch.testing.assert_close(
                actual.float(), expected.float(), atol=1e-5, rtol=1e-5
            )


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_place_matches_broadcast_sum_under_bf16_autocast(dtype) -> None:
    torch.manual_seed(17)
    batch, seq, hc, hidden = 2, 3, 4, 16
    out = torch.randn(batch, seq, hidden, dtype=dtype, requires_grad=True)
    streams = torch.randn(batch, seq, hc, hidden, dtype=dtype, requires_grad=True)
    post = torch.rand(batch, seq, hc, requires_grad=True) * 2.0
    comb = torch.softmax(
        torch.randn(batch, seq, hc, hc) * 3.0, dim=-1
    ).requires_grad_(True)
    grad_out = torch.randn(batch, seq, hc, hidden, dtype=dtype)

    with torch.autocast(
        device_type=out.device.type, dtype=torch.bfloat16
    ):
        placed = place(out, streams, post, comb)
        grads = torch.autograd.grad(
            (placed * grad_out).sum(), (out, streams, post, comb)
        )
    with torch.autocast(device_type=out.device.type, enabled=False):
        ref = _ref_mhc_post(out, streams, post, comb)
    ref_grads = torch.autograd.grad(
        (ref * grad_out).sum(), (out, streams, post, comb)
    )

    assert placed.dtype == dtype
    torch.testing.assert_close(
        placed.float(), ref.float(), atol=1e-4, rtol=1e-4
    )
    for actual, expected in zip(grads, ref_grads):
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=1e-4, rtol=1e-4
        )


def test_place_preserves_float64_precision() -> None:
    torch.manual_seed(12)
    batch, seq, hc, hidden = 2, 3, 4, 8
    out = torch.randn(batch, seq, hidden, dtype=torch.float64)
    streams = torch.randn(batch, seq, hc, hidden, dtype=torch.float64)
    post = torch.rand(batch, seq, hc, dtype=torch.float64) * 2.0
    comb = torch.softmax(torch.randn(batch, seq, hc, hc), dim=-1).to(torch.float32)

    actual = place(out, streams, post, comb)
    reference = post.unsqueeze(-1) * out.unsqueeze(-2) + torch.einsum(
        "...ij,...ih->...jh", comb.double(), streams.double()
    )
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)


def test_moe_all_to_all_backward_warns_and_sanitizes_nonfinite(
    monkeypatch, caplog
) -> None:
    from verl_speco.models.dsv4_dspark.backbone import moe_ep

    monkeypatch.setattr(moe_ep, "_nonfinite_grad_events", 0)

    def fake_all_to_all(output, source, out_splits, in_splits, group=None):
        output.copy_(source)

    monkeypatch.setattr(moe_ep.dist, "all_to_all_single", fake_all_to_all)

    class Ctx:
        in_splits = [2]
        out_splits = [2]
        group = None

    grad = torch.tensor([[float("nan"), 1.0], [float("inf"), 2.0]])
    with caplog.at_level(
        logging.WARNING, logger="verl_speco.models.dsv4_dspark.backbone.moe_ep"
    ):
        gx, *_ = moe_ep._AllToAll.backward(Ctx(), grad)

    assert torch.isfinite(gx).all()
    messages = [record.getMessage() for record in caplog.records]
    assert sum("non-finite gradients" in message for message in messages) == 1


def test_rope_cache_is_bounded_and_recomputes_after_eviction() -> None:
    import math

    precompute_freqs_cis.cache_clear()
    first = precompute_freqs_cis(8, 4, 0, 10000.0, 1.0, 32.0, 1.0, "cpu")
    precompute_freqs_cis(8, 5, 0, 10000.0, 1.0, 32.0, 1.0, "cpu")
    precompute_freqs_cis(8, 6, 0, 10000.0, 1.0, 32.0, 1.0, "cpu")
    assert precompute_freqs_cis.cache_info().currsize <= 2
    again = precompute_freqs_cis(8, 4, 0, 10000.0, 1.0, 32.0, 1.0, "cpu")
    torch.testing.assert_close(again, first)

    dim, seqlen, base = 8, 4, 10000.0
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    expected = torch.polar(torch.ones_like(angles), angles)
    torch.testing.assert_close(first, expected, atol=1e-6, rtol=1e-6)
    assert math.isfinite(float(first.real.abs().max()))


def test_grouped_matmul_debug_gate_reports_nonfinite_grads(monkeypatch, caplog) -> None:
    import sys
    from types import SimpleNamespace

    from verl_speco.models.dsv4_dspark.backbone import moe_grouped_gemm

    monkeypatch.setattr(moe_grouped_gemm, "_MOE_BUCKET", 4)
    monkeypatch.setattr(moe_grouped_gemm, "_nonfinite_grad_events", 0)

    def fake_grouped_matmul(inputs, weights, **kwargs):
        if kwargs.get("split_item") == 2:
            return [torch.full((2 * 4 * 8,), float("nan"))]
        return [torch.full((inputs[0].shape[0], 4), float("nan"))]

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(npu_grouped_matmul=fake_grouped_matmul),
    )

    x = torch.zeros(3, 4)
    weight = torch.zeros(2, 4, 8)
    group_list = torch.tensor([1, 3], dtype=torch.int64)
    grad = torch.tensor([[float("nan"), 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]] * 3)

    ctx = SimpleNamespace(_orig_n=3, saved_tensors=(x, weight, group_list))

    monkeypatch.setattr(moe_grouped_gemm, "_GRAD_DEBUG", True)
    with caplog.at_level(
        logging.WARNING,
        logger="verl_speco.models.dsv4_dspark.backbone.moe_grouped_gemm",
    ):
        dx, dw, _ = moe_grouped_gemm._NpuGroupedMatmul.backward(ctx, grad)

    assert dx.shape == x.shape and dw.shape == weight.shape
    assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
    assert any(
        "non-finite gradients" in record.getMessage() for record in caplog.records
    )

    caplog.clear()
    monkeypatch.setattr(moe_grouped_gemm, "_GRAD_DEBUG", False)
    moe_grouped_gemm._NpuGroupedMatmul.backward(ctx, grad)
    assert not any(
        "non-finite gradients" in record.getMessage() for record in caplog.records
    )
