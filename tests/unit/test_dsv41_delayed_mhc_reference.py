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
"""Pure-torch reference parity for the DeepSeek-V4.1 delayed-mHC backbone.

The V4.1 draft math (delayed hyper-connections, stream placement, final
collapse) previously had no executable evidence on CPU: the modeling chain
imports ``transformers`` (which probes ``torch_npu``), so every model-level
test skips where that stack is unusable. The backbone modules
(``backbone.delayed_hyper`` / ``backbone.hyper`` / ``backbone.block_v41``)
are pure torch, so they run anywhere torch runs.

The references below transcribe the serving-side reference implementations in
``vllm/model_executor/kernels/mhc/torch.py`` (``mhc_pre_delayed_torch`` /
``mhc_post_torch``), which mirror the released DeepSeek-V4.1 reference, so a
training-side divergence from the served math fails here instead of at
acceptance-rate evaluation time.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from torch import nn

from verl_speco.models.dsv4_dspark.backbone.block_v41 import (
    MhcDelayedDecoderBlock,
    run_delayed_backbone,
)
from verl_speco.models.dsv4_dspark.backbone.delayed_hyper import (
    hc_collapse,
    mhc_pre_delayed,
)
from verl_speco.models.dsv4_dspark.backbone.hyper import HyperConnection, place

# --------------------------------------------------------------------------- #
# Serving-side reference transcriptions (vllm/.../kernels/mhc/torch.py)
# --------------------------------------------------------------------------- #


def _ref_mhc_pre_delayed(
    streams: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference ``mhc_pre_delayed_torch`` keeping our leading-dim convention.

    ``streams`` is ``[..., hc_mult, hidden]``; returns ``(post[..., hc, 1],
    comb[..., hc, hc], layer_input[..., hidden], pre[..., hc])``.
    """
    hc = streams.shape[-2]
    x = streams.flatten(start_dim=-2).float()
    mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + hc_pre_eps
    post = (
        torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
        * hc_post_mult
    )
    comb = mixes[..., 2 * hc :].unflatten(-1, (hc, hc)) * hc_scale[2]
    comb = comb + hc_base[2 * hc :].unflatten(-1, (hc, hc))
    comb = torch.softmax(comb, dim=-1) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    layer_input = (
        streams[..., 0, :]
        if pre_mix is None
        else (pre_mix.unsqueeze(-1) * streams.float()).sum(dim=-2).to(streams.dtype)
    )
    return post.unsqueeze(-1), comb, layer_input, pre


def _ref_mhc_post(
    out: torch.Tensor,
    streams: torch.Tensor,
    post_mix: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Reference ``mhc_post_torch``: place a sublayer output into the streams."""
    mixed = torch.einsum("...ij,...ih->...jh", comb.float(), streams.float())
    placed = post_mix.float() * out.unsqueeze(-2).float()
    return (mixed + placed).to(streams.dtype)


def _ref_collapse(streams: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Serving-side final collapse (``hc_collapse_triton`` semantics)."""
    return (pre_mix.unsqueeze(-1) * streams.float()).sum(dim=-2).to(streams.dtype)


def _tiny_hc_cfg(**overrides) -> SimpleNamespace:
    cfg = SimpleNamespace(
        hidden_size=32,
        hc_mult=4,
        hc_sinkhorn_iters=6,
        hc_eps=1e-6,
        rms_norm_eps=1e-6,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _random_hc(
    seed: int = 0, **cfg_overrides
) -> tuple[HyperConnection, SimpleNamespace]:
    cfg = _tiny_hc_cfg(**cfg_overrides)
    torch.manual_seed(seed)
    module = HyperConnection(cfg)
    with torch.no_grad():
        module.fn.normal_(0.0, 0.05)
        module.base.normal_(0.0, 0.1)
        module.scale.uniform_(0.5, 2.0)
    return module, cfg


# --------------------------------------------------------------------------- #
# mhc_pre_delayed vs the serving reference
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("hc_mult", [2, 4])
def test_mhc_pre_delayed_matches_serving_reference(hc_mult) -> None:
    module, cfg = _random_hc(hc_mult=hc_mult)
    fn = module.fn.detach().clone()
    base = module.base.detach().clone()
    scale = module.scale.detach().clone()

    torch.manual_seed(1)
    # Production stream layout: [n, seq, hc_mult, hidden].
    streams = torch.randn(5, 2, hc_mult, cfg.hidden_size, dtype=torch.float32)

    for pre_mix in (None, torch.rand(5, 2, hc_mult) + 0.5):
        post, comb, layer_input, pre = mhc_pre_delayed(module, streams, pre_mix)
        r_post, r_comb, r_layer_input, r_pre = _ref_mhc_pre_delayed(
            streams,
            fn,
            scale,
            base,
            cfg.rms_norm_eps,
            cfg.hc_eps,
            cfg.hc_eps,
            2.0,
            cfg.hc_sinkhorn_iters,
            pre_mix,
        )
        # Same fp-ordering note as the chain test: identical math, slightly
        # different rounding (RMSNorm-then-projection vs projection-then-scale).
        torch.testing.assert_close(pre, r_pre, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(post.unsqueeze(-1), r_post, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(comb, r_comb, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(layer_input, r_layer_input, rtol=1e-4, atol=1e-6)


def test_mhc_pre_delayed_first_sublayer_uses_copy_zero() -> None:
    """``pre_mix=None`` (first sublayer) must select residual copy 0 exactly."""
    module, _cfg = _random_hc()
    torch.manual_seed(2)
    streams = torch.randn(3, 1, module.hc_mult, 32, dtype=torch.float32)
    _post, _comb, layer_input, _pre = mhc_pre_delayed(module, streams, None)
    torch.testing.assert_close(layer_input, streams[:, :, 0, :])


def test_mhc_pre_delayed_input_uses_incoming_pre_mix() -> None:
    """The collapse coefficient must be the PREVIOUS sublayer's, not the one
    this call produces (the 'delayed' in delayed mHC)."""
    module, _cfg = _random_hc()
    torch.manual_seed(3)
    streams = torch.randn(2, 1, module.hc_mult, 32, dtype=torch.float32)
    incoming = torch.rand(2, 1, module.hc_mult) + 0.5
    _post, _comb, layer_input, produced = mhc_pre_delayed(module, streams, incoming)
    expected = (incoming.unsqueeze(-1) * streams.float()).sum(dim=-2).to(streams.dtype)
    torch.testing.assert_close(layer_input, expected, atol=1e-6, rtol=1e-6)
    assert produced.shape == incoming.shape


# --------------------------------------------------------------------------- #
# place / hc_collapse vs the serving reference
# --------------------------------------------------------------------------- #


def test_place_matches_serving_post_reference() -> None:
    """``place`` must implement the serving post semantics exactly:

        new_stream[j] = post[j] * out + sum_i comb[i, j] * stream[i]

    This distinguishes the serving contraction (comb's FIRST axis) from the
    transposed reading (comb[j, i]), which differs by O(1) for an asymmetric
    comb. Production streams are 4D ``[b, s, hc, h]``; the previous
    broadcast-based implementation encoded the same math for that layout, so
    this test gates the CONTRACT, not a regression.
    """
    torch.manual_seed(4)
    b, s, hc, hidden = 2, 3, 4, 24
    out = torch.randn(b, s, hidden, dtype=torch.float32)
    streams = torch.randn(b, s, hc, hidden, dtype=torch.float32)
    post = torch.rand(b, s, hc) * 2.0
    comb = torch.softmax(torch.randn(b, s, hc, hc) * 3.0, dim=-1)
    assert not torch.allclose(comb, comb.transpose(-1, -2))

    placed = place(out, streams, post, comb)
    reference = _ref_mhc_post(out, streams, post.unsqueeze(-1), comb)
    torch.testing.assert_close(placed, reference, atol=1e-5, rtol=1e-5)

    # Leading-dim generality: 3D streams [b, hc, h] must follow the same
    # contraction (the einsum is layout-agnostic).
    placed3 = place(out[0], streams[0], post[0], comb[0])
    reference3 = _ref_mhc_post(out[0], streams[0], post[0].unsqueeze(-1), comb[0])
    torch.testing.assert_close(placed3, reference3, atol=1e-5, rtol=1e-5)


def test_place_equivalent_to_legacy_broadcast_on_production_layout() -> None:
    """Regression pin: the explicit einsum is numerically equivalent to the
    previous hand-written broadcast for the production 4D stream layout
    ``[b, s, hc, h]`` (differing only in fp32 op-ordering), i.e. this was a
    readability/layout refactor, not a behavioural fix. A hand broadcast that
    ties the stream row to comb's ROW index (the transposed reading) would
    differ by O(1) here, so the pin also guards the contraction axis.
    """
    torch.manual_seed(9)
    b, s, hc, hidden = 2, 3, 4, 16
    streams = torch.randn(b, s, hc, hidden, dtype=torch.float32)
    comb = torch.softmax(torch.randn(b, s, hc, hc) * 3.0, dim=-1)

    legacy = torch.sum(comb.unsqueeze(-1) * streams.unsqueeze(-2), dim=2)
    explicit = torch.einsum("...ij,...ih->...jh", comb, streams)
    torch.testing.assert_close(explicit, legacy, atol=1e-5, rtol=1e-5)


def test_hc_collapse_matches_serving_collapse() -> None:
    """The V4.1 head collapse is the same weighted sum the serving model uses."""
    torch.manual_seed(5)
    n, hc, hidden = 7, 3, 16
    streams = torch.randn(n, hc, hidden, dtype=torch.float32)
    pre = torch.rand(n, hc) + 0.5
    torch.testing.assert_close(
        hc_collapse(streams, pre), _ref_collapse(streams, pre), atol=1e-6, rtol=1e-6
    )


def test_collapse_is_linear_in_streams() -> None:
    """Superposition guard: in-place/stream mutations would break autograd
    through the delayed state threaded across blocks."""
    torch.manual_seed(6)
    n, hc, hidden = 4, 2, 8
    streams_a = torch.randn(n, hc, hidden)
    streams_b = torch.randn(n, hc, hidden)
    pre = torch.rand(n, hc)
    combined = hc_collapse(streams_a + streams_b, pre)
    split = hc_collapse(streams_a, pre) + hc_collapse(streams_b, pre)
    torch.testing.assert_close(combined, split, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------- #
# Draft RoPE vs the serving contract
# --------------------------------------------------------------------------- #


def test_v41_rope_factor_one_matches_plain_rope() -> None:
    """Serving parity pin for the V4.1 draft RoPE.

    vLLM's ``build_deepseek_v4_rope`` serves the pure sliding-window draft
    layers (``compress_ratio == 0``) with PLAIN interleaved RoPE (theta only,
    no YaRN). Training encodes that as ``dsv4_rope_factor=1.0``, which must
    make the YaRN ramp an exact identity, so the training table reduces to
    ``theta ** (-2i/d)``. (The full YaRN factor=16 path needs the vLLM
    deepseek_yarn reference and is tracked as follow-up.)
    """
    from verl_speco.models.dsv4_dspark.backbone.rotary import precompute_freqs_cis

    dim, seqlen, base = 64, 1024, 10000.0
    got = precompute_freqs_cis(dim, seqlen, 65536, base, 1.0, 32.0, 1.0, "cpu")
    plain_freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), plain_freqs)
    expected = torch.polar(torch.ones_like(angles), angles)
    # (1 - smooth) + smooth == 1 only up to fp32 rounding inside the ramp.
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


# --------------------------------------------------------------------------- #
# Delayed dataflow across blocks (forward + backward)
# --------------------------------------------------------------------------- #


class _ScaleStub(nn.Module):
    """Deterministic attention/FFN stand-in: y = w * x (context ignored)."""

    def __init__(self, weight: float) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, x, *_args):  # noqa: ANN002
        return self.weight * x


def _backbone_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=32,
        intermediate_size=48,
        num_heads=2,
        head_dim=16,
        rope_head_dim=8,
        o_groups=2,
        q_lora_rank=16,
        o_lora_rank=16,
        rms_norm_eps=1e-6,
        n_routed_experts=4,
        n_activated_experts=2,
        route_scale=1.0,
        score_func="softmax",
        n_shared_experts=1,
        moe_inter_dim=16,
        swiglu_limit=0.0,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        hc_eps=1e-6,
    )


def _identity_freqs(n: int, seq_len: int, rope_dim: int) -> torch.Tensor:
    """[..., S, rope/2, 2] with cos=1/sin=0 (identity rotation)."""
    freqs = torch.zeros(n, seq_len, rope_dim // 2, 2)
    freqs[..., 0] = 1.0
    return freqs


def _reference_delayed_chain(blocks, cfg, streams, context_x, freqs):
    """Mirror the V4.1 block loop using the serving reference ops.

    Pins the WIRING independently of the implementation: (a) the first
    attention sublayer collapses with copy 0, (b) each sublayer input uses the
    PREVIOUS sublayer's pre-mix, (c) a block's FFN output is placed by the
    NEXT block's attention (delayed), and (d) the final collapse uses the last
    FFN's pre-mix.
    """
    x_prev = post = comb = pre = None
    for block in blocks:
        if x_prev is not None:
            streams = _ref_mhc_post(x_prev, streams, post, comb)
        post, comb, li, pre = _ref_mhc_pre_delayed(
            streams,
            block.attn_hc.fn.detach(),
            block.attn_hc.scale.detach().float(),
            block.attn_hc.base.detach().float(),
            cfg.rms_norm_eps,
            cfg.hc_eps,
            cfg.hc_eps,
            2.0,
            cfg.hc_sinkhorn_iters,
            pre,
        )
        attn_out = block.attn(
            block.attn_norm(li), context_x, freqs["block"], freqs["ctx"]
        )
        streams = _ref_mhc_post(attn_out, streams, post, comb)
        post, comb, li, pre = _ref_mhc_pre_delayed(
            streams,
            block.ffn_hc.fn.detach(),
            block.ffn_hc.scale.detach().float(),
            block.ffn_hc.base.detach().float(),
            cfg.rms_norm_eps,
            cfg.hc_eps,
            cfg.hc_eps,
            2.0,
            cfg.hc_sinkhorn_iters,
            pre,
        )
        ffn_out = block.ffn(block.ffn_norm(li))
        x_prev = ffn_out
    streams = _ref_mhc_post(x_prev, streams, post, comb)
    return _ref_collapse(streams, pre)


@pytest.mark.parametrize("n_layers", [1, 2, 3])
def test_delayed_backbone_matches_reference_chain(n_layers) -> None:
    cfg = _backbone_cfg()
    torch.manual_seed(7)
    n, seq_len = 2, 4
    blocks = [MhcDelayedDecoderBlock(cfg) for _ in range(n_layers)]
    for i, block in enumerate(blocks):
        block.attn = _ScaleStub(0.25 * (i + 1))
        block.ffn = _ScaleStub(-0.5 * (i + 1))
        # Freeze the norms and give them non-unit weights so the reference
        # chain cannot pass by accidentally skipping them.
        with torch.no_grad():
            block.attn_norm.weight.fill_(1.0 + 0.1 * i)
            block.ffn_norm.weight.fill_(1.0 - 0.05 * i)
        block.attn_norm.weight.requires_grad_(False)
        block.ffn_norm.weight.requires_grad_(False)

    context_x = torch.randn(n, 6, cfg.hidden_size)
    freqs = {
        "block": _identity_freqs(n, seq_len, cfg.rope_head_dim),
        "ctx": _identity_freqs(n, 6, cfg.rope_head_dim),
    }
    streams_init = torch.randn(n, seq_len, cfg.hc_mult, cfg.hidden_size)

    # Implementation: the SAME pure-torch function
    # (``run_delayed_backbone``) that ``DSV4DSparkDraftModel._run_backbone_v41``
    # wraps — no transcription, so a model-level wiring change cannot drift
    # away from this test.
    impl_out = run_delayed_backbone(
        blocks, streams_init, context_x, freqs["block"], freqs["ctx"], None
    )

    ref_out = _reference_delayed_chain(
        blocks, cfg, streams_init.detach().clone(), context_x, freqs
    )
    # The reference folds RMSNorm into the projection ((x@W)·rms) while the
    # training impl normalises first (RMSNorm(x)@W); the two are mathematically
    # identical but accumulate slightly different fp32 rounding across layers,
    # so pin semantics at 1e-3 relative — far above fp noise (≈1e-6) and far
    # below any wiring/contraction error (O(1)).
    torch.testing.assert_close(impl_out, ref_out, rtol=1e-3, atol=1e-4)

    # Backward: every trainable parameter receives a finite gradient.
    impl_out.sum().backward()
    grads = [p.grad for p in nn.ModuleList(blocks).parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)


def test_mhc_pre_delayed_bf16_autocast_matches_fp32_forward_backward() -> None:
    """AMP autocast must not downcast the mHC pre projection/mixing math."""
    module, cfg = _random_hc(hc_mult=4)
    torch.manual_seed(24)
    streams = torch.randn(2, 3, cfg.hc_mult, cfg.hidden_size, requires_grad=True)
    pre_mix = torch.rand(2, 3, cfg.hc_mult, requires_grad=True) + 0.5
    params = (streams, pre_mix, module.fn, module.base, module.scale)

    def loss(outputs):
        post, comb, layer_input, pre = outputs
        return (
            post.square().sum()
            + comb.square().sum()
            + layer_input.float().square().sum()
            + pre.square().sum()
        )

    with torch.autocast(device_type="cpu", enabled=False):
        ref_outputs = mhc_pre_delayed(module, streams, pre_mix)
        ref_loss = loss(ref_outputs)
    ref_grads = torch.autograd.grad(ref_loss, params)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        got_outputs = mhc_pre_delayed(module, streams, pre_mix)
        got_loss = loss(got_outputs)
        got_grads = torch.autograd.grad(got_loss, params)

    for actual, expected in zip(got_outputs, ref_outputs):
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=1e-5, rtol=1e-5
        )
    for actual, expected in zip(got_grads, ref_grads):
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=1e-5, rtol=1e-5
        )


def test_delayed_wiring_is_not_undelayed() -> None:
    """Negative control: collapsing a block input with its OWN freshly produced
    pre-mix (the undelayed V4 behaviour) must give a different result, so the
    parity test above cannot pass vacuously."""
    cfg = _backbone_cfg()
    torch.manual_seed(8)
    n, seq_len = 1, 3
    block = MhcDelayedDecoderBlock(cfg)
    block.attn = _ScaleStub(0.5)
    block.ffn = _ScaleStub(0.5)

    context_x = torch.randn(n, 5, cfg.hidden_size)
    freqs_b = _identity_freqs(n, seq_len, cfg.rope_head_dim)
    freqs_c = _identity_freqs(n, 5, cfg.rope_head_dim)
    streams = torch.randn(n, seq_len, cfg.hc_mult, cfg.hidden_size)

    _x_prev, _streams, _post, _comb, pre = block(
        None, streams, None, None, None, context_x, freqs_b, freqs_c
    )
    undelayed = _ref_mhc_pre_delayed(
        streams,
        block.attn_hc.fn.detach(),
        block.attn_hc.scale.detach().float(),
        block.attn_hc.base.detach().float(),
        cfg.rms_norm_eps,
        cfg.hc_eps,
        cfg.hc_eps,
        2.0,
        cfg.hc_sinkhorn_iters,
        pre,  # WRONG on purpose: the first block must use copy 0.
    )
    delayed = mhc_pre_delayed(block.attn_hc, streams, None)
    assert not torch.allclose(delayed[2], undelayed[2], atol=1e-4)
