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

import gc
import weakref

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from verl_speco.ops.dspark_fused_chunked_loss import (  # noqa: E402
    fused_chunked_dspark_vocab_loss,
)
from verl_speco.ops.dspark_fused_loss import fused_loss_capability  # noqa: E402


def _accelerator_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("CUDA and Ascend NPU are unavailable")
    if torch.npu.is_available():
        return torch.device("npu")
    pytest.skip("CUDA and Ascend NPU are unavailable")


def _require_triton_accelerator() -> torch.device:
    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason or f"Fused Triton loss unavailable on {device}")
    return device


def _eager_reference(
    *,
    active_hidden: torch.Tensor,
    markov_in: torch.Tensor | None,
    markov_w2_weight: torch.Tensor | None,
    lm_head_weight: torch.Tensor,
    active_target_hidden: torch.Tensor,
    ce_targets: torch.Tensor,
    active_weights: torch.Tensor,
    finite_target_hidden: torch.Tensor,
    ce_loss_alpha: float,
    l1_loss_alpha: float,
    compute_greedy: bool,
    compute_top5: bool,
):
    draft_logits = F.linear(active_hidden, lm_head_weight.to(active_hidden.dtype))
    if markov_in is not None and markov_w2_weight is not None:
        draft_logits = draft_logits + F.linear(
            markov_in, markov_w2_weight.to(markov_in.dtype)
        )
    draft_logits_f32 = draft_logits.float()
    with torch.no_grad():
        target_logits_f32 = F.linear(
            active_target_hidden, lm_head_weight.to(active_target_hidden.dtype)
        ).float()
        finite_target = finite_target_hidden & torch.isfinite(target_logits_f32).all(
            dim=-1
        )
        target_probs = torch.softmax(
            torch.where(
                finite_target.unsqueeze(-1),
                target_logits_f32,
                torch.zeros_like(target_logits_f32),
            ),
            dim=-1,
        )

    finite_ce = torch.isfinite(draft_logits_f32).all(dim=-1)
    safe_draft = torch.where(
        finite_ce.unsqueeze(-1), draft_logits_f32, torch.zeros_like(draft_logits_f32)
    )
    ce_raw = F.cross_entropy(safe_draft, ce_targets, reduction="none")
    ce_raw = torch.where(finite_ce, ce_raw, torch.zeros_like(ce_raw))

    draft_probs = torch.softmax(safe_draft, dim=-1)
    tv_valid = finite_ce & finite_target
    tv_raw = 0.5 * (draft_probs - target_probs).abs().sum(dim=-1)
    tv_raw = torch.where(tv_valid, tv_raw, torch.zeros_like(tv_raw))

    weights_f32 = active_weights.float()
    ce_den = (weights_f32 * finite_ce.float()).sum().clamp(min=1e-6)
    l1_den = (weights_f32 * tv_valid.float()).sum().clamp(min=1e-6)
    ce_scalar = (ce_raw * weights_f32 * finite_ce.float()).sum() / ce_den
    l1_scalar = (2.0 * tv_raw * weights_f32 * tv_valid.float()).sum() / l1_den
    combined = ce_loss_alpha * ce_scalar + l1_loss_alpha * l1_scalar

    with torch.no_grad():
        top1 = safe_draft.argmax(dim=-1)
        greedy_accept = (
            target_probs.gather(-1, top1.unsqueeze(-1)).squeeze(-1)
            if compute_greedy
            else torch.zeros_like(tv_raw)
        )
        greedy_accept = torch.where(
            tv_valid, greedy_accept, torch.zeros_like(greedy_accept)
        )
        if compute_top5:
            top5 = torch.topk(safe_draft, k=5, dim=-1).indices
            top5_correct = (top5 == ce_targets.unsqueeze(-1)).any(dim=-1).float().sum()
        else:
            top5_correct = torch.zeros(
                (), device=ce_targets.device, dtype=torch.float32
            )

    return (
        combined,
        ce_raw.detach(),
        tv_raw.detach(),
        greedy_accept.detach(),
        top1.detach(),
        top5_correct.detach(),
        finite_target.detach(),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("compute_greedy", [False, True])
@pytest.mark.parametrize("with_markov", [False, True])
def test_fused_chunked_vocab_loss_triton_matches_eager_forward_and_backward(
    dtype: torch.dtype, compute_greedy: bool, with_markov: bool
) -> None:
    """Verify real CUDA/Ascend Triton chunked vocab loss matches eager fwd+bwd."""
    device = _require_triton_accelerator()
    torch.manual_seed(42)

    n_tokens, hidden_dim, markov_rank, vocab = 130, 128, 32, 16385
    h_base = (torch.randn(n_tokens, hidden_dim, device=device) * 0.25).to(dtype)
    th = (torch.randn(n_tokens, hidden_dim, device=device) * 0.25).to(dtype)
    lm_head = (torch.randn(vocab, hidden_dim, device=device) * 0.1).to(dtype)
    labels = torch.randint(0, vocab, (n_tokens,), device=device, dtype=torch.long)
    weights = torch.rand(n_tokens, device=device, dtype=torch.float32) + 0.1
    finite_th = torch.ones(n_tokens, device=device, dtype=torch.bool)

    if with_markov:
        m_base = (torch.randn(n_tokens, markov_rank, device=device) * 0.2).to(dtype)
        w2_base = (torch.randn(vocab, markov_rank, device=device) * 0.1).to(
            torch.float32
        )
    else:
        m_base, w2_base = None, None

    h_ref = h_base.detach().clone().requires_grad_(True)
    m_ref = m_base.detach().clone().requires_grad_(True) if m_base is not None else None
    w2_ref = (
        w2_base.detach().clone().requires_grad_(True) if w2_base is not None else None
    )
    ref = _eager_reference(
        active_hidden=h_ref,
        markov_in=m_ref,
        markov_w2_weight=w2_ref,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=finite_th,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        compute_greedy=compute_greedy,
        compute_top5=True,
    )
    ref[0].backward(torch.tensor(2.0, device=device))

    h_tri = h_base.detach().clone().requires_grad_(True)
    m_tri = m_base.detach().clone().requires_grad_(True) if m_base is not None else None
    w2_tri = (
        w2_base.detach().clone().requires_grad_(True) if w2_base is not None else None
    )
    tri = fused_chunked_dspark_vocab_loss(
        active_hidden=h_tri,
        markov_in=m_tri,
        markov_w2_weight=w2_tri,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=finite_th,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        has_target=True,
        compute_greedy=compute_greedy,
        compute_top5=True,
        chunk_size=64,
        use_triton=True,
    )
    tri[0].backward(torch.tensor(2.0, device=device))

    loss_tol = 5e-4 if dtype == torch.float32 else 2e-2
    grad_tol = 2e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(tri[0], ref[0], atol=loss_tol, rtol=loss_tol)
    torch.testing.assert_close(tri[1], ref[1], atol=loss_tol, rtol=loss_tol)
    torch.testing.assert_close(tri[2], ref[2], atol=loss_tol, rtol=loss_tol)
    if compute_greedy:
        accept_tol = 1e-5 if dtype == torch.float32 else 1e-3
        torch.testing.assert_close(tri[3], ref[3], atol=accept_tol, rtol=accept_tol)
    if dtype == torch.float32:
        assert torch.equal(tri[4], ref[4])
        assert torch.equal(tri[5], ref[5])
    else:
        assert (tri[4] == ref[4]).float().mean().item() >= 0.98
        assert abs(float(tri[5].item()) - float(ref[5].item())) <= 2.0
    assert torch.equal(tri[6], ref[6])
    torch.testing.assert_close(h_tri.grad, h_ref.grad, atol=grad_tol, rtol=grad_tol)
    if with_markov:
        assert m_tri is not None and m_ref is not None
        assert w2_tri is not None and w2_ref is not None
        torch.testing.assert_close(m_tri.grad, m_ref.grad, atol=grad_tol, rtol=grad_tol)
        torch.testing.assert_close(
            w2_tri.grad, w2_ref.grad, atol=grad_tol, rtol=grad_tol
        )


def test_fused_chunked_vocab_loss_triton_nan_target_and_tile_tie() -> None:
    """Verify Triton chunked path matches eager on NaN target rows and cross-tile ties."""
    device = _require_triton_accelerator()
    torch.manual_seed(17)

    n_tokens, hidden_dim, vocab = 12, 64, 16385
    h_base = torch.randn(n_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    th = torch.randn(n_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    th[3] = float("nan")
    lm_head = torch.randn(vocab, hidden_dim, device=device, dtype=torch.bfloat16) * 0.05
    # Force an exact tie across vocabulary tiles on row 0 (indices 7 and vocab - 1).
    lm_head[7] = h_base[0] * 2.0
    lm_head[-1] = lm_head[7].clone()
    labels = torch.randint(0, vocab, (n_tokens,), device=device, dtype=torch.long)
    weights = torch.ones(n_tokens, device=device, dtype=torch.float32)
    finite_th = torch.isfinite(th).all(dim=-1)

    h_ref = h_base.detach().clone().requires_grad_(True)
    ref = _eager_reference(
        active_hidden=h_ref,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=finite_th,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        compute_greedy=True,
        compute_top5=False,
    )
    ref[0].backward()

    h_tri = h_base.detach().clone().requires_grad_(True)
    tri = fused_chunked_dspark_vocab_loss(
        active_hidden=h_tri,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=finite_th,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        has_target=True,
        compute_greedy=True,
        compute_top5=False,
        chunk_size=5,
        use_triton=True,
    )
    tri[0].backward()

    assert torch.isfinite(tri[0]).all()
    assert torch.isfinite(h_tri.grad).all()
    assert tri[6][3].item() is False
    assert tri[4][0].item() == ref[4][0].item() == 7
    torch.testing.assert_close(tri[0], ref[0], atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(tri[3], ref[3], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h_tri.grad, h_ref.grad, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("conf_mode", ["probabilistic", "greedy"])
def test_dspark_training_model_triton_fused_chunked_matches_legacy_on_accelerator(
    conf_mode: str,
) -> None:
    """Verify full DSparkTrainingModel fused-chunked vs legacy parity on real CUDA/NPU."""
    device = _require_triton_accelerator()
    from copy import deepcopy

    from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
    from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel

    torch.manual_seed(123)
    vocab = 16385
    hidden = 64
    cfg = DSparkConfig(
        vocab_size=vocab,
        mask_token_id=vocab - 1,
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        target_layer_ids=[1, 4],
        num_context_layers=2,
        num_target_layers=6,
        target_hidden_size=hidden,
        block_size=4,
        markov_rank=16,
        markov_head_type="vanilla",
        confidence_head_alpha=1.0,
        confidence_head_with_markov=True,
    )
    base_draft = DSparkDraftModel(cfg).to(device)
    lm_head = (torch.randn(vocab, hidden, device=device) * 0.05).to(torch.bfloat16)

    seq_len = 24
    input_ids = torch.randint(0, vocab - 1, (1, seq_len), device=device)
    loss_mask = torch.ones((1, seq_len), device=device, dtype=torch.float32)
    hidden_list = [
        (torch.randn(1, seq_len, hidden, device=device) * 0.2).to(torch.bfloat16)
        for _ in range(2)
    ]
    target_last = (torch.randn(1, seq_len, hidden, device=device) * 0.2).to(
        torch.bfloat16
    )
    anchors = torch.tensor([[4, 10, 16]], device=device, dtype=torch.long)
    keep = torch.tensor([[True, True, True]], device=device, dtype=torch.bool)

    results = {}
    for mode_name, fused_flag in (("legacy", "false"), ("fused", "true")):
        draft = deepcopy(base_draft)
        model = DSparkTrainingModel(
            draft_model=draft,
            block_size=4,
            num_anchors=3,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.45,
            confidence_head_alpha=1.0,
            confidence_target_mode=conf_mode,
            l1_chunk_size=8,
            distribution_loss_impl="fused",
            fused_chunked_loss=fused_flag,
            fused_chunk_size=5,
        ).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss, acc, _, _, _, diag = model(
                input_ids=input_ids,
                hidden_states_list=hidden_list,
                loss_mask=loss_mask,
                lm_head_weight=lm_head,
                target_last_hidden_states=target_last,
                preselected_anchor_positions=anchors,
                preselected_anchor_keep_mask=keep,
            )
        loss.backward()
        grads = {
            k: p.grad.detach().clone()
            for k, p in model.named_parameters()
            if p.grad is not None
        }
        results[mode_name] = (
            loss.detach().float(),
            acc.detach().float(),
            {
                k: (v.detach().float() if torch.is_tensor(v) else v)
                for k, v in diag.items()
            },
            grads,
        )

    leg_loss, leg_acc, leg_diag, leg_g = results["legacy"]
    fus_loss, fus_acc, fus_diag, fus_g = results["fused"]
    torch.testing.assert_close(fus_loss, leg_loss, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fus_acc, leg_acc, atol=5e-2, rtol=5e-2)
    for key in (
        "ce_loss_sum",
        "l1_loss_sum",
        "confidence_loss_sum",
        "confidence_accept_rate_sum",
    ):
        torch.testing.assert_close(fus_diag[key], leg_diag[key], atol=5e-2, rtol=5e-2)
    assert set(fus_g.keys()) == set(leg_g.keys())
    for name in leg_g:
        assert torch.isfinite(fus_g[name]).all(), f"non-finite grad on {name}"
        torch.testing.assert_close(fus_g[name], leg_g[name], atol=2e-2, rtol=2e-2)


def test_fused_chunked_vocab_loss_triton_fp16_unnormalized_markov_grad_no_overflow() -> (
    None
):
    """Verify real CUDA/Ascend Triton FP16 unnormalized Markov grad (131072 -> 128) does not overflow."""
    device = _require_triton_accelerator()
    n_tokens = 1024
    lm_head = torch.zeros(2, 2, device=device, dtype=torch.float16)
    h_base = torch.zeros(n_tokens, 2, device=device, dtype=torch.float16)
    m_base = torch.zeros(n_tokens, 2, device=device, dtype=torch.float16)
    m_base[:, 0] = 256.0
    w2_base = torch.zeros(2, 2, device=device, dtype=torch.float16)
    labels = torch.zeros(n_tokens, device=device, dtype=torch.long)
    weights = torch.ones(n_tokens, device=device, dtype=torch.float32)

    h_ref = h_base.clone().requires_grad_(True)
    m_ref = m_base.clone().requires_grad_(True)
    w2_ref = w2_base.clone().requires_grad_(True)
    logits_ref = F.linear(h_ref, lm_head) + F.linear(m_ref, w2_ref)
    loss_ref = F.cross_entropy(logits_ref.float(), labels, reduction="mean")
    loss_ref.backward()

    h_tri = h_base.clone().requires_grad_(True)
    m_tri = m_base.clone().requires_grad_(True)
    w2_tri = w2_base.clone().requires_grad_(True)
    loss_tri, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h_tri,
        markov_in=m_tri,
        markov_w2_weight=w2_tri,
        lm_head_weight=lm_head,
        active_target_hidden=None,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=None,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        has_target=False,
        compute_greedy=False,
        compute_top5=False,
        chunk_size=1024,
        use_triton=True,
    )
    loss_tri.backward()

    expected_w2_grad = torch.tensor(
        [[-128.0, 0.0], [128.0, 0.0]], device=device, dtype=torch.float16
    )
    assert torch.isfinite(loss_tri)
    assert torch.isfinite(w2_tri.grad).all()
    torch.testing.assert_close(loss_tri, loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w2_tri.grad, expected_w2_grad, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(w2_tri.grad, w2_ref.grad, atol=1e-2, rtol=1e-2)


def test_fused_chunked_vocab_loss_triton_zero_sync_and_safe_oob_labels(
    monkeypatch,
) -> None:
    """Verify real Triton BF16 hot path has zero host sync and safely sanitizes OOB labels."""
    device = _require_triton_accelerator()
    torch.manual_seed(131)
    n_tokens, hidden_dim, vocab = 16, 64, 257
    h = torch.randn(n_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    th = torch.randn(n_tokens, hidden_dim, device=device, dtype=torch.bfloat16)
    lm_head = torch.randn(vocab, hidden_dim, device=device, dtype=torch.bfloat16) * 0.1
    labels = torch.randint(0, vocab, (n_tokens,), device=device, dtype=torch.long)
    weights = torch.ones(n_tokens, device=device, dtype=torch.float32)
    finite_th = torch.ones(n_tokens, device=device, dtype=torch.bool)

    # 1) BF16 hot path with validate_labels=False performs zero Tensor.__bool__ / .item() syncs.
    h_nosync = h.clone().requires_grad_(True)
    orig_bool = torch.Tensor.__bool__
    orig_item = torch.Tensor.item
    monkeypatch.setattr(
        torch.Tensor,
        "__bool__",
        lambda self: (_ for _ in ()).throw(
            AssertionError("Unexpected Tensor.__bool__")
        ),
    )
    monkeypatch.setattr(
        torch.Tensor,
        "item",
        lambda self: (_ for _ in ()).throw(AssertionError("Unexpected Tensor.item")),
    )
    try:
        loss_ns, *_ = fused_chunked_dspark_vocab_loss(
            active_hidden=h_nosync,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm_head,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=finite_th,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=True,
            compute_top5=True,
            chunk_size=8,
            use_triton=True,
            validate_labels=False,
        )
        loss_ns.backward()
    finally:
        monkeypatch.setattr(torch.Tensor, "__bool__", orig_bool)
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    assert torch.isfinite(loss_ns)
    assert h_nosync.grad is not None and torch.isfinite(h_nosync.grad).all()

    # 2) OOB labels under validate_labels=False stay memory-safe and yield zero grad on bad rows.
    bad_labels = labels.clone()
    bad_labels[1] = -1
    bad_labels[3] = vocab + 5
    h_oob = h.clone().requires_grad_(True)
    loss_oob, ce_oob, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h_oob,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=bad_labels,
        active_weights=weights,
        finite_target_hidden=finite_th,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=True,
        compute_top5=False,
        chunk_size=8,
        use_triton=True,
        validate_labels=False,
    )
    loss_oob.backward()
    assert torch.isfinite(loss_oob)
    assert torch.isnan(ce_oob[[1, 3]]).all()
    assert torch.isfinite(h_oob.grad).all()
    assert torch.equal(h_oob.grad[[1, 3]], torch.zeros_like(h_oob.grad[[1, 3]]))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("last_weight", [35, 4096])
def test_projection_overflow_corrects_earlier_chunks_without_host_read(
    monkeypatch, dtype, last_weight
):
    """Verify the combined gradient with ragged tiles and Markov accumulation."""
    device = _require_triton_accelerator()
    n, hidden, rank, vocab = 35, 33, 17, 65
    torch.manual_seed(37)
    h = (torch.randn(n, hidden, device=device, dtype=dtype) * 0.1).requires_grad_()
    mi = (torch.randn(n, rank, device=device, dtype=dtype) * 0.1).requires_grad_()
    w2 = (torch.randn(vocab, rank, device=device) * 0.1).requires_grad_()
    lm = torch.zeros(vocab, hidden, device=device, dtype=dtype)
    lm[0, 0], lm[1, 0] = 2.0, -2.0
    th = torch.randn_like(h)
    th[-1, 0] = torch.finfo(dtype).max
    weights = torch.ones(n, device=device)
    # A large CE-only weight exposes cancellation in the shared W2 gradient.
    weights[-1] = last_weight
    kwargs = dict(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=torch.arange(n, device=device),
        active_weights=weights,
        finite_target_hidden=torch.isfinite(th).all(-1),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        compute_greedy=False,
        compute_top5=False,
    )
    ref = _eager_reference(**kwargs)
    assert not ref[-1][-1]
    expected = torch.autograd.grad(ref[0], (h, mi, w2))

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected host read during mixed loss")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "__bool__", forbidden)
        patch.setattr(torch.Tensor, "item", forbidden)
        patch.setattr(torch, "equal", forbidden)
        result = fused_chunked_dspark_vocab_loss(
            **kwargs,
            has_target=True,
            use_triton=True,
            validate_labels=False,
            chunk_size=33,
        )
        actual = torch.autograd.grad(result[0], (h, mi, w2))

    torch.testing.assert_close(result[-1], ref[-1])
    tol = 2e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(result[0], ref[0], atol=tol, rtol=tol)
    for grad, wanted in zip(actual, expected, strict=True):
        torch.testing.assert_close(grad, wanted, atol=tol, rtol=tol)


@pytest.mark.parametrize("use_triton", [True, False])
def test_overflow_preserves_original_tv_decisions(use_triton):
    """Compare with the same native projections given the final mask up front."""
    device = _require_triton_accelerator()
    generator = torch.Generator().manual_seed(409)
    # A difference below one logit ULP can flip dp <= tp under a new reduction.
    h = torch.randn(2, 64, generator=generator)
    lm = torch.randn(2, 64, generator=generator) * 0.15
    lm[:, 0] = torch.tensor([2.0, -2.0])
    th = h.clone()
    th[0, 4] += 5e-7
    th[1, 0] = torch.finfo(h.dtype).max
    h = h.to(device).requires_grad_()
    th = th.to(device)
    lm = lm.to(device)

    def run(known_valid):
        loss, _, tv, *_, valid = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            active_target_hidden=th,
            lm_head_weight=lm,
            markov_in=None,
            markov_w2_weight=None,
            ce_targets=torch.arange(2, device=device),
            active_weights=torch.ones(2, device=device),
            finite_target_hidden=known_valid,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=False,
            use_triton=use_triton,
            chunk_size=2,
            validate_labels=False,
        )
        return loss, tv, valid, torch.autograd.grad(loss, h)[0]

    expected_mask = torch.tensor([True, False], device=device)
    expected = run(expected_mask)
    actual = run(torch.isfinite(th).all(-1))
    torch.testing.assert_close(actual[2], expected_mask)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


def test_all_invalid_targets_still_accumulate_ce_only_markov_weights():
    """Every row must contribute to the CE channel of W2 even when TV is empty."""
    device = _require_triton_accelerator()
    torch.manual_seed(39)
    h = torch.randn(5, 14, device=device)[:, ::2]
    mi = torch.randn(5, 6, device=device)[:, ::2]
    w2 = (torch.randn(17, 3, device=device) * 0.1).requires_grad_()
    lm = torch.randn(17, 7, device=device) * 0.1
    labels = torch.arange(10, device=device)[::2]
    expected = 0.1 * F.cross_entropy(F.linear(h, lm) + F.linear(mi, w2), labels)
    loss, *_, valid = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=torch.full_like(h, float("nan")),
        ce_targets=labels,
        active_weights=torch.ones(5, device=device),
        finite_target_hidden=torch.zeros(5, dtype=torch.bool, device=device),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        chunk_size=2,
        validate_labels=False,
        use_triton=True,
    )
    assert not valid.any()
    torch.testing.assert_close(loss, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        torch.autograd.grad(loss, w2)[0],
        torch.autograd.grad(expected, w2)[0],
        atol=2e-5,
        rtol=2e-5,
    )


@pytest.mark.parametrize("case", ["rounding", "tiny_tv", "large_ce", "tiny_ce"])
def test_mixed_projection_boundaries_on_device(case):
    """Check native rounding and validity with a single chunk."""
    device = _require_triton_accelerator()
    dtype = torch.bfloat16 if case == "large_ce" else torch.float16
    h = torch.zeros(2, 64, dtype=dtype)
    lm = torch.zeros_like(h)
    th = torch.zeros_like(h)
    weights = torch.ones(2)
    if case == "rounding":
        h[0] = 1
        lm[0, [8, 6, 2, 3]] = h.new_tensor([65504, 16, 0.007, -0.0092])
        th[1, 8] = 2
    else:
        lm[0, 0], lm[1, 0] = 2.0, -2.0
        th[1, 0] = torch.finfo(dtype).max
        if case == "tiny_tv":
            th[0, 0] = 1
            weights[0] = 1e-8
        elif case == "tiny_ce":
            # Saturate the second prediction so scaling the first CE gradient
            # into the normal FP16 range cannot overflow the second one.
            h[1, 0] = 1.0
            lm[0, 0], lm[1, 0] = 32000.0, -32000.0
            weights[1] = 1e10
        else:
            # Identical distributions give zero TV gradient. The small CE
            # gradient must not be recovered by subtracting large quantities.
            lm[0, 0], lm[1, 0] = 1.5, -1.5
            weights[1] = 4096

    h = h.to(device).requires_grad_()
    th, lm, weights = th.to(device), lm.to(device), weights.to(device)
    loss, *_, valid = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=torch.zeros(2, dtype=torch.long, device=device),
        active_weights=weights,
        finite_target_hidden=torch.isfinite(th).all(-1),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        chunk_size=2,
        validate_labels=False,
        use_triton=True,
    )
    grad = torch.autograd.grad(loss * (1024 if case == "tiny_ce" else 1), h)[0]
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    assert not valid[-1]
    if case == "rounding":
        # Even if the native GEMM itself rounds up, a masked draft row
        # and a saturated correct prediction both have zero gradient.
        torch.testing.assert_close(grad[0], torch.zeros_like(grad[0]))
    elif case == "tiny_ce":
        torch.testing.assert_close(
            grad[0, 0].float(),
            weights.new_tensor(-3200.0 * 1024 / 1e10),
            atol=1e-7,
            rtol=0.01,
        )
    else:
        expected = -0.018 if case == "tiny_tv" else -0.15 / 4097
        torch.testing.assert_close(
            grad[0, 0].float(), weights.new_tensor(expected), atol=1e-7, rtol=0.01
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("checked", [False, True])
def test_mixed_backprojection_scales_before_markov_accumulation(dtype, checked):
    device = _require_triton_accelerator()
    h = torch.zeros(4, 1, device=device, dtype=dtype, requires_grad=True)
    lm = torch.tensor([[2e38], [-2e38]], dtype=dtype, device=device)
    mi = torch.full_like(h, 2e38)
    w2 = torch.zeros(2, 1, device=device, requires_grad=True)
    loss, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=h.detach(),
        ce_targets=torch.zeros(4, device=device, dtype=torch.long),
        active_weights=torch.ones(4, device=device),
        finite_target_hidden=torch.ones(4, dtype=torch.bool, device=device)
        if checked
        else None,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        chunk_size=2,
        use_triton=True,
        validate_labels=False,
        check_overflow_ratio=checked,
    )
    dh, dw = torch.autograd.grad(loss, (h, w2))
    assert (
        torch.isfinite(loss) and torch.isfinite(dh).all() and torch.isfinite(dw).all()
    )
    torch.testing.assert_close(
        dh.float(), torch.full_like(h, -5e36, dtype=torch.float32), rtol=0.01, atol=0
    )
    torch.testing.assert_close(dw, w2.new_tensor([[-1e37], [1e37]]), rtol=0.01, atol=0)


def test_mixed_uniform_logits_large_common_offset():
    device = _require_triton_accelerator()
    h = torch.full((3, 1), 2.0**26, device=device, requires_grad=True)
    lm = torch.ones(2, 1, device=device)
    loss, ce, tv, greedy, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm,
        active_target_hidden=h.detach(),
        ce_targets=torch.zeros(3, device=device, dtype=torch.long),
        active_weights=torch.ones(3, device=device),
        finite_target_hidden=None,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=True,
        chunk_size=2,
        use_triton=True,
        validate_labels=False,
        check_overflow_ratio=False,
    )
    torch.testing.assert_close(ce, torch.full_like(ce, 0.69314718))
    torch.testing.assert_close(tv, torch.zeros_like(tv))
    torch.testing.assert_close(greedy, torch.full_like(greedy, 0.5))
    torch.testing.assert_close(torch.autograd.grad(loss, h)[0], torch.zeros_like(h))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_preflight_and_merge_in_tile_at_production_tile_width(dtype):
    """Compile and verify STATS_ONLY + MERGE_IN_TILE at BLOCK_SIZE=4096/2048 (UB check)."""
    device = _require_triton_accelerator()
    n, hidden, rank, vocab = 6, 16, 8, 4097
    torch.manual_seed(123)
    h = (torch.randn(n, hidden, device=device, dtype=dtype) * 0.1).requires_grad_()
    mi = (torch.randn(n, rank, device=device, dtype=dtype) * 0.1).requires_grad_()
    w2 = (torch.randn(vocab, rank, device=device) * 0.05).requires_grad_()
    lm = torch.randn(vocab, hidden, device=device, dtype=dtype) * 0.05
    lm[0, 0], lm[1, 0] = 2.0, -2.0
    th = torch.randn_like(h) * 0.1
    # Force target projection overflow on the final row so preflight (STATS_ONLY)
    # and FP16 MERGE_IN_TILE are both compiled and exercised at vocab=4097.
    th[-1, 0] = torch.finfo(dtype).max
    labels = torch.tensor([0, 1, 2, 4095, 4096, 17], device=device, dtype=torch.long)
    weights = torch.tensor([1.0, 1.5, 0.5, 2.0, 1.0, 4.0], device=device)

    kwargs = dict(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=torch.isfinite(th).all(-1),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        compute_greedy=True,
        compute_top5=True,
    )
    ref = _eager_reference(**kwargs)
    assert not ref[-1][-1]
    expected_grads = torch.autograd.grad(ref[0], (h, mi, w2))

    res = fused_chunked_dspark_vocab_loss(
        **kwargs,
        has_target=True,
        chunk_size=4,
        use_triton=True,
        validate_labels=False,
        check_overflow_ratio=True,
    )
    actual_grads = torch.autograd.grad(res[0], (h, mi, w2))

    assert torch.equal(res[-1], ref[-1])
    tol = 5e-5 if dtype == torch.float32 else 5e-3
    torch.testing.assert_close(res[0], ref[0], atol=tol, rtol=tol)
    torch.testing.assert_close(res[3][:-1], ref[3][:-1], atol=tol, rtol=tol)
    for actual, wanted in zip(actual_grads, expected_grads, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, wanted, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "case", [None, "nan", "inf", "neg_inf", "target_ovf", "head_ovf", "head_nan"]
)
def test_select_chunked_targets_special_values_on_device(dtype, case):
    """Verify device amax/amin NaN propagation and bound detection on NPU/CUDA."""
    from verl_speco.backends.target_hidden import (
        invalidate_target_head_bound,
        select_chunked_targets,
    )

    device = _require_triton_accelerator()
    target = torch.ones(4, 16, device=device, dtype=dtype)
    target[1, 0] = float("nan")  # Inactive row must not disable fast path.
    mask = torch.tensor([True, False, True, True], device=device)
    rows = mask.nonzero(as_tuple=True)[0]
    head = torch.ones(32, 16, device=device, dtype=dtype)
    if case == "nan":
        target[2, 3] = float("nan")
    elif case == "inf":
        target[2, 3] = float("inf")
    elif case == "neg_inf":
        target[2, 3] = float("-inf")
    elif case == "target_ovf":
        target[2, 3] = torch.finfo(dtype).max
    elif case == "head_ovf":
        head[5, 3] = -torch.finfo(dtype).max
    elif case == "head_nan":
        head[5, 3] = float("nan")

    selected, bounded = select_chunked_targets(target, mask, rows, head, dtype)
    assert bounded == (case is None)
    torch.testing.assert_close(selected, target[mask], equal_nan=True)
    invalidate_target_head_bound(head)


def test_head_abs_max_data_rebind_and_weakref_release_on_accelerator():
    from verl_speco.backends.target_hidden import _head_abs_max, select_chunked_targets

    device = _require_triton_accelerator()
    dtype = torch.float16
    head = torch.nn.Parameter(
        torch.ones(16, 16, device=device, dtype=dtype), requires_grad=False
    )
    target = torch.zeros(2, 16, device=device, dtype=dtype)
    target[0, 0], target[1, 0] = 1, 256
    rows = torch.arange(2, device=device)
    mask = torch.ones(2, device=device, dtype=torch.bool)
    old_storage = weakref.ref(head.untyped_storage())
    assert select_chunked_targets(target, mask, rows, head, dtype)[1]
    assert _head_abs_max(head) is _head_abs_max(head)
    assert old_storage() is not None
    assert head._version == 0
    replacement = torch.zeros_like(head)
    replacement[:8, 0] = 512
    replacement[8:, 0] = -512
    head.data = replacement
    gc.collect()
    assert old_storage() is None
    assert head._version == 0
    selected, bounded = select_chunked_targets(target, mask, rows, head, dtype)
    assert not bounded
    assert _head_abs_max(head).item() == 512

    # The second target now overflows FP16. Its CE still contributes, but
    # only the first chunk contributes to the L1 denominator.
    hidden = torch.zeros_like(target, requires_grad=True)
    args = dict(
        active_hidden=hidden,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=head,
        active_target_hidden=selected,
        ce_targets=rows,
        active_weights=torch.ones(2, device=device),
        finite_target_hidden=torch.isfinite(selected).all(-1),
        ce_loss_alpha=1.0,
        l1_loss_alpha=1.0,
        compute_greedy=False,
        compute_top5=False,
    )
    ref = _eager_reference(**args)
    assert ref[-1].tolist() == [True, False]
    result = fused_chunked_dspark_vocab_loss(
        **args,
        has_target=True,
        chunk_size=1,
        check_overflow_ratio=not bounded,
        validate_labels=False,
        use_triton=True,
    )
    assert torch.equal(result[-1], ref[-1])
    torch.testing.assert_close(
        torch.autograd.grad(result[0], hidden)[0],
        torch.autograd.grad(ref[0], hidden)[0],
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_tv_only_triton_matches_eager_on_device(dtype):
    """Cover HAS_CE_GRAD=False, HAS_TV_GRAD=True on device without ~constexpr(False)."""
    device = _require_triton_accelerator()
    torch.manual_seed(211)
    n, hidden, rank, vocab = 8, 16, 8, 4097
    h = (torch.randn(n, hidden, device=device, dtype=dtype) * 0.1).requires_grad_()
    mi = (torch.randn(n, rank, device=device, dtype=dtype) * 0.1).requires_grad_()
    w2 = (torch.randn(vocab, rank, device=device) * 0.05).requires_grad_()
    lm = torch.randn(vocab, hidden, device=device, dtype=dtype) * 0.05
    th = torch.randn_like(h) * 0.1
    labels = torch.randint(0, vocab, (n,), device=device)
    weights = torch.rand(n, device=device) + 0.1

    kwargs = dict(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=None,
        ce_loss_alpha=0.0,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=True,
        compute_top5=True,
        chunk_size=5,
        validate_labels=False,
        check_overflow_ratio=False,
    )
    l_ref, ce_ref, tv_ref, gr_ref, t1_ref, t5_ref, val_ref = (
        fused_chunked_dspark_vocab_loss(**kwargs, use_triton=False)
    )
    g_ref = torch.autograd.grad(l_ref, (h, mi, w2))

    l_tri, ce_tri, tv_tri, gr_tri, t1_tri, t5_tri, val_tri = (
        fused_chunked_dspark_vocab_loss(**kwargs, use_triton=True)
    )
    g_tri = torch.autograd.grad(l_tri, (h, mi, w2))

    tol = 5e-5 if dtype == torch.float32 else 3e-3
    torch.testing.assert_close(l_tri, l_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(tv_tri, tv_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(gr_tri, gr_ref, atol=tol, rtol=tol)
    assert torch.equal(val_tri, val_ref)
    for a, b in zip(g_tri, g_ref, strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def test_online_stats_leading_neg_inf_tile_and_nan_in_neg_inf_tile_on_device():
    """Leading -inf tile must not poison later finite tiles, while NaN still propagates."""
    from verl_speco.ops.dspark_fused_chunked_loss import _run_chunk_joint_kernel

    device = _require_triton_accelerator()
    vocab = 8192  # 2 tiles at BLOCK_SIZE=4096
    # Row 0: tile 0 all -inf, tile 1 finite -> must be finite (matches log_softmax).
    # Row 1: tile 0 all -inf EXCEPT one NaN, tile 1 finite -> must stay NaN/invalid.
    # Row 2: entire row -inf -> must be invalid (ce=NaN, target_valid=False, greedy=0).
    draft = torch.zeros(3, vocab, device=device, dtype=torch.bfloat16)
    draft[0, :4096] = float("-inf")
    draft[1, :4096] = float("-inf")
    draft[1, 17] = float("nan")
    draft[2, :] = float("-inf")
    target = torch.zeros(3, vocab, device=device, dtype=torch.bfloat16)
    target[0, :4096] = float("-inf")
    target[1, :4096] = float("-inf")
    target[1, 17] = float("nan")
    target[2, :] = float("-inf")
    labels = torch.tensor([4096, 4096, 4096], device=device, dtype=torch.long)
    w = torch.ones(3, device=device, dtype=torch.float32)

    def run(use_triton: bool):
        d = draft.clone()
        t = target.clone()
        outs = (
            torch.empty(3, device=device, dtype=torch.float32),
            torch.zeros(3, device=device, dtype=torch.float32),
            torch.zeros(3, device=device, dtype=torch.float32),
            torch.empty(3, device=device, dtype=torch.long),
            torch.zeros(
                3, device=device, dtype=torch.int32 if use_triton else torch.bool
            ),
        )
        grad, _ = _run_chunk_joint_kernel(
            d,
            t,
            labels,
            w,
            w,
            has_target=True,
            compute_greedy=True,
            compute_grad=True,
            has_ce_grad=True,
            has_tv_grad=True,
            use_triton=use_triton,
            stats_only=False,
            merge_in_tile=False,
            outputs=outs,
        )
        return outs, grad

    (ce_e, tv_e, gr_e, t1_e, val_e), g_e = run(False)
    (ce_t, tv_t, gr_t, t1_t, val_t), g_t = run(True)

    assert torch.isfinite(ce_t[0]) and val_t[0].item() == 1
    assert torch.isnan(ce_t[1]) and val_t[1].item() == 0 and gr_t[1].item() == 0.0
    assert (
        (not torch.isfinite(ce_t[2])) and val_t[2].item() == 0 and gr_t[2].item() == 0.0
    )
    torch.testing.assert_close(ce_t[0], ce_e[0], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(tv_t, tv_e, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(gr_t, gr_e, atol=1e-4, rtol=1e-4)
    assert torch.equal(val_t.bool(), val_e.bool())
    assert g_t is not None and g_e is not None
    torch.testing.assert_close(g_t.float(), g_e.float(), atol=2e-3, rtol=2e-3)
