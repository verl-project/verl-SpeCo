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
