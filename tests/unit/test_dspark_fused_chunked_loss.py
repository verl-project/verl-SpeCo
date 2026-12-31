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

import copy
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl_speco.ops.dspark_fused_chunked_loss import fused_chunked_dspark_vocab_loss


def _reference_vocab_loss(
    *,
    active_hidden: torch.Tensor,
    markov_in: torch.Tensor | None,
    markov_w2: torch.Tensor | None,
    lm_head: torch.Tensor,
    target_hidden: torch.Tensor | None,
    labels: torch.Tensor,
    weights: torch.Tensor,
    ce_alpha: float,
    l1_alpha: float,
    compute_greedy: bool,
):
    logits = F.linear(active_hidden, lm_head)
    if markov_in is not None and markov_w2 is not None:
        logits = logits + F.linear(markov_in, markov_w2)
    ce_raw = F.cross_entropy(logits.float(), labels, reduction="none")
    ce_den = weights.float().sum().clamp(min=1e-6)
    ce_loss = (ce_raw * weights.float()).sum() / ce_den

    tv_raw = torch.zeros_like(ce_raw)
    greedy_acc = torch.zeros_like(ce_raw)
    l1_loss = ce_loss.new_zeros(())
    if target_hidden is not None:
        target_valid = torch.isfinite(target_hidden).all(dim=-1)
        safe_th = torch.where(
            target_valid.unsqueeze(-1), target_hidden, torch.zeros_like(target_hidden)
        )
        t_logits = F.linear(safe_th, lm_head)
        dp = torch.softmax(logits.float(), dim=-1)
        tp = torch.softmax(t_logits.float(), dim=-1)
        l1_dist = (dp - tp).abs().sum(dim=-1)
        tv_raw = 0.5 * l1_dist
        if compute_greedy:
            greedy_acc = torch.where(
                target_valid,
                tp.gather(-1, logits.argmax(dim=-1, keepdim=True)).squeeze(-1),
                torch.zeros_like(tv_raw),
            )
        if l1_alpha > 0:
            l1_w = weights.float() * target_valid.float()
            l1_loss = (l1_dist * l1_w).sum() / l1_w.sum().clamp(min=1e-6)

    loss = ce_alpha * ce_loss + l1_alpha * l1_loss
    top1 = logits.argmax(dim=-1)
    top5 = logits.topk(min(5, logits.size(-1)), dim=-1).indices
    top5_hits = top5.eq(labels.unsqueeze(-1)).any(dim=-1).float().sum()
    return loss, ce_raw, tv_raw, greedy_acc, top1, top5_hits


@pytest.mark.parametrize("with_markov", [True, False])
@pytest.mark.parametrize("l1_alpha", [0.45, 0.0])
@pytest.mark.parametrize("compute_greedy", [False, True])
@pytest.mark.parametrize("chunk_size", [5, 16])
def test_fused_chunked_vocab_loss_exact_forward_and_grad_parity(
    with_markov: bool,
    l1_alpha: float,
    compute_greedy: bool,
    chunk_size: int,
):
    torch.manual_seed(123)
    n, h_dim, r_dim, vocab = 19, 16, 6, 47
    lm_head = torch.randn(vocab, h_dim, dtype=torch.float32) * 0.2
    h0 = torch.randn(n, h_dim, dtype=torch.float32)
    m0 = torch.randn(n, r_dim, dtype=torch.float32) * 0.2 if with_markov else None
    w2_0 = torch.randn(vocab, r_dim, dtype=torch.float32) * 0.2 if with_markov else None
    has_target = l1_alpha > 0.0 or compute_greedy
    th = torch.randn(n, h_dim, dtype=torch.float32) if has_target else None
    if th is not None:
        # Inject one non-finite target row to verify exact masking parity.
        th[3, 0] = float("nan")
    labels = torch.randint(0, vocab, (n,), dtype=torch.long)
    weights = torch.rand(n, dtype=torch.float32) + 0.1
    upstream_scale = 2.75

    # Reference
    h_ref = h0.clone().requires_grad_(True)
    m_ref = m0.clone().requires_grad_(True) if m0 is not None else None
    w2_ref = w2_0.clone().requires_grad_(True) if w2_0 is not None else None
    loss_ref, ce_ref, tv_ref, greedy_ref, top1_ref, top5_ref = _reference_vocab_loss(
        active_hidden=h_ref,
        markov_in=m_ref,
        markov_w2=w2_ref,
        lm_head=lm_head,
        target_hidden=th,
        labels=labels,
        weights=weights,
        ce_alpha=0.1,
        l1_alpha=l1_alpha,
        compute_greedy=compute_greedy,
    )
    (loss_ref * upstream_scale).backward()

    # Fused chunked (eager backend on CPU)
    h_fus = h0.clone().requires_grad_(True)
    m_fus = m0.clone().requires_grad_(True) if m0 is not None else None
    w2_fus = w2_0.clone().requires_grad_(True) if w2_0 is not None else None
    # Pass raw ``th`` (still containing NaN on row 3!) to prove no 0*NaN leakage.
    finite_th = torch.isfinite(th).all(dim=-1) if th is not None else None
    loss_fus, ce_fus, tv_fus, greedy_fus, top1_fus, top5_fus, tv_valid_fus = (
        fused_chunked_dspark_vocab_loss(
            active_hidden=h_fus,
            markov_in=m_fus,
            markov_w2_weight=w2_fus,
            lm_head_weight=lm_head,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=finite_th,
            ce_loss_alpha=0.1,
            l1_loss_alpha=l1_alpha,
            has_target=has_target,
            compute_greedy=compute_greedy,
            compute_top5=True,
            chunk_size=chunk_size,
            use_triton=False,
        )
    )
    (loss_fus * upstream_scale).backward()

    torch.testing.assert_close(loss_fus, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ce_fus, ce_ref, atol=1e-5, rtol=1e-5)
    if has_target:
        assert finite_th is not None
        assert torch.equal(tv_valid_fus, finite_th)
        assert torch.isfinite(tv_fus).all()
        torch.testing.assert_close(
            tv_fus[finite_th], tv_ref[finite_th], atol=1e-5, rtol=1e-5
        )
        if compute_greedy:
            assert torch.isfinite(greedy_fus).all()
            torch.testing.assert_close(
                greedy_fus[finite_th], greedy_ref[finite_th], atol=1e-5, rtol=1e-5
            )
    assert torch.equal(top1_fus, top1_ref)
    torch.testing.assert_close(top5_fus, top5_ref, atol=0.0, rtol=0.0)
    assert torch.isfinite(h_fus.grad).all()
    torch.testing.assert_close(h_fus.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if with_markov:
        assert m_fus is not None and m_ref is not None
        assert w2_fus is not None and w2_ref is not None
        assert torch.isfinite(m_fus.grad).all() and torch.isfinite(w2_fus.grad).all()
        torch.testing.assert_close(m_fus.grad, m_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w2_fus.grad, w2_ref.grad, atol=1e-5, rtol=1e-5)


def test_fused_chunked_vocab_loss_tv_only_and_confidence_only():
    torch.manual_seed(321)
    n, h_dim, vocab = 11, 8, 29
    lm_head = torch.randn(vocab, h_dim) * 0.2
    h0 = torch.randn(n, h_dim)
    th = torch.randn(n, h_dim)
    th[2, 0] = float("nan")
    labels = torch.randint(0, vocab, (n,))
    weights = torch.rand(n) + 0.1
    finite_th = torch.isfinite(th).all(dim=-1)

    # 1) TV-only (ce_alpha=0.0, l1_alpha=0.9)
    h_ref = h0.clone().requires_grad_(True)
    loss_ref, _, _, _, _, _ = _reference_vocab_loss(
        active_hidden=h_ref,
        markov_in=None,
        markov_w2=None,
        lm_head=lm_head,
        target_hidden=th,
        labels=labels,
        weights=weights,
        ce_alpha=0.0,
        l1_alpha=0.9,
        compute_greedy=False,
    )
    loss_ref.backward()

    h_fus = h0.clone().requires_grad_(True)
    loss_fus, _, tv_fus, _, _, _, tv_valid = fused_chunked_dspark_vocab_loss(
        active_hidden=h_fus,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=finite_th,
        ce_loss_alpha=0.0,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        compute_top5=False,
        chunk_size=4,
        use_triton=False,
    )
    loss_fus.backward()
    torch.testing.assert_close(loss_fus, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_fus.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(tv_fus).all()
    assert torch.equal(tv_valid, finite_th)

    # 2) Confidence-only (ce_alpha=0.0, l1_alpha=0.0): no vocab backward needed.
    h_conf = h0.clone().requires_grad_(True)
    loss_conf, _, tv_conf, greedy_conf, top1_conf, _, tv_valid_conf = (
        fused_chunked_dspark_vocab_loss(
            active_hidden=h_conf,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm_head,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=finite_th,
            ce_loss_alpha=0.0,
            l1_loss_alpha=0.0,
            has_target=True,
            compute_greedy=True,
            compute_top5=False,
            chunk_size=4,
            use_triton=False,
        )
    )
    assert float(loss_conf.item()) == 0.0
    assert torch.isfinite(tv_conf).all() and torch.isfinite(greedy_conf).all()
    assert top1_conf.shape == (n,)
    assert torch.equal(tv_valid_conf, finite_th)


def test_fused_chunked_vocab_loss_no_grad_eval_mode():
    torch.manual_seed(7)
    n, h_dim, vocab = 12, 8, 24
    lm_head = torch.randn(vocab, h_dim)
    h = torch.randn(n, h_dim)
    th = torch.randn(n, h_dim)
    labels = torch.randint(0, vocab, (n,))
    weights = torch.ones(n)
    with torch.no_grad():
        loss, ce, tv, greedy, top1, top5, tv_valid = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm_head,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=torch.ones(n, dtype=torch.bool),
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.45,
            has_target=True,
            compute_greedy=True,
            compute_top5=False,
            chunk_size=4,
            use_triton=False,
        )
    assert not loss.requires_grad
    assert torch.isfinite(loss)
    assert (
        ce.shape == (n,)
        and tv.shape == (n,)
        and greedy.shape == (n,)
        and top1.shape == (n,)
    )
    assert top5.item() == 0.0
    assert tv_valid.all()


def test_tv_grad_normalization_disjoint_invalid_draft_and_target_rows():
    """Review P1 #2: disjoint invalid draft row & invalid target row must keep exact TV grad."""
    lm_head = torch.eye(2, dtype=torch.float32)
    # Row 0: draft invalid only; Row 1: target invalid only; Row 2: both valid.
    h0 = torch.tensor(
        [[float("nan"), 0.0], [0.2, -0.3], [0.5, -0.5]], dtype=torch.float32
    )
    th = torch.tensor(
        [[0.1, -0.1], [float("nan"), 0.0], [-0.4, 0.6]], dtype=torch.float32
    )
    labels = torch.tensor([0, 1, 0], dtype=torch.long)
    weights = torch.ones(3, dtype=torch.float32)

    # Exact reference on finite subsets
    h_ref = h0.clone().requires_grad_(True)
    logits_ref = F.linear(
        torch.where(torch.isfinite(h_ref), h_ref, torch.zeros_like(h_ref)), lm_head
    )
    ce_all = F.cross_entropy(logits_ref, labels, reduction="none")
    finite_draft = torch.isfinite(h0).all(dim=-1)
    finite_target = torch.isfinite(th).all(dim=-1)
    ce_loss_ref = (ce_all[finite_draft] * weights[finite_draft]).sum() / weights[
        finite_draft
    ].sum()
    dist_valid = finite_draft & finite_target
    dp_ref = torch.softmax(logits_ref[dist_valid], dim=-1)
    tp_ref = torch.softmax(F.linear(th[dist_valid], lm_head), dim=-1)
    l1_loss_ref = (dp_ref - tp_ref).abs().sum(dim=-1).mean()
    loss_ref = 0.1 * ce_loss_ref + 0.9 * l1_loss_ref
    loss_ref.backward()

    h_fus = h0.clone().requires_grad_(True)
    loss_fus, _, _, _, _, _, tv_valid = fused_chunked_dspark_vocab_loss(
        active_hidden=h_fus,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=finite_target,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        compute_top5=False,
        chunk_size=2,
        use_triton=False,
    )
    loss_fus.backward()

    assert torch.equal(tv_valid, finite_target)
    torch.testing.assert_close(loss_fus, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(h_fus.grad).all()
    torch.testing.assert_close(h_fus.grad[1:], h_ref.grad[1:], atol=1e-5, rtol=1e-5)


def test_fp16_grad_scaler_upstream_scale_does_not_overflow():
    """Review P2 #4: GradScaler default scale 65536 (> FP16 max 65504) must not overflow."""
    lm_head = torch.eye(2, dtype=torch.float16)
    h_fus = torch.zeros(1, 2, dtype=torch.float16, requires_grad=True)
    m_fus = torch.zeros(1, 2, dtype=torch.float16, requires_grad=True)
    w2_fus = torch.eye(2, dtype=torch.float16, requires_grad=True)
    labels = torch.tensor([0], dtype=torch.long)
    weights = torch.ones(1, dtype=torch.float32)

    loss_fus, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h_fus,
        markov_in=m_fus,
        markov_w2_weight=w2_fus,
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
        chunk_size=1,
        use_triton=False,
    )
    (loss_fus * 65536.0).backward()

    expected = torch.tensor([[-32768.0, 32768.0]], dtype=torch.float16)
    assert torch.isfinite(h_fus.grad).all()
    assert torch.isfinite(m_fus.grad).all()
    assert torch.isfinite(w2_fus.grad).all()
    torch.testing.assert_close(h_fus.grad, expected, atol=0.0, rtol=0.0)
    torch.testing.assert_close(m_fus.grad, expected, atol=0.0, rtol=0.0)


def test_fp16_target_projection_overflow_excluded_from_l1_and_grad():
    """Review P2 #5 + #2: finite target_hidden overflowing in FP16 projection must be masked."""
    lm_head = torch.tensor([[1000.0, 0.0], [-1000.0, 0.0]], dtype=torch.float16)
    # Row 0: finite target_hidden [100, 0] -> target_logits [inf, -inf] in FP16!
    # Row 1: finite target_hidden [0.001, 0] -> target_logits [1.0, -1.0] (valid).
    h0 = torch.tensor([[0.0, 0.0], [-0.0005, 0.0]], dtype=torch.float16)
    th = torch.tensor([[100.0, 0.0], [0.001, 0.0]], dtype=torch.float16)
    labels = torch.tensor([0, 0], dtype=torch.long)
    weights = torch.ones(2, dtype=torch.float32)
    finite_th = torch.isfinite(th).all(dim=-1)
    assert (
        finite_th.all()
    )  # Input hidden is finite; overflow happens during projection!

    # Reference: only row 1 has valid target logits.
    h_ref = h0.clone().requires_grad_(True)
    dl_ref = F.linear(h_ref, lm_head).float()
    tl_ref_row1 = F.linear(th[1:2], lm_head).float()
    ce_ref = F.cross_entropy(dl_ref, labels, reduction="none").mean()
    dp1 = torch.softmax(dl_ref[1:2], dim=-1)
    tp1 = torch.softmax(tl_ref_row1, dim=-1)
    l1_ref = (dp1 - tp1).abs().sum(dim=-1).mean()
    loss_ref = 0.1 * ce_ref + 0.9 * l1_ref
    loss_ref.backward()

    h_fus = h0.clone().requires_grad_(True)
    loss_fus, _, tv_fus, _, _, _, tv_valid = fused_chunked_dspark_vocab_loss(
        active_hidden=h_fus,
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
        compute_top5=False,
        chunk_size=2,
        use_triton=False,
    )
    loss_fus.backward()

    assert torch.equal(tv_valid, torch.tensor([False, True]))
    torch.testing.assert_close(loss_fus, loss_ref, atol=1e-3, rtol=1e-3)
    assert torch.isfinite(h_fus.grad).all()
    torch.testing.assert_close(
        h_fus.grad.float(), h_ref.grad.float(), atol=5e-2, rtol=1e-2
    )


def test_eager_identical_distributions_produce_zero_tv_grad():
    """Review P2 #6: identical draft/target logits [0, 1.375] must yield exact zero TV grad."""
    lm_head = torch.eye(2, dtype=torch.float32)
    h = torch.tensor([[0.0, 1.375]], dtype=torch.float32, requires_grad=True)
    th = torch.tensor([[0.0, 1.375]], dtype=torch.float32)
    labels = torch.tensor([1], dtype=torch.long)
    weights = torch.ones(1, dtype=torch.float32)

    loss, _, tv, _, _, _, tv_valid = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=th,
        ce_targets=labels,
        active_weights=weights,
        finite_target_hidden=torch.ones(1, dtype=torch.bool),
        ce_loss_alpha=0.0,
        l1_loss_alpha=1.0,
        has_target=True,
        compute_greedy=False,
        compute_top5=False,
        chunk_size=1,
        use_triton=False,
    )
    loss.backward()

    assert tv_valid.all()
    torch.testing.assert_close(tv, torch.zeros_like(tv), atol=1e-6, rtol=0.0)
    torch.testing.assert_close(h.grad, torch.zeros_like(h.grad), atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("with_markov", [False, True])
def test_cpu_bf16_autocast_with_fp32_inputs_does_not_raise(with_markov: bool):
    """Review P2 #7: forced chunked eager under CPU BF16 autocast with FP32 inputs."""
    torch.manual_seed(11)
    n, h_dim, r_dim, vocab = 6, 8, 4, 16
    lm_head = torch.randn(vocab, h_dim, dtype=torch.float32) * 0.1
    h = torch.randn(n, h_dim, dtype=torch.float32, requires_grad=True)
    m = (
        (torch.randn(n, r_dim, dtype=torch.float32) * 0.1).requires_grad_(True)
        if with_markov
        else None
    )
    w2 = (
        (torch.randn(vocab, r_dim, dtype=torch.float32) * 0.1).requires_grad_(True)
        if with_markov
        else None
    )
    th = torch.randn(n, h_dim, dtype=torch.float32)
    labels = torch.randint(0, vocab, (n,))
    weights = torch.ones(n, dtype=torch.float32)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss, _, _, _, _, _, _ = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=m,
            markov_w2_weight=w2,
            lm_head_weight=lm_head,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=torch.ones(n, dtype=torch.bool),
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.45,
            has_target=True,
            compute_greedy=True,
            compute_top5=True,
            chunk_size=4,
            use_triton=False,
        )
    loss.backward()
    assert torch.isfinite(loss)
    assert (
        h.grad is not None
        and h.grad.dtype == torch.float32
        and torch.isfinite(h.grad).all()
    )
    if with_markov:
        assert m is not None and m.grad is not None and torch.isfinite(m.grad).all()
        assert w2 is not None and w2.grad is not None and torch.isfinite(w2.grad).all()


@pytest.mark.parametrize("markov_head_type", ["vanilla", "gated", "none"])
@pytest.mark.parametrize("conf_mode", ["probabilistic", "greedy"])
def test_dspark_training_model_full_parity_legacy_vs_fused_chunked(
    markov_head_type: str,
    conf_mode: str,
    monkeypatch,
):
    dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    dspark_models = pytest.importorskip("verl_speco.models.dspark")
    DSparkTrainingModel = dspark_backend.DSparkTrainingModel
    DSparkConfig = dspark_models.DSparkConfig
    DSparkDraftModel = dspark_models.DSparkDraftModel

    torch.manual_seed(99)
    cfg = DSparkConfig(
        vocab_size=32,
        mask_token_id=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=0 if markov_head_type == "none" else 6,
        markov_head_type="vanilla" if markov_head_type == "none" else markov_head_type,
        confidence_head_alpha=1.0,
        confidence_head_with_markov=(markov_head_type != "none"),
    )
    base_draft = DSparkDraftModel(cfg)
    common_kwargs = dict(
        block_size=4,
        num_anchors=4,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        confidence_head_alpha=1.0,
        l1_chunk_size=8,
        distribution_loss_impl="eager",
        confidence_target_mode=conf_mode,
    )
    legacy = DSparkTrainingModel(
        draft_model=copy.deepcopy(base_draft),
        fused_chunked_loss="false",
        **common_kwargs,
    )
    fused = DSparkTrainingModel(
        draft_model=copy.deepcopy(base_draft),
        fused_chunked_loss="true",
        fused_chunk_size=6,
        **common_kwargs,
    )

    input_ids = torch.randint(0, 31, (1, 20))
    hidden_list = [torch.randn(1, 20, 16), torch.randn(1, 20, 16)]
    loss_mask = torch.ones(1, 20)
    lm_head_weight = torch.randn(32, 16) * 0.1
    target_last_hidden = torch.randn(1, 20, 16)

    # Identical RNG seed so anchor sampling selects the exact same anchors!
    torch.manual_seed(2026)
    loss_leg, acc_leg, _, _, _, diag_leg = legacy(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss_leg.backward()

    torch.manual_seed(2026)
    calls = []

    def check_fast_path(**kwargs):
        calls.append(kwargs["check_overflow_ratio"])
        assert kwargs["finite_target_hidden"] is None
        return fused_chunked_dspark_vocab_loss(**kwargs)

    monkeypatch.setattr(
        dspark_backend, "fused_chunked_dspark_vocab_loss", check_fast_path
    )
    loss_fus, acc_fus, _, _, _, diag_fus = fused(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss_fus.backward()
    assert calls == [False]

    torch.testing.assert_close(loss_fus, loss_leg, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(acc_fus, acc_leg, atol=1e-5, rtol=1e-5)
    for key in (
        "ce_loss_sum",
        "l1_loss_sum",
        "confidence_loss_sum",
        "confidence_accept_rate_sum",
        "top1_correct_count",
        "top5_correct_count",
    ):
        torch.testing.assert_close(diag_fus[key], diag_leg[key], atol=1e-4, rtol=1e-4)

    for (name_l, p_l), (name_f, p_f) in zip(
        legacy.named_parameters(), fused.named_parameters(), strict=True
    ):
        assert name_l == name_f
        if p_l.grad is None:
            assert p_f.grad is None
        else:
            assert p_f.grad is not None
            torch.testing.assert_close(p_f.grad, p_l.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    ("source", "counts"), [("labels", [3, 1, 1, 0]), ("target_argmax", [3, 3, 1, 1])]
)
def test_legacy_dspark_path_masks_out_of_bounds_labels_consistently(source, counts):
    backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    models = pytest.importorskip("verl_speco.models.dspark")

    torch.manual_seed(42)
    vocab = 32
    cfg = models.DSparkConfig(
        vocab_size=vocab,
        mask_token_id=vocab - 1,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=4,
    )
    draft = models.DSparkDraftModel(cfg)
    # Keep real Markov indexing but give both paths identical, exactly
    # representable logits so projection rounding cannot obscure mask parity.
    with torch.no_grad():
        draft.markov_head.markov_w1.weight.fill_(1)
        draft.markov_head.markov_w2.weight.zero_()
        draft.markov_head.markov_w2.weight[2, 0] = 128
    # Two internal sentinels, a trailing sentinel and an invalid label anchor.
    # Valid tokens after a sentinel must never restart supervision in the block.
    labels = torch.tensor(
        [
            [1, 2, -100, 3, 4],
            [1, 2, vocab + 5, 3, 4],
            [1, 2, 3, 4, -100],
            [-100, 2, 3, 4, 5],
        ]
    ).reshape(1, -1)
    inputs = dict(
        input_ids=torch.arange(20).unsqueeze(0),
        label_ids=labels,
        loss_mask=torch.ones(1, 20),
        hidden_states_list=[torch.randn(1, 20, 16) for _ in range(2)],
        lm_head_weight=torch.zeros(vocab, 16),
        target_last_hidden_states=torch.randn(1, 20, 16),
        preselected_anchor_positions=torch.tensor([[0, 5, 10, 15]]),
        preselected_anchor_keep_mask=torch.ones(1, 4, dtype=torch.bool),
    )

    def run(mode):
        model = backend.DSparkTrainingModel(
            draft_model=draft,
            block_size=4,
            num_anchors=4,
            ce_target_source=source,
            fused_chunked_loss=mode,
            distribution_loss_impl="eager",
        )
        loss, accuracy, per_loss, per_acc, per_count, diagnostics = model(**inputs)
        # target_argmax always dispatches to legacy after the shared masking.
        assert model._logged_fused_chunked_loss == (
            mode == "true" and source == "labels"
        )
        assert per_count.tolist() == counts
        assert diagnostics["active_target_count"].item() == sum(counts)
        assert torch.isfinite(loss)
        return loss, accuracy, per_loss, per_acc, per_count

    torch.testing.assert_close(run("false"), run("true"), atol=0, rtol=0)


@pytest.mark.parametrize("conf_mode", ["probabilistic", "greedy"])
def test_dspark_training_model_nan_draft_hidden_row_does_not_corrupt_confidence_head(
    conf_mode: str,
):
    """Review P1 #1: one NaN row in draft_hidden must not taint confidence head grads or diag."""
    dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    dspark_models = pytest.importorskip("verl_speco.models.dspark")
    DSparkTrainingModel = dspark_backend.DSparkTrainingModel
    DSparkConfig = dspark_models.DSparkConfig
    DSparkDraftModel = dspark_models.DSparkDraftModel

    torch.manual_seed(101)
    cfg = DSparkConfig(
        vocab_size=32,
        mask_token_id=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=0,
        markov_head_type="vanilla",
        confidence_head_alpha=1.0,
        confidence_head_with_markov=False,
    )
    base_draft = DSparkDraftModel(cfg)
    common_kwargs = dict(
        block_size=4,
        num_anchors=4,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        confidence_head_alpha=1.0,
        l1_chunk_size=8,
        distribution_loss_impl="eager",
        confidence_target_mode=conf_mode,
    )
    legacy = DSparkTrainingModel(
        draft_model=copy.deepcopy(base_draft),
        fused_chunked_loss="false",
        **common_kwargs,
    )
    fused = DSparkTrainingModel(
        draft_model=copy.deepcopy(base_draft),
        fused_chunked_loss="true",
        fused_chunk_size=6,
        **common_kwargs,
    )

    def _inject_one_nan_row(_module, _inputs, output):
        out = output.clone()
        out[:, 0, :] = float("nan")
        return out

    legacy.draft_model.register_forward_hook(_inject_one_nan_row)
    fused.draft_model.register_forward_hook(_inject_one_nan_row)

    input_ids = torch.randint(0, 31, (1, 20))
    hidden_list = [torch.randn(1, 20, 16), torch.randn(1, 20, 16)]
    loss_mask = torch.ones(1, 20)
    lm_head_weight = torch.randn(32, 16) * 0.1
    target_last_hidden = torch.randn(1, 20, 16)

    torch.manual_seed(2026)
    loss_leg, *_, diag_leg = legacy(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss_leg.backward()

    torch.manual_seed(2026)
    loss_fus, *_, diag_fus = fused(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss_fus.backward()

    torch.testing.assert_close(loss_fus, loss_leg, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(diag_fus["confidence_pred_mean_sum"])
    assert torch.isfinite(diag_fus["confidence_accept_rate_sum"])
    torch.testing.assert_close(
        diag_fus["confidence_pred_mean_sum"],
        diag_leg["confidence_pred_mean_sum"],
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        diag_fus["confidence_accept_rate_sum"],
        diag_leg["confidence_accept_rate_sum"],
        atol=1e-4,
        rtol=1e-4,
    )
    for name, p_f in fused.draft_model.confidence_head.named_parameters():
        p_l = dict(legacy.draft_model.confidence_head.named_parameters())[name]
        assert p_f.grad is not None and torch.isfinite(p_f.grad).all(), f"NaN in {name}"
        torch.testing.assert_close(p_f.grad, p_l.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("conf_mode", ["probabilistic", "greedy"])
def test_dspark_training_model_fp16_target_projection_overflow_excluded_from_conf_and_l1(
    conf_mode: str,
):
    """Review P2 #5 in DSparkTrainingModel: overflowed target_logits excluded from L1 & conf."""
    dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    dspark_models = pytest.importorskip("verl_speco.models.dspark")
    DSparkTrainingModel = dspark_backend.DSparkTrainingModel
    DSparkConfig = dspark_models.DSparkConfig
    DSparkDraftModel = dspark_models.DSparkDraftModel

    torch.manual_seed(202)
    cfg = DSparkConfig(
        vocab_size=32,
        mask_token_id=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=0,
        markov_head_type="vanilla",
        confidence_head_alpha=1.0,
        confidence_head_with_markov=False,
    )
    draft = DSparkDraftModel(cfg).to(dtype=torch.float16)
    model = DSparkTrainingModel(
        draft_model=draft,
        block_size=4,
        num_anchors=2,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.45,
        confidence_head_alpha=1.0,
        distribution_loss_impl="eager",
        confidence_target_mode=conf_mode,
        fused_chunked_loss="true",
        fused_chunk_size=4,
    )
    input_ids = torch.randint(0, 31, (1, 16))
    hidden_list = [
        torch.randn(1, 16, 16, dtype=torch.float16) * 0.01,
        torch.randn(1, 16, 16, dtype=torch.float16) * 0.01,
    ]
    loss_mask = torch.ones(1, 16)
    # Huge lm_head rows so finite target_last_hidden rows with large magnitude overflow FP16.
    lm_head_weight = torch.randn(32, 16, dtype=torch.float16) * 50.0
    target_last_hidden = torch.randn(1, 16, 16, dtype=torch.float16) * 0.001
    # Make first half of target positions overflow FP16 after projection while remaining finite!
    target_last_hidden[:, :8, :] = 1000.0
    assert torch.isfinite(target_last_hidden).all()

    torch.manual_seed(303)
    loss, *_, diag = model(
        input_ids=input_ids,
        hidden_states_list=hidden_list,
        loss_mask=loss_mask,
        lm_head_weight=lm_head_weight,
        target_last_hidden_states=target_last_hidden,
    )
    loss.backward()

    assert torch.isfinite(loss)
    # Overflowed target rows must be dropped from BOTH L1 and confidence denominators.
    assert diag["l1_weighted_token_count"] < diag["ce_weighted_token_count"]
    assert diag["confidence_weighted_token_count"] < diag["ce_weighted_token_count"]
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"


def test_dspark_fused_chunked_eligibility_guards():
    """Verify fused chunked loss falls back cleanly for incompatible upstream modes."""
    dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    dspark_models = pytest.importorskip("verl_speco.models.dspark")
    DSparkTrainingModel = dspark_backend.DSparkTrainingModel
    DSparkConfig = dspark_models.DSparkConfig
    DSparkDraftModel = dspark_models.DSparkDraftModel

    cfg = DSparkConfig(
        vocab_size=32,
        mask_token_id=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=4,
    )
    lm_frozen = torch.randn(32, 16)
    lm_trainable = torch.randn(32, 16, requires_grad=True)

    model = DSparkTrainingModel(
        draft_model=DSparkDraftModel(cfg),
        block_size=4,
        num_anchors=2,
        fused_chunked_loss="auto",
    )
    assert not model._can_use_fused_chunked_loss(
        lm_head_weight=lm_frozen, use_fused_loss=False
    )
    assert model._can_use_fused_chunked_loss(
        lm_head_weight=lm_frozen, use_fused_loss=True
    )
    assert not model._can_use_fused_chunked_loss(
        lm_head_weight=lm_trainable, use_fused_loss=True
    )
    assert not model._can_use_fused_chunked_loss(
        lm_head_weight=lm_frozen, use_fused_loss=True, has_preselected_scales=True
    )

    model_dpace = DSparkTrainingModel(
        draft_model=DSparkDraftModel(cfg),
        block_size=4,
        num_anchors=2,
        per_position_loss_weight="dpace",
        fused_chunked_loss="true",
    )
    assert not model_dpace._can_use_fused_chunked_loss(
        lm_head_weight=lm_frozen, use_fused_loss=True
    )

    model_argmax = DSparkTrainingModel(
        draft_model=DSparkDraftModel(cfg),
        block_size=4,
        num_anchors=2,
        ce_target_source="target_argmax",
        fused_chunked_loss="true",
    )
    assert not model_argmax._can_use_fused_chunked_loss(
        lm_head_weight=lm_frozen, use_fused_loss=True
    )


def test_calculate_joint_settings_caps_npu_fp32_tile_for_ub():
    """Ascend 910B multi-buffered UB fits 4096 for 16-bit logits and 2048 for FP32."""
    from types import SimpleNamespace

    from verl_speco.ops.dspark_fused_chunked_loss import (
        MAX_FUSED_SIZE_NPU_FP32,
        _calculate_joint_settings,
    )
    from verl_speco.ops.dspark_fused_loss import MAX_FUSED_SIZE, MAX_FUSED_SIZE_NPU

    npu_dev = SimpleNamespace(type="npu")
    cuda_dev = SimpleNamespace(type="cuda")

    assert (
        _calculate_joint_settings(16385, npu_dev, torch.bfloat16)[0]
        == MAX_FUSED_SIZE_NPU
    )
    assert (
        _calculate_joint_settings(16385, npu_dev, torch.float16)[0]
        == MAX_FUSED_SIZE_NPU
    )
    assert (
        _calculate_joint_settings(16385, npu_dev, torch.float32)[0]
        == MAX_FUSED_SIZE_NPU_FP32
    )
    assert MAX_FUSED_SIZE_NPU_FP32 == 2048
    assert _calculate_joint_settings(1024, npu_dev, torch.float32)[0] == 1024
    assert _calculate_joint_settings(16385, cuda_dev, torch.float32)[0] == 32768
    assert (
        _calculate_joint_settings(151936, cuda_dev, torch.float32)[0] == MAX_FUSED_SIZE
    )


def test_fp16_unnormalized_markov_w2_grad_does_not_overflow():
    """Review P2: unnormalized FP16 markov_w2 grad (1024*256*0.5=131072 > 65504) must not overflow."""
    n_tokens = 1024
    lm_head = torch.zeros(2, 2, dtype=torch.float16)
    h_base = torch.zeros(n_tokens, 2, dtype=torch.float16)
    m_base = torch.zeros(n_tokens, 2, dtype=torch.float16)
    m_base[:, 0] = 256.0
    w2_base = torch.zeros(2, 2, dtype=torch.float16)
    labels = torch.zeros(n_tokens, dtype=torch.long)
    weights = torch.ones(n_tokens, dtype=torch.float32)

    # Legacy reference: divides by final_den in FP32 before back-projecting.
    h_ref = h_base.clone().requires_grad_(True)
    m_ref = m_base.clone().requires_grad_(True)
    w2_ref = w2_base.clone().requires_grad_(True)
    logits_ref = F.linear(h_ref, lm_head) + F.linear(m_ref, w2_ref)
    loss_ref = F.cross_entropy(logits_ref.float(), labels, reduction="mean")
    loss_ref.backward()

    h_fus = h_base.clone().requires_grad_(True)
    m_fus = m_base.clone().requires_grad_(True)
    w2_fus = w2_base.clone().requires_grad_(True)
    loss_fus, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h_fus,
        markov_in=m_fus,
        markov_w2_weight=w2_fus,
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
        use_triton=False,
    )
    loss_fus.backward()

    expected_w2_grad = torch.tensor([[-128.0, 0.0], [128.0, 0.0]], dtype=torch.float16)
    assert torch.isfinite(loss_fus)
    assert torch.isfinite(w2_fus.grad).all()
    assert torch.isfinite(h_fus.grad).all()
    assert torch.isfinite(m_fus.grad).all()
    torch.testing.assert_close(loss_fus, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w2_fus.grad, expected_w2_grad, atol=0.0, rtol=0.0)
    torch.testing.assert_close(w2_fus.grad, w2_ref.grad, atol=0.0, rtol=0.0)


def test_fp16_unnormalized_hidden_markov_in_and_large_weights_do_not_overflow():
    """Unnormalized FP16 d_hidden/d_markov_in and large uniform weights must match legacy."""
    n_tokens = 1024
    # Zero hidden/markov inputs keep logits=0 (finite loss=log(2)), while
    # weights=32768 makes unnormalized d_logits_c (>16384) and unnormalized
    # d_hidden/d_markov_in (weights * 0.5 * 8 = 131072 > 65504) overflow FP16
    # if projected or stored before final normalization.
    lm_head = torch.tensor([[8.0, 0.0], [-8.0, 0.0]], dtype=torch.float16)
    h_base = torch.zeros(n_tokens, 2, dtype=torch.float16)
    m_base = torch.zeros(n_tokens, 2, dtype=torch.float16)
    w2_base = torch.tensor([[8.0, 0.0], [-8.0, 0.0]], dtype=torch.float16)
    labels = torch.zeros(n_tokens, dtype=torch.long)
    weights = torch.full((n_tokens,), 32768.0, dtype=torch.float32)

    h_ref = h_base.clone().requires_grad_(True)
    m_ref = m_base.clone().requires_grad_(True)
    w2_ref = w2_base.clone().requires_grad_(True)
    logits_ref = F.linear(h_ref, lm_head) + F.linear(m_ref, w2_ref)
    ce_ref = F.cross_entropy(logits_ref.float(), labels, reduction="none")
    loss_ref = (ce_ref * weights).sum() / weights.sum()
    loss_ref.backward()

    h_fus = h_base.clone().requires_grad_(True)
    m_fus = m_base.clone().requires_grad_(True)
    w2_fus = w2_base.clone().requires_grad_(True)
    loss_fus, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h_fus,
        markov_in=m_fus,
        markov_w2_weight=w2_fus,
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
        chunk_size=512,
        use_triton=False,
    )
    loss_fus.backward()

    assert torch.isfinite(loss_fus)
    assert torch.isfinite(h_fus.grad).all()
    assert torch.isfinite(m_fus.grad).all()
    assert torch.isfinite(w2_fus.grad).all()
    torch.testing.assert_close(loss_fus, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_fus.grad, h_ref.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(m_fus.grad, m_ref.grad, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(w2_fus.grad, w2_ref.grad, atol=1e-3, rtol=1e-3)


def test_dspark_training_model_defaults_to_disabled_and_dsv4_opt_in_isolated():
    """Review P2: DSparkTrainingModel defaults fused_chunked_loss to false so DSV4 is unaffected."""
    from pathlib import Path

    from omegaconf import OmegaConf

    dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    dspark_models = pytest.importorskip("verl_speco.models.dspark")
    DSparkTrainingModel = dspark_backend.DSparkTrainingModel
    DSparkConfig = dspark_models.DSparkConfig
    DSparkDraftModel = dspark_models.DSparkDraftModel

    cfg = DSparkConfig(
        vocab_size=32,
        mask_token_id=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=4,
    )
    lm_frozen = torch.randn(32, 16)

    # Direct constructor without explicit fused_chunked_loss stays disabled.
    default_model = DSparkTrainingModel(
        draft_model=DSparkDraftModel(cfg),
        block_size=4,
        num_anchors=2,
    )
    assert default_model.fused_chunked_loss_mode == "false"
    assert not default_model._can_use_fused_chunked_loss(
        lm_head_weight=lm_frozen, use_fused_loss=True
    )

    null_model = DSparkTrainingModel(
        draft_model=DSparkDraftModel(cfg), fused_chunked_loss=None
    )
    assert null_model.fused_chunked_loss_mode == "false"

    # Verify speco_base.yaml keeps DSpark on "auto" and DSV4 on "false" by default.
    base_yaml = (
        Path(__file__).resolve().parents[2]
        / "verl_speco"
        / "config"
        / "speco_base.yaml"
    )
    speco_cfg = OmegaConf.load(base_yaml)
    train_cfg = speco_cfg.actor_rollout_ref.rollout.drafter.training
    assert train_cfg.dspark_fused_chunked_loss == "auto"
    assert train_cfg.dspark_fused_chunk_size == 1024
    assert train_cfg.dsv4_dspark_fused_chunked_loss is False
    assert train_cfg.dsv4_dspark_fused_chunk_size == 1024


def test_dsv4_backend_passes_dedicated_fused_chunked_config(monkeypatch):
    """DSV4 backend must default fused_chunked_loss to false and honor dedicated overrides."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    dsv4_mod = pytest.importorskip("verl_speco.backends.dsv4_dspark_trainer_backend")
    dsv4_models = pytest.importorskip("verl_speco.models.dsv4_dspark")

    tiny_cfg = dsv4_models.DSV4DSparkConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_context_layers=1,
        target_hidden_size=32,
        target_num_hidden_layers=4,
        target_layer_ids=[1],
        mask_token_id=63,
        block_size=4,
        num_anchors=2,
        markov_rank=4,
        dsv4_num_heads=2,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=1,
        dsv4_window_size=16,
        dsv4_n_routed_experts=4,
        dsv4_n_shared_experts=1,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_hc_mult=2,
    )

    def _build_model(extra_training_cfg: dict):
        backend = dsv4_mod.DSV4DSparkTrainerBackend.__new__(
            dsv4_mod.DSV4DSparkTrainerBackend
        )
        backend._skip_weight_loading = True
        backend.config = OmegaConf.create(
            {
                "model": {"path": "/tmp/dummy", "trust_remote_code": False},
                "rollout": {
                    "drafter": {
                        "model_path": "",
                        "training": {
                            "dsv4_dspark_block_size": 4,
                            "dsv4_dspark_num_anchors": 2,
                            "dsv4_dspark_l1_chunk_size": 128,
                            **extra_training_cfg,
                        },
                    }
                },
            }
        )
        target_cfg = SimpleNamespace(vocab_size=64, hidden_size=32, num_hidden_layers=4)
        monkeypatch.setattr(backend, "_get_target_hf_config", lambda: target_cfg)
        monkeypatch.setattr(backend, "_build_fallback_config", lambda _cfg: tiny_cfg)
        monkeypatch.setattr(
            backend, "_normalize_dflash_config", lambda cfg, *_a, **_kw: cfg
        )
        model, _ = backend.build_model()
        return model

    # Default DSV4 config keeps fused_chunked_loss disabled and honors dsv4_dspark_l1_chunk_size.
    m_default = _build_model({})
    assert m_default.fused_chunked_loss_mode == "false"
    assert m_default.l1_chunk_size == 128

    # Explicit DSV4 override enables fused_chunked_loss with dedicated chunk size.
    m_opt_in = _build_model(
        {"dsv4_dspark_fused_chunked_loss": "auto", "dsv4_dspark_fused_chunk_size": 256}
    )
    assert m_opt_in.fused_chunked_loss_mode == "auto"
    assert m_opt_in.fused_chunk_size == 256


def test_markov_bias_and_inputs_share_gated_and_rnn_guard():
    """Review P3: _markov_bias_for_active reuses _markov_inputs_for_active and RNN guard."""
    dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    dspark_models = pytest.importorskip("verl_speco.models.dspark")

    cfg = dspark_models.DSparkConfig(
        vocab_size=32,
        mask_token_id=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        target_layer_ids=[0, 1],
        num_context_layers=2,
        num_target_layers=2,
        target_hidden_size=16,
        block_size=4,
        markov_rank=4,
        markov_head_type="gated",
    )
    model = dspark_backend.DSparkTrainingModel(
        draft_model=dspark_models.DSparkDraftModel(cfg),
        block_size=4,
        num_anchors=2,
    )
    active_hidden = torch.randn(5, 16)
    active_prev = torch.randint(0, 32, (5,))
    restricted = torch.tensor([0, 3, 7, 15], dtype=torch.long)

    m_in, m_w2 = model._markov_inputs_for_active(
        active_hidden=active_hidden, active_prev_tokens=active_prev
    )
    assert m_in is not None and m_w2 is not None
    expected = F.linear(m_in, m_w2.index_select(0, restricted))
    actual = model._markov_bias_for_active(
        active_hidden=active_hidden,
        active_prev_tokens=active_prev,
        restricted_vocab=restricted,
    )
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    # Verify RNN Markov head raises NotImplementedError consistently on both helpers.
    class DSparkRNNMarkovHead(torch.nn.Module):
        pass

    model.draft_model.markov_head = DSparkRNNMarkovHead()  # type: ignore[assignment]
    with pytest.raises(NotImplementedError):
        model._markov_inputs_for_active(
            active_hidden=active_hidden, active_prev_tokens=active_prev
        )
    with pytest.raises(NotImplementedError):
        model._markov_bias_for_active(
            active_hidden=active_hidden,
            active_prev_tokens=active_prev,
            restricted_vocab=None,
        )


def test_standalone_recipe_tracks_non_default_dsv4_fused_chunked_loss():
    """Non-default dsv4_dspark_fused_chunked_loss enters recipe while default stays legacy-compatible."""
    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _validate_resume_training_plan,
    )

    legacy_cfg = {"strategy": "ddp", "lr": 1e-4}
    default_cfg = {
        **legacy_cfg,
        "dsv4_dspark_fused_chunked_loss": False,
        "dsv4_dspark_fused_chunk_size": 1024,
    }
    legacy_recipe = _standalone_recipe(legacy_cfg, "/logical-target")
    default_recipe = _standalone_recipe(default_cfg, "/logical-target")
    assert default_recipe == legacy_recipe
    assert "dsv4_dspark_fused_chunked_loss" not in default_recipe["settings"]

    enabled_bool = _standalone_recipe(
        {**default_cfg, "dsv4_dspark_fused_chunked_loss": True},
        "/logical-target",
    )
    enabled_str = _standalone_recipe(
        {**default_cfg, "dsv4_dspark_fused_chunked_loss": "true"},
        "/logical-target",
    )
    assert enabled_bool == enabled_str
    assert enabled_bool["sha256"] != legacy_recipe["sha256"]
    assert enabled_bool["settings"]["dsv4_dspark_fused_chunked_loss"] == "true"
    assert enabled_bool["settings"]["dsv4_dspark_fused_chunk_size"] == 1024

    enabled_auto = _standalone_recipe(
        {
            **default_cfg,
            "dsv4_dspark_fused_chunked_loss": "auto",
            "dsv4_dspark_fused_chunk_size": 512,
        },
        "/logical-target",
    )
    assert enabled_auto["sha256"] != enabled_bool["sha256"]
    assert enabled_auto["settings"]["dsv4_dspark_fused_chunked_loss"] == "auto"
    assert enabled_auto["settings"]["dsv4_dspark_fused_chunk_size"] == 512

    # Effective chunk size fallback (fused=0 -> l1_chunk_size -> 1024) must match
    # DSparkTrainingModel's runtime resolution across A/B/C configs.
    cfg_a = _standalone_recipe(
        {
            **legacy_cfg,
            "dsv4_dspark_fused_chunked_loss": True,
            "dsv4_dspark_fused_chunk_size": 0,
            "dsv4_dspark_l1_chunk_size": 128,
        },
        "/logical-target",
    )
    cfg_b = _standalone_recipe(
        {
            **legacy_cfg,
            "dsv4_dspark_fused_chunked_loss": True,
            "dsv4_dspark_fused_chunk_size": 0,
            "dsv4_dspark_l1_chunk_size": 512,
        },
        "/logical-target",
    )
    cfg_c = _standalone_recipe(
        {
            **legacy_cfg,
            "dsv4_dspark_fused_chunked_loss": True,
            "dsv4_dspark_fused_chunk_size": 128,
            "dsv4_dspark_l1_chunk_size": 128,
        },
        "/logical-target",
    )
    cfg_zero_both = _standalone_recipe(
        {
            **legacy_cfg,
            "dsv4_dspark_fused_chunked_loss": True,
            "dsv4_dspark_fused_chunk_size": 0,
            "dsv4_dspark_l1_chunk_size": 0,
        },
        "/logical-target",
    )
    assert cfg_a["settings"]["dsv4_dspark_fused_chunk_size"] == 128
    assert cfg_b["settings"]["dsv4_dspark_fused_chunk_size"] == 512
    assert cfg_c["settings"]["dsv4_dspark_fused_chunk_size"] == 128
    assert cfg_zero_both["settings"]["dsv4_dspark_fused_chunk_size"] == 1024
    # A -> C has identical effective chunk size (128) and resumes cleanly.
    assert cfg_a == cfg_c
    assert cfg_zero_both == enabled_bool
    # A -> B changes effective chunk size (128 -> 512) and must be rejected.
    assert cfg_a["sha256"] != cfg_b["sha256"]
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(
            {"optimizer_step": 3, "training_plan": {"world_size": 2, "recipe": cfg_a}},
            {"world_size": 2, "recipe": cfg_b},
        )
    _validate_resume_training_plan(
        {"optimizer_step": 3, "training_plan": {"world_size": 2, "recipe": cfg_a}},
        {"world_size": 2, "recipe": cfg_c},
    )

    # Switching from legacy/default to enabled on resume must be rejected.
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(
            {
                "optimizer_step": 3,
                "training_plan": {"world_size": 2, "recipe": legacy_recipe},
            },
            {"world_size": 2, "recipe": enabled_bool},
        )

    # Invalid mode fails fast.
    with pytest.raises(ValueError, match="dsv4_dspark_fused_chunked_loss"):
        _standalone_recipe(
            {**default_cfg, "dsv4_dspark_fused_chunked_loss": "invalid"},
            "/logical-target",
        )


def test_standalone_recipe_preserves_pre_pr_compatibility_on_real_speco_base_yaml():
    from pathlib import Path

    from omegaconf import OmegaConf

    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _validate_resume_training_plan,
    )

    base_yaml = (
        Path(__file__).resolve().parents[2]
        / "verl_speco"
        / "config"
        / "speco_base.yaml"
    )
    new_train_cfg = OmegaConf.to_container(
        OmegaConf.load(base_yaml).actor_rollout_ref.rollout.drafter.training,
        resolve=True,
    )
    assert isinstance(new_train_cfg, dict)

    # Simulate exact pre-PR #174 speco_base.yaml by removing the 4 newly added keys.
    old_train_cfg = dict(new_train_cfg)
    for k in (
        "dspark_fused_chunked_loss",
        "dspark_fused_chunk_size",
        "dsv4_dspark_fused_chunked_loss",
        "dsv4_dspark_fused_chunk_size",
    ):
        assert k in old_train_cfg
        old_train_cfg.pop(k)

    # Shared defaults leave other algorithms and legacy callers unchanged.
    for algo in (
        None,
        "DSV4_DSPARK",
        "EAGLE3",
        "DFLASH",
        "DFLASH2",
        "DOMINO",
        "PEAGLE",
        "DSPINE",
        "LILICORR",
    ):
        target = None if algo == "DSPINE" else "/logical-target"
        old_recipe = _standalone_recipe(old_train_cfg, target, algorithm=algo)
        new_recipe = _standalone_recipe(new_train_cfg, target, algorithm=algo)
        assert new_recipe == old_recipe, f"recipe changed for algorithm={algo}"
        assert "dspark_fused_chunked_loss" not in new_recipe["settings"]
        assert "dspark_fused_chunk_size" not in new_recipe["settings"]
        assert "dsv4_dspark_fused_chunked_loss" not in new_recipe["settings"]
        assert "dsv4_dspark_fused_chunk_size" not in new_recipe["settings"]
        _validate_resume_training_plan(
            {
                "optimizer_step": 5,
                "training_plan": {"world_size": 2, "recipe": old_recipe},
            },
            {"world_size": 2, "recipe": new_recipe},
        )

    enabled_cfg = {**new_train_cfg, "dspark_fused_chunked_loss": "true"}
    enabled = _standalone_recipe(enabled_cfg, "/logical-target", algorithm=None)
    assert enabled["settings"]["dspark_fused_chunked_loss"] == "true"
    assert enabled["settings"]["dspark_fused_chunk_size"] == 1024

    # Explicit false reproduces the pre-PR DSPARK recipe.
    pre_pr_dspark_recipe = _standalone_recipe(
        old_train_cfg, "/logical-target", algorithm=None
    )
    dspark_false_cfg = {**new_train_cfg, "dspark_fused_chunked_loss": False}
    dspark_false_recipe = _standalone_recipe(
        dspark_false_cfg, "/logical-target", algorithm="DSPARK"
    )
    assert dspark_false_recipe == pre_pr_dspark_recipe
    assert "dspark_fused_chunked_loss" not in dspark_false_recipe["settings"]
    _validate_resume_training_plan(
        {
            "optimizer_step": 5,
            "training_plan": {"world_size": 2, "recipe": pre_pr_dspark_recipe},
        },
        {"world_size": 2, "recipe": dspark_false_recipe},
    )

    # Explicit null is the model's legacy mode. Only a missing key defaults to auto.
    null_cfg = OmegaConf.create({**new_train_cfg, "dspark_fused_chunked_loss": None})
    assert (
        _standalone_recipe(null_cfg, "/logical-target", algorithm="DSPARK")
        == dspark_false_recipe
    )
    missing_cfg = dict(new_train_cfg)
    del missing_cfg["dspark_fused_chunked_loss"]
    assert _standalone_recipe(
        missing_cfg, "/logical-target", algorithm="DSPARK"
    ) == _standalone_recipe(new_train_cfg, "/logical-target", algorithm="DSPARK")

    # New runs track auto. Only legacy resumes may ignore its two new fields.
    dspark_auto_recipe = _standalone_recipe(
        new_train_cfg, "/logical-target", algorithm="DSPARK"
    )
    assert dspark_auto_recipe["sha256"] != pre_pr_dspark_recipe["sha256"]
    assert dspark_auto_recipe["settings"]["dspark_fused_chunked_loss"] == "auto"
    assert dspark_auto_recipe["settings"]["dspark_fused_chunk_size"] == 1024
    legacy_plan = {"world_size": 2, "recipe": pre_pr_dspark_recipe}
    auto_plan = {"world_size": 2, "recipe": dspark_auto_recipe}
    legacy_metadata = {"optimizer_step": 5, "training_plan": legacy_plan}
    auto_metadata = {"optimizer_step": 5, "training_plan": auto_plan}
    _validate_resume_training_plan(legacy_metadata, auto_plan)
    assert dspark_auto_recipe["settings"]["dspark_fused_chunked_loss"] == "auto"
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(legacy_metadata, {**auto_plan, "world_size": 4})
    for metadata, cfg in (
        (legacy_metadata, {**new_train_cfg, "lr": 0.123}),
        (legacy_metadata, enabled_cfg),
        (auto_metadata, dspark_false_cfg),
        (auto_metadata, enabled_cfg),
        (auto_metadata, {**new_train_cfg, "dspark_fused_chunk_size": 2048}),
    ):
        recipe = _standalone_recipe(cfg, "/logical-target", algorithm="DSPARK")
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan(
                metadata, {"world_size": 2, "recipe": recipe}
            )

    dspark_fallback_cfg = {
        **new_train_cfg,
        "dspark_fused_chunked_loss": "true",
        "dspark_fused_chunk_size": 0,
        "dspark_l1_chunk_size": 256,
    }
    dspark_fallback_recipe = _standalone_recipe(
        dspark_fallback_cfg, "/logical-target", algorithm="DSPARK"
    )
    assert dspark_fallback_recipe["settings"]["dspark_fused_chunked_loss"] == "true"
    assert dspark_fallback_recipe["settings"]["dspark_fused_chunk_size"] == 256

    # DSV4 opt-in records only the DSV4 keys.
    dsv4_opt_in_cfg = {
        **new_train_cfg,
        "dsv4_dspark_fused_chunked_loss": "auto",
        "dsv4_dspark_fused_chunk_size": 0,
        "dsv4_dspark_l1_chunk_size": 512,
    }
    dsv4_opt_in_recipe = _standalone_recipe(
        dsv4_opt_in_cfg, "/logical-target", algorithm="DSV4_DSPARK"
    )
    assert "dspark_fused_chunked_loss" not in dsv4_opt_in_recipe["settings"]
    assert dsv4_opt_in_recipe["settings"]["dsv4_dspark_fused_chunked_loss"] == "auto"
    assert dsv4_opt_in_recipe["settings"]["dsv4_dspark_fused_chunk_size"] == 512


def _dspark_resume_plan(mode, *, algorithm="DSPARK", chunk_size=1024, lr=1e-4):
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    prefix = algorithm.lower()
    cfg = {
        "lr": lr,
        f"{prefix}_fused_chunked_loss": mode,
        f"{prefix}_fused_chunk_size": chunk_size,
    }
    return {
        "algorithm": algorithm,
        "recipe": _standalone_recipe(cfg, None, algorithm=algorithm),
    }


def test_file_resume_validates_fused_loss_without_restricting_other_settings(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _apply_legacy_dspark_resume_compat,
        _load_resume_across_ranks,
    )
    from verl_speco.trainer.standalone_resume import save_standalone_resume

    source = tmp_path / "data.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    progress = {"epoch": 0, "batch_index": 2, "read_errors_exact": True}

    def save(name, plan):
        save_standalone_resume(
            tmp_path / name,
            [],
            optimizer_step=5,
            input_path=source,
            training_plan=plan,
            loader_config={},
            data_progress=progress,
        )

    def load(name, plan):
        _, metadata = _load_resume_across_ranks(
            tmp_path / name,
            source,
            plan,
            1,
            feature_store_type="file",
            file_loader_config={},
        )
        return metadata

    legacy = _dspark_resume_plan("false")
    auto = _dspark_resume_plan("auto")
    enabled = _dspark_resume_plan("true")
    save("legacy", legacy)
    save("auto", auto)
    assert load("legacy", auto)["data_progress"] == progress
    assert load("auto", auto)["data_progress"] == progress
    assert load("missing", auto) is None
    assert load("missing", legacy) is None

    dsv4 = _dspark_resume_plan("auto", algorithm="DSV4_DSPARK")
    save("dsv4", dsv4)
    assert load("dsv4", dsv4)["data_progress"] == progress
    for name, plan in (
        ("legacy", enabled),
        ("auto", legacy),
        ("auto", enabled),
        ("auto", _dspark_resume_plan("auto", chunk_size=2048)),
        ("dsv4", _dspark_resume_plan("true", algorithm="DSV4_DSPARK")),
        ("dsv4", _dspark_resume_plan("auto", algorithm="DSV4_DSPARK", chunk_size=2048)),
    ):
        with pytest.raises(ValueError, match="Standalone resume training plan changed"):
            load(name, plan)

    # Sidecar-less file-store checkpoints with restored optimizer state allow
    # legacy/auto (auto gets pinned to false) and reject explicit opt-in.
    for plan in (enabled, dsv4):
        trainer = SimpleNamespace(
            model=SimpleNamespace(fused_chunked_loss_mode="auto"),
            _standalone_training_plan=plan,
        )
        assert _apply_legacy_dspark_resume_compat(trainer, None, 0) is False
        with pytest.raises(ValueError, match="Standalone resume training plan changed"):
            _apply_legacy_dspark_resume_compat(trainer, None, 5)


@pytest.mark.parametrize("algorithm", ["DSPARK", "DSV4_DSPARK"])
def test_pre_recipe_resume_rejects_explicit_fused_opt_in(algorithm):
    from verl_speco.trainer.draft_training_loop import _validate_resume_training_plan

    metadata = {"optimizer_step": 5, "training_plan": {"algorithm": algorithm}}
    for mode in ("false", "auto", "true"):
        plan = _dspark_resume_plan(mode, algorithm=algorithm)
        if mode == "false" or (algorithm == "DSPARK" and mode == "auto"):
            _validate_resume_training_plan(metadata, plan)
        else:
            with pytest.raises(
                ValueError, match="Standalone resume training plan changed"
            ):
                _validate_resume_training_plan(metadata, plan)


@pytest.mark.parametrize("recipe", [None, {}, {"settings": None}])
def test_dspark_resume_rejects_malformed_saved_recipe(recipe):
    from verl_speco.trainer.draft_training_loop import (
        _validate_resume_dspark_fused_loss,
    )

    metadata = {"training_plan": {"recipe": recipe}}
    with pytest.raises(
        ValueError, match="Standalone resume training plan recipe is malformed"
    ):
        _validate_resume_dspark_fused_loss(metadata, 5, _dspark_resume_plan("auto"))


@pytest.mark.parametrize("store", ["file", "tq"])
def test_resume_ranks_must_agree_on_legacy_dspark_pinning(monkeypatch, store):
    import verl_speco.trainer.draft_training_loop as loop

    legacy = _dspark_resume_plan("false")
    auto = _dspark_resume_plan("auto")
    records = []

    def load_sidecar(path, **kwargs):
        saved = legacy if path == "rank0" else auto
        return {0, 1}, {"optimizer_step": 5, "training_plan": saved}

    def gather(local, world_size):
        records.append(local)
        # First capture rank 0, then exercise the real agreement check with both.
        return [records[0], local]

    monkeypatch.setattr(loop, "load_standalone_resume", load_sidecar)
    monkeypatch.setattr(loop, "_gather_rank_records", gather)

    def load(rank):
        loop._load_resume_across_ranks(
            rank,
            None,
            auto,
            2,
            feature_store_type=store,
            file_loader_config={} if store == "file" else None,
        )

    load("rank0")
    with pytest.raises(
        ValueError, match="Standalone resume differs or failed across ranks"
    ):
        load("rank1")
    first, second = records
    assert first["pin_legacy_dspark"] is True
    assert second["pin_legacy_dspark"] is False
    assert first["metadata"] != second["metadata"]


@pytest.mark.parametrize("failure", ["missing_owner", "pin_disagreement"])
def test_legacy_dspark_resume_coordinates_before_mutating_state(monkeypatch, failure):
    import verl_speco.trainer.draft_training_loop as loop

    plans = [_dspark_resume_plan("auto") for _ in range(2)]
    trainers = [
        SimpleNamespace(
            model=SimpleNamespace(fused_chunked_loss_mode="auto"),
            _standalone_training_plan=plan,
        )
        for plan in plans
    ]
    if failure == "missing_owner":
        trainers[1].model = SimpleNamespace()

    # Run rank 1 against rank 0's expected success, then give rank 0 the
    # actual record from rank 1. Both calls use the real agreement check.
    records = [{"error": None, "pinned": True}, None]

    def gather(local, world_size):
        assert world_size == 2
        records[rank] = local
        return records

    monkeypatch.setattr(loop, "_gather_rank_records", gather)
    for rank in (1, 0):
        saved_mode = "auto" if rank == 1 and failure == "pin_disagreement" else "false"
        metadata = {
            "optimizer_step": 5,
            "training_plan": _dspark_resume_plan(saved_mode),
        }
        with pytest.raises(
            ValueError,
            match="Standalone legacy DSPARK resume compatibility failed or differed across ranks",
        ):
            loop._apply_legacy_dspark_resume_compat(
                trainers[rank], metadata, 5, rank=rank, world_size=2
            )
        assert trainers[rank]._standalone_training_plan is plans[rank]
        assert plans[rank] == _dspark_resume_plan("auto")
    assert records[0] == {"error": None, "pinned": True}
    if failure == "missing_owner":
        assert records[1]["pinned"] is True
        assert (
            "RuntimeError: Failed to pin fused_chunked_loss_mode" in records[1]["error"]
        )
    else:
        assert records[1] == {"error": None, "pinned": False}
    assert trainers[0].model.fused_chunked_loss_mode == "auto"


def test_legacy_dspark_resume_pins_runtime_model_and_plan_to_false():
    from verl_speco.trainer.draft_training_loop import (
        _apply_legacy_dspark_resume_compat,
        _validate_resume_training_plan,
    )

    class ForwardingWrapper:
        def __init__(self, attr, inner):
            self.attr = attr
            setattr(self, attr, inner)

        def __getattr__(self, name):
            return getattr(vars(self)[self.attr], name)

    legacy = {"optimizer_step": 5, "training_plan": _dspark_resume_plan("false")}
    auto = {"optimizer_step": 5, "training_plan": _dspark_resume_plan("auto")}
    for metadata, step, should_pin in (
        (legacy, 5, True),
        ({"training_plan": {"algorithm": "DSPARK"}}, 5, True),
        ({}, 5, True),
        (None, 5, True),
        (None, 0, False),
        (auto, 5, False),
    ):
        model = SimpleNamespace(fused_chunked_loss_mode="auto")
        compiled = ForwardingWrapper("_orig_mod", model)
        ddp = ForwardingWrapper("module", compiled)
        fsdp = ForwardingWrapper("_fsdp_wrapped_module", ddp)
        original = _dspark_resume_plan("auto")
        trainer = SimpleNamespace(model=fsdp, _standalone_training_plan=original)
        assert _apply_legacy_dspark_resume_compat(trainer, metadata, step) is should_pin
        assert model.fused_chunked_loss_mode == ("false" if should_pin else "auto")
        for wrapper in (ddp, fsdp, compiled):
            assert "fused_chunked_loss_mode" not in vars(wrapper)
        assert original == auto["training_plan"]
        expected = legacy if should_pin else auto
        assert trainer._standalone_training_plan == expected["training_plan"]
        if should_pin:
            _validate_resume_training_plan(legacy, trainer._standalone_training_plan)

    inner = SimpleNamespace(fused_chunked_loss_mode="auto")
    unknown = ForwardingWrapper("unknown_inner", inner)
    for unpinnable in (None, SimpleNamespace(), unknown):
        original = _dspark_resume_plan("auto")
        trainer = SimpleNamespace(model=unpinnable, _standalone_training_plan=original)
        with pytest.raises(
            RuntimeError, match="Failed to pin fused_chunked_loss_mode='false'"
        ):
            _apply_legacy_dspark_resume_compat(trainer, legacy, 5)
        assert trainer._standalone_training_plan is original
        assert original == auto["training_plan"]
    assert "fused_chunked_loss_mode" not in vars(unknown)
    assert inner.fused_chunked_loss_mode == "auto"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_fused_chunked_vocab_loss_hot_path_has_zero_host_sync(
    monkeypatch, dtype: torch.dtype
):
    """Review P3: mixed CE/TV hot path (validate_labels=False) must perform zero bool()/item() syncs."""
    torch.manual_seed(77)
    n_tokens, hidden_dim, markov_rank, vocab = 12, 16, 4, 32
    h = torch.randn(n_tokens, hidden_dim, dtype=dtype, requires_grad=True)
    m = torch.randn(n_tokens, markov_rank, dtype=dtype, requires_grad=True)
    w2 = torch.randn(vocab, markov_rank, dtype=torch.float32, requires_grad=True)
    lm_head = torch.randn(vocab, hidden_dim, dtype=dtype)
    th = torch.randn(n_tokens, hidden_dim, dtype=dtype)
    labels = torch.randint(0, vocab, (n_tokens,), dtype=torch.long)
    weights = torch.rand(n_tokens, dtype=torch.float32) + 0.1
    finite_th = torch.ones(n_tokens, dtype=torch.bool)

    sync_calls: list[str] = []

    def _forbid_bool(self):
        sync_calls.append("__bool__")
        raise AssertionError("Unexpected Tensor.__bool__ host sync on hot path")

    def _forbid_item(self):
        sync_calls.append("item")
        raise AssertionError("Unexpected Tensor.item host sync on hot path")

    # Normal batches need exactly one draft and one target projection per chunk.
    projections = []
    mm = torch.mm

    def count_mm(x, w, **kwargs):
        if w.size(1) == vocab:
            projections.append(x.size(0))
        return mm(x, w, **kwargs)

    monkeypatch.setattr(torch, "mm", count_mm)
    monkeypatch.setattr(torch.Tensor, "__bool__", _forbid_bool)
    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)

    loss, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=m,
        markov_w2_weight=w2,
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
        chunk_size=5,
        use_triton=False,
        validate_labels=False,
        check_overflow_ratio=False,  # all targets valid with bounded projections
    )
    loss.backward()
    assert sync_calls == []
    assert projections == [5, 5, 5, 5, 2, 2]

    monkeypatch.undo()
    assert torch.isfinite(loss)
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert m.grad is not None and torch.isfinite(m.grad).all()
    assert w2.grad is not None and torch.isfinite(w2.grad).all()


def test_validate_labels_default_raises_and_disabled_sanitizes_safely():
    """validate_labels=True raises ValueError; validate_labels=False clamps safely with zero grad."""
    torch.manual_seed(91)
    n_tokens, hidden_dim, vocab = 4, 8, 16
    h_base = torch.randn(n_tokens, hidden_dim, dtype=torch.float32)
    lm_head = torch.randn(vocab, hidden_dim, dtype=torch.float32)
    th = torch.randn(n_tokens, hidden_dim, dtype=torch.float32)
    labels = torch.tensor([0, -1, vocab, 3], dtype=torch.long)
    weights = torch.ones(n_tokens, dtype=torch.float32)
    finite_th = torch.ones(n_tokens, dtype=torch.bool)

    with pytest.raises(ValueError, match="outside the vocabulary"):
        fused_chunked_dspark_vocab_loss(
            active_hidden=h_base.clone().requires_grad_(True),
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
            chunk_size=2,
            use_triton=False,
            validate_labels=True,
        )

    h_safe = h_base.clone().requires_grad_(True)
    loss, ce_per_tok, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h_safe,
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
        chunk_size=2,
        use_triton=False,
        validate_labels=False,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(ce_per_tok[[0, 3]]).all()
    assert torch.isnan(ce_per_tok[[1, 2]]).all()
    assert torch.isfinite(h_safe.grad).all()
    assert torch.equal(h_safe.grad[[1, 2]], torch.zeros_like(h_safe.grad[[1, 2]]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_late_target_overflow_repairs_all_chunks_and_markov_gradients(dtype):
    # Only the final (partial) chunk overflows. Its CE still contributes and
    # the TV normalization of the *earlier* chunks must change retroactively.
    lm = torch.tensor([[2.0], [-2.0]], dtype=dtype)
    h = torch.tensor([[-0.25], [0.25], [0.0]], dtype=dtype, requires_grad=True)
    mi = torch.tensor([[0.2], [0.1], [0.3]], dtype=dtype, requires_grad=True)
    w2 = torch.tensor([[0.25], [-0.25]], dtype=torch.float32, requires_grad=True)
    th = torch.tensor([[0.5], [-0.5], [torch.finfo(dtype).max]], dtype=dtype)
    weights = torch.tensor([1.0, 2.0, 3.0])
    labels = torch.tensor([0, 1, 0])
    logits = (F.linear(h, lm) + F.linear(mi, w2.to(dtype))).float()
    ce = F.cross_entropy(logits, labels, reduction="none")
    probs = logits[:2].softmax(-1)
    target = F.linear(th[:2], lm).float().softmax(-1)
    l1 = (probs - target).abs().sum(-1)
    ref = 0.1 * (ce * weights).sum() / 6 + 0.9 * (l1 * weights[:2]).sum() / 3
    expected = torch.autograd.grad(ref, (h, mi, w2))
    loss, *_, valid = fused_chunked_dspark_vocab_loss(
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
        has_target=True,
        compute_greedy=True,
        chunk_size=2,
        validate_labels=False,
        use_triton=False,
    )
    assert valid.tolist() == [True, True, False]
    tol = 1e-6 if dtype == torch.float32 else 0.01
    torch.testing.assert_close(loss, ref, atol=tol, rtol=tol)
    for actual, wanted in zip(
        torch.autograd.grad(loss, (h, mi, w2)), expected, strict=True
    ):
        torch.testing.assert_close(actual, wanted, atol=tol, rtol=tol)


def test_fp16_grad_scaler_preserves_small_compact_gradients():
    # All three unscaled gradients are below half the smallest FP16 subnormal.
    n = 4096
    h = torch.zeros(n, 1, dtype=torch.float16, requires_grad=True)
    mi = torch.zeros_like(h)
    mi[0] = 0.001
    mi.requires_grad_()
    lm = torch.tensor([[0.0], [0.001]], dtype=h.dtype)
    w2 = lm.clone().requires_grad_()
    labels = torch.zeros(n, dtype=torch.long)
    logits = F.linear(h, lm) + F.linear(mi, w2)
    ref = 0.1 * F.cross_entropy(logits.float(), labels)
    expected = torch.autograd.grad(ref * 65536, (h, mi, w2))
    loss, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=None,
        ce_targets=labels,
        active_weights=torch.ones(n),
        finite_target_hidden=None,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.0,
        has_target=False,
        compute_greedy=False,
        use_triton=False,
    )
    actual = torch.autograd.grad(loss * 65536, (h, mi, w2))
    for grad, wanted in zip(actual, expected, strict=True):
        assert grad.dtype == torch.float16
        assert torch.count_nonzero(grad) == grad.numel()
        torch.testing.assert_close(grad, wanted, atol=1e-6, rtol=1e-3)


def test_benchmark_fused_step_uses_trainer_label_policy(monkeypatch):
    from tools import benchmark_dspark_fused_chunked_loss as benchmark

    def checked_loss(**kwargs):
        assert kwargs["validate_labels"] is False
        return fused_chunked_dspark_vocab_loss(**kwargs)

    monkeypatch.setattr(benchmark, "fused_chunked_dspark_vocab_loss", checked_loss)
    loss, *_ = benchmark._fused_step(
        active_hidden=torch.randn(5, 4, requires_grad=True),
        markov_in=torch.randn(5, 2, requires_grad=True),
        markov_w2=torch.randn(8, 2, requires_grad=True),
        lm_head=torch.randn(8, 4),
        target_hidden=torch.randn(5, 4),
        labels=torch.arange(5),
        weights=torch.ones(5),
        ce_alpha=0.1,
        l1_alpha=0.9,
        conf_mode="greedy",
        chunk_size=3,
        use_triton=False,
        compute_top5=True,
    )
    assert torch.isfinite(loss)


@pytest.mark.parametrize("n", [1, 4096, 4097, 4098])
@pytest.mark.parametrize("overflow", [False, True])
def test_triton_mixed_single_backprojection_with_ragged_tail(monkeypatch, n, overflow):
    """Exercise the Triton dispatcher on CPU, including a one-row final chunk."""
    import verl_speco.ops.dspark_fused_chunked_loss as op

    torch.manual_seed(37)
    h = torch.randn(n, 7, requires_grad=True)
    mi = torch.randn(n, 3, requires_grad=True)
    w2 = torch.randn(19, 3, requires_grad=True)
    th = torch.randn_like(h)
    lm = torch.randn(19, 7)
    lm[0, 0] = 2
    if overflow:
        th[-1, 0] = torch.finfo(th.dtype).max
    kwargs = dict(
        active_hidden=h,
        markov_in=mi,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=torch.arange(n) % 19,
        active_weights=torch.rand(n),
        finite_target_hidden=torch.ones(n, dtype=torch.bool),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        chunk_size=1024,
        validate_labels=False,
    )
    ref = fused_chunked_dspark_vocab_loss(**kwargs, use_triton=False)[0]
    expected = torch.autograd.grad(ref, (h, mi, w2))
    chunks, projections, backprojections, stats_chunks, w2_updates = [], [], [], [], []
    mm, addmm = torch.mm, torch.Tensor.addmm_

    def record_mm(x, w, **kwargs):
        if w.size(1) == 19:
            projections.append(x.size(0))
        else:
            backprojections.append((x.size(0), w.size(1)))
        return mm(x, w, **kwargs)

    def record_addmm(out, mat1, mat2, **kwargs):
        if out.size(1) == 3:
            assert out.shape == w2.shape
            assert out.untyped_storage().nbytes() == w2.numel() * 4
            w2_updates.append((out.data_ptr(), mat2.size(0)))
        return addmm(out, mat1, mat2, **kwargs)

    class Joint:
        def __getitem__(self, grid):
            def launch(draft, target, labels, ce_w, tv_w, *args, **options):
                stats_only = options["STATS_ONLY"]
                count, vocab = draft.shape
                assert grid == (count,)
                assert (
                    draft.untyped_storage().nbytes()
                    == count * vocab * draft.element_size()
                )
                assert (
                    target.untyped_storage().data_ptr()
                    != draft.untyped_storage().data_ptr()
                )
                (stats_chunks if stats_only else chunks).append(count)
                *stats, grad = op._eager_joint_ce_tv_conf_grad(
                    draft,
                    target,
                    labels,
                    ce_w,
                    tv_w,
                    has_target=True,
                    compute_greedy=False,
                    compute_grad=options["COMPUTE_GRAD"],
                    has_ce_grad=True,
                    has_tv_grad=True,
                    stats_only=stats_only,
                )
                for dst, src in zip(args[:-1], stats, strict=True):
                    if src is not None:
                        dst.copy_(src)
                if not stats_only:
                    draft.copy_(grad)

            return launch

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected host synchronization")

    with monkeypatch.context() as patch:
        patch.setattr(op, "triton", object())
        patch.setattr(op, "_joint_ce_tv_conf_grad_kernel", Joint(), raising=False)
        patch.setattr(torch, "mm", record_mm)
        patch.setattr(torch, "bmm", forbidden)
        patch.setattr(torch.Tensor, "addmm_", record_addmm)
        patch.setattr(F, "linear", forbidden)
        patch.setattr(torch, "equal", forbidden)
        for name in ("__bool__", "item", "cpu", "tolist"):
            patch.setattr(torch.Tensor, name, forbidden)
        loss = fused_chunked_dspark_vocab_loss(
            **kwargs, use_triton=True, check_overflow_ratio=overflow
        )[0]
        grads = torch.autograd.grad(loss, (h, mi, w2))

    assert chunks == [min(1024, n - i) for i in range(0, n, 1024)]
    assert stats_chunks == (chunks[::-1] if overflow else [])
    # Only the unbounded path needs a mask preflight. Its first chunk is reused.
    projected = stats_chunks + chunks[1:] if overflow else chunks
    assert projections == [c for c in projected for _ in range(2)]
    assert backprojections == [(c, width) for c in chunks for width in (7, 3)]
    assert [count for _, count in w2_updates] == chunks
    assert len({ptr for ptr, _ in w2_updates}) == 1
    for grad, wanted in zip(grads, expected, strict=True):
        torch.testing.assert_close(grad, wanted, atol=1e-6, rtol=1e-6)


def test_joint_kernel_has_no_runtime_cube_operations():
    """A2 cannot safely lower tl.dot under a runtime conditional."""
    import ast
    from pathlib import Path

    import verl_speco.ops.dspark_fused_chunked_loss as op

    tree = ast.parse(Path(op.__file__).read_text())
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == "dot"
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("tiny_weight", [1e-8, 1e-7, 1e-6])
@pytest.mark.parametrize("chunk", [1, 2])
def test_fp16_tiny_tv_weight_survives_late_overflow(tiny_weight, chunk):
    # Only row 0 contributes to TV. Weighting d_logits in FP16 first would
    # erase it before the clamped denominator amplifies it by 1e6.
    h = torch.zeros(2, 1, dtype=torch.float16, requires_grad=True)
    mi = torch.tensor([[1.0], [0.0]], dtype=h.dtype, requires_grad=True)
    w2 = torch.tensor([[0.5], [-0.5]], requires_grad=True)
    lm = torch.tensor([[2.0], [-2.0]], dtype=h.dtype)
    th = torch.tensor([[1.0], [65504.0]], dtype=h.dtype)
    labels = torch.zeros(2, dtype=torch.long)
    weights = torch.tensor([tiny_weight, 1.0])
    logits = F.linear(h.float(), lm.float()) + F.linear(mi.float(), w2)
    ce = F.cross_entropy(logits, labels, reduction="none")
    tv = (
        (logits[0].softmax(-1) - F.linear(th[0].float(), lm.float()).softmax(-1))
        .abs()
        .sum()
    )
    ref = 0.1 * (ce * weights).sum() / weights.sum() + 0.9 * tv * tiny_weight / 1e-6
    loss, *_, valid = fused_chunked_dspark_vocab_loss(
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
        has_target=True,
        compute_greedy=True,
        chunk_size=chunk,
        validate_labels=False,
        use_triton=False,
    )
    assert valid.tolist() == [True, False]
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)
    for actual, expected in zip(
        torch.autograd.grad(loss * 128, (h, mi, w2)),
        torch.autograd.grad(ref * 128, (h, mi, w2)),
        strict=True,
    ):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-3)


def test_fp16_native_projection_rounding_boundary():
    # A vector reduction can round the first draft logit to 65520, then Inf.
    # Compare to the same native projection with the final mask known up front.
    h = torch.zeros(2, 64, dtype=torch.float16)
    h[0] = 1
    h.requires_grad_()
    lm = torch.zeros_like(h)
    lm[0, [8, 6, 2, 3]] = h.new_tensor([65504, 16, 0.007, -0.0092])
    th = torch.zeros_like(h)
    th[1, 8] = 2

    def run(mask):
        loss, *_, valid = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm,
            active_target_hidden=th,
            ce_targets=torch.zeros(2, dtype=torch.long),
            active_weights=torch.ones(2),
            finite_target_hidden=mask,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=False,
            chunk_size=2,
            validate_labels=False,
            use_triton=False,
        )
        assert valid.tolist() == [True, False]
        grad = torch.autograd.grad(loss, h)[0]
        assert torch.isfinite(grad).all()
        return loss, grad

    torch.testing.assert_close(
        run(torch.ones(2, dtype=torch.bool)),
        run(torch.tensor([True, False])),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("chunk", [1, 3])
def test_mixed_fp16_vocab_slice_and_partial_gradients_without_scalar_reads(chunk):
    """Cross the 16384-column FP32 accumulation boundary with only W2 trainable."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoScalarReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (
                torch.ops.aten._local_scalar_dense.default,
                torch.ops.aten.nonzero.default,
                torch.ops.aten.equal.default,
            )
            return func(*args, **(kwargs or {}))

    vocab = 16385
    lm = torch.zeros(vocab, 1, dtype=torch.float16)
    lm[-1] = 2
    h = torch.zeros(3, 1, dtype=lm.dtype)
    mi = torch.tensor([[1.0], [0.25], [0.5]], dtype=lm.dtype)
    th = torch.tensor([[1.0], [-1.0], [65504.0]], dtype=lm.dtype)
    labels = torch.tensor([vocab - 1, 0, 1])
    w2 = torch.zeros(vocab, 1, requires_grad=True)
    logits = F.linear(mi.float(), w2)
    tv = (
        (logits[:2].softmax(-1) - F.linear(th[:2].float(), lm.float()).softmax(-1))
        .abs()
        .sum(-1)
    )
    ref = 0.1 * F.cross_entropy(logits, labels) + 0.9 * tv.mean()
    expected = torch.autograd.grad(ref, w2)[0]
    with NoScalarReads():
        loss, *_ = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=mi,
            markov_w2_weight=w2,
            lm_head_weight=lm,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=torch.ones(3),
            finite_target_hidden=torch.isfinite(th).all(-1),
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=False,
            chunk_size=chunk,
            validate_labels=False,
            use_triton=False,
        )
        grad = torch.autograd.grad(loss, w2)[0]
    torch.testing.assert_close(grad, expected, rtol=2e-3, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("source", ["hidden", "markov_in", "w2"])
def test_scale_mixed_gradient_before_projection_and_accumulation(
    dtype, checked, source
):
    # Both distributions are uniform. The correct gradient is finite even
    # though the unweighted CE projection (or sum of W2 chunks) overflows.
    n = 4 if source == "w2" else 1
    h = torch.zeros(n, 1, dtype=dtype, requires_grad=True)
    m = torch.full_like(h, 2e38 if source == "w2" else 0.0, requires_grad=True)
    lm = torch.zeros(2, 1, dtype=dtype)
    w2 = torch.zeros(2, 1)
    if source == "hidden":
        lm[:, 0] = torch.tensor([2e38, -2e38], dtype=dtype)
    if source == "markov_in":
        w2[:, 0] = torch.tensor([2e38, -2e38])
    w2.requires_grad_()
    labels = torch.zeros(n, dtype=torch.long)
    logits = h.float() @ lm.float().T + m.float() @ w2.to(dtype).float().T
    ref = 0.1 * F.cross_entropy(logits, labels)
    loss, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=m,
        markov_w2_weight=w2,
        lm_head_weight=lm,
        active_target_hidden=h.detach(),
        ce_targets=labels,
        active_weights=torch.full((n,), 1.0 if n > 1 else 2.0),
        finite_target_hidden=torch.ones(n, dtype=torch.bool),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        chunk_size=2,
        use_triton=False,
        validate_labels=False,
        check_overflow_ratio=checked,
    )
    torch.testing.assert_close(loss, ref)
    for actual, expected in zip(
        torch.autograd.grad(loss, (h, m, w2)),
        torch.autograd.grad(ref, (h, m, w2)),
        strict=True,
    ):
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        torch.testing.assert_close(
            actual, expected, rtol=0.01 if dtype == torch.bfloat16 else 1e-6, atol=0
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("unsafe", [None, "head", "target", "nan", "cast"])
def test_target_bound_preserves_original_rows_and_order(dtype, unsafe):
    from verl_speco.backends.target_hidden import select_chunked_targets

    target = torch.arange(16, dtype=torch.float32).view(4, 4)[:, ::2]
    target[1] = float("nan")  # Inactive rows never force the fallback.
    mask = torch.tensor([True, False, True, True])
    head = torch.ones(3, 2)
    if unsafe == "head":
        head[-1, 1] = -torch.finfo(dtype).max
    elif unsafe == "target":
        target[-1, 1] = torch.finfo(dtype).max
    elif unsafe == "nan":
        target[2, 0] = float("nan")
    elif unsafe == "cast":
        head.zero_()
        target[-1, 0] = torch.finfo(torch.float32).max
    selected, bounded = select_chunked_targets(
        target, mask, mask.nonzero().flatten(), head, dtype
    )
    assert bounded == (unsafe is None)
    torch.testing.assert_close(selected, target[mask], equal_nan=True)


def test_head_abs_max_rebind_weakref_no_retention_and_grad_parity():
    from verl_speco.backends.target_hidden import (
        _head_abs_max,
        _head_bounds,
        invalidate_target_head_bound,
        select_chunked_targets,
    )

    dtype = torch.float16
    lm_head = torch.nn.Parameter(torch.ones(2, 1, dtype=dtype), requires_grad=False)
    target = torch.tensor([[1.0], [256.0]], dtype=dtype)
    mask = torch.ones(2, dtype=torch.bool)
    rows = torch.arange(2)
    old_storage = weakref.ref(lm_head.untyped_storage())
    assert select_chunked_targets(target, mask, rows, lm_head, dtype)[1]
    assert _head_abs_max(lm_head) is _head_abs_max(lm_head)
    assert old_storage() is not None
    assert lm_head._version == 0
    lm_head.data = torch.tensor([[512.0], [-512.0]], dtype=dtype)
    gc.collect()
    assert old_storage() is None  # Check before any lookup can evict the entry.
    assert lm_head._version == 0
    selected, bounded = select_chunked_targets(target, mask, rows, lm_head, dtype)
    assert not bounded
    assert _head_abs_max(lm_head).item() == 512.0

    # Only the last target overflows. CE uses both rows, L1 only the first.
    hidden = torch.zeros_like(target, requires_grad=True)
    logits = F.linear(hidden, lm_head).float()
    teacher = F.linear(target, lm_head).float()
    assert torch.isfinite(teacher).all(-1).tolist() == [True, False]
    ref = (
        F.cross_entropy(logits, rows)
        + (logits[:1].softmax(-1) - teacher[:1].softmax(-1)).abs().sum()
    )
    loss, *_, valid = fused_chunked_dspark_vocab_loss(
        active_hidden=hidden,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm_head,
        active_target_hidden=selected,
        ce_targets=rows,
        active_weights=torch.ones(2),
        finite_target_hidden=torch.isfinite(selected).all(-1),
        ce_loss_alpha=1.0,
        l1_loss_alpha=1.0,
        has_target=True,
        compute_greedy=False,
        chunk_size=1,
        check_overflow_ratio=not bounded,
        validate_labels=False,
        use_triton=False,
    )
    assert valid.tolist() == [True, False]
    torch.testing.assert_close(
        torch.autograd.grad(loss, hidden)[0],
        torch.autograd.grad(ref, hidden)[0],
        atol=0,
        rtol=0,
    )

    # Simulate allocator reuse with every key field identical, including both
    # pointers, nbytes and _version. Only the storage weakref distinguishes it.
    key, bound, _ = _head_bounds[lm_head]
    for stale_ref in (old_storage, weakref.ref(target.untyped_storage())):
        _head_bounds[lm_head] = (key, torch.zeros_like(bound), stale_ref)
        assert _head_abs_max(lm_head).item() == 512.0
    lm_head.data.copy_(torch.full_like(lm_head, 3.0))
    assert lm_head._version == 0
    invalidate_target_head_bound(lm_head)
    assert _head_abs_max(lm_head).item() == 3.0


def test_frozen_head_bound_invalidation_and_target_gather_count():
    from torch.utils._python_dispatch import TorchDispatchMode

    from verl_speco.backends.target_hidden import select_chunked_targets

    class CountGathers(TorchDispatchMode):
        gathers = 0
        scans = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (
                torch.ops.aten._local_scalar_dense.default,
                torch.ops.aten.equal.default,
            )
            if func in (torch.ops.aten.index.Tensor, torch.ops.aten.nonzero.default):
                self.gathers += 1
            if (
                func in (torch.ops.aten.amax.default, torch.ops.aten.amin.default)
                and args[0] is head
            ):
                self.scans += 1
            return func(*args, **(kwargs or {}))

    head = torch.ones(3, 2)
    t = torch.ones(4, 2)
    mask = torch.tensor([True, False, True, True])
    rows = mask.nonzero().flatten()
    counter = CountGathers()
    with counter:
        _, first = select_chunked_targets(t, mask, rows, head, torch.bfloat16)
        _, second = select_chunked_targets(t, mask, rows, head, torch.bfloat16)
        head[0].copy_(torch.full((2,), 2e38))
        restored, third = select_chunked_targets(t, mask, rows, head, torch.bfloat16)
    assert first and second and not third
    assert counter.scans == 4
    assert counter.gathers == 3  # one existing dynamic target gather per call
    torch.testing.assert_close(restored, t[mask])


@pytest.mark.parametrize("masked", [False, True])
def test_common_denominator_with_late_invalid_draft_and_explicit_mask(masked):
    h = torch.tensor([[0.25], [-0.25], [0.0], [0.0]], requires_grad=True)
    th = -h.detach()
    lm = torch.tensor([[2.0], [-2.0]])
    weights = torch.tensor([0.1, 3.0, 0.5, 14.0])
    labels = torch.tensor([0, 1, 0, 1])
    mask = torch.tensor([True, False, True, True]) if masked else None
    if not masked:
        with torch.no_grad():
            h[-1] = torch.finfo(h.dtype).max  # finite targets, invalid draft

    def run(checked):
        loss, *_ = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm,
            active_target_hidden=th,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=mask,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=True,
            chunk_size=3,
            use_triton=False,
            validate_labels=False,
            check_overflow_ratio=checked,
        )
        return loss, torch.autograd.grad(loss, h)[0]

    torch.testing.assert_close(run(False), run(True), rtol=1e-5, atol=1e-7)


def test_fp16_large_ce_denominator_preserves_small_ce_when_tv_is_zero():
    h = torch.zeros(2, 1, dtype=torch.float16, requires_grad=True)
    th = h.detach().clone()
    th[-1] = 65504.0
    lm = h.new_tensor([[32000.0], [-32000.0]])
    weights = torch.tensor([1.0, 1e10])
    loss, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        active_target_hidden=th,
        lm_head_weight=lm,
        markov_in=None,
        markov_w2_weight=None,
        ce_targets=torch.zeros(2, dtype=torch.long),
        active_weights=weights,
        finite_target_hidden=torch.ones(2, dtype=torch.bool),
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        chunk_size=1,
        use_triton=False,
        validate_labels=False,
    )
    # Only the first row is TV-valid, with identical distributions.
    # Scale just its gradient into range while keeping the second row finite.
    actual = torch.autograd.grad(loss * 16, h)[0]
    expected = (-3200.0 * 16 * weights / weights.sum()).half()
    assert expected[0] != 0
    torch.testing.assert_close(actual[:, 0], expected, atol=0, rtol=1e-3)


def test_joint_triton_kernel_avoids_early_return_break_continue():
    """Triton-Ascend (CANN 8.5 / 9.0) forbids return/break/continue inside @triton.jit."""
    import ast
    from pathlib import Path

    import verl_speco.ops.dspark_fused_chunked_loss as op

    tree = ast.parse(Path(op.__file__).read_text())
    kernels = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_joint_ce_tv_conf_grad_kernel"
    ]
    assert len(kernels) == 1
    forbidden = (ast.Return, ast.Break, ast.Continue)
    assert not any(isinstance(n, forbidden) for n in ast.walk(kernels[0]))


def test_all_draft_overflow_with_huge_weight_produces_zero_finite_grad():
    lm = torch.tensor([[2.0], [-2.0]], dtype=torch.float32)
    h = torch.tensor([[3e38]], dtype=torch.float32, requires_grad=True)
    th = torch.tensor([[0.5]], dtype=torch.float32)
    loss, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=torch.tensor([0]),
        active_weights=torch.tensor([1e35]),
        finite_target_hidden=None,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=False,
        use_triton=False,
        validate_labels=False,
        check_overflow_ratio=False,
    )
    grad = torch.autograd.grad(loss, h)[0]
    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()
    assert torch.equal(grad, torch.zeros_like(grad))


def test_target_head_bound_invalidation_and_empty_inputs():
    from verl_speco.backends.target_hidden import (
        _head_abs_max,
        invalidate_target_head_bound,
        select_chunked_targets,
    )

    # Empty tensors must not raise from amax/amin.
    assert _head_abs_max(torch.empty(0, 4)).item() == 0.0
    sel_empty_rows, bounded_empty_rows = select_chunked_targets(
        torch.ones(2, 4),
        torch.zeros(2, dtype=torch.bool),
        torch.empty(0, dtype=torch.long),
        torch.ones(3, 4),
        torch.bfloat16,
    )
    assert bounded_empty_rows is True
    assert sel_empty_rows.shape == (0, 4)
    sel_empty_cols, bounded_empty_cols = select_chunked_targets(
        torch.empty(2, 0),
        torch.tensor([True, False]),
        torch.tensor([0]),
        torch.ones(3, 0),
        torch.bfloat16,
    )
    assert bounded_empty_cols is False
    assert sel_empty_cols.shape == (1, 0)

    # In-place .data.copy_ preserves both storage identity and _version.
    head = torch.nn.Parameter(torch.ones(4, 2), requires_grad=False)
    assert _head_abs_max(head).item() == 1.0
    head.data.copy_(torch.full((4, 2), 1e38))
    invalidate_target_head_bound(head)
    assert _head_abs_max(head).item() == pytest.approx(1e38)


def test_run_chunk_joint_kernel_merge_in_tile_handles_non_contiguous_target(
    monkeypatch,
):
    import verl_speco.ops.dspark_fused_chunked_loss as op

    draft = torch.zeros(2, 4, dtype=torch.float16)
    target_backing = torch.zeros(2, 8, dtype=torch.float16)
    target_nc = target_backing[:, ::2]
    assert not target_nc.is_contiguous()
    labels = torch.zeros(2, dtype=torch.long)
    w = torch.ones(2, dtype=torch.float32)
    outputs = (
        torch.empty(2, dtype=torch.float32),
        torch.zeros(2, dtype=torch.float32),
        torch.zeros(2, dtype=torch.float32),
        torch.empty(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.int32),
    )

    class FakeKernel:
        def __getitem__(self, grid):
            def launch(draft_flat, target_flat, *_args, **_kw):
                draft_flat.fill_(1.5)
                target_flat.fill_(-2.5)

            return launch

    monkeypatch.setattr(op, "triton", object())
    monkeypatch.setattr(
        op, "_joint_ce_tv_conf_grad_kernel", FakeKernel(), raising=False
    )
    grad, tv = op._run_chunk_joint_kernel(
        draft,
        target_nc,
        labels,
        w,
        w,
        has_target=True,
        compute_greedy=False,
        compute_grad=True,
        has_ce_grad=True,
        has_tv_grad=True,
        use_triton=True,
        stats_only=False,
        merge_in_tile=True,
        outputs=outputs,
    )
    assert grad is not None and tv is not None
    assert torch.equal(grad, torch.full_like(grad, 1.5))
    assert torch.equal(tv, torch.full_like(tv, -2.5))


def test_greedy_accept_zeroed_on_invalid_draft_row_and_eager_helper_no_ce_grad():
    import verl_speco.ops.dspark_fused_chunked_loss as op

    h = torch.tensor([[float("nan"), 0.0], [0.1, -0.1]], requires_grad=True)
    th = torch.tensor([[2.0, 0.0], [0.0, 1.0]])
    lm = torch.eye(2)
    _, ce, tv, greedy, *_ = fused_chunked_dspark_vocab_loss(
        active_hidden=h,
        markov_in=None,
        markov_w2_weight=None,
        lm_head_weight=lm,
        active_target_hidden=th,
        ce_targets=torch.tensor([0, 1]),
        active_weights=torch.ones(2),
        finite_target_hidden=None,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_greedy=True,
        use_triton=False,
        validate_labels=False,
    )
    assert torch.isnan(ce[0])
    assert tv[0].item() == 0.0
    assert greedy[0].item() == 0.0
    assert greedy[1].item() > 0.0

    # Eager helper with has_ce_grad=False must not raise UnboundLocalError.
    draft = torch.zeros(2, 4, dtype=torch.float16)
    target = torch.zeros(2, 4, dtype=torch.float16)
    labels = torch.zeros(2, dtype=torch.long)
    w = torch.ones(2, dtype=torch.float32)
    *_, g_none = op._eager_joint_ce_tv_conf_grad(
        draft,
        target,
        labels,
        w,
        w,
        has_target=True,
        compute_greedy=False,
        compute_grad=True,
        has_ce_grad=False,
        has_tv_grad=False,
    )
    assert g_none is not None and torch.equal(g_none, torch.zeros_like(draft))
    *_, g_tv_merge = op._eager_joint_ce_tv_conf_grad(
        draft,
        target,
        labels,
        w,
        w,
        has_target=True,
        compute_greedy=False,
        compute_grad=True,
        has_ce_grad=False,
        has_tv_grad=True,
        merge_in_tile=True,
    )
    assert g_tv_merge is not None and torch.equal(g_tv_merge, torch.zeros_like(draft))


def test_head_abs_max_does_not_cache_under_inference_mode():
    from verl_speco.backends.target_hidden import _head_abs_max, _head_bounds

    head = torch.ones(4, 2)
    with torch.inference_mode():
        b_inf = _head_abs_max(head)
        assert b_inf.item() == 1.0
    assert head not in _head_bounds


def test_explicit_mask_opt_out_handles_fp32_to_fp16_cast_overflow():
    h = torch.tensor([[1e5], [0.25], [-0.25]], dtype=torch.float32, requires_grad=True)
    lm = torch.tensor([[2.0], [-2.0]], dtype=torch.float32)
    th = torch.tensor([[0.5], [0.5], [0.5]], dtype=torch.float32)
    mask = torch.tensor([True, False, True])
    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        l_ref, *_ = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm,
            active_target_hidden=th,
            ce_targets=torch.tensor([0, 1, 0]),
            active_weights=torch.ones(3),
            finite_target_hidden=mask,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=False,
            use_triton=False,
            validate_labels=False,
            check_overflow_ratio=True,
        )
        g_ref = torch.autograd.grad(l_ref, h)[0]
        l_opt, *_ = fused_chunked_dspark_vocab_loss(
            active_hidden=h,
            markov_in=None,
            markov_w2_weight=None,
            lm_head_weight=lm,
            active_target_hidden=th,
            ce_targets=torch.tensor([0, 1, 0]),
            active_weights=torch.ones(3),
            finite_target_hidden=mask,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_greedy=False,
            use_triton=False,
            validate_labels=False,
            check_overflow_ratio=False,
        )
        g_opt = torch.autograd.grad(l_opt, h)[0]
    torch.testing.assert_close(l_opt, l_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(g_opt, g_ref, atol=1e-4, rtol=1e-4)
