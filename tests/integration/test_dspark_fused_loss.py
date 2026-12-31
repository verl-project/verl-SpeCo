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

from verl_speco.ops import dspark_fused_loss as ops
from verl_speco.ops.dspark_fused_loss import (
    fused_chunked_vocab_loss,
    fused_label_cross_entropy,
    fused_label_cross_entropy_with_metrics,
    fused_loss_capability,
    fused_total_variation,
    fused_total_variation_and_label_ce_with_metrics,
    fused_total_variation_and_teacher_ce_with_metrics,
)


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


def test_fused_label_ce_matches_eager_forward_and_backward() -> None:
    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason)
    torch.manual_seed(7)
    labels = torch.tensor([0, 17, 256], device=device, dtype=torch.long)
    eager_logits = torch.randn(3, 257, device=device, requires_grad=True)
    fused_logits = eager_logits.detach().clone().requires_grad_(True)

    eager = torch.nn.functional.cross_entropy(
        eager_logits.float(), labels, reduction="none"
    )
    fused = fused_label_cross_entropy(fused_logits, labels)
    grad = torch.tensor([0.25, 1.0, -0.5], device=device)
    eager.backward(grad)
    fused.backward(grad)

    torch.testing.assert_close(fused, eager, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        fused_logits.grad, eager_logits.grad, atol=2e-5, rtol=2e-5
    )


def test_fused_tv_matches_eager_forward_and_draft_backward() -> None:
    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason)
    torch.manual_seed(11)
    eager_draft = torch.randn(3, 257, device=device, requires_grad=True)
    fused_draft = eager_draft.detach().clone().requires_grad_(True)
    target = torch.randn(3, 257, device=device, requires_grad=True)

    eager_probs = torch.softmax(eager_draft.float(), dim=-1)
    target_probs = torch.softmax(target.detach().float(), dim=-1)
    eager = 0.5 * (eager_probs - target_probs).abs().sum(dim=-1)
    fused = fused_total_variation(fused_draft, target)
    grad = torch.tensor([0.25, 1.0, -0.5], device=device)
    eager.backward(grad)
    fused.backward(grad)

    torch.testing.assert_close(fused, eager, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(
        fused_draft.grad, eager_draft.grad, atol=3e-5, rtol=3e-5
    )
    assert target.grad is None


@pytest.mark.parametrize("use_l1", [False, True])
def test_joint_teacher_ce_matches_weighted_eager_specopd(use_l1) -> None:
    from verl_speco.backends.specopd_loss import specopd_distribution_loss

    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason)
    torch.manual_seed(28)
    q = torch.randn(2, 3, 16385, device=device)
    p = torch.randn_like(q)
    # A tie spanning vocabulary tiles must use the first teacher label.
    p[..., 7] = p[..., -1] = 12.0
    p.requires_grad_()
    valid = torch.tensor([[True, True, True], [True, False, False]], device=device)
    weights = torch.tensor([[1.0, 2.0, 1.0], [0.6, 0.0, 0.0]], device=device)
    out = []
    for mode in ("eager", "fused"):
        logits = q.clone().requires_grad_()
        loss, count, _ = specopd_distribution_loss(
            logits, p, valid, use_l1=use_l1, position_weights=weights,
            distribution_weight=0.9, ce_weight=0.1, distribution_loss_impl=mode,
        )
        grad, = torch.autograd.grad(loss / count, logits)
        out.append((loss, count, grad))
    torch.testing.assert_close(out[0], out[1], atol=3e-5, rtol=3e-5)
    assert out[1][2][1, 1:].abs().sum() == 0
    assert p.grad is None


def test_fused_label_ce_with_metrics_matches_eager_including_ties() -> None:
    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason)
    torch.manual_seed(31)
    vocab = 5000  # Spans multiple NPU tiles (MAX_FUSED_SIZE_NPU=4096).
    logits = torch.randn(4, vocab, device=device, requires_grad=True)
    with torch.no_grad():
        logits[3].zero_()  # All-tie row: only indices 0..4 are top-5.
    labels = torch.tensor([0, 4100, vocab - 1, 10], device=device, dtype=torch.long)

    fused_logits = logits.detach().clone().requires_grad_(True)
    eager = torch.nn.functional.cross_entropy(logits.float(), labels, reduction="none")
    fused, metrics = fused_label_cross_entropy_with_metrics(
        fused_logits, labels, validate_labels=False
    )
    grad = torch.tensor([0.5, 1.0, 0.25, 0.0], device=device)
    eager.backward(grad)
    fused.backward(grad)

    torch.testing.assert_close(fused, eager, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(fused_logits.grad, logits.grad, atol=2e-5, rtol=2e-5)
    assert torch.equal(metrics["draft_argmax"], logits.detach().argmax(dim=-1))
    top5_ref = logits.detach().topk(5, dim=-1).indices.eq(labels.unsqueeze(-1)).any(dim=-1)
    assert torch.equal(metrics["top5_hit"][:3], top5_ref[:3])
    assert metrics["top5_hit"][3].item() is False


@pytest.mark.parametrize("inplace", [False, True])
def test_ascend_split_loss_launches_preserve_joint_loss_and_gradients(monkeypatch, inplace):
    device = _accelerator_device()
    if device.type != "npu" or not fused_loss_capability(device).available:
        pytest.skip("Ascend Triton unavailable")
    torch.manual_seed(123)
    draft = torch.randn(7, 5003, device=device)
    target = torch.randn_like(draft)
    labels = torch.tensor([0, 4096, 2, 4200, 4, 5002, 6], device=device)
    weights = torch.linspace(0.5, 1.0, draft.size(0), device=device)

    def run():
        logits = draft.clone().requires_grad_(True)
        tv, ce, metrics = fused_total_variation_and_label_ce_with_metrics(
            logits, target, labels, inplace=inplace
        )
        (grad,) = torch.autograd.grad(((tv + 0.1 * ce) * weights).sum(), logits)
        return tv, ce, metrics, grad

    expected = run()
    # Force row splits in forward and splits along both axes in backward.
    monkeypatch.setattr(ops, "_MAX_ASCEND_GRID_SIZE", 1)
    torch.testing.assert_close(run(), expected)


@pytest.mark.parametrize("ce_source", ["labels", "teacher"])
@pytest.mark.parametrize("return_metrics", [True, False])
def test_joint_fused_ce_tv_with_metrics_matches_eager(
    ce_source: str, return_metrics: bool
) -> None:
    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason)
    torch.manual_seed(42)
    vocab = 5000  # Spans multiple NPU tiles (MAX_FUSED_SIZE_NPU=4096).
    eager_draft = torch.randn(3, vocab, device=device, requires_grad=True)
    fused_draft = eager_draft.detach().clone().requires_grad_(True)
    target = torch.randn(3, vocab, device=device)
    labels = torch.tensor([5, 4200, vocab - 1], device=device, dtype=torch.long)

    ce_labels = labels if ce_source == "labels" else target.argmax(dim=-1)
    eager_ce = torch.nn.functional.cross_entropy(
        eager_draft.float(), ce_labels, reduction="none"
    )
    eager_dp = torch.softmax(eager_draft.float(), dim=-1)
    eager_tp = torch.softmax(target.float(), dim=-1)
    eager_tv = 0.5 * (eager_dp - eager_tp).abs().sum(dim=-1)
    eager_total = (0.1 * eager_ce + 0.9 * 2.0 * eager_tv).mean()
    eager_total.backward()

    if ce_source == "labels":
        tv, ce, metrics = fused_total_variation_and_label_ce_with_metrics(
            fused_draft,
            target,
            labels,
            average_ties=False,
            validate_labels=False,
            return_metrics=return_metrics,
        )
    else:
        tv, ce, metrics = fused_total_variation_and_teacher_ce_with_metrics(
            fused_draft,
            target,
            average_ties=False,
            return_metrics=return_metrics,
        )
        assert torch.equal(metrics["target_argmax"], ce_labels)
    fused_total = (0.1 * ce + 0.9 * 2.0 * tv).mean()
    fused_total.backward()

    torch.testing.assert_close(ce, eager_ce, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(tv, eager_tv, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(
        fused_draft.grad, eager_draft.grad, atol=3e-5, rtol=3e-5
    )
    if return_metrics:
        assert torch.equal(metrics["draft_argmax"], eager_draft.detach().argmax(dim=-1))
        top5_ref = (
            eager_draft.detach()
            .topk(5, dim=-1)
            .indices.eq(ce_labels.unsqueeze(-1))
            .any(dim=-1)
        )
        assert torch.equal(metrics["top5_hit"], top5_ref)
        greedy_ref = eager_tp.gather(
            -1, metrics["draft_argmax"].unsqueeze(-1)
        ).squeeze(-1)
        greedy_opt = torch.exp(
            target.gather(-1, metrics["draft_argmax"].unsqueeze(-1))
            .squeeze(-1)
            .float()
            - metrics["lse_t"]
        )
        torch.testing.assert_close(greedy_opt, greedy_ref, atol=3e-5, rtol=3e-5)
    else:
        assert "draft_argmax" not in metrics
        assert "top5_hit" not in metrics
        if ce_source == "labels":
            assert metrics == {}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["ce", "ce_metrics", "tv", "joint_label", "joint_teacher"])
def test_inplace_fused_losses_overwrite_logits_and_match_out_of_place(
    dtype: torch.dtype, mode: str
) -> None:
    device = _accelerator_device()
    capability = fused_loss_capability(device)
    if not capability.available:
        pytest.skip(capability.reason)
    torch.manual_seed(53)
    vocab = 5000  # Spans multiple NPU tiles (MAX_FUSED_SIZE_NPU=4096).
    hidden = torch.randn(4, 16, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(vocab, 16, device=device, dtype=dtype)
    target = torch.randn(4, vocab, device=device, dtype=dtype)
    labels = torch.tensor([0, 4100, vocab - 1, 7], device=device, dtype=torch.long)
    row_weights = torch.tensor([0.5, 1.0, 0.25, 0.0], device=device, dtype=torch.float32)

    def _run(inplace: bool):
        h = hidden.detach().clone().requires_grad_(True)
        logits = torch.nn.functional.linear(h, weight)
        orig_ptr = logits.data_ptr()
        captured_grad: dict[str, torch.Tensor] = {}
        logits.register_hook(lambda g: captured_grad.setdefault("grad", g))
        if mode == "ce":
            loss = (
                fused_label_cross_entropy(logits, labels, inplace=inplace) * row_weights
            ).sum()
        elif mode == "ce_metrics":
            ce, _ = fused_label_cross_entropy_with_metrics(
                logits, labels, inplace=inplace
            )
            loss = (ce * row_weights).sum()
        elif mode == "tv":
            loss = (
                fused_total_variation(logits, target, inplace=inplace) * row_weights
            ).sum()
        elif mode == "joint_label":
            tv, ce, _ = fused_total_variation_and_label_ce_with_metrics(
                logits, target, labels, return_metrics=True, inplace=inplace
            )
            loss = ((0.1 * ce + 0.9 * 2.0 * tv) * row_weights).sum()
        else:
            tv, ce, _ = fused_total_variation_and_teacher_ce_with_metrics(
                logits, target, return_metrics=True, inplace=inplace
            )
            loss = ((0.1 * ce + 0.9 * 2.0 * tv) * row_weights).sum()
        loss.backward()
        return loss.detach(), h.grad.detach(), captured_grad["grad"].detach(), orig_ptr

    ref_loss, ref_h_grad, ref_logits_grad, ref_ptr = _run(inplace=False)
    inp_loss, inp_h_grad, inp_logits_grad, inp_ptr = _run(inplace=True)

    assert ref_logits_grad.data_ptr() != ref_ptr
    assert inp_logits_grad.data_ptr() == inp_ptr
    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(inp_loss, ref_loss, atol=atol, rtol=rtol)
    torch.testing.assert_close(inp_logits_grad, ref_logits_grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(inp_h_grad, ref_h_grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("component", ["ce", "tv", "both"])
def test_noncontiguous_joint_retained_graph_and_unused_output(component):
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    torch.manual_seed(19)
    x = torch.randn(5003, 3, device=device).T.requires_grad_()
    target = torch.randn_like(x)
    labels = torch.tensor([0, 1, 5002], device=device)
    tv, ce, _ = fused_total_variation_and_label_ce_with_metrics(x, target, labels)
    ref_tv = 0.5 * (x.softmax(-1) - target.softmax(-1)).abs().sum(-1)
    ref_ce = torch.nn.functional.cross_entropy(x, labels, reduction="none")

    def objective(t, c):
        return {"ce": c, "tv": t, "both": 0.2 * c + 0.8 * t}[component].sum()

    ref, = torch.autograd.grad(objective(ref_tv, ref_ce), x)
    loss = objective(tv, ce)
    for retain in (True, False):
        grad, = torch.autograd.grad(loss, x, retain_graph=retain)
        torch.testing.assert_close(grad, ref, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("teacher_ce,top5", [(False, False), (True, True)])
def test_greedy_ce_skips_tv_and_optional_top5(teacher_ce, top5):
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    torch.manual_seed(89)
    x = torch.randn(4, 5003, device=device, requires_grad=True)
    target = torch.randn_like(x)
    labels = target.argmax(-1)
    options = dict(compute_tv=False, return_top5=top5)
    if teacher_ce:
        tv, ce, metrics = fused_total_variation_and_teacher_ce_with_metrics(x, target, **options)
    else:
        tv, ce, metrics = fused_total_variation_and_label_ce_with_metrics(x, target, labels, **options)
    assert tv is None
    assert ("top5_hit" in metrics) == top5
    assert torch.equal(metrics["draft_argmax"], x.argmax(-1))
    torch.testing.assert_close(metrics["lse_t"], target.logsumexp(-1), atol=3e-5, rtol=3e-5)
    ref = torch.nn.functional.cross_entropy(x, labels, reduction="none")
    torch.testing.assert_close(ce, ref, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(torch.autograd.grad(ce.sum(), x), torch.autograd.grad(ref.sum(), x),
                               atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("teacher_ce", [False, True])
def test_chunked_joint_inplace_matches_unchunked_and_handles_tail(teacher_ce):
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
    from types import SimpleNamespace

    torch.manual_seed(62)
    head = torch.randn(5003, 16, device=device)
    teacher = torch.randn(7, 16, device=device)
    x = torch.randn(7, 16, device=device, requires_grad=True)
    targets = torch.randint(0, head.size(0), (7,), device=device)
    weights = torch.linspace(0, 1, 7, device=device)

    def run(chunk, inplace):
        model = SimpleNamespace(
            ce_target_source="target_argmax" if teacher_ce else "labels",
            confidence_loss_enabled=True, confidence_target_mode="greedy",
            l1_loss_alpha=0.9, fast_logits_metrics=True, inplace_logits_grad=inplace,
            vat_objective=None, opd_objective=None, l1_chunk_size=chunk,
        )
        tv, ce, metrics = backend.DSparkTrainingModel._joint_loss_chunks(
            model, x @ head.T, teacher, targets, head, validate_labels=True,
        )
        loss = ((0.1 * ce + 1.8 * tv) * weights).sum()
        grad, = torch.autograd.grad(loss, x)
        return loss, grad, metrics

    torch.testing.assert_close(run(3, True), run(0, False), atol=1e-4, rtol=1e-4)


def test_explicit_inplace_rejects_repeated_backward():
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    logits = torch.randn(3, 257, device=device, requires_grad=True)
    labels = torch.arange(3, device=device)
    loss = fused_label_cross_entropy(logits, labels, inplace=True).sum()
    torch.autograd.grad(loss, logits, retain_graph=True)
    with pytest.raises(RuntimeError, match="single backward"):
        torch.autograd.grad(loss, logits)


def test_bfloat16_fused_top5_ties_across_tiles():
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    logits = torch.zeros(2, 5000, device=device, dtype=torch.bfloat16)
    logits[:, :4] = 3
    logits[:, 10] = logits[:, 4200] = 2
    labels = torch.tensor([10, 4200], device=device)
    _, metrics = fused_label_cross_entropy_with_metrics(logits, labels)
    assert metrics["top5_hit"].tolist() == [True, False]


def test_fused_chunked_triton_fp16_gradients_stay_finite():
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    hidden = torch.tensor(
        [[0.0, 1.0], [0.0, 1.0]],
        device=device,
        dtype=torch.float16,
        requires_grad=True,
    )
    lm_head = torch.tensor(
        [[50000.0, 0.0], [-50000.0, 10.0]], device=device, dtype=torch.float16
    )
    labels = torch.zeros(2, device=device, dtype=torch.long)
    loss, *_ = fused_chunked_vocab_loss(
        active_hidden=hidden,
        lm_head_weight=lm_head,
        active_weights=torch.full((2,), 100_000.0, device=device),
        labels=labels,
        chunk_size=1,
        use_triton=True,
    )
    reference = torch.nn.functional.cross_entropy(
        torch.nn.functional.linear(hidden, lm_head).float(), labels
    )
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(
        torch.autograd.grad(loss, hidden)[0], torch.autograd.grad(reference, hidden)[0]
    )


@pytest.mark.parametrize("teacher_ce", [False, True])
@pytest.mark.parametrize("compute_tv", [True, False])
@pytest.mark.parametrize("overlap_streams", [False, True])
def test_fused_chunked_vocab_loss_triton_matches_eager_multi_tile(
    teacher_ce: bool, compute_tv: bool, overlap_streams: bool
):
    device = _accelerator_device()
    if not fused_loss_capability(device).available:
        pytest.skip("Triton unavailable")
    torch.manual_seed(73)
    n, h, r, v = 9, 16, 8, 5003  # Spans multiple Ascend tiles (4096).
    lm_head = torch.randn(v, h, device=device, dtype=torch.bfloat16) * 0.1
    th = torch.randn(n, h, device=device, dtype=torch.bfloat16)
    labels = torch.randint(0, v, (n,), device=device)
    weights = torch.linspace(0.25, 1.0, n, device=device)
    l1_alpha = 0.9 if compute_tv else 0.0

    h_e = torch.randn(n, h, device=device, dtype=torch.bfloat16, requires_grad=True)
    m_e = torch.randn(n, r, device=device, dtype=torch.bfloat16, requires_grad=True)
    w2_e = torch.randn(v, r, device=device, dtype=torch.bfloat16, requires_grad=True)

    h_t = h_e.detach().clone().requires_grad_(True)
    m_t = m_e.detach().clone().requires_grad_(True)
    w2_t = w2_e.detach().clone().requires_grad_(True)

    eager_out = fused_chunked_vocab_loss(
        active_hidden=h_e,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m_e,
        markov_w2_weight=w2_e,
        active_target_hidden=th,
        labels=None if teacher_ce else labels,
        ce_loss_alpha=0.1,
        l1_loss_alpha=l1_alpha,
        has_target=True,
        teacher_ce=teacher_ce,
        compute_tv=compute_tv,
        compute_greedy=True,
        return_metrics=True,
        return_top5=True,
        chunk_size=4,
        validate_labels=False,
        use_triton=False,
        overlap_streams=False,
    )
    eager_out[0].backward()

    triton_out = fused_chunked_vocab_loss(
        active_hidden=h_t,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m_t,
        markov_w2_weight=w2_t,
        active_target_hidden=th,
        labels=None if teacher_ce else labels,
        ce_loss_alpha=0.1,
        l1_loss_alpha=l1_alpha,
        has_target=True,
        teacher_ce=teacher_ce,
        compute_tv=compute_tv,
        compute_greedy=True,
        return_metrics=True,
        return_top5=True,
        chunk_size=4,
        validate_labels=False,
        use_triton=True,
        overlap_streams=overlap_streams,
    )
    triton_out[0].backward()

    torch.testing.assert_close(triton_out[0], eager_out[0], atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(triton_out[1], eager_out[1], atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(triton_out[2], eager_out[2], atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(triton_out[3], eager_out[3], atol=2e-4, rtol=1e-3)
    assert torch.equal(triton_out[4], eager_out[4])
    assert torch.equal(triton_out[5], eager_out[5])
    if teacher_ce:
        assert torch.equal(triton_out[6], eager_out[6])
    torch.testing.assert_close(h_t.grad, h_e.grad, atol=3e-3, rtol=3e-2)
    torch.testing.assert_close(m_t.grad, m_e.grad, atol=3e-3, rtol=3e-2)
    torch.testing.assert_close(w2_t.grad, w2_e.grad, atol=3e-3, rtol=3e-2)
