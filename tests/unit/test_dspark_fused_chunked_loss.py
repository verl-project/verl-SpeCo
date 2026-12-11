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
"""Unit tests for unified chunked fused DSpark vocab loss."""

from __future__ import annotations

from math import prod
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl_speco.backends import dspark_trainer_backend as dspark_backend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainingModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.ops import dspark_fused_loss as ops
from verl_speco.ops.dspark_fused_loss import fused_chunked_vocab_loss
from verl_speco.trainer.draft_training_loop import _validate_reference_part_loss_recipe


@pytest.mark.parametrize(
    "device,rows,tiles_per_row,expected",
    [
        (
            "npu",
            9177,
            38,
            [((1724, 38), 1724 * i, 0) for i in range(5)] + [((557, 38), 8620, 0)],
        ),
        ("npu", 65537, None, [((65535,), 0, None), ((2,), 65535, None)]),
        ("npu", 1, 65536, [((1, 65535), 0, 0), ((1, 1), 0, 65535)]),
        ("npu", 65535, 1, [((65535, 1), 0, 0)]),
        ("cuda", 9177, 38, [((9177, 38), 0, 0)]),
        ("cuda", 65537, None, [((65537,), 0, None)]),
        ("npu", 0, None, []),
    ],
)
def test_loss_launch_grid_respects_ascend_core_dim(device, rows, tiles_per_row, expected):
    logits = SimpleNamespace(shape=(rows, 151936), device=SimpleNamespace(type=device))
    output = object()
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(actual_logits, actual_output, *, row_start, tile_start=None):
                assert actual_logits is logits
                assert actual_output is output
                if device == "npu":
                    assert prod(grid) <= 65535
                launches.append((grid, row_start, tile_start))

            return launch

    ops._launch_loss_kernel(Kernel(), logits, output, tiles_per_row=tiles_per_row)
    assert launches == expected


def _dspark_model(
    *,
    markov_head_type: str = "vanilla",
    markov_rank: int = 4,
    enable_confidence_head: bool = True,
    confidence_head_alpha: float = 0.0,
    confidence_target_mode: str = "greedy",
    ce_loss_alpha: float = 0.1,
    l1_loss_alpha: float = 0.9,
    ce_target_source: str = "labels",
    loss_mode: str = "full_vocab",
    fused_chunked_loss: bool | str = False,
    fused_chunk_size: int = 4,
    l1_chunk_size: int = 0,
    lk_loss_alpha: float = 0.0,
    per_position_loss_weight: str = "fixed_exp_decay",
) -> DSparkTrainingModel:
    cfg = DSparkConfig(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        block_size=3,
        mask_token_id=31,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[0, 2],
        markov_rank=markov_rank,
        markov_head_type=markov_head_type,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_markov=bool(markov_rank > 0),
    )
    draft = DSparkDraftModel(cfg)
    return DSparkTrainingModel(
        draft_model=draft,
        block_size=3,
        num_anchors=2,
        ce_loss_alpha=ce_loss_alpha,
        l1_loss_alpha=l1_loss_alpha,
        lk_loss_alpha=lk_loss_alpha,
        confidence_head_alpha=confidence_head_alpha,
        confidence_target_mode=confidence_target_mode,
        ce_target_source=ce_target_source,
        loss_mode=loss_mode,
        per_position_loss_weight=per_position_loss_weight,
        distribution_loss_impl="eager",
        l1_chunk_size=l1_chunk_size,
        fused_chunked_loss=fused_chunked_loss,
        fused_chunk_size=fused_chunk_size,
    )


def _reference_vocab_loss(
    *,
    active_hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    active_weights: torch.Tensor,
    markov_in: torch.Tensor | None,
    markov_w2_weight: torch.Tensor | None,
    active_target_hidden: torch.Tensor | None,
    labels: torch.Tensor | None,
    ce_loss_alpha: float,
    l1_loss_alpha: float,
    has_target: bool,
    teacher_ce: bool,
    compute_tv: bool,
    compute_greedy: bool,
):
    logits = F.linear(active_hidden, lm_head_weight)
    if markov_in is not None and markov_w2_weight is not None:
        logits = logits + F.linear(markov_in, markov_w2_weight)
    x = logits.float()
    log_dp = F.log_softmax(x, dim=-1)
    dp = log_dp.exp()

    target_argmax = torch.zeros(x.size(0), dtype=torch.long)
    tp = None
    target_valid = torch.zeros(x.size(0), dtype=torch.bool)
    if has_target:
        assert active_target_hidden is not None
        with torch.no_grad():
            y = F.linear(active_target_hidden, lm_head_weight).float()
            tp = F.log_softmax(y, dim=-1).exp()
            target_valid = torch.isfinite(tp).all(dim=-1)
            if teacher_ce:
                target_argmax = y.argmax(dim=-1)
                eff_labels = target_argmax
            else:
                assert labels is not None
                eff_labels = labels
    else:
        assert labels is not None
        eff_labels = labels

    ce_raw = -log_dp.gather(-1, eff_labels.unsqueeze(-1)).squeeze(-1)
    if teacher_ce:
        ce_raw = torch.where(target_valid, ce_raw, torch.full_like(ce_raw, float("nan")))
    ce_finite = torch.isfinite(ce_raw)
    ce_safe = torch.where(ce_finite, ce_raw, torch.zeros_like(ce_raw))
    ce_w = active_weights.float() * ce_finite.float()
    ce_loss = (ce_safe * ce_w).sum() / ce_w.sum().clamp(min=1e-6)

    tv_raw = torch.zeros_like(ce_raw)
    greedy = torch.zeros_like(ce_raw)
    l1_loss = ce_loss.new_zeros(())
    if has_target:
        assert tp is not None
        dist_mask = ce_finite & target_valid
        if compute_tv:
            tv_raw = torch.where(
                dist_mask, 1.0 - torch.minimum(dp, tp).sum(dim=-1), torch.zeros_like(ce_raw)
            )
        if l1_loss_alpha > 0.0:
            l1_w = active_weights.float() * dist_mask.float()
            l1_loss = (2.0 * tv_raw * l1_w).sum() / l1_w.sum().clamp(min=1e-6)
        if compute_greedy:
            d_arg = x.detach().argmax(dim=-1)
            greedy = torch.where(
                target_valid,
                tp.gather(-1, d_arg.unsqueeze(-1)).squeeze(-1).clamp(0.0, 1.0),
                torch.zeros_like(ce_raw),
            )

    combined = ce_loss * ce_loss_alpha + l1_loss * l1_loss_alpha
    d_arg = x.detach().argmax(dim=-1)
    target_logit = x.detach().gather(-1, eff_labels.unsqueeze(-1))
    cols = torch.arange(x.size(-1)).unsqueeze(0)
    top5_hit = (
        (x.detach() > target_logit)
        | ((x.detach() == target_logit) & (cols < eff_labels.unsqueeze(-1)))
    ).sum(dim=-1) < 5
    return combined, ce_raw, tv_raw, greedy, d_arg, top5_hit, target_argmax


def _reference_trainer(model):
    head = torch.nn.Linear(8, 32, bias=False).requires_grad_(False)
    return SimpleNamespace(
        backend=SimpleNamespace(
            model_type="dspark", target_lm_head=SimpleNamespace(fc=head)
        ),
        runtime_device=torch.device("cpu"),
        model=model,
    )


@pytest.mark.parametrize("teacher_ce", [False, True])
@pytest.mark.parametrize("has_markov", [False, True])
@pytest.mark.parametrize("chunk_size", [3, 16])
@pytest.mark.parametrize("conf_mode", ["greedy", "probabilistic"])
def test_fused_chunked_vocab_loss_matches_reference_forward_and_grads(
    teacher_ce: bool, has_markov: bool, chunk_size: int, conf_mode: str
):
    torch.manual_seed(17)
    n, h, r, v = 10, 8, 4, 37
    lm_head = torch.randn(v, h) * 0.2
    th = torch.randn(n, h)
    labels = torch.randint(0, v, (n,))
    weights = torch.rand(n) + 0.1

    h_ref = torch.randn(n, h, requires_grad=True)
    h_fus = h_ref.detach().clone().requires_grad_(True)
    if has_markov:
        m_ref = torch.randn(n, r, requires_grad=True)
        w2_ref = torch.randn(v, r, requires_grad=True)
        m_fus = m_ref.detach().clone().requires_grad_(True)
        w2_fus = w2_ref.detach().clone().requires_grad_(True)
    else:
        m_ref = w2_ref = m_fus = w2_fus = None

    ref_loss, ref_ce, ref_tv, ref_greedy, ref_arg, ref_top5, ref_t_arg = (
        _reference_vocab_loss(
            active_hidden=h_ref,
            lm_head_weight=lm_head,
            active_weights=weights,
            markov_in=m_ref,
            markov_w2_weight=w2_ref,
            active_target_hidden=th,
            labels=None if teacher_ce else labels,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            teacher_ce=teacher_ce,
            compute_tv=True,
            compute_greedy=(conf_mode == "greedy"),
        )
    )
    ref_loss.backward()

    (
        fus_loss,
        fus_ce,
        fus_tv,
        fus_greedy,
        fus_arg,
        fus_top5,
        fus_t_arg,
        fus_t_valid,
    ) = fused_chunked_vocab_loss(
        active_hidden=h_fus,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m_fus,
        markov_w2_weight=w2_fus,
        active_target_hidden=th,
        labels=None if teacher_ce else labels,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        teacher_ce=teacher_ce,
        compute_tv=True,
        compute_greedy=(conf_mode == "greedy"),
        return_metrics=True,
        return_top5=True,
        chunk_size=chunk_size,
        use_triton=False,
    )
    fus_loss.backward()

    torch.testing.assert_close(fus_loss, ref_loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fus_ce, ref_ce, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fus_tv, ref_tv, atol=1e-5, rtol=1e-5)
    if conf_mode == "greedy":
        torch.testing.assert_close(fus_greedy, ref_greedy, atol=1e-5, rtol=1e-5)
    assert torch.equal(fus_arg, ref_arg)
    assert torch.equal(fus_top5, ref_top5)
    if teacher_ce:
        assert torch.equal(fus_t_arg, ref_t_arg)
    assert bool(fus_t_valid.all())
    assert h_ref.grad is not None and h_fus.grad is not None
    torch.testing.assert_close(h_fus.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
    if has_markov:
        assert m_ref is not None and m_fus is not None
        assert w2_ref is not None and w2_fus is not None
        assert m_ref.grad is not None and m_fus.grad is not None
        assert w2_ref.grad is not None and w2_fus.grad is not None
        torch.testing.assert_close(m_fus.grad, m_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w2_fus.grad, w2_ref.grad, atol=1e-5, rtol=1e-5)


def test_fused_chunked_vocab_loss_batches_draft_and_teacher_lm_head_gemm(monkeypatch):
    """Draft and teacher projections share one [2C, H] @ [H, V] F.linear per chunk."""
    torch.manual_seed(3)
    n, h, v, chunk_size = 7, 8, 24, 3
    lm_head = torch.randn(v, h)
    active_hidden = torch.randn(n, h, requires_grad=True)
    target_hidden = torch.randn(n, h)
    labels = torch.randint(0, v, (n,))
    weights = torch.ones(n)

    orig_linear = F.linear
    linear_shapes: list[tuple[int, int]] = []

    def spy_linear(inp, weight, bias=None):
        linear_shapes.append(tuple(inp.shape))
        return orig_linear(inp, weight, bias)

    monkeypatch.setattr(ops.F, "linear", spy_linear)

    loss, *_ = fused_chunked_vocab_loss(
        active_hidden=active_hidden,
        lm_head_weight=lm_head,
        active_weights=weights,
        active_target_hidden=target_hidden,
        labels=labels,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_tv=True,
        chunk_size=chunk_size,
        use_triton=False,
    )
    loss.backward()
    # 3 chunks of sizes (3, 3, 1) -> batched [2C, H] inputs of sizes (6, 6, 2).
    assert linear_shapes == [(6, h), (6, h), (2, h)]


def test_fused_chunked_vocab_loss_handles_pure_ce_and_confidence_only_zero_grads():
    torch.manual_seed(11)
    n, h, r, v = 6, 8, 4, 20
    lm_head = torch.randn(v, h) * 0.2
    th = torch.randn(n, h)
    labels = torch.randint(0, v, (n,))
    weights = torch.ones(n)

    # 1) Pure CE (has_target=False)
    h1 = torch.randn(n, h, requires_grad=True)
    m1 = torch.randn(n, r, requires_grad=True)
    w2_1 = torch.randn(v, r, requires_grad=True)
    loss1, ce1, _, _, arg1, top5_1, _, _ = fused_chunked_vocab_loss(
        active_hidden=h1,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m1,
        markov_w2_weight=w2_1,
        labels=labels,
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        has_target=False,
        chunk_size=2,
        use_triton=False,
    )
    loss1.backward()
    assert torch.isfinite(loss1) and torch.isfinite(ce1).all()
    assert arg1.shape == (n,) and top5_1.dtype == torch.bool
    assert h1.grad is not None and m1.grad is not None and w2_1.grad is not None

    # 2) Confidence-only greedy (ce_loss_alpha=0, l1_loss_alpha=0, compute_tv=False)
    h2 = torch.randn(n, h, requires_grad=True)
    m2 = torch.randn(n, r, requires_grad=True)
    w2_2 = torch.randn(v, r, requires_grad=True)
    loss2, _, tv2, greedy2, _, _, _, _ = fused_chunked_vocab_loss(
        active_hidden=h2,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m2,
        markov_w2_weight=w2_2,
        active_target_hidden=th,
        labels=labels,
        ce_loss_alpha=0.0,
        l1_loss_alpha=0.0,
        has_target=True,
        compute_tv=False,
        compute_greedy=True,
        chunk_size=2,
        use_triton=False,
    )
    loss2.backward()
    assert loss2.item() == 0.0
    assert (tv2 == 0.0).all()
    assert ((greedy2 >= 0.0) & (greedy2 <= 1.0)).all()
    # DDP-safe zero gradients for all requiring-grad inputs.
    assert h2.grad is not None and (h2.grad == 0).all()
    assert m2.grad is not None and (m2.grad == 0).all()
    assert w2_2.grad is not None and (w2_2.grad == 0).all()

    # 3) Empty active batch (n=0)
    h0 = torch.empty(0, h, requires_grad=True)
    loss0, ce0, *_ = fused_chunked_vocab_loss(
        active_hidden=h0,
        lm_head_weight=lm_head,
        active_weights=torch.empty(0),
        labels=torch.empty(0, dtype=torch.long),
        ce_loss_alpha=1.0,
        l1_loss_alpha=0.0,
        has_target=False,
        chunk_size=4,
        use_triton=False,
    )
    loss0.backward()
    assert ce0.numel() == 0 and h0.grad is not None and h0.grad.shape == (0, h)


def test_fused_chunked_vocab_loss_disjoint_nan_rows_and_gradscaler_fp16_safety():
    torch.manual_seed(29)
    n, h, r, v = 8, 8, 4, 24
    lm_head = torch.randn(v, h) * 0.1
    th = torch.randn(n, h)
    th[2, 0] = float("nan")
    th[5, 1] = float("inf")
    h_in = torch.randn(n, h)
    h_in[1, 3] = float("nan")
    m_in = torch.randn(n, r)
    m_in[4, 2] = float("inf")
    w2 = torch.randn(v, r) * 0.1
    labels = torch.randint(0, v, (n,))
    weights = torch.rand(n) + 0.2

    h_fus = h_in.clone().requires_grad_(True)
    m_fus = m_in.clone().requires_grad_(True)
    w2_fus = w2.clone().requires_grad_(True)
    loss, ce, _, _, _, _, _, t_valid = fused_chunked_vocab_loss(
        active_hidden=h_fus,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m_fus,
        markov_w2_weight=w2_fus,
        active_target_hidden=th,
        labels=labels,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        has_target=True,
        compute_tv=True,
        compute_greedy=True,
        chunk_size=3,
        use_triton=False,
    )
    # Simulate FP16 GradScaler scale=65536 without overflow.
    (loss * 65536.0).backward()

    assert not torch.isfinite(ce[1]) and not torch.isfinite(ce[4])
    assert torch.isfinite(ce[2]) and torch.isfinite(ce[5])
    assert not t_valid[2] and not t_valid[5]
    assert h_fus.grad is not None and torch.isfinite(h_fus.grad).all()
    assert m_fus.grad is not None and torch.isfinite(m_fus.grad).all()
    assert w2_fus.grad is not None and torch.isfinite(w2_fus.grad).all()
    assert (h_fus.grad[1] == 0).all() and (h_fus.grad[4] == 0).all()
    assert (m_fus.grad[1] == 0).all() and (m_fus.grad[4] == 0).all()


@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("chunk_size", [1024, 2048])
def test_chunked_fp16_markov_reduction_does_not_overflow(weight_dtype, chunk_size):
    # The unnormalized gradient for class 0 is -76800 per 1024 rows.
    n = 2048
    w2 = torch.zeros(4, 1, dtype=weight_dtype, requires_grad=True)
    loss, *_ = fused_chunked_vocab_loss(
        active_hidden=torch.zeros(n, 1, dtype=torch.float16),
        lm_head_weight=torch.zeros(4, 1, dtype=torch.float16),
        active_weights=torch.ones(n),
        markov_in=torch.full((n, 1), 100.0, dtype=torch.float16),
        markov_w2_weight=w2,
        labels=torch.zeros(n, dtype=torch.long),
        chunk_size=chunk_size,
        use_triton=False,
    )
    loss.backward()
    expected = torch.tensor([-75.0, 25.0, 25.0, 25.0], dtype=weight_dtype)
    torch.testing.assert_close(w2.grad[:, 0], expected)


@pytest.mark.parametrize("chunk_size,vocab", [(1, 2), (2, 4097)])
@pytest.mark.parametrize("token_weight", [1.0, 100_000.0])
def test_chunked_fp16_input_gradients_stay_finite(chunk_size, vocab, token_weight):
    hidden = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float16)
    hidden.requires_grad_()
    markov_in = torch.zeros(2, 1, dtype=torch.float16, requires_grad=True)
    lm_head = torch.zeros(vocab, 2, dtype=torch.float16)
    lm_head[:, 1] = -25
    lm_head[0] = torch.tensor([50000.0, 0.0], dtype=torch.float16)
    lm_head[-1] = torch.tensor([-50000.0, 10.0], dtype=torch.float16)
    markov_w2 = lm_head[:, :1].detach().clone().requires_grad_()
    labels = torch.zeros(2, dtype=torch.long)
    loss, *_ = fused_chunked_vocab_loss(
        active_hidden=hidden,
        lm_head_weight=lm_head,
        active_weights=torch.full((2,), token_weight),
        markov_in=markov_in,
        markov_w2_weight=markov_w2,
        labels=labels,
        chunk_size=chunk_size,
        use_triton=False,
    )
    logits = F.linear(hidden, lm_head) + F.linear(markov_in, markov_w2)
    reference = F.cross_entropy(logits.float(), labels)
    inputs = (hidden, markov_in, markov_w2)
    torch.testing.assert_close(loss, reference)
    for actual, expected in zip(
        torch.autograd.grad(loss, inputs),
        torch.autograd.grad(reference, inputs),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


def test_chunked_eager_tv_subgradient_matches_legacy_at_probability_ties():
    hidden = torch.tensor([[0.0, 1.0, 0.0]], requires_grad=True)
    teacher = torch.tensor([[1.0, 0.0, 0.0]])
    loss, *_ = fused_chunked_vocab_loss(
        active_hidden=hidden,
        active_target_hidden=teacher,
        lm_head_weight=torch.eye(3),
        active_weights=torch.ones(1),
        labels=torch.zeros(1, dtype=torch.long),
        ce_loss_alpha=0.0,
        l1_loss_alpha=1.0,
        has_target=True,
        use_triton=False,
    )
    expected = (hidden.log_softmax(-1).exp() - teacher.softmax(-1)).abs().sum()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, hidden)[0], torch.autograd.grad(expected, hidden)[0]
    )


@pytest.mark.parametrize("bad_input", ["hidden", "embedding"])
def test_chunked_gated_markov_masks_invalid_rows_before_backward(bad_input):
    model = _dspark_model(fused_chunked_loss=True, markov_head_type="gated")
    head = model.draft_model.markov_head
    hidden = torch.randn(2, 8)
    if bad_input == "hidden":
        hidden[0, 0] = torch.nan
    else:
        with torch.no_grad():
            head.markov_w1.weight[1, 0] = torch.inf
    hidden.requires_grad_()
    markov_in, w2 = model._markov_inputs_for_active(
        active_hidden=hidden, active_prev_tokens=torch.tensor([1, 2])
    )
    loss, ce, *_ = fused_chunked_vocab_loss(
        active_hidden=hidden,
        lm_head_weight=torch.randn(32, 8),
        active_weights=torch.ones(2),
        markov_in=markov_in,
        markov_w2_weight=w2,
        labels=torch.tensor([3, 4]),
        use_triton=False,
    )
    loss.backward()
    assert torch.isnan(ce[0]) and torch.isfinite(ce[1])
    torch.testing.assert_close(loss, ce[1])
    assert (hidden.grad[0] == 0).all() and (head.markov_w1.weight.grad[1] == 0).all()
    for name, param in head.named_parameters():
        assert torch.isfinite(param.grad).all(), name


@pytest.mark.parametrize(
    "name,invalid",
    [
        ("active_target_hidden", torch.ones(1, 3)),
        ("active_target_hidden", torch.ones(2, 4)),
        ("active_target_hidden", torch.empty(2, 3, device="meta")),
        ("finite_target_hidden", torch.ones(1, dtype=torch.bool)),
        ("finite_target_hidden", torch.ones(2)),
        ("active_weights", torch.ones(2, 1)),
        ("markov_in", torch.ones(1, 2)),
        ("markov_w2_weight", torch.ones(4, 2)),
        ("lm_head_weight", torch.ones(5, 4)),
    ],
)
def test_chunked_rejects_misaligned_inputs(name, invalid):
    inputs = {
        "active_hidden": torch.ones(2, 3),
        "active_target_hidden": torch.ones(2, 3),
        "lm_head_weight": torch.ones(5, 3),
        "active_weights": torch.ones(2),
        "markov_in": torch.ones(2, 2),
        "markov_w2_weight": torch.ones(5, 2),
        "has_target": True,
        "teacher_ce": True,
        "l1_loss_alpha": 0.9,
        "use_triton": False,
    }
    inputs[name] = invalid
    with pytest.raises(ValueError, match=name):
        fused_chunked_vocab_loss(**inputs)


def test_fused_chunked_vocab_loss_bf16_skips_overflow_sync_and_fp16_enables_it(
    monkeypatch,
):
    recorded: list[bool] = []
    orig_apply = ops._ChunkedFusedVocabLoss.apply

    def spy_apply(*args):
        recorded.append(bool(args[-2]))
        return orig_apply(*args)

    monkeypatch.setattr(ops._ChunkedFusedVocabLoss, "apply", staticmethod(spy_apply))

    for dtype, expected in ((torch.bfloat16, False), (torch.float16, True)):
        recorded.clear()
        h = torch.randn(4, 8, dtype=dtype, requires_grad=True)
        lm = torch.randn(16, 8, dtype=dtype)
        th = torch.randn(4, 8, dtype=dtype)
        labels = torch.randint(0, 16, (4,))
        weights = torch.ones(4)
        loss, *_ = fused_chunked_vocab_loss(
            active_hidden=h,
            lm_head_weight=lm,
            active_weights=weights,
            active_target_hidden=th,
            labels=labels,
            ce_loss_alpha=0.1,
            l1_loss_alpha=0.9,
            has_target=True,
            compute_tv=True,
            validate_labels=False,
            chunk_size=2,
            use_triton=False,
        )
        loss.backward()
        assert recorded == [expected]


@pytest.mark.parametrize("ce_target_source", ["labels", "target_argmax"])
@pytest.mark.parametrize("markov_head_type", ["vanilla", "gated"])
@pytest.mark.parametrize("confidence_target_mode", ["greedy", "probabilistic"])
def test_dspark_training_model_chunked_matches_legacy_end_to_end(
    ce_target_source: str, markov_head_type: str, confidence_target_mode: str
):
    torch.manual_seed(41)
    base_model = _dspark_model(
        markov_head_type=markov_head_type,
        confidence_head_alpha=0.25,
        confidence_target_mode=confidence_target_mode,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        ce_target_source=ce_target_source,
        fused_chunked_loss=False,
    )
    chunked_model = _dspark_model(
        markov_head_type=markov_head_type,
        confidence_head_alpha=0.25,
        confidence_target_mode=confidence_target_mode,
        ce_loss_alpha=0.1,
        l1_loss_alpha=0.9,
        ce_target_source=ce_target_source,
        fused_chunked_loss=True,
        fused_chunk_size=3,
    )
    chunked_model.load_state_dict(base_model.state_dict())

    ids = torch.randint(0, 30, (2, 8))
    mask = torch.ones(2, 8)
    h1, h2 = torch.randn(2, 8, 8), torch.randn(2, 8, 8)
    target_h = torch.randn(2, 8, 8)
    lm_head = torch.randn(32, 8) * 0.2

    torch.manual_seed(99)
    base_out = base_model(
        ids, [h1, h2], mask, lm_head, target_last_hidden_states=target_h
    )
    base_out[0].backward()

    torch.manual_seed(99)
    chunked_out = chunked_model(
        ids,
        [h1, h2],
        mask,
        lm_head,
        target_last_hidden_states=target_h,
        validated_label_vocab_size=32,
    )
    chunked_out[0].backward()

    torch.testing.assert_close(chunked_out[0], base_out[0], atol=1e-4, rtol=1e-4)
    for key in (
        "ce_loss_sum",
        "l1_loss_sum",
        "confidence_loss_sum",
        "confidence_accept_rate_sum",
        "confidence_pred_mean_sum",
        "top1_correct_count",
        "top5_correct_count",
        "accepted_length_sum",
        "sanitized_rows",
    ):
        torch.testing.assert_close(
            chunked_out[5][key], base_out[5][key], atol=1e-4, rtol=1e-4
        )
    for (name, p_base), (_, p_chunk) in zip(
        base_model.named_parameters(), chunked_model.named_parameters(), strict=True
    ):
        if p_base.grad is None:
            assert p_chunk.grad is None, name
        else:
            assert p_chunk.grad is not None, name
            torch.testing.assert_close(
                p_chunk.grad, p_base.grad, atol=2e-4, rtol=2e-4, msg=name
            )


def test_chunked_reference_confidence_scale_matches_legacy_loss_and_gradients():
    torch.manual_seed(42)
    options = {"ce_target_source": "target_argmax", "confidence_head_alpha": 0.25}
    legacy = _dspark_model(**options)
    chunked = _dspark_model(**options, fused_chunked_loss=True, l1_chunk_size=128)
    chunked.load_state_dict(legacy.state_dict())
    trainer = _reference_trainer(chunked)
    assert _validate_reference_part_loss_recipe(trainer) is chunked
    args = (
        torch.randint(0, 30, (2, 8)),
        [torch.randn(2, 8, 8), torch.randn(2, 8, 8)],
        torch.ones(2, 8),
        torch.randn(32, 8),
        torch.randn(2, 8, 8),
    )
    with torch.no_grad():
        chunked(*args)
    scale = torch.tensor(0.37)
    torch.manual_seed(99)
    expected = legacy(*args, preselected_confidence_scale=scale)[0]
    torch.manual_seed(99)
    actual = chunked(*args, preselected_confidence_scale=scale)[0]
    torch.testing.assert_close(actual, expected)
    expected.backward()
    actual.backward()
    for ref, param in zip(legacy.parameters(), chunked.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref.grad, atol=2e-4, rtol=2e-4)


def test_dspark_chunked_eligibility_guards_and_recipe_validation():
    lm_head = torch.randn(32, 8)
    model = _dspark_model(fused_chunked_loss="true", ce_target_source="target_argmax")
    assert model._can_use_fused_chunked_loss(
        lm_head_weight=lm_head, use_fused_loss=False
    )

    # auto requires Triton availability
    auto_model = _dspark_model(fused_chunked_loss="auto")
    assert not auto_model._can_use_fused_chunked_loss(
        lm_head_weight=lm_head, use_fused_loss=False
    )
    assert auto_model._can_use_fused_chunked_loss(
        lm_head_weight=lm_head, use_fused_loss=True
    )

    # Rejected modes
    assert not _dspark_model(
        fused_chunked_loss=True, loss_mode="restricted_ce"
    )._can_use_fused_chunked_loss(lm_head_weight=lm_head, use_fused_loss=True)
    assert not _dspark_model(
        fused_chunked_loss=True, per_position_loss_weight="dpace"
    )._can_use_fused_chunked_loss(lm_head_weight=lm_head, use_fused_loss=True)
    assert not _dspark_model(
        fused_chunked_loss=True, lk_loss_alpha=0.1
    )._can_use_fused_chunked_loss(lm_head_weight=lm_head, use_fused_loss=True)
    assert not model._can_use_fused_chunked_loss(
        lm_head_weight=lm_head, use_fused_loss=True, has_preselected_scales=True
    )
    trainable_head = lm_head.clone().requires_grad_(True)
    assert not model._can_use_fused_chunked_loss(
        lm_head_weight=trainable_head, use_fused_loss=True
    )
    with pytest.raises(ValueError, match="dspark_fused_chunked_loss"):
        _dspark_model(fused_chunked_loss="invalid")

    # Reference part loss recipe accepts target_argmax + l1_chunk_size > 0 under chunked mode
    trainer = _reference_trainer(
        _dspark_model(
            fused_chunked_loss=True,
            ce_target_source="target_argmax",
            l1_chunk_size=128,
        ),
    )
    assert _validate_reference_part_loss_recipe(trainer) is trainer.model


@pytest.mark.parametrize("mode,joint", [("auto", False), (False, True)])
def test_reference_parts_reject_unavailable_fused_target_argmax(mode, joint):
    model = _dspark_model(
        fused_chunked_loss=mode, ce_target_source="target_argmax", l1_chunk_size=2
    )
    model.fused_joint_ce_tv = joint
    trainer = _reference_trainer(model)
    with pytest.raises(ValueError, match="target_argmax"):
        _validate_reference_part_loss_recipe(trainer)


@pytest.mark.parametrize("mode,joint", [("auto", False), (False, True)])
def test_reference_parts_accept_available_fused_target_argmax(monkeypatch, mode, joint):
    model = _dspark_model(
        fused_chunked_loss=mode, ce_target_source="target_argmax", l1_chunk_size=2
    )
    model.fused_joint_ce_tv = joint
    model.distribution_loss_impl = "auto"
    monkeypatch.setattr(
        dspark_backend,
        "fused_loss_capability",
        lambda device: ops.FusedLossCapability(True, "cuda"),
    )
    trainer = _reference_trainer(model)
    assert _validate_reference_part_loss_recipe(trainer) is model


def test_dspark_chunked_passes_prevalidated_labels_flag(monkeypatch):
    model = _dspark_model(fused_chunked_loss=True, ce_target_source="labels")
    captured: list[bool] = []
    orig_fn = dspark_backend.fused_chunked_vocab_loss

    def spy_chunked(**kwargs):
        captured.append(bool(kwargs["validate_labels"]))
        return orig_fn(**kwargs)

    monkeypatch.setattr(dspark_backend, "fused_chunked_vocab_loss", spy_chunked)
    ids = torch.randint(0, 30, (2, 7))
    mask = torch.ones(2, 7)
    h1, h2 = torch.randn(2, 7, 8), torch.randn(2, 7, 8)
    th = torch.randn(2, 7, 8)
    lm_head = torch.randn(32, 8)

    model(ids, [h1, h2], mask, lm_head, target_last_hidden_states=th)
    model(
        ids,
        [h1, h2],
        mask,
        lm_head,
        target_last_hidden_states=th,
        validated_label_vocab_size=32,
    )
    model(
        ids,
        [h1, h2],
        mask,
        lm_head,
        target_last_hidden_states=th,
        validated_label_vocab_size=33,
    )
    assert captured == [True, False, True]


def test_dsv4_dspark_inherits_and_overrides_fused_chunked_config():
    from verl_speco.backends.dsv4_dspark_trainer_backend import DSV4DSparkTrainerBackend

    def resolve(training_cfg):
        return (
            training_cfg.get("dspark_fused_chunked_loss", False)
            if training_cfg.get("dsv4_dspark_fused_chunked_loss") is None
            else training_cfg.get("dsv4_dspark_fused_chunked_loss"),
            int(
                (
                    training_cfg.get("dspark_fused_chunk_size", 1024)
                    if training_cfg.get("dsv4_dspark_fused_chunk_size") is None
                    else training_cfg.get("dsv4_dspark_fused_chunk_size")
                )
                or 0
            ),
        )

    assert DSV4DSparkTrainerBackend is not None
    assert resolve(
        {
            "dspark_fused_chunked_loss": True,
            "dspark_fused_chunk_size": 512,
            "dsv4_dspark_fused_chunked_loss": None,
            "dsv4_dspark_fused_chunk_size": None,
        }
    ) == (True, 512)
    assert resolve(
        {
            "dspark_fused_chunked_loss": False,
            "dspark_fused_chunk_size": 1024,
            "dsv4_dspark_fused_chunked_loss": "auto",
            "dsv4_dspark_fused_chunk_size": 256,
        }
    ) == ("auto", 256)


@pytest.mark.parametrize("teacher_ce", [False, True])
@pytest.mark.parametrize("needs_grad", [True, False])
def test_dual_stream_pipeline_matches_single_stream_and_enforces_overlap_events(
    monkeypatch, teacher_ce: bool, needs_grad: bool
):
    """2-stream pipeline overlaps F_{k+1} with L_k and preserves exact event DAG."""
    from contextlib import contextmanager

    torch.manual_seed(107)
    n, h, r, v, chunk_size = 10, 8, 4, 28, 3  # 4 chunks: (3, 3, 3, 1)
    lm_head = torch.randn(v, h) * 0.2
    th = torch.randn(n, h)
    h_base = torch.randn(n, h)
    m_base = torch.randn(n, r) * 0.1
    w2_base = torch.randn(v, r) * 0.1
    labels = torch.randint(0, v, (n,))
    weights = torch.rand(n) + 0.1

    # Single-stream reference.
    h_ref = h_base.clone().requires_grad_(needs_grad)
    m_ref = m_base.clone().requires_grad_(needs_grad)
    w2_ref = w2_base.clone().requires_grad_(needs_grad)
    ref_out = fused_chunked_vocab_loss(
        active_hidden=h_ref,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m_ref,
        markov_w2_weight=w2_ref,
        active_target_hidden=th,
        labels=None if teacher_ce else labels,
        ce_loss_alpha=0.1 if needs_grad else 0.0,
        l1_loss_alpha=0.9 if needs_grad else 0.0,
        has_target=True,
        teacher_ce=teacher_ce,
        compute_tv=True,
        compute_greedy=True,
        chunk_size=chunk_size,
        use_triton=False,
        overlap_streams=False,
    )
    if needs_grad:
        ref_out[0].backward()

    # Mock 2-stream runtime tracing every record_event / wait_event / stream switch.
    trace: list[tuple[str, str, int]] = []
    event_counter = 0

    class _MockStream:
        def __init__(self, name: str):
            self.name = name

        def record_event(self) -> tuple[str, int]:
            nonlocal event_counter
            event_counter += 1
            ev = (self.name, event_counter)
            trace.append((self.name, "record", event_counter))
            return ev

        def wait_event(self, ev: tuple[str, int]) -> None:
            trace.append((self.name, f"wait:{ev[0]}", ev[1]))

    cur_stream = _MockStream("cube")
    loss_stream = _MockStream("vector")

    @contextmanager
    def _mock_stream_ctx(stream: _MockStream):
        trace.append((stream.name, "enter", 0))
        try:
            yield
        finally:
            trace.append((stream.name, "exit", 0))

    orig_linear = ops.F.linear
    fwd_linear_idx = 0

    def _traced_linear(*args, **kwargs):
        nonlocal fwd_linear_idx
        trace.append(("cube", "fwd_linear", fwd_linear_idx))
        fwd_linear_idx += 1
        return orig_linear(*args, **kwargs)

    monkeypatch.setattr(ops.F, "linear", _traced_linear)
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda tensor, stream: trace.append((stream.name, "record_gradient", 0)),
    )
    monkeypatch.setattr(
        ops,
        "_resolve_pipeline_streams",
        lambda device, overlap: (
            (_mock_stream_ctx, cur_stream, loss_stream) if overlap else None
        ),
    )

    h_pipe = h_base.clone().requires_grad_(needs_grad)
    m_pipe = m_base.clone().requires_grad_(needs_grad)
    w2_pipe = w2_base.clone().requires_grad_(needs_grad)
    pipe_out = fused_chunked_vocab_loss(
        active_hidden=h_pipe,
        lm_head_weight=lm_head,
        active_weights=weights,
        markov_in=m_pipe,
        markov_w2_weight=w2_pipe,
        active_target_hidden=th,
        labels=None if teacher_ce else labels,
        ce_loss_alpha=0.1 if needs_grad else 0.0,
        l1_loss_alpha=0.9 if needs_grad else 0.0,
        has_target=True,
        teacher_ce=teacher_ce,
        compute_tv=True,
        compute_greedy=True,
        chunk_size=chunk_size,
        use_triton=False,
        overlap_streams=True,
    )
    if needs_grad:
        pipe_out[0].backward()

    # Exact parity on all outputs and gradients.
    for idx in range(len(ref_out)):
        torch.testing.assert_close(pipe_out[idx], ref_out[idx])
    if needs_grad:
        torch.testing.assert_close(h_pipe.grad, h_ref.grad)
        torch.testing.assert_close(m_pipe.grad, m_ref.grad)
        torch.testing.assert_close(w2_pipe.grad, w2_ref.grad)

    # Verify exact double-buffered 2-stream event protocol:
    # 1 setup event + 4 chunk forward events on cube, 4 chunk loss events on vector.
    cube_records = [eid for s, act, eid in trace if s == "cube" and act == "record"]
    vec_records = [eid for s, act, eid in trace if s == "vector" and act == "record"]
    vec_waits = [eid for s, act, eid in trace if s == "vector" and act == "wait:cube"]
    cube_waits = [eid for s, act, eid in trace if s == "cube" and act == "wait:vector"]
    assert len(cube_records) == 5  # setup + 4 chunks
    assert len(vec_records) == 4
    assert vec_waits == cube_records  # vector waits on setup + every chunk fwd
    assert cube_waits == vec_records  # cube waits on every chunk loss before bwd/free
    for index, loss_event in enumerate(vec_records):
        wait = trace.index(("cube", "wait:vector", loss_event))
        next_chunk = (
            trace.index(("cube", "record", cube_records[index + 2]))
            if index + 2 < len(cube_records)
            else len(trace)
        )
        assert trace[wait:next_chunk].count(("cube", "record_gradient", 0)) == int(
            needs_grad
        )

    # Confirm chunk 1 forward GEMM is enqueued on cube AFTER chunk 0 loss starts
    # on vector and BEFORE cube waits on chunk 0 loss (F_{k+1} || L_k overlap),
    # while chunk 1 loss waits until after chunk 0 backward finishes (no B_k || L_{k+1}).
    l0_exit_pos = trace.index(("vector", "exit", 0))
    fwd_c1_gemm_pos = trace.index(("cube", "fwd_linear", 1))
    wait_l0_pos = trace.index(("cube", "wait:vector", vec_records[0]))
    l1_wait_pos = trace.index(("vector", "wait:cube", cube_records[2]))
    assert l0_exit_pos < fwd_c1_gemm_pos < wait_l0_pos < l1_wait_pos

