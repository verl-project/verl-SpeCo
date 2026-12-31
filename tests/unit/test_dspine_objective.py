# Copyright 2026 The verl-SpeCo contributors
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
"""Regressions for unshifted training blocks, causal visibility and the DSpine objective."""

import math

import pytest
import torch
from torch.nn import functional as F

from verl_speco.backends.dspine_objective import (
    causal_block_visibility,
    dspine_loss,
    prepare_blocks,
    replacement_probability,
)


def test_anchors_gaps_and_trailing_teacher_row():
    ids = torch.arange(7)[None, :].expand(2, -1)
    mask = torch.tensor([[0, 1, 1, 0, 1, 1, 1], [1, 0, 1, 0, 1, 0, 1]])
    blocks = prepare_blocks(ids, mask, torch.ones(2, 6), 4, 4, mask_token_id=8)
    assert blocks.anchors[0].tolist() == [1, 4, 5]
    assert blocks.noisy_ids[0].tolist() == [[1, 8, 8, 8], [4, 8, 8, 8], [5, 8, 8, 8]]
    assert blocks.scored[0].int().tolist() == [[0, 1, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]]
    assert not blocks.scored[1].any()
    assert blocks.target_ids[0, 2, 1] == 6
    assert blocks.predecessors[0, 2, 1] == 5

    no_pair = prepare_blocks(ids[:, :1], mask[:, :1], torch.ones(2, 1), 1, 4, 8)
    assert not no_pair.keep.any()
    ignored = prepare_blocks(
        torch.tensor([[1, 2, -100]]),
        torch.tensor([[1, 1, 0]]),
        torch.ones(1, 3),
        1,
        4,
        8,
    )
    assert ignored.target_ids.tolist() == [[[1, 2, 8, 8]]]
    assert ignored.scored.sum() == 1


def test_attention_never_leaks_future_or_other_blocks():
    visible = causal_block_visibility(
        torch.tensor([[2, 4, 0]]),
        torch.tensor([[True, True, False]]),
        torch.tensor([[False, True, True, True, True]]),
        3,
    )
    queries = torch.arange(9)[:, None]
    keys = torch.arange(14)[None, :]
    mask = visible(0, None, queries, keys)
    for q in range(9):
        if q < 6:
            anchor = (2, 4)[q // 3]
            expected = list(range(1, anchor)) + list(range(5 + (q // 3) * 3, 5 + q + 1))
        else:
            expected = [5 + q]
        assert mask[q].nonzero().flatten().tolist() == expected


@pytest.mark.parametrize("width", [2, 8192])
def test_sliding_visibility_follows_each_query(width):
    anchor, size = 8200, 16
    context = torch.ones(1, anchor, dtype=torch.bool)
    context[0, 8198] = False
    visible = causal_block_visibility(
        torch.tensor([[anchor, 0]]), torch.tensor([[True, False]]), context, size,
        sliding_window=width,
    )
    queries = torch.arange(2 * size)[:, None]
    keys = torch.arange(anchor + 2 * size)[None, :]
    mask = visible(0, None, queries, keys)
    for index, row in enumerate(mask):
        position = anchor + index
        if index < size:
            expected = torch.arange(position - width + 1, position + 1)
            expected = expected[expected != 8198]
        else:
            expected = torch.tensor([position])  # inactive block sees only itself
        assert torch.equal(row.nonzero().flatten(), expected)


def test_teacher_replacement_clock():
    schedule = {"peak_probability": 0.5, "hold_fraction": 1 / 6, "zero_fraction": 1 / 3}
    assert [
        replacement_probability(s, 24, schedule) for s in (0, 4, 6, 8, 23)
    ] == pytest.approx([0.5, 0.5, 0.25, 0, 0])


def test_loss_matches_component_means_and_preserves_gradients():
    # Row 1 is outside the top-2; row 2's teacher puts negligible mass there.
    hidden = torch.tensor(
        [[2.0, 0.0, 1.0], [1.0, 4.0, 2.0], [1.0, 0.0, 3.0]], requires_grad=True
    )
    teacher = torch.tensor(
        [[0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [-8.0, 15.0, -6.0]], requires_grad=True
    )
    refined = torch.tensor(
        [[0.0, 0.0, 3.0], [1.0, 3.0, 2.0], [1.0, 2.0, 0.0]], requires_grad=True
    )
    targets = torch.tensor([0, 0, 2])
    slots = torch.tensor([1, 2, 3])
    codes = torch.eye(3)[targets].requires_grad_()
    features = torch.tensor(
        [
            [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]],
            [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ],
        requires_grad=True,
    )
    head = torch.eye(3).requires_grad_()
    settings = {
        "block_size": 4,
        "top_k": 2,
        "chunk_size": 1,
        "gamma": 2.0,
        "alignment_beta": 0.25,
        "refinement_weight": 1.0,
    }
    total, stats = dspine_loss(
        hidden,
        refined,
        features,
        codes,
        teacher,
        targets,
        slots,
        torch.ones(3).bool(),
        head,
        **settings,
    )
    with torch.no_grad():
        w = torch.tensor([1, math.exp(-0.5), math.exp(-1)])
        ce = -hidden.log_softmax(-1)[range(3), targets]
        l1 = (hidden.softmax(-1) - teacher.softmax(-1)).abs().sum(-1)
        align = (1 - F.cosine_similarity(features, codes[None, ...], dim=-1)).mean(
            dim=0
        )
        candidate_indices = [[0, 2], [1, 2], [2, 0]]
        row_ref_l1, row_ref_ce = [], []
        for i, idx in enumerate(candidate_indices):
            s, t = refined[i, idx], teacher[i, idx]
            row_ref_l1.append((s.softmax(-1) - t.softmax(-1)).abs().sum())
            row_ref_ce.append(-s.log_softmax(-1)[0])
        pair_ce = (row_ref_ce[0] * w[0] + row_ref_ce[2] * w[2]) / (w[0] + w[2])
        pair_l1 = (row_ref_l1[0] * w[0] + row_ref_l1[1] * w[1]) / (w[0] + w[1])
        expected = ((0.1 * ce + 0.9 * l1) * w).sum() + 3 * (
            0.1 * pair_ce + 0.9 * pair_l1
        )
        expected += 0.5 * 0.25 * ((ce * w).sum() / w.sum()) * (align * w).sum()
    torch.testing.assert_close(total.detach(), expected)
    assert stats["count_per_position"].tolist() == [0, 1, 1, 1]
    assert stats["candidate_coverage_count"] == 2
    total.backward()
    for param in (hidden, refined, features):
        assert param.grad.isfinite().all() and param.grad.abs().sum() > 0
    for param in (head, teacher, codes):
        assert param.grad is None

    empty, _ = dspine_loss(
        hidden,
        refined,
        features,
        codes,
        teacher,
        targets,
        slots,
        torch.zeros(3).bool(),
        head,
        **settings,
    )
    assert empty == 0
    assert all(
        torch.isfinite(g).all() and not g.any()
        for g in torch.autograd.grad(empty, (hidden, refined, features))
    )
