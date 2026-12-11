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

"""Check physical batches against individual rows of different lengths."""

import torch

from verl_speco.backends.dspine_objective import (
    backbone_ce_statistics,
    dspine_loss,
    prepare_blocks,
)


def test_alignment_uses_detached_window_ce_for_easy_and_hard_rows():
    hidden = torch.tensor([[3.0, -3.0], [-3.0, 3.0]], requires_grad=True)
    targets = torch.zeros(2, dtype=torch.long)
    head = torch.eye(2)
    codes = head[targets]
    # Both features give nonzero, different alignment gradients.
    features = torch.tensor([[[1.0, 0.5], [-1.0, 0.5]]], requires_grad=True)
    slots = torch.ones_like(targets)
    mask = slots.bool()
    window = sum(
        backbone_ce_statistics(hidden[s], targets[s], slots[s], mask[s], head, 2.0, 1)
        for s in (slice(0, 1), slice(1, 2))
    )

    # Also exercise the single-forward path used when GAS=1.
    def alignment(s, stats=None, reducer=None):
        args = (
            hidden[s],
            hidden[s],
            features[:, s],
            codes[s],
            hidden[s],
            targets[s],
            slots[s],
            mask[s],
            head,
        )
        kwargs = dict(
            block_size=2,
            top_k=2,
            chunk_size=1,
            gamma=2.0,
            refinement_weight=0.0,
            window_ce_stats=stats,
            reduce_statistics=reducer,
        )
        return (
            dspine_loss(*args, alignment_beta=1.0, **kwargs)[0]
            - dspine_loss(*args, alignment_beta=0.0, **kwargs)[0]
        )

    ce = torch.nn.functional.cross_entropy(hidden.detach(), targets)
    distance = 1 - torch.nn.functional.cosine_similarity(features, codes[None], dim=-1)
    expected = 0.5 * ce * distance.sum()
    for pooled in (
        alignment(slice(None)),
        alignment(slice(0, 1), window)
        + alignment(slice(1, 2), reducer=lambda pair: (window, 2)),
    ):
        torch.testing.assert_close(pooled, expected)
        grad, hidden_grad = torch.autograd.grad(
            pooled, (features, hidden), retain_graph=True
        )
        torch.testing.assert_close(
            grad, torch.autograd.grad(expected, features, retain_graph=True)[0]
        )
        assert not hidden_grad.any()


def test_ragged_anchor_sampling_matches_unpadded_with_full_coverage():
    ids = torch.tensor([[1, 2, 3, 4, 5, 6], [8, 7, 6, 0, 0, 0]])
    attention = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    label_mask = attention.clone()
    label_mask[:, 0] = 0
    batch = prepare_blocks(ids, label_mask, attention, 8, 4, 12)
    for i, length in enumerate([6, 3]):
        row = (slice(i, i + 1), slice(None, length))
        single = prepare_blocks(ids[row], label_mask[row], attention[row], 8, 4, 12)
        keep = batch.keep[i]
        torch.testing.assert_close(batch.anchors[i, keep], single.anchors[0])
        torch.testing.assert_close(batch.scored[i, keep], single.scored[0])
        assert not batch.scored[i, ~keep].any()
        selected = batch.scored[i]
        torch.testing.assert_close(
            batch.target_ids[i, selected], single.target_ids[single.scored]
        )
