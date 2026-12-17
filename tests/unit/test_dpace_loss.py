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

import pytest
import torch

from verl_speco.backends.dpace_loss import dpace_position_weights


def test_dpace_weights_match_smoothed_prefix_suffix_formula():
    confidence = torch.tensor([[[0.0, 0.8, 0.5, 0.25]]], dtype=torch.float32)
    per_token_ce = -confidence.clamp_min(1e-12).log()
    loss_mask = torch.tensor([[[0.0, 1.0, 1.0, 1.0]]], dtype=torch.float32)

    weights = dpace_position_weights(per_token_ce, loss_mask, dpace_alpha=0.5)

    # Anchor position is neutral. Smoothed prediction confidences are
    # [0.9, 0.75, 0.625], with prefixes [0.9, 0.675, 0.421875].
    expected = torch.tensor(
        [[[0.0, 0.9 + 0.675 + 0.421875, 0.675 + 0.421875, 0.421875]]]
    )
    torch.testing.assert_close(weights, expected)
    assert weights.requires_grad is False


def test_dpace_masked_suffix_does_not_reduce_valid_prefix():
    per_token_ce = torch.tensor([[[0.0, 0.2, 99.0, 99.0]]])
    loss_mask = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])

    weights = dpace_position_weights(per_token_ce, loss_mask, dpace_alpha=0.5)

    expected = 0.5 * torch.exp(torch.tensor(-0.2)) + 0.5
    torch.testing.assert_close(weights[0, 0, 1], expected)
    assert weights[0, 0, 0].item() == 0.0
    assert weights[0, 0, 2:].count_nonzero().item() == 0


@pytest.mark.parametrize("alpha", (-0.1, 1.1))
def test_dpace_rejects_invalid_smoothing(alpha: float):
    with pytest.raises(ValueError, match="dpace_alpha"):
        dpace_position_weights(
            torch.zeros(1, 1, 2), torch.ones(1, 1, 2), dpace_alpha=alpha
        )


def test_dpace_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="identical shapes"):
        dpace_position_weights(torch.zeros(1, 2), torch.ones(1, 3))


def test_dpace_normalizes_by_valid_anchor_count_per_sequence():
    """Two sequences with different anchor counts contribute equal total weight."""
    per_token_ce = torch.zeros(2, 2, 4)
    loss_mask = torch.tensor(
        [
            [[0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]],  # A_0 = 2
            [[0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]],  # A_1 = 1
        ]
    )

    weights = dpace_position_weights(per_token_ce, loss_mask, dpace_alpha=0.5)

    # Smoothed confidence is 1.0 at every valid position, so an unnormalized
    # block has weights [0, 3, 2, 1] (the anchor column stays masked). Sequence
    # 0 has two valid anchors and must halve each block; sequence 1 has one and
    # must keep it.
    expected_seq0 = torch.tensor([0.0, 1.5, 1.0, 0.5, 0.0, 1.5, 1.0, 0.5])
    expected_seq1 = torch.tensor([0.0, 3.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    expected = torch.stack(
        [
            expected_seq0.reshape(2, 4),
            expected_seq1.reshape(2, 4),
        ]
    )
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(weights[0].sum(), weights[1].sum(), rtol=0, atol=0)


def test_dpace_packed_row_counts_anchors_per_document():
    """A packed row must normalize each document, not the physical row."""
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel

    # One physical row holds doc 0 (1 anchor) and doc 1 (3 anchors).
    document_ids = torch.tensor([[0] * 6 + [1] * 6])
    anchor_positions = torch.tensor([[0, 6, 8, 10]])
    loss_mask = torch.tensor(
        [[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]]
    )

    counts = DFlashTrainingModel._dpace_document_anchor_counts(
        anchor_positions, loss_mask.gt(0).any(dim=-1), document_ids
    )

    assert counts.tolist() == [[1.0, 3.0, 3.0, 3.0]]
    weights = dpace_position_weights(
        torch.zeros_like(loss_mask),
        loss_mask,
        dpace_alpha=0.5,
        sequence_anchor_count=counts,
    )
    # Each block has one supervised position, so both documents must end up
    # with the same total weight even though their anchor counts differ.
    torch.testing.assert_close(weights[0, :1].sum(), weights[0, 1:].sum())

    # Unpacking the same anchors into two rows must produce the same weights.
    unpacked_mask = torch.tensor(
        [
            [[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        ]
    )
    unpacked = dpace_position_weights(
        torch.zeros_like(unpacked_mask), unpacked_mask, dpace_alpha=0.5
    )
    torch.testing.assert_close(weights[0, :1], unpacked[0, :1])
    torch.testing.assert_close(weights[0, 1:], unpacked[1])


def test_dpace_explicit_anchor_count_lets_split_parts_reuse_sequence_scale():
    """Owned reference parts carry one anchor but must apply the full A_b."""
    per_token_ce = torch.zeros(1, 1, 4)
    loss_mask = torch.tensor([[[0.0, 1.0, 1.0, 1.0]]])

    auto = dpace_position_weights(per_token_ce, loss_mask, dpace_alpha=0.5)
    explicit = dpace_position_weights(
        per_token_ce,
        loss_mask,
        dpace_alpha=0.5,
        sequence_anchor_count=torch.tensor(2.0),
    )

    torch.testing.assert_close(explicit, auto * 0.5)


def test_dpace_all_padding_sequence_keeps_zero_weight():
    per_token_ce = torch.zeros(2, 2, 4)
    loss_mask = torch.tensor(
        [
            [[0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
        ]
    )

    weights = dpace_position_weights(per_token_ce, loss_mask, dpace_alpha=0.5)

    assert weights[1].count_nonzero().item() == 0
    assert weights[0].count_nonzero().item() > 0
