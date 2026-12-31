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

from verl_speco.backends.eagle3_trainer_backend import Eagle3TrainerBackend
from verl_speco.models.target.target_head import TargetHead


def test_target_head_restricts_rows_in_draft_vocab_order():
    torch.manual_seed(17)
    full_head = TargetHead(torch.randn(13, 5))
    hidden = torch.randn(2, 5)
    t2d = torch.zeros(13, dtype=torch.bool)
    t2d[[9, 2, 12, 1]] = True
    expected = full_head(hidden)[..., t2d]

    full_head.restrict_vocab(t2d)

    assert full_head.fc.weight.shape == (4, 5)
    assert full_head.fc.weight.requires_grad is False
    torch.testing.assert_close(full_head(hidden), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "t2d", [torch.zeros(13, dtype=torch.bool), torch.ones(4, dtype=torch.bool)]
)
def test_target_head_rejects_invalid_vocab_mask(t2d):
    head = TargetHead(torch.randn(13, 5))
    with pytest.raises(ValueError):
        head.restrict_vocab(t2d)
    assert head.fc.weight.shape == (13, 5)


def test_target_probability_compact_scores_match_full_vocab_gather(monkeypatch):
    torch.manual_seed(23)
    backend = Eagle3TrainerBackend(config=None, target_model_config=None)
    target_scores = torch.randn(2, 3, 11)
    target_scores[0, 1, 4] = float("nan")
    target_scores[1, 0] = float("-inf")
    t2d = torch.tensor(
        [False, True, False, True, True, False, True, False, True, False, True]
    )
    loss_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    full_target = target_scores[..., t2d]

    backend._draft_vocab_size = int(t2d.sum())
    full_probs, full_mask = backend._compute_target_p(target_scores, t2d, loss_mask)

    def unexpected_item(self):
        pytest.fail("Cached draft vocabulary size should avoid Tensor.item()")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "item", unexpected_item)
        compact_probs, compact_mask = backend._compute_target_p(
            full_target, t2d, loss_mask
        )

    torch.testing.assert_close(compact_probs, full_probs, rtol=0, atol=0)
    torch.testing.assert_close(compact_mask, full_mask, rtol=0, atol=0)


def test_inplace_target_probability_path_matches_copy_path():
    torch.manual_seed(31)
    backend = Eagle3TrainerBackend(config=None, target_model_config=None)
    source = torch.randn(2, 4, 7, dtype=torch.float32)
    source[0, 1, 2] = float("nan")
    source[1, 0] = float("-inf")
    scores_for_copy = source.clone()
    scores_for_inplace = source.clone()
    t2d = torch.ones(7, dtype=torch.bool)
    loss_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0]])
    backend._draft_vocab_is_identity = True

    expected_probs, expected_mask = backend._compute_target_p(
        scores_for_copy, t2d, loss_mask
    )
    actual_probs, actual_mask = backend._compute_target_p(
        scores_for_inplace, t2d, loss_mask, allow_inplace=True
    )

    torch.testing.assert_close(actual_probs, expected_probs, rtol=0, atol=0)
    torch.testing.assert_close(actual_mask, expected_mask, rtol=0, atol=0)
    torch.testing.assert_close(scores_for_copy, source, rtol=0, atol=0, equal_nan=True)
