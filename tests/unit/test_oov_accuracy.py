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

torch = pytest.importorskip("torch")

from verl_speco.backends.eagle3_trainer_backend import (  # noqa: E402
    _draft_vocab_accuracy_counts,
)


def test_draft_vocab_accuracy_rejects_out_of_vocab_labels() -> None:
    # draft ids 0/1 map to target ids 0/2; target id 3 is outside the draft vocab.
    logits = torch.tensor(
        [
            [10.0, 0.0],  # draft id 0 -> target 0
            [0.0, 10.0],  # draft id 1 -> target 2
            [0.0, 10.0],  # draft id 1 -> target 2
        ]
    )
    labels = torch.tensor([0, 2, 3])
    t2d = torch.tensor([True, False, True, False])
    d2t = torch.tensor([0, 1])
    position_mask = torch.ones(3, dtype=torch.bool)

    top1, topk = _draft_vocab_accuracy_counts(
        logits, labels, t2d, d2t, position_mask, topk=2
    )

    # Row 0 hits; row 1 hits; row 2 predicts target 2 but the label is OOV (3).
    assert float(top1) == 2.0
    assert float(topk) == 2.0


def test_draft_vocab_accuracy_ignores_masked_positions() -> None:
    logits = torch.tensor([[10.0, 0.0], [10.0, 0.0]])
    labels = torch.tensor([0, 0])
    t2d = torch.ones(2, dtype=torch.bool)
    d2t = torch.zeros(2, dtype=torch.long)
    position_mask = torch.tensor([True, False])

    top1, topk = _draft_vocab_accuracy_counts(
        logits, labels, t2d, d2t, position_mask, topk=2
    )

    assert float(top1) == 1.0
    assert float(topk) == 1.0
