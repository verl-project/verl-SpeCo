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

from verl_speco.backends.dflash_trainer_backend import (  # noqa: E402
    DFlashTrainerBackend,
)


class _FakeTargetHead(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(1, 1, bias=False)


class _FakeTrainingModel(torch.nn.Module):
    def __init__(self, diagnostics):
        super().__init__()
        self.draft_model = type(
            "DraftProbe", (), {"num_context_layers": 1}
        )()
        self.diagnostics = diagnostics

    def forward(self, **_kwargs):
        loss = torch.tensor(2.0)
        return (
            loss,
            torch.tensor(0.5),
            torch.tensor([0.0]),
            torch.tensor([0.0]),
            torch.tensor([1.0, 1.0, 0.0]),
            self.diagnostics,
        )


def _backend() -> DFlashTrainerBackend:
    backend = DFlashTrainerBackend.__new__(DFlashTrainerBackend)
    backend.target_lm_head = _FakeTargetHead()
    return backend


def _batch() -> dict:
    return {
        "input_ids": torch.zeros(1, 3, dtype=torch.long),
        "hidden_states": torch.zeros(1, 3, 4),
        "loss_mask": torch.ones(1, 3),
    }


def test_dflash_compute_loss_uses_weighted_token_denominator():
    """The trainer must divide by the same weights the local CE used.

    ``count_pp`` counts unweighted evaluation tokens; when D-PACE/decay/raw
    target masks give ranks different weights, using it changes the global
    objective from ``sum(num) / sum(weighted_den)``.
    """
    diagnostics = {"ce_weighted_token_count": torch.tensor(6.0)}
    model = _FakeTrainingModel(diagnostics)

    result = _backend().compute_loss(model, _batch(), 0)

    assert float(result["local_num_tokens"]) == pytest.approx(6.0)
    assert float(result["total_local_ploss"]) == pytest.approx(12.0)


def test_dflash_compute_loss_falls_back_to_token_count_without_diagnostic():
    model = _FakeTrainingModel({})

    result = _backend().compute_loss(model, _batch(), 0)

    assert float(result["local_num_tokens"]) == pytest.approx(2.0)
    assert float(result["total_local_ploss"]) == pytest.approx(4.0)
