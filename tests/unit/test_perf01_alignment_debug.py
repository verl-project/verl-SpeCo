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
from omegaconf import OmegaConf
from torch import nn

import torch

import verl_speco.trainer.base_trainer as base_trainer
from verl_speco.trainer.base_trainer import DrafterBaseTrainer


def _make_trainer(rank: int = 0) -> DrafterBaseTrainer:
    seq_len, hidden = 8, 4
    ids = torch.arange(seq_len, dtype=torch.long)
    hidden_states = torch.randn(seq_len, hidden)
    loss_mask = torch.ones(seq_len)
    position_ids = torch.arange(seq_len, dtype=torch.long)

    class _FakeBackend:
        model_type = "dflash"

        def preprocess_individual_items(self, items, dev, model_config):
            return {
                "ids": [ids],
                "h_states": [hidden_states],
                "masks": [loss_mask],
                "position_ids": [position_ids],
            }

    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.backend = _FakeBackend()
    trainer._active_training_reservation_id = None
    trainer._bubble_time_enabled = False
    trainer.batch_size = 1
    trainer.current_rl_step = 0
    trainer.training_steps = 0
    trainer.use_data_buffer = False
    trainer.collected_data = [{"step": 0, "hidden_states": hidden_states}]
    trainer.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "training": {
                        "dflash_block_size": 4,
                        "packing": {"enable": True, "max_packed_len": 0},
                    }
                }
            }
        }
    )
    trainer.use_ulysses_sp = False
    trainer.rank = rank
    trainer.model_config = None
    trainer.model = nn.Linear(2, 2)
    trainer._alignment_debug_step = None
    trainer._alignment_debug_counts = {}
    return trainer


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {
                "model_type": "peagle",
                "is_block_drafter": False,
                "uses_shifted_eagle_inputs": False,
            },
            9,
        ),
        (
            {
                "model_type": "dflash",
                "is_block_drafter": True,
                "uses_shifted_eagle_inputs": False,
            },
            6,
        ),
        (
            {
                "model_type": "eagle3",
                "is_block_drafter": False,
                "uses_shifted_eagle_inputs": True,
            },
            12,
        ),
        (
            {
                "model_type": "eagle3",
                "is_block_drafter": False,
                "uses_shifted_eagle_inputs": False,
            },
            9,
        ),
    ],
)
def test_count_packed_loss_tokens_uses_backend_shift(kwargs, expected):
    mask = torch.arange(1, 9, dtype=torch.float32)

    assert DrafterBaseTrainer._count_packed_loss_tokens(mask, 3, **kwargs) == expected


def test_prepare_batch_skips_packed_loss_count_when_debug_disabled(monkeypatch):
    monkeypatch.delenv(base_trainer._ALIGNMENT_DEBUG_ENV, raising=False)

    def _unexpected(*args, **kwargs):
        raise AssertionError("packed_loss_tokens should not be counted")

    monkeypatch.setattr(
        DrafterBaseTrainer,
        "_count_packed_loss_tokens",
        staticmethod(_unexpected),
    )

    batch = _make_trainer()._prepare_training_batch()

    assert batch is not None


def test_prepare_batch_skips_packed_loss_count_for_unselected_rank(monkeypatch):
    monkeypatch.setenv(base_trainer._ALIGNMENT_DEBUG_ENV, "1")
    monkeypatch.setenv(base_trainer._ALIGNMENT_DEBUG_RANKS_ENV, "1")
    monkeypatch.setattr(
        base_trainer, "log_alignment_event", lambda *args, **kwargs: None
    )

    def _unexpected(*args, **kwargs):
        raise AssertionError("packed_loss_tokens should not be counted")

    monkeypatch.setattr(
        DrafterBaseTrainer,
        "_count_packed_loss_tokens",
        staticmethod(_unexpected),
    )

    batch = _make_trainer(rank=0)._prepare_training_batch()

    assert batch is not None


def test_prepare_batch_logs_packed_loss_tokens_for_selected_rank(monkeypatch):
    monkeypatch.setenv(base_trainer._ALIGNMENT_DEBUG_ENV, "1")
    monkeypatch.setenv(base_trainer._ALIGNMENT_DEBUG_RANKS_ENV, "0")
    events = []
    monkeypatch.setattr(
        base_trainer,
        "log_alignment_event",
        lambda logger, payload, level=0: events.append(payload),
    )

    batch = _make_trainer(rank=0)._prepare_training_batch()

    assert batch is not None
    prepare_events = [
        event for event in events if event.get("event") == "drafter_align_prepare"
    ]
    assert prepare_events
    assert prepare_events[-1]["packed_loss_tokens"] == 8
