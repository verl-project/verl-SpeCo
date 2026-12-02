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
"""Released LiLiCorr checkpoint completeness checks (P2-3)."""

from __future__ import annotations

import pytest
import torch

from verl_speco.backends.lilicorr_trainer_backend import LiLiCorrTrainerBackend
from verl_speco.models.lilicorr import LiLiCorrConfig, LiLiCorrDraftModel

HIDDEN = 32
VOCAB = 8
BLOCK = 4
CONTEXT_LAYERS = 2


def _tiny_model() -> LiLiCorrDraftModel:
    torch.manual_seed(0)
    return LiLiCorrDraftModel(
        LiLiCorrConfig(
            hidden_size=HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=VOCAB,
            rms_norm_eps=1e-6,
            max_position_embeddings=128,
            num_target_layers=8,
            num_context_layers=CONTEXT_LAYERS,
            target_hidden_size=HIDDEN,
            target_num_hidden_layers=8,
            target_layer_ids=[1, 6],
            mask_token_id=VOCAB - 1,
            block_size=BLOCK,
            num_anchors=2,
            loss_decay_gamma=0.0,
            lilicorr_hidden_size=None,
            lilicorr_factor_dim=8,
            lilicorr_num_layers=1,
            lilicorr_num_heads=2,
            lilicorr_candidate_topk=8,
        )
    )


def _backend() -> LiLiCorrTrainerBackend:
    return object.__new__(LiLiCorrTrainerBackend)


def test_missing_lattice_head_keys_raise():
    draft_model = _tiny_model()
    state = draft_model.state_dict()
    backbone_only = {
        key: value for key, value in state.items() if not key.startswith("lilicorr.")
    }
    with pytest.raises(ValueError, match="missing lattice-head"):
        _backend()._validate_normalized_state(
            draft_model, backbone_only, "released-checkpoint"
        )


def test_complete_state_passes():
    draft_model = _tiny_model()
    _backend()._validate_normalized_state(
        draft_model, draft_model.state_dict(), "released-checkpoint"
    )
