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
"""Pure-torch LiLiCorr config tests that do not need speculators."""

from __future__ import annotations

import json

import pytest

from verl_speco.models.auto import AutoDraftModelConfig
from verl_speco.models.lilicorr import LiLiCorrConfig


def test_config_nested_lift(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 101,
                "architectures": ["LiLiCorrDraftModel"],
                "draft_vocab_size": 101,
                "dflash_config": {
                    "block_size": 4,
                    "target_layer_ids": [1, 33],
                    "mask_token_id": 100,
                    "lilicorr_candidate_topk": 8,
                    "lilicorr_hidden_size": 32,
                    "lilicorr_factor_dim": 16,
                    "lilicorr_num_layers": 2,
                    "lilicorr_num_heads": 4,
                    "lilicorr_mlp_ratio": 2.0,
                    "lilicorr_logit_scale": 8.0,
                    "lilicorr_vector_eps": 1e-4,
                    "sample_from_anchor": False,
                },
            }
        )
    )
    cfg = LiLiCorrConfig.from_lilicorr_pretrained(str(tmp_path))
    assert cfg.block_size == 4
    assert cfg.lilicorr_candidate_topk == 8
    assert cfg.lilicorr_hidden_size == 32
    assert cfg.lilicorr_factor_dim == 16
    assert cfg.target_layer_ids == [1, 33]
    assert cfg.model_type == "lilicorr"


def test_auto_config_rejects_unsupported_qwen3_lilicorr_alias(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "architectures": ["Qwen3LiLiCorrModel"],
            }
        )
    )
    with pytest.raises(ValueError, match="Architecture Qwen3LiLiCorrModel"):
        AutoDraftModelConfig.from_file(str(tmp_path / "config.json"))
