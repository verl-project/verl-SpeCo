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
"""LiLiCorr producer block filtering and fail-closed loss config tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from verl_speco.backends.lilicorr_trainer_backend import (
    _validate_lilicorr_loss_config,
)
from verl_speco.standalone_tq_producer import (
    _minimum_response_feature_rows,
    _validate_lilicorr_capture_layers,
    standalone_token_config,
)
from verl_speco.trainer.target_feature_replay import FeatureContract

_BASE_CONFIG = (
    Path(__file__).resolve().parents[2] / "verl_speco" / "config" / "speco_base.yaml"
)


@pytest.mark.parametrize(
    ("captured_ids", "matches"),
    [
        ([2, 10, 18, 26, 34, 36], True),
        ([1, 9, 17, 25, 33, 36], False),
        ([2, 10, 18, 26, 36, 34], False),
        (None, True),
    ],
)
def test_lilicorr_checks_capture_layer_ids(tmp_path, captured_ids, matches):
    contract = FeatureContract(
        algorithm="LILICORR",
        target_layer_ids=[1, 9, 17, 25, 33],
        vllm_aux_hidden_state_layer_ids=[2, 10, 18, 26, 34],
        hidden_states_layout="dflash_aux_plus_last",
        dtype=torch.bfloat16,
        target_model_id="Qwen/Qwen3-8B",
        target_model_revision=None,
        tokenizer_fingerprint="test",
        target_num_hidden_layers=36,
    )
    if captured_ids is not None:
        (tmp_path / "speco_capture_layer_ids.json").write_text(
            json.dumps(captured_ids), encoding="utf-8"
        )
    path = str(tmp_path / "capture.safetensors")
    if matches:
        _validate_lilicorr_capture_layers(path, contract)
    else:
        with pytest.raises(ValueError, match="do not match"):
            _validate_lilicorr_capture_layers(path, contract)


def test_lilicorr_minimum_response_rows_uses_block_size():
    assert (
        _minimum_response_feature_rows(
            {"speculative_algorithm": "LILICORR", "lilicorr_block_size": 16}
        )
        == 16
    )
    with pytest.raises(ValueError, match="lilicorr_block_size"):
        _minimum_response_feature_rows(
            {"speculative_algorithm": "LILICORR", "lilicorr_block_size": 1}
        )


def test_lilicorr_token_config_keeps_block_budget_and_prompt_context():
    config = standalone_token_config(
        {}, {"speculative_algorithm": "LILICORR", "lilicorr_block_size": 16}
    )
    assert config["min_response_feature_rows"] == 16
    assert config["response_block_size"] == 16
    assert config["response_feature_budget"] is True
    assert config["preserve_prompt_context"] is True


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dflash_front_position_weight", 2.0),
        ("dflash_front_position_count", 2),
        ("dflash_per_position_loss_weight", "dpace"),
        ("dflash_ce_loss_alpha", 0.5),
        ("dflash_lk_loss_alpha", 0.5),
        ("dflash_dpace_alpha", 0.7),
        ("lk_temperature", 2.0),
        ("dflash_lk_loss_type", "adaptive_hybrid"),
        ("dflash_lk_hybrid_eta", 4.0),
        ("lk_chunk_size", 2048),
        ("dflash_loss_mode", "restricted_ce"),
        ("dflash_loss_decay_gamma", 8.0),
        ("dflash_num_anchors", 128),
        ("dflash_block_size", 8),
    ],
)
def test_lilicorr_rejects_non_default_dflash_loss_config(key, value):
    with pytest.raises(ValueError, match=key):
        _validate_lilicorr_loss_config({key: value})


def test_lilicorr_accepts_default_dflash_loss_config():
    _validate_lilicorr_loss_config(
        {
            "dflash_front_position_weight": 1.0,
            "dflash_front_position_count": 0,
            "dflash_per_position_loss_weight": "fixed_exp_decay",
            "dflash_ce_loss_alpha": 1.0,
            "dflash_lk_loss_alpha": 0.0,
            "dflash_dpace_alpha": 0.5,
            "lk_temperature": 1.0,
            "dflash_lk_loss_type": "alpha",
            "dflash_lk_hybrid_eta": 3.0,
            "lk_chunk_size": 1024,
            "dflash_loss_mode": "full_vocab",
            "dflash_loss_decay_gamma": 7.0,
            "dflash_num_anchors": 512,
            "dflash_block_size": 16,
        }
    )


def test_lilicorr_sliding_window_key_exists_in_base_config():
    cfg = OmegaConf.load(_BASE_CONFIG)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    assert "lilicorr_sliding_window" in training
    assert training.lilicorr_sliding_window is None
