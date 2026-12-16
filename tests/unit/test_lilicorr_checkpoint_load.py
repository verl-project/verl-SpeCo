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

import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from transformers import Qwen3Config

from verl_speco.backends import lilicorr_trainer_backend as backend_module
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


def test_checkpoint_load_rejects_mismatched_head_shape():
    draft_model = _tiny_model()
    state = draft_model.state_dict()
    state["lilicorr.anchor_out_head.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="mismatched lattice-head.*anchor_out_head"):
        _backend()._load_draft_checkpoint(
            draft_model, "released-checkpoint", normalized_state=state
        )


@pytest.mark.parametrize(
    ("training", "from_checkpoint", "message"),
    [
        (
            {"lilicorr_backbone_hidden_size": 16},
            False,
            "must match target hidden_size=32",
        ),
        ({}, True, "must match target hidden_size=64"),
        ({"lilicorr_candidate_topk": 8.5}, False, "candidate_topk must be an integer"),
        ({"lilicorr_candidate_topk": True}, False, "candidate_topk must be an integer"),
    ],
)
def test_build_model_rejects_invalid_geometry(
    tmp_path, monkeypatch, training, from_checkpoint, message
):
    draft_path = tmp_path / "draft"
    if from_checkpoint:
        _tiny_model().config.save_pretrained(draft_path)
    backend = _backend()
    backend.config = OmegaConf.create(
        {
            "model": {"path": str(tmp_path / "target")},
            "rollout": {
                "drafter": {"model_path": str(draft_path), "training": training}
            },
        }
    )
    target_config = Qwen3Config(
        hidden_size=64 if from_checkpoint else HIDDEN,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=VOCAB,
    )
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: target_config)

    # No weight files are needed to report invalid geometry.
    with pytest.raises(ValueError, match=message):
        backend.build_model()


def test_build_model_persists_effective_training_parameters(tmp_path, monkeypatch):
    draft_path = tmp_path / "draft"
    draft_path.mkdir()
    (draft_path / "config.json").write_text("{}")
    backend = object.__new__(LiLiCorrTrainerBackend)
    backend.config = OmegaConf.create(
        {
            "model": {"path": str(tmp_path / "target")},
            "rollout": {
                "drafter": {
                    "model_path": str(draft_path),
                    "training": {
                        "lilicorr_num_anchors": 11,
                        "lilicorr_loss_decay_gamma": 3.5,
                    },
                }
            },
        }
    )
    drafter_config = _tiny_model().config
    drafter_config.block_size = 8
    monkeypatch.setattr(
        backend_module.LiLiCorrConfig,
        "from_lilicorr_pretrained",
        staticmethod(lambda path: drafter_config),
    )
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: None)
    monkeypatch.setattr(
        backend, "_normalize_dflash_config", lambda config, *args: config
    )
    monkeypatch.setattr(backend, "_load_draft_state_dict", lambda path: {})
    monkeypatch.setattr(backend, "_normalize_draft_state_dict", lambda state: state)
    monkeypatch.setattr(backend, "_load_draft_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "_build_target_lm_head", lambda *args: None)
    fake_draft = SimpleNamespace(
        load_embedding=lambda *args: None,
        freeze_embedding=lambda: None,
    )

    def build_draft(config):
        fake_draft.config = config
        return fake_draft

    monkeypatch.setattr(backend_module, "LiLiCorrDraftModel", build_draft)
    captured = {}

    class FakeTrainingModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(backend_module, "LiLiCorrTrainingModel", FakeTrainingModel)

    model, _ = backend.build_model()

    assert isinstance(model, FakeTrainingModel)
    assert captured["block_size"] == 8
    saved = tmp_path / "saved"
    fake_draft.config.save_pretrained(saved)
    saved_config = json.loads((saved / "config.json").read_text(encoding="utf-8"))
    for key, expected in {"num_anchors": 11, "loss_decay_gamma": 3.5}.items():
        assert (
            captured[key]
            == saved_config[key]
            == saved_config["dflash_config"][key]
            == expected
        )


def test_build_model_rejects_explicit_block_size_mismatch(tmp_path, monkeypatch):
    draft_path = tmp_path / "draft"
    draft_path.mkdir()
    (draft_path / "config.json").write_text("{}")
    backend = object.__new__(LiLiCorrTrainerBackend)
    backend.config = OmegaConf.create(
        {
            "model": {"path": str(tmp_path / "target")},
            "rollout": {
                "drafter": {
                    "model_path": str(draft_path),
                    "training": {"lilicorr_block_size": 16},
                }
            },
        }
    )
    drafter_config = _tiny_model().config
    drafter_config.block_size = 8
    monkeypatch.setattr(
        backend_module.LiLiCorrConfig,
        "from_lilicorr_pretrained",
        staticmethod(lambda path: drafter_config),
    )
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: None)
    monkeypatch.setattr(
        backend, "_normalize_dflash_config", lambda config, *args: config
    )
    monkeypatch.setattr(backend, "_load_draft_state_dict", lambda path: {})
    monkeypatch.setattr(backend, "_normalize_draft_state_dict", lambda state: state)

    with pytest.raises(ValueError, match="does not match the checkpoint"):
        backend.build_model()


def test_checkpoint_load_strips_model_prefix_and_filters_shapes(tmp_path):
    source = _tiny_model()
    state = source.state_dict()
    on_disk = {f"model.{key}": value.clone() for key, value in state.items()}
    on_disk["model.lilicorr.unexpected"] = torch.zeros(3, 7)
    torch.save(on_disk, tmp_path / "pytorch_model.bin")

    loaded = _tiny_model()
    with torch.no_grad():
        for param in loaded.parameters():
            param.zero_()
    _backend()._load_draft_checkpoint(loaded, str(tmp_path))

    loaded_state = loaded.state_dict()
    for key, expected in state.items():
        torch.testing.assert_close(loaded_state[key], expected)
