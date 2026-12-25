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
"""Contract tests for the Domino drafter backend.

CPU-light: they exercise the Domino projector modules, the lambda-base
curriculum, the algorithm routing (config, oldlogprob aux layers, vLLM
guardrail), and the block-drafter classification. The full training forward is
validated on GPU by ``ci/domino_gpu_smoke.py``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


def _tiny_domino_config():
    from verl_speco.models.domino import DominoConfig

    return DominoConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        num_target_layers=4,
        num_context_layers=2,
        target_hidden_size=8,
        target_num_hidden_layers=4,
        target_layer_ids=[1, 3],
        mask_token_id=31,
        block_size=4,
        num_anchors=8,
        emb_dim=6,
        gru_hidden_dim=10,
        pure_draft_prefix_len=1,
        rms_norm_eps=1e-6,
        max_position_embeddings=64,
    )


def test_domino_build_model_persists_active_loss_gamma(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    from omegaconf import OmegaConf

    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend
    from verl_speco.models.domino import DominoDraftModel

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = _tiny_domino_config().to_dict()
    source["loss_decay_gamma"] = 7.0
    source["dflash_config"] = {
        "loss_decay_gamma": 7.0,
        "target_layer_ids": [1, 3],
    }
    (source_dir / "config.json").write_text(json.dumps(source), encoding="utf-8")
    backend = DominoTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "model_path": str(source_dir),
                        "training": {
                            "domino_loss_decay_gamma": 4.0,
                            "domino_block_size": 5,
                            "domino_num_anchors": 7,
                        },
                    }
                },
                "model": {"path": ""},
            }
        ),
        None,
    )
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: object())
    monkeypatch.setattr(backend, "_normalize_dflash_config", lambda cfg, *args: cfg)
    monkeypatch.setattr(backend, "_load_draft_state_dict", lambda path: {})
    monkeypatch.setattr(backend, "_load_draft_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "_build_target_lm_head", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        DominoDraftModel, "load_embedding", lambda *args, **kwargs: None
    )

    model, drafter_config = backend.build_model()
    output_dir = tmp_path / "export"
    model.draft_model.save_pretrained(output_dir)

    assert model.loss_decay_gamma == pytest.approx(4.0)
    assert drafter_config.loss_decay_gamma == pytest.approx(4.0)
    assert model.block_size == 5
    assert model.num_anchors == 7
    exported = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert exported["loss_decay_gamma"] == pytest.approx(4.0)
    assert exported["dflash_config"]["loss_decay_gamma"] == pytest.approx(4.0)
    assert exported["dflash_config"]["block_size"] == 5
    assert exported["dflash_config"]["num_anchors"] == 7
    assert exported["dflash_config"]["target_layer_ids"] == [1, 3]


def test_domino_nested_dflash_only_roundtrip_preserves_metadata(tmp_path):
    pytest.importorskip("transformers")
    from verl_speco.models.domino import DominoConfig

    source = {
        "model_type": "qwen3",
        "architectures": ["DominoDraftModel"],
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 32,
        "dflash_config": {
            "block_size": 8,
            "num_anchors": 17,
            "projector_type": "domino",
            "emb_dim": 64,
            "gru_hidden_dim": 128,
            "pure_draft_prefix_len": 2,
            "target_layer_ids": [4, 5],
            "mask_token_id": 31,
            "loss_decay_gamma": 3.0,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DominoConfig.from_domino_pretrained(str(tmp_path))
    exported = loaded.to_dict()

    for config in (exported, exported["dflash_config"]):
        assert config["block_size"] == 8
        assert config["num_anchors"] == 17
        assert config["projector_type"] == "domino"
        assert config["emb_dim"] == 64
        assert config["gru_hidden_dim"] == 128
        assert config["pure_draft_prefix_len"] == 2
        assert config["target_layer_ids"] == [4, 5]
        assert config["mask_token_id"] == 31
        assert config["loss_decay_gamma"] == pytest.approx(3.0)


def test_domino_nested_null_values_are_skipped(tmp_path):
    pytest.importorskip("transformers")
    from verl_speco.models.domino import DominoConfig

    source = {
        "model_type": "qwen3",
        "architectures": ["DominoDraftModel"],
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 32,
        "dflash_config": {
            "block_size": None,
            "num_anchors": None,
            "loss_decay_gamma": None,
            "projector_type": None,
            "emb_dim": None,
            "gru_hidden_dim": None,
            "pure_draft_prefix_len": None,
            "target_layer_ids": None,
            "mask_token_id": None,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DominoConfig.from_domino_pretrained(str(tmp_path))

    assert loaded.block_size == 16
    assert loaded.num_anchors == 512
    assert loaded.loss_decay_gamma == pytest.approx(7.0)
    assert loaded.projector_type == "domino"
    exported = loaded.to_dict()
    assert exported["block_size"] == 16
    assert exported["num_anchors"] == 512


def test_domino_nested_explicit_zero_values_are_preserved(tmp_path):
    pytest.importorskip("transformers")
    from verl_speco.models.domino import DominoConfig

    source = _tiny_domino_config().to_dict()
    for key in ("num_anchors", "loss_decay_gamma"):
        source.pop(key, None)
        source["dflash_config"].pop(key, None)
    source["dflash_config"].update({"num_anchors": 0, "loss_decay_gamma": 0.0})
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DominoConfig.from_domino_pretrained(str(tmp_path))

    assert loaded.num_anchors == 0
    assert loaded.loss_decay_gamma == pytest.approx(0.0)
    exported = loaded.to_dict()
    assert exported["num_anchors"] == 0
    assert exported["loss_decay_gamma"] == pytest.approx(0.0)


def test_domino_direct_export_syncs_stale_eagle_aux_alias(tmp_path):
    pytest.importorskip("transformers")
    from verl_speco.integration.vllm_runtime import (
        _normalize_dflash_target_layer_aliases,
    )
    from verl_speco.models.domino import DominoConfig

    source = _tiny_domino_config().to_dict()
    source["target_layer_ids"] = [5, 6]
    source["eagle_aux_hidden_state_layer_ids"] = [1, 2]
    source["dflash_config"]["target_layer_ids"] = [1, 3]
    source["dflash_config"]["eagle_aux_hidden_state_layer_ids"] = [2, 4]
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DominoConfig.from_domino_pretrained(str(tmp_path))
    exported = loaded.to_dict()

    assert exported["target_layer_ids"] == [5, 6]
    assert exported["eagle_aux_hidden_state_layer_ids"] == [6, 7]
    assert exported["dflash_config"]["target_layer_ids"] == [5, 6]
    assert exported["dflash_config"]["eagle_aux_hidden_state_layer_ids"] == [6, 7]
    assert _normalize_dflash_target_layer_aliases(exported) is False


def test_domino_direct_export_validates_gamma_without_dflash_config(tmp_path):
    pytest.importorskip("transformers")
    config = _tiny_domino_config()
    config.loss_decay_gamma = float("inf")

    with pytest.raises(ValueError, match="loss_decay_gamma.*finite"):
        config.save_pretrained(tmp_path)

    assert not (tmp_path / "config.json").exists()


def test_domino_direct_export_creates_runtime_dflash_config(tmp_path):
    pytest.importorskip("transformers")
    from verl_speco.models.domino import DominoConfig

    config = _tiny_domino_config()
    config.save_pretrained(tmp_path)
    exported = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    nested = exported["dflash_config"]

    assert nested["block_size"] == config.block_size
    assert nested["num_anchors"] == config.num_anchors
    assert nested["loss_decay_gamma"] == pytest.approx(config.loss_decay_gamma)
    assert nested["projector_type"] == "domino"
    assert nested["target_layer_ids"] == config.target_layer_ids
    assert nested["mask_token_id"] == config.mask_token_id

    assert isinstance(DominoConfig.from_dict(exported), DominoConfig)


def test_domino_direct_and_standalone_add_missing_gamma_alias(tmp_path):
    pytest.importorskip("transformers")

    from verl_speco.models.domino import DominoConfig
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    source_dir = tmp_path / "source"
    checkpoint_dir = tmp_path / "checkpoint"
    source_dir.mkdir()
    checkpoint_dir.mkdir()
    source = _tiny_domino_config().to_dict()
    source["loss_decay_gamma"] = 4.0
    source["dflash_config"] = {"target_layer_ids": [1, 3]}
    for directory in (source_dir, checkpoint_dir):
        (directory / "config.json").write_text(json.dumps(source), encoding="utf-8")

    direct = DominoConfig.from_domino_pretrained(str(source_dir))
    direct.loss_decay_gamma = 4.0
    direct_config = direct.to_dict()["dflash_config"]

    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="domino"),
        model=SimpleNamespace(loss_decay_gamma=4.0),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(model_path=str(source_dir), training={})
            )
        ),
    )
    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))
    standalone = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )["dflash_config"]

    assert direct_config["loss_decay_gamma"] == pytest.approx(4.0)
    assert standalone["loss_decay_gamma"] == pytest.approx(4.0)
    for key in (
        "block_size",
        "num_anchors",
        "projector_type",
        "emb_dim",
        "gru_hidden_dim",
        "pure_draft_prefix_len",
        "target_layer_ids",
        "mask_token_id",
        "loss_decay_gamma",
    ):
        assert direct_config[key] == standalone[key]
    assert direct_config["target_layer_ids"] == [1, 3]


def test_domino_build_model_rejects_boolean_gamma_before_float(tmp_path, monkeypatch):
    pytest.importorskip("transformers")

    from omegaconf import OmegaConf

    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = _tiny_domino_config().to_dict()
    (source_dir / "config.json").write_text(json.dumps(source), encoding="utf-8")
    backend = DominoTrainerBackend(
        OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "model_path": str(source_dir),
                        "training": {"domino_loss_decay_gamma": True},
                    }
                },
                "model": {"path": ""},
            }
        ),
        None,
    )
    monkeypatch.setattr(backend, "_get_target_hf_config", lambda: object())
    monkeypatch.setattr(backend, "_normalize_dflash_config", lambda cfg, *args: cfg)
    monkeypatch.setattr(backend, "_load_draft_state_dict", lambda path: {})
    monkeypatch.setattr(backend, "_load_draft_checkpoint", lambda *args, **kwargs: None)
    monkeypatch.setattr(backend, "_build_target_lm_head", lambda *args, **kwargs: None)

    with pytest.raises(ValueError, match="loss_decay_gamma.*boolean"):
        backend.build_model()


def test_domino_model_builds_projector_head() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.domino import DominoDraftModel

    config = _tiny_domino_config()
    model = DominoDraftModel(config)

    assert model.projector_type == "domino"
    # GRU consumes token embeddings (hidden_size) -> gru_hidden_dim.
    assert model.prefix_gru.input_size == config.hidden_size
    assert model.prefix_gru.hidden_size == config.gru_hidden_dim
    # embed_proj: [hidden + gru_hidden] -> emb_dim -> vocab.
    assert model.embed_proj[0].in_features == config.hidden_size + config.gru_hidden_dim
    assert model.embed_proj[0].out_features == config.emb_dim
    assert model.embed_proj[-1].out_features == config.vocab_size
    # It still carries the DFlash backbone token embedding (used by the GRU).
    assert model.embed_tokens.num_embeddings == config.vocab_size


def test_domino_forward_computes_top5_accuracy() -> None:
    """top5_correct_count must actually be reduced, not left at its zero init.

    DFlash and DSpark both compute it; a Domino regression here silently reports
    top5_acc=0 forever (base_trainer derives top5_acc from this counter).
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    from verl_speco.backends.domino_trainer_backend import DominoTrainingModel
    from verl_speco.models.domino import DominoDraftModel

    torch.manual_seed(0)
    config = _tiny_domino_config()
    model = DominoTrainingModel(
        draft_model=DominoDraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        pure_draft_prefix_len=config.pure_draft_prefix_len,
    )

    bsz, seq_len = 2, 16
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    _, _, _, _, _, diagnostics = model(
        input_ids, hidden_states_list, loss_mask, lm_head_weight
    )

    top1 = float(diagnostics["top1_correct_count"])
    top5 = float(diagnostics["top5_correct_count"])
    quality = float(diagnostics["quality_token_count"])

    assert quality > 0
    # top-5 is a superset of top-1, and with vocab_size=32 sampling 5 candidates
    # over that many tokens must hit at least one target.
    assert top5 >= top1
    assert top5 > 0
    # The global trainer divides by ce_weighted_token_count, so the exposed
    # numerator must use the same weights (not the unweighted token count).
    weighted_tokens = diagnostics["ce_weighted_token_count"]
    assert float(weighted_tokens) > 0
    torch.testing.assert_close(
        diagnostics["local_ploss_sum"],
        diagnostics["domino_final_loss"] * weighted_tokens,
        rtol=1e-5,
        atol=1e-5,
    )


def test_domino_forward_passes_dense_mask_off_cuda(monkeypatch) -> None:
    """Off CUDA there is no flex block mask, so the backend must hand the
    draft model the dense equivalent; without it SDPA runs unmasked and every
    draft query sees the target tokens it is supposed to predict."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    from verl_speco.backends.domino_trainer_backend import DominoTrainingModel
    from verl_speco.models.domino import DominoDraftModel

    torch.manual_seed(0)
    config = _tiny_domino_config()
    model = DominoTrainingModel(
        draft_model=DominoDraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        pure_draft_prefix_len=config.pure_draft_prefix_len,
    )

    captured = {}
    original_forward = model.draft_model.forward

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(model.draft_model, "forward", spy)

    bsz, seq_len = 2, 16
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    model(input_ids, hidden_states_list, loss_mask, lm_head_weight)

    assert captured["block_mask"] is None
    dense_mask = captured["dense_attention_mask"]
    assert dense_mask is not None
    draft_len = config.num_anchors * config.block_size
    assert dense_mask.shape == (bsz, 1, draft_len, seq_len + draft_len)
    assert dense_mask.dtype == torch.bool


def test_domino_forward_accepts_target_last_hidden_states() -> None:
    """DFlashTrainerBackend.compute_loss passes ``target_last_hidden_states``
    to every inheriting model; Domino must accept (and ignore) it."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    from verl_speco.backends.domino_trainer_backend import DominoTrainingModel
    from verl_speco.models.domino import DominoDraftModel

    torch.manual_seed(0)
    config = _tiny_domino_config()
    model = DominoTrainingModel(
        draft_model=DominoDraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        pure_draft_prefix_len=config.pure_draft_prefix_len,
    )
    bsz, seq_len = 2, 16
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    for last_hidden in (None, torch.randn(bsz, seq_len, config.target_hidden_size)):
        model(
            input_ids,
            hidden_states_list,
            loss_mask,
            lm_head_weight,
            target_last_hidden_states=last_hidden,
        )


def test_domino_trailing_label_keeps_final_context_anchor() -> None:
    """A one-row context with a trailing label token must keep one valid
    anchor: Domino supervises the token after the anchor."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    from verl_speco.backends.domino_trainer_backend import DominoTrainingModel
    from verl_speco.models.domino import DominoDraftModel

    torch.manual_seed(0)
    config = _tiny_domino_config()
    model = DominoTrainingModel(
        draft_model=DominoDraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        pure_draft_prefix_len=config.pure_draft_prefix_len,
    )
    hidden_states_list = [
        torch.randn(1, 1, config.target_hidden_size) for _ in config.target_layer_ids
    ]
    input_ids = torch.randint(0, config.vocab_size, (1, 1))
    loss_mask = torch.ones(1, 1, dtype=torch.long)
    label_ids = torch.randint(0, config.vocab_size, (1, 2))
    label_mask = torch.ones(1, 2, dtype=torch.long)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    _, _, _, _, count_pp, _ = model(
        input_ids,
        hidden_states_list,
        loss_mask,
        lm_head_weight,
        label_ids=label_ids,
        label_mask=label_mask,
    )
    assert float(count_pp.sum()) > 0


def test_domino_lambda_base_schedule() -> None:
    # get_lambda_base is pure-python, but its module (domino_trainer_backend)
    # subclasses the torch-based DFlash backend at import time, so it cannot be
    # imported without torch. Skip under the torch-free CPU CI like the siblings.
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.backends.domino_trainer_backend import get_lambda_base

    assert get_lambda_base(0, decay_steps=100, lambda_start=1.0) == pytest.approx(1.0)
    assert get_lambda_base(50, decay_steps=100, lambda_start=1.0) == pytest.approx(0.5)
    assert get_lambda_base(100, decay_steps=100, lambda_start=1.0) == pytest.approx(0.0)
    assert get_lambda_base(200, decay_steps=100, lambda_start=1.0) == pytest.approx(0.0)
    assert get_lambda_base(25, decay_steps=100, lambda_start=0.4) == pytest.approx(0.3)


def test_domino_backend_is_block_drafter_metadata() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from omegaconf import OmegaConf

    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend

    backend = DominoTrainerBackend(
        OmegaConf.create(
            {"rollout": {"drafter": {"training": {}}}, "model": {"path": "/tmp/none"}}
        ),
        OmegaConf.create({}),
    )
    assert backend.model_type == "domino"


@pytest.mark.parametrize("key", ["dflash_lk_loss_alpha", "dspark_lk_loss_alpha"])
def test_domino_backend_rejects_lk_before_building_model(key) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from omegaconf import OmegaConf

    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend

    config = OmegaConf.create({"rollout": {"drafter": {"training": {key: 0.5}}}})
    with pytest.raises(ValueError, match=f"Domino does not support LK loss.*{key}"):
        DominoTrainerBackend(config, OmegaConf.create({}))


def test_domino_config_from_file_routes_to_domino(tmp_path) -> None:
    pytest.importorskip("transformers")
    import json

    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.domino import DominoConfig

    config = _tiny_domino_config().to_dict()
    config["architectures"] = ["DominoDraftModel"]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    loaded = AutoDraftModelConfig.from_file(str(tmp_path / "config.json"))
    assert isinstance(loaded, DominoConfig)
    assert loaded.architectures == ["DominoDraftModel"]
    assert loaded.projector_type == "domino"


def test_domino_uses_dflash_aux_layers() -> None:
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_oldlogprob_aux_layer_ids,
    )

    layer_ids = resolve_oldlogprob_aux_layer_ids(
        {
            "speculative_algorithm": "DOMINO",
            "training": {"domino_num_target_layers": 5},
        },
        target_num_hidden_layers=36,
    )
    # Routes down the DFlash multi-context-layer branch (not the EAGLE default triple).
    assert layer_ids is not None
    assert len(layer_ids) == 5


def test_domino_rejected_by_vllm_config_builder() -> None:
    from verl_speco.integration.vllm_runtime import _speculative_method_from_drafter

    with pytest.raises(ValueError, match="projector sub-mode"):
        _speculative_method_from_drafter({"speculative_algorithm": "DOMINO"})


def test_domino_rejected_by_sglang_config_builder() -> None:
    from verl_speco.integration.sglang_runtime import (
        _server_args_overrides_from_drafter,
    )

    with pytest.raises(ValueError, match="projector sub-mode"):
        _server_args_overrides_from_drafter(
            {"enable": True, "speculative_algorithm": "DOMINO"},
            supported_fields={"speculative_algorithm"},
        )


def _domino_training_model(decay_steps: int = 100):
    from verl_speco.backends.domino_trainer_backend import DominoTrainingModel
    from verl_speco.models.domino import DominoDraftModel

    config = _tiny_domino_config()
    model = DominoTrainingModel(
        draft_model=DominoDraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        pure_draft_prefix_len=config.pure_draft_prefix_len,
        lambda_base_start=1.0,
        lambda_base_decay_steps=decay_steps,
    )
    return config, model


def _domino_batch(config, bsz: int = 2, seq_len: int = 16):
    import torch

    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len))
    hidden_states_list = [
        torch.randn(bsz, seq_len, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    loss_mask = torch.ones(bsz, seq_len, dtype=torch.long)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)
    return input_ids, hidden_states_list, loss_mask, lm_head_weight


def test_domino_curriculum_step_is_seedable() -> None:
    """A resumed run must continue the curriculum, not restart it at step zero."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    torch.manual_seed(0)
    config, model = _domino_training_model(decay_steps=100)
    batch = _domino_batch(config)

    torch.manual_seed(1)
    _, _, _, _, _, fresh_diagnostics = model(*batch)
    # One forward off a fresh wrapper: still at the very start of the curriculum.
    assert float(fresh_diagnostics["domino_lambda_base"]) == pytest.approx(0.99)

    model.set_curriculum_step(100)
    torch.manual_seed(1)
    _, _, _, _, _, resumed_diagnostics = model(*batch)
    # Seeded past the decay window: the curriculum is finished, not restarted.
    assert float(resumed_diagnostics["domino_lambda_base"]) == pytest.approx(0.0)


def test_domino_correction_head_gradient_scales_with_curriculum() -> None:
    """``lambda_base`` gates the correction head, so losing it re-freezes the head.

    The loss is ``(1 - lambda_base) * final + lambda_base * base`` and only the
    final term depends on ``prefix_gru`` / ``embed_proj``, so the head's gradient
    scales exactly with ``1 - lambda_base``. Restarting the curriculum on resume
    therefore drops the head's learning signal by the full decay factor.
    """
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    torch.manual_seed(0)
    config, model = _domino_training_model(decay_steps=100)
    batch = _domino_batch(config)

    def head_grad_norm(step: int) -> float:
        model.set_curriculum_step(step)
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1)
        loss = model(*batch)[0]
        loss.backward()
        return sum(
            float(param.grad.norm())
            for param in model.draft_model.embed_proj.parameters()
            if param.grad is not None
        )

    restarted = head_grad_norm(0)  # lambda_base == 0.99
    resumed = head_grad_norm(100)  # lambda_base == 0.0

    assert resumed > 0.0
    assert restarted == pytest.approx(0.01 * resumed, rel=1e-3)


def test_domino_setup_optimizer_seeds_curriculum_from_resume_steps() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch
    from omegaconf import OmegaConf

    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend

    torch.manual_seed(0)
    _, model = _domino_training_model(decay_steps=100)
    backend = DominoTrainerBackend(
        OmegaConf.create(
            {"rollout": {"drafter": {"training": {}}}, "model": {"path": "/tmp/none"}}
        ),
        OmegaConf.create({}),
    )

    optimizer = backend.setup_optimizer(
        model,
        OmegaConf.create({"lr": 1e-4, "_resume_optimizer_steps": 100}),
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert model._curriculum_step == 100
    assert model._current_lambda_base() == pytest.approx(0.0)


def test_domino_setup_optimizer_without_resume_starts_curriculum_at_zero() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch
    from omegaconf import OmegaConf

    from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend

    torch.manual_seed(0)
    _, model = _domino_training_model(decay_steps=100)
    backend = DominoTrainerBackend(
        OmegaConf.create(
            {"rollout": {"drafter": {"training": {}}}, "model": {"path": "/tmp/none"}}
        ),
        OmegaConf.create({}),
    )

    backend.setup_optimizer(model, OmegaConf.create({"lr": 1e-4}))

    assert model._curriculum_step == 0
    assert model._current_lambda_base() == pytest.approx(1.0)


def test_domino_prefix_gru_disables_cudnn_flat_weight_rebinding(monkeypatch) -> None:
    """FSDP2 lends parameter views; cuDNN packing must not rebind them.

    ``nn.GRU.forward`` calls ``flatten_parameters()`` on every step. On CUDA that
    repacks ``_flat_weights`` into a private buffer, so the GRU would keep
    reading the pre-optimizer-step storage. The Domino GRU must override the
    method as a no-op.
    """
    pytest.importorskip("torch")
    import torch
    import torch.nn as nn

    from verl_speco.models.domino.modeling_domino import _PrefixGRU

    assert _PrefixGRU.flatten_parameters is not nn.GRU.flatten_parameters

    gru = _PrefixGRU(input_size=4, hidden_size=5, num_layers=1, batch_first=True)
    flat_ids = [id(weight) for weight in gru._flat_weights]

    def _fail(*_args, **_kwargs):
        raise AssertionError("cuDNN weight packing must stay disabled")

    monkeypatch.setattr(torch, "_cudnn_rnn_flatten_weight", _fail)
    monkeypatch.setattr(torch, "_use_cudnn_rnn_flatten_weight", lambda: True)

    gru.flatten_parameters()

    assert [id(weight) for weight in gru._flat_weights] == flat_ids


def test_domino_prefix_gru_is_used_by_the_draft_model() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from verl_speco.models.domino import DominoDraftModel
    from verl_speco.models.domino.modeling_domino import _PrefixGRU

    model = DominoDraftModel(_tiny_domino_config())

    assert isinstance(model.prefix_gru, _PrefixGRU)


def test_domino_forward_accepts_trailing_label_sequence() -> None:
    """Domino overrides ``DFlashTrainingModel.forward``; it must accept the
    trailing label sequence (``label_ids``/``label_mask``) and keep the final
    label token reachable."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import torch

    from verl_speco.backends.domino_trainer_backend import DominoTrainingModel
    from verl_speco.models.domino import DominoDraftModel

    torch.manual_seed(0)
    config = _tiny_domino_config()
    model = DominoTrainingModel(
        draft_model=DominoDraftModel(config),
        block_size=config.block_size,
        num_anchors=config.num_anchors,
        pure_draft_prefix_len=config.pure_draft_prefix_len,
    )

    context_rows = 16
    bsz = 2
    input_ids = torch.randint(0, config.vocab_size, (bsz, context_rows))
    hidden_states_list = [
        torch.randn(bsz, context_rows, config.target_hidden_size)
        for _ in config.target_layer_ids
    ]
    loss_mask = torch.ones(bsz, context_rows, dtype=torch.long)
    label_ids = torch.cat(
        [input_ids, torch.randint(0, config.vocab_size, (bsz, 1))], dim=1
    )
    label_mask = torch.ones(bsz, context_rows + 1, dtype=torch.long)
    lm_head_weight = torch.randn(config.vocab_size, config.hidden_size)

    _, _, _, _, _, diagnostics = model(
        input_ids,
        hidden_states_list,
        loss_mask,
        lm_head_weight,
        label_ids=label_ids,
        label_mask=label_mask,
    )
    assert float(diagnostics["quality_token_count"]) > 0

    targets, _, eval_mask, label_indices = model._build_label_tensors(
        input_ids=label_ids,
        loss_mask=label_mask,
        anchor_positions=torch.tensor([[context_rows - 1]]),
        block_keep_mask=torch.ones(1, 1, dtype=torch.bool),
    )
    assert label_indices[0, 0, 0].item() == context_rows
    assert targets[0, 0, 0].item() == label_ids[0, context_rows].item()
    assert bool(eval_mask[0, 0, 0])
