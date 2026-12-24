# SPDX-License-Identifier: Apache-2.0
"""Co-train must export one model and reload the same parameters."""

import json

import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file
from transformers import LlamaConfig

from verl_speco.trainer.drafter_initialization import prepare_initial_drafter


def configuration(tmp_path, algorithm="DSPARK", kind="gqa"):
    target = tmp_path / "target"
    target.mkdir(exist_ok=True)
    LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=8,
        vocab_size=64,
        max_position_embeddings=128,
    ).save_pretrained(target)
    save_file(
        {"model.embed_tokens.weight": torch.randn(64, 32)}, target / "model.safetensors"
    )
    prefix = algorithm.lower()
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": str(target)},
                "rollout": {
                    "name": "vllm",
                    "tensor_model_parallel_size": 1,
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "speculative_algorithm": algorithm,
                        "model_path": None,
                        "training": {
                            f"{prefix}_draft_attn": kind,
                            f"{prefix}_num_hidden_layers": 1,
                            f"{prefix}_num_target_layers": 2,
                            f"{prefix}_target_layer_ids": [1, 6],
                            "seed": 123,
                        },
                    },
                },
            },
            "trainer": {"default_local_dir": str(tmp_path / "output")},
        }
    )


@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH", "DFLASH2", "DOMINO"])
@pytest.mark.parametrize("missing", [None, "", "/path/to/drafter/model"])
def test_export_and_reuse(tmp_path, monkeypatch, algorithm, missing):
    from pathlib import Path
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend

    # Device probe requires a serving engine. Model construction and export are real.
    monkeypatch.setattr(
        DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
    )
    cfg = configuration(tmp_path, algorithm)
    cfg.actor_rollout_ref.rollout.drafter.model_path = missing
    rng = torch.random.get_rng_state().clone()
    output = Path(prepare_initial_drafter(cfg))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert output.is_dir()
    assert not output.name.startswith("draft_step_")
    assert (output / "model.safetensors").exists()
    saved = json.loads((output / "speco_training_config.json").read_text())
    assert saved["draft_attn"] == "gqa"
    assert saved["num_hidden_layers"] == 1
    assert str(output) == prepare_initial_drafter(cfg)
    assert len(list(output.parent.iterdir())) == 1


@pytest.mark.parametrize(
    "field,value", [("enable", False), ("enable_drafter_training", False)]
)
def test_disabled_does_not_create_model(tmp_path, field, value):
    cfg = configuration(tmp_path)
    cfg.actor_rollout_ref.rollout.drafter[field] = value
    assert prepare_initial_drafter(cfg) is None
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("alias", ["spec_model", "model", "spec_model_path"])
def test_explicit_path_alias_is_preserved(tmp_path, alias):
    cfg = configuration(tmp_path)
    drafter = cfg.actor_rollout_ref.rollout.drafter
    drafter[alias] = (
        "/pretrained" if alias == "spec_model_path" else {"path": "/pretrained"}
    )
    assert prepare_initial_drafter(cfg) == "/pretrained"
    assert drafter.model_path == "/pretrained"
    assert not (tmp_path / "output").exists()


def test_unsupported_attention_is_not_published(tmp_path):
    cfg = configuration(tmp_path, kind="mamba2_block")
    cfg.actor_rollout_ref.rollout.drafter.training.dspark_hidden_size = 64
    with pytest.raises(ValueError, match="draft_attn"):
        prepare_initial_drafter(cfg)
    assert cfg.actor_rollout_ref.rollout.drafter.model_path is None
    assert not list((tmp_path / "output" / "drafter_init").iterdir())


def test_export_failure_is_not_published(tmp_path, monkeypatch):
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.trainer import draft_training_loop

    monkeypatch.setattr(
        DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
    )

    def fail(*args):
        raise RuntimeError("export failed")

    monkeypatch.setattr(
        draft_training_loop, "_rewrite_standalone_block_runtime_config", fail
    )
    cfg = configuration(tmp_path)
    with pytest.raises(RuntimeError, match="export failed"):
        prepare_initial_drafter(cfg)
    assert cfg.actor_rollout_ref.rollout.drafter.model_path is None
    assert not list((tmp_path / "output" / "drafter_init").iterdir())


def test_explicit_gqa_dimensions_and_seed(tmp_path, monkeypatch):
    from pathlib import Path
    from safetensors.torch import load_file
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend

    monkeypatch.setattr(
        DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
    )
    cfg = configuration(tmp_path)
    cfg.actor_rollout_ref.rollout.drafter.training.dspark_num_key_value_heads = 1
    first = Path(prepare_initial_drafter(cfg))
    cfg.actor_rollout_ref.rollout.drafter.model_path = None
    second = Path(prepare_initial_drafter(cfg))
    assert json.loads((first / "config.json").read_text())["num_key_value_heads"] == 1
    a, b = (
        load_file(first / "model.safetensors"),
        load_file(second / "model.safetensors"),
    )
    assert a.keys() == b.keys()
    assert all(torch.equal(a[key], b[key]) for key in a)


@pytest.mark.parametrize("restore", [True, False])
def test_resume_without_weights_never_silently_reinitializes(monkeypatch, restore):
    from types import SimpleNamespace

    from verl_speco.trainer import checkpoint
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    monkeypatch.setattr(
        checkpoint, "resolve_drafter_checkpoint_path", lambda *args: None
    )
    drafter = OmegaConf.create({"model_path": None, "checkpoint_path": None})
    harness = SimpleNamespace(
        _speco_drafter_config=lambda: drafter,
        _speco_drafter_training_mode=lambda: "train",
        _speco_drafter_checkpoint_save_config_enabled=lambda: False,
        _speco_drafter_training_config=lambda: {
            "resume_trainer_state_from_checkpoint": restore
        },
        _speco_resume_global_step_hint=lambda: 8,
    )
    if restore:
        with pytest.raises(RuntimeError, match="Cannot resume drafter"):
            SpecoRayPPOTrainer._speco_prepare_drafter_checkpoint_for_worker_init(
                harness
            )
    else:
        SpecoRayPPOTrainer._speco_prepare_drafter_checkpoint_for_worker_init(harness)
    assert drafter.model_path is None
