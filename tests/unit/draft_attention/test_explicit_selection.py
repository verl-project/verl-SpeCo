# SPDX-License-Identifier: Apache-2.0
"""User choices and ranks must survive target families and checkpoint reloads."""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.dspark_trainer_backend import DSparkTrainerBackend
from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
from verl_speco.backends.domino_trainer_backend import DominoTrainerBackend
from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel
from verl_speco.models.dspark import DSparkConfig, DSparkDraftModel
from verl_speco.models.dflash.draft_attention import select_draft_attention
from verl_speco.models.dflash.draft_attention.cache import cache_bytes
from verl_speco.trainer.draft_training_loop import (
    _standalone_recipe,
    _validate_resume_training_plan,
)


def backend(cls=DSparkTrainerBackend, **options):
    b = cls(OmegaConf.create({"rollout": {"drafter": {"training": options}}}), None)
    b.standalone_training = True
    return b


def target(**fields):
    return SimpleNamespace(
        **{
            "hidden_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 4,
            "vocab_size": 32,
            "head_dim": 8,
            "max_position_embeddings": 32,
            **fields,
        }
    )


@pytest.mark.parametrize("cls", [DFlashTrainerBackend, DSparkTrainerBackend])
@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"model_type": "unknown", "layer_types": ["future_attention"]},
        {"kv_lora_rank": [256, 512], "q_lora_rank": 0, "qk_rope_head_dim": 0},
        {
            "layer_types": [
                "linear_attention",
                "full_attention",
                "unknown",
                "deepseek_sparse_attention",
            ]
        },
        {"model_type": "deepseek_v4", "compress_ratios": [0, 128]},
    ],
)
@pytest.mark.parametrize("kind", ["gqa", "mla"])
def test_explicit_choice_ignores_target_labels(cls, fields, kind):
    b = backend(cls, dflash_draft_attn=kind, dflash_target_aware_attn="invalid")
    config = b._build_fallback_config(target(**fields))
    assert config.draft_attn == kind
    if kind == "mla":
        assert config.q_lora_rank == 1536 and config.qk_rope_head_dim == 64


@pytest.mark.parametrize(
    "cls,config_cls,model_cls",
    [
        (DFlashTrainerBackend, DFlashConfig, DFlashDraftModel),
        (DSparkTrainerBackend, DSparkConfig, DSparkDraftModel),
    ],
)
@pytest.mark.parametrize("preset", ["default", "glm5"])
@pytest.mark.parametrize("q,kv", [(None, None), (12, None), (None, 6), (12, 6)])
def test_rank_shapes_cache_save_reload(
    tmp_path, cls, config_cls, model_cls, preset, q, kv
):
    b = backend(
        cls,
        dflash_draft_attn="mla",
        dflash_mla_preset=preset,
        dflash_mla_q_lora_rank=q,
        dflash_mla_kv_lora_rank=kv,
        dflash_num_target_layers=1,
        dflash_target_layer_ids=[1],
    )
    config = b._build_fallback_config(target())
    model = model_cls(config)
    attention = model.layers[0].self_attn
    assert attention.q_a_proj.out_features == (
        q or (1536 if preset == "default" else 2048)
    )
    assert attention.kv_b_proj.in_features == (kv or 512)
    assert attention.kv_a_proj_with_mqa.out_features == (kv or 512) + 64
    for tp in (1, 4, 8):
        # Cache estimates validate that query heads divide TP. Use a separate
        # deployment topology while keeping latent ranks unchanged.
        topology = {**config.to_dict(), "num_attention_heads": 8}
        assert cache_bytes(topology, 7, tp_size=tp) == 2 * ((kv or 512) + 64) * 7
    model.save_pretrained(tmp_path)
    import json

    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["architectures"] == (
        ["DFlashMLATrainingModel"]
        if cls == DFlashTrainerBackend
        else ["Glm5DSparkForCausalLM"]
    )
    load = (
        config_cls.from_dflash_pretrained
        if cls == DFlashTrainerBackend
        else config_cls.from_dspark_pretrained
    )
    restored = model_cls(load(tmp_path))
    b._load_draft_checkpoint(restored, str(tmp_path))
    torch.testing.assert_close(
        restored.state_dict(), model.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize("rank", [0, -1, True, 1.5, "8"])
@pytest.mark.parametrize("field", ["mla_q_lora_rank", "mla_kv_lora_rank"])
@pytest.mark.parametrize("draft", ["dflash", "dspark"])
def test_invalid_ranks(rank, field, draft):
    with pytest.raises(ValueError, match=field):
        select_draft_attention(
            None, draft_model=draft, draft_attn="mla", **{field: rank}
        )


@pytest.mark.parametrize(
    "cls",
    [
        DFlashTrainerBackend,
        DSparkTrainerBackend,
        DFlash2TrainerBackend,
        DominoTrainerBackend,
    ],
)
def test_algorithm_prefix_overrides_shared_and_gqa_ignores_mla_options(cls):
    b = backend(
        cls,
        dflash_draft_attn="mla",
        dflash_mla_preset="invalid",
        dflash_mla_q_lora_rank=-1,
    )
    b.config.rollout.drafter.training[f"{b.model_type}_draft_attn"] = "gqa"
    b.config.rollout.drafter.training[f"{b.model_type}_num_key_value_heads"] = 2
    assert b._build_fallback_config(target()).num_key_value_heads == 2


def test_rank_prefix_and_checkpoint_warning(caplog):
    b = backend(
        dspark_draft_attn="mla",
        dflash_mla_q_lora_rank=12,
        dspark_mla_q_lora_rank=6,
        dflash_mla_kv_lora_rank=4,
    )
    cfg = b._build_fallback_config(target())
    assert (cfg.q_lora_rank, cfg.kv_lora_rank) == (6, 4)
    b._warn_checkpoint_attention("saved")
    assert "mla_q_lora_rank" in caplog.text and "Ignoring" in caplog.text


@pytest.mark.parametrize("kind", ["auto", "", True])
def test_bad_explicit_choice(kind):
    with pytest.raises(ValueError, match="draft_attn"):
        select_draft_attention(None, draft_model="dspark", draft_attn=kind)


def test_new_null_defaults_preserve_resume_fingerprint():
    before = OmegaConf.create({"dflash_num_hidden_layers": 1})
    after = OmegaConf.load(
        "verl_speco/config/speco_base.yaml"
    ).actor_rollout_ref.rollout.drafter.training
    options = {
        key: value
        for key, value in after.items()
        if value is None
        and (
            "mla_" in key
            or key.endswith("_draft_attn")
            or key.endswith("_num_key_value_heads")
        )
    }
    assert options
    assert _standalone_recipe(before, None) == _standalone_recipe(
        OmegaConf.create({**before, **options}), None
    )


def test_resume_ignores_scratch_options_but_checks_training_settings():
    old = OmegaConf.create(
        {"lr": 0.01, "dspark_draft_attn": "mla", "dspark_mla_q_lora_rank": 12}
    )
    saved = {
        "optimizer_step": 2,
        "training_plan": {"recipe": _standalone_recipe(old, None)},
    }
    current = OmegaConf.create(
        {"lr": 0.01, "dspark_draft_attn": "invalid", "dspark_mla_q_lora_rank": -1}
    )
    _validate_resume_training_plan(
        saved, 2, {"recipe": _standalone_recipe(current, None)}
    )
    current.lr = 0.02
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(
            saved, 2, {"recipe": _standalone_recipe(current, None)}
        )


def test_dflash_mla_saved_architecture_cannot_be_dispatched_as_dspark(tmp_path):
    import json
    from verl_speco.draft_attention_runtime import UnsupportedDraftRuntime
    from verl_speco.integration import vllm_runtime

    b = backend(
        DFlashTrainerBackend,
        dflash_draft_attn="mla",
        dflash_num_target_layers=1,
        dflash_mla_q_lora_rank=4,
        dflash_mla_kv_lora_rank=4,
    )
    model = DFlashDraftModel(b._build_fallback_config(target()))
    assert not hasattr(model, "markov_head") and not hasattr(model, "confidence_head")
    model.save_pretrained(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert saved["architectures"] == ["DFlashMLATrainingModel"]
    assert not vllm_runtime._is_mla_dspark(saved)
    for algorithm in ("DFLASH", "DSPARK"):
        with pytest.raises(UnsupportedDraftRuntime, match="DFlash MLA.*training-only"):
            vllm_runtime._validate_vllm_dflash_drafter_config(
                tmp_path, algorithm, saved
            )


@pytest.mark.parametrize("bad", ["missing", "shape"])
def test_mla_checkpoint_cannot_skip_projection(tmp_path, bad):
    b = backend(
        dflash_draft_attn="mla",
        dflash_mla_q_lora_rank=4,
        dflash_mla_kv_lora_rank=4,
        dflash_num_target_layers=1,
    )
    model = DSparkDraftModel(b._build_fallback_config(target()))
    state = model.state_dict()
    key = "layers.0.self_attn.kv_b_proj.weight"
    if bad == "missing":
        state.pop(key)
    else:
        state[key] = state[key][:-1]
    with pytest.raises(ValueError, match="Invalid MLA.*kv_b_proj"):
        b._load_draft_checkpoint(model, str(tmp_path), normalized_state=state)
