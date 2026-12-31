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
"""CPU tests for the DSV4-Flash DSpark standalone (independent) trainer backend."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

dsv4_backend = pytest.importorskip("verl_speco.backends.dsv4_dspark_trainer_backend")
dsv4_models = pytest.importorskip("verl_speco.models.dsv4_dspark")
dsv4_weights = pytest.importorskip("verl_speco.models.dsv4_dspark.weights")
dspark_backend = pytest.importorskip("verl_speco.backends.dspark_trainer_backend")
factory = pytest.importorskip("verl_speco.backends.factory")
oldlogprob = pytest.importorskip("verl_speco.integration.oldlogprob_layer_ids")

DSV4DSparkTrainerBackend = dsv4_backend.DSV4DSparkTrainerBackend
DSV4DSparkConfig = dsv4_models.DSV4DSparkConfig
DSV4DSparkDraftModel = dsv4_models.DSV4DSparkDraftModel
DSparkTrainingModel = dspark_backend.DSparkTrainingModel


def _tiny_dsv4_config(**overrides) -> DSV4DSparkConfig:
    base = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        target_hidden_size=64,
        target_num_hidden_layers=8,
        num_context_layers=2,
        target_layer_ids=[5, 6],
        mask_token_id=127,
        block_size=4,
        num_anchors=2,
        markov_rank=8,
        markov_head_type="vanilla",
        dsv4_num_heads=4,
        dsv4_head_dim=16,
        dsv4_rope_head_dim=8,
        dsv4_q_lora_rank=16,
        dsv4_o_lora_rank=16,
        dsv4_o_groups=2,
        dsv4_rope_theta=10000.0,
        dsv4_rope_factor=16.0,
        dsv4_original_seq_len=65536,
        dsv4_beta_fast=32.0,
        dsv4_beta_slow=1.0,
        dsv4_n_routed_experts=4,
        dsv4_n_shared_experts=1,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=32,
        dsv4_score_func="sqrtsoftplus",
        dsv4_route_scale=1.5,
        dsv4_swiglu_limit=10.0,
        dsv4_hc_mult=2,
        dsv4_hc_sinkhorn_iters=20,
        dsv4_hc_eps=1e-6,
    )
    base.update(overrides)
    return DSV4DSparkConfig(**base)


def _tiny_training_model(**overrides) -> DSparkTrainingModel:
    config = _tiny_dsv4_config(**overrides.pop("config_overrides", {}))
    kwargs = dict(
        block_size=4,
        num_anchors=2,
        l1_loss_alpha=0.0,
        distribution_loss_impl="eager",
    )
    kwargs.update(overrides)
    return DSparkTrainingModel(draft_model=DSV4DSparkDraftModel(config), **kwargs)


# --------------------------------------------------------------------------- #
# Registration / config wiring
# --------------------------------------------------------------------------- #


def test_factory_registers_dsv4_dspark():
    assert "DSV4_DSPARK" in factory.SUPPORTED_DRAFTER_ALGORITHMS


def test_factory_builds_dsv4_backend():
    config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(speculative_algorithm="DSV4_DSPARK")
        )
    )
    backend = factory.build_trainer_backend(config, SimpleNamespace())
    assert isinstance(backend, DSV4DSparkTrainerBackend)
    assert backend.model_type == "dsv4_dspark"


def test_dsv4_config_default_architecture():
    config = _tiny_dsv4_config()
    assert config.architectures == ["DSV4DSparkDraftModel"]
    assert config.model_type == "dsv4_dspark"
    assert config.dsv4_num_heads == 4
    assert config.dsv4_hc_mult == 2


def test_dsv4_released_config_strips_target_fields_and_applies_backbone_defaults():
    released = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "head_dim": 16,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 16,
        "o_lora_rank": 16,
        "o_groups": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 128,
        "moe_intermediate_size": 32,
        "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 2,
        "dspark_target_layer_ids": [6, 7],
        "dspark_noise_token_id": 127,
        "layer_types": ["sliding_attention", "full_attention"] * 4,
        "sliding_window": 2048,
        "rope_theta": 10000,
        "rope_scaling": {
            "type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        "scoring_func": "softmax",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
    }

    config = DSV4DSparkConfig.from_dsv4_dspark_dict(released)

    assert config.architectures == ["DSV4DSparkDraftModel"]
    assert getattr(config, "layer_types", None) is None
    assert getattr(config, "rope_scaling", None) is None
    assert config.dsv4_num_heads == 4
    assert config.dsv4_head_dim == 16
    assert config.dsv4_rope_head_dim == 8
    assert config.dsv4_q_lora_rank == 16
    assert config.dsv4_o_lora_rank == 16
    assert config.dsv4_o_groups == 2
    assert config.dsv4_n_routed_experts == 4
    assert config.dsv4_n_activated_experts == 2
    assert config.dsv4_moe_inter_dim == 32
    assert config.dsv4_original_seq_len == 65536
    assert config.dsv4_beta_fast == 32
    assert config.dsv4_beta_slow == 1
    assert config.dsv4_score_func == "softmax"
    assert config.target_layer_ids == [6, 7]
    assert config.use_sliding_window is False


def _released_dsv4_config_dict(**overrides) -> dict:
    config = {
        "model_type": "deepseek_v4",
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "head_dim": 16,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 16,
        "o_lora_rank": 16,
        "o_groups": 2,
        "rms_norm_eps": 1e-6,
        "vocab_size": 128,
        "moe_intermediate_size": 32,
        "dspark_n_routed_experts": 4,
        "dspark_num_experts_per_tok": 2,
        "dspark_target_layer_ids": [6, 7],
        "dspark_noise_token_id": 127,
        "scoring_func": "softmax",
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
    }
    config.update(overrides)
    return config


def test_dsv4_released_config_reads_rope_parameters_v5():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(
            rope_parameters={
                "rope_theta": 1_000_000.0,
                "rope_type": "yarn",
                "factor": 8,
                "original_max_position_embeddings": 32768,
                "beta_fast": 16,
                "beta_slow": 2,
            }
        )
    )

    assert config.dsv4_rope_theta == 1_000_000.0
    assert config.rope_theta == 1_000_000.0
    assert config.dsv4_rope_factor == 8
    assert config.dsv4_original_seq_len == 32768
    assert config.dsv4_beta_fast == 16
    assert config.dsv4_beta_slow == 2


def test_dsv4_explicit_rope_overrides_beat_released_config():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(
            rope_parameters={
                "rope_theta": 1_000_000.0,
                "rope_type": "yarn",
                "factor": 8,
                "original_max_position_embeddings": 32768,
            },
            dsv4_rope_theta=2_000_000.0,
            dsv4_rope_factor=4,
            dsv4_original_seq_len=1024,
            dsv4_beta_fast=8,
            dsv4_beta_slow=0.5,
        )
    )

    assert config.dsv4_rope_theta == 2_000_000.0
    assert config.dsv4_rope_factor == 4
    assert config.dsv4_original_seq_len == 1024
    assert config.dsv4_beta_fast == 8
    assert config.dsv4_beta_slow == 0.5


@pytest.mark.parametrize("key", ("rope_scaling", "rope_parameters"))
@pytest.mark.parametrize("bad_value", ([], [1], "yarn", 5))
def test_dsv4_released_config_rejects_malformed_rope_fields(key, bad_value):
    with pytest.raises(ValueError, match=key):
        DSV4DSparkConfig.from_dsv4_dspark_dict(
            _released_dsv4_config_dict(**{key: bad_value})
        )


@pytest.mark.parametrize(
    "overrides",
    (
        {"dsv4_rope_theta": 0.0},
        {"dsv4_rope_theta": -1.0},
        {"dsv4_rope_factor": 0.0},
        {"dsv4_rope_factor": -1.0},
        {"dsv4_original_seq_len": -1},
        {"dsv4_beta_fast": 0.0},
        {"dsv4_beta_slow": -1.0},
    ),
)
def test_dsv4_released_config_rejects_invalid_rope_values(overrides):
    key = next(iter(overrides))
    with pytest.raises(ValueError, match=key):
        DSV4DSparkConfig.from_dsv4_dspark_dict(_released_dsv4_config_dict(**overrides))


def test_dsv4_released_config_rejects_invalid_rope_scaling_factor():
    with pytest.raises(ValueError, match="dsv4_rope_factor"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(
            _released_dsv4_config_dict(rope_scaling={"type": "yarn", "factor": 0})
        )


@pytest.mark.parametrize(
    ("key", "type_key"),
    (("rope_scaling", "type"), ("rope_parameters", "rope_type")),
)
def test_dsv4_explicit_default_rope_type_disables_scaling(key, type_key):
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(
            **{
                key: {
                    type_key: "default",
                    "rope_theta": 1_000_000.0,
                    "factor": 8,
                    "original_max_position_embeddings": 32768,
                }
            }
        )
    )

    assert config.dsv4_rope_theta == 1_000_000.0
    assert config.dsv4_rope_factor == 1.0
    assert config.dsv4_original_seq_len == 0


def test_dsv4_absent_rope_type_keeps_legacy_yarn_defaults():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(rope_theta=1_000_000.0)
    )

    assert config.dsv4_rope_theta == 1_000_000.0
    assert config.dsv4_rope_factor == 16.0
    assert config.dsv4_original_seq_len == 65536


def test_dsv4_released_config_rejects_unsupported_rope_type():
    with pytest.raises(ValueError, match="unsupported rope_type"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(
            _released_dsv4_config_dict(
                rope_parameters={"rope_type": "linear", "factor": 2.0}
            )
        )


@pytest.mark.parametrize("key", ("rope_scaling", "rope_parameters"))
def test_dsv4_released_config_rejects_nested_v5_main_compress_rope(key):
    nested = {
        "main": {
            "rope_type": "default",
            "rope_theta": 10000.0,
        },
        "compress": {
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
            "factor": 8,
            "original_max_position_embeddings": 32768,
        },
    }
    with pytest.raises(ValueError, match="unsupported nested RoPE blocks"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(
            _released_dsv4_config_dict(**{key: nested})
        )


def test_dsv4_default_rope_type_produces_unscaled_freqs():
    from verl_speco.models.dsv4_dspark.backbone.rotary import precompute_freqs_cis

    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(
            qk_rope_head_dim=64,
            rope_theta=1_000_000.0,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        )
    )
    actual = precompute_freqs_cis(
        config.dsv4_rope_head_dim,
        16,
        config.dsv4_original_seq_len,
        config.dsv4_rope_theta,
        config.dsv4_rope_factor,
        config.dsv4_beta_fast,
        config.dsv4_beta_slow,
    )
    expected = precompute_freqs_cis(
        config.dsv4_rope_head_dim,
        16,
        0,
        config.dsv4_rope_theta,
        1.0,
        config.dsv4_beta_fast,
        config.dsv4_beta_slow,
    )
    torch.testing.assert_close(actual, expected)

    scaled = precompute_freqs_cis(
        config.dsv4_rope_head_dim,
        16,
        32768,
        config.dsv4_rope_theta,
        16.0,
        config.dsv4_beta_fast,
        config.dsv4_beta_slow,
    )
    assert not torch.allclose(actual, scaled)


def test_dsv4_model_construction_preserves_config_depth():
    config = _tiny_dsv4_config()
    model = DSV4DSparkDraftModel(config)

    assert config.num_hidden_layers == 2
    assert model.num_layers == 2
    assert model.config.num_hidden_layers == 2


def test_dsv4_config_pretrained_roundtrip(tmp_path):
    source = _tiny_dsv4_config().to_dict()
    source.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
            "dsv4_num_heads": 4,
            "block_size": 4,
            "num_anchors": 2,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert loaded.model_type == "dsv4_dspark"
    assert loaded.dsv4_num_heads == 4
    assert loaded.block_size == 4


def test_dsv4_nested_variant_only_roundtrip_preserves_metadata(tmp_path):
    full = _tiny_dsv4_config().to_dict()
    variant = dict(full["dsv4_dspark_config"])
    source = {key: value for key, value in full.items() if key not in variant}
    source["dsv4_dspark_config"] = variant
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    exported = loaded.to_dict()

    for config in (exported, exported["dsv4_dspark_config"]):
        assert config["block_size"] == 4
        assert config["num_anchors"] == 2
        assert config["target_layer_ids"] == [5, 6]
        assert config["mask_token_id"] == 127
        assert config["dsv4_num_heads"] == 4
        assert config["dsv4_head_dim"] == 16
        assert config["norm_topk_prob"] is True


def test_dsv4_config_to_dict_uses_active_loss_recipe(tmp_path):
    source = _tiny_dsv4_config().to_dict()
    source.update(
        {
            "l1_loss_alpha": 0.9,
            "ce_loss_alpha": 0.1,
            "loss_decay_gamma": 7.0,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    loaded.l1_loss_alpha = 0.45
    loaded.ce_loss_alpha = 0.0
    loaded.loss_decay_gamma = 4.0
    exported = loaded.to_dict()

    assert exported["l1_loss_alpha"] == pytest.approx(0.45)
    assert exported["ce_loss_alpha"] == pytest.approx(0.0)
    assert exported["loss_decay_gamma"] == pytest.approx(4.0)


def test_dsv4_config_to_dict_syncs_variant_confidence_topology(tmp_path):
    source = {
        "model_type": "dsv4_dspark",
        "architectures": ["DSV4DSparkDraftModel"],
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 128,
        "target_layer_ids": [5, 6],
        "enable_confidence_head": False,
        "confidence_head_alpha": 0.0,
        "confidence_head_with_markov": False,
        "confidence_detach_backbone": False,
        "dsv4_dspark_config": {
            "enable_confidence_head": False,
            "confidence_head_alpha": 0.0,
            "confidence_head_with_markov": False,
            "confidence_detach_backbone": False,
            "target_layer_ids": [5, 6],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")
    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    loaded.enable_confidence_head = True
    loaded.confidence_head_alpha = 0.6
    loaded.confidence_head_with_markov = True
    loaded.confidence_detach_backbone = True

    exported = loaded.to_dict()

    for nested in (exported, exported["dsv4_dspark_config"]):
        assert nested["enable_confidence_head"] is True
        assert nested["confidence_head_alpha"] == pytest.approx(0.6)
        assert nested["confidence_head_with_markov"] is True
        assert nested["confidence_detach_backbone"] is True
    assert exported["dsv4_dspark_config"]["target_layer_ids"] == [5, 6]


def test_dsv4_direct_export_syncs_dspark_variant_metadata_to_dflash(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    # Only the dedicated variant keeps the authoritative target, while the
    # compatibility dflash_config carries stale runtime knobs. Direct export
    # must propagate target_layer_ids and overwrite stale runtime metadata.
    source.pop("target_layer_ids", None)
    source["dsv4_dspark_config"]["target_layer_ids"] = [5, 6]
    source["dflash_config"] = {
        "block_size": 5,
        "num_anchors": 512,
        "source_only": "preserved",
    }
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    loaded.block_size = 7
    loaded.num_anchors = 32
    exported = loaded.to_dict()

    assert exported["target_layer_ids"] == [5, 6]
    assert exported["dsv4_dspark_config"]["target_layer_ids"] == [5, 6]
    dflash_config = exported["dflash_config"]
    assert dflash_config["target_layer_ids"] == [5, 6]
    assert dflash_config["block_size"] == 7
    assert dflash_config["num_anchors"] == 32
    assert dflash_config["source_only"] == "preserved"


def test_dsv4_direct_export_syncs_stale_dspark_block_size_alias(tmp_path) -> None:
    source = _tiny_dsv4_config().to_dict()
    # SGLang reads dspark_block_size ahead of the flat/variant block_size, so a
    # stale alias would shadow the live training value.
    source["dspark_block_size"] = 5
    source["dspark_num_anchors"] = 512
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    loaded.block_size = 7
    loaded.num_anchors = 32
    exported = loaded.to_dict()

    assert exported["dspark_block_size"] == 7
    assert exported["dspark_num_anchors"] == 32


def test_dsv4_from_pretrained_lifts_runtime_metadata_from_dflash_config(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    # Keep block_size/num_anchors only in the compatibility block; remove them
    # from the flat config and the dedicated variant.
    for key in ("block_size", "num_anchors"):
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source["dflash_config"] = {"block_size": 16, "num_anchors": 128}
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    # A plain load must not fall back to the class defaults (7 / 512).
    assert loaded.block_size == 16
    assert loaded.num_anchors == 128

    # Re-exporting directly must preserve the loaded values, not the defaults.
    exported = loaded.to_dict()
    for nested in (exported, exported["dsv4_dspark_config"]):
        assert nested["block_size"] == 16
        assert nested["num_anchors"] == 128


def test_dsv4_from_pretrained_lifts_top_level_runtime_aliases(tmp_path) -> None:
    source = _tiny_dsv4_config().to_dict()
    for key in ("block_size", "num_anchors", "markov_rank"):
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source["dsv4_dspark_block_size"] = 16
    source["dsv4_dspark_num_anchors"] = 129
    source["dsv4_dspark_markov_rank"] = 64
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.block_size == 16
    assert loaded.num_anchors == 129
    assert loaded.markov_rank == 64

    exported = loaded.to_dict()
    for nested in (exported, exported["dsv4_dspark_config"]):
        assert nested["block_size"] == 16
        assert nested["num_anchors"] == 129
        assert nested["markov_rank"] == 64
    assert exported["dsv4_dspark_block_size"] == 16
    assert exported["dsv4_dspark_num_anchors"] == 129
    assert exported["dsv4_dspark_markov_rank"] == 64


def test_dsv4_from_pretrained_prefers_canonical_over_top_level_alias(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    source["block_size"] = 16
    source["num_anchors"] = 33
    source["markov_rank"] = 32
    source["dspark_block_size"] = 99
    source["dsv4_dspark_block_size"] = 88
    source["dsv4_dspark_num_anchors"] = 128
    source["dsv4_dspark_markov_rank"] = 256
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    exported = loaded.to_dict()

    assert exported["block_size"] == 16
    assert exported["num_anchors"] == 33
    assert exported["markov_rank"] == 32
    assert exported["dspark_block_size"] == 16
    assert exported["dsv4_dspark_block_size"] == 16
    assert exported["dsv4_dspark_num_anchors"] == 33
    assert exported["dsv4_dspark_markov_rank"] == 32


def test_dsv4_from_pretrained_lifts_extended_top_level_runtime_aliases(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    runtime_keys = (
        "block_size",
        "num_anchors",
        "markov_rank",
        "markov_head_type",
        "target_layer_ids",
        "num_context_layers",
        "num_target_layers",
        "target_num_hidden_layers",
        "mask_token_id",
    )
    for key in runtime_keys:
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source.update(
        {
            "dsv4_dspark_block_size": 16,
            "dsv4_dspark_num_anchors": 129,
            "dsv4_dspark_markov_rank": 64,
            "dsv4_dspark_markov_head_type": "gated",
            "dsv4_dspark_target_layer_ids": [2, 10, 18],
            "dsv4_dspark_num_context_layers": 2,
            "dsv4_dspark_num_target_layers": 5,
            "dsv4_dspark_target_num_hidden_layers": 8,
            "dsv4_dspark_mask_token_id": 31,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.block_size == 16
    assert loaded.num_anchors == 129
    assert loaded.markov_rank == 64
    assert loaded.markov_head_type == "gated"
    assert loaded.target_layer_ids == [2, 10, 18]
    assert loaded.num_context_layers == 2
    # ``dsv4_dspark_num_target_layers`` is the legacy ``num_context_layers``
    # alias, not the target model depth.
    assert loaded.num_target_layers == 36
    assert loaded.target_num_hidden_layers == 8
    assert loaded.mask_token_id == 31

    loaded.block_size = 7
    loaded.num_anchors = 32
    loaded.markov_rank = 32
    loaded.markov_head_type = "vanilla"
    loaded.target_layer_ids = [5, 6]
    loaded.num_context_layers = 3
    loaded.num_target_layers = 4
    loaded.target_num_hidden_layers = 4
    loaded.mask_token_id = 99
    exported = loaded.to_dict()

    for payload in (exported, exported["dsv4_dspark_config"]):
        assert payload["block_size"] == 7
        assert payload["num_anchors"] == 32
        assert payload["markov_rank"] == 32
        assert payload["markov_head_type"] == "vanilla"
        assert payload["target_layer_ids"] == [5, 6]
        assert payload["num_context_layers"] == 3
        assert payload["num_target_layers"] == 4
        assert payload["target_num_hidden_layers"] == 4
        assert payload["mask_token_id"] == 99
    assert exported["dsv4_dspark_block_size"] == 7
    assert exported["dsv4_dspark_num_anchors"] == 32
    assert exported["dsv4_dspark_markov_rank"] == 32
    assert exported["dsv4_dspark_markov_head_type"] == "vanilla"
    assert exported["dsv4_dspark_target_layer_ids"] == [5, 6]
    assert exported["dsv4_dspark_num_context_layers"] == 3
    assert exported["dsv4_dspark_num_target_layers"] == 3
    assert exported["dsv4_dspark_target_num_hidden_layers"] == 4
    assert exported["dsv4_dspark_mask_token_id"] == 99


def test_dsv4_legacy_num_target_layers_alias_maps_to_num_context_layers(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    for key in ("num_context_layers", "num_target_layers"):
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source["dsv4_dspark_num_target_layers"] = 5
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert loaded.num_context_layers == 5
    assert loaded.num_target_layers == 36

    exported = loaded.to_dict()
    assert exported["num_context_layers"] == 5
    assert exported["num_target_layers"] == 36
    assert exported["dsv4_dspark_num_target_layers"] == 5
    assert exported["dsv4_dspark_config"]["num_context_layers"] == 5

    loaded.num_context_layers = 3
    exported = loaded.to_dict()
    assert exported["num_context_layers"] == 3
    assert exported["num_target_layers"] == 36
    assert exported["dsv4_dspark_num_target_layers"] == 3
    assert exported["dsv4_dspark_config"]["num_context_layers"] == 3


def test_dsv4_from_pretrained_lifts_architecture_aliases(tmp_path) -> None:
    source = _tiny_dsv4_config().to_dict()
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers"):
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source.update(
        {
            "dsv4_dspark_hidden_size": 32,
            "dsv4_dspark_intermediate_size": 96,
            "dsv4_dspark_num_hidden_layers": 3,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert loaded.hidden_size == 32
    assert loaded.intermediate_size == 96
    assert loaded.num_hidden_layers == 3

    loaded.hidden_size = 48
    loaded.intermediate_size = 144
    loaded.num_hidden_layers = 4
    exported = loaded.to_dict()
    for payload in (exported, exported["dsv4_dspark_config"]):
        assert payload["hidden_size"] == 48
        assert payload["intermediate_size"] == 144
        assert payload["num_hidden_layers"] == 4
    assert exported["dsv4_dspark_hidden_size"] == 48
    assert exported["dsv4_dspark_intermediate_size"] == 144
    assert exported["dsv4_dspark_num_hidden_layers"] == 4


def test_dsv4_mask_alias_priority_matches_legacy_order_and_warns(
    tmp_path, caplog
) -> None:
    source = _tiny_dsv4_config().to_dict()
    source.pop("mask_token_id", None)
    source["dsv4_dspark_config"].pop("mask_token_id", None)
    source.pop("dflash_config", None)
    # Old DSV4 resolution checked dspark_noise_token_id before
    # dsv4_dspark_mask_token_id.
    source["dspark_noise_token_id"] = 31
    source["dsv4_dspark_mask_token_id"] = 99
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    caplog.set_level("WARNING")
    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.mask_token_id == 31
    assert "conflicting mask_token_id metadata" in caplog.text
    exported = loaded.to_dict()
    assert exported["mask_token_id"] == 31
    assert exported["dspark_noise_token_id"] == 31
    assert exported["dsv4_dspark_mask_token_id"] == 31


def test_dsv4_target_alias_refreshes_aux_hidden_state_layer_ids(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    source.pop("target_layer_ids", None)
    source["dsv4_dspark_config"].pop("target_layer_ids", None)
    source.pop("dflash_config", None)
    source["dspark_target_layer_ids"] = [2, 10, 18]
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.target_layer_ids == [2, 10, 18]
    exported = loaded.to_dict()
    assert exported["target_layer_ids"] == [2, 10, 18]
    assert exported["dspark_target_layer_ids"] == [2, 10, 18]
    # If output-indexed auxiliary alias is present, it is refreshed with ``target + 1``.
    if "aux_hidden_state_layer_ids" in exported:
        assert exported["aux_hidden_state_layer_ids"] == [3, 11, 19]

    # Conflicting layer IDs between dspark_target_layer_ids and
    # aux_hidden_state_layer_ids are rejected instead of silently preferred.
    source["aux_hidden_state_layer_ids"] = [6, 7]
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting checkpoint layer IDs"):
        DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))


def test_dsv4_checkpoint_mask_alias_wins_over_training_default(tmp_path) -> None:
    source = _tiny_dsv4_config().to_dict()
    source.pop("mask_token_id", None)
    source["dsv4_dspark_config"].pop("mask_token_id", None)
    source.pop("dflash_config", None)
    source["dspark_mask_token_id"] = 31
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert loaded.mask_token_id == 31

    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_mask_token_id"] = 12345
    backend = _backend(training)
    normalized = backend._normalize_dflash_config(
        loaded, _target_hf_config(), None, ""
    )
    assert normalized.mask_token_id == 31


@pytest.mark.parametrize(
    ("nested_key", "expected_mask"),
    [("dsv4_dspark_config", 77), ("dflash_config", 88)],
)
def test_dsv4_checkpoint_nested_mask_token_wins_over_training_default(
    tmp_path, nested_key, expected_mask
) -> None:
    source = _tiny_dsv4_config().to_dict()
    source.pop("mask_token_id", None)
    source["dsv4_dspark_config"].pop("mask_token_id", None)
    source["dflash_config"] = dict(source.get("dflash_config") or {})
    source["dflash_config"].pop("mask_token_id", None)
    source[nested_key]["mask_token_id"] = expected_mask
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert loaded.mask_token_id == expected_mask

    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_mask_token_id"] = 12345
    backend = _backend(training)
    normalized = backend._normalize_dflash_config(
        loaded, _target_hf_config(), None, ""
    )
    assert normalized.mask_token_id == expected_mask


def test_dsv4_build_model_keeps_nested_mask_token(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = _tiny_dsv4_config().to_dict()
    source.pop("mask_token_id", None)
    source["dsv4_dspark_config"].pop("mask_token_id", None)
    source["dflash_config"] = dict(source.get("dflash_config") or {})
    source["dflash_config"].pop("mask_token_id", None)
    source["dsv4_dspark_config"]["mask_token_id"] = 77
    (source_dir / "config.json").write_text(json.dumps(source), encoding="utf-8")

    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_mask_token_id"] = 12345
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = str(source_dir)
    monkeypatch.setattr(backend, "_get_target_hf_config", _target_hf_config)
    monkeypatch.setattr(backend, "_build_target_lm_head", lambda *args: None)
    backend._skip_weight_loading = True

    _model, drafter_config = backend.build_model()

    assert drafter_config.mask_token_id == 77


def test_dsv4_from_pretrained_skips_null_variant_values(tmp_path) -> None:
    source = _tiny_dsv4_config().to_dict()
    null_keys = (
        "block_size",
        "num_anchors",
        "ce_loss_alpha",
        "l1_loss_alpha",
        "loss_decay_gamma",
        "enable_confidence_head",
        "confidence_head_alpha",
        "confidence_head_with_markov",
        "confidence_detach_backbone",
    )
    for key in null_keys:
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source["dsv4_dspark_config"].update({key: None for key in null_keys})
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.block_size == 7
    assert loaded.num_anchors == 512
    assert loaded.ce_loss_alpha == pytest.approx(0.1)
    assert loaded.l1_loss_alpha == pytest.approx(0.9)
    assert loaded.loss_decay_gamma == pytest.approx(7.0)
    assert loaded.confidence_head_alpha == pytest.approx(0.0)
    assert loaded.enable_confidence_head is False
    assert loaded.confidence_head_with_markov is True
    assert loaded.confidence_detach_backbone is False
    exported = loaded.to_dict()
    assert exported["block_size"] == 7
    assert exported["num_anchors"] == 512
    assert exported["dsv4_dspark_config"]["block_size"] == 7


def test_dsv4_from_pretrained_null_variant_falls_back_to_alias_and_dflash(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    for key in ("block_size", "num_anchors"):
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source["dsv4_dspark_block_size"] = 16
    source["dsv4_dspark_config"].update({"block_size": None, "num_anchors": None})
    source["dflash_config"] = {"num_anchors": 128}
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.block_size == 16
    assert loaded.num_anchors == 128


def test_dsv4_from_pretrained_keeps_explicit_zero_and_false_in_variant(
    tmp_path,
) -> None:
    source = _tiny_dsv4_config().to_dict()
    explicit_values = {
        "num_anchors": 0,
        "ce_loss_alpha": 0.0,
        "loss_decay_gamma": 0.0,
        "enable_confidence_head": False,
        "confidence_head_alpha": 0.0,
        "confidence_head_with_markov": False,
        "confidence_detach_backbone": False,
    }
    for key in explicit_values:
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source.pop("dflash_config", None)
    source["dsv4_dspark_config"].update(explicit_values)
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.num_anchors == 0
    assert loaded.ce_loss_alpha == pytest.approx(0.0)
    assert loaded.loss_decay_gamma == pytest.approx(0.0)
    assert loaded.enable_confidence_head is False
    assert loaded.confidence_head_alpha == pytest.approx(0.0)
    assert loaded.confidence_head_with_markov is False
    assert loaded.confidence_detach_backbone is False
    exported = loaded.to_dict()
    assert exported["num_anchors"] == 0
    assert exported["loss_decay_gamma"] == pytest.approx(0.0)
    assert exported["dsv4_dspark_config"]["confidence_detach_backbone"] is False


def test_dsv4_from_pretrained_prefers_alias_over_dflash_and_warns(
    tmp_path, caplog
) -> None:
    source = _tiny_dsv4_config().to_dict()
    for key in ("block_size", "num_anchors"):
        source.pop(key, None)
        source["dsv4_dspark_config"].pop(key, None)
    source["dsv4_dspark_block_size"] = 16
    source["dsv4_dspark_num_anchors"] = 129
    source["dflash_config"] = {
        "block_size": 5,
        "num_anchors": 512,
    }
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    caplog.set_level("WARNING")
    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert loaded.block_size == 16
    assert loaded.num_anchors == 129
    assert "conflicting block_size metadata" in caplog.text

    exported = loaded.to_dict()
    for payload in (exported, exported["dsv4_dspark_config"], exported["dflash_config"]):
        assert payload["block_size"] == 16
        assert payload["num_anchors"] == 129
    assert exported["dsv4_dspark_block_size"] == 16
    assert exported["dsv4_dspark_num_anchors"] == 129
    assert exported["dflash_config"]["target_layer_ids"] == [5, 6]


def test_dsv4_from_pretrained_prefers_canonical_over_extended_aliases(
    tmp_path, caplog
) -> None:
    source = _tiny_dsv4_config().to_dict()
    source.update(
        {
            "dsv4_dspark_block_size": 99,
            "dsv4_dspark_num_anchors": 128,
            "dsv4_dspark_markov_rank": 256,
            "dsv4_dspark_markov_head_type": "gated",
            "dsv4_dspark_target_layer_ids": [2, 10, 18],
            "dsv4_dspark_num_context_layers": 3,
            "dsv4_dspark_num_target_layers": 9,
            "dsv4_dspark_target_num_hidden_layers": 9,
            "dsv4_dspark_mask_token_id": 99,
            "dsv4_dspark_hidden_size": 32,
            "dsv4_dspark_intermediate_size": 64,
            "dsv4_dspark_num_hidden_layers": 5,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(source), encoding="utf-8")

    caplog.set_level("WARNING")
    loaded = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    exported = loaded.to_dict()

    assert exported["block_size"] == 4
    assert exported["num_anchors"] == 2
    assert exported["markov_rank"] == 8
    assert exported["markov_head_type"] == "vanilla"
    assert exported["hidden_size"] == 64
    assert exported["intermediate_size"] == 128
    assert exported["num_hidden_layers"] == 2
    assert exported["dsv4_dspark_hidden_size"] == 64
    assert exported["dsv4_dspark_intermediate_size"] == 128
    assert exported["dsv4_dspark_num_hidden_layers"] == 2
    assert exported["target_layer_ids"] == [5, 6]
    assert exported["num_context_layers"] == 2
    assert exported["num_target_layers"] == 36
    assert exported["target_num_hidden_layers"] == 8
    assert exported["mask_token_id"] == 127
    assert exported["dsv4_dspark_block_size"] == 4
    assert exported["dsv4_dspark_num_anchors"] == 2
    assert exported["dsv4_dspark_markov_rank"] == 8
    assert exported["dsv4_dspark_markov_head_type"] == "vanilla"
    assert exported["dsv4_dspark_target_layer_ids"] == [5, 6]
    assert exported["dsv4_dspark_num_context_layers"] == 2
    assert exported["dsv4_dspark_num_target_layers"] == 2
    assert exported["dsv4_dspark_target_num_hidden_layers"] == 8
    assert exported["dsv4_dspark_mask_token_id"] == 127
    assert "carries conflicting" in caplog.text


def test_dsv4_direct_export_creates_runtime_variants_from_fresh_config(
    tmp_path,
) -> None:
    config = _tiny_dsv4_config(
        ce_loss_alpha=0.0,
        l1_loss_alpha=0.4,
        loss_decay_gamma=4.0,
    )
    output_dir = tmp_path / "export"

    config.save_pretrained(output_dir)

    exported = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    for nested in (
        exported,
        exported["dsv4_dspark_config"],
    ):
        assert nested["ce_loss_alpha"] == pytest.approx(0.0)
        assert nested["l1_loss_alpha"] == pytest.approx(0.4)
        assert nested["loss_decay_gamma"] == pytest.approx(4.0)
        assert nested["block_size"] == 4
        assert nested["num_anchors"] == 2
        assert nested["target_layer_ids"] == [5, 6]
        assert nested["num_context_layers"] == 2
        assert nested["target_num_hidden_layers"] == 8
        assert nested["mask_token_id"] == 127
    assert exported["dsv4_dspark_config"]["dsv4_num_heads"] == 4
    assert exported["dsv4_dspark_config"]["enable_confidence_head"] is False


# --------------------------------------------------------------------------- #
# Backend config building / normalization
# --------------------------------------------------------------------------- #


def _backend(training: dict) -> DSV4DSparkTrainerBackend:
    backend = DSV4DSparkTrainerBackend.__new__(DSV4DSparkTrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training=training)),
        model=SimpleNamespace(path="/nonexistent"),
    )
    return backend


def _target_hf_config():
    return SimpleNamespace(
        hidden_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_theta=10000.0,
    )


def _fallback_training_cfg() -> dict:
    return {
        "dsv4_dspark_hidden_size": 64,
        "dsv4_dspark_num_target_layers": 2,
        "dsv4_dspark_num_hidden_layers": 2,
        "dsv4_dspark_block_size": 4,
        "dsv4_dspark_num_anchors": 2,
        "dsv4_dspark_markov_rank": 8,
        "dsv4_dspark_mask_token_id": 127,
        "dsv4_dspark_backbone_num_heads": 4,
        "dsv4_dspark_backbone_head_dim": 16,
        "dsv4_dspark_backbone_rope_head_dim": 8,
        "dsv4_dspark_backbone_q_lora_rank": 16,
        "dsv4_dspark_backbone_o_lora_rank": 16,
        "dsv4_dspark_backbone_o_groups": 2,
        "dsv4_dspark_backbone_n_routed_experts": 4,
        "dsv4_dspark_backbone_n_activated_experts": 2,
        "dsv4_dspark_backbone_moe_inter_dim": 32,
        "dsv4_dspark_backbone_hc_mult": 2,
    }


def _released_full_state(model, n_layers=2):
    from verl_speco.tools.convert_checkpoint import convert

    state, _skipped, _n_unstacked = convert(model.state_dict(), n_layers)
    return state


def test_dsv4_fallback_config_uses_dsv4_backbone_defaults():
    backend = _backend(_fallback_training_cfg())
    config = backend._build_fallback_config(_target_hf_config())

    assert isinstance(config, DSV4DSparkConfig)
    assert config.num_context_layers == 2
    assert config.num_hidden_layers == 2
    assert config.block_size == 4
    assert config.mask_token_id == 127
    assert config.architectures == ["DSV4DSparkDraftModel"]


def test_dsv4_normalize_config_overrides_num_context_layers():
    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config()
    config.num_context_layers = 5

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.num_context_layers == 2
    assert normalized.target_layer_ids == [5, 6]


def test_dsv4_normalize_config_warns_when_checkpoint_wins_target_layer_ids(caplog):
    """M4: a checkpoint-provided target_layer_ids intentionally wins over the
    training override — but the override being dropped must be logged."""
    import logging as _logging

    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [5, 6]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config()
    # The checkpoint path already carries its own selection.
    config.target_layer_ids = [1, 3]

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        normalized = backend._normalize_dflash_config(
            config, _target_hf_config(), None, ""
        )

    # The checkpoint selection survives; the override is dropped with a warning.
    assert normalized.target_layer_ids == [1, 3]
    assert any(
        "ignoring the training override" in record.message
        and "[1, 3]" in record.message
        and "[5, 6]" in record.message
        for record in caplog.records
    )

    # Identical values must NOT warn (no spurious noise).
    config.target_layer_ids = [5, 6]
    caplog.clear()
    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        backend._normalize_dflash_config(config, _target_hf_config(), None, "")
    assert not any(
        "ignoring the training override" in r.message for r in caplog.records
    )


def test_dsv4_normalize_config_fills_target_layer_ids_from_training_default(caplog):
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [5, 6]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config()
    config.target_layer_ids = None

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")
    assert normalized.target_layer_ids == [5, 6]


def test_dsv4_normalize_checkpoint_without_target_layer_ids_uses_last_layers():
    training_cfg = _fallback_training_cfg()
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config(target_layer_ids=None)
    config._source_checkpoint_config = {}

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.target_layer_ids == [6, 7]


def test_dsv4_normalize_preserves_nested_checkpoint_target_layer_ids():
    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config(target_layer_ids=None)
    config.dflash_config = {"target_layer_ids": [0, 1]}

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.target_layer_ids == [0, 1]


def test_dsv4_normalize_nested_checkpoint_ids_beat_yaml_default(caplog):
    import logging as _logging

    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [5, 6]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config(target_layer_ids=None)
    config.dflash_config = {"target_layer_ids": [0, 1]}

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        normalized = backend._normalize_dflash_config(
            config, _target_hf_config(), None, ""
        )

    assert normalized.target_layer_ids == [0, 1]
    assert any("ignoring the training override" in record.message for record in caplog.records)


def test_dsv4_normalize_nested_checkpoint_ids_bypass_out_of_range_default():
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_num_target_layers"] = 3
    training_cfg["dsv4_dspark_target_layer_ids"] = [40, 41, 42]
    backend = _backend(training_cfg)
    target_cfg = _target_hf_config()
    target_cfg.num_hidden_layers = 40
    config = _tiny_dsv4_config(
        target_num_hidden_layers=40,
        num_context_layers=3,
        target_layer_ids=None,
    )
    config.dflash_config = {"target_layer_ids": [37, 38, 39]}

    normalized = backend._normalize_dflash_config(config, target_cfg, None, "")

    assert normalized.target_layer_ids == [37, 38, 39]


def test_dsv4_normalize_dsv4_spark_child_target_layer_ids():
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [5, 6]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config(target_layer_ids=None)
    config.dsv4_dspark_config = {"target_layer_ids": [1, 2]}

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.target_layer_ids == [1, 2]


@pytest.mark.parametrize(
    "source_key", ("aux_hidden_state_layer_ids", "eagle_aux_hidden_state_layer_ids")
)
def test_dsv4_normalize_converts_output_indexed_checkpoint_aliases(source_key):
    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config()
    config.target_layer_ids = [2, 6]  # legacy config loader lifted verbatim
    config._source_checkpoint_config = {source_key: [2, 6]}

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.target_layer_ids == [1, 5]


@pytest.mark.parametrize(
    "source_config",
    (
        {
            "target_layer_ids": [1, 5],
            "eagle_aux_hidden_state_layer_ids": [3, 7],
        },
        {
            "target_layer_ids": [1, 5],
            "dsv4_dspark_config": {"target_layer_ids": [2, 6]},
        },
    ),
)
def test_dsv4_normalize_rejects_conflicting_checkpoint_layer_ids(source_config):
    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config(target_layer_ids=[1, 5])
    config._source_checkpoint_config = source_config

    with pytest.raises(ValueError, match="conflicting checkpoint layer IDs"):
        backend._normalize_dflash_config(config, _target_hf_config(), None, "")


def test_dsv4_normalize_does_not_rewrite_explicit_training_target_layer_ids():
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [6, 7]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config()
    config.target_layer_ids = None

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")
    assert normalized.target_layer_ids == [6, 7]


def test_dsv4_normalize_rejects_out_of_range_training_default():
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [6, 8]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config()
    config.target_layer_ids = None

    with pytest.raises(ValueError, match="training default.*out of range"):
        backend._normalize_dflash_config(config, _target_hf_config(), None, "")


@pytest.mark.parametrize(
    "source_key",
    ("target_layer_ids", "dspark_target_layer_ids"),
)
def test_dsv4_normalize_still_migrates_legacy_checkpoint_target_layer_ids(
    caplog, source_key
):
    import logging as _logging

    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config()
    config.target_layer_ids = [6, 8]
    config._source_checkpoint_config = {source_key: [6, 8]}

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        normalized = backend._normalize_dflash_config(
            config, _target_hf_config(), None, ""
        )

    assert normalized.target_layer_ids == [5, 7]
    assert any(
        "migrating legacy output-index" in record.message for record in caplog.records
    )


@pytest.mark.parametrize(
    "source_key",
    ("aux_hidden_state_layer_ids", "eagle_aux_hidden_state_layer_ids"),
)
def test_dsv4_normalize_output_aliases_do_not_warn_legacy_migration(
    caplog, source_key
):
    import logging as _logging

    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config()
    config.target_layer_ids = [6, 8]
    config._source_checkpoint_config = {source_key: [6, 8]}

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        normalized = backend._normalize_dflash_config(
            config, _target_hf_config(), None, ""
        )

    assert normalized.target_layer_ids == [5, 7]
    assert not any(
        "migrating legacy output-index" in record.message for record in caplog.records
    )


def test_dsv4_normalize_rejects_out_of_range_target_layer_ids_without_migration(
    caplog,
):
    import logging as _logging

    backend = _backend(_fallback_training_cfg())
    config = _tiny_dsv4_config()
    config.target_layer_ids = [5, 9]  # 9 exceeds target_depth=8
    config._source_checkpoint_config = {"target_layer_ids": [5, 9]}

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        normalized = backend._normalize_dflash_config(
            config, _target_hf_config(), None, ""
        )

    assert normalized.target_layer_ids == [5, 9]
    assert not any(
        "migrating legacy output-index" in record.message for record in caplog.records
    )
    with pytest.raises(ValueError, match="target_layer_ids must be decoder IDs"):
        DSV4DSparkDraftModel(normalized)


def test_dsv4_normalize_migrates_checkpoint_before_override_warning(caplog):
    import logging as _logging

    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [5, 7]
    backend = _backend(training_cfg)
    config = _tiny_dsv4_config()
    config.target_layer_ids = [6, 8]  # legacy output IDs -> decoder [5, 7]
    config._source_checkpoint_config = {"target_layer_ids": [6, 8]}

    with caplog.at_level(
        _logging.WARNING, logger="verl_speco.backends.dsv4_dspark_trainer_backend"
    ):
        normalized = backend._normalize_dflash_config(
            config, _target_hf_config(), None, ""
        )

    assert normalized.target_layer_ids == [5, 7]
    messages = [record.message for record in caplog.records]
    assert any("migrating legacy output-index" in message for message in messages)
    assert not any("ignoring the training override" in message for message in messages)


def test_dsv4_fallback_training_target_layer_ids_are_not_migrated():
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [6, 7]
    backend = _backend(training_cfg)
    config = backend._build_fallback_config(_target_hf_config())

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.target_layer_ids == [6, 7]


def test_dsv4_fallback_rejects_out_of_range_target_layer_ids():
    training_cfg = _fallback_training_cfg()
    training_cfg["dsv4_dspark_target_layer_ids"] = [6, 8]
    backend = _backend(training_cfg)

    with pytest.raises(ValueError, match="out of range"):
        backend._build_fallback_config(_target_hf_config())


def test_dsv4_fallback_default_uses_last_target_layers():
    training_cfg = _fallback_training_cfg()
    backend = _backend(training_cfg)

    config = backend._build_fallback_config(_target_hf_config())

    assert config.target_layer_ids == [6, 7]


def test_dsv4_confidence_topology_reads_dsv4_keys():
    backend = _backend(
        {
            "dsv4_dspark_confidence_head_with_markov": True,
            "dsv4_dspark_confidence_head_alpha": 1.0,
            "dsv4_dspark_confidence_loss_alpha": 1.0,
            "mode": "offline",
        }
    )
    config = _tiny_dsv4_config(enable_confidence_head=False)

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.enable_confidence_head is True
    assert normalized.confidence_head_with_markov is True
    assert DSV4DSparkDraftModel(normalized).confidence_head is not None


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #


def _preprocess_model_config():
    return SimpleNamespace(
        pad_token_id=0,
        hidden_size=64,
        target_hidden_size=64,
        num_context_layers=2,
        num_target_layers=2,
    )


def test_dsv4_preprocess_splits_aux_plus_last():
    backend = _backend({"dsv4_dspark_max_window": 4})
    rows, h_dim, ctx = 8, 64, 2
    item = {
        "input_ids": torch.arange(rows),
        "hidden_states": torch.arange(
            rows * h_dim * (ctx + 1), dtype=torch.float32
        ).reshape(rows, h_dim * (ctx + 1)),
        "loss_mask": torch.tensor([0, 0, *([1] * (rows - 2))], dtype=torch.float32),
        "hidden_states_layout": "dflash_aux_plus_last",
    }

    result = backend.preprocess_individual_items(
        [item], torch.device("cpu"), _preprocess_model_config()
    )

    assert result["ids"][0].numel() == 4
    assert result["h_states"][0].shape == (4, ctx * h_dim)
    assert result["target_last_h_states"][0].shape == (4, h_dim)
    # The final hidden block must be sliced from the tail of the first cropped row.
    torch.testing.assert_close(
        result["target_last_h_states"][0][0],
        item["hidden_states"][0, ctx * h_dim : (ctx + 1) * h_dim],
        check_dtype=False,
    )


def test_dsv4_preprocess_rejects_wrong_hidden_dim():
    backend = _backend({"dsv4_dspark_max_window": 0})
    item = {
        "input_ids": torch.arange(4),
        "hidden_states": torch.randn(4, 128),
        "loss_mask": torch.ones(4),
        "hidden_states_layout": "dflash_aux_plus_last",
    }

    with pytest.raises(ValueError, match="exactly 192 hidden dims"):
        backend.preprocess_individual_items(
            [item], torch.device("cpu"), _preprocess_model_config()
        )


# --------------------------------------------------------------------------- #
# Model / training model forward-backward
# --------------------------------------------------------------------------- #


def test_dsv4_draft_model_structure():
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    state_keys = set(model.state_dict())
    assert {"fc.weight", "hidden_norm.weight", "norm.weight"}.issubset(state_keys)
    assert "hc_head.hc_fn" in state_keys
    assert any(key.startswith("layers.0.ffn.router.") for key in state_keys)
    assert model.markov_head is not None
    assert len(model.layers) == 2


def test_dsv4_compute_loss_with_concatenated_features_backward_cpu(monkeypatch):
    model = _tiny_training_model()
    backend = object.__new__(DSV4DSparkTrainerBackend)
    backend.config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(training={"dspark_l1_loss_alpha": 0.0})
        )
    )
    backend.target_lm_head = SimpleNamespace(
        fc=SimpleNamespace(weight=torch.randn(128, 64))
    )
    backend.use_ulysses_sp = False
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = torch.randn(1, 6, 128)
    batch = {
        "input_ids": input_ids,
        "hidden_states": hidden_states,
        "loss_mask": loss_mask,
        "preselected_anchor_positions": torch.tensor([[0, 2]]),
        "preselected_anchor_keep_mask": torch.ones(1, 2, dtype=torch.bool),
    }

    def fail_sample(*args, **kwargs):
        raise AssertionError("preselected anchors should bypass sampling")

    monkeypatch.setattr(DSparkTrainingModel, "_sample_anchor_positions", fail_sample)
    result = backend.compute_loss(model, batch, 0)
    loss = result["total_local_ploss"]

    assert torch.isfinite(loss)
    assert result["local_num_tokens"].item() > 0
    loss.backward()
    assert model.draft_model.fc.weight.grad is not None
    assert model.draft_model.hidden_norm.weight.grad is not None
    finite = [
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    ]
    assert finite and all(finite)


def test_dsv4_context_feature_tensor_matches_layer_list():
    torch.manual_seed(23)
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    concatenated = torch.randn(1, 6, 128)
    list_input = [
        layer.detach().clone().requires_grad_()
        for layer in concatenated.split(64, dim=-1)
    ]
    tensor_input = concatenated.detach().clone().requires_grad_()

    list_output = model.extract_context_feature(list_input)
    tensor_output = model.extract_context_feature(tensor_input)
    torch.testing.assert_close(tensor_output, list_output, atol=0, rtol=0)

    list_output.square().sum().backward()
    list_fc_grad = model.fc.weight.grad.detach().clone()
    list_norm_grad = model.hidden_norm.weight.grad.detach().clone()
    list_input_grad = torch.cat([layer.grad for layer in list_input], dim=-1)
    model.zero_grad(set_to_none=True)
    tensor_output.square().sum().backward()

    torch.testing.assert_close(tensor_input.grad, list_input_grad, atol=0, rtol=0)
    torch.testing.assert_close(model.fc.weight.grad, list_fc_grad, atol=0, rtol=0)
    torch.testing.assert_close(
        model.hidden_norm.weight.grad, list_norm_grad, atol=0, rtol=0
    )


def test_dsv4_list_path_training_forward_backward_cpu():
    model = _tiny_training_model()
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = [torch.randn(1, 6, 64), torch.randn(1, 6, 64)]
    lm_head = torch.randn(128, 64)

    loss, accuracy, loss_pp, acc_pp, count_pp, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=loss_mask,
        lm_head_weight=lm_head,
    )

    assert torch.isfinite(loss)
    assert diagnostics["ce_weighted_token_count"].item() > 0
    loss.backward()
    finite = [
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    ]
    assert finite and all(finite)


def test_dsv4_released_quantized_weights_forward_backward_cpu(tmp_path):
    from safetensors.torch import save_file

    draft = DSV4DSparkDraftModel(_tiny_dsv4_config())
    released = _released_full_state(draft)
    fc_shape = tuple(draft.fc.weight.shape)
    released["mtp.0.main_proj.weight"] = torch.ones(fc_shape, dtype=torch.float8_e4m3fn)
    released["mtp.0.main_proj.weight_scale"] = torch.full(
        (fc_shape[0], 1), 2.0, dtype=torch.float32
    )
    save_file(released, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in released}}),
        encoding="utf-8",
    )
    dsv4_weights.load_released_draft(
        draft, str(tmp_path), n_draft_layers=2, target_dtype=torch.float32
    )
    model = DSparkTrainingModel(
        draft_model=draft,
        block_size=4,
        num_anchors=2,
        l1_loss_alpha=0.0,
        distribution_loss_impl="eager",
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = [torch.randn(1, 6, 64), torch.randn(1, 6, 64)]

    loss, *_rest, _diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(128, 64),
    )

    assert torch.isfinite(loss)
    loss.backward()
    grad = draft.fc.weight.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_dsv4_markov_head_biases_logits():
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    base_logits = torch.zeros(1, 1, 4, 128)
    prev_ids = torch.tensor([[[1, 2, 3, 4]]], dtype=torch.long)
    hidden = torch.zeros(1, 1, 4, 64)
    with torch.no_grad():
        model.markov_head.markov_w1.weight.fill_(0.5)
        model.markov_head.markov_w2.weight.fill_(0.25)

    corrected = model.apply_markov_logits(
        base_logits, prev_token_ids=prev_ids, draft_hidden=hidden
    )

    assert corrected.abs().sum().item() > 0
    assert not torch.equal(corrected, base_logits)


def test_dsv4_l1_loss_requires_target_last_hidden_states():
    model = _tiny_training_model(l1_loss_alpha=0.5)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = [torch.randn(1, 5, 64), torch.randn(1, 5, 64)]

    with pytest.raises(ValueError, match="target_last_hidden_states"):
        model(
            input_ids=input_ids,
            hidden_states_list=hidden_states,
            loss_mask=loss_mask,
            lm_head_weight=torch.randn(128, 64),
            target_last_hidden_states=None,
        )


def test_dsv4_l1_loss_uses_target_last_hidden_states():
    model = _tiny_training_model(l1_loss_alpha=0.5)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = [torch.randn(1, 5, 64), torch.randn(1, 5, 64)]

    loss, *_rest, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(128, 64),
        target_last_hidden_states=torch.randn(1, 5, 64),
    )

    assert torch.isfinite(loss)
    assert diagnostics["l1_weighted_token_count"].item() > 0


# --------------------------------------------------------------------------- #
# Weight loading / key mapping / EP gate / hidden layout
# --------------------------------------------------------------------------- #


def test_dsv4_released_key_mapping():
    assert dsv4_weights.map_released_key("mtp.0.main_proj.weight") == "fc.weight"
    assert (
        dsv4_weights.map_released_key("mtp.0.main_norm.weight") == "hidden_norm.weight"
    )
    assert (
        dsv4_weights.map_released_key("mtp.1.ffn.experts.3.w2.weight")
        == "layers.1.ffn.experts.w2_idx_3"
    )
    assert dsv4_weights.map_released_key("mtp.2.hc_head_fn") == "hc_head.hc_fn"
    assert dsv4_weights.map_released_key("layers.0.foo.weight") is None
    assert dsv4_weights.map_released_key("mtp.0.ffn.gate.weight") == (
        "layers.0.ffn.router.weight"
    )


def test_dsv4_ep_disabled_by_default():
    from omegaconf import OmegaConf

    from verl_speco.backends.dsv4_ep_utils import is_ep_enabled

    config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "DSV4_DSPARK",
                    "training": {"dsv4_dspark_enable_ep": False},
                }
            }
        }
    )
    assert is_ep_enabled(config) is False
    config.rollout.drafter.training.dsv4_dspark_enable_ep = True
    assert is_ep_enabled(config) is True
    config.rollout.drafter.speculative_algorithm = "DSPARK"
    assert is_ep_enabled(config) is False


def test_dsv4_hidden_layout_resolver_uses_dsv4_keys():
    training = {"dsv4_dspark_tv_loss_alpha": 1.8}
    assert (
        oldlogprob.resolve_drafter_hidden_states_layout("DSV4_DSPARK", training)
        == "dflash_aux_plus_last"
    )
    # Zero loss coefficients keep the aux-only layout so the feature producer
    # does not need to collect the final hidden state.
    assert (
        oldlogprob.resolve_drafter_hidden_states_layout(
            "DSV4_DSPARK", {"dsv4_dspark_tv_loss_alpha": 0.0}
        )
        == "dflash_aux"
    )


def test_dsv4_forward_rejects_flex_block_mask():
    # On CUDA the DFlash mask builder returns a flex BlockMask and no dense mask;
    # the DSV4 sink attention must fail closed instead of silently dropping it.
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())

    with pytest.raises(NotImplementedError, match="dense_attention_mask"):
        model(
            draft_input_ids=torch.zeros(1, 4, dtype=torch.long),
            context_feature=torch.randn(1, 8, 64),
            draft_position_ids=torch.zeros(1, 4, dtype=torch.long),
            context_position_ids=torch.zeros(1, 8, dtype=torch.long),
            block_mask=object(),
            dense_attention_mask=None,
        )


def test_dsv4_dense_mask_bias_shape_and_values():
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    mask = torch.tensor(
        [[[[True, False, True], [False, True, True]]]], dtype=torch.bool
    )
    bias = model._mask_to_bias(mask)

    assert bias.shape == (1, 2, 3)
    assert bias.dtype == torch.float32
    assert bias[0, 0, 0].item() == 0.0
    assert bias[0, 0, 1].item() == torch.finfo(torch.float32).min
    assert bias[0, 1, 0].item() == torch.finfo(torch.float32).min

    with pytest.raises(NotImplementedError, match="per-layer mask lists"):
        model._mask_to_bias([mask])
    with pytest.raises(NotImplementedError, match="multi-head dense"):
        model._mask_to_bias(mask.repeat(1, 2, 1, 1))


def test_dsv4_dense_attention_mask_forward_backward():
    torch.manual_seed(3)
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    model.train()
    bsz, ctx, n = 1, 4, 4
    context_feature = torch.randn(bsz, ctx, 64, requires_grad=True)
    mask = torch.ones(bsz, 1, n, ctx + n, dtype=torch.bool)
    mask[0, 0, :, -1] = False
    draft_ids = torch.tensor([[1, 2, 3, 4]])
    draft_pos = torch.arange(n).unsqueeze(0)
    ctx_pos = torch.arange(ctx).unsqueeze(0)

    out = model(
        draft_ids,
        context_feature,
        draft_pos,
        ctx_pos,
        dense_attention_mask=mask,
    )
    assert out.shape == (bsz, n, 64)
    assert torch.isfinite(out).all()
    out.float().square().mean().backward()
    assert context_feature.grad is not None
    assert torch.isfinite(context_feature.grad).all()


def _available_accelerator_devices():
    devices = []
    if torch.cuda.is_available():
        devices.extend(
            torch.device(f"cuda:{index}")
            for index in range(torch.cuda.device_count())
        )
    else:
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            pass
        else:
            if torch.npu.is_available():
                devices.extend(
                    torch.device(f"npu:{index}")
                    for index in range(torch.npu.device_count())
                )
    return devices


@pytest.mark.skipif(
    len(_available_accelerator_devices()) < 2,
    reason="requires two CUDA or Ascend NPU devices",
)
def test_dsv4_forward_matches_across_accelerator_devices():
    devices = _available_accelerator_devices()[:2]
    torch.manual_seed(11)
    base = DSV4DSparkDraftModel(_tiny_dsv4_config()).eval()
    state = base.state_dict()
    bsz, ctx, n = 1, 4, 4
    context_feature = torch.randn(bsz, ctx, 64)
    draft_ids = torch.randint(0, 100, (bsz, n))
    draft_pos = torch.arange(n).unsqueeze(0)
    ctx_pos = torch.arange(ctx).unsqueeze(0)
    mask = torch.ones(bsz, 1, n, ctx + n, dtype=torch.bool)

    outputs = []
    for device in devices:
        model = DSV4DSparkDraftModel(_tiny_dsv4_config()).to(device).eval()
        model.load_state_dict(
            {key: value.to(device) for key, value in state.items()}
        )
        with torch.no_grad():
            output = model(
                draft_ids.to(device),
                context_feature.to(device),
                draft_pos.to(device),
                ctx_pos.to(device),
                dense_attention_mask=mask.to(device),
            )
        outputs.append(output.cpu())
    torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-3, atol=1e-3)


def test_dsv4_config_maps_noise_token_to_mask_token():
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 130000,
            "dspark_noise_token_id": 128799,
        }
    )
    assert config.mask_token_id == 128799


@pytest.mark.parametrize("bad_ids", [[True], [1.5], [float("inf")]])
def test_dsv4_rejects_non_integer_output_layer_ids(bad_ids):
    with pytest.raises(ValueError, match="must contain only integers"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(
            {"dsv4_dspark_config": {"aux_hidden_state_layer_ids": bad_ids}}
        )


@pytest.mark.parametrize(
    "key", ("aux_hidden_state_layer_ids", "eagle_aux_hidden_state_layer_ids")
)
def test_dsv4_config_lifts_output_indexed_layer_ids(key):
    config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 130000,
            key: [41, 42, 43],
        }
    )
    assert config.target_layer_ids == [40, 41, 42]
    if key == "aux_hidden_state_layer_ids":
        assert config.to_dict()["aux_hidden_state_layer_ids"] == [41, 42, 43]


@pytest.mark.parametrize(
    "overrides",
    (
        {
            "target_layer_ids": [1, 5],
            "eagle_aux_hidden_state_layer_ids": [3, 7],
        },
        {
            "target_layer_ids": [1, 5],
            "dsv4_dspark_config": {"target_layer_ids": [2, 6]},
        },
    ),
)
def test_dsv4_config_rejects_conflicting_layer_ids(overrides):
    released = _released_dsv4_config_dict()
    released.pop("dspark_target_layer_ids", None)
    released.update(overrides)

    with pytest.raises(ValueError, match="conflicting checkpoint layer IDs"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(released)


def test_dsv4_fallback_config_requires_mask_token_id():
    training = _fallback_training_cfg()
    training.pop("dsv4_dspark_mask_token_id")
    backend = _backend(training)

    with pytest.raises(ValueError, match="dsv4_dspark_mask_token_id"):
        backend._build_fallback_config(_target_hf_config())


def test_dsv4_normalize_applies_training_mask_token_id():
    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_mask_token_id"] = 12345
    backend = _backend(training)
    config = _tiny_dsv4_config(mask_token_id=127)

    normalized = backend._normalize_dflash_config(config, _target_hf_config(), None, "")

    assert normalized.mask_token_id == 12345


def test_dsv4_ep_active_requires_multi_rank_process_group():
    # A single-rank run cannot slice experts: EP is treated as inactive there
    # (full expert set, torch reference path) instead of failing at build time.
    from verl_speco.backends.dsv4_ep_utils import is_ep_active

    config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                speculative_algorithm="DSV4_DSPARK",
                training=SimpleNamespace(dsv4_dspark_enable_ep=True),
            )
        )
    )
    # No process group in this test process -> EP inactive despite the config.
    assert is_ep_active(config) is False


def test_dsv4_ep_enabled_supports_namespace_configs():
    from verl_speco.backends.dsv4_ep_utils import is_ep_enabled

    config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                speculative_algorithm="DSV4_DSPARK",
                training=SimpleNamespace(dsv4_dspark_enable_ep=True),
            )
        )
    )
    assert is_ep_enabled(config) is True
    config.rollout.drafter.speculative_algorithm = "DFLASH"
    assert is_ep_enabled(config) is False


def test_dsv4_ep_setup_keeps_router_rank_independent():
    from verl_speco.backends.dsv4_ep_utils import _finish_ep_setup

    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    router = model.layers[0].ffn.router
    bias_before = router.bias.detach().clone()

    _finish_ep_setup(model, rank=1, log_prefix="test")

    # EP setup must not install rank-local routing state: training then uses the
    # same routing function as the exported checkpoint.
    for module in model.modules():
        candidate = getattr(module, "router", None)
        if candidate is not None:
            assert getattr(candidate, "_ep_rank_bias", None) is None
    torch.testing.assert_close(router.bias, bias_before)


def test_dsv4_router_balance_skips_loaded_bias(monkeypatch):
    monkeypatch.setenv("DSPARK_MOE_BALANCE", "1")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    router = model.layers[0].ffn.router
    with torch.no_grad():
        router.bias.fill_(3.0)

    router.update_load_balance_bias()

    # A loaded (or resumed) bias already encodes load balance; it must not be
    # perturbed again.
    torch.testing.assert_close(router.bias, torch.full_like(router.bias, 3.0))
    assert router._bias_initialized is True


def test_dsv4_router_balance_init_is_rank_independent(monkeypatch):
    monkeypatch.setenv("DSPARK_MOE_BALANCE", "1")
    first = DSV4DSparkDraftModel(_tiny_dsv4_config())
    second = DSV4DSparkDraftModel(_tiny_dsv4_config())
    router_a = first.layers[0].ffn.router
    router_b = second.layers[0].ffn.router
    with torch.no_grad():
        router_a.bias.zero_()
        router_b.bias.zero_()

    # Different ambient RNG states must still produce the same initial bias:
    # every EP rank has to train (and export) the same routing state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        router_a.update_load_balance_bias()
        torch.manual_seed(9999)
        router_b.update_load_balance_bias()

    torch.testing.assert_close(router_a.bias, router_b.bias)
    assert torch.count_nonzero(router_a.bias).item() > 0


def test_dsv4_load_embedding_handles_multiple_index_and_nested_key(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    embed = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64)
    key = "model.language_model.embed_tokens.weight"
    safetensors_torch.save_file({key: embed}, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors"}}), encoding="utf-8"
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight_scale": "a.safetensors"}}),
        encoding="utf-8",
    )

    model.load_embedding(str(tmp_path))

    torch.testing.assert_close(
        model.embed_tokens.weight, embed.to(model.embed_tokens.weight.dtype)
    )


def test_dsv4_load_embedding_falls_back_to_top_level_embed_weight(tmp_path):
    """ModelSlim/W8A8 targets expose ``embed.weight`` instead of ``embed_tokens``."""

    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    embed = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64)
    # A decoy with the same suffix must never be picked by the fallback.
    decoy = torch.full_like(embed, -1)
    safetensors_torch.save_file(
        {"embed.weight": embed, "mtp.0.embed.weight": decoy},
        str(tmp_path / "a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.embed.weight": "a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    model.load_embedding(str(tmp_path))

    torch.testing.assert_close(
        model.embed_tokens.weight, embed.to(model.embed_tokens.weight.dtype)
    )


def test_dsv4_load_embedding_rejects_ambiguous_top_level_aliases(tmp_path):
    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    embed = torch.zeros(128, 64)
    safetensors_torch.save_file(
        {"embed.weight": embed, "model.embed.weight": embed.clone()},
        str(tmp_path / "a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "model.embed.weight": "a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="top-level candidates"):
        model.load_embedding(str(tmp_path))


def test_dsv4_load_embedding_rejects_multiple_embed_tokens_before_fallback(tmp_path):
    """An ambiguous ``embed_tokens`` set must not silently use ``embed.weight``."""

    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    embed = torch.zeros(128, 64)
    safetensors_torch.save_file(
        {
            "alpha.embed_tokens.weight": embed,
            "beta.embed_tokens.weight": embed.clone(),
            "embed.weight": embed.clone(),
        },
        str(tmp_path / "a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "alpha.embed_tokens.weight": "a.safetensors",
                    "beta.embed_tokens.weight": "a.safetensors",
                    "embed.weight": "a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="embedding candidates"):
        model.load_embedding(str(tmp_path))


@pytest.mark.parametrize("key", ["embed.weight", "model.embed_tokens.weight"])
def test_dsv4_load_embedding_rejects_alias_with_distinct_shards(tmp_path, key):
    """The same alias in two indexes must not silently pick the first shard."""

    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    safetensors_torch.save_file(
        {key: torch.zeros(128, 64)}, str(tmp_path / "a.safetensors")
    )
    safetensors_torch.save_file(
        {key: torch.ones(128, 64)}, str(tmp_path / "b.safetensors")
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors"}}), encoding="utf-8"
    )
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "b.safetensors"}}), encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="multiple distinct shards"):
        model.load_embedding(str(tmp_path))


@pytest.mark.parametrize("key", ["embed.weight", "model.embed_tokens.weight"])
def test_dsv4_load_embedding_accepts_alias_with_one_shard_across_indexes(tmp_path, key):
    """Repeating an alias is fine when every index points at the same shard."""

    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    embed = torch.arange(128 * 64, dtype=torch.float32).reshape(128, 64)
    safetensors_torch.save_file({key: embed}, str(tmp_path / "a.safetensors"))
    # One index spells the same shard with a leading ``./``; normalization
    # must merge it with the bare filename instead of reporting a conflict.
    index_shards = {
        "model.safetensors.index.json": "a.safetensors",
        "quant_model_weights.safetensors.index.json": "./a.safetensors",
    }
    for index_name, shard in index_shards.items():
        (tmp_path / index_name).write_text(
            json.dumps({"weight_map": {key: shard}}), encoding="utf-8"
        )

    model.load_embedding(str(tmp_path))

    torch.testing.assert_close(
        model.embed_tokens.weight, embed.to(model.embed_tokens.weight.dtype)
    )


def test_dsv4_training_cfg_view_maps_dspark_keys():
    view = dsv4_backend._DSV4TrainingCfgView(
        {
            "dsv4_dspark_confidence_head_alpha": 0.7,
            "mode": "offline",
        }
    )
    assert view.get("dspark_confidence_head_alpha") == 0.7
    assert view.get("mode") == "offline"
    # Missing dsv4 keys fall back to the shared spelling.
    assert view.get("dspark_missing_key", "default") == "default"


def test_dsv4_standalone_export_writes_dsv4_dspark_config(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    config = _tiny_dsv4_config(num_context_layers=3, target_layer_ids=[40, 41, 42])
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(config.to_dict()), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(
        json.dumps(config.to_dict()), encoding="utf-8"
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [40, 41, 42]},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    assert runtime_config["speco_training_model_type"] == "dsv4_dspark"
    # Decoder ids [40, 41, 42] -> vLLM output ids [41, 42, 43].
    assert runtime_config["target_layer_ids"] == [40, 41, 42]
    assert runtime_config["dspark_target_layer_ids"] == [40, 41, 42]
    assert runtime_config["eagle_aux_hidden_state_layer_ids"] == [41, 42, 43]
    # The DSV4 backbone knobs are exported under the ``dsv4_dspark_config`` child.
    assert runtime_config["dsv4_dspark_config"]["dsv4_num_heads"] == 4
    assert runtime_config["dsv4_dspark_config"]["target_layer_ids"] == [40, 41, 42]


@pytest.mark.parametrize(
    "source_layers",
    (
        {},
        {"dspark_target_layer_ids": [0, 1]},
    ),
)
def test_dsv4_standalone_export_syncs_top_level_dspark_target_layer_ids(
    tmp_path, source_layers
):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    training_config = _tiny_dsv4_config(
        num_context_layers=2, target_layer_ids=[1, 5]
    )
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config.to_dict()), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v4",
                "hidden_size": 64,
                "num_hidden_layers": 8,
                **source_layers,
            }
        ),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [1, 5]},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    assert runtime_config["dspark_target_layer_ids"] == [1, 5]
    assert runtime_config["target_layer_ids"] == [1, 5]
    assert runtime_config["eagle_aux_hidden_state_layer_ids"] == [2, 6]


def test_dsv4_standalone_export_syncs_effective_rope_overrides(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    training_config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(
            rope_parameters={
                "rope_theta": 1_000_000.0,
                "rope_type": "yarn",
                "factor": 8,
                "original_max_position_embeddings": 32768,
            },
            dsv4_rope_theta=2_000_000.0,
            dsv4_rope_factor=4,
            dsv4_original_seq_len=1024,
            dsv4_beta_fast=8,
            dsv4_beta_slow=0.5,
        )
    )
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config.to_dict()), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(
        json.dumps(
            _released_dsv4_config_dict(
                rope_parameters={
                    "rope_theta": 1_000_000.0,
                    "rope_type": "yarn",
                    "factor": 8,
                    "original_max_position_embeddings": 32768,
                },
                dsv4_rope_theta=1_000_000.0,
                dsv4_rope_factor=8,
                dsv4_original_seq_len=32768,
            )
        ),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [6, 7]},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    assert runtime_config["rope_theta"] == 2_000_000.0
    for key in ("rope_parameters", "rope_scaling"):
        scaling = runtime_config[key]
        assert scaling["rope_type"] == "yarn"
        assert scaling["factor"] == 4
        assert scaling["original_max_position_embeddings"] == 1024
        assert scaling["beta_fast"] == 8
        assert scaling["beta_slow"] == 0.5
    assert runtime_config["rope_parameters"]["rope_theta"] == 2_000_000.0
    assert runtime_config["dsv4_rope_factor"] == 4
    assert runtime_config["dsv4_dspark_config"]["dsv4_rope_factor"] == 4

    reloaded = DSV4DSparkConfig.from_dsv4_dspark_dict(runtime_config)
    assert reloaded.dsv4_rope_theta == 2_000_000.0
    assert reloaded.dsv4_rope_factor == 4
    assert reloaded.dsv4_original_seq_len == 1024
    assert reloaded.dsv4_beta_fast == 8
    assert reloaded.dsv4_beta_slow == 0.5


def test_dsv4_standalone_export_rejects_nested_v5_main_compress_rope(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    training_config = _tiny_dsv4_config(
        num_context_layers=2, target_layer_ids=[1, 5]
    )
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config.to_dict()), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(
        json.dumps(
            _released_dsv4_config_dict(
                rope_parameters={
                    "main": {"rope_type": "default", "rope_theta": 10000.0},
                    "compress": {
                        "rope_type": "yarn",
                        "rope_theta": 1000000.0,
                        "factor": 8,
                        "original_max_position_embeddings": 32768,
                    },
                }
            )
        ),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [1, 5]},
                )
            )
        ),
    )

    with pytest.raises(ValueError, match="unsupported nested main/compress"):
        _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))


def test_dsv4_standalone_export_preserves_default_rope_type(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    training_config = DSV4DSparkConfig.from_dsv4_dspark_dict(
        _released_dsv4_config_dict(
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0}
        )
    )
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config.to_dict()), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(
        json.dumps(
            _released_dsv4_config_dict(
                rope_parameters={
                    "rope_type": "yarn",
                    "rope_theta": 1_000_000.0,
                    "factor": 8,
                    "original_max_position_embeddings": 32768,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                    "attention_factor": 1.0,
                    "extrapolation_factor": 1.0,
                }
            )
        ),
        encoding="utf-8",
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [6, 7]},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    assert "rope_scaling" not in runtime_config
    assert runtime_config["rope_parameters"] == {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
    }
    reloaded = DSV4DSparkConfig.from_dsv4_dspark_dict(runtime_config)
    assert reloaded.dsv4_original_seq_len == 0
    assert reloaded.dsv4_rope_factor == 1.0


def test_dsv4_standalone_export_normalizes_null_norm_topk_prob(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    config = _tiny_dsv4_config(num_context_layers=3, target_layer_ids=[40, 41, 42])
    raw_config = config.to_dict()
    raw_config["norm_topk_prob"] = None
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(raw_config), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(raw_config), encoding="utf-8")
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={"dsv4_dspark_target_layer_ids": [40, 41, 42]},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    # Pinned vLLM-Ascend calls int(norm_topk_prob); never export null.
    assert runtime_config["norm_topk_prob"] is True
    # Serving reads the standard field; it must be filled from training when
    # the source config only carried the internal dsv4_score_func spelling.
    assert runtime_config["scoring_func"] == "sqrtsoftplus"
    assert runtime_config["dsv4_score_func"] == "sqrtsoftplus"
    assert runtime_config["dsv4_dspark_config"]["dsv4_score_func"] == "sqrtsoftplus"


def test_dsv4_standalone_export_fills_scoring_func_when_source_missing(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    config = _tiny_dsv4_config(dsv4_score_func="sigmoid", norm_topk_prob=False)
    raw_config = config.to_dict()
    raw_config.pop("scoring_func", None)
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(raw_config), encoding="utf-8"
    )
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(tmp_path / "missing_source"),
                    training={},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    # The source runtime config is unavailable, so serving must inherit the
    # scoring function actually used during training.
    assert runtime_config["scoring_func"] == "sigmoid"
    assert runtime_config["dsv4_score_func"] == "sigmoid"
    assert runtime_config["dsv4_dspark_config"]["dsv4_score_func"] == "sigmoid"
    assert runtime_config["norm_topk_prob"] is False


def test_dsv4_standalone_export_uses_training_routing_settings(tmp_path, caplog):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    training_config = _tiny_dsv4_config(
        dsv4_score_func="sigmoid", norm_topk_prob=False
    ).to_dict()
    training_config.pop("scoring_func", None)
    source_config = dict(training_config)
    source_config["scoring_func"] = "softmax"
    source_config["norm_topk_prob"] = True
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(source_config), encoding="utf-8")
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={},
                )
            )
        ),
    )

    with caplog.at_level(logging.WARNING):
        _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    # The saved weights were trained with the training config; source routing
    # fields must not override it. The internal alias is aligned as well.
    assert runtime_config["scoring_func"] == "sigmoid"
    assert runtime_config["dsv4_score_func"] == "sigmoid"
    assert runtime_config["dsv4_dspark_config"]["dsv4_score_func"] == "sigmoid"
    assert runtime_config["norm_topk_prob"] is False
    assert "source scoring_func" in caplog.text
    assert "source norm_topk_prob" in caplog.text


def test_dsv4_standalone_export_uses_training_norm_when_source_omits_it(tmp_path):
    from verl_speco.trainer.draft_training_loop import (
        _rewrite_standalone_block_runtime_config,
    )

    training_config = _tiny_dsv4_config(
        dsv4_score_func="sigmoid", norm_topk_prob=False
    ).to_dict()
    training_config.pop("scoring_func", None)
    source_config = {"scoring_func": "sigmoid"}
    checkpoint_dir = tmp_path / "draft_step_5"
    checkpoint_dir.mkdir()
    (checkpoint_dir / "config.json").write_text(
        json.dumps(training_config), encoding="utf-8"
    )
    source_dir = tmp_path / "source_dsv4"
    source_dir.mkdir()
    (source_dir / "config.json").write_text(json.dumps(source_config), encoding="utf-8")
    trainer = SimpleNamespace(
        backend=SimpleNamespace(model_type="dsv4_dspark"),
        config=SimpleNamespace(
            rollout=SimpleNamespace(
                drafter=SimpleNamespace(
                    model_path=str(source_dir),
                    training={},
                )
            )
        ),
    )

    _rewrite_standalone_block_runtime_config(trainer, str(checkpoint_dir))

    runtime_config = json.loads(
        (checkpoint_dir / "config.json").read_text(encoding="utf-8")
    )
    # The source omits norm_topk_prob; the exported value must still match the
    # training Router instead of defaulting to true.
    assert runtime_config["norm_topk_prob"] is False
    assert runtime_config["scoring_func"] == "sigmoid"


def test_dsv4_confidence_head_detected_in_mtp_namespaced_state():
    backend = _backend({"mode": "offline"})
    config = _tiny_dsv4_config(enable_confidence_head=False)
    # Released keys are ``mtp.*``; the resolver must still see the confidence head.
    normalized_state = {
        "mtp.0.confidence_head.proj.weight": torch.zeros(1, 64 + 8),
        "mtp.0.confidence_head.proj.bias": torch.zeros(1),
    }

    normalized = backend._normalize_dflash_config(
        config, _target_hf_config(), normalized_state, "checkpoint"
    )

    assert normalized.enable_confidence_head is True
    model = DSV4DSparkDraftModel(normalized)
    assert model.confidence_head is not None
    assert model.confidence_head.proj.in_features == 64 + 8


def test_dsv4_routed_expert_count_rejects_training_checkpoint_mismatch():
    from verl_speco.backends.dsv4_ep_utils import resolve_routed_expert_count

    config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                training={"dsv4_dspark_backbone_n_routed_experts": 256}
            )
        )
    )
    drafter_config = SimpleNamespace(dsv4_n_routed_experts=128)

    with pytest.raises(ValueError, match="routed-expert mismatch"):
        resolve_routed_expert_count(config, drafter_config)


def test_dsv4_routed_expert_count_prefers_checkpoint_when_config_absent():
    from verl_speco.backends.dsv4_ep_utils import resolve_routed_expert_count

    config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    drafter_config = SimpleNamespace(dsv4_n_routed_experts=128)

    assert resolve_routed_expert_count(config, drafter_config) == 128


def test_dsv4_ensure_ep_divisible():
    from verl_speco.backends.dsv4_ep_utils import ensure_ep_divisible

    assert ensure_ep_divisible(256, 8) == 32
    with pytest.raises(ValueError, match="divisible"):
        ensure_ep_divisible(256, 6)


def test_dsv4_draft_depth_comes_from_training_config_not_checkpoint():
    # The released checkpoint config's num_hidden_layers is the TARGET depth
    # (e.g. 43); the draft depth must come from the training config.
    backend = _backend({"dsv4_dspark_num_hidden_layers": 3})
    assert backend._resolve_draft_depth(backend.config.rollout.drafter.training) == 3
    backend4 = _backend({"dsv4_dspark_num_hidden_layers": 4})
    assert backend4._resolve_draft_depth(backend4.config.rollout.drafter.training) == 4


def test_dsv4_from_pretrained_consumes_target_style_draft_config(tmp_path):
    # Mirrors the released DeepSeek-V4-Flash DSpark config: a TARGET config
    # (deepseek_v4, 43 layers) plus a dspark_*/hc_* draft section.
    cfg = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "num_hidden_layers": 43,
        "hidden_size": 4096,
        "num_attention_heads": 64,
        "vocab_size": 129280,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [40, 41, 42],
        "dspark_markov_rank": 256,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    # Draft-section keys are consumed.
    assert config.target_layer_ids == [40, 41, 42]
    assert config.mask_token_id == 128799
    assert config.block_size == 5
    assert config.markov_rank == 256
    assert config.dsv4_hc_mult == 4
    assert config.dsv4_hc_sinkhorn_iters == 20
    assert config.dsv4_hc_eps == pytest.approx(1e-6)
    # The target depth is NOT used as the draft depth (training config does).
    assert config.num_hidden_layers == 43


def test_dsv4_preprocess_rejects_aux_only_when_target_hidden_required():
    backend = _backend({"dsv4_dspark_max_window": 0, "dsv4_dspark_tv_loss_alpha": 1.8})
    item = {
        "input_ids": torch.arange(4),
        "hidden_states": torch.randn(4, 128),
        "loss_mask": torch.ones(4),
        "hidden_states_layout": "dflash_aux",
    }

    with pytest.raises(ValueError, match="target-hidden losses"):
        backend.preprocess_individual_items(
            [item], torch.device("cpu"), _preprocess_model_config()
        )


def test_dsv4_normalize_accepts_biasless_confidence_head():
    backend = _backend({"mode": "offline"})
    config = _tiny_dsv4_config(enable_confidence_head=False)
    # Released DSV4 confidence head has only the weight (no bias key).
    state = {"mtp.1.confidence_head.proj.weight": torch.zeros(1, 64 + 8)}

    normalized = backend._normalize_dflash_config(
        config, _target_hf_config(), state, "checkpoint"
    )

    assert normalized.enable_confidence_head is True
    model = DSV4DSparkDraftModel(normalized)
    assert model.confidence_head is not None


def test_dsv4_normalize_ignores_out_of_range_confidence_stage():
    backend = _backend({"mode": "offline"})
    config = _tiny_dsv4_config(enable_confidence_head=False)
    state = {
        "mtp.2.confidence_head.proj.weight": torch.zeros(1, 64),
        "mtp.1.confidence_head.proj.weight": torch.zeros(1, 64 + 8),
    }

    normalized = backend._normalize_dflash_config(
        config, _target_hf_config(), state, "checkpoint"
    )

    assert normalized.enable_confidence_head is True
    assert normalized.confidence_head_with_markov is True
    model = DSV4DSparkDraftModel(normalized)
    assert model.confidence_head.proj.in_features == 64 + 8


def test_dsv4_normalize_out_of_range_only_confidence_stage_is_ignored():
    backend = _backend({"mode": "offline"})
    config = _tiny_dsv4_config(enable_confidence_head=False)
    state = {"mtp.2.confidence_head.proj.weight": torch.zeros(1, 64)}

    normalized = backend._normalize_dflash_config(
        config, _target_hf_config(), state, "checkpoint"
    )

    assert normalized.enable_confidence_head is False
    assert DSV4DSparkDraftModel(normalized).confidence_head is None


def test_dsv4_rebuild_freqs_preserves_device_index(monkeypatch):
    import verl_speco.models.dsv4_dspark.modeling_dsv4_dspark as dsv4_modeling

    calls = []

    def fake_precompute(dim, seqlen, *args, **kwargs):
        calls.append(kwargs.get("device", "cpu"))
        return torch.complex(
            torch.ones(seqlen, dim // 2), torch.zeros(seqlen, dim // 2)
        )

    monkeypatch.setattr(dsv4_modeling, "precompute_freqs_cis", fake_precompute)
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    calls.clear()
    fake_self = SimpleNamespace(
        _rope_dim=8,
        backbone_cfg=model.backbone_cfg,
        freqs_cis=SimpleNamespace(device=torch.device("cuda", 1)),
    )

    dsv4_modeling.DSV4DSparkDraftModel._rebuild_freqs(fake_self, 4)

    assert calls == [torch.device("cuda", 1)]
    assert tuple(fake_self.freqs_cis.shape) == (4, 4, 2)


def test_dsv4_model_freqs_use_yarn_scaling():
    from verl_speco.models.dsv4_dspark.backbone.rotary import precompute_freqs_cis

    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    bb = model.backbone_cfg
    yarn = torch.view_as_real(
        precompute_freqs_cis(
            model._rope_dim,
            bb.original_seq_len or 1,
            bb.original_seq_len,
            bb.rope_theta,
            bb.rope_factor,
            bb.beta_fast,
            bb.beta_slow,
        )
    ).contiguous()
    plain = torch.view_as_real(
        precompute_freqs_cis(
            model._rope_dim,
            bb.original_seq_len or 1,
            0,
            bb.rope_theta,
            bb.rope_factor,
            bb.beta_fast,
            bb.beta_slow,
        )
    ).contiguous()

    assert torch.allclose(model.freqs_cis, yarn)
    assert not torch.allclose(model.freqs_cis, plain)


def test_dsv4_rope_is_batch_invariant():
    # Regression: gathering the flattened positions and truncating to the first
    # ``seq_len`` rows applied batch row 0's rotation to every row.
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    model.eval()
    bsz, ctx, n = 2, 10, 8
    torch.manual_seed(0)
    ctx_feat = torch.randn(bsz, ctx, 64)
    draft_ids = torch.randint(0, 100, (bsz, n))
    # Distinct per-row draft positions (mirrors per-sample anchor sampling).
    draft_pos = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7], [20, 21, 22, 23, 24, 25, 26, 27]]
    )
    ctx_pos = torch.arange(ctx).unsqueeze(0).expand(bsz, -1).contiguous()
    mask = torch.ones(bsz, 1, n, ctx + n, dtype=torch.bool)

    with torch.no_grad():
        batched = model(
            draft_ids, ctx_feat, draft_pos, ctx_pos, dense_attention_mask=mask
        )
        solo = torch.cat(
            [
                model(
                    draft_ids[i : i + 1],
                    ctx_feat[i : i + 1],
                    draft_pos[i : i + 1],
                    ctx_pos[i : i + 1],
                    dense_attention_mask=mask[i : i + 1],
                )
                for i in range(bsz)
            ],
            dim=0,
        )
    torch.testing.assert_close(batched, solo, atol=1e-5, rtol=1e-4)


def test_dsv4_router_init_is_non_degenerate():
    # Regression: ``torch.empty`` router weights could be all-zero/garbage, making
    # every token collapse onto the first ``topk`` experts.
    torch.manual_seed(0)
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    router = model.layers[0].ffn.router
    assert router.weight.std().item() > 0
    _, indices = router(torch.randn(256, 64))
    assert set(indices.flatten().tolist()) == set(range(router.n_routed_experts))


def test_dsv4_build_model_wires_ce_target_source():
    # Regression: the DSV4 build_model dropped ``ce_target_source`` so a
    # configured target_argmax CE was silently ignored (defaulted to labels).
    training = dict(_fallback_training_cfg())
    training["ce_target_source"] = "target_argmax"
    training["dsv4_dspark_confidence_target_mode"] = "probabilistic"
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = ""
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None
    backend._skip_weight_loading = True

    model, _ = backend.build_model()

    assert model.ce_target_source == "target_argmax"
    assert model.confidence_target_mode == "probabilistic"


@pytest.mark.parametrize("skip_loading", [True, False])
def test_dsv4_random_init_pins_global_seed(skip_loading, monkeypatch):
    # Regression (P1-3): every path that constructs a randomly initialized
    # draft model must be byte-identical across ranks with diverged ambient RNG
    # states, whether explicit skip_loading or the no-checkpoint fallback path.
    monkeypatch.setattr(DSV4DSparkDraftModel, "load_embedding", lambda self, path: None)

    def _build_with_dirty_rng(seed, draws):
        backend = _backend(dict(_fallback_training_cfg()))
        backend.config.rollout.drafter.model_path = ""
        backend._get_target_hf_config = _target_hf_config
        backend._build_target_lm_head = lambda *args, **kwargs: None
        if skip_loading:
            backend._skip_weight_loading = True
        torch.manual_seed(seed)
        torch.rand(draws)  # simulate rank-specific ambient RNG consumption
        model, _ = backend.build_model()
        return model

    m1 = _build_with_dirty_rng(123, 777)
    m2 = _build_with_dirty_rng(456, 13)
    state1, state2 = m1.state_dict(), m2.state_dict()
    assert set(state1) == set(state2) and state1
    for key in state1:
        torch.testing.assert_close(state1[key], state2[key], msg=key)


@pytest.mark.parametrize("skip_loading", [True, False])
def test_dsv4_random_init_restores_process_rng_state(skip_loading, monkeypatch):
    monkeypatch.setattr(DSV4DSparkDraftModel, "load_embedding", lambda self, path: None)
    for seed in (123, 456):
        training = dict(_fallback_training_cfg())
        # Keep post-init target-head construction from consuming ambient RNG so
        # the restored draft-init RNG state can be compared exactly.
        training["ce_target_source"] = "target_argmax"
        backend = _backend(training)
        backend.config.rollout.drafter.model_path = ""
        backend._get_target_hf_config = _target_hf_config
        backend._build_target_lm_head = lambda *args, **kwargs: None
        if skip_loading:
            backend._skip_weight_loading = True
        torch.manual_seed(seed)
        torch.rand(777)
        expected_state = torch.get_rng_state()
        expected_next = torch.rand(5)
        torch.set_rng_state(expected_state)

        backend.build_model()

        assert torch.initial_seed() == seed
        assert torch.equal(torch.get_rng_state(), expected_state)
        torch.testing.assert_close(torch.rand(5), expected_next)


def test_dsv4_skip_loading_builds_real_head_for_confidence_only():
    # Regression (P2-3): a random-init run with ONLY the confidence loss set
    # still needs a real target head (the greedy confidence target reads
    # target logits); an empty placeholder made the targets garbage.
    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_confidence_loss_alpha"] = 0.2
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = ""
    backend._get_target_hf_config = _target_hf_config
    sentinel = object()
    backend._build_target_lm_head = lambda *a, **k: sentinel
    backend._skip_weight_loading = True

    _model, _ = backend.build_model()

    assert backend.target_lm_head is sentinel


@pytest.mark.parametrize(
    ("head_alpha", "loss_alpha", "expect_head", "expect_loss", "expect_target_hidden"),
    [
        (0.3, 0.0, True, False, False),
        (0.0, 0.2, True, True, True),
        (0.3, 0.2, True, True, True),
        (0.0, 0.0, False, False, False),
    ],
)
def test_dsv4_confidence_alpha_semantics(
    head_alpha, loss_alpha, expect_head, expect_loss, expect_target_hidden
):
    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_confidence_head_alpha"] = head_alpha
    training["dsv4_dspark_confidence_loss_alpha"] = loss_alpha
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = ""
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *a, **k: None
    backend._skip_weight_loading = True

    model, _ = backend.build_model()

    assert (model.draft_model.confidence_head is not None) is expect_head
    assert model.confidence_loss_enabled is expect_loss
    assert backend._preprocess_requires_target_hidden(training) is expect_target_hidden
    assert model.confidence_head_alpha == pytest.approx(
        loss_alpha if expect_loss else 0.0
    )
    if expect_head:
        assert (
            model.draft_model.confidence_head.proj.weight.requires_grad is expect_loss
        )


def test_dsv4_confidence_loss_forward_backward_cpu():
    model = _tiny_training_model(
        config_overrides={"enable_confidence_head": True},
        confidence_head_alpha=0.5,
    )
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    loss_mask = torch.ones_like(input_ids, dtype=torch.float32)
    hidden_states = [torch.randn(1, 6, 64), torch.randn(1, 6, 64)]

    loss, *_rest, diagnostics = model(
        input_ids=input_ids,
        hidden_states_list=hidden_states,
        loss_mask=loss_mask,
        lm_head_weight=torch.randn(128, 64),
        target_last_hidden_states=torch.randn(1, 6, 64),
    )

    assert torch.isfinite(loss)
    loss.backward()
    grad = model.draft_model.confidence_head.proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert diagnostics["confidence_weighted_token_count"].item() > 0


def test_dsv4_released_build_pins_unloaded_confidence_head_seed(tmp_path):
    from safetensors.torch import save_file

    base_model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    config_dict = _tiny_dsv4_config().to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    released = _released_full_state(base_model)
    save_file(released, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in released}}),
        encoding="utf-8",
    )
    training = dict(_fallback_training_cfg())
    training["mode"] = "offline"
    training["dsv4_dspark_confidence_head_alpha"] = 0.3

    def _build(seed, draws):
        backend = _backend(dict(training))
        backend.config.rollout.drafter.model_path = str(tmp_path)
        backend.config.model.path = str(tmp_path)
        backend._get_target_hf_config = _target_hf_config
        backend._build_target_lm_head = lambda *args, **kwargs: None
        torch.manual_seed(seed)
        torch.rand(draws)
        model, _ = backend.build_model()
        return model

    m1 = _build(123, 777)
    m2 = _build(456, 13)

    assert m1.draft_model.confidence_head is not None
    torch.testing.assert_close(
        m1.draft_model.confidence_head.proj.weight,
        m2.draft_model.confidence_head.proj.weight,
    )


@pytest.mark.parametrize(
    ("stage0_shard", "stage1_shard"),
    [
        ("a.safetensors", "b.safetensors"),
        ("b.safetensors", "a.safetensors"),
    ],
)
def test_dsv4_build_model_uses_loader_selected_confidence_stage(
    tmp_path, stage0_shard, stage1_shard
):
    from safetensors.torch import save_file

    base_model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    config_dict = _tiny_dsv4_config().to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    w0 = torch.full((1, 64), 3.0)
    w1 = torch.full((1, 64 + 8), 4.0)
    released = _released_full_state(base_model)
    released["mtp.0.confidence_head.proj.weight"] = w0
    save_file(released, str(tmp_path / stage0_shard))
    save_file(
        {"mtp.1.confidence_head.proj.weight": w1},
        str(tmp_path / stage1_shard),
    )
    weight_map = {key: stage0_shard for key in released}
    weight_map["mtp.1.confidence_head.proj.weight"] = stage1_shard
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    backend = _backend(_fallback_training_cfg())
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    model, _ = backend.build_model()

    draft_model = model.draft_model
    assert draft_model.confidence_head is not None
    assert draft_model.confidence_head.proj.in_features == 64 + 8
    torch.testing.assert_close(draft_model.confidence_head.proj.weight, w1)


def test_dsv4_build_model_rejects_unknown_weight_dtype(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    base_model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    config_dict = _tiny_dsv4_config().to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    save_file(
        {
            "embed.weight": base_model.embed_tokens.weight.detach().clone(),
            "mtp.0.main_proj.weight": base_model.fc.weight.detach().clone(),
        },
        str(tmp_path / "a.safetensors"),
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "embed.weight": "a.safetensors",
                    "mtp.0.main_proj.weight": "a.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_weight_dtype"] = "flop16"
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    def _fail_construct(*args, **kwargs):
        raise AssertionError("draft model was constructed before dtype validation")

    monkeypatch.setattr(dsv4_backend, "DSV4DSparkDraftModel", _fail_construct)

    with pytest.raises(ValueError, match="Unknown dsv4_dspark_weight_dtype"):
        backend.build_model()


@pytest.mark.parametrize(
    ("stage0_shard", "stage1_shard"),
    [
        ("a.safetensors", "b.safetensors"),
        ("b.safetensors", "a.safetensors"),
    ],
)
def test_dsv4_build_model_uses_loader_selected_main_proj_stage(
    tmp_path, stage0_shard, stage1_shard
):
    from safetensors.torch import save_file

    base_config = _tiny_dsv4_config()
    base_model = DSV4DSparkDraftModel(base_config)
    config_dict = base_config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    # Let num_context_layers be inferred solely from main_proj, not from
    # target_layer_ids, so the scan-order bug is observable.
    config_dict.pop("target_layer_ids", None)
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    fc_stage0 = base_model.fc.weight.detach().clone()
    fc_stage1 = torch.zeros(
        (fc_stage0.shape[0], fc_stage0.shape[1] + base_config.target_hidden_size)
    )
    released = _released_full_state(base_model)
    released["mtp.0.main_proj.weight"] = fc_stage0
    save_file(released, str(tmp_path / stage0_shard))
    save_file(
        {"mtp.1.main_proj.weight": fc_stage1},
        str(tmp_path / stage1_shard),
    )
    weight_map = {key: stage0_shard for key in released}
    weight_map["mtp.1.main_proj.weight"] = stage1_shard
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_weight_dtype"] = "float32"
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    model, _ = backend.build_model()

    draft_model = model.draft_model
    assert draft_model.config.num_context_layers == 2
    torch.testing.assert_close(draft_model.fc.weight, fc_stage0)


@pytest.mark.parametrize("prefix", ("", "draft_model."))
def test_dsv4_non_mtp_checkpoint_infers_topology_from_metadata(tmp_path, prefix):
    from safetensors.torch import save_file

    config = _tiny_dsv4_config(enable_confidence_head=True)
    base_model = DSV4DSparkDraftModel(config)
    state = {
        f"{prefix}{key}": tensor.detach().clone()
        for key, tensor in base_model.state_dict().items()
    }
    config_dict = config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    for key in (
        "target_layer_ids",
        "num_context_layers",
        "enable_confidence_head",
        "confidence_head_alpha",
        "confidence_head_with_markov",
    ):
        config_dict.pop(key, None)
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    save_file(state, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in state}}),
        encoding="utf-8",
    )
    backend = _backend(_fallback_training_cfg())
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    model, _ = backend.build_model()

    draft = model.draft_model
    assert draft.config.num_context_layers == 2
    assert draft.confidence_head is not None
    assert draft.confidence_head.proj.in_features == 64 + 8
    torch.testing.assert_close(
        draft.confidence_head.proj.weight,
        base_model.confidence_head.proj.weight,
    )


def test_dsv4_non_mtp_indexed_bin_checkpoint_skips_metadata_safe_open(tmp_path):
    base_config = _tiny_dsv4_config()
    base_model = DSV4DSparkDraftModel(base_config)
    state = {
        key: tensor.detach().clone() for key, tensor in base_model.state_dict().items()
    }
    config_dict = base_config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    torch.save(state, str(tmp_path / "pytorch_model-00001.bin"))
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {key: "pytorch_model-00001.bin" for key in state}}),
        encoding="utf-8",
    )
    backend = _backend(_fallback_training_cfg())
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    model, _ = backend.build_model()

    assert model.draft_model.fc.weight.shape == base_model.fc.weight.shape


def test_dsv4_confidence_head_policy_uses_dspark_fallback_keys():
    training = {"dspark_confidence_head_alpha": 0.3}
    backend = _backend(training)
    drafter_config = _tiny_dsv4_config(enable_confidence_head=False)
    drafter_config._source_checkpoint_config = {"enable_confidence_head": False}
    declares, requests = backend._confidence_head_policy(drafter_config, training)
    assert declares is False
    assert requests is True


def test_dsv4_load_draft_checkpoint_directly_enforces_non_mtp_validation():
    backend = _backend(_fallback_training_cfg())
    model = DSV4DSparkDraftModel(_tiny_dsv4_config())
    state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
    state.pop("layers.0.attn.attn_sink")

    with pytest.raises(ValueError, match="non-mtp checkpoint did not populate"):
        backend._load_draft_checkpoint(model, "direct-call", normalized_state=state)


def test_dsv4_temporary_rng_seed_restores_all_device_states(monkeypatch):
    class _FakeDeviceAll:
        def __init__(self):
            self.states = [object(), object()]
            self.restored = None

        def get_rng_state_all(self):
            return self.states

        def set_rng_state_all(self, states):
            self.restored = states

    fake = _FakeDeviceAll()
    monkeypatch.setattr(dsv4_backend, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(dsv4_backend, "get_torch_device", lambda: fake)
    torch.manual_seed(999)
    cpu_before = torch.get_rng_state()
    with dsv4_backend._temporary_rng_seed():
        assert torch.initial_seed() == 0xD5A4
    assert torch.equal(torch.get_rng_state(), cpu_before)
    assert fake.restored is fake.states


def test_dsv4_temporary_rng_seed_falls_back_to_single_device(monkeypatch):
    class _FakeDeviceSingle:
        def __init__(self):
            self.state = object()
            self.restored = None

        def get_rng_state_all(self):
            raise AttributeError("get_rng_state_all unavailable")

        def get_rng_state(self):
            return self.state

        def set_rng_state(self, state):
            self.restored = state

    fake = _FakeDeviceSingle()
    monkeypatch.setattr(dsv4_backend, "get_device_name", lambda: "npu")
    monkeypatch.setattr(dsv4_backend, "get_torch_device", lambda: fake)
    torch.manual_seed(7)
    cpu_before = torch.get_rng_state()
    with dsv4_backend._temporary_rng_seed():
        pass
    assert torch.equal(torch.get_rng_state(), cpu_before)
    assert fake.restored is fake.state


@pytest.mark.parametrize(
    "declaration",
    (
        {"enable_confidence_head": True},
        {"enable_confidence_head": None, "confidence_head_alpha": 1.0},
    ),
)
def test_dsv4_released_build_rejects_declared_but_missing_confidence_head(
    tmp_path, declaration
):
    from safetensors.torch import save_file

    base_config = _tiny_dsv4_config()
    base_model = DSV4DSparkDraftModel(base_config)
    config_dict = base_config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
            **declaration,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    released = _released_full_state(base_model)
    save_file(released, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in released}}),
        encoding="utf-8",
    )
    backend = _backend(_fallback_training_cfg())
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    with pytest.raises(ValueError, match="declares a confidence head"):
        backend.build_model()


def test_dsv4_non_mtp_build_rejects_incomplete_checkpoint(tmp_path):
    from safetensors.torch import save_file

    base_config = _tiny_dsv4_config()
    base_model = DSV4DSparkDraftModel(base_config)
    state = {
        key: tensor.detach().clone() for key, tensor in base_model.state_dict().items()
    }
    state.pop("layers.0.attn.attn_sink")
    config_dict = base_config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    save_file(state, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in state}}),
        encoding="utf-8",
    )
    backend = _backend(_fallback_training_cfg())
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    with pytest.raises(ValueError, match="non-mtp checkpoint did not populate"):
        backend.build_model()


def test_dsv4_non_mtp_build_rejects_declared_missing_confidence_head(tmp_path):
    from safetensors.torch import save_file

    base_config = _tiny_dsv4_config()
    base_model = DSV4DSparkDraftModel(base_config)
    state = {
        key: tensor.detach().clone() for key, tensor in base_model.state_dict().items()
    }
    config_dict = base_config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
            "enable_confidence_head": True,
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    save_file(state, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in state}}),
        encoding="utf-8",
    )
    backend = _backend(_fallback_training_cfg())
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    with pytest.raises(ValueError, match="non-mtp checkpoint did not populate"):
        backend.build_model()


def test_dsv4_non_mtp_build_allows_explicit_fresh_confidence_head(tmp_path):
    from safetensors.torch import save_file

    base_config = _tiny_dsv4_config()
    base_model = DSV4DSparkDraftModel(base_config)
    state = {
        key: tensor.detach().clone() for key, tensor in base_model.state_dict().items()
    }
    config_dict = base_config.to_dict()
    config_dict.update(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "model_type": "dsv4_dspark",
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config_dict), encoding="utf-8")
    save_file(state, str(tmp_path / "a.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "a.safetensors" for key in state}}),
        encoding="utf-8",
    )
    training = dict(_fallback_training_cfg())
    training["dsv4_dspark_confidence_head_alpha"] = 0.3
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = str(tmp_path)
    backend.config.model.path = str(tmp_path)
    backend._get_target_hf_config = _target_hf_config
    backend._build_target_lm_head = lambda *args, **kwargs: None

    model, _ = backend.build_model()

    assert model.draft_model.confidence_head is not None


def test_dsv4_build_model_persists_active_recipe_and_confidence_topology(
    tmp_path, monkeypatch
):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source = _tiny_dsv4_config().to_dict()
    source.update(
        {
            "enable_confidence_head": False,
            "confidence_head_alpha": 0.0,
            "confidence_head_with_markov": False,
            "confidence_detach_backbone": False,
            "l1_loss_alpha": 0.9,
            "ce_loss_alpha": 0.1,
            "loss_decay_gamma": 7.0,
            "dsv4_dspark_config": {
                "enable_confidence_head": False,
                "confidence_head_alpha": 0.0,
                "confidence_head_with_markov": False,
                "confidence_detach_backbone": False,
                "l1_loss_alpha": 0.9,
                "ce_loss_alpha": 0.1,
                "loss_decay_gamma": 7.0,
                "target_layer_ids": [5, 6],
            },
            "dflash_config": {
                "l1_loss_alpha": 0.9,
                "loss_decay_gamma": 7.0,
                "target_layer_ids": [5, 6],
            },
        }
    )
    (source_dir / "config.json").write_text(json.dumps(source), encoding="utf-8")
    training = dict(_fallback_training_cfg())
    training.update(
        {
            "dsv4_dspark_confidence_head_alpha": 1.0,
            "dsv4_dspark_confidence_loss_alpha": 0.25,
            "dsv4_dspark_confidence_head_with_markov": True,
            "dsv4_dspark_confidence_detach_backbone": True,
            "dsv4_dspark_l1_loss_alpha": 0.4,
            "dsv4_dspark_tv_loss_alpha": 0.2,
            "dsv4_dspark_ce_loss_alpha": 0.0,
            "dsv4_dspark_loss_decay_gamma": 4.0,
            "dsv4_dspark_block_size": 5,
            "dsv4_dspark_num_anchors": 7,
        }
    )
    backend = _backend(training)
    backend.config.rollout.drafter.model_path = str(source_dir)
    monkeypatch.setattr(backend, "_get_target_hf_config", _target_hf_config)
    monkeypatch.setattr(backend, "_build_target_lm_head", lambda *args: None)
    backend._skip_weight_loading = True

    model, drafter_config = backend.build_model()
    output_dir = tmp_path / "export"
    model.draft_model.save_pretrained(output_dir)

    exported = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    assert model.l1_loss_alpha == pytest.approx(0.5)
    assert model.ce_loss_alpha == pytest.approx(0.0)
    assert model.loss_decay_gamma == pytest.approx(4.0)
    assert model.block_size == 5
    assert model.num_anchors == 7
    assert exported["block_size"] == 5
    assert exported["num_anchors"] == 7
    assert exported["dsv4_dspark_config"]["block_size"] == 5
    assert exported["dsv4_dspark_config"]["num_anchors"] == 7
    assert drafter_config.enable_confidence_head is True
    assert drafter_config.confidence_head_with_markov is True
    assert drafter_config.confidence_detach_backbone is True
    assert drafter_config.confidence_head_alpha == pytest.approx(1.0)
    for config in (exported, exported["dsv4_dspark_config"]):
        assert config["l1_loss_alpha"] == pytest.approx(0.5)
        assert config["ce_loss_alpha"] == pytest.approx(0.0)
        assert config["loss_decay_gamma"] == pytest.approx(4.0)
        assert config["enable_confidence_head"] is True
        assert config["confidence_head_with_markov"] is True
        assert config["confidence_detach_backbone"] is True
        assert config["confidence_head_alpha"] == pytest.approx(1.0)
    assert exported["dflash_config"]["loss_decay_gamma"] == pytest.approx(4.0)
    assert exported["dflash_config"]["l1_loss_alpha"] == pytest.approx(0.5)
    assert "ce_loss_alpha" not in exported["dflash_config"]
    assert exported["dflash_config"]["target_layer_ids"] == [5, 6]


def test_dsv4_target_layer_alias_wins_over_stale_dflash_config(caplog) -> None:
    caplog.set_level("WARNING")
    loaded = DSV4DSparkConfig.from_dsv4_dspark_dict(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 130000,
            "dsv4_dspark_target_layer_ids": [1, 10, 20],
            "dflash_config": {"target_layer_ids": [2, 11, 21]},
        }
    )
    assert loaded.target_layer_ids == [1, 10, 20]
    assert "using [1, 10, 20]" in caplog.text
    target = _target_hf_config()
    target.num_hidden_layers = 32
    normalized = _backend(_fallback_training_cfg())._normalize_dflash_config(
        loaded, target, None, ""
    )
    assert normalized.target_layer_ids == [1, 10, 20]


def test_dsv4_top_level_nulls_and_fallback_detach_backbone(
    tmp_path, monkeypatch
) -> None:
    loaded = DSV4DSparkConfig.from_dsv4_dspark_dict(
        {
            "architectures": ["DSV4DSparkDraftModel"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "vocab_size": 130000,
            "block_size": None,
            "num_anchors": None,
            "confidence_head_alpha": None,
            "confidence_head_with_markov": None,
            "confidence_detach_backbone": None,
            "ce_loss_alpha": None,
            "l1_loss_alpha": None,
            "loss_decay_gamma": None,
        }
    )
    assert loaded.block_size == 7
    assert loaded.num_anchors == 512
    assert loaded.enable_confidence_head is False
    assert loaded.confidence_head_with_markov is True
    assert loaded.confidence_detach_backbone is False

    training = dict(_fallback_training_cfg())
    training.update(
        {
            "dsv4_dspark_confidence_loss_alpha": 0.25,
            "dsv4_dspark_confidence_detach_backbone": True,
        }
    )
    backend = _backend(training)
    fallback = backend._build_fallback_config(_target_hf_config())
    assert fallback.enable_confidence_head is True
    assert fallback.confidence_detach_backbone is True
    assert fallback.to_dict()["dsv4_dspark_config"]["confidence_detach_backbone"] is True

    # Variant-only confidence head declaration must still be recognized by policy.
    variant_declared = _tiny_dsv4_config(enable_confidence_head=True)
    variant_declared._source_checkpoint_config = {
        "dsv4_dspark_config": {"enable_confidence_head": True}
    }
    declares, requests = backend._confidence_head_policy(variant_declared, training)
    assert declares is True
    assert requests is True

    bad_tv = dict(_fallback_training_cfg())
    bad_tv["dsv4_dspark_tv_loss_alpha"] = -0.1
    bad_backend = _backend(bad_tv)
    bad_backend.config.rollout.drafter.model_path = str(tmp_path / "missing")
    monkeypatch.setattr(bad_backend, "_get_target_hf_config", _target_hf_config)
    with pytest.raises(ValueError, match="dsv4_dspark_tv_loss_alpha must be non-negative"):
        bad_backend.build_model()
