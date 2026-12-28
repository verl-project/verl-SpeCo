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
pytest.importorskip("transformers")

from transformers import LlamaConfig  # noqa: E402

from verl_speco.models.dflash import resolve_rope_theta  # noqa: E402
from verl_speco.models.rope_config import (  # noqa: E402
    is_mrope_config,
    resolve_rope_config,
    strip_mrope_config,
)


def test_resolve_rope_config_reads_v5_parameters() -> None:
    config = {
        "rope_parameters": {
            "rope_type": "linear",
            "factor": 4.0,
            "rope_theta": 1_000_000.0,
        }
    }

    base, scaling = resolve_rope_config(config)

    assert base == pytest.approx(1_000_000.0)
    assert scaling == {
        "rope_type": "linear",
        "factor": 4.0,
        "rope_theta": 1_000_000.0,
    }


def test_resolve_rope_config_top_level_theta_wins_over_v5_parameters() -> None:
    base, scaling = resolve_rope_config(
        {
            "rope_theta": 500_000.0,
            "rope_parameters": {
                "rope_type": "linear",
                "factor": 4.0,
                "rope_theta": 1_000_000.0,
            },
        }
    )

    assert base == pytest.approx(500_000.0)
    assert scaling["rope_theta"] == pytest.approx(1_000_000.0)


def test_resolve_rope_config_flattens_nested_layer_type_parameters() -> None:
    config = {
        "rope_parameters": {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 1_000_000.0,
            },
            "sliding_attention": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 500_000.0,
            },
        }
    }

    base, scaling = resolve_rope_config(config)

    assert base == pytest.approx(1_000_000.0)
    assert scaling["rope_type"] == "default"


def test_dflash_resolve_rope_theta_handles_nested_parameters() -> None:
    config = {
        "rope_parameters": {
            "sliding_attention": {"rope_theta": 2_000_000.0},
        }
    }

    assert resolve_rope_theta(config) == pytest.approx(2_000_000.0)


def test_eagle_linear_rope_passes_qwen3_base() -> None:
    from verl_speco.models.eagle.llama_eagle import LlamaAttention

    config = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        rope_scaling={"type": "linear", "factor": 2.0},
    )
    attention = LlamaAttention(config)

    assert attention.rotary_emb.base == pytest.approx(1_000_000.0)


def test_mrope_is_detected_and_stripped_from_text_only_config() -> None:
    config = {
        "rope_scaling": {
            "type": "mrope",
            "mrope_section": [16, 24, 24],
        },
        "rope_theta": 1_000_000.0,
    }

    assert is_mrope_config(config) is True
    stripped = strip_mrope_config(dict(config))

    assert "rope_scaling" not in stripped
    assert stripped["rope_theta"] == pytest.approx(1_000_000.0)


def test_eagle3_draft_config_drops_vl_mrope() -> None:
    from verl_speco.models.auto import eagle3_draft_config_from_target

    target = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=128,
        rope_parameters={
            "rope_type": "mrope",
            "mrope_section": [16, 24, 24],
            "rope_theta": 1_000_000.0,
        },
    )

    draft = eagle3_draft_config_from_target(target)
    base, _scaling = resolve_rope_config(draft)

    assert is_mrope_config(draft) is False
    assert base == pytest.approx(1_000_000.0)


def test_strip_mrope_config_synchronizes_conflicting_top_level_theta() -> None:
    config = {
        "rope_theta": 10000.0,
        "rope_parameters": {
            "rope_type": "mrope",
            "mrope_section": [16, 24, 24],
            "rope_theta": 1_000_000.0,
        },
    }

    stripped = strip_mrope_config(dict(config))

    # Top-level rope_theta remains authoritative, but the strip must not leave
    # stale nested mRoPE metadata that contradicts the resolver contract.
    assert stripped["rope_theta"] == pytest.approx(10000.0)
    assert stripped["rope_parameters"] == {
        "rope_theta": 10000.0,
        "rope_type": "default",
    }
    assert resolve_rope_config(stripped)[0] == pytest.approx(10000.0)


def test_strip_mrope_config_preserves_nested_base_without_top_level_theta() -> None:
    config = {
        "rope_parameters": {
            "full_attention": {
                "rope_type": "mrope",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            }
        }
    }

    stripped = strip_mrope_config(dict(config))

    assert stripped["rope_parameters"] == {
        "rope_theta": 1_000_000.0,
        "rope_type": "default",
    }
    assert resolve_rope_config(stripped)[0] == pytest.approx(1_000_000.0)


def test_strip_mrope_config_reads_legacy_nested_rope_theta() -> None:
    config = {
        "rope_scaling": {
            "full_attention": {
                "rope_type": "mrope",
                "mrope_section": [16, 24, 24],
                "rope_theta": 2_000_000.0,
            }
        }
    }

    stripped = strip_mrope_config(dict(config))

    assert stripped["rope_parameters"] == {
        "rope_theta": 2_000_000.0,
        "rope_type": "default",
    }
    assert resolve_rope_config(stripped)[0] == pytest.approx(2_000_000.0)


def test_peagle_config_flattens_nested_base_only_rope_blocks() -> None:
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    config = PeagleConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=128,
        rope_parameters={
            "full_attention": {"rope_theta": 1_000_000.0},
            "sliding_attention": {"rope_theta": 500_000.0},
        },
    )

    assert config.rope_theta == pytest.approx(1_000_000.0)
    assert config.rope_parameters == {
        "rope_theta": 1_000_000.0,
        "rope_type": "default",
    }
    rotary = LlamaRotaryEmbedding(config=config)
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    expected = 1.0 / (
        1_000_000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    torch.testing.assert_close(rotary.inv_freq, expected)


def test_peagle_config_strips_mrope_from_checkpoint_style_config() -> None:
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    config = PeagleConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=128,
        rope_parameters={
            "type": "mrope",
            "rope_type": "default",
            "mrope_section": [16, 24, 24],
            "rope_theta": 1_000_000.0,
        },
    )

    assert is_mrope_config(config) is False
    assert config.rope_parameters == {
        "rope_theta": 1_000_000.0,
        "rope_type": "default",
    }
    LlamaRotaryEmbedding(config=config)


def test_eagle3_draft_config_from_composite_vl_target() -> None:
    try:
        from transformers import Qwen2_5_VLConfig
    except ImportError:
        pytest.skip("transformers build has no Qwen2_5_VLConfig")

    from verl_speco.models.auto import eagle3_draft_config_from_target

    target = Qwen2_5_VLConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]},
    )

    draft = eagle3_draft_config_from_target(target)

    assert draft.target_hidden_size == 8
    assert draft.num_hidden_layers == 1
    assert is_mrope_config(draft) is False
    assert resolve_rope_config(draft)[0] == pytest.approx(1_000_000.0)


def test_peagle_backend_build_draft_config_strips_vl_mrope() -> None:
    try:
        from transformers import Qwen2_5_VLConfig
    except ImportError:
        pytest.skip("transformers build has no Qwen2_5_VLConfig")
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf

    from verl_speco.backends.peagle_trainer_backend import PEagleTrainerBackend

    target = Qwen2_5_VLConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]},
    )
    backend = object.__new__(PEagleTrainerBackend)
    backend.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "training": {
                        "peagle_num_draft_layers": 1,
                        "peagle_num_aux_hidden_states": 3,
                        "peagle_num_depths": 2,
                        "peagle_attention_backend": "sdpa",
                    }
                }
            }
        }
    )

    draft = backend._build_draft_config(None, target)

    assert draft.hidden_size == 8
    assert draft.vocab_size == 32
    assert is_mrope_config(draft) is False
    assert draft.rope_parameters == {
        "rope_theta": 1_000_000.0,
        "rope_type": "default",
    }


def test_llama_attention_detects_normalized_v5_mrope() -> None:
    import copy

    from verl_speco.models.eagle.llama_eagle import (
        LlamaAttention,
        LlamaMutiRotaryEmbedding,
    )

    config = LlamaConfig.from_dict(
        {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 32,
            "max_position_embeddings": 128,
            "rope_parameters": {
                "type": "mrope",
                "rope_type": "default",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            },
        }
    )
    before = copy.deepcopy(config.to_dict())

    attention = LlamaAttention(config)

    assert isinstance(attention.rotary_emb, LlamaMutiRotaryEmbedding)
    assert attention.rotary_emb.base == pytest.approx(1_000_000.0)
    assert attention.mrope_section == [16, 24, 24]
    assert config.to_dict() == before


def test_resolve_rope_config_skips_empty_full_attention_block() -> None:
    base, scaling = resolve_rope_config(
        {
            "rope_parameters": {
                "full_attention": {},
                "sliding_attention": {
                    "rope_type": "linear",
                    "factor": 2.0,
                    "rope_theta": 2_000_000.0,
                },
            }
        }
    )

    assert base == pytest.approx(2_000_000.0)
    assert scaling == {
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 2_000_000.0,
    }


def test_resolve_rope_config_normalizes_scaling_type() -> None:
    base, scaling = resolve_rope_config(
        {
            "rope_parameters": {
                "scaling_type": "linear",
                "factor": 2.0,
                "rope_theta": 1_000_000.0,
            }
        }
    )

    assert base == pytest.approx(1_000_000.0)
    assert scaling == {
        "scaling_type": "linear",
        "factor": 2.0,
        "rope_theta": 1_000_000.0,
        "rope_type": "linear",
    }


def test_resolve_rope_config_reads_legacy_nested_theta() -> None:
    base, scaling = resolve_rope_config(
        {"rope_scaling": {"full_attention": {"rope_theta": 2_000_000.0}}}
    )

    assert base == pytest.approx(2_000_000.0)
    assert scaling is None


def test_nested_scaling_emits_dflash_warning(caplog) -> None:
    import logging

    from verl_speco.models.dflash import configuration_dflash

    configuration_dflash._WARNED_ROPE_TYPES.clear()
    try:
        with caplog.at_level(logging.WARNING, logger=configuration_dflash.__name__):
            theta = configuration_dflash.resolve_rope_theta(
                {
                    "rope_parameters": {
                        "full_attention": {
                            "rope_type": "default",
                            "rope_theta": 1_000_000.0,
                        },
                        "sliding_attention": {
                            "rope_type": "yarn",
                            "factor": 4.0,
                            "rope_theta": 500_000.0,
                        },
                    }
                }
            )
    finally:
        configuration_dflash._WARNED_ROPE_TYPES.clear()

    assert theta == pytest.approx(1_000_000.0)
    assert "rope_type='yarn'" in caplog.text


def test_mixed_full_linear_sliding_mrope_preserves_selected_scaling() -> None:
    from verl_speco.models.eagle.llama_eagle import (
        LlamaAttention,
        LlamaLinearScalingRotaryEmbedding,
    )
    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    mixed = {
        "rope_parameters": {
            "full_attention": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 1_000_000.0,
            },
            "sliding_attention": {
                "rope_type": "mrope",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            },
        }
    }

    base, scaling = resolve_rope_config(mixed)
    assert base == pytest.approx(1_000_000.0)
    assert scaling == {
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 1_000_000.0,
    }

    stripped = strip_mrope_config(dict(mixed))
    assert stripped["rope_parameters"] == {
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 1_000_000.0,
    }

    config = LlamaConfig.from_dict(
        {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 32,
            "max_position_embeddings": 128,
            **mixed,
        }
    )
    attention = LlamaAttention(config)
    assert isinstance(attention.rotary_emb, LlamaLinearScalingRotaryEmbedding)
    assert attention.rotary_emb.scaling_factor == pytest.approx(2.0)

    peagle_config = PeagleConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=128,
        **mixed,
    )
    assert peagle_config.rope_parameters == {
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 1_000_000.0,
    }


def test_scaling_type_reaches_real_llama_and_peagle_configs() -> None:
    from verl_speco.models.eagle.llama_eagle import (
        LlamaAttention,
        LlamaLinearScalingRotaryEmbedding,
    )
    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    kwargs = {
        "rope_parameters": {
            "scaling_type": "linear",
            "factor": 2.0,
            "rope_theta": 1_000_000.0,
        }
    }
    config = LlamaConfig.from_dict(
        {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 32,
            "max_position_embeddings": 128,
            **kwargs,
        }
    )
    attention = LlamaAttention(config)
    assert isinstance(attention.rotary_emb, LlamaLinearScalingRotaryEmbedding)
    assert attention.rotary_emb.scaling_factor == pytest.approx(2.0)

    peagle_config = PeagleConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=128,
        **kwargs,
    )
    assert peagle_config.rope_parameters["rope_type"] == "linear"
    assert peagle_config.rope_parameters["factor"] == pytest.approx(2.0)


def test_dflash_config_resolves_legacy_nested_rope_scaling(caplog) -> None:
    import logging

    from verl_speco.models.dflash import DFlashConfig
    from verl_speco.models.dflash import configuration_dflash

    configuration_dflash._WARNED_ROPE_TYPES.clear()
    try:
        with caplog.at_level(logging.WARNING, logger=configuration_dflash.__name__):
            config = DFlashConfig(
                rope_scaling={
                    "full_attention": {
                        "rope_type": "linear",
                        "factor": 2.0,
                        "rope_theta": 2_000_000.0,
                    }
                }
            )
            nested_base_config = DFlashConfig(
                rope_scaling={
                    "full_attention": {"rope_theta": 3_000_000.0},
                }
            )
    finally:
        configuration_dflash._WARNED_ROPE_TYPES.clear()

    assert config.rope_theta == pytest.approx(2_000_000.0)
    assert nested_base_config.rope_theta == pytest.approx(3_000_000.0)
    assert "rope_type='linear'" in caplog.text


def test_not_mrope_scaling_type_is_not_misclassified() -> None:
    config = {
        "rope_parameters": {
            "type": "not_mrope",
            "factor": 2.0,
            "rope_theta": 1_000_000.0,
        }
    }
    assert is_mrope_config(config) is False
    assert resolve_rope_config(config)[1]["rope_type"] == "not_mrope"
    assert strip_mrope_config(dict(config)) == config
    assert is_mrope_config({"rope_parameters": {"type": "my_rope"}}) is False
    assert is_mrope_config({"rope_parameters": {"type": "m_rope"}}) is True


def test_is_mrope_config_detects_qwen36_mrope_section_without_type() -> None:
    config = {
        "rope_parameters": {
            "rope_type": "default",
            "mrope_section": [16, 24, 24],
            "rope_theta": 1_000_000.0,
        }
    }
    assert is_mrope_config(config) is True
    base, scaling = resolve_rope_config(config)
    assert base == pytest.approx(1_000_000.0)
    assert scaling["rope_type"] == "mrope"
    stripped = strip_mrope_config(dict(config))
    assert stripped["rope_parameters"] == {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
    }


def test_dflash_mrope_scaling_is_not_warned(caplog) -> None:
    import logging

    from verl_speco.models.dflash import configuration_dflash

    configs = [
        {
            "rope_parameters": {
                "type": "mrope",
                "rope_type": "default",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            }
        },
        {
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            }
        },
    ]
    configuration_dflash._WARNED_ROPE_TYPES.clear()
    try:
        with caplog.at_level(logging.WARNING, logger=configuration_dflash.__name__):
            for config in configs:
                assert configuration_dflash.resolve_rope_theta(config) == pytest.approx(
                    1_000_000.0
                )
    finally:
        configuration_dflash._WARNED_ROPE_TYPES.clear()

    assert caplog.text == ""


def test_yarn_with_mrope_section_preserves_yarn_scaling() -> None:
    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    config = {
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "mrope_section": [16, 24, 24],
            "rope_theta": 5_000_000.0,
        }
    }

    assert is_mrope_config(config) is True
    base, scaling = resolve_rope_config(config)
    assert base == pytest.approx(5_000_000.0)
    assert scaling["rope_type"] == "yarn"
    assert scaling["factor"] == pytest.approx(4.0)

    stripped = strip_mrope_config(dict(config))
    rope_parameters = stripped["rope_parameters"]
    assert rope_parameters["rope_type"] == "yarn"
    assert rope_parameters["factor"] == pytest.approx(4.0)
    assert rope_parameters["original_max_position_embeddings"] == 32768
    assert rope_parameters["rope_theta"] == pytest.approx(5_000_000.0)
    assert "mrope_section" not in rope_parameters
    assert is_mrope_config(stripped) is False

    peagle = PeagleConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        vocab_size=32,
        max_position_embeddings=128,
        **config,
    )
    assert peagle.rope_parameters["rope_type"] == "yarn"
    assert peagle.rope_parameters["factor"] == pytest.approx(4.0)
    assert "mrope_section" not in peagle.rope_parameters


def test_eagle3_from_file_strips_mrope_and_forwards_2d_positions(tmp_path) -> None:
    import json

    import torch

    from verl_speco.models.auto import AutoDraftModelConfig
    from verl_speco.models.eagle.llama_eagle import LlamaForCausalLMEagle3

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLMEagle3"],
                "attention_bias": False,
                "hidden_act": "silu",
                "hidden_size": 8,
                "intermediate_size": 16,
                "max_position_embeddings": 128,
                "model_type": "llama",
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "num_key_value_heads": 2,
                "pad_token_id": 0,
                "pretraining_tp": 1,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
                "target_hidden_size": 4,
                "vocab_size": 32,
                "rope_parameters": {
                    "rope_type": "default",
                    "mrope_section": [16, 24, 24],
                    "rope_theta": 1_000_000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = AutoDraftModelConfig.from_file(str(config_path))
    assert is_mrope_config(loaded) is False
    assert "mrope_section" not in loaded.rope_parameters

    model = LlamaForCausalLMEagle3(loaded, attention_backend="sdpa").eval()
    with torch.no_grad():
        output = model(
            input_ids=torch.tensor([[1, 2, 3, 4]]),
            hidden_states=torch.randn(1, 4, 12),
            loss_mask=torch.ones(1, 4),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
            position_ids=torch.arange(4).unsqueeze(0),
        )
    assert torch.isfinite(output["logits"][0]).all()


def test_llama_attention_mrope_ignores_rope_factor_scaling() -> None:
    from verl_speco.models.eagle.llama_eagle import (
        LlamaAttention,
        LlamaMutiRotaryEmbedding,
    )

    config = LlamaConfig.from_dict(
        {
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 32,
            "max_position_embeddings": 128,
            "rope_parameters": {
                "rope_type": "mrope",
                "mrope_section": [16, 24, 24],
                "factor": 4.0,
                "rope_theta": 1_000_000.0,
            },
        }
    )

    attention = LlamaAttention(config)

    assert isinstance(attention.rotary_emb, LlamaMutiRotaryEmbedding)
    assert attention.rotary_emb.scaling_factor == pytest.approx(1.0)


def test_is_mrope_config_uses_selected_layer_type() -> None:
    full_linear = {
        "rope_parameters": {
            "full_attention": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 1_000_000.0,
            },
            "sliding_attention": {
                "rope_type": "mrope",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            },
        }
    }
    full_mrope = {
        "rope_parameters": {
            "full_attention": {
                "rope_type": "mrope",
                "mrope_section": [16, 24, 24],
                "rope_theta": 1_000_000.0,
            },
            "sliding_attention": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 1_000_000.0,
            },
        }
    }
    assert is_mrope_config(full_linear) is False
    assert is_mrope_config(full_mrope) is True

    try:
        from transformers import Qwen2_5_VLConfig
    except ImportError:
        pytest.skip("transformers build has no Qwen2_5_VLConfig")
    target = Qwen2_5_VLConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        rope_scaling={"type": "mrope", "mrope_section": [16, 24, 24]},
    )
    assert is_mrope_config(target) is True
    assert is_mrope_config(target.get_text_config()) is True


def test_strip_mrope_config_preserves_selected_scaling_without_theta() -> None:
    config = {
        "rope_parameters": {
            "full_attention": {"rope_type": "linear", "factor": 2.0},
            "sliding_attention": {
                "rope_type": "mrope",
                "mrope_section": [1, 1, 1],
            },
        }
    }
    assert resolve_rope_config(config) == (
        10000.0,
        {"rope_type": "linear", "factor": 2.0},
    )

    stripped = strip_mrope_config(dict(config))

    assert stripped == {
        "rope_parameters": {"rope_type": "linear", "factor": 2.0}
    }
    assert resolve_rope_config(stripped) == (
        10000.0,
        {"rope_type": "linear", "factor": 2.0},
    )


def test_peagle_config_pre_resolves_rope_before_parent_init(monkeypatch) -> None:
    from transformers import LlamaConfig

    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    original_init = LlamaConfig.__init__

    def v4_like_init(self, *args, **kwargs):
        rope_scaling = kwargs.get("rope_scaling")
        if (
            isinstance(rope_scaling, dict)
            and "rope_type" not in rope_scaling
            and "type" not in rope_scaling
        ):
            raise KeyError("rope_type")
        original_init(self, *args, **kwargs)
        # Simulate transformers 4.x injecting its default top-level rope_theta.
        self.rope_theta = 10000.0

    monkeypatch.setattr(LlamaConfig, "__init__", v4_like_init)
    base_kwargs = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 1,
        "vocab_size": 32,
        "max_position_embeddings": 128,
    }

    from_parameters = PeagleConfig(
        **base_kwargs,
        rope_parameters={"rope_theta": 1_000_000.0},
    )
    assert from_parameters.rope_theta == pytest.approx(1_000_000.0)
    assert from_parameters.rope_parameters == {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
    }

    from_nested_scaling = PeagleConfig(
        **base_kwargs,
        rope_scaling={
            "full_attention": {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 2_000_000.0,
            }
        },
    )
    assert from_nested_scaling.rope_theta == pytest.approx(2_000_000.0)
    assert from_nested_scaling.rope_parameters["rope_type"] == "linear"
    assert from_nested_scaling.rope_parameters["factor"] == pytest.approx(2.0)


def test_eagle3_config_entries_pre_resolve_rope_for_v4(monkeypatch, tmp_path) -> None:
    import json

    from transformers import LlamaConfig

    from verl_speco.models.auto import (
        AutoDraftModelConfig,
        eagle3_draft_config_from_target,
    )
    from verl_speco.models.eagle.llama_eagle import LlamaAttention

    target = LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=32,
        max_position_embeddings=128,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1_000_000.0,
        },
    )
    original_init = LlamaConfig.__init__

    def v4_like_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Simulate transformers 4.x setting the constructor default when
        # rope_parameters was provided without a top-level rope_theta.
        self.rope_theta = kwargs.get("rope_theta", 10000.0)

    monkeypatch.setattr(LlamaConfig, "__init__", v4_like_init)

    draft = eagle3_draft_config_from_target(target)
    assert LlamaAttention(draft).rotary_emb.base == pytest.approx(1_000_000.0)

    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLMEagle3"],
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_hidden_layers": 1,
                "vocab_size": 32,
                "max_position_embeddings": 128,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 2_000_000.0,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = AutoDraftModelConfig.from_file(str(config_path))
    assert LlamaAttention(loaded).rotary_emb.base == pytest.approx(2_000_000.0)


def test_resolve_target_text_config_uses_get_text_config() -> None:
    from verl_speco.models.auto import resolve_target_text_config

    class DummyConfig:
        def __init__(self):
            self.inner = {"hidden_size": 8}

        def get_text_config(self):
            return self.inner

    dummy = DummyConfig()
    assert resolve_target_text_config(dummy) is dummy.inner
    assert resolve_target_text_config({"text_config": {"hidden_size": 8}}) == {
        "hidden_size": 8
    }
    assert resolve_target_text_config({"hidden_size": 8}) == {"hidden_size": 8}


def test_eagle_yarn_rope_uses_constructor_defaults_for_missing_optional_params() -> None:
    from verl_speco.models.eagle.llama_eagle import (
        LlamaAttention,
        LlamaYarnRotaryEmbedding,
    )

    config = LlamaConfig.from_dict(
        {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "max_position_embeddings": 131072,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 1_000_000.0,
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            },
        }
    )

    attention = LlamaAttention(config)
    rotary = attention.rotary_emb

    assert isinstance(rotary, LlamaYarnRotaryEmbedding)
    assert rotary.scaling_factor == pytest.approx(4.0)
    assert rotary.original_max_position_embeddings == 32768
    assert rotary.beta_fast == 32
    assert rotary.beta_slow == 1
    assert rotary.mscale == 1
    assert rotary.mscale_all_dim == 0
    assert torch.isfinite(rotary.inv_freq).all()
    assert torch.isfinite(rotary.cos_cached).all()
    assert torch.isfinite(rotary.sin_cached).all()


def test_eagle_yarn_rope_preserves_explicit_optional_params_including_zero() -> None:
    from verl_speco.models.eagle.llama_eagle import LlamaAttention

    config = LlamaConfig.from_dict(
        {
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "vocab_size": 64,
            "max_position_embeddings": 1024,
            "rope_parameters": {
                "rope_type": "yarn",
                "rope_theta": 1_000_000.0,
                "factor": 2.0,
                "original_max_position_embeddings": 512,
                "beta_fast": 16.0,
                "beta_slow": 2.0,
                "mscale": 1.5,
                "mscale_all_dim": 0.0,
            },
        }
    )

    rotary = LlamaAttention(config).rotary_emb

    assert rotary.beta_fast == pytest.approx(16.0)
    assert rotary.beta_slow == pytest.approx(2.0)
    assert rotary.mscale == pytest.approx(1.5)
    assert rotary.mscale_all_dim == pytest.approx(0.0)


def test_peagle_config_rope_fields_serialization_is_canonical() -> None:
    from verl_speco.models.peagle.configuration_peagle import PeagleConfig

    kwargs = {
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 1,
        "vocab_size": 32,
        "max_position_embeddings": 128,
    }
    linear = PeagleConfig(
        **kwargs,
        rope_parameters={
            "rope_type": "linear",
            "type": "linear",
            "scaling_type": "linear",
            "factor": 2.0,
            "rope_theta": 1_000_000.0,
        },
    )
    assert linear.rope_parameters == {
        "rope_type": "linear",
        "factor": 2.0,
        "rope_theta": 1_000_000.0,
    }
    default = PeagleConfig(
        **kwargs,
        rope_parameters={"rope_theta": 1_000_000.0},
    )
    assert default.rope_parameters == {
        "rope_type": "default",
        "rope_theta": 1_000_000.0,
    }
