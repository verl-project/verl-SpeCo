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


def test_resolve_rope_config_prefers_v5_parameters() -> None:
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
