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
import json
import logging
import os
from collections.abc import Mapping
from typing import Any, Optional

from transformers import PretrainedConfig

logger = logging.getLogger(__name__)

DEFAULT_ROPE_THETA = 10000.0

# rope_type values that need no scaling beyond the base.
_UNSCALED_ROPE_TYPES = frozenset({"default", ""})

# rope_type values already warned about, so a per-layer rotary build does not
# repeat the same line once per decoder layer.
_WARNED_ROPE_TYPES: set[str] = set()


def _lookup(source: Any, key: str):
    """Read ``key`` from either a mapping or a config object."""
    if source is None:
        return None
    if isinstance(source, Mapping):
        return source.get(key)
    return getattr(source, key, None)


def resolve_rope_parameters(source: Any) -> dict[str, Any]:
    """Read the current or legacy spelling of a draft's RoPE configuration."""
    parameters = _lookup(source, "rope_parameters") or _lookup(source, "rope_scaling")
    if isinstance(parameters, Mapping):
        parameters = dict(parameters)
    elif hasattr(parameters, "__dict__"):
        parameters = vars(parameters).copy()
    else:
        return {}
    if "rope_type" not in parameters and "type" in parameters:
        parameters["rope_type"] = parameters["type"]
    return parameters


def _warn_once_if_scaling_is_ignored(
    rope_parameters: dict[str, Any], *, supports_yarn: bool
) -> None:
    """Report scaling types that this draft path will not apply."""
    rope_type = rope_parameters.get("rope_type")
    if rope_type is None:
        return
    rope_type = str(rope_type)
    if (
        rope_type in _UNSCALED_ROPE_TYPES
        or rope_type in _WARNED_ROPE_TYPES
        or (rope_type == "yarn" and supports_yarn)
    ):
        return
    _WARNED_ROPE_TYPES.add(rope_type)
    logger.warning(
        "DFlash draft RoPE ignores rope_type=%r: the draft rotary applies the base only, "
        "so its phase diverges from a target using scaled RoPE beyond the original "
        "context length.",
        rope_type,
    )


def resolve_rope_theta(
    source: Any, default: float = DEFAULT_ROPE_THETA, *, supports_yarn: bool = False
) -> float:
    """Resolve the RoPE base from a config that may nest it under ``rope_parameters``.

    transformers 5 moved the RoPE base out of a top-level ``rope_theta`` and into
    a ``rope_parameters`` dict. Released DFlash-family drafter checkpoints and
    modern target configs carry only the nested spelling, so reading
    ``rope_theta`` alone silently falls back to ``default``, which is three orders
    of magnitude off for a model trained at 1e7. A top-level value still wins, so
    a config this overlay wrote itself round-trips unchanged.
    ``verl_speco.integration.sglang_patch`` bridges the same split on the serving
    side.

    Args:
        source: A config object or a raw config mapping.
        default: RoPE base to use when neither spelling carries one.
        supports_yarn: Whether the caller also applies the declared YaRN scaling.

    Returns:
        float: The resolved RoPE base.
    """
    rope_parameters = resolve_rope_parameters(source)
    _warn_once_if_scaling_is_ignored(rope_parameters, supports_yarn=supports_yarn)
    top_level = _lookup(source, "rope_theta")
    if top_level is not None:
        return float(top_level)
    nested = _lookup(rope_parameters, "rope_theta")
    if nested is not None:
        return float(nested)
    return float(default)


class DFlashConfig(PretrainedConfig):
    """Configuration for the DFlash draft model.

    DFlash consumes selected target hidden-state layers. ``num_target_layers``
    follows the upstream DFlash meaning: the total number of layers in the
    target model. ``num_context_layers`` is the number of selected target hidden
    states concatenated before the context projection.
    """

    model_type = "dflash"

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 14336,
        num_hidden_layers: int = 1,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: Optional[int] = None,
        vocab_size: int = 152064,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 32768,
        rope_theta: Optional[float] = None,
        num_target_layers: int = 36,
        num_context_layers: Optional[int] = 5,
        target_hidden_size: int = 4096,
        target_num_hidden_layers: int = 36,
        target_layer_ids: Optional[list[int]] = None,
        mask_token_id: int = 151669,
        sliding_window: Optional[int] = None,
        use_sliding_window: bool = False,
        layer_types: Optional[list[str]] = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.max_position_embeddings = max_position_embeddings
        # Keep the draft's RoPE payload for validation against its own head
        # geometry. Transformers' config initialization also normalizes RoPE.
        rope_parameters = resolve_rope_parameters(
            {
                "rope_parameters": kwargs.pop("rope_parameters", None),
                "rope_scaling": kwargs.pop("rope_scaling", None),
            }
        )
        if (
            rope_parameters.get("rope_type") == "yarn"
            and "original_max_position_embeddings" not in rope_parameters
        ):
            # Match Transformers' legacy scaling default so old configs still
            # load and save instead of failing validation.
            rope_parameters["original_max_position_embeddings"] = int(
                max_position_embeddings
            )
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.rope_parameters = rope_parameters
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        if head_dim is not None:
            self.head_dim = int(head_dim)
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        # ``modeling_dflash`` reads ``rope_theta`` directly, so keep it a plain
        # attribute, but accept the transformers-5 ``rope_parameters`` spelling
        # the released checkpoints use.
        self.rope_theta = resolve_rope_theta(
            {"rope_theta": rope_theta, "rope_parameters": self.rope_parameters},
            supports_yarn=True,
        )
        self.num_target_layers = num_target_layers
        self.num_context_layers = num_context_layers
        self.target_hidden_size = target_hidden_size
        self.target_num_hidden_layers = target_num_hidden_layers
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = mask_token_id
        self.sliding_window = (
            int(sliding_window) if sliding_window is not None else None
        )
        if self.sliding_window is not None and self.sliding_window <= 0:
            raise ValueError(
                f"sliding_window must be positive, got {self.sliding_window}"
            )
        self.use_sliding_window = bool(use_sliding_window) and (
            self.sliding_window is not None
        )
        if layer_types is not None:
            layer_types = [str(layer_type) for layer_type in layer_types]
            if len(layer_types) != int(num_hidden_layers):
                raise ValueError(
                    f"layer_types has {len(layer_types)} entries but "
                    f"num_hidden_layers={num_hidden_layers}"
                )
        self.layer_types = layer_types

    @classmethod
    def from_dflash_pretrained(cls, model_path: str):
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        architectures = config.get("architectures") or []
        if "DFlashForCausalLM" in architectures or config.get("model_type") == "qwen3":
            config["model_type"] = cls.model_type
            config["architectures"] = ["DFlashForCausalLM"]
        return cls.from_dict(config)
