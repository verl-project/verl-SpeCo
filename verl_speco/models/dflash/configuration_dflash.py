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
from typing import Any, Optional

from transformers import PretrainedConfig

from verl_speco.models.rope_config import (
    collect_rope_scaling_types,
    resolve_rope_config,
)

logger = logging.getLogger(__name__)

DEFAULT_ROPE_THETA = 10000.0

# rope_type values that need no long-context scaling beyond the base. mrope is
# a multimodal position-encoding structure, not a context-length scaling mode.
_UNSCALED_ROPE_TYPES = frozenset({"default", "", "mrope"})

# rope_type values already warned about, so a per-layer rotary build does not
# repeat the same line once per decoder layer.
_WARNED_ROPE_TYPES: set[str] = set()


def is_dspine_config(config: dict) -> bool:
    """Recognize the DSpine name and the original Qwen3-8B release before its rename."""
    architecture = config.get("architectures")
    if architecture == ["DSpineDraftModel"]:
        return True
    spec = config.get("dflash_config") or {}
    return (
        architecture == ["DFlashDraftModel"]
        and config.get("model_type") == "qwen3"
        and isinstance(spec, dict)
        and isinstance(spec.get("selected_prefix_code_bridge"), dict)
        and isinstance(spec.get("selected_prefix_last_write_refine"), dict)
    )


def _warn_once_if_scaling_is_ignored(source: Any) -> None:
    """Warn when the config asks for RoPE scaling the DFlash draft cannot apply.

    ``DFlashRotaryEmbedding`` takes only a base, so a target using yarn, linear
    or llama3 scaling gets a draft whose rotary phase diverges from it past the
    original context length. That is invisible for the same reason a defaulted
    base is, so say it once per distinct ``rope_type``. Nested layer-type blocks
    are inspected too because the selected base block does not cover the
    scaling configured on a sibling block.
    """
    for rope_type in collect_rope_scaling_types(source):
        if rope_type in _UNSCALED_ROPE_TYPES or rope_type in _WARNED_ROPE_TYPES:
            continue
        _WARNED_ROPE_TYPES.add(rope_type)
        logger.warning(
            "DFlash draft RoPE ignores rope_type=%r: the draft rotary applies the base only, "
            "so its phase diverges from a target using scaled RoPE beyond the original "
            "context length.",
            rope_type,
        )


def resolve_rope_theta(source: Any, default: float = DEFAULT_ROPE_THETA) -> float:
    """Resolve the RoPE base from a v4/v5 config, including nested rope blocks.

    transformers 5 moved the base into ``rope_parameters``; Laguna-style configs
    further nest it per layer type. Both spellings are flattened through
    :func:`verl_speco.models.rope_config.resolve_rope_config`.
    """

    _warn_once_if_scaling_is_ignored(source)
    base, _scaling = resolve_rope_config(source, default)
    return base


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
        is_causal: Optional[bool] = None,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        # Transformers can validate YaRN settings during base initialization.
        self.max_position_embeddings = max_position_embeddings
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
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
        rope_source = {
            "rope_theta": rope_theta,
            "rope_parameters": kwargs.get("rope_parameters"),
            "rope_scaling": kwargs.get("rope_scaling"),
        }
        if kwargs.get("text_config") is not None:
            rope_source["text_config"] = kwargs["text_config"]
        self.rope_theta = resolve_rope_theta(rope_source)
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
            allowed_layer_types = {"full_attention", "sliding_attention"}
            invalid = sorted(set(layer_types) - allowed_layer_types)
            if invalid:
                raise ValueError(
                    f"Unsupported layer_types {invalid}; expected a subset of "
                    f"{sorted(allowed_layer_types)}"
                )
            if "sliding_attention" in layer_types and not self.use_sliding_window:
                raise ValueError(
                    "layer_types contains sliding_attention but sliding_window is "
                    "not enabled"
                )
        self.layer_types = layer_types
        if is_causal is not None and type(is_causal) is not bool:
            raise ValueError(f"is_causal must be a bool or None, got {is_causal!r}")
        self.is_causal = is_causal
        nested_dflash_config = getattr(self, "dflash_config", None)
        if isinstance(nested_dflash_config, dict):
            nested_causal = nested_dflash_config.get("causal")
        else:
            nested_causal = getattr(nested_dflash_config, "causal", None)
        if nested_causal is not None and type(nested_causal) is not bool:
            raise ValueError(
                f"dflash_config.causal must be a bool or None, got {nested_causal!r}"
            )
        if (
            is_causal is not None
            and nested_causal is not None
            and is_causal != nested_causal
        ):
            logger.warning(
                "DFlash config has conflicting is_causal=%r and "
                "dflash_config.causal=%r; using the top-level is_causal value.",
                is_causal,
                nested_causal,
            )

    def to_dict(self) -> dict:
        """Serialize with the explicit causal override mirrored for vLLM."""
        output = super().to_dict()
        nested = output.get("dflash_config")
        nested_causal = nested.get("causal") if isinstance(nested, dict) else None
        explicit = self.is_causal if self.is_causal is not None else nested_causal
        if explicit is not None:
            if type(explicit) is not bool:
                raise ValueError(f"is_causal must be a bool or None, got {explicit!r}")
            nested = dict(nested) if isinstance(nested, dict) else {}
            nested["causal"] = explicit
            output["dflash_config"] = nested
        return output

    @classmethod
    def from_dflash_pretrained(cls, model_path: str):
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        architectures = config.get("architectures") or []
        if is_dspine_config(config):
            raise ValueError("Choose speculative_algorithm=DSPINE for this checkpoint")
        if "DFlashForCausalLM" in architectures or config.get("model_type") == "qwen3":
            config["model_type"] = cls.model_type
            config["architectures"] = ["DFlashForCausalLM"]
        return cls.from_dict(config)
