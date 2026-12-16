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
"""Inspect target text configuration without constructing a target model."""

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def normalize_checkpoint_fields(config, fields=None):
    """Flatten Speculators transformer fields using the training loader precedence."""
    if not isinstance(config, Mapping):
        return config
    normalized = dict(config)
    transformer = normalized.get("transformer_layer_config")
    if isinstance(transformer, Mapping):
        for key, value in transformer.items():
            if value is not None and (fields is None or key in fields):
                normalized[key] = value
        params = normalized.get("rope_parameters")
        if normalized.get("rope_theta") is None and isinstance(params, Mapping):
            if params.get("rope_theta") is not None:
                normalized["rope_theta"] = params["rope_theta"]
    return normalized


def read_field(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


@dataclass(frozen=True)
class LayerAttention:
    base_type: str
    raw_type: str | None


@dataclass(frozen=True)
class TargetAttentionProfile:
    layers: tuple[LayerAttention, ...]
    text_config: Any

    def dimension(self, name: str, index: int) -> int | None:
        """Allow a scalar or one dimension per target layer."""
        return _dimension(self.text_config, name, index, len(self.layers))


def _dimension(config, name, index, depth):
    value = read_field(config, name)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) != depth:
            raise ValueError(f"{name} must contain {depth} values")
        return value[index]
    return value


def inspect_target_attention(target_hf_config: Any) -> TargetAttentionProfile:
    text = read_field(target_hf_config, "text_config")
    if text is None:
        text = target_hf_config
    depth = read_field(text, "num_hidden_layers")
    types = read_field(text, "layer_types")
    if types is not None:
        if not isinstance(types, Sequence) or isinstance(types, (str, bytes)):
            raise ValueError("layer_types must be a sequence of layer names")
        if depth is None:
            depth = len(types)
        if len(types) != depth:
            raise ValueError(
                f"layer_types length {len(types)} != num_hidden_layers={depth}"
            )
    if type(depth) is not int or depth <= 0:
        raise ValueError(
            "Expected a positive num_hidden_layers or nonempty layer_types"
        )

    # Transformers may already have normalized legacy compress_ratios into layer_types.
    dsv4 = (
        read_field(text, "compress_ratios") is not None
        or read_field(text, "model_type") == "deepseek_v4"
    )
    labels = []
    for i in range(depth):
        raw = types[i] if types is not None else None
        if raw is not None and not isinstance(raw, str):
            raise ValueError(f"layer_types[{i}] must be a layer name, got {raw!r}")
        if dsv4:
            label = "dsv4"
        elif raw == "linear_attention":
            label = "linear"
        elif raw == "deepseek_sparse_attention":
            label = "mla"
        elif types is not None and raw not in ("full_attention", "sliding_attention"):
            label = "unknown"
        elif _dimension(text, "kv_lora_rank", i, depth) is not None:
            label = "mla"
        elif _dimension(text, "num_key_value_heads", i, depth) is not None:
            label = "gqa"
        else:
            label = "unknown"
        labels.append(LayerAttention(label, raw))
    logger.info(
        "Target model_type=%s layer_types (raw, resolved)=%s "
        "dsv4=%s has_kv_lora_rank=%s has_num_key_value_heads=%s",
        read_field(text, "model_type"),
        dict(Counter((layer.raw_type, layer.base_type) for layer in labels)),
        dsv4,
        read_field(text, "kv_lora_rank") is not None,
        read_field(text, "num_key_value_heads") is not None,
    )
    return TargetAttentionProfile(tuple(labels), text)
