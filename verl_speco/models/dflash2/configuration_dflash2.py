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
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import os
from typing import Any

from verl_speco.models.dflash import DFlashConfig

# Canonical DFlash2 serving keys mirrored into ``dflash_config`` on export so
# vLLM and SGLang can serve checkpoints saved by the trainer. On load,
# ``_lift_nested_dflash_config`` lifts all non-None fields from
# ``dflash_config`` (except ``_RESERVED_NESTED_KEYS``) so historical z-lab and
# RadixArk/SpecForge checkpoints keep full parity.
_NESTED_DFLASH_KEYS = (
    "block_size",
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
    "mask_token_id",
    "target_layer_ids",
)
_RESERVED_NESTED_KEYS = frozenset(
    {
        "model_type",
        "architectures",
        "dflash_config",
        "auto_map",
        "transformers_version",
    }
)
# Authoritative target-model depth fields mirrored into ``dflash_config`` by
# ``to_dict()`` must stay preserved on top-level when replacing ``dflash_config``
# unless explicitly overridden by the replacement config or kwargs.
_PRESERVED_TARGET_DEPTH_KEYS = frozenset(
    {
        "target_num_hidden_layers",
        "num_target_layers",
    }
)


class _UnsetType:
    pass


_UNSET = _UnsetType()

_DFLASH2_DEFAULTS: dict[str, Any] = {
    "block_size": 8,
    "num_anchors": 512,
    "loss_decay_gamma": 7.0,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "selector_loss_weight": 1.0,
}

# Config override keys merged before construction in ``DFlash2Config.from_dict``
# so dependent geometry (e.g. ``num_context_layers``, ``target_num_hidden_layers``)
# and ``dflash_config`` overrides are computed consistently across all entry points.
_DFLASH2_PRE_INIT_OVERRIDE_KEYS = frozenset(
    {
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "rms_norm_eps",
        "max_position_embeddings",
        "rope_theta",
        "rope_parameters",
        "rope_scaling",
        "num_target_layers",
        "num_context_layers",
        "target_hidden_size",
        "target_num_hidden_layers",
        "target_layer_ids",
        "mask_token_id",
        "sliding_window",
        "use_sliding_window",
        "layer_types",
        "tie_word_embeddings",
        "architectures",
        "model_type",
        "dflash_config",
        "has_embed_tokens",
        *_DFLASH2_DEFAULTS.keys(),
    }
)


class DFlash2Config(DFlashConfig):
    """Configuration for the DFlash2 draft model.

    DFlash2 keeps the DFlash target-context backbone and block-diffusion drafting
    and adds two modules on top (see https://inco.ai/blog/dflash2/):

    - a two-tap dynamic depthwise convolution wrapped around every attention and
      MLP sublayer, which counteracts the accuracy decay DFlash shows toward the
      end of a block;
    - a candidate selector that keeps ``selector_top_k`` candidates per block
      position and traces one coherent path through them with a low-rank
      bilinear score over adjacent candidates.

    Defaults match the released ``z-lab/Qwen3.8-27B-DFlash2`` checkpoint.
    """

    model_type = "dflash2"

    def __init__(
        self,
        *args,
        block_size: int | None | _UnsetType = _UNSET,
        num_anchors: int | None | _UnsetType = _UNSET,
        loss_decay_gamma: float | None | _UnsetType = _UNSET,
        conv_kernel_size: int | None | _UnsetType = _UNSET,
        conv_group_size: int | None | _UnsetType = _UNSET,
        selector_rank: int | None | _UnsetType = _UNSET,
        selector_top_k: int | None | _UnsetType = _UNSET,
        selector_loss_weight: float | None | _UnsetType = _UNSET,
        **kwargs,
    ):
        explicit_dflash2_args: dict[str, Any] = {
            "block_size": block_size,
            "num_anchors": num_anchors,
            "loss_decay_gamma": loss_decay_gamma,
            "conv_kernel_size": conv_kernel_size,
            "conv_group_size": conv_group_size,
            "selector_rank": selector_rank,
            "selector_top_k": selector_top_k,
            "selector_loss_weight": selector_loss_weight,
        }
        init_kwargs = dict(kwargs)
        for key, value in explicit_dflash2_args.items():
            if not isinstance(value, _UnsetType):
                init_kwargs[key] = value
        if init_kwargs.get("dflash_config") is not None:
            init_kwargs = self._lift_nested_dflash_config(init_kwargs)

        resolved_dflash2: dict[str, Any] = {}
        for key, default in _DFLASH2_DEFAULTS.items():
            raw_value = init_kwargs.pop(key, None)
            resolved_dflash2[key] = default if raw_value is None else raw_value

        architectures = init_kwargs.pop("architectures", None)
        init_kwargs.pop("model_type", None)
        super().__init__(*args, **init_kwargs)
        self.architectures = architectures or ["DFlash2DraftModel"]
        self.block_size = int(resolved_dflash2["block_size"])
        self.num_anchors = int(resolved_dflash2["num_anchors"])
        self.loss_decay_gamma = float(resolved_dflash2["loss_decay_gamma"])
        self.conv_kernel_size = int(resolved_dflash2["conv_kernel_size"])
        self.conv_group_size = int(resolved_dflash2["conv_group_size"])
        self.selector_rank = int(resolved_dflash2["selector_rank"])
        self.selector_top_k = int(resolved_dflash2["selector_top_k"])
        self.selector_loss_weight = float(resolved_dflash2["selector_loss_weight"])

    def to_dict(self):
        """Serialize with the z-lab ``dflash_config`` block alongside the flat keys.

        vLLM's DFlash2 draft reads the convolution and selector knobs strictly
        from ``dflash_config``, so a checkpoint saved by the trainer has to carry
        that block to be servable as a rollout drafter. Extra metadata present in
        historical z-lab or RadixArk/SpecForge ``dflash_config`` blocks (such as
        ``mask_token``, ``attention_mode``, ``output_multiplier``,
        ``final_logit_softcapping``, ``projector_type``, ``attention_sink_bias``,
        and ``attention_value_scale``) is preserved, and top-level values are
        mirrored back so the flat and nested views never disagree.
        """
        output = super().to_dict()
        raw_nested = output.get("dflash_config")
        nested = deepcopy(dict(raw_nested)) if isinstance(raw_nested, Mapping) else {}
        for key in list(nested):
            if key not in _RESERVED_NESTED_KEYS and output.get(key) is not None:
                nested[key] = deepcopy(output[key])
        for key in _NESTED_DFLASH_KEYS:
            if output.get(key) is not None:
                nested[key] = deepcopy(output[key])
        if nested:
            output["dflash_config"] = nested
        return output

    def to_diff_dict(self):
        """Serialize the full config so cold-start checkpoints stay self-contained.

        ``save_pretrained`` calls ``to_diff_dict``; stripping attributes that
        happen to match ``DFlash2Config`` defaults (such as ``num_hidden_layers``,
        ``rms_norm_eps``, ``block_size``, or ``dflash_config``) breaks
        downstream ``Qwen3Config`` loading once standalone export rewrites
        ``model_type`` to ``"qwen3"``.
        """
        return self.to_dict()

    @classmethod
    def _lift_nested_dflash_config(cls, config: Mapping[str, Any]) -> dict[str, Any]:
        """Lift non-None ``dflash_config`` fields to the top level when unset.

        Preserves compatibility with historical z-lab and RadixArk/SpecForge
        checkpoints whose ``dflash_config`` carries both ``_NESTED_DFLASH_KEYS``
        and additional metadata or training knobs. Non-None top-level values
        (including ``False`` or ``0``) always win, reserved identity keys are
        never overwritten, and the full nested ``dflash_config`` mapping
        (including ``None``-valued keys) is retained for export round-trips.
        """
        normalized: dict[str, Any] = dict(config)
        nested = normalized.get("dflash_config")
        if nested is None:
            return normalized
        if not isinstance(nested, Mapping):
            raise TypeError(
                "DFlash2 dflash_config must be a mapping when provided, "
                f"got {type(nested).__name__}"
            )
        nested_copy = deepcopy(dict(nested))
        normalized["dflash_config"] = nested_copy
        for key, value in nested_copy.items():
            if key in _RESERVED_NESTED_KEYS:
                continue
            if normalized.get(key) is None and value is not None:
                normalized[key] = deepcopy(value)
        return normalized

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        remaining_kwargs = dict(kwargs)
        has_dflash_config_override = "dflash_config" in remaining_kwargs
        override_dflash_config = (
            remaining_kwargs.pop("dflash_config")
            if has_dflash_config_override
            else None
        )
        if has_dflash_config_override:
            if override_dflash_config is not None and not isinstance(
                override_dflash_config, Mapping
            ):
                raise TypeError(
                    "DFlash2 dflash_config must be a mapping when provided, "
                    f"got {type(override_dflash_config).__name__}"
                )
            # Start from raw top-level keys without lifting the replaced nested
            # block, drop flat mirrors of the replaced block, and apply the
            # replacement dflash_config unless explicitly overridden in kwargs.
            merged: dict[str, Any] = dict(config_dict)
            old_nested = config_dict.get("dflash_config")
            if isinstance(old_nested, Mapping):
                for old_key, old_val in old_nested.items():
                    if (
                        old_key not in _RESERVED_NESTED_KEYS
                        and old_key not in _PRESERVED_TARGET_DEPTH_KEYS
                        and merged.get(old_key) == old_val
                    ):
                        merged.pop(old_key, None)
            merged["dflash_config"] = (
                deepcopy(dict(override_dflash_config))
                if override_dflash_config is not None
                else None
            )
            if isinstance(override_dflash_config, Mapping):
                for new_key, new_val in override_dflash_config.items():
                    if new_key in _RESERVED_NESTED_KEYS or new_val is None:
                        continue
                    if new_key not in remaining_kwargs:
                        merged[new_key] = deepcopy(new_val)
        else:
            merged = cls._lift_nested_dflash_config(config_dict)

        prev_target_depth = merged.get("target_num_hidden_layers")
        prev_num_target = merged.get("num_target_layers")
        were_equal_depth_mirrors = (
            prev_target_depth is not None
            and prev_num_target is not None
            and not isinstance(prev_target_depth, bool)
            and not isinstance(prev_num_target, bool)
            and int(prev_target_depth) == int(prev_num_target)
        )
        if has_dflash_config_override:
            # Capture pre-override depth values from the original config_dict
            # before override_dflash_config overwrote one side in ``merged``.
            orig_target_depth = config_dict.get("target_num_hidden_layers")
            orig_num_target = config_dict.get("num_target_layers")
            were_equal_depth_mirrors = (
                orig_target_depth is not None
                and orig_num_target is not None
                and not isinstance(orig_target_depth, bool)
                and not isinstance(orig_num_target, bool)
                and int(orig_target_depth) == int(orig_num_target)
            )
        override_nested_map = (
            override_dflash_config
            if has_dflash_config_override
            and isinstance(override_dflash_config, Mapping)
            else None
        )
        has_target_depth_override = remaining_kwargs.get(
            "target_num_hidden_layers"
        ) is not None or (
            override_nested_map is not None
            and override_nested_map.get("target_num_hidden_layers") is not None
        )
        has_num_target_override = remaining_kwargs.get(
            "num_target_layers"
        ) is not None or (
            override_nested_map is not None
            and override_nested_map.get("num_target_layers") is not None
        )
        touched_target_depth = "target_num_hidden_layers" in remaining_kwargs or (
            override_nested_map is not None
            and "target_num_hidden_layers" in override_nested_map
        )
        touched_num_target = "num_target_layers" in remaining_kwargs or (
            override_nested_map is not None
            and "num_target_layers" in override_nested_map
        )

        nested = merged.get("dflash_config")
        nested_keys = set(nested.keys()) if isinstance(nested, Mapping) else set()
        # Apply config overrides before ``cls(**merged)`` so dependent geometry
        # (such as ``num_context_layers`` derived from ``target_layer_ids``) is
        # computed from the final overridden values while preserving HuggingFace
        # ``return_unused_kwargs`` semantics for non-config kwargs.
        override_nested_ids = (
            override_nested_map is not None
            and "target_layer_ids" in override_nested_map
        )
        overridden_target_ids = (
            "target_layer_ids" in remaining_kwargs or override_nested_ids
        )
        explicit_context_layers = "num_context_layers" in remaining_kwargs or (
            override_nested_map is not None
            and override_nested_map.get("num_context_layers") is not None
        )
        for key in list(remaining_kwargs):
            if key == "return_unused_kwargs":
                continue
            if key in _DFLASH2_PRE_INIT_OVERRIDE_KEYS or (
                key in nested_keys and key not in _RESERVED_NESTED_KEYS
            ):
                merged[key] = remaining_kwargs.pop(key)
        if were_equal_depth_mirrors:
            if has_num_target_override and not touched_target_depth:
                new_num_target = merged.get("num_target_layers")
                if new_num_target is not None:
                    merged["target_num_hidden_layers"] = int(new_num_target)
            elif has_target_depth_override and not touched_num_target:
                new_target_depth = merged.get("target_num_hidden_layers")
                if new_target_depth is not None:
                    merged["num_target_layers"] = int(new_target_depth)
        if overridden_target_ids and not explicit_context_layers:
            override_ids = merged.get("target_layer_ids")
            if override_ids is not None:
                merged["num_context_layers"] = len(override_ids)
            else:
                merged.pop("num_context_layers", None)
        if merged.get("dflash_config") is not None:
            merged = cls._lift_nested_dflash_config(merged)
        return super().from_dict(merged, **remaining_kwargs)

    @classmethod
    def from_dflash2_dict(cls, config: Mapping[str, Any]) -> "DFlash2Config":
        normalized = cls._lift_nested_dflash_config(config)
        normalized["model_type"] = cls.model_type
        normalized["architectures"] = ["DFlash2DraftModel"]
        return super().from_dict(normalized)

    @classmethod
    def from_dflash2_pretrained(cls, model_path: str) -> "DFlash2Config":
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls.from_dflash2_dict(config)
