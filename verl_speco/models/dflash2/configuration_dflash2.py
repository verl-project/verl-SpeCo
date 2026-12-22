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
_RESERVED_NESTED_KEYS = frozenset({"model_type", "architectures", "dflash_config"})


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
        block_size: int = 8,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        conv_kernel_size: int = 2,
        conv_group_size: int = 16,
        selector_rank: int = 256,
        selector_top_k: int = 16,
        selector_loss_weight: float = 1.0,
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", None)
        kwargs.pop("model_type", None)
        super().__init__(*args, **kwargs)
        self.architectures = architectures or ["DFlash2DraftModel"]
        self.block_size = int(block_size)
        self.num_anchors = int(num_anchors)
        self.loss_decay_gamma = float(loss_decay_gamma)
        self.conv_kernel_size = int(conv_kernel_size)
        self.conv_group_size = int(conv_group_size)
        self.selector_rank = int(selector_rank)
        self.selector_top_k = int(selector_top_k)
        self.selector_loss_weight = float(selector_loss_weight)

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
        return super().from_dict(cls._lift_nested_dflash_config(config_dict), **kwargs)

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
