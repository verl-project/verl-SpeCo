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

from copy import deepcopy
import json
import os

from verl_speco.models.dflash import DFlashConfig

_VALID_FUSION_INIT_MODES = frozenset({"distance_prior", "uniform"})

# Keys mirrored under ``dflash_config`` so vLLM's ``method="dflash"`` config
# normalization and DFlare draft model loader always see canonical metadata.
_NESTED_DFLARE_KEYS = (
    "block_size",
    "mask_token_id",
    "target_layer_ids",
    "num_context_layers",
    "use_heterogeneous_kv",
    "use_fusion_softmax",
    "fusion_init_mode",
    "fusion_init_alpha",
)


class DFlareConfig(DFlashConfig):
    """Configuration for the DFlare draft model.

    DFlare extends DFlash block-diffusion speculative decoding with:
    - per-layer adaptive target hidden-state fusion (``layer_fusion_weights``)
      replacing DFlash's concatenated linear projection ``fc``;
    - heterogeneous target-context vs. draft KV projections
      (``k_proj_target`` / ``v_proj_target`` vs. ``k_proj`` / ``v_proj``);
    - scaled draft depth (default 7 draft layers over 9 uniformly sampled target
      layers, block size 16).
    """

    model_type = "dflare"

    def __init__(
        self,
        num_hidden_layers: int = 7,
        num_context_layers: int | None = None,
        block_size: int = 16,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        fusion_init_mode: str = "distance_prior",
        fusion_init_alpha: float = 2.0,
        use_heterogeneous_kv: bool = True,
        use_fusion_softmax: bool = True,
        activation_checkpointing: bool = False,
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", None)
        target_layer_ids = kwargs.get("target_layer_ids", None)
        if num_context_layers is None:
            if target_layer_ids is not None:
                num_context_layers = len(target_layer_ids)
            else:
                num_context_layers = 9
        super().__init__(
            num_hidden_layers=num_hidden_layers,
            num_context_layers=num_context_layers,
            **kwargs,
        )
        fusion_init_mode = str(fusion_init_mode).strip().lower()
        if fusion_init_mode not in _VALID_FUSION_INIT_MODES:
            raise ValueError(
                f"DFlare fusion_init_mode must be one of {sorted(_VALID_FUSION_INIT_MODES)}, "
                f"got {fusion_init_mode!r}"
            )
        fusion_init_alpha = float(fusion_init_alpha)
        if fusion_init_alpha < 0.0:
            raise ValueError(
                f"DFlare fusion_init_alpha must be non-negative, got {fusion_init_alpha}"
            )
        if int(self.target_hidden_size) != int(self.hidden_size):
            raise ValueError(
                "DFlare adaptive layer fusion directly sums target hidden states "
                "without an FC projection, so target_hidden_size must equal hidden_size: "
                f"target_hidden_size={self.target_hidden_size} != hidden_size={self.hidden_size}"
            )

        self.architectures = architectures or ["DFlareDraftModel"]
        self.block_size = int(block_size)
        self.num_anchors = int(num_anchors)
        self.loss_decay_gamma = float(loss_decay_gamma)
        self.fusion_init_mode = fusion_init_mode
        self.fusion_init_alpha = fusion_init_alpha
        self.use_heterogeneous_kv = bool(use_heterogeneous_kv)
        self.use_fusion_softmax = bool(use_fusion_softmax)
        self.activation_checkpointing = bool(activation_checkpointing)
        self._source_checkpoint_config: dict | None = None

    def to_dict(self):
        output = super().to_dict()
        source_config = output.pop("_source_checkpoint_config", None)
        if isinstance(source_config, dict):
            merged = deepcopy(source_config)
            source_model_type = source_config.get("model_type")
            merged.update(output)
            # Preserve a vLLM/AutoConfig-consumable runtime model_type (e.g.
            # "qwen3") so online RL checkpoints exported via save_pretrained
            # remain directly servable by standalone vLLM.
            if source_model_type and source_model_type != self.model_type:
                merged["model_type"] = source_model_type
            output = merged
        nested = dict(output.get("dflash_config") or {})
        for key in _NESTED_DFLARE_KEYS:
            if output.get(key) is not None:
                nested[key] = output[key]
        if nested:
            output["dflash_config"] = nested
        return output

    def to_diff_dict(self):
        if getattr(self, "_source_checkpoint_config", None) is not None:
            return self.to_dict()
        return super().to_diff_dict()

    @classmethod
    def from_dflare_dict(cls, config: dict) -> "DFlareConfig":
        source_config = deepcopy(config)
        internal_config = deepcopy(config)

        nested = internal_config.get("dflash_config") or {}
        if isinstance(nested, dict):
            for key, value in nested.items():
                if key not in internal_config:
                    internal_config[key] = value
        if (
            "hidden_size" in internal_config
            and "target_hidden_size" not in internal_config
        ):
            internal_config["target_hidden_size"] = internal_config["hidden_size"]

        internal_config["model_type"] = cls.model_type
        internal_config["architectures"] = ["DFlareDraftModel"]
        loaded = cls.from_dict(internal_config)
        loaded._source_checkpoint_config = source_config
        return loaded

    @classmethod
    def from_dflare_pretrained(cls, model_path: str) -> "DFlareConfig":
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls.from_dflare_dict(config)
