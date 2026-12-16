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

import json
import os
from copy import deepcopy
from typing import Optional

from verl_speco.draft_attention_runtime import GQA_DSPARK, MLA_DSPARK
from verl_speco.models.dflash import DFlashConfig
from verl_speco.models.dflash.draft_attention import draft_attention_fields

from verl_speco.models.dflash.draft_attention.profile import normalize_checkpoint_fields

# Speculators snapshots nest the transformer architecture under
# ``transformer_layer_config``; mirror ``convert_speculators_dflash2`` and copy
# these keys into the flat config used to build the draft model.
_SPECULATOR_TRANSFORMER_KEYS = (
    *draft_attention_fields("dspark"),
    "draft_attn",
    "attention_bias",
    "attention_dropout",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "max_position_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "rms_norm_eps",
    "rope_scaling",
    "rope_theta",
    "vocab_size",
)


class DSparkConfig(DFlashConfig):
    """Configuration for the DSpark draft model.

    DSpark uses the same target-hidden-state context backbone as DFlash and adds
    a Markov head plus an optional confidence head.
    """

    model_type = "dspark"

    def __init__(
        self,
        *args,
        block_size: int = 7,
        num_anchors: int = 512,
        markov_rank: int = 256,
        markov_head_type: str = "vanilla",
        enable_confidence_head: Optional[bool] = None,
        confidence_head_alpha: float = 0.0,
        confidence_head_with_markov: bool = True,
        confidence_detach_backbone: bool = False,
        ce_loss_alpha: float = 0.1,
        l1_loss_alpha: float = 0.9,
        loss_decay_gamma: float = 7.0,
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", None)
        self._source_checkpoint_config = None
        super().__init__(*args, **kwargs)
        # Native vLLM MRV2 dispatches Qwen DSpark by this architecture name.
        # ``DSparkDraftModel`` is registered to the unrelated DeepSeek-V4
        # implementation in current vLLM and is not a safe generic fallback.
        self.architectures = (
            [MLA_DSPARK.architecture]
            if getattr(self, "draft_attn", None) == "mla"
            else architectures or [GQA_DSPARK.architecture]
        )
        self.block_size = int(block_size)
        self.num_anchors = int(num_anchors)
        self.markov_rank = int(markov_rank)
        self.markov_head_type = str(markov_head_type)
        self.confidence_head_alpha = float(confidence_head_alpha)
        self.enable_confidence_head = (
            bool(enable_confidence_head)
            if enable_confidence_head is not None
            else self.confidence_head_alpha > 0.0
        )
        self.confidence_head_with_markov = bool(confidence_head_with_markov)
        self.confidence_detach_backbone = bool(confidence_detach_backbone)
        self.ce_loss_alpha = float(ce_loss_alpha)
        self.l1_loss_alpha = float(l1_loss_alpha)
        self.loss_decay_gamma = float(loss_decay_gamma)

    def to_dict(self) -> dict:
        """Preserve source fields while exporting the active confidence topology."""
        config = super().to_dict()
        confidence_config = {
            "enable_confidence_head": self.enable_confidence_head,
            "confidence_head_alpha": self.confidence_head_alpha,
            "confidence_head_with_markov": self.confidence_head_with_markov,
        }
        source_config = config.pop("_source_checkpoint_config", None)
        if source_config is not None:
            config.update(deepcopy(source_config))
        # A source checkpoint may predate the confidence head. Training can add the
        # head later, so these live values must win over the preserved source JSON.
        config.update(confidence_config)
        if getattr(self, "draft_attn", None) == "mla":
            active = super().to_dict()
            for key in (
                *draft_attention_fields("dspark"),
                "draft_attn",
                "architectures",
                "hidden_size",
                "intermediate_size",
                "num_attention_heads",
                "num_hidden_layers",
                "rope_theta",
                "max_position_embeddings",
                "target_hidden_size",
                "target_num_hidden_layers",
                "num_target_layers",
                "num_context_layers",
                "target_layer_ids",
                "markov_rank",
                "markov_head_type",
            ):
                if key in active:
                    config[key] = active[key]
            transformer = config.get("transformer_layer_config")
            if isinstance(transformer, dict):
                for key in _SPECULATOR_TRANSFORMER_KEYS:
                    if key in config:
                        transformer[key] = deepcopy(config[key])
        return config

    def to_diff_dict(self) -> dict:
        if self._source_checkpoint_config is not None:
            return self.to_dict()
        return super().to_diff_dict()

    @classmethod
    def from_dspark_dict(cls, config: dict) -> "DSparkConfig":
        source_config = deepcopy(config)
        internal_config = deepcopy(
            normalize_checkpoint_fields(
                config, (*_SPECULATOR_TRANSFORMER_KEYS, "rope_parameters")
            )
        )
        internal_config["model_type"] = cls.model_type

        # Speculators snapshots nest the transformer architecture under
        # ``transformer_layer_config``; normalize it before building the config
        # so the released draft checkpoint matches the constructed model.
        transformer = internal_config.pop("transformer_layer_config", None)
        if isinstance(transformer, dict):
            rope_parameters = transformer.get("rope_parameters")
            if (
                internal_config.get("rope_theta") is None
                and isinstance(rope_parameters, dict)
                and rope_parameters.get("rope_theta") is not None
            ):
                internal_config["rope_theta"] = rope_parameters["rope_theta"]
        # Released speculators checkpoints record the auxiliary context layers
        # under ``aux_hidden_state_layer_ids`` (EAGLE ``output_hidden_states``
        # indices). That is the same indexing SpeCo uses for the training-side
        # ``target_layer_ids``, so lift the list verbatim; otherwise
        # ``_normalize_dflash_config`` silently substitutes an evenly spaced set
        # that does not match the pretrained ``fc`` projection.
        aux_layer_ids = internal_config.get("aux_hidden_state_layer_ids")
        if internal_config.get("target_layer_ids") is None and aux_layer_ids:
            internal_config["target_layer_ids"] = [
                int(layer_id) for layer_id in aux_layer_ids
            ]
        if "enable_confidence_head" not in internal_config:
            internal_config["enable_confidence_head"] = (
                float(internal_config.get("confidence_head_alpha", 0.0)) > 0.0
            )
        loaded = cls.from_dict(internal_config)
        loaded._source_checkpoint_config = source_config
        return loaded

    @classmethod
    def from_dspark_pretrained(cls, model_path: str) -> "DSparkConfig":
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls.from_dspark_dict(config)
