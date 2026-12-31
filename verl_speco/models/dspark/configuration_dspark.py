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

from verl_speco.checkpoint_metadata import (
    DSPARK_CONFIDENCE_KEYS,
    DSPARK_LOSS_RECIPE_KEYS,
    DSPARK_RUNTIME_ALIAS_KEYS,
    DSPARK_VARIANT_CONFIG_KEYS,
    DSPARK_VARIANT_RUNTIME_KEYS,
    drop_null_fields,
    lift_aux_hidden_state_layer_ids,
    lift_runtime_alias_fields,
    lift_variant_fields,
    sync_dspark_dflash_recipe,
    sync_dspark_recipe,
    validate_loss_recipe_value,
    warn_conflicting_runtime_metadata,
)
from verl_speco.models.dflash import DFlashConfig

# Speculators snapshots nest the transformer architecture under
# ``transformer_layer_config``; mirror ``convert_speculators_dflash2`` and copy
# these keys into the flat config used to build the draft model.
_SPECULATOR_TRANSFORMER_KEYS = (
    "attention_bias",
    "attention_dropout",
    "head_dim",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "max_position_embeddings",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "rms_norm_eps",
    "rope_scaling",
    "rope_theta",
    "rope_parameters",
    "vocab_size",
)

# Sliding-window attention knobs live in the same nested config. Lift them too
# so a checkpoint configured with SWA does not silently fall back to full
# attention (mirrors ``convert_speculators_dflash2._SLIDING_WINDOW_KEYS``).
_SPECULATOR_SLIDING_WINDOW_KEYS = (
    "layer_types",
    "sliding_window",
    "use_sliding_window",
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
        self._source_checkpoint_config: dict | None = None
        super().__init__(*args, **kwargs)
        # Native vLLM MRV2 dispatches Qwen DSpark by this architecture name.
        # ``DSparkDraftModel`` is registered to the unrelated DeepSeek-V4
        # implementation in current vLLM and is not a safe generic fallback.
        self.architectures = architectures or ["Qwen3DSparkModel"]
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
        self.ce_loss_alpha = validate_loss_recipe_value("ce_loss_alpha", ce_loss_alpha)
        self.l1_loss_alpha = validate_loss_recipe_value("l1_loss_alpha", l1_loss_alpha)
        self.loss_decay_gamma = validate_loss_recipe_value(
            "loss_decay_gamma", loss_decay_gamma
        )

    def to_dict(self) -> dict:
        """Preserve source fields while exporting the active DSpark recipe."""
        config = super().to_dict()
        live_loss_recipe = {
            key: validate_loss_recipe_value(key, getattr(self, key))
            for key in DSPARK_LOSS_RECIPE_KEYS
        }
        confidence_config = {key: getattr(self, key) for key in DSPARK_CONFIDENCE_KEYS}
        variant_config = {
            key: getattr(self, key) for key in DSPARK_VARIANT_RUNTIME_KEYS
        }
        source_config = config.pop("_source_checkpoint_config", None)
        if source_config is not None:
            config.update(deepcopy(source_config))
        # Training can override both the confidence topology and loss recipe after
        # loading a source checkpoint. Those live values must win over the source
        # JSON, just as they do in the training model. The flat config and the
        # dedicated variant describe the same run, so runtime knobs the trainer
        # resolved (block size, anchors, layer selection) must not disagree with
        # the variant either.
        for key, value in variant_config.items():
            config[key] = deepcopy(value)
        sync_dspark_recipe(
            config,
            loss_recipe=live_loss_recipe,
            confidence=confidence_config,
            variant_key=DSPARK_VARIANT_CONFIG_KEYS.get(self.model_type),
            create_variant=True,
            variant_fields=variant_config,
        )
        # A stale ``dflash_config`` from the source checkpoint must not
        # contradict the active flat/variant config: vLLM rejects a DFlash
        # export whose ``target_layer_ids`` aliases disagree, and live runtime
        # knobs must not be shadowed by source-only serving metadata.
        sync_dspark_dflash_recipe(
            config,
            live_loss_recipe,
            runtime_metadata=variant_config,
            target_layer_ids=self.target_layer_ids,
        )
        return config

    def to_diff_dict(self) -> dict:
        if self._source_checkpoint_config is not None:
            return self.to_dict()
        return super().to_diff_dict()

    @classmethod
    def from_dspark_dict(cls, config: dict) -> "DSparkConfig":
        source_config = deepcopy(config)
        internal_config = deepcopy(config)
        internal_config["model_type"] = cls.model_type
        # Speculators snapshots nest the transformer architecture under
        # ``transformer_layer_config``; normalize it before building the config
        # so the released draft checkpoint matches the constructed model.
        transformer = internal_config.pop("transformer_layer_config", None)
        if isinstance(transformer, dict):
            for key in _SPECULATOR_TRANSFORMER_KEYS + _SPECULATOR_SLIDING_WINDOW_KEYS:
                value = transformer.get(key)
                if value is not None:
                    internal_config[key] = value
            rope_parameters = transformer.get("rope_parameters")
            if (
                internal_config.get("rope_theta") is None
                and isinstance(rope_parameters, dict)
                and rope_parameters.get("rope_theta") is not None
            ):
                internal_config["rope_theta"] = rope_parameters["rope_theta"]
        # Older/external checkpoints may keep runtime and recipe metadata only in
        # the dedicated variant; lift it before defaults are applied so a plain
        # load/export round-trip preserves the checkpoint instead of rewriting it.
        variant_key = DSPARK_VARIANT_CONFIG_KEYS[cls.model_type]
        lift_variant_fields(
            internal_config,
            variant_key,
            (
                *DSPARK_VARIANT_RUNTIME_KEYS,
                *DSPARK_CONFIDENCE_KEYS,
                *DSPARK_LOSS_RECIPE_KEYS,
            ),
        )
        # Legacy checkpoints may only carry top-level compatibility aliases
        # such as ``dspark_block_size`` / ``dspark_target_layer_ids``. Lift them
        # before the compatibility block: SGLang reads the top-level alias ahead
        # of ``dflash_config``, and flat/dedicated-variant values still win.
        lift_runtime_alias_fields(internal_config, DSPARK_RUNTIME_ALIAS_KEYS)
        # Older exports may store the same runtime/recipe/confidence metadata
        # only in the compatibility ``dflash_config`` block. Lift it as the
        # lowest-priority fallback so a plain load/export round-trip preserves
        # the checkpoint instead of rewriting the active values with class
        # defaults.
        lift_variant_fields(
            internal_config,
            "dflash_config",
            (
                *DSPARK_VARIANT_RUNTIME_KEYS,
                *DSPARK_CONFIDENCE_KEYS,
                *DSPARK_LOSS_RECIPE_KEYS,
            ),
        )
        # ``aux_hidden_state_layer_ids`` uses vLLM's output-index convention
        # (decoder layer + 1), so lift it separately instead of treating it as
        # an ordinary top-level compatibility alias.
        lift_aux_hidden_state_layer_ids(internal_config, variant_key=variant_key)
        warn_conflicting_runtime_metadata(
            source_config,
            variant_key,
            DSPARK_RUNTIME_ALIAS_KEYS,
            internal_config,
        )
        if internal_config.get("enable_confidence_head") is None or (
            source_config.get("enable_confidence_head") is None
            and float(source_config.get("confidence_head_alpha") or 0.0) > 0.0
        ):
            internal_config["enable_confidence_head"] = (
                float(internal_config.get("confidence_head_alpha") or 0.0) > 0.0
            )
        drop_null_fields(
            internal_config,
            (
                "block_size",
                "num_anchors",
                "markov_rank",
                "markov_head_type",
                "confidence_head_alpha",
                "confidence_head_with_markov",
                "confidence_detach_backbone",
                *DSPARK_LOSS_RECIPE_KEYS,
            ),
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
