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
"""Shared field synchronization for drafter checkpoint metadata."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Optional

DSPARK_LOSS_RECIPE_KEYS = (
    "ce_loss_alpha",
    "l1_loss_alpha",
    "loss_decay_gamma",
)
DSPARK_CONFIDENCE_KEYS = (
    "enable_confidence_head",
    "confidence_head_alpha",
    "confidence_head_with_markov",
)
DSPARK_VARIANT_CONFIG_KEYS = {
    "dspark": "dspark_config",
    "dsv4_dspark": "dsv4_dspark_config",
}
DSPARK_VARIANT_RUNTIME_KEYS = (
    "block_size",
    "num_anchors",
    "markov_rank",
    "markov_head_type",
    "target_layer_ids",
    "num_context_layers",
    "num_target_layers",
    "target_num_hidden_layers",
    "mask_token_id",
)
_NON_NEGATIVE_LOSS_KEYS = {"ce_loss_alpha", "l1_loss_alpha"}


def validate_loss_recipe_value(key: str, value: object) -> float:
    """Return a finite loss coefficient while preserving legacy gamma semantics.

    ``ce_loss_alpha`` and ``l1_loss_alpha`` are weights and must be
    non-negative. ``loss_decay_gamma`` uses a positive value to enable decay;
    a finite non-positive value disables it, so negative gamma is accepted.
    Booleans are rejected before ``float()`` because they otherwise silently
    become 0.0 or 1.0.
    """

    if isinstance(value, bool):
        raise ValueError(f"{key} must be a finite number, not a boolean")
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a finite number") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{key} must be a finite number")
    if key in _NON_NEGATIVE_LOSS_KEYS and numeric < 0:
        raise ValueError(f"{key} must be non-negative")
    return numeric


def sync_dspark_recipe(
    target: dict,
    *,
    loss_recipe: dict,
    confidence: dict,
    variant_key: Optional[str] = None,
    create_variant: bool = False,
    variant_fields: Optional[dict] = None,
) -> None:
    """Write the active DSpark recipe to a flat config and optional variant."""

    for key, value in loss_recipe.items():
        if key in DSPARK_LOSS_RECIPE_KEYS:
            target[key] = validate_loss_recipe_value(key, value)
    for key, value in confidence.items():
        if key in DSPARK_CONFIDENCE_KEYS:
            target[key] = deepcopy(value)

    variant = target.get(variant_key) if variant_key else None
    if (
        variant_key
        and not isinstance(variant, dict)
        and create_variant
        and (loss_recipe or confidence)
    ):
        variant = {}
        target[variant_key] = variant
    if isinstance(variant, dict):
        if variant_fields:
            variant.update(deepcopy(variant_fields))
        for key, value in loss_recipe.items():
            if key in DSPARK_LOSS_RECIPE_KEYS:
                variant[key] = validate_loss_recipe_value(key, value)
        variant.update(
            deepcopy(
                {
                    key: value
                    for key, value in confidence.items()
                    if key in DSPARK_CONFIDENCE_KEYS
                }
            )
        )


def sync_dspark_dflash_recipe(target: dict, loss_recipe: dict) -> None:
    """Keep the compatible ``dflash_config`` loss aliases consistent."""

    dflash_config = target.get("dflash_config")
    if not isinstance(dflash_config, dict):
        return
    for key, value in loss_recipe.items():
        if key == "loss_decay_gamma" or key in dflash_config:
            dflash_config[key] = validate_loss_recipe_value(key, value)


def lift_variant_fields(config: dict, variant_key: str, keys: tuple[str, ...]) -> None:
    """Fill missing flat fields from the backend-specific variant.

    The overlay writes runtime and recipe metadata to both the flat config and
    the dedicated variant. Older or externally converted checkpoints may only
    carry the variant, so lift missing values before constructing the config
    object instead of silently falling back to class defaults on export.
    """

    variant = config.get(variant_key)
    if not isinstance(variant, dict):
        return
    for key in keys:
        if config.get(key) is None and key in variant:
            config[key] = deepcopy(variant[key])
