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

import logging
import math
from copy import deepcopy
from typing import Any, cast

logger = logging.getLogger(__name__)

DSPARK_LOSS_RECIPE_KEYS = (
    "ce_loss_alpha",
    "l1_loss_alpha",
    "loss_decay_gamma",
)
DSPARK_CONFIDENCE_KEYS = (
    "enable_confidence_head",
    "confidence_head_alpha",
    "confidence_head_with_markov",
    "confidence_detach_backbone",
)
DSPARK_VARIANT_CONFIG_KEYS = {
    "dspark": "dspark_config",
    "dsv4_dspark": "dsv4_dspark_config",
}
DSPARK_VARIANT_RUNTIME_KEYS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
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
# Training-only knobs mirrored into the compatibility ``dflash_config`` block.
# Unlike the loss aliases below these are only refreshed when the source block
# already carries them, so an absent key is not invented for a DSpark-only
# checkpoint that never used the DFlash serving path.
DFLASH_RUNTIME_ALIAS_KEYS = ("block_size", "num_anchors")
# Top-level compatibility aliases that some legacy checkpoints and serving
# entry points used ahead of the canonical key (for example SGLang prefers
# ``dspark_block_size`` over the flat/variant ``block_size``). Existing keys are
# refreshed so a stale source value cannot shadow the active run, but an absent
# alias is never invented.
DSPARK_RUNTIME_ALIAS_KEYS = {
    "hidden_size": ("dspark_hidden_size", "dsv4_dspark_hidden_size"),
    "intermediate_size": (
        "dspark_intermediate_size",
        "dsv4_dspark_intermediate_size",
    ),
    "num_hidden_layers": (
        "dspark_num_hidden_layers",
        "dsv4_dspark_num_hidden_layers",
    ),
    "block_size": ("dspark_block_size", "dsv4_dspark_block_size"),
    "num_anchors": ("dspark_num_anchors", "dsv4_dspark_num_anchors"),
    "markov_rank": ("dspark_markov_rank", "dsv4_dspark_markov_rank"),
    "markov_head_type": (
        "dspark_markov_head_type",
        "dsv4_dspark_markov_head_type",
    ),
    "target_layer_ids": (
        "dspark_target_layer_ids",
        "dsv4_dspark_target_layer_ids",
    ),
    "num_context_layers": (
        "dspark_num_context_layers",
        "dsv4_dspark_num_context_layers",
        # Legacy checkpoints and the trainer backends used
        # ``*_num_target_layers`` for the number of selected target hidden
        # states (``num_context_layers``), not the target model depth
        # (``num_target_layers``).
        "dspark_num_target_layers",
        "dsv4_dspark_num_target_layers",
    ),
    "target_num_hidden_layers": (
        "dspark_target_num_hidden_layers",
        "dsv4_dspark_target_num_hidden_layers",
    ),
    "mask_token_id": (
        "dspark_mask_token_id",
        # Preserve the legacy DSV4 resolution order: the released checkpoint
        # recorded the noise token in ``dspark_noise_token_id`` first, ahead of
        # the variant-specific ``dsv4_dspark_mask_token_id`` alias.
        "dspark_noise_token_id",
        "dsv4_dspark_mask_token_id",
        "dsv4_dspark_noise_token_id",
    ),
}
# vLLM/speculators aliases that index ``output_hidden_states`` (entry 0 is the
# embedding output) rather than decoder layers. They are one greater than the
# canonical decoder-indexed ``target_layer_ids`` and must never be copied
# verbatim or refreshed with decoder IDs.
DSPARK_OUTPUT_INDEX_ALIAS_KEYS = {
    "target_layer_ids": (
        "aux_hidden_state_layer_ids",
        "eagle_aux_hidden_state_layer_ids",
    ),
}
_NON_NEGATIVE_LOSS_KEYS = {
    "ce_loss_alpha",
    "l1_loss_alpha",
    "tv_loss_alpha",
    "dsv4_dspark_tv_loss_alpha",
}


def validate_loss_recipe_value(key: str, value: object) -> float:
    """Return a finite loss coefficient while preserving legacy gamma semantics.

    ``ce_loss_alpha`` and ``l1_loss_alpha`` are weights and must be
    non-negative. ``loss_decay_gamma`` uses a positive value to enable decay;
    a finite non-positive value disables it, so negative gamma is accepted.
    Booleans are rejected before ``float()`` because they otherwise silently
    become 0.0 or 1.0.
    """

    if isinstance(value, bool):
        raise ValueError(  # noqa: TRY004 - public validation contract keeps ValueError
            f"{key} must be a finite number, not a boolean"
        )
    try:
        numeric = float(cast(Any, value))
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
    variant_key: str | None = None,
    create_variant: bool = False,
    variant_fields: dict | None = None,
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
        and (loss_recipe or confidence or variant_fields)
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


def sync_dspark_dflash_recipe(
    target: dict,
    loss_recipe: dict,
    *,
    runtime_metadata: dict | None = None,
    target_layer_ids: list[int] | None = None,
) -> None:
    """Keep the compatible ``dflash_config`` block and flat aliases consistent.

    Besides the loss aliases, DSpark-family checkpoints may carry a
    ``dflash_config`` block for engines that serve them through the DFlash
    entry point. That block must not contradict the flat/variant config:

    * ``loss_decay_gamma`` is always refreshed and ``ce_loss_alpha`` /
      ``l1_loss_alpha`` only when already present (the loss contract);
    * ``block_size`` / ``num_anchors`` are refreshed when the block already
      carries them so the live training values win over a stale source
      checkpoint;
    * ``target_layer_ids`` (and the EAGLE/auxiliary output-index aliases) must
      match the active selection, otherwise vLLM rejects the export with a
      ``target_layer_ids conflict`` error.

    Top-level compatibility aliases (architecture ``hidden_size`` /
    ``intermediate_size`` / ``num_hidden_layers``, runtime ``block_size`` /
    ``num_anchors`` / ``markov_rank`` / ``markov_head_type`` /
    ``target_layer_ids`` / ``num_context_layers`` /
    ``target_num_hidden_layers``, and ``mask_token_id`` spellings) are refreshed
    even when the checkpoint has no ``dflash_config`` block: SGLang reads
    ``dspark_block_size`` ahead of the flat/variant ``block_size``, and vLLM
    validates the top-level EAGLE alias against ``target_layer_ids``. Syncing
    them before the early return keeps a DSpark-only checkpoint from exporting a
    stale value. The EAGLE alias is only refreshed when the checkpoint already
    carries that key; an absent alias is left for vLLM's normalization to
    derive.
    """

    if runtime_metadata:
        for canonical, alias_keys in DSPARK_RUNTIME_ALIAS_KEYS.items():
            value = runtime_metadata.get(canonical)
            if value is None:
                continue
            for alias_key in alias_keys:
                if alias_key in target:
                    target[alias_key] = deepcopy(value)

    normalized_layer_ids: list[int] | None = None
    if target_layer_ids is not None:
        normalized_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
        sync_eagle_aux_layer_ids(target, normalized_layer_ids)

    dflash_config = target.get("dflash_config")
    if not isinstance(dflash_config, dict):
        return
    for key, value in loss_recipe.items():
        if key == "loss_decay_gamma" or key in dflash_config:
            dflash_config[key] = validate_loss_recipe_value(key, value)
    if runtime_metadata:
        for key in DFLASH_RUNTIME_ALIAS_KEYS:
            if key in runtime_metadata and key in dflash_config:
                dflash_config[key] = deepcopy(runtime_metadata[key])
    if normalized_layer_ids is not None:
        dflash_config["target_layer_ids"] = normalized_layer_ids


def sync_eagle_aux_layer_ids(config: dict, target_layer_ids: list[int]) -> list[int]:
    """Mirror the active target selection into existing output-index aliases.

    vLLM/speculators derive ``eagle_aux_hidden_state_layer_ids`` and
    ``aux_hidden_state_layer_ids`` as ``target_layer_ids + 1`` because they
    index ``output_hidden_states`` (entry 0 is the embedding output). Both
    aliases must agree with the decoder-indexed ``target_layer_ids`` or a
    resumed standalone run fails its layer-ID migration check. Only present
    keys are refreshed so a config that never carried an alias is unchanged.
    """

    output_alias = [int(layer_id) + 1 for layer_id in target_layer_ids]
    for nested in (
        config,
        config.get("dflash_config"),
        *(config.get(key) for key in DSPARK_VARIANT_CONFIG_KEYS.values()),
    ):
        if not isinstance(nested, dict):
            continue
        for alias_key in (
            "eagle_aux_hidden_state_layer_ids",
            "aux_hidden_state_layer_ids",
        ):
            if alias_key in nested:
                nested[alias_key] = deepcopy(output_alias)
    return output_alias


def _output_alias_to_decoder_ids(alias_key: str, value: object) -> list[int]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{alias_key} must be a list of vLLM output layer IDs, got {value!r}"
        )
    layer_ids: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ValueError(
                f"{alias_key} must be a list of vLLM output layer IDs, got {value!r}"
            )
        try:
            layer_ids.append(int(item))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{alias_key} must be a list of vLLM output layer IDs, got {value!r}"
            ) from exc
    if not layer_ids or any(layer_id < 1 for layer_id in layer_ids):
        raise ValueError(
            f"{alias_key}={layer_ids} must contain positive output layer IDs"
        )
    return [layer_id - 1 for layer_id in layer_ids]


def lift_aux_hidden_state_layer_ids(
    config: dict, variant_key: str | None = None
) -> None:
    """Lift output-indexed auxiliary layer IDs into decoder ``target_layer_ids``.

    Unlike the flat ``dspark_target_layer_ids`` compatibility aliases,
    ``aux_hidden_state_layer_ids`` and ``eagle_aux_hidden_state_layer_ids``
    follow the vLLM/speculators ``output_hidden_states`` convention and are
    therefore shifted down by one. Checked across flat config, the dedicated
    variant, and ``dflash_config`` when no canonical decoder-indexed selection
    exists.
    """

    if config.get("target_layer_ids") is not None:
        return
    sources: list[Any] = [config]
    if variant_key:
        sources.append(config.get(variant_key))
    for candidate_key in DSPARK_VARIANT_CONFIG_KEYS.values():
        if candidate_key != variant_key:
            sources.append(config.get(candidate_key))
    sources.append(config.get("dflash_config"))
    for source in sources:
        if not isinstance(source, dict):
            continue
        for alias_key in (
            "aux_hidden_state_layer_ids",
            "eagle_aux_hidden_state_layer_ids",
        ):
            value = source.get(alias_key)
            if value is not None:
                config["target_layer_ids"] = _output_alias_to_decoder_ids(
                    alias_key, value
                )
                return


def drop_null_fields(config: dict, keys: tuple[str, ...]) -> None:
    """Remove unresolved JSON ``null`` entries so constructor defaults apply."""

    for key in keys:
        if key in config and config[key] is None:
            config.pop(key, None)


def checkpoint_provides_runtime_field(
    source: dict | None,
    variant_key: str,
    canonical: str,
    aliases: dict[str, tuple[str, ...]] | None = None,
) -> bool:
    """Whether a raw checkpoint config carries a runtime field anywhere.

    Mirrors the loader sources (flat, dedicated variant, top-level aliases and
    the compatibility ``dflash_config`` block) so callers do not apply training
    defaults over values the loader already resolved from nested sections.
    """

    if not isinstance(source, dict):
        return False
    if source.get(canonical) is not None:
        return True
    variant = source.get(variant_key)
    if isinstance(variant, dict) and variant.get(canonical) is not None:
        return True
    if aliases:
        for alias_key in aliases.get(canonical, ()):
            if source.get(alias_key) is not None:
                return True
    dflash_config = source.get("dflash_config")
    if isinstance(dflash_config, dict) and dflash_config.get(canonical) is not None:
        return True
    return False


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
        if config.get(key) is None and variant.get(key) is not None:
            config[key] = deepcopy(variant[key])


def lift_runtime_alias_fields(
    config: dict, aliases: dict[str, tuple[str, ...]]
) -> None:
    """Fill missing flat fields from top-level compatibility aliases.

    Called after the dedicated variant and before the compatibility
    ``dflash_config`` fallback so the precedence is
    ``flat > variant > top-level alias > dflash_config``. SGLang reads
    ``dspark_block_size`` ahead of the variant and compatibility blocks, so a
    legacy checkpoint that only carries top-level aliases must preserve them
    instead of letting a stale ``dflash_config`` copy win. Older checkpoints
    that only wrote aliases therefore round-trip without falling back to class
    defaults on export.
    """

    for canonical, alias_keys in aliases.items():
        if config.get(canonical) is not None:
            continue
        for alias_key in alias_keys:
            if config.get(alias_key) is not None:
                config[canonical] = deepcopy(config[alias_key])
                break


def warn_conflicting_runtime_metadata(
    source: dict,
    variant_key: str,
    aliases: dict[str, tuple[str, ...]],
    selected: dict,
) -> None:
    """Warn when a duplicated runtime field disagrees across checkpoint sources."""

    for canonical, alias_keys in aliases.items():
        variant = source.get(variant_key)
        dflash_config = source.get("dflash_config")
        candidates = [("flat", source.get(canonical))]
        if isinstance(variant, dict):
            candidates.append((variant_key, variant.get(canonical)))
        candidates.extend((key, source.get(key)) for key in alias_keys)
        for alias_key in DSPARK_OUTPUT_INDEX_ALIAS_KEYS.get(canonical, ()):
            value = source.get(alias_key)
            if value is None:
                continue
            try:
                value = _output_alias_to_decoder_ids(alias_key, value)
            except ValueError:
                pass
            candidates.append((alias_key, value))
        if isinstance(dflash_config, dict):
            candidates.append(("dflash_config", dflash_config.get(canonical)))
        candidates = [(name, value) for name, value in candidates if value is not None]
        if len(candidates) < 2 or all(
            value == candidates[0][1] for _, value in candidates[1:]
        ):
            continue
        summary = ", ".join(f"{name}={value!r}" for name, value in candidates)
        logger.warning(
            "Checkpoint carries conflicting %s metadata (%s); using %r "
            "(precedence: flat > %s > top-level alias > dflash_config)",
            canonical,
            summary,
            selected.get(canonical),
            variant_key,
        )
