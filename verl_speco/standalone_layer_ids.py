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
"""Layer-ID normalization shared by standalone launch and direct Producer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

_DECODER_INDEX_ALGORITHMS = frozenset(
    {"DFLASH", "DFLASH2", "DSPINE", "DSPARK", "DSV4_DSPARK", "DOMINO", "LILICORR"}
)

_CHECKPOINT_OUTPUT_LAYER_KEYS = (
    "aux_hidden_state_layer_ids",
    "eagle_aux_hidden_state_layer_ids",
)
_CHECKPOINT_DECODER_LAYER_KEYS = (
    "target_layer_ids",
    "dspark_target_layer_ids",
)
_CHECKPOINT_CHILD_KEYS = (
    "dflash_config",
    "dspark_config",
    "dsv4_dspark_config",
    "eagle_config",
)


class ResolvedCheckpointLayerIds(NamedTuple):
    """Decoder-layer IDs resolved from one checkpoint config field."""

    decoder_ids: tuple[int, ...]
    field: str
    raw_ids: tuple[int, ...]
    output_indexed: bool
    legacy_migrated: bool


def _normalize_checkpoint_layer_ids(
    value: Any,
    *,
    field: str,
    output_indexed: bool,
    num_hidden_layers: int | None,
) -> ResolvedCheckpointLayerIds:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"checkpoint {field} must be a list of integers")
    if output_indexed and any(
        isinstance(item, bool) or not isinstance(item, (int, str)) for item in value
    ):
        raise ValueError(f"checkpoint {field} must contain only integers")
    try:
        raw_ids = tuple(int(layer_id) for layer_id in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"checkpoint {field} must contain only integers") from exc
    if not raw_ids:
        raise ValueError(f"checkpoint {field} must not be empty")
    if any(layer_id < 0 for layer_id in raw_ids):
        raise ValueError(f"checkpoint {field} must contain non-negative IDs")
    if output_indexed:
        if any(layer_id < 1 for layer_id in raw_ids):
            raise ValueError(f"checkpoint {field} must contain positive output IDs")
        decoder_ids = tuple(layer_id - 1 for layer_id in raw_ids)
        # Output-indexed aliases always use one-based indices; containing the
        # final layer is normal, not a legacy migration.
        legacy_migrated = False
    else:
        decoder_ids = raw_ids
        legacy_migrated = False
        if (
            num_hidden_layers is not None
            and all(1 <= layer_id <= num_hidden_layers for layer_id in raw_ids)
            and any(layer_id == num_hidden_layers for layer_id in raw_ids)
        ):
            decoder_ids = tuple(layer_id - 1 for layer_id in raw_ids)
            legacy_migrated = True
    return ResolvedCheckpointLayerIds(
        decoder_ids=decoder_ids,
        field=field,
        raw_ids=raw_ids,
        output_indexed=output_indexed,
        legacy_migrated=legacy_migrated,
    )


def resolve_checkpoint_layer_ids(
    config: Mapping[str, Any] | None,
    *,
    num_hidden_layers: int | None = None,
    child_keys: Sequence[str] = _CHECKPOINT_CHILD_KEYS,
) -> ResolvedCheckpointLayerIds | None:
    """Resolve checkpoint config layer IDs to zero-based decoder-layer IDs.

    Output-indexed aliases (``aux_hidden_state_layer_ids`` /
    ``eagle_aux_hidden_state_layer_ids``) are converted by subtracting one;
    decoder-indexed fields (``target_layer_ids`` /
    ``dspark_target_layer_ids``) are kept as-is except for the legacy
    output-index representation whose last value equals the target depth.
    """

    if not isinstance(config, Mapping):
        return None
    candidates: list[tuple[str, Mapping[str, Any]]] = [("", config)]
    for child_key in child_keys:
        child = config.get(child_key)
        if isinstance(child, Mapping):
            candidates.append((f"{child_key}.", child))
    # The DSV4-specific alias is a fallback for absent canonical fields.
    # It takes precedence over a stale DFlash copy, including during resume.
    dsv4_alias = config.get("dsv4_dspark_target_layer_ids")
    use_dsv4_alias = dsv4_alias is not None and not any(
        candidate.get(key) is not None
        for prefix, candidate in candidates
        if prefix != "dflash_config."
        for key in _CHECKPOINT_DECODER_LAYER_KEYS
    )
    resolved_entries: list[ResolvedCheckpointLayerIds] = []
    if use_dsv4_alias:
        resolved_entries.append(
            _normalize_checkpoint_layer_ids(
                dsv4_alias,
                field="dsv4_dspark_target_layer_ids",
                output_indexed=False,
                num_hidden_layers=num_hidden_layers,
            )
        )
    for prefix, candidate in candidates:
        for key in _CHECKPOINT_OUTPUT_LAYER_KEYS:
            value = candidate.get(key)
            if value is not None:
                resolved_entries.append(
                    _normalize_checkpoint_layer_ids(
                        value,
                        field=f"{prefix}{key}",
                        output_indexed=True,
                        num_hidden_layers=num_hidden_layers,
                    )
                )
        for key in _CHECKPOINT_DECODER_LAYER_KEYS:
            if (
                use_dsv4_alias
                and prefix == "dflash_config."
                and key == "target_layer_ids"
            ):
                continue
            value = candidate.get(key)
            if value is not None:
                resolved_entries.append(
                    _normalize_checkpoint_layer_ids(
                        value,
                        field=f"{prefix}{key}",
                        output_indexed=False,
                        num_hidden_layers=num_hidden_layers,
                    )
                )
    if not resolved_entries:
        return None
    first = resolved_entries[0]
    if any(entry.decoder_ids != first.decoder_ids for entry in resolved_entries[1:]):
        details = ", ".join(
            f"{entry.field}={list(entry.raw_ids)} -> decoder {list(entry.decoder_ids)}"
            for entry in resolved_entries
        )
        raise ValueError(f"conflicting checkpoint layer IDs: {details}")
    return first


def _reject_duplicate_layer_ids(values: tuple[int, ...], name: str) -> None:
    if len(set(values)) != len(values):
        duplicates = sorted({value for value in values if values.count(value) > 1})
        raise ValueError(f"{name} must not contain duplicate IDs: {duplicates}")


def _validate_layer_id_upper_bound(
    values: tuple[int, ...],
    name: str,
    num_hidden_layers: int,
    *,
    decoder_indexed: bool,
) -> None:
    max_allowed = num_hidden_layers - 1 if decoder_indexed else num_hidden_layers
    if values and max(values) > max_allowed:
        raise ValueError(
            f"{name} IDs must be <= {max_allowed} for a {num_hidden_layers}-layer "
            f"target model, got {list(values)}"
        )


def normalize_standalone_layer_ids(
    algorithm: str,
    target_layer_ids: Sequence[int] | None,
    vllm_aux_hidden_state_layer_ids: Sequence[int] | None,
    *,
    default_vllm_ids: Sequence[int] | None = None,
    num_hidden_layers: int | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return training IDs and vLLM output IDs using algorithm-native semantics.

    ``num_hidden_layers`` is optional because some callers only parse IDs before
    a target config is available. When it is provided, decoder-indexed training
    IDs are bounded by ``num_hidden_layers - 1`` and vLLM output IDs by
    ``num_hidden_layers`` (the final layer output is a legal capture point).
    """

    algorithm = str(algorithm).strip().upper()
    shift_vllm_ids = algorithm in _DECODER_INDEX_ALGORITHMS
    if num_hidden_layers is not None and (
        type(num_hidden_layers) is not int or num_hidden_layers < 1
    ):
        raise ValueError("num_hidden_layers must be a positive integer")
    target_ids = (
        tuple(int(layer_id) for layer_id in target_layer_ids)
        if target_layer_ids is not None
        else None
    )
    vllm_ids = (
        tuple(int(layer_id) for layer_id in vllm_aux_hidden_state_layer_ids)
        if vllm_aux_hidden_state_layer_ids is not None
        else None
    )
    if target_ids is None and vllm_ids is None and default_vllm_ids is not None:
        vllm_ids = tuple(int(layer_id) for layer_id in default_vllm_ids)
    if target_ids is None and vllm_ids is None:
        raise ValueError(
            "Configure target_layer_ids or vllm_aux_hidden_state_layer_ids"
        )
    if target_ids is not None and (
        not target_ids or any(layer_id < 0 for layer_id in target_ids)
    ):
        raise ValueError("target_layer_ids must contain non-negative decoder IDs")
    if vllm_ids is not None and (
        not vllm_ids or any(layer_id < 1 for layer_id in vllm_ids)
    ):
        raise ValueError(
            "vllm_aux_hidden_state_layer_ids must contain positive output IDs"
        )
    if target_ids is not None:
        _reject_duplicate_layer_ids(target_ids, "target_layer_ids")
    if vllm_ids is not None:
        _reject_duplicate_layer_ids(vllm_ids, "vllm_aux_hidden_state_layer_ids")
    if target_ids is None:
        assert vllm_ids is not None
        target_ids = (
            tuple(layer_id - 1 for layer_id in vllm_ids) if shift_vllm_ids else vllm_ids
        )
    expected_vllm_ids = (
        tuple(layer_id + 1 for layer_id in target_ids) if shift_vllm_ids else target_ids
    )
    if vllm_ids is None:
        vllm_ids = expected_vllm_ids
    elif vllm_ids != expected_vllm_ids:
        raise ValueError(
            "Standalone layer IDs do not match the algorithm convention: "
            f"algorithm={algorithm}, "
            f"target_layer_ids={list(target_ids)}, "
            f"vllm_aux_hidden_state_layer_ids={list(vllm_ids)}, "
            f"expected={list(expected_vllm_ids)}"
        )
    if num_hidden_layers is not None:
        _validate_layer_id_upper_bound(
            target_ids,
            "target_layer_ids",
            num_hidden_layers,
            decoder_indexed=shift_vllm_ids,
        )
        _validate_layer_id_upper_bound(
            vllm_ids,
            "vllm_aux_hidden_state_layer_ids",
            num_hidden_layers,
            decoder_indexed=False,
        )
    return target_ids, vllm_ids


__all__ = [
    "ResolvedCheckpointLayerIds",
    "normalize_standalone_layer_ids",
    "resolve_checkpoint_layer_ids",
]
