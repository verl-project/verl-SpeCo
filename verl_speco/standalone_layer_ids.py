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

from collections.abc import Sequence

_DECODER_INDEX_ALGORITHMS = frozenset(
    {"DFLASH", "DFLASH2", "DSPARK", "DSV4_DSPARK", "DOMINO"}
)

# DeepSeek-V4.1 keys the draft context off ``dspark_target_layer_ids`` verbatim
# (its vLLM aux IDs equal the decoder IDs); DeepSeek-V4 keeps the +1 offset.
# Accept both the training variant spellings and the released ``model_type``.
_DSV4_DSPARK_NO_SHIFT_VARIANTS = frozenset(
    {"v41", "v4.1", "deepseek_v41", "deepseek_v41_text"}
)


def canonical_dsv4_variant(value) -> str | None:
    """Canonicalise a variant spelling to ``v41``/``v4`` (else ``None``).

    ``v41``/``v4.1``/``deepseek_v41``/``deepseek_v41_text`` all mean the
    DeepSeek-V4.1 backbone; ``v4``/``deepseek_v4`` mean DeepSeek-V4.
    """
    token = str(value or "").strip().lower()
    if token in _DSV4_DSPARK_NO_SHIFT_VARIANTS:
        return "v41"
    if token in ("v4", "deepseek_v4"):
        return "v4"
    return None


def drafter_layer_id_shift(algorithm: str, variant: str | None = None) -> bool:
    """Whether the algorithm's decoder IDs are offset (+1) from vLLM aux IDs.

    ``variant`` only matters for ``DSV4_DSPARK``: ``v41`` reads the attention
    *inputs* of its target layers and uses ``dspark_target_layer_ids`` verbatim
    (no +1), while ``v4`` keeps the capture-after +1 convention. An unknown or
    ``auto`` variant defaults to the V4 behaviour.
    """
    algorithm = str(algorithm).strip().upper()
    if algorithm == "DSV4_DSPARK":
        return canonical_dsv4_variant(variant) != "v41"
    return algorithm in _DECODER_INDEX_ALGORITHMS


def drafter_variant_from_config(config) -> str | None:
    """Resolve the canonical DSV4 DSpark variant from a config mapping.

    Single source of truth shared by the trainer config, the launcher and the
    checkpoint exporter. An explicit ``dsv4_dspark_variant`` wins, otherwise the
    released ``model_type`` (``deepseek_v41`` -> ``v41``, ``deepseek_v4`` ->
    ``v4``). Returns ``None`` when the config carries neither (or ``auto``), so
    the caller can fall back to its own default. Spellings are canonicalised
    (``v4.1``/``deepseek_v41_text`` both -> ``v41``). Accepts any object with a
    ``.get`` method (dict / OmegaConf).
    """
    if config is None or not hasattr(config, "get"):
        return None
    return canonical_dsv4_variant(
        config.get("dsv4_dspark_variant")
    ) or canonical_dsv4_variant(config.get("model_type"))


def flatten_released_config(config: dict) -> dict:
    """Return a flat copy of a released DSV4 DSpark config.

    DeepSeek-V4 ships a flat config; DeepSeek-V4.1 nests the text/draft fields
    (including ``dspark_*`` and ``model_type``) under ``text_config`` and keeps
    ``vision_config`` alongside. Merge the nested text config to the top level
    so draft hyperparameter extraction AND variant detection behave identically
    for both variants. Top-level keys win over nested ones (matching
    ``DeepseekV41Config`` in vLLM).

    Lives here (not in the config class) so the weights loader can reuse it
    without pulling in the transformers-backed config chain.
    """
    flat: dict = {}
    text_config = config.get("text_config")
    if isinstance(text_config, dict):
        flat.update(text_config)
    for key, value in config.items():
        if key in ("text_config", "vision_config"):
            continue
        flat[key] = value
    return flat


def normalize_standalone_layer_ids(
    algorithm: str,
    target_layer_ids: Sequence[int] | None,
    vllm_aux_hidden_state_layer_ids: Sequence[int] | None,
    *,
    default_vllm_ids: Sequence[int] | None = None,
    shift: bool | None = None,
    variant: str | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return training IDs and vLLM output IDs using algorithm-native semantics.

    Pass ``variant`` (the DSV4 DSpark spelling) rather than a pre-computed
    ``shift`` so the DSV4.1 no-offset convention is derived from the single
    source of truth; ``shift`` is still honoured when given (explicit wins).
    """

    algorithm = str(algorithm).strip().upper()
    if shift is None:
        shift_vllm_ids = drafter_layer_id_shift(algorithm, variant)
    else:
        shift_vllm_ids = bool(shift)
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
    return target_ids, vllm_ids


__all__ = [
    "canonical_dsv4_variant",
    "drafter_layer_id_shift",
    "drafter_variant_from_config",
    "flatten_released_config",
    "normalize_standalone_layer_ids",
]
