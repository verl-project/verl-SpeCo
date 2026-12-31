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
"""Lightweight, dependency-free DFlash2 checkpoint contract validation.

Shared by vLLM online rollout, SGLang online rollout, and standalone SGLang
rollout-and-capture so checkpoint schema and block-size precedence cannot drift
between engines or entry points, without importing ``transformers`` or engine
modules.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping

DFLASH2_SERVABLE_ARCHITECTURES = frozenset({"DFlash2DraftModel"})
DFLASH_SERVABLE_ARCHITECTURES = frozenset(
    {"DFlashDraftModel", *DFLASH2_SERVABLE_ARCHITECTURES}
)
DFLASH2_RUNTIME_KEYS = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)


def _positive_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _present_or_none(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    return value


def load_dflash_drafter_config(spec_model_path: Any) -> dict[str, Any] | None:
    """Load a drafter checkpoint's ``config.json`` if present."""
    if not spec_model_path:
        return None
    config_path = os.path.join(os.fspath(spec_model_path), "config.json")
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid DFlash drafter config.json at {config_path}: {exc}"
        ) from exc
    if not isinstance(loaded, dict):
        raise ValueError(
            f"DFlash drafter config.json at {config_path} must be a JSON object"
        )
    return loaded


def dflash2_config_value(config: Mapping[str, Any], key: str) -> Any:
    """Read a DFlash2 knob from the checkpoint config, top level first."""
    dflash_config = config.get("dflash_config")
    if dflash_config is not None and not isinstance(dflash_config, Mapping):
        raise TypeError("DFlash2 dflash_config must be a mapping when provided")
    top_level = _present_or_none(config.get(key))
    if top_level is not None:
        return top_level
    return (
        _present_or_none(dflash_config.get(key)) if dflash_config is not None else None
    )


def resolve_dflash2_block_size(
    drafter_cfg: Mapping[str, Any] | None, config: Mapping[str, Any] | None
) -> int | None:
    """Resolve the trained DFlash2 convolution block size.

    ``drafter.training.dflash2_block_size`` wins over the checkpoint's
    ``block_size`` / ``dflash_config.block_size``. Both vLLM and SGLang
    validators resolve through here so precedence cannot drift.
    """
    training_cfg = (drafter_cfg or {}).get("training") or {}
    block_size = _positive_int_or_none(training_cfg.get("dflash2_block_size"))
    if block_size is None and config is not None:
        block_size = _positive_int_or_none(dflash2_config_value(config, "block_size"))
    return block_size


def validate_dflash2_drafter_config(
    spec_model_path: Any,
    *,
    config: Mapping[str, Any] | None = None,
    engine: str = "vLLM",
    model_path_arg: str = "actor_rollout_ref.rollout.drafter.model_path",
) -> None:
    """Validate that a drafter checkpoint satisfies the DFlash2 runtime schema."""
    if config is None:
        config = load_dflash_drafter_config(spec_model_path)
    if config is None:
        return
    config_path = (
        os.path.join(os.fspath(spec_model_path), "config.json")
        if spec_model_path
        else "<in-memory config>"
    )
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or DFLASH2_SERVABLE_ARCHITECTURES.isdisjoint(
        architectures
    ):
        raise ValueError(
            f"{engine} DFLASH2 requires {model_path_arg} to point "
            "to a DFlash2 drafter checkpoint with architectures in "
            f"{sorted(DFLASH2_SERVABLE_ARCHITECTURES)}; got architectures={architectures!r} "
            f"from {config_path}. Use speculative_algorithm=DFLASH for a plain DFlash drafter."
        )
    missing = [
        key for key in DFLASH2_RUNTIME_KEYS if dflash2_config_value(config, key) is None
    ]
    if missing:
        raise ValueError(
            f"{engine} DFLASH2 requires the drafter config.json to carry the DFlash2 "
            f"hyperparameters {list(DFLASH2_RUNTIME_KEYS)} (top level or under dflash_config); "
            f"missing {missing} in {config_path}."
        )


def validate_sglang_dflash2_block_size(
    drafter_cfg: Mapping[str, Any] | None,
    spec_verify_tokens: Any,
    config: Mapping[str, Any] | None = None,
) -> None:
    """Pin the DFlash2 block to SGLang's ``speculative_num_draft_tokens``.

    Unlike vLLM (block = bonus token + ``num_speculative_tokens``), SGLang's
    DFLASH worker uses ``speculative_num_draft_tokens`` directly as the block
    size (``--speculative-dflash-block-size`` is an alias of it) and only logs a
    warning when it disagrees with the checkpoint. Refuse mismatches up front.
    """
    verify_tokens = _positive_int_or_none(spec_verify_tokens)
    if verify_tokens is None:
        return
    if config is None and drafter_cfg is not None:
        config = load_dflash_drafter_config(drafter_cfg.get("model_path"))
    block_size = resolve_dflash2_block_size(drafter_cfg, config)
    if block_size is None:
        return
    if int(verify_tokens) != int(block_size):
        raise ValueError(
            "DFLASH2 rollout on SGLang requires actor_rollout_ref.rollout.drafter.rollout."
            "spec_verify_tokens == block_size, since SGLang uses speculative_num_draft_tokens "
            f"as the DFlash block size: got spec_verify_tokens={verify_tokens} but "
            f"block_size={block_size} (from drafter.training.dflash2_block_size or the "
            "checkpoint's dflash_config)."
        )
