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
"""Read a target checkpoint tensor without importing drafter model implementations."""

from __future__ import annotations

import glob
import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from verl_speco.producer.target_config import (
    NO_FINAL_NORM_MODEL_TYPES,
    target_uses_final_norm,
)

CHECKPOINT_FINGERPRINT_PREFIX = "target-checkpoint-v1-sha256-"


class AmbiguousCheckpointKeyError(ValueError):
    """Raised when a checkpoint key matches multiple competing tensor candidates."""


def resolve_checkpoint_path(model_path: str) -> Path:
    """Use an existing directory or resolve a Hub model to a single snapshot."""
    path = Path(model_path)
    return path if path.is_dir() else Path(snapshot_download(repo_id=model_path))


def checkpoint_fingerprint(path: Path) -> str:
    """Hash the config and all checkpoint weight files without loading tensors."""
    files = {"config.json"}
    indexes = sorted(path.glob("*.index.json"))
    if indexes:
        for index in indexes:
            with index.open(encoding="utf-8") as stream:
                weight_map = json.load(stream).get("weight_map", {})
            if weight_map:
                files.add(index.name)
                for name in set(weight_map.values()):
                    relative = Path(name)
                    if (
                        relative.is_absolute()
                        or relative.drive
                        or ".." in relative.parts
                    ):
                        raise ValueError(f"Invalid checkpoint shard path: {name!r}")
                    files.add(name)
    else:
        for name in ("model.safetensors", "pytorch_model.bin"):
            if (path / name).is_file():
                files.add(name)
                break
    if len(files) == 1:
        raise FileNotFoundError(f"No checkpoint weights found in {path}")

    digest = hashlib.sha256()
    for name in sorted(files):
        file_digest = hashlib.sha256()
        with (path / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(file_digest.digest())
    return CHECKPOINT_FINGERPRINT_PREFIX + digest.hexdigest()


# Multimodal / conditional-generation targets (e.g. Qwen3.5/3.6/Qwen4 MoE) nest
# the text backbone under ``model.language_model`` (or similar) while the module
# tree built from the config may name it ``model``. Try the common aliases.
_KEY_PREFIX_ALIASES = (
    ("model.", "model.language_model."),
    ("model.", "language_model.model."),
    ("model.", "language_model."),
    ("model.", "model.text_model."),
    ("model.", "model.llm."),
    ("model.", "llm."),
)

_EXPLICIT_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "embed_tokens.weight": (
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.embed_tokens.weight",
        "model.text_model.embed_tokens.weight",
    ),
    "model.embed_tokens.weight": (
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.embed_tokens.weight",
        "model.text_model.embed_tokens.weight",
        "embed_tokens.weight",
    ),
    "lm_head.weight": (
        "language_model.lm_head.weight",
        "model.language_model.lm_head.weight",
        "output.weight",
        "llm.unembed.weight",
    ),
    "model.norm.weight": (
        "model.language_model.norm.weight",
        "language_model.model.norm.weight",
        "language_model.norm.weight",
        "model.text_model.norm.weight",
        "model.llm.norm.weight",
        "llm.norm.weight",
        "backbone.norm_f.weight",
        "norm.weight",
    ),
}

# Known language-model wrapper root prefixes permitted for dot-bounded suffix
# resolution. Using an explicit allowlist instead of an open-ended denylist
# ensures unrecognized auxiliary modules (e.g. ``audio_tower.``, ``projector.``,
# ``unknown_module.``, ``model.custom_head.``) can never hijack a missing
# language-model tensor even when they are the sole candidate with a matching
# suffix.
ALLOWED_LANGUAGE_MODEL_ROOT_PREFIXES: frozenset[str] = frozenset(
    {
        "model",
        "model.language_model",
        "model.language_model.model",
        "language_model",
        "language_model.model",
        "model.text_model",
        "text_model",
        "text_model.model",
        "model.llm",
        "llm",
        "llm.model",
        "transformer",
        "model.transformer",
        "language_model.transformer",
        "backbone",
        "model.backbone",
        "language_model.backbone",
        "decoder",
        "model.decoder",
        "language_model.decoder",
        "base_model",
        "base_model.model",
        "base_model.model.model",
        "base_model.model.language_model",
        "base_model.model.language_model.model",
        "module",
        "module.model",
        "module.language_model",
        "module.model.language_model",
        "_fsdp_wrapped_module",
        "_fsdp_wrapped_module.model",
        "_fsdp_wrapped_module.language_model",
        "_fsdp_wrapped_module.model.language_model",
        "_orig_mod",
        "_orig_mod.model",
        "_orig_mod.language_model",
        "_orig_mod.model.language_model",
    }
)


def _candidate_keys(key: str) -> list[str]:
    candidates = [key]
    seen = {key}
    for alias in _EXPLICIT_KEY_ALIASES.get(key, ()):
        if alias not in seen:
            candidates.append(alias)
            seen.add(alias)
    for prefix, alias in _KEY_PREFIX_ALIASES:
        if key.startswith(prefix):
            mapped = alias + key[len(prefix) :]
            if mapped not in seen:
                candidates.append(mapped)
                seen.add(mapped)
    return candidates


def resolve_checkpoint_key(
    key: str,
    available_keys: Iterable[str],
    *,
    raise_on_ambiguity: bool = True,
) -> str | None:
    """Resolve ``key`` against ``available_keys`` with strict dot boundaries.

    Resolution order:
    1. Exact canonical ``key`` match (always wins if present).
    2. Unique match among known language-backbone aliases (``_candidate_keys``
       excluding ``key``); multiple matching aliases fail closed as ambiguous.
    3. Unique dot-bounded suffix match (``<prefix>.<candidate>``) restricted
       strictly to :data:`ALLOWED_LANGUAGE_MODEL_ROOT_PREFIXES`.

    When ``raise_on_ambiguity=True`` (the default), ambiguous alias or suffix
    matches raise :class:`AmbiguousCheckpointKeyError` (a :class:`ValueError`
    subclass, never a ``KeyError``) so callers such as ``TargetHead``
    distinguish ambiguity from genuine absence and fail closed.
    """
    keys = list(dict.fromkeys(available_keys))
    if not keys:
        return None
    available = set(keys)
    if key in available:
        return key

    candidates = _candidate_keys(key)
    alias_matches = [
        candidate for candidate in candidates[1:] if candidate in available
    ]
    if len(alias_matches) == 1:
        return alias_matches[0]
    if len(alias_matches) > 1:
        if raise_on_ambiguity:
            raise AmbiguousCheckpointKeyError(
                f"Ambiguous checkpoint key {key!r}: multiple aliases matched "
                f"{alias_matches!r}"
            )
        return None

    matched: list[str] = []
    matched_seen: set[str] = set()
    for candidate in candidates:
        suffix = f".{candidate}"
        for existing in keys:
            if existing in matched_seen or not existing.endswith(suffix):
                continue
            prefix = existing[: -len(suffix)]
            if prefix in ALLOWED_LANGUAGE_MODEL_ROOT_PREFIXES:
                matched.append(existing)
                matched_seen.add(existing)
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1 and raise_on_ambiguity:
        raise AmbiguousCheckpointKeyError(
            f"Ambiguous checkpoint key {key!r}: multiple allowed-prefix suffix "
            f"candidates matched {matched!r}"
        )
    return None


def list_checkpoint_keys(model_path: str) -> list[str]:
    """List tensor names in ``model_path`` without loading tensor payloads."""
    if not os.path.exists(model_path):
        model_path = snapshot_download(repo_id=model_path)

    index_paths = sorted(glob.glob(os.path.join(model_path, "*.index.json")))
    if index_paths:
        keys: list[str] = []
        seen: set[str] = set()
        for index_path in index_paths:
            with open(index_path, encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
            for key in weight_map:
                if key not in seen:
                    keys.append(key)
                    seen.add(key)
        return keys

    safetensors_path = os.path.join(model_path, "model.safetensors")
    if os.path.exists(safetensors_path):
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            return list(f.keys())

    pytorch_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(pytorch_path):
        state_dict = torch.load(pytorch_path, map_location="cpu", weights_only=True)
        return list(state_dict.keys())

    return []


def resolve_lm_head_key(
    model_path: str,
    preferred: str = "lm_head.weight",
    *,
    raise_on_ambiguity: bool = True,
) -> str | None:
    """Resolve the language-model ``lm_head`` weight key in ``model_path``."""
    return resolve_checkpoint_key(
        preferred,
        list_checkpoint_keys(model_path),
        raise_on_ambiguity=raise_on_ambiguity,
    )


def resolve_final_norm_key(
    model_path: str,
    preferred: str = "model.norm.weight",
    *,
    raise_on_ambiguity: bool = True,
) -> str | None:
    """Resolve the language-model final norm key in ``model_path``, or ``None``."""
    return resolve_checkpoint_key(
        preferred,
        list_checkpoint_keys(model_path),
        raise_on_ambiguity=raise_on_ambiguity,
    )


def _load_checkpoint_tensor(model_path: str, key: str) -> torch.Tensor:
    if not os.path.exists(model_path):
        model_path = snapshot_download(repo_id=model_path)

    index_paths = sorted(glob.glob(os.path.join(model_path, "*.index.json")))
    if index_paths:
        # Quantized DeepSeek-V4 packages ship multiple indices (a drafter/model
        # index plus a quantized-weights index). Resolve against the union of
        # all index maps so an exact canonical key in a later index always wins
        # over a suffix match in an earlier index and cross-index ambiguities
        # or conflicting shard mappings fail closed.
        all_keys: list[str] = []
        seen_keys: set[str] = set()
        key_to_shards: dict[str, dict[str, list[str]]] = {}
        for index_path in index_paths:
            with open(index_path, encoding="utf-8") as f:
                index_json = json.load(f)
            weight_map = index_json.get("weight_map", {})
            index_name = os.path.basename(index_path)
            for tensor_key, shard_rel in weight_map.items():
                if tensor_key not in seen_keys:
                    all_keys.append(tensor_key)
                    seen_keys.add(tensor_key)
                norm_shard = os.path.normpath(shard_rel)
                key_to_shards.setdefault(tensor_key, {}).setdefault(
                    norm_shard, []
                ).append(index_name)
        resolved_key = resolve_checkpoint_key(key, all_keys, raise_on_ambiguity=True)
        if resolved_key is None:
            raise KeyError(
                f"Tensor {key!r} is not present in any checkpoint index for {model_path}"
            )
        shard_map = key_to_shards[resolved_key]
        if len(shard_map) > 1:
            conflicts = "; ".join(
                f"{shard} <- {', '.join(indexes)}"
                for shard, indexes in sorted(shard_map.items())
            )
            raise AmbiguousCheckpointKeyError(
                f"Checkpoint key {resolved_key!r} maps to multiple distinct shards "
                f"under {model_path}: {conflicts}"
            )
        ckpt_file = os.path.join(model_path, next(iter(shard_map)))
        if ckpt_file.endswith(".safetensors"):
            with safe_open(ckpt_file, framework="pt", device="cpu") as f:
                return f.get_tensor(resolved_key)
        shard = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        if resolved_key not in shard:
            raise ValueError(
                f"Indexed tensor {resolved_key!r} missing from {ckpt_file}"
            )
        return shard[resolved_key]

    safetensors_path = os.path.join(model_path, "model.safetensors")
    if os.path.exists(safetensors_path):
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            resolved_key = resolve_checkpoint_key(
                key, f.keys(), raise_on_ambiguity=True
            )
            if resolved_key is not None:
                return f.get_tensor(resolved_key)
            raise KeyError(f"Tensor {key!r} is not present in {safetensors_path}")

    pytorch_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(pytorch_path):
        state_dict = torch.load(pytorch_path, map_location="cpu", weights_only=True)
        resolved_key = resolve_checkpoint_key(
            key, state_dict.keys(), raise_on_ambiguity=True
        )
        if resolved_key is not None:
            return state_dict[resolved_key]
        raise KeyError(f"Tensor {key!r} is not present in {pytorch_path}")

    raise FileNotFoundError(
        f"No index.json, model.safetensors or pytorch_model.bin found in {model_path}"
    )


__all__ = [
    "ALLOWED_LANGUAGE_MODEL_ROOT_PREFIXES",
    "CHECKPOINT_FINGERPRINT_PREFIX",
    "NO_FINAL_NORM_MODEL_TYPES",
    "AmbiguousCheckpointKeyError",
    "_candidate_keys",
    "_load_checkpoint_tensor",
    "checkpoint_fingerprint",
    "list_checkpoint_keys",
    "resolve_checkpoint_key",
    "resolve_checkpoint_path",
    "resolve_final_norm_key",
    "resolve_lm_head_key",
    "target_uses_final_norm",
]
