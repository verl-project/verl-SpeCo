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

# Module-path segments belonging to auxiliary towers, per-layer blocks, PLE
# modules, or MTP heads rather than the language model's top-level weights.
_EXCLUDED_AUX_SEGMENTS: frozenset[str] = frozenset(
    {
        "audio",
        "blocks",
        "layers",
        "merger",
        "mm_projector",
        "mtp",
        "multi_modal_projector",
        "ple",
        "vision",
        "visual",
    }
)
_EXCLUDED_AUX_SEGMENT_PREFIXES: tuple[str, ...] = (
    "audio_",
    "mtp_",
    "vision_",
    "visual_",
)

_TOP_LEVEL_LANGUAGE_KEYS: frozenset[str] = frozenset(
    {
        "embed_tokens.weight",
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "norm.weight",
    }
)
_TOP_LEVEL_LANGUAGE_SUFFIXES: tuple[str, ...] = (
    ".embed_tokens.weight",
    ".lm_head.weight",
    ".norm.weight",
    ".final_layer_norm.weight",
    ".ln_f.weight",
)


def _has_excluded_aux_segment(prefix: str) -> bool:
    if not prefix:
        return False
    return any(
        seg in _EXCLUDED_AUX_SEGMENTS or seg.startswith(_EXCLUDED_AUX_SEGMENT_PREFIXES)
        for seg in prefix.split(".")
        if seg
    )


def _is_top_level_language_tensor(key: str) -> bool:
    if key in _TOP_LEVEL_LANGUAGE_KEYS:
        return True
    for suffix in _TOP_LEVEL_LANGUAGE_SUFFIXES:
        if key.endswith(suffix):
            prefix = key[: -len(suffix)]
            return not _has_excluded_aux_segment(prefix)
    return False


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


def resolve_checkpoint_key(key: str, available_keys: Iterable[str]) -> str | None:
    """Resolve ``key`` against ``available_keys`` with strict dot boundaries.

    Tries exact match and known language-backbone aliases first, then falls back
    to unique dot-bounded suffix matching (``.<candidate>``) so partial segment
    names such as ``hc_norm.weight`` or ``q_norm.weight`` never match
    ``norm.weight``. For top-level language tensors (``embed_tokens.weight``,
    ``lm_head.weight``, ``model.norm.weight``), keys inside auxiliary
    vision/audio/MTP/PLE/per-layer modules are excluded so they cannot hijack a
    missing language-model tensor (e.g. Qwen4's absent final norm). Ambiguous
    suffix matches (more than one valid key) return ``None`` rather than
    picking arbitrarily so callers fail closed.
    """
    keys = list(dict.fromkeys(available_keys))
    if not keys:
        return None
    available = set(keys)
    exclude_aux = _is_top_level_language_tensor(key)
    candidates = _candidate_keys(key)
    for candidate in candidates:
        if candidate in available:
            return candidate
    for candidate in candidates:
        suffix = f".{candidate}"
        matches = [
            k
            for k in keys
            if k.endswith(suffix)
            and not (exclude_aux and _has_excluded_aux_segment(k[: -len(suffix)]))
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return None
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
    model_path: str, preferred: str = "lm_head.weight"
) -> str | None:
    """Resolve the language-model ``lm_head`` weight key in ``model_path``."""
    return resolve_checkpoint_key(preferred, list_checkpoint_keys(model_path))


def resolve_final_norm_key(
    model_path: str, preferred: str = "model.norm.weight"
) -> str | None:
    """Resolve the language-model final norm key in ``model_path``, or ``None``."""
    return resolve_checkpoint_key(preferred, list_checkpoint_keys(model_path))


def _load_checkpoint_tensor(model_path: str, key: str) -> torch.Tensor:
    if not os.path.exists(model_path):
        model_path = snapshot_download(repo_id=model_path)

    index_paths = sorted(glob.glob(os.path.join(model_path, "*.index.json")))
    if index_paths:
        # Quantized DeepSeek-V4 packages ship multiple indices (a drafter/model
        # index plus a quantized-weights index); search each for the key instead
        # of rejecting the checkpoint.
        for index_path in index_paths:
            with open(index_path, encoding="utf-8") as f:
                index_json = json.load(f)
            weight_map = index_json.get("weight_map", {})
            resolved_key = resolve_checkpoint_key(key, weight_map.keys())
            if resolved_key is None:
                continue
            ckpt_file = os.path.join(model_path, weight_map[resolved_key])
            if ckpt_file.endswith(".safetensors"):
                with safe_open(ckpt_file, framework="pt", device="cpu") as f:
                    return f.get_tensor(resolved_key)
            shard = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            if resolved_key not in shard:
                raise ValueError(
                    f"Indexed tensor {resolved_key!r} missing from {ckpt_file}"
                )
            return shard[resolved_key]
        raise KeyError(
            f"Tensor {key!r} is not present in any checkpoint index for {model_path}"
        )

    safetensors_path = os.path.join(model_path, "model.safetensors")
    if os.path.exists(safetensors_path):
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            resolved_key = resolve_checkpoint_key(key, f.keys())
            if resolved_key is not None:
                return f.get_tensor(resolved_key)
            raise KeyError(f"Tensor {key!r} is not present in {safetensors_path}")

    pytorch_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.exists(pytorch_path):
        state_dict = torch.load(pytorch_path, map_location="cpu", weights_only=True)
        resolved_key = resolve_checkpoint_key(key, state_dict.keys())
        if resolved_key is not None:
            return state_dict[resolved_key]
        raise KeyError(f"Tensor {key!r} is not present in {pytorch_path}")

    raise FileNotFoundError(
        f"No index.json, model.safetensors or pytorch_model.bin found in {model_path}"
    )


__all__ = [
    "CHECKPOINT_FINGERPRINT_PREFIX",
    "NO_FINAL_NORM_MODEL_TYPES",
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
