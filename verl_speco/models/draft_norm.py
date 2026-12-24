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
"""Shared draft normalization settings for training, rollout and resume."""

import json
from collections.abc import Mapping
from pathlib import Path


def norm_flag(value, name: str) -> bool:
    """Missing checkpoint flags default to off. Never coerce strings or numbers."""
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean or null, got {value!r}")
    return value


def eagle3_norm_before_fc(config) -> bool:
    """Match vLLM's nested-before-flat checkpoint precedence."""

    def read(obj, key, default=None):
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    value = read(
        read(config, "eagle_config"), "norm_before_fc", read(config, "norm_before_fc")
    )
    return norm_flag(value, "norm_before_fc")


def checkpoint_norms(model_path, algorithm: str) -> dict[str, bool]:
    """Read only config.json, without constructing the model or loading weights."""
    path = Path(model_path) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot verify draft normalization in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    flags = {
        f"{algorithm.lower()}_norm_output": norm_flag(
            config.get("norm_output"), "norm_output"
        )
    }
    if algorithm == "EAGLE3":
        flags["eagle3_norm_before_fc"] = eagle3_norm_before_fc(config)
    return flags


def resolve_draft_norm(training, name: str, checkpoint_value) -> bool:
    """Only standalone training can change the rollout checkpoint's convention."""
    inherited = norm_flag(checkpoint_value, name)
    value = training.get(name)
    if value is None:
        return inherited
    override = norm_flag(value, name)
    if override != inherited and training.get("mode", "online") != "offline":
        raise ValueError(
            f"{name}={override} conflicts with the draft checkpoint ({inherited}). "
            "Online rollout loads the checkpoint directly. Set the override to null "
            "or use a matching draft checkpoint."
        )
    return override
