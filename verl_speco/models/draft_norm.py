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
from importlib import metadata
from pathlib import Path
from typing import Literal

from packaging.version import InvalidVersion, Version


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


def _checkpoint_config(model_path) -> dict:
    """Read only config.json, without constructing the model or loading weights."""
    path = Path(model_path) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot verify draft normalization in {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return config


def checkpoint_norms(model_path, algorithm: str) -> dict[str, bool]:
    return _config_norms(_checkpoint_config(model_path), algorithm)


def _config_norms(config: dict, algorithm: str) -> dict[str, bool]:
    flags = {
        f"{algorithm.lower()}_norm_output": norm_flag(
            config.get("norm_output"), "norm_output"
        )
    }
    if algorithm == "EAGLE3":
        flags["eagle3_norm_before_fc"] = eagle3_norm_before_fc(config)
    return flags


def _require_engine_version(engine: str, minimum: str, feature: str) -> None:
    requirement = f"Online EAGLE3 {feature} requires {engine}>={minimum}"
    try:
        installed = Version(metadata.version(engine))
    except (metadata.PackageNotFoundError, InvalidVersion) as exc:
        raise ValueError(
            f"{requirement}. Cannot determine the installed version."
        ) from exc
    if installed < Version(minimum):
        raise ValueError(
            f"{requirement}, found {installed}. Upgrade the rollout engine or use a compatible checkpoint."
        )


def validate_online_eagle3_norm(
    drafter: Mapping, engine: Literal["vllm", "sglang"], model_path
) -> None:
    """Validate the checkpoint the engine will actually read, even without an override."""
    training = drafter.get("training") or {}
    if not drafter.get("enable_drafter_training") or training.get("mode") == "offline":
        return
    original = drafter.get("model_path")
    # Only a new draft built from the target lacks a checkpoint. Never skip
    # an existing directory with a missing or unreadable config.json.
    if (
        original == model_path
        and (not model_path or not Path(model_path).exists())
        and not training.get("eagle3_norm_output")
        and not training.get("eagle3_norm_before_fc")
    ):
        return
    if not original or not model_path:
        raise ValueError(
            "Online EAGLE3 requires both drafter.model_path and speculative_config.model"
        )

    config = _checkpoint_config(model_path)
    flags = _config_norms(config, "EAGLE3")
    if original != model_path:
        for key, value in checkpoint_norms(original, "EAGLE3").items():
            if flags[key] != value:
                raise ValueError(
                    f"Online EAGLE3 {key} differs between drafter.model_path "
                    f"({value}) and final speculative_config.model ({flags[key]}). "
                    "Remove the model override or use a matching draft checkpoint."
                )

    before_fc = flags["eagle3_norm_before_fc"]
    if engine == "vllm":
        # vLLM-Ascend also uses vLLM's Eagle3LlamaForCausalLM. Before 0.22
        # it reads only the flat flag, including when a nested false overrides true.
        if before_fc != norm_flag(config.get("norm_before_fc"), "norm_before_fc"):
            _require_engine_version(engine, "0.22.0", "eagle_config.norm_before_fc")
        elif flags["eagle3_norm_output"]:
            _require_engine_version(engine, "0.22.0", "norm_output")
        elif before_fc:
            _require_engine_version(engine, "0.18.0", "norm_before_fc")
    elif before_fc:
        _require_engine_version(engine, "0.5.17", "norm_before_fc")
    elif flags["eagle3_norm_output"]:
        _require_engine_version(engine, "0.5.12", "norm_output")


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
