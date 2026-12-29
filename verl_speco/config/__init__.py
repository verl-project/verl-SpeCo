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
"""Hydra config package for SPECO."""

from __future__ import annotations

import math
from typing import Any


def config_int(config: Any, key: str, default: int) -> int:
    """Resolve an integer config value, defaulting only when absent or ``None``.

    Unlike ``config.get(key, default) or default`` this keeps an explicit ``0``,
    which several knobs use to mean "fail on the first bad row".
    """
    value = config.get(key)
    return default if value is None else int(value)


def prefetch_depth(config: Any) -> int:
    value = config.get("consumer_prefetch_batches", 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("consumer_prefetch_batches must be a non-negative integer")
    return value


def validate_timeout(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number")


def validate_dspine_source(
    algorithm: str, *, streaming: bool, data_source: str = "online"
) -> None:
    """DSpine consumes complete file records with verified target metadata."""
    if algorithm.strip().upper() == "DSPINE" and (
        streaming or data_source.strip().lower() == "saved_hidden"
    ):
        raise ValueError(
            "DSpine standalone training requires offline features. "
            "Streaming tq, ray_reference and data_source=saved_hidden are unsupported. "
            "Use draft_train_launcher with feature_store.type=vllm_safetensors."
        )


__all__ = ["config_int", "prefetch_depth", "validate_dspine_source", "validate_timeout"]
