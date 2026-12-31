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
from dataclasses import dataclass
from typing import Any, Protocol

from torch import nn
from transformers import PretrainedConfig


from .profile import TargetAttentionProfile


@dataclass(frozen=True)
class DraftAttentionSpec:
    name: str
    config_kwargs: dict[str, Any]


def positive_dimension(name: str, value: Any) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


class DraftAttentionKind(Protocol):
    name: str
    config_fields: tuple[str, ...]
    target_attention_types: tuple[str, ...]
    draft_models: frozenset[str]

    def window_config(self, window: int | None, num_layers: int) -> dict[str, Any]: ...

    def validate_serving(self, config: dict[str, Any]) -> None: ...

    def resolve_layer(
        self, profile: TargetAttentionProfile, index: int
    ) -> dict[str, Any]: ...

    def cache_bytes(
        self, config: Any, context_len: int, dtype_bytes: int, tp_size: int
    ) -> int: ...

    def validate(self, config: PretrainedConfig) -> None: ...

    def detect(self, fields: dict) -> bool: ...

    def build_attention(
        self, config: PretrainedConfig, layer_idx: int
    ) -> nn.Module: ...
