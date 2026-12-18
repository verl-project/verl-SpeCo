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
"""DSV4-Flash DSpark draft model package.

Exposes the config, the sparse-backbone draft model, and the released-weight
loader (key mapping + FP8/FP4/INT8/BF16 dequantization).

The modeling modules are imported lazily (PEP 562): the weights loader only
needs ``torch``, so CPU-only environments without a usable transformers /
torch_npu stack can still import ``verl_speco.models.dsv4_dspark.weights`` (and
run its mapping/dequantization tests) while the modeling import stays available
on the training path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "DSV4DSparkConfig",
    "DSV4DSparkDraftModel",
    "load_released_draft",
    "map_released_key",
    "_BackboneConfig",
]
_SUBMODULES = frozenset(
    {"backbone", "configuration_dsv4_dspark", "modeling_dsv4_dspark", "weights"}
)

if TYPE_CHECKING:  # pragma: no cover - static-analysis only
    from .configuration_dsv4_dspark import DSV4DSparkConfig
    from .modeling_dsv4_dspark import DSV4DSparkDraftModel, _BackboneConfig
    from .weights import load_released_draft, map_released_key

else:

    def __getattr__(name: str):
        if name in _SUBMODULES:
            import importlib

            value = importlib.import_module(f"{__name__}.{name}")
            globals()[name] = value
            return value
        if name == "DSV4DSparkConfig":
            from .configuration_dsv4_dspark import DSV4DSparkConfig

            globals()[name] = DSV4DSparkConfig
            return DSV4DSparkConfig
        if name == "DSV4DSparkDraftModel":
            from .modeling_dsv4_dspark import DSV4DSparkDraftModel

            globals()[name] = DSV4DSparkDraftModel
            return DSV4DSparkDraftModel
        if name == "_BackboneConfig":
            from .modeling_dsv4_dspark import _BackboneConfig

            globals()[name] = _BackboneConfig
            return _BackboneConfig
        if name in ("load_released_draft", "map_released_key"):
            from . import weights

            value = getattr(weights, name)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))
