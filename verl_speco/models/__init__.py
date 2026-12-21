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
"""
Modeling components and configuration helpers for supported drafter families.

Implementations are imported lazily (PEP 562): ``from verl_speco.models import
X`` keeps working, while leaf imports such as
``verl_speco.models.dsv4_dspark.weights`` no longer drag in the whole drafter
stack (dflash -> transformers -> torch_npu probe) — CPU-only environments and
pure mapping/dequantization tests stay importable.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - static-analysis only
    from .auto import AutoDraftModelConfig, AutoEagle3DraftModel
    from .dflare import DFlareConfig, DFlareDraftModel
    from .dflash import DFlashConfig, DFlashDraftModel
    from .eagle.llama_eagle import LlamaForCausalLMEagle3
    from .lilicorr import LiLiCorrConfig, LiLiCorrDraftModel
    from .target import TargetHead

# __all__ defines what is exported when someone does 'from modeling import *'
__all__ = [
    "AutoDraftModelConfig",
    "AutoEagle3DraftModel",
    "DFlareConfig",
    "DFlareDraftModel",
    "DFlashConfig",
    "DFlashDraftModel",
    "LiLiCorrConfig",
    "LiLiCorrDraftModel",
    "LlamaForCausalLMEagle3",
    "TargetHead",
]

_EXPORTS = {
    "DFlareConfig": ("verl_speco.models.dflare", "DFlareConfig"),
    "DFlareDraftModel": ("verl_speco.models.dflare", "DFlareDraftModel"),
    "DFlashConfig": ("verl_speco.models.dflash", "DFlashConfig"),
    "DFlashDraftModel": ("verl_speco.models.dflash", "DFlashDraftModel"),
    "LlamaForCausalLMEagle3": (
        "verl_speco.models.eagle.llama_eagle",
        "LlamaForCausalLMEagle3",
    ),
    "AutoDraftModelConfig": ("verl_speco.models.auto", "AutoDraftModelConfig"),
    "AutoEagle3DraftModel": ("verl_speco.models.auto", "AutoEagle3DraftModel"),
    "LiLiCorrConfig": ("verl_speco.models.lilicorr", "LiLiCorrConfig"),
    "LiLiCorrDraftModel": ("verl_speco.models.lilicorr", "LiLiCorrDraftModel"),
    "TargetHead": ("verl_speco.models.target", "TargetHead"),
}


_SUBMODULES = frozenset(
    {
        "auto",
        "dflare",
        "dflash",
        "dflash2",
        "domino",
        "dspark",
        "dsv4_dspark",
        "eagle",
        "eagle1",
        "lilicorr",
        "peagle",
        "target",
    }
)


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        value = getattr(importlib.import_module(module_name), attr)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        value = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_SUBMODULES))