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
"""Serving contracts for DFlash-family checkpoints. Keep engine imports lazy."""

from dataclasses import dataclass
from importlib import import_module


class UnsupportedDraftRuntime(ValueError):
    """The training checkpoint is valid but cannot serve on this platform."""


@dataclass(frozen=True)
class RuntimeBinding:
    architecture: str
    model_type: str
    impl: str | None = None
    sliding_window: bool = True
    online_update: bool = True

    def probe(self):
        if self.impl is None:
            try:
                registry = import_module("vllm.model_executor.models").ModelRegistry
                registry.resolve_model_cls([self.architecture])
            except (ImportError, AttributeError, OSError, ValueError) as exc:
                raise UnsupportedDraftRuntime(
                    f"Missing draft implementation for {self.architecture}"
                ) from exc
            return
        module, name = self.impl.split(":")
        try:
            if not callable(getattr(import_module(module), name)):
                raise UnsupportedDraftRuntime(
                    f"Invalid draft implementation {self.impl}"
                )
        except (ImportError, AttributeError, OSError) as exc:
            raise UnsupportedDraftRuntime(
                f"Missing draft implementation {self.impl}"
            ) from exc


GQA_DSPARK = RuntimeBinding(
    "Qwen3DSparkModel",
    "qwen3",
    "vllm.model_executor.models.qwen3_dflash:DFlashQwen3ForCausalLM",
)
MLA_DSPARK = RuntimeBinding(
    "Glm5DSparkForCausalLM",
    # Use the standard dense MLA config loader. Architecture dispatch still
    # selects Glm5DSparkForCausalLM in vLLM-Ascend. V2 also avoids the
    # engine's unconditional DeepSeek-V3-to-MTP configuration rewrite.
    "deepseek_v2",
    "vllm_ascend.models.glm5_dspark:Glm5DSparkForCausalLM",
    sliding_window=False,
    online_update=False,
)
MLA_DSPARK_GPU = RuntimeBinding(
    MLA_DSPARK.architecture,
    MLA_DSPARK.model_type,
    "vllm.models.kimi_k3.nvidia.glm5_dspark:Glm5DSparkForCausalLM",
    sliding_window=False,
    online_update=False,
)
MLA_WEIGHT_NAMES = {
    "fc.weight": "context_proj.weight",
    "hidden_norm.weight": "context_norm.weight",
    "norm.weight": "final_norm.weight",
}
RUNTIME_BINDINGS = {
    (model, "gqa", platform): binding
    for model, binding in {
        "dspark": GQA_DSPARK,
        "dflash": RuntimeBinding("DFlashDraftModel", "dflash"),
        "dflash2": RuntimeBinding("DFlash2DraftModel", "dflash2"),
        "domino": RuntimeBinding("DominoDraftModel", "domino"),
    }.items()
    for platform in ("vllm", "vllm_ascend")
}
RUNTIME_BINDINGS["dspark", "gqa", "vllm_ascend"] = RuntimeBinding(
    GQA_DSPARK.architecture,
    GQA_DSPARK.model_type,
    "vllm_ascend.models.qwen3_dspark:AscendQwen3DSparkForCausalLM",
)
# The GPU adapter is an experimental upstream patch, enabled only when its
# actual module can be imported. Never alias this architecture to the K3 model.
RUNTIME_BINDINGS["dspark", "mla", "vllm_ascend"] = MLA_DSPARK


def _validate_bindings():
    identities = {}
    for (model, kind, _platform), binding in RUNTIME_BINDINGS.items():
        identity = (binding.architecture, binding.model_type)
        previous = identities.setdefault((model, kind), identity)
        if previous != identity:
            raise ValueError(f"Inconsistent runtime identity for {model} {kind}")


_validate_bindings()


def resolve_export_platform(platform=None):
    if platform is None:
        import torch

        return (
            "vllm_ascend"
            if hasattr(torch, "npu") and torch.npu.is_available()
            else "vllm"
        )
    if platform not in ("vllm", "vllm_ascend"):
        raise ValueError(
            f"Invalid export_platform={platform!r}. Expected vllm or vllm_ascend"
        )
    return platform


def runtime_binding(model, kind, platform):
    binding = RUNTIME_BINDINGS.get((model, kind, platform))
    if binding is None and (model, kind, platform) == ("dspark", "mla", "vllm"):
        try:
            MLA_DSPARK_GPU.probe()
        except UnsupportedDraftRuntime as exc:
            raise UnsupportedDraftRuntime(
                "No vllm binding for dspark draft_attn=mla. "
                "The experimental GLM GPU adapter must be installed in vLLM."
            ) from exc
        binding = MLA_DSPARK_GPU
    if binding is None:
        raise UnsupportedDraftRuntime(
            f"No {platform} binding for {model} draft_attn={kind}"
        )
    return binding


def validate_runtime(model, config, platform, *, probe=False):
    kind = config.get("draft_attn", "gqa")
    binding = runtime_binding(model, kind, platform)
    if not binding.sliding_window and (
        config.get("sliding_window") is not None
        or "sliding_attention" in (config.get("layer_types") or [])
    ):
        raise UnsupportedDraftRuntime(
            f"{binding.architecture} does not support sliding windows"
        )
    from verl_speco.models.dflash.draft_attention import get_draft_attention

    try:
        get_draft_attention(kind).validate_serving(config)
        if (
            model == "dspark"
            and kind == "mla"
            and config.get("markov_head_type", "vanilla") != "vanilla"
        ):
            raise ValueError("DSpark MLA serving requires the vanilla Markov head")
    except ValueError as exc:
        raise UnsupportedDraftRuntime(str(exc)) from exc
    if probe:
        binding.probe()
    return binding
