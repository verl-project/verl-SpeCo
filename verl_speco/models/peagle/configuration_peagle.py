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
"""Configuration for the P-EAGLE (parallel-drafting) draft model."""

from transformers import LlamaConfig

from ..draft_norm import norm_flag
from ..rope_config import is_mrope_config, resolve_rope_config, strip_mrope_config


PEAGLE_ATTENTION_BACKENDS = {"auto", "flex_attention", "sdpa", "eager"}


def normalize_peagle_attention_backend(attention_backend: str | None) -> str:
    backend = str(attention_backend or "auto").strip().lower()
    if backend not in PEAGLE_ATTENTION_BACKENDS:
        raise ValueError(
            "attention_backend must be 'auto', 'flex_attention', 'sdpa' or "
            f"'eager', got {backend!r}"
        )
    return backend


class PeagleConfig(LlamaConfig):
    """Llama-style parallel-drafting EAGLE draft config.

    Extra fields on top of ``LlamaConfig`` (all serialized to config.json so the
    checkpoint reloads / serves unchanged):
        num_draft_layers: number of draft decoder layers (layer 0 is the fused
            ``[embed, hidden]`` layer; deeper layers are vanilla H-dim blocks).
        target_hidden_size: hidden size of the frozen target (aux feature width).
        num_aux_hidden_states: number of target aux layers concatenated into the
            collected feature and fused by ``fc``.
        draft_vocab_size: reduced draft vocabulary (t2d/d2t); defaults to vocab.
        num_depths: number of parallel prediction depths ``K``.
        down_sample_ratio / down_sample_ratio_min: COD geometric decay + floor.
        mask_token_id: token id used for masked (depth>=1) draft slots.
        fc_norm / norm_output: EAGLE-3.1-style toggles.
        attention_backend: ``auto|flex_attention|sdpa|eager``; ``auto`` uses
            flex_attention on CUDA and SDPA elsewhere (e.g. Ascend NPU).
    """

    model_type = "llama_peagle"

    def __init__(
        self,
        num_draft_layers: int = 4,
        target_hidden_size: int | None = None,
        num_aux_hidden_states: int = 3,
        draft_vocab_size: int | None = None,
        num_depths: int = 8,
        down_sample_ratio: float = 0.7,
        down_sample_ratio_min: float = 0.2,
        mask_token_id: int | None = None,
        fc_norm: bool = False,
        norm_output: bool = False,
        attention_backend: str = "auto",
        parallel_drafting: bool = True,
        **kwargs,
    ):
        rope_fields = {
            key: kwargs.pop(key)
            for key in ("rope_theta", "rope_parameters", "rope_scaling")
            if key in kwargs
        }
        if rope_fields and is_mrope_config(rope_fields):
            strip_mrope_config(rope_fields)
        # Resolve raw fields before LlamaConfig.__init__: transformers 4.x
        # injects a default top-level rope_theta and validates rope_scaling
        # eagerly during parent initialization, which would either mask a v5
        # rope_parameters base or reject nested layer-type blocks.
        rope_base, rope_scaling = resolve_rope_config(rope_fields)
        rope_base = float(rope_base)
        canonical_scaling = dict(rope_scaling or {})
        scaling_type = (
            canonical_scaling.get("rope_type")
            or canonical_scaling.get("type")
            or canonical_scaling.get("scaling_type")
        )
        if scaling_type is None or not str(scaling_type).strip():
            canonical_scaling = {"rope_type": "default"}
            legacy_scaling = None
        else:
            scaling_type = str(scaling_type).strip().lower()
            canonical_scaling["rope_type"] = scaling_type
            canonical_scaling.pop("type", None)
            canonical_scaling.pop("scaling_type", None)
            canonical_scaling.pop("rope_theta", None)
            if scaling_type == "default":
                canonical_scaling = {"rope_type": "default"}
                legacy_scaling = None
            else:
                legacy_scaling = dict(canonical_scaling)
        super().__init__(**kwargs)
        self.attention_backend = normalize_peagle_attention_backend(attention_backend)
        # Flatten v4/v5/nested/base-only RoPE into the schemas consumed by
        # transformers 4.x and 5.x LlamaRotaryEmbedding. In transformers 5,
        # rope_scaling is a property alias for rope_parameters; assign the
        # legacy view first, then the canonical v5 parameters.
        self.rope_theta = rope_base
        self.rope_scaling = legacy_scaling
        self.rope_parameters = {**canonical_scaling, "rope_theta": rope_base}
        self.num_draft_layers = int(num_draft_layers)
        self.target_hidden_size = (
            int(target_hidden_size)
            if target_hidden_size is not None
            else self.hidden_size
        )
        self.num_aux_hidden_states = int(num_aux_hidden_states)
        self.draft_vocab_size = (
            int(draft_vocab_size) if draft_vocab_size is not None else self.vocab_size
        )
        self.num_depths = int(num_depths)
        self.down_sample_ratio = float(down_sample_ratio)
        self.down_sample_ratio_min = float(down_sample_ratio_min)
        self.mask_token_id = (
            int(mask_token_id) if mask_token_id is not None else self.vocab_size - 1
        )
        self.fc_norm = norm_flag(fc_norm, "fc_norm")
        self.norm_output = norm_flag(norm_output, "norm_output")
        self.parallel_drafting = bool(parallel_drafting)
