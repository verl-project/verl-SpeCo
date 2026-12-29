# Copyright 2026 The verl-SpeCo contributors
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
"""Qwen3 DSpine's published draft configuration and target feature taps."""

from collections.abc import Mapping

from ..dflash.configuration_dflash import DFlashConfig


def _required(config, key):
    value = config.get(key) if isinstance(config, Mapping) else None
    if value is None:
        raise ValueError(f"DSpine checkpoint requires {key}")
    return value


def refinement_head_topk(refine):
    topk = refine.get("head_topk") if isinstance(refine, Mapping) else None
    if type(topk) is not int or not 2 <= topk <= 64 or topk & (topk - 1):
        raise ValueError(
            "DSpine requires selected_prefix_last_write_refine.head_topk "
            "to be an integer power of two in [2, 64]"
        )
    return topk


class DSpineConfig(DFlashConfig):
    # SGLang resolves the Qwen3 backbone from this tag and the drafter from
    # architectures. Keep both intact across SpeCo checkpoint exports.
    model_type = "qwen3"
    has_no_defaults_at_init = True
    is_composition = True  # HF versions predating has_no_defaults_at_init

    def __init__(self, dflash_config=None, block_size=None, **kwargs):
        # Transformers 4.x probes cls() during save_pretrained and handles
        # ValueError for a configuration that has no no-argument constructor.
        if dflash_config is None or block_size is None:
            raise ValueError(
                "DSpine requires dflash_config and block_size from a draft checkpoint"
            )
        spec = dict(dflash_config)
        depth = _required(kwargs, "num_hidden_layers")
        if type(block_size) is not int or type(depth) is not int:
            raise ValueError("DSpine block_size and num_hidden_layers must be integers")
        if block_size < 2 or depth < 1:
            raise ValueError("DSpine needs at least two slots and one decoder layer")
        if kwargs.get("is_causal") is False:
            raise ValueError("DSpine does not support is_causal=false")
        layers = kwargs.get("layer_types") or []
        if kwargs.get("use_sliding_window"):
            window = kwargs.get("sliding_window")
            if type(window) is not int or window < 1:
                raise ValueError("DSpine sliding_window must be a positive integer")
            if (
                kwargs["use_sliding_window"] is not True
                or kwargs.get("is_causal") is not True
                or list(layers) != ["sliding_attention"] * depth
                or kwargs.get("is_hybrid_swa")
            ):
                raise ValueError(
                    "DSpine use_sliding_window requires causal, uniformly "
                    "sliding_attention layer_types and non-hybrid KV"
                )
        else:
            if any(t != "full_attention" for t in layers):
                raise ValueError("DSpine requires full_attention in all layer_types")
            # Converted full-attention checkpoints may retain a disabled size.
            kwargs["sliding_window"] = None
        if (
            spec.get("draft_block_causal") is not True
            or spec.get("selected_prefix_feature_writes") is not True
            or spec.get("selected_prefix_feature_write_mode") != "independent"
            or spec.get("selected_prefix_terminal") is not False
            or spec.get("selected_prefix_feature_next_token_rows", False)
            or spec.get("selected_prefix_feature_reliability") is not None
            or spec.get("selected_prefix_terminal_residual_rank", 0) != 0
        ):
            raise ValueError(
                "Expected the causal, anchor-row DSpine independent-write checkpoint"
            )
        active_layers = _required(spec, "selected_prefix_feature_layers")
        if depth not in active_layers or any(
            not 1 <= i <= depth for i in active_layers
        ):
            raise ValueError(
                "DSpine feature layers must include the final decoder layer"
            )
        bridge = _required(spec, "selected_prefix_code_bridge")
        if min(_required(bridge, k) for k in ("rank", "code_size", "eps")) <= 0:
            raise ValueError("DSpine bridge sizes and epsilon must be positive")
        refine = _required(spec, "selected_prefix_last_write_refine")
        refinement_head_topk(refine)
        if refine.get("kind") != "exact_sender" or refine.get("version", 1) != 1:
            raise ValueError("Expected version 1 exact-sender refinement")

        target_layers = list(_required(spec, "target_layer_ids"))
        if not target_layers:
            raise ValueError("DSpine requires target hidden-state layer IDs")
        for key, value in (
            ("target_layer_ids", target_layers),
            ("num_context_layers", len(target_layers)),
            ("mask_token_id", _required(spec, "mask_token_id")),
            ("target_hidden_size", _required(kwargs, "hidden_size")),
            ("target_num_hidden_layers", _required(kwargs, "num_target_layers")),
        ):
            if key in kwargs and kwargs[key] != value:
                raise ValueError(
                    f"{key} disagrees with the DSpine checkpoint configuration"
                )
            kwargs[key] = value
        kwargs["architectures"] = ["DSpineDraftModel"]
        super().__init__(**kwargs)
        self.dflash_config = spec
        self.block_size = block_size
