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

from ..dflash.configuration_dflash import DFlashConfig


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
        depth = int(kwargs["num_hidden_layers"])
        if block_size < 2 or depth < 1:
            raise ValueError("DSpine needs at least two slots and one decoder layer")
        if kwargs.get("is_causal") is False:
            raise ValueError("DSpine does not support is_causal=false")
        if kwargs.get("use_sliding_window") or kwargs.get("sliding_window") is not None:
            raise ValueError(
                "DSpine does not support use_sliding_window or sliding_window"
            )
        if any(t != "full_attention" for t in (kwargs.get("layer_types") or [])):
            raise ValueError("DSpine requires full_attention in all layer_types")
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
        active_layers = spec["selected_prefix_feature_layers"]
        if depth not in active_layers or any(
            not 1 <= i <= depth for i in active_layers
        ):
            raise ValueError(
                "DSpine feature layers must include the final decoder layer"
            )
        bridge = spec["selected_prefix_code_bridge"]
        if min(bridge["rank"], bridge["code_size"], bridge["eps"]) <= 0:
            raise ValueError("DSpine bridge sizes and epsilon must be positive")
        refine = spec["selected_prefix_last_write_refine"]
        topk = refine["head_topk"]
        if (
            refine.get("kind") != "exact_sender"
            or refine.get("version", 1) != 1
            or not 2 <= topk <= 64
            or topk & (topk - 1)
        ):
            raise ValueError(
                "Expected version 1 exact-sender refinement with a power-of-two head_topk"
            )

        target_layers = list(spec["target_layer_ids"])
        if not target_layers:
            raise ValueError("DSpine requires target hidden-state layer IDs")
        for key, value in (
            ("target_layer_ids", target_layers),
            ("num_context_layers", len(target_layers)),
            ("mask_token_id", spec["mask_token_id"]),
        ):
            if key in kwargs and kwargs[key] != value:
                raise ValueError(
                    f"{key} disagrees with the DSpine checkpoint configuration"
                )
            kwargs[key] = value
        kwargs.setdefault("target_hidden_size", kwargs["hidden_size"])
        kwargs.setdefault("target_num_hidden_layers", kwargs["num_target_layers"])
        kwargs["architectures"] = ["DSpineDraftModel"]
        super().__init__(**kwargs)
        self.dflash_config = spec
        self.block_size = block_size
