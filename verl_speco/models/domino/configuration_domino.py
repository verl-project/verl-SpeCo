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
from __future__ import annotations

import json
import os
from copy import deepcopy

from verl_speco.checkpoint_metadata import (
    drop_null_fields,
    sync_eagle_aux_layer_ids,
    validate_loss_recipe_value,
)
from verl_speco.models.dflash import DFlashConfig

_RUNTIME_DFLASH_KEYS = (
    "block_size",
    "num_anchors",
    "loss_decay_gamma",
    "projector_type",
    "emb_dim",
    "gru_hidden_dim",
    "pure_draft_prefix_len",
    "target_layer_ids",
    "num_context_layers",
    "num_target_layers",
    "target_num_hidden_layers",
    "mask_token_id",
)


class DominoConfig(DFlashConfig):
    """Configuration for the Domino draft model.

    Domino uses the same target-hidden-state context backbone as DFlash and adds
    a causal correction head (a prefix GRU plus a low-rank ``embed_proj`` that
    produces a per-position logit delta). Enabled via ``projector_type='domino'``.
    """

    model_type = "domino"

    def __init__(
        self,
        *args,
        block_size: int = 16,
        num_anchors: int = 512,
        loss_decay_gamma: float = 7.0,
        projector_type: str = "domino",
        emb_dim: int = 256,
        gru_hidden_dim: int = 1024,
        pure_draft_prefix_len: int = 1,
        shift_label: bool = True,
        lambda_base_start: float = 1.0,
        lambda_base_decay_steps: int = 2000,
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", None)
        super().__init__(*args, **kwargs)
        self.architectures = architectures or ["DominoDraftModel"]
        self.block_size = int(block_size)
        self.num_anchors = int(num_anchors)
        self.loss_decay_gamma = validate_loss_recipe_value(
            "loss_decay_gamma", loss_decay_gamma
        )
        self.projector_type = str(projector_type)
        self.emb_dim = int(emb_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.pure_draft_prefix_len = int(pure_draft_prefix_len)
        self.shift_label = bool(shift_label)
        self.lambda_base_start = float(lambda_base_start)
        self.lambda_base_decay_steps = int(lambda_base_decay_steps)

    def to_dict(self) -> dict:
        """Export the DFlash-compatible projector block used by serving."""
        config = super().to_dict()
        gamma = validate_loss_recipe_value("loss_decay_gamma", self.loss_decay_gamma)
        config["loss_decay_gamma"] = gamma
        dflash_config = dict(config.get("dflash_config") or {})
        for key in _RUNTIME_DFLASH_KEYS:
            value = gamma if key == "loss_decay_gamma" else getattr(self, key)
            if value is not None:
                dflash_config[key] = value
        config["dflash_config"] = dflash_config
        target_layer_ids = config.get("target_layer_ids")
        if target_layer_ids is not None:
            sync_eagle_aux_layer_ids(
                config, [int(layer_id) for layer_id in target_layer_ids]
            )
        return config

    @classmethod
    def from_domino_pretrained(cls, model_path: str):
        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        config["model_type"] = cls.model_type
        config["architectures"] = ["DominoDraftModel"]
        # External/older Domino checkpoints may keep the serving/runtime knobs
        # only in the DFlash-compatible block. Lift missing flat values so a
        # plain load/export round-trip preserves them instead of substituting
        # class defaults. A flat value still wins when both are present.
        dflash_config = config.get("dflash_config")
        if isinstance(dflash_config, dict):
            for key in _RUNTIME_DFLASH_KEYS:
                if config.get(key) is None and dflash_config.get(key) is not None:
                    config[key] = deepcopy(dflash_config[key])
        drop_null_fields(
            config,
            (
                "block_size",
                "num_anchors",
                "loss_decay_gamma",
                "projector_type",
                "emb_dim",
                "gru_hidden_dim",
                "pure_draft_prefix_len",
            ),
        )
        config.setdefault("projector_type", "domino")
        return cls.from_dict(config)
