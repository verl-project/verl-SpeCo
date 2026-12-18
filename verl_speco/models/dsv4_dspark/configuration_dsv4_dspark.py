# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DSV4-Flash DSpark configuration.

Extends :class:`DSparkConfig` with the DeepSeek-V4-Flash backbone
hyperparameters (latent attention, MoE and mHC), mirroring the released config.
"""

from __future__ import annotations

import logging

from verl_speco.checkpoint_metadata import (
    DSPARK_CONFIDENCE_KEYS,
    DSPARK_LOSS_RECIPE_KEYS,
    DSPARK_RUNTIME_ALIAS_KEYS,
    DSPARK_VARIANT_RUNTIME_KEYS,
    lift_aux_hidden_state_layer_ids,
    lift_runtime_alias_fields,
    lift_variant_fields,
    warn_conflicting_runtime_metadata,
)
from verl_speco.models.dspark import DSparkConfig

logger = logging.getLogger(__name__)


DSV4_SCORING_FUNCS = frozenset({"softmax", "sigmoid", "sqrtsoftplus"})

DSV4_VARIANT_KEYS = (
    "dsv4_num_heads",
    "dsv4_head_dim",
    "dsv4_rope_head_dim",
    "dsv4_q_lora_rank",
    "dsv4_o_lora_rank",
    "dsv4_o_groups",
    "dsv4_window_size",
    "dsv4_rope_theta",
    "dsv4_rope_factor",
    "dsv4_original_seq_len",
    "dsv4_beta_fast",
    "dsv4_beta_slow",
    "dsv4_n_routed_experts",
    "dsv4_n_shared_experts",
    "dsv4_n_activated_experts",
    "dsv4_moe_inter_dim",
    "dsv4_score_func",
    "dsv4_route_scale",
    "dsv4_swiglu_limit",
    "dsv4_hc_mult",
    "dsv4_hc_sinkhorn_iters",
    "dsv4_hc_eps",
    "norm_topk_prob",
)


def resolve_scoring_func(value: object) -> str | None:
    """Return a supported serving scoring function, or None when unset/invalid."""
    if value is None:
        return None
    value = str(value)
    return value if value in DSV4_SCORING_FUNCS else None


def resolve_norm_topk_prob(value: object) -> bool:
    """Normalize ``norm_topk_prob`` to the boolean the fused router consumes.

    The pinned vLLM-Ascend fused router evaluates
    ``int(config.norm_topk_prob)``, so a JSON ``null`` cannot be passed through
    to serving. Treat null as the documented default (true), and reject other
    unsupported values early instead of letting ``int(None)`` fail at serving
    time. SpeCo normalizes the value when it loads *and* exports a config.
    """
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise TypeError(
        "norm_topk_prob must be a boolean or null, "
        f"got {type(value).__name__}: {value!r}"
    )


class DSV4DSparkConfig(DSparkConfig):
    model_type = "dsv4_dspark"

    def __init__(
        self,
        *args,
        dsv4_num_heads: int = 64,
        dsv4_head_dim: int = 512,
        dsv4_rope_head_dim: int = 64,
        dsv4_q_lora_rank: int = 1024,
        dsv4_o_lora_rank: int = 1024,
        dsv4_o_groups: int = 8,
        dsv4_window_size: int = 128,
        dsv4_rope_theta: float = 10000.0,
        dsv4_rope_factor: float = 16.0,
        dsv4_original_seq_len: int = 65536,
        dsv4_beta_fast: float = 32.0,
        dsv4_beta_slow: float = 1.0,
        dsv4_n_routed_experts: int = 256,
        dsv4_n_shared_experts: int = 1,
        dsv4_n_activated_experts: int = 6,
        dsv4_moe_inter_dim: int = 2048,
        dsv4_score_func: str = "sqrtsoftplus",
        dsv4_route_scale: float = 1.5,
        dsv4_swiglu_limit: float = 10.0,
        dsv4_hc_mult: int = 4,
        dsv4_hc_sinkhorn_iters: int = 20,
        dsv4_hc_eps: float = 1e-6,
        norm_topk_prob: bool | None = None,
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", None) or ["DSV4DSparkDraftModel"]
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rope_theta = kwargs.get("rope_theta", 10000.0)
        super().__init__(*args, architectures=architectures, **kwargs)
        self.norm_topk_prob = resolve_norm_topk_prob(norm_topk_prob)
        self.dsv4_num_heads = int(dsv4_num_heads)
        self.dsv4_head_dim = int(dsv4_head_dim)
        self.dsv4_rope_head_dim = int(dsv4_rope_head_dim)
        self.dsv4_q_lora_rank = int(dsv4_q_lora_rank)
        self.dsv4_o_lora_rank = int(dsv4_o_lora_rank)
        self.dsv4_o_groups = int(dsv4_o_groups)
        self.dsv4_window_size = int(dsv4_window_size)
        self.dsv4_rope_theta = float(dsv4_rope_theta)
        self.dsv4_rope_factor = float(dsv4_rope_factor)
        self.dsv4_original_seq_len = int(dsv4_original_seq_len)
        self.dsv4_beta_fast = float(dsv4_beta_fast)
        self.dsv4_beta_slow = float(dsv4_beta_slow)
        self.dsv4_n_routed_experts = int(dsv4_n_routed_experts)
        self.dsv4_n_shared_experts = int(dsv4_n_shared_experts)
        self.dsv4_n_activated_experts = int(dsv4_n_activated_experts)
        self.dsv4_moe_inter_dim = int(dsv4_moe_inter_dim)
        self.dsv4_score_func = str(dsv4_score_func)
        self.dsv4_route_scale = float(dsv4_route_scale)
        self.dsv4_swiglu_limit = float(dsv4_swiglu_limit)
        self.dsv4_hc_mult = int(dsv4_hc_mult)
        self.dsv4_hc_sinkhorn_iters = int(dsv4_hc_sinkhorn_iters)
        self.dsv4_hc_eps = float(dsv4_hc_eps)

    def to_dict(self) -> dict:
        config = super().to_dict()
        variant = config.get("dsv4_dspark_config")
        for key in DSV4_VARIANT_KEYS:
            value = getattr(self, key)
            config[key] = value
            if isinstance(variant, dict):
                variant[key] = value
        return config

    def to_diff_dict(self) -> dict:
        config = super().to_diff_dict()
        # PretrainedConfig may omit values equal to the class default; serving
        # still needs an explicit bool because pinned vLLM-Ascend cannot
        # normalize a missing/null ``norm_topk_prob``.
        config["norm_topk_prob"] = bool(self.norm_topk_prob)
        return config

    @classmethod
    def from_dsv4_dspark_dict(cls, config: dict) -> DSV4DSparkConfig:
        from copy import deepcopy

        source_config = deepcopy(config)
        internal_config = deepcopy(config)
        internal_config["model_type"] = cls.model_type
        if (
            "norm_topk_prob" in internal_config
            and internal_config["norm_topk_prob"] is None
        ):
            logger.warning(
                "DSV4 config has norm_topk_prob=null; normalizing to the documented "
                "default (true) for training and SpeCo exports. Pinned vLLM-Ascend "
                "requires an explicit boolean when serving a raw checkpoint."
            )
        # The released checkpoint records the noise token as
        # ``dspark_noise_token_id``; the shared alias lift below maps it (and
        # ``dspark_mask_token_id`` / ``dsv4_dspark_mask_token_id``) onto
        # ``mask_token_id`` after canonical and variant fields are considered.
        # Serving reads the standard ``scoring_func`` field, while the DSV4
        # backbone reads the internal ``dsv4_score_func`` spelling. The standard
        # field is authoritative because it is what vLLM serves. Older SpeCo
        # exports can contain both fields with a stale internal default
        # (``scoring_func=softmax`` + ``dsv4_score_func=sqrtsoftplus``); prefer
        # the serving field and warn instead of rejecting that checkpoint in
        # Router's fail-closed ``norm_topk_prob`` check.
        scoring_func = internal_config.get("scoring_func")
        if scoring_func is not None:
            internal_score_func = internal_config.get("dsv4_score_func")
            if internal_score_func is None:
                internal_config["dsv4_score_func"] = str(scoring_func)
            elif str(internal_score_func) != str(scoring_func):
                logger.warning(
                    "DSV4 config has conflicting scoring_func=%r and "
                    "dsv4_score_func=%r; using the serving field scoring_func=%r "
                    "(legacy SpeCo exports may carry the old sqrtsoftplus default).",
                    scoring_func,
                    internal_score_func,
                    scoring_func,
                )
                internal_config["dsv4_score_func"] = str(scoring_func)
        # The released checkpoint is the target config plus a ``dspark_*``/``hc_*``
        # draft section. Consume the DSV4 backbone keys here; the shared runtime
        # alias lift handles ``dspark_target_layer_ids`` after the flat/variant
        # sources, while output-indexed ``aux_hidden_state_layer_ids`` is lifted
        # separately with its decoder-layer shift.
        draft_key_sources = {
            "dsv4_hc_mult": ("hc_mult",),
            "dsv4_hc_sinkhorn_iters": ("hc_sinkhorn_iters",),
            "dsv4_hc_eps": ("hc_eps",),
        }
        for target_key, source_keys in draft_key_sources.items():
            if internal_config.get(target_key) is not None:
                continue
            for source_key in source_keys:
                value = internal_config.get(source_key)
                if value is not None:
                    internal_config[target_key] = value
                    break
        # Older/external checkpoints may only carry the variant block. Lift its
        # fields before defaults are applied so a plain load/export round-trip
        # preserves the checkpoint.
        lift_variant_fields(
            internal_config,
            "dsv4_dspark_config",
            (
                *DSPARK_VARIANT_RUNTIME_KEYS,
                *DSPARK_CONFIDENCE_KEYS,
                *DSPARK_LOSS_RECIPE_KEYS,
                *DSV4_VARIANT_KEYS,
            ),
        )
        # Legacy checkpoints may only carry top-level compatibility aliases
        # such as ``dspark_block_size`` / ``dsv4_dspark_num_anchors``. Lift them
        # before the compatibility block: SGLang reads the top-level alias ahead
        # of ``dflash_config``, and flat/dedicated-variant values still win.
        lift_runtime_alias_fields(internal_config, DSPARK_RUNTIME_ALIAS_KEYS)
        # Older exports may store the shared runtime/recipe/confidence metadata
        # only in the compatibility ``dflash_config`` block. Lift it as the
        # lowest-priority fallback so a plain load/export round-trip preserves
        # the checkpoint instead of rewriting the active values with class
        # defaults.
        lift_variant_fields(
            internal_config,
            "dflash_config",
            (
                *DSPARK_VARIANT_RUNTIME_KEYS,
                *DSPARK_CONFIDENCE_KEYS,
                *DSPARK_LOSS_RECIPE_KEYS,
            ),
        )
        lift_aux_hidden_state_layer_ids(internal_config)
        warn_conflicting_runtime_metadata(
            source_config,
            "dsv4_dspark_config",
            DSPARK_RUNTIME_ALIAS_KEYS,
            internal_config,
        )
        if "enable_confidence_head" not in internal_config:
            internal_config["enable_confidence_head"] = (
                float(internal_config.get("confidence_head_alpha", 0.0)) > 0.0
            )
        # The released config is the *target* config, which may declare sliding
        # window attention (``sliding_window``/``layer_types``). The DSV4 draft
        # backbone is dense sink attention and only supports a single dense mask,
        # so force sliding-window off instead of inheriting a mask-list layout
        # that ``_mask_to_bias`` would reject at forward time.
        internal_config["use_sliding_window"] = False
        loaded = cls.from_dict(internal_config)
        loaded._source_checkpoint_config = source_config
        return loaded

    @classmethod
    def from_dsv4_dspark_pretrained(cls, model_path: str) -> DSV4DSparkConfig:
        import json
        import os

        config_path = os.path.join(model_path, "config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls.from_dsv4_dspark_dict(config)
