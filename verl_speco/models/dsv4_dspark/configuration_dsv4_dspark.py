# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DSV4 DSpark configuration.

Extends :class:`DSparkConfig` with the DeepSeek-V4 / DeepSeek-V4.1 backbone
hyperparameters (latent attention, MoE and mHC), mirroring the released config.

Two architecture *variants* share this config and the surrounding trainer
plumbing:

* ``v4``  — DeepSeek-V4-Flash (``model_type="deepseek_v4"``): non-delayed mHC
  with a learned ``hc_head`` collapse.
* ``v41`` — DeepSeek-V4.1-Flash (``model_type="deepseek_v41"``): delayed mHC
  (the reference folds each sublayer's post into the next sublayer's pre and
  collapses the final streams with the last FFN's pre-mix; there is no learned
  ``hc_head``).

The variant is selected by ``dsv4_dspark_variant`` (``auto`` | ``v4`` | ``v41``)
and auto-detected from the checkpoint ``model_type`` when the released config is
loaded. ``auto`` defaults to ``v4`` so existing DeepSeek-V4-Flash behaviour is
unchanged.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

from verl_speco.models.dspark import DSparkConfig
from verl_speco.models.rope_config import resolve_rope_config
from verl_speco.standalone_layer_ids import (
    canonical_dsv4_variant,
    drafter_variant_from_config,
    flatten_released_config,
    resolve_checkpoint_layer_ids,
)

logger = logging.getLogger(__name__)


DSV4_SCORING_FUNCS = frozenset({"softmax", "sigmoid", "sqrtsoftplus"})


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


def _apply_backbone_defaults(internal_config: dict, is_v41: bool = False) -> None:
    """Populate the ``dsv4_*`` backbone fields from a released config.

    Only fills keys that are not already set, so an explicit training override
    (or a future checkpoint that records ``dsv4_*`` directly) still wins. A
    released package whose draft-section values differ from the constructor
    defaults must be honored here instead of surfacing later as a weight-load
    shape mismatch.
    """
    for key in ("rope_scaling", "rope_parameters"):
        value = internal_config.get(key)
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(
                f"DSV4 config {key} must be a mapping or null, "
                f"got {type(value).__name__}: {value!r}"
            )
        if isinstance(value, Mapping):
            nested = [
                nested_key
                for nested_key in ("main", "compress")
                if isinstance(value.get(nested_key), Mapping)
            ]
            if nested:
                raise ValueError(
                    f"DSV4 config {key} has unsupported nested RoPE blocks "
                    f"{nested}; flatten the selected main/compress parameters "
                    "before loading."
                )
    default_theta = internal_config.get("dsv4_rope_theta")
    if default_theta is None:
        default_theta = 10000.0
    try:
        rope_theta, resolved_scaling = resolve_rope_config(
            internal_config, default_base=float(default_theta)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"DSV4 config has invalid RoPE parameters: {exc}") from exc
    rope_scaling: Mapping[str, Any]
    if isinstance(resolved_scaling, Mapping):
        rope_scaling = resolved_scaling
    else:
        rope_scaling = {}
        for key in ("rope_parameters", "rope_scaling"):
            candidate = internal_config.get(key)
            if isinstance(candidate, Mapping):
                rope_scaling = candidate
                break
    raw_rope_type = rope_scaling.get("rope_type")
    if raw_rope_type is None:
        raw_rope_type = rope_scaling.get("type")
    if raw_rope_type is None:
        raw_rope_type = rope_scaling.get("scaling_type")
    rope_type = (
        str(raw_rope_type).strip().lower()
        if raw_rope_type is not None and str(raw_rope_type).strip()
        else None
    )
    if rope_type not in (None, "default", "yarn"):
        raise ValueError(
            f"DSV4 config has unsupported rope_type={raw_rope_type!r}; "
            "the DSV4 rotary implements only yarn scaling or default (unscaled) RoPE."
        )
    # Preserve DFlashConfig's resolved base when the checkpoint only carries it
    # under the transformers-v5 ``rope_parameters`` spelling.
    if internal_config.get("rope_theta") is None:
        internal_config["rope_theta"] = rope_theta
    rope_factor: Any
    original_seq_len: Any
    beta_fast: Any
    beta_slow: Any
    if rope_type == "default":
        # An explicit ``default`` means unscaled RoPE. Do not fall through to
        # the YaRN constructor defaults (factor=16, original_seq_len=65536),
        # which would silently apply scaling to a non-scaled model. Explicit
        # dsv4_* training overrides still win because only missing keys are
        # populated below.
        rope_factor = 1.0
        original_seq_len = 0
        beta_fast = None
        beta_slow = None
    else:
        # Undeclared types keep the historical behavior (assume the released
        # YaRN defaults when fields are absent); ``yarn`` reads the mapping.
        rope_factor = rope_scaling.get("factor")
        original_seq_len = rope_scaling.get("original_max_position_embeddings")
        beta_fast = rope_scaling.get("beta_fast")
        beta_slow = rope_scaling.get("beta_slow")
    if is_v41:
        # The DeepSeek-V4.1 draft layers are pure sliding-window
        # (``compress_ratio == 0``): vLLM's ``build_deepseek_v4_rope`` uses PLAIN
        # RoPE for them (``factor = 1.0``), not the target's YaRN(factor=16).
        # ``dsv4_rope_factor=1.0`` makes the YaRN ramp an exact identity, so
        # ``dsv4_original_seq_len`` no longer affects the frequencies; it only
        # sizes the precomputed RoPE table, so keep it bounded to the checkpoint's
        # ``original_max_position_embeddings`` (not ``max_position_embeddings``,
        # which would materialise a ~256 MiB table). ``_rope_at`` grows it on
        # demand for longer sequences. DeepSeek-V4 keeps the YaRN default.
        rope_factor = 1.0
    mapping = {
        "dsv4_num_heads": internal_config.get("num_attention_heads"),
        "dsv4_head_dim": internal_config.get("head_dim"),
        "dsv4_rope_head_dim": internal_config.get("qk_rope_head_dim"),
        "dsv4_q_lora_rank": internal_config.get("q_lora_rank"),
        "dsv4_o_lora_rank": internal_config.get("o_lora_rank"),
        "dsv4_o_groups": internal_config.get("o_groups"),
        "dsv4_rope_theta": rope_theta,
        "dsv4_rope_factor": rope_factor,
        "dsv4_original_seq_len": original_seq_len,
        "dsv4_beta_fast": beta_fast,
        "dsv4_beta_slow": beta_slow,
        "dsv4_n_routed_experts": internal_config.get("dspark_n_routed_experts"),
        "dsv4_n_activated_experts": internal_config.get("dspark_num_experts_per_tok"),
        "dsv4_moe_inter_dim": internal_config.get("moe_intermediate_size"),
        "dsv4_score_func": internal_config.get("scoring_func"),
        "dsv4_route_scale": internal_config.get("routed_scaling_factor"),
        "dsv4_swiglu_limit": internal_config.get("swiglu_limit"),
    }
    for key, value in mapping.items():
        if value is not None and internal_config.get(key) is None:
            internal_config[key] = value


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
        dsv4_dspark_variant: str = "auto",
        **kwargs,
    ):
        architectures = kwargs.pop("architectures", None) or ["DSV4DSparkDraftModel"]
        # ``max_position_embeddings``/``rope_theta`` are owned by DFlashConfig
        # (which always normalizes/resolves them); no pre-set here.
        super().__init__(*args, architectures=architectures, **kwargs)
        self.norm_topk_prob = resolve_norm_topk_prob(norm_topk_prob)
        self.dsv4_num_heads = int(dsv4_num_heads)
        self.dsv4_head_dim = int(dsv4_head_dim)
        self.dsv4_rope_head_dim = int(dsv4_rope_head_dim)
        self.dsv4_q_lora_rank = int(dsv4_q_lora_rank)
        self.dsv4_o_lora_rank = int(dsv4_o_lora_rank)
        self.dsv4_o_groups = int(dsv4_o_groups)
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
        # Canonicalise known spellings (v4.1 / deepseek_v41* -> v41) so
        # ``is_v41`` and the aux layer-ID convention always agree. Reject
        # unknown non-auto values instead of silently falling back to v4.
        variant = str(dsv4_dspark_variant or "auto").strip().lower()
        canonical_variant = canonical_dsv4_variant(variant)
        if variant == "auto":
            self.dsv4_dspark_variant = "auto"
        elif canonical_variant is None:
            raise ValueError(
                f"Unsupported dsv4_dspark_variant={dsv4_dspark_variant!r}; "
                "expected 'auto', 'v4', or 'v41'."
            )
        else:
            self.dsv4_dspark_variant = canonical_variant
        is_v41 = self.dsv4_dspark_variant == "v41"
        # DeepSeek-V4.1 draft layers are pure sliding-window with a fixed
        # 128-token window; never inherit the target checkpoint's window.
        # DeepSeek-V4 draft layers are dense sink attention, so drop any target
        # window inherited through kwargs instead of leaving a misleading
        # active-looking scalar on the draft config.
        self.use_sliding_window = is_v41
        self.sliding_window: int | None = 128 if is_v41 else None
        if not math.isfinite(self.dsv4_rope_theta) or self.dsv4_rope_theta <= 0:
            raise ValueError(
                f"dsv4_rope_theta must be a finite positive value, got {self.dsv4_rope_theta}"
            )
        if not math.isfinite(self.dsv4_rope_factor) or self.dsv4_rope_factor <= 0:
            raise ValueError(
                f"dsv4_rope_factor must be a finite positive value, got {self.dsv4_rope_factor}"
            )
        if self.dsv4_original_seq_len < 0:
            raise ValueError(
                f"dsv4_original_seq_len must be non-negative, got {self.dsv4_original_seq_len}"
            )
        if not math.isfinite(self.dsv4_beta_fast) or self.dsv4_beta_fast <= 0:
            raise ValueError(
                f"dsv4_beta_fast must be a finite positive value, got {self.dsv4_beta_fast}"
            )
        if not math.isfinite(self.dsv4_beta_slow) or self.dsv4_beta_slow <= 0:
            raise ValueError(
                f"dsv4_beta_slow must be a finite positive value, got {self.dsv4_beta_slow}"
            )

    @property
    def is_v41(self) -> bool:
        """Whether this config uses the DeepSeek-V4.1 delayed-mHC backbone."""
        return self.dsv4_dspark_variant == "v41"

    def to_dict(self) -> dict:
        config = super().to_dict()
        # ``DSparkConfig.to_dict`` restores raw released fields, including the
        # target's serving identity and nested text/vision config. Keep those
        # target-only fields out of the saved drafter config; the draft is
        # always a standalone DSV4DSparkDraftModel with flattened draft fields.
        for target_key in (
            "text_config",
            "vision_config",
            "layer_types",
            "rope_scaling",
            "rope_parameters",
        ):
            config.pop(target_key, None)
        config["model_type"] = self.model_type
        config["architectures"] = ["DSV4DSparkDraftModel"]
        # ``DSparkConfig.to_dict`` merges the raw target config back in, which
        # can resurrect the target's sliding-window fields over the draft's
        # effective values. Always emit the normalized draft contract.
        if self.is_v41:
            config["use_sliding_window"] = True
            config["sliding_window"] = 128
        else:
            config["use_sliding_window"] = False
            config["sliding_window"] = None
        for key in (
            "dsv4_num_heads",
            "dsv4_head_dim",
            "dsv4_rope_head_dim",
            "dsv4_q_lora_rank",
            "dsv4_o_lora_rank",
            "dsv4_o_groups",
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
            "dsv4_dspark_variant",
        ):
            config[key] = getattr(self, key)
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
        internal_config = flatten_released_config(config)

        # Validate an explicit variant spelling before resolving; unknown
        # non-auto values must not silently degrade to V4.
        raw_variant = internal_config.get("dsv4_dspark_variant")
        if raw_variant is not None and str(raw_variant).strip():
            raw_variant_token = str(raw_variant).strip().lower()
            if (
                raw_variant_token != "auto"
                and canonical_dsv4_variant(raw_variant_token) is None
            ):
                raise ValueError(
                    f"Unsupported dsv4_dspark_variant={raw_variant!r}; "
                    "expected 'auto', 'v4', or 'v41'."
                )
        # Resolve the architecture variant (canonical): explicit override wins,
        # otherwise auto-detect from the released ``model_type`` (DeepSeek-V4 vs
        # -V4.1). Shared with the launcher and the checkpoint exporter.
        variant = drafter_variant_from_config(internal_config) or "v4"
        internal_config["dsv4_dspark_variant"] = variant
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
        # ``dspark_noise_token_id``; map it onto ``mask_token_id`` so the draft
        # model uses the correct noise embedding (128799 for DeepSeek-V4-Flash).
        if internal_config.get("mask_token_id") is None:
            noise_token_id = internal_config.get("dspark_noise_token_id")
            if noise_token_id is None:
                noise_token_id = internal_config.get("dsv4_dspark_mask_token_id")
            if noise_token_id is not None:
                internal_config["mask_token_id"] = int(noise_token_id)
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
        # draft section. Consume those draft keys (target_layer_ids must be
        # explicit so a variant selection is not silently replaced by a default).
        resolved_layer_ids = resolve_checkpoint_layer_ids(
            internal_config, variant=variant
        )
        if (
            internal_config.get("target_layer_ids") is None
            and resolved_layer_ids is not None
        ):
            internal_config["target_layer_ids"] = list(resolved_layer_ids.decoder_ids)
        draft_key_sources = {
            "block_size": ("dspark_block_size",),
            "markov_rank": ("dspark_markov_rank",),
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
        if "enable_confidence_head" not in internal_config:
            internal_config["enable_confidence_head"] = (
                float(internal_config.get("confidence_head_alpha", 0.0)) > 0.0
            )
        # This config describes the DRAFT model: never carry the target's
        # serving architectures (e.g. ["DeepseekV4ForCausalLM"]) into it, or
        # save_pretrained / Auto* dispatch would route drafter checkpoints to
        # the target class. __init__ falls back to ["DSV4DSparkDraftModel"].
        internal_config.pop("architectures", None)
        # The per-layer attention types belong to the TARGET (e.g. 43+ layers of
        # mixed sliding/full attention); the DSV4 draft is uniformly dense.
        # Keeping the inherited list would break the
        # ``len(layer_types) == num_hidden_layers`` contract as soon as the
        # trainer rewrites the draft depth, so drop it and let the single
        # global window apply to every draft layer.
        internal_config.pop("layer_types", None)
        _apply_backbone_defaults(internal_config, is_v41=(variant == "v41"))
        # The draft RoPE is fully driven by the ``dsv4_rope_*`` keys (theta /
        # factor / original seq len / betas, extracted above). The target's raw
        # ``rope_scaling`` / ``rope_parameters`` must NOT reach
        # ``PretrainedConfig.__init__``: transformers 5.x validates yarn
        # scaling there and reads ``self.max_position_embeddings`` before the
        # DFlashConfig body has assigned it, so a released config carrying yarn
        # rope_scaling would crash during config construction.
        internal_config.pop("rope_scaling", None)
        internal_config.pop("rope_parameters", None)
        # The released config is the *target* config, which may declare sliding
        # window attention (``sliding_window``/``layer_types``). DeepSeek-V4's
        # draft backbone is dense sink attention and only supports a single
        # dense mask, so force sliding-window off there instead of inheriting a
        # mask-list layout that ``_mask_to_bias`` would reject at forward time.
        # DeepSeek-V4.1's draft layers ARE pure sliding-window (window 128), so
        # keep a single global window enabled to match serving.
        if variant == "v41":
            internal_config["use_sliding_window"] = True
            # The draft window is fixed at 128; do not trust a target config's
            # sliding_window value (e.g. 2048) here.
            internal_config["sliding_window"] = 128
        else:
            internal_config["use_sliding_window"] = False
            internal_config["sliding_window"] = None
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
