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
"""Key mapping + dequantization for loading released DSV4 DSpark weights."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import torch

from verl_speco.standalone_layer_ids import canonical_dsv4_variant

logger = logging.getLogger(__name__)

_HC_SITE = {"hc_attn": "attn_hc", "hc_ffn": "ffn_hc"}

# Released keys that legitimately have no counterpart in the draft model. The
# draft reuses the target's embedding/lm_head, so ``lm_head.weight`` is dropped.
_MISSING_KEY_ALLOWLIST = frozenset({"lm_head.weight"})

# Optional modules whose released weights may not exist in a given model build
# (e.g. a checkpoint carrying a confidence head while the model, or vice versa,
# omits it). Missing these is logged, not fatal; core modules still fail closed.
_OPTIONAL_MISSING_PREFIXES = ("confidence_head.",)

# Top-level released embedding aliases. ``embed.weight`` is the canonical
# released spelling; ``embed_tokens.weight`` is accepted as a top-level alias.
# Never match nested keys by suffix here (e.g. ``mtp.*.embed.weight``).
_TOP_LEVEL_EMBEDDING_KEYS = ("embed.weight", "embed_tokens.weight")
_RELEASED_TOP_LEVEL_KEYS = (*_TOP_LEVEL_EMBEDDING_KEYS, "head.weight")
_TOP_LEVEL_COMPANION_KEYS = frozenset(
    candidate
    for base in _RELEASED_TOP_LEVEL_KEYS
    for candidate in (
        base.replace(".weight", ".scale"),
        base + "_scale",
        base.replace(".weight", ".weight_scale"),
        base + "_offset",
    )
)

# Keys whose absence means the checkpoint is not a usable DSV4 DSpark drafter.
# ``embed_tokens.weight`` is essential because the released-load path never
# calls ``load_embedding`` — the noise/anchor pathway reads ``embed_tokens``
# (``_create_noise_embed``), so a package without a top-level embedding must
# fail loudly instead of silently training (and exporting) a random embedding.
_ESSENTIAL_LOADED_KEYS = ("fc.weight", "embed_tokens.weight")


def is_released_drafter_key(key: str) -> bool:
    """Return whether *key* is a released drafter key handled by this loader."""
    return key.startswith("mtp.") or key in _RELEASED_TOP_LEVEL_KEYS


def check_embedding_alias_conflict(keys) -> None:
    """Fail closed when a checkpoint carries both top-level embedding aliases."""
    present = set(keys)
    if all(alias in present for alias in _TOP_LEVEL_EMBEDDING_KEYS):
        raise ValueError(
            "DSV4 DSpark checkpoint contains both top-level 'embed.weight' and "
            "'embed_tokens.weight'; refusing to guess which embedding to load."
        )


def scan_released_index_shards(
    model_path: str,
) -> tuple[dict[str, str], set[str], list[str]] | None:
    """Scan all ``*.index.json`` files for released drafter keys.

    Returns ``(key -> normalized shard, shards, index_paths)``, or ``None``
    when no index files exist. Shared by the trainer backend and the released
    loader so both resolve cross-index keys and conflicts identically.
    """
    import glob
    import json
    import os

    index_paths = sorted(glob.glob(os.path.join(model_path, "*.index.json")))
    if not index_paths:
        return None
    key_to_shard: dict[str, str] = {}
    for path in index_paths:
        try:
            with open(path, encoding="utf-8") as f:
                weight_map = json.load(f).get("weight_map", {})
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"DSV4 DSpark checkpoint has unreadable index {path!r}: {exc}"
            ) from exc
        if not isinstance(weight_map, dict):
            continue
        for key in weight_map:
            if not isinstance(key, str) or not (
                is_released_drafter_key(key) or key in _TOP_LEVEL_COMPANION_KEYS
            ):
                continue
            shard = os.path.normpath(weight_map[key])
            previous = key_to_shard.get(key)
            if previous is not None and previous != shard:
                # Two indexes disagree about where a drafter tensor lives
                # (e.g. a bf16 and a quantized index in one directory); the
                # metadata scan and loader could then read different shard
                # sets. Fail closed.
                raise ValueError(
                    "DSV4 DSpark checkpoint has conflicting index "
                    f"entries for {key!r}: {previous!r} vs {shard!r} "
                    f"({path}); remove the stale index or merge them."
                )
            key_to_shard[key] = shard
    check_embedding_alias_conflict(key_to_shard)
    return key_to_shard, set(key_to_shard.values()), index_paths


@dataclass
class ReleasedDraftLoadResult:
    """Outcome of :func:`load_released_draft`."""

    loaded: dict = field(default_factory=dict)
    skipped: list = field(default_factory=list)
    missing: list = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.loaded)


def map_released_key(
    key: str, n_draft_layers: int = 3, variant: str = "v4"
) -> str | None:
    is_v41 = canonical_dsv4_variant(variant) == "v41"
    if key.endswith(".scale"):
        return None
    if key.endswith("_offset"):
        return None
    # Skip quantization scales (W8A8 ``*_scale``) but keep the mHC hyper-connection
    # scale parameters, whose released names also end in ``_scale``.
    if key.endswith("_scale") and not re.search(r"hc_(head|attn|ffn)_scale$", key):
        return None
    if key.startswith("layers."):
        return None
    if key in _TOP_LEVEL_EMBEDDING_KEYS:
        return "embed_tokens.weight"
    if key == "head.weight":
        return "lm_head.weight"
    if key in ("norm.weight", "hc_head_fn", "hc_head_base", "hc_head_scale"):
        return None
    m = re.match(r"^mtp\.(\d+)\.(.*)$", key)
    if not m:
        return None
    stage, rest = int(m.group(1)), m.group(2)
    if stage >= n_draft_layers:
        # A stage beyond the configured draft depth cannot exist in the model.
        return None
    # The draft model keeps single-instance ``fc``/``hidden_norm``/``norm``/
    # ``markov_head``/``confidence_head`` modules. vLLM's own drafter loader
    # maps these keys to model-level params from ANY ``mtp.{i}`` stage, so
    # mirror that permissiveness here; ``load_released_draft`` resolves any
    # multi-stage duplicates deterministically (canonical stage first).
    if rest in ("main_proj.weight", "main_norm.weight"):
        return "fc.weight" if rest == "main_proj.weight" else "hidden_norm.weight"
    if rest == "norm.weight":
        return "norm.weight"
    if rest in ("embed.weight", "embed_tokens.weight", "head.weight"):
        return None
    if rest.startswith("markov_head."):
        if is_v41:
            # DeepSeek-V4.1 releases the low-rank Markov matrices under
            # ``markov_head.embed`` / ``markov_head.head``; the training model
            # (and vLLM) use ``markov_w1`` / ``markov_w2``.
            leaf = rest[len("markov_head.") :]
            if leaf == "embed.weight":
                return "markov_head.markov_w1.weight"
            if leaf == "head.weight":
                return "markov_head.markov_w2.weight"
        return rest
    if rest in ("confidence_head.proj.weight", "confidence_head.proj.bias"):
        return rest
    if is_v41 and rest == "confidence_head.weight":
        # Some DeepSeek-V4.1 packagings ship the confidence head without the
        # ``.proj`` infix; vLLM remaps ``confidence_head.weight`` ->
        # ``confidence_head.proj.weight``, so mirror that here.
        return "confidence_head.proj.weight"
    hh = re.match(r"^hc_head_(fn|base|scale)$", rest)
    if hh:
        # DeepSeek-V4-only; DeepSeek-V4.1 ships no learned hc_head. Some V4.1
        # packagings retain stale hc_head tensors — drop them (mirroring the
        # exporter) instead of failing the load with "no matching parameter".
        if is_v41:
            return None
        return f"hc_head.hc_{hh.group(1)}"
    hc = re.match(r"^hc_(attn|ffn)_(fn|base|scale)$", rest)
    if hc:
        return f"layers.{stage}.{_HC_SITE['hc_' + hc.group(1)]}.{hc.group(2)}"
    if rest.startswith("ffn.gate."):
        leaf = rest[len("ffn.gate.") :]
        if is_v41 and leaf == "bias_vl":
            # Vision-router bias shipped alongside the DeepSeek-V4.1 target MoE;
            # the text draft router has no such parameter.
            return None
        return f"layers.{stage}.ffn.router.{leaf}"

    expert_m = re.match(r"^ffn\.experts\.(\d+)\.(w[123])\.weight$", rest)
    if expert_m:
        e, w = int(expert_m.group(1)), expert_m.group(2)
        return f"layers.{stage}.ffn.experts.{w}_idx_{e}"

    if rest.startswith(("attn.", "attn_norm.", "ffn_norm.", "ffn.shared_experts.")):
        return f"layers.{stage}.{rest}"
    return None


def stage_of_released_key(key: str) -> int:
    """Return the ``mtp.<stage>`` index, or -1 for non-mtp keys."""
    m = re.match(r"^mtp\.(\d+)\.", key)
    return int(m.group(1)) if m else -1


def canonical_stage_for_model_key(mapped: str, n_draft_layers: int) -> int:
    """Return the canonical exporting stage for a single-instance model key."""
    if mapped in ("fc.weight", "hidden_norm.weight"):
        return 0
    if mapped == "norm.weight" or mapped.startswith(
        ("markov_head.", "confidence_head.", "hc_head.")
    ):
        return n_draft_layers - 1
    return -1


def single_instance_key_rank(key: str, mapped: str, n_draft_layers: int) -> tuple:
    """Rank duplicate released keys for one model parameter deterministically."""
    canonical = canonical_stage_for_model_key(mapped, n_draft_layers)
    stage = stage_of_released_key(key)
    return (0 if stage == canonical else 1, stage, key)


def select_confidence_head_stage(
    keys, n_draft_layers: int, variant: str = "v4"
) -> int | None:
    """Select the single stage for confidence-head metadata and weights.

    Prefer the canonical last draft stage among weight-bearing stages (or
    among all confidence keys when no weight exists), otherwise the lowest
    stage. Shared by config inference and weight loading so both resolve the
    same checkpoint stage.
    """
    confidence_keys = []
    for key in keys:
        if not isinstance(key, str):
            continue
        mapped = map_released_key(key, n_draft_layers, variant)
        if mapped is not None and mapped.startswith("confidence_head."):
            confidence_keys.append((key, mapped))
    if not confidence_keys:
        return None
    confidence_stages = {stage_of_released_key(key) for key, _mapped in confidence_keys}
    weight_stages = {
        stage_of_released_key(key)
        for key, mapped in confidence_keys
        if mapped == "confidence_head.proj.weight"
    }
    candidate_stages = weight_stages or confidence_stages
    canonical = n_draft_layers - 1
    return canonical if canonical in candidate_stages else min(candidate_stages)


# FP4 e2m1fn lookup table: 4-bit index → float value
# Values: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}
_FP4_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _unpack_fp4(int8_tensor: torch.Tensor) -> torch.Tensor:
    """Unpack int8-packed FP4 (2 values per byte) → float32.

    Returns ``[low_nibble, high_nibble]`` per byte. The nibble order follows the
    released DeepSeek-V4-Flash FP4 packing; validate against the checkpoint if a
    different packing appears.
    """
    t = int8_tensor.to(torch.int16)  # widen so the high-nibble shift stays in range
    low = (t & 0x0F).to(torch.int64)
    high = ((t >> 4) & 0x0F).to(torch.int64)
    table = torch.tensor(_FP4_TABLE, dtype=torch.float32)
    low_vals = table[low]
    high_vals = table[high]
    # Stack to [low, high] per byte and flatten the packed dimension.
    out = torch.stack([low_vals, high_vals], dim=-1).reshape(*low_vals.shape[:-1], -1)
    return out


def _expand_scale(
    scale: torch.Tensor, weight_shape: tuple, block: tuple = (128, 128)
) -> torch.Tensor:
    """Expand block-wise scale to match weight shape.

    Supports:
      - scale shape == weight shape // block → standard block-wise
      - scale shape[0] == weight shape[0] → per-row block-wise (dim 1 only)
    """

    scale = scale.to(torch.float32)
    if scale.shape == (weight_shape[0] // block[0], weight_shape[1] // block[1]):
        # Standard block: expand both dims
        return scale.repeat_interleave(block[0], dim=0).repeat_interleave(
            block[1], dim=1
        )
    if scale.dim() == 2 and scale.shape[0] == weight_shape[0]:
        # Per-row block: expand dim 1 only; fail closed when it does not divide.
        if scale.shape[1] == 0 or weight_shape[1] % scale.shape[1] != 0:
            raise ValueError(
                f"cannot expand per-row scale {tuple(scale.shape)} to weight shape "
                f"{tuple(weight_shape)}: the column dimension must divide evenly"
            )
        rep = weight_shape[1] // scale.shape[1]
        return scale.repeat_interleave(rep, dim=1)
    if scale.shape == weight_shape:
        return scale
    # Fallback: regular interleave expansion, but fail closed on shapes that do
    # not divide evenly instead of silently broadcasting a wrong scale.
    if (
        scale.dim() != 2
        or weight_shape[0] % scale.shape[0] != 0
        or weight_shape[1] % scale.shape[1] != 0
    ):
        raise ValueError(
            f"cannot expand scale {tuple(scale.shape)} to weight shape "
            f"{tuple(weight_shape)}: dimensions must divide evenly"
        )
    rep0 = weight_shape[0] // scale.shape[0]
    rep1 = weight_shape[1] // scale.shape[1]
    return scale.repeat_interleave(rep0, dim=0).repeat_interleave(rep1, dim=1)


def _dequant_weight(weight, scale, offset, target_dtype=None):
    """Dequantize int8 weight with float scale/offset → target dtype.

    Used for W8A8 format: int8 + f32 scale + f32 offset.
    """

    if target_dtype is None:
        target_dtype = torch.bfloat16
    result = (weight.to(torch.float32) * scale + offset).to(target_dtype)
    return result


def _dequant_fp8(weight, scale, target_dtype=None, block=(128, 128)):
    """Dequantize FP8 (e4m3fn) weight with e8m0fnu scale → target dtype.

    weight: float8_e4m3fn
    scale: float8_e8m0fnu, block-wise
    """

    if target_dtype is None:
        target_dtype = torch.bfloat16
    w_f32 = weight.to(torch.float32)
    s_f32 = scale.to(torch.float32)
    s_expanded = _expand_scale(s_f32, tuple(w_f32.shape), block)
    return (w_f32 * s_expanded).to(target_dtype)


def _dequant_fp4_packed(weight, scale, target_dtype=None, block=(128, 32)):
    """Dequantize FP4-packed int8 weight with e8m0fnu scale → target dtype.

    weight: int8, shape (out, in//2) — 2 FP4 values packed per byte
    scale: float8_e8m0fnu, block-wise over packed dim
    """

    if target_dtype is None:
        target_dtype = torch.bfloat16
    # Unpack FP4 → float32, shape (out, in)
    w_f32 = _unpack_fp4(weight)
    s_f32 = scale.to(torch.float32)
    # Scale is over packed dim; expand to unpacked dim
    s_expanded = _expand_scale(s_f32, tuple(w_f32.shape), block)
    return (w_f32 * s_expanded).to(target_dtype)


def load_released_draft(
    model,
    checkpoint_path: str,
    n_draft_layers: int = 3,
    verbose: bool = False,
    target_dtype=None,
    ep_rank: int | None = None,
    experts_per_rank: int | None = None,
    allow_missing_confidence_head: bool = False,
    variant: str | None = None,
):
    """Load released DSV4 DSpark weights (mtp.* namespace) into our model.

    Auto-detects weight precision and converts to target_dtype:
      - FP8 (float8_e4m3fn) + e8m0fnu scale → target_dtype (default bf16)
      - FP4 (int8-packed) + e8m0fnu scale → target_dtype (default bf16)
      - INT8 + f32 scale/offset → target_dtype (W8A8 format, default bf16)
      - BF16/FP32 → target_dtype (if different, else as-is)

    Args:
        model: DSV4DSparkDraftModel instance
        checkpoint_path: path to checkpoint directory
        n_draft_layers: number of draft layers to load
        verbose: print loading stats
        target_dtype: target dtype for dequantized weights (default: torch.bfloat16)
        ep_rank / experts_per_rank: explicit expert-parallel context. When set,
            released experts are routed to their owner rank and written into the
            local slot. If omitted, the ambient ``moe_ep._EP`` context is used;
            the model's local expert count is always validated against it so a
            stale context fails closed instead of mis-routing.
        allow_missing_confidence_head: allow a model with a confidence head to
            keep its freshly initialized head when the checkpoint has no head
            weight (default False; fresh-head training opts in explicitly).
        variant: DSV4 DSpark architecture spelling (``v4``/``v41``/``deepseek_v41``
            ...). When omitted it is auto-detected from the package's
            ``config.json`` ``model_type`` (DeepSeek-V4.1 → ``v41``), so the
            released-key remapping cannot silently run under the V4 convention.
    """
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from contextlib import ExitStack

    from safetensors import safe_open

    if target_dtype is None:
        target_dtype = torch.bfloat16

    # Resolve the expert-parallel context. Prefer explicit arguments; fall back
    # to the ambient moe_ep context only when neither is provided.
    if experts_per_rank is None and ep_rank is None:
        from verl_speco.models.dsv4_dspark.backbone import moe_ep

        ambient = moe_ep._EP
        if ambient is not None and ambient.size > 1:
            experts_per_rank = ambient.experts_per_rank
            ep_rank = ambient.rank
    if experts_per_rank is not None and ep_rank is None:
        ep_rank = 0

    # Total routed experts expected by the model config (for the sliced-model
    # safety check when no EP context is supplied).
    model_config = getattr(model, "config", None)
    total_experts = getattr(model_config, "dsv4_n_routed_experts", None)

    # Load quantization config if available; the same file also carries the
    # released ``model_type`` used to auto-detect the architecture variant.
    quant_cfg: dict = {}
    config_path = os.path.join(checkpoint_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        quant_cfg = cfg.get("quantization_config") or {}
        if variant is None or str(variant).strip().lower() == "auto":
            # Flatten exactly like the config path
            # (``DSV4DSparkConfig.from_dsv4_dspark_dict``): DeepSeek-V4.1
            # packages may nest ``model_type`` (and the draft fields) under
            # ``text_config``; detecting on the raw top level would silently
            # fall back to the v4 key mapping (markov_w1/w2 vs
            # markov_head.embed/head, stale hc_head_*) and break the load.
            from verl_speco.standalone_layer_ids import (
                drafter_variant_from_config,
                flatten_released_config,
            )

            variant = drafter_variant_from_config(flatten_released_config(cfg))
    if variant is None:
        # No config.json (or no recognizable model_type): keep the historical
        # V4 default so existing plain-DSV4 packages keep loading unchanged.
        variant = "v4"
    else:
        variant = canonical_dsv4_variant(variant) or "v4"

    block_size = tuple(quant_cfg.get("weight_block_size", [128, 128]))

    key_to_shard = None
    scanned = scan_released_index_shards(checkpoint_path)
    if scanned is not None:
        key_to_shard, shard_names, _ = scanned
        if not key_to_shard:
            raise ValueError(
                f"DSV4 DSpark checkpoint {checkpoint_path} has no mtp.*/embed/head "
                "weights; refusing to continue with randomly initialized drafter "
                "parameters."
            )
        shards_needed = sorted(shard_names)
        missing_shards = [
            shard
            for shard in shards_needed
            if not os.path.exists(os.path.join(checkpoint_path, shard))
        ]
        if missing_shards:
            missing_shard = missing_shards[0]
            assigned_key = next(
                key for key, shard in key_to_shard.items() if shard == missing_shard
            )
            raise FileNotFoundError(
                f"DSV4 DSpark checkpoint index assigns {assigned_key!r} to missing "
                f"shard {missing_shard!r} under {checkpoint_path}"
            )
    else:
        st_path = os.path.join(checkpoint_path, "model.safetensors")
        if not os.path.exists(st_path):
            st_path = os.path.join(checkpoint_path, "quant_model_weights.safetensors")
        if not os.path.exists(st_path):
            raise FileNotFoundError(f"No safetensors found in {checkpoint_path}")
        shards_needed = [os.path.basename(st_path)]
        checkpoint_path = os.path.dirname(st_path)

    model_state = dict(model.named_parameters())
    # Also include named_buffers() — the Router's noaux_tc bias is a
    # register_buffer (not a Parameter), so named_parameters() misses it.
    # Without loading the released bias (~3.0), the router uses bias=0 →
    # expert collapse → 0-token routing → garbage output + all_to_all deadlock.
    buffer_state = dict(model.named_buffers())
    for name, buf in buffer_state.items():
        if name not in model_state and buf.numel() > 0:
            model_state[name] = buf
    loaded = {}
    skipped = []
    missing = []

    def _process_shard(shard_name):
        """Load, auto-detect dtype, dequantize all MTP tensors from one shard."""
        shard_path = os.path.join(checkpoint_path, shard_name)
        if not os.path.exists(shard_path):
            raise FileNotFoundError(
                f"DSV4 DSpark checkpoint index references missing shard {shard_path}"
            )
        expected_shard = os.path.normpath(shard_name)
        results = {}
        with ExitStack() as stack:
            f = stack.enter_context(safe_open(shard_path, framework="pt"))
            shard_keys = list(f.keys())
            shard_key_set = set(shard_keys)
            companion_shards: dict[str, tuple] = {}

            def _companion_tensor(candidate: str):
                """Read a companion tensor from its index-authoritative shard."""
                if key_to_shard is None:
                    return (
                        f.get_tensor(candidate) if candidate in shard_key_set else None
                    )
                if candidate not in key_to_shard:
                    # Every companion candidate is indexed when an index exists;
                    # do not fall back to an unindexed local copy.
                    return None
                assigned = key_to_shard[candidate]
                if assigned == expected_shard:
                    if candidate not in shard_key_set:
                        raise ValueError(
                            f"DSV4 DSpark index assigns companion {candidate!r} "
                            f"to shard {assigned!r}, but the shard lacks that tensor."
                        )
                    return f.get_tensor(candidate)
                if assigned not in companion_shards:
                    companion_path = os.path.join(checkpoint_path, assigned)
                    if not os.path.exists(companion_path):
                        raise ValueError(
                            f"DSV4 DSpark index assigns companion {candidate!r} "
                            f"to shard {assigned!r}, but that shard does not exist "
                            f"under {checkpoint_path}."
                        )
                    handle = stack.enter_context(
                        safe_open(companion_path, framework="pt")
                    )
                    companion_shards[assigned] = (handle, set(handle.keys()))
                handle, keys = companion_shards[assigned]
                if candidate not in keys:
                    raise ValueError(
                        f"DSV4 DSpark index assigns companion {candidate!r} "
                        f"to shard {assigned!r}, but the shard lacks that tensor."
                    )
                return handle.get_tensor(candidate)

            for key in shard_keys:
                if not is_released_drafter_key(key):
                    continue
                if key_to_shard is not None and key_to_shard.get(key) != expected_shard:
                    # When an index exists, a tensor is authoritative only from
                    # the shard that index assigns to it. Ignore identically
                    # named copies in other shards selected for other keys.
                    continue
                # No blanket ``_scale``/``.scale`` skip here: ``map_released_key``
                # drops quantization scales while keeping the mHC scale params.
                mapped = map_released_key(key, n_draft_layers, variant)
                if mapped is None:
                    continue

                tensor = f.get_tensor(key)

                # Auto-detect precision from actual checkpoint contents (not config)
                is_expert = ".experts." in key and key.endswith(".weight")

                if tensor.dtype == torch.float8_e4m3fn:
                    # FP8 (e4m3fn) weight + e8m0fnu block-wise scale. Probe every
                    # scale-key spelling seen in released checkpoints; fail closed
                    # rather than silently dropping the scale. Companion tensors
                    # are resolved through the index so a stale same-named copy in
                    # the weight's shard cannot shadow the authoritative one.
                    scale = None
                    for candidate in (
                        key.replace(".weight", ".scale"),
                        key + "_scale",
                        key.replace(".weight", ".weight_scale"),
                    ):
                        scale = _companion_tensor(candidate)
                        if scale is not None:
                            break
                    if scale is None:
                        raise ValueError(
                            f"DSV4 DSpark FP8 weight {key!r} has no companion scale "
                            "tensor; refusing to cast without dequantization."
                        )
                    tensor = _dequant_fp8(tensor, scale, target_dtype, block_size)

                elif tensor.dtype == torch.int8:
                    # Detect scale key format: .scale (FP4/FP8 block) vs _scale (W8A8 per-row)
                    fp4_scale_key = key.replace(".weight", ".scale")
                    fp4_scale = _companion_tensor(fp4_scale_key) if is_expert else None
                    if fp4_scale is not None:
                        # FP4-packed int8 + e8m0fnu scale (original checkpoint)
                        fp4_block = (block_size[0], block_size[1] // 2)
                        tensor = _dequant_fp4_packed(
                            tensor, fp4_scale, target_dtype, fp4_block
                        )
                    else:
                        w8a8_scale = _companion_tensor(key + "_scale")
                        if w8a8_scale is not None:
                            # W8A8: int8 + f32 scale/offset
                            scale = w8a8_scale
                            offset = _companion_tensor(key + "_offset")
                            if offset is None:
                                offset = torch.zeros_like(scale)
                            tensor = _dequant_weight(
                                tensor, scale, offset, target_dtype
                            )
                        else:
                            tensor = tensor.to(target_dtype)

                elif tensor.dtype != target_dtype:
                    tensor = tensor.to(target_dtype)

                results[key] = (mapped, tensor)
        return results

    with ThreadPoolExecutor(max_workers=max(1, min(4, len(shards_needed)))) as pool:
        future_to_shard = {pool.submit(_process_shard, s): s for s in shards_needed}
        all_results = {}
        for future in as_completed(future_to_shard):
            all_results.update(future.result())

    check_embedding_alias_conflict(all_results)

    # Model-level params (fc/hidden_norm/norm/markov_head/confidence_head)
    # receive keys from any ``mtp.{i}`` stage. If a package carries several
    # copies, shard iteration order would make the survivor nondeterministic;
    # resolve deterministically instead: prefer the canonical exporting stage
    # (main at 0, head-stack at the last stage), else the lowest stage, and log
    # whatever was dropped.
    # Resolve the confidence head as one module so weight and bias always come
    # from the same stage. Prefer the canonical stage among weight-bearing
    # stages (or among all confidence keys when there is no weight), otherwise
    # the lowest stage. Dropping biases from other stages lets the biasless
    # fallback below zero the bias instead of loading a stale earlier-stage one.
    confidence_keys = [
        (key, mapped)
        for key, (mapped, _tensor) in all_results.items()
        if mapped.startswith("confidence_head.")
    ]
    if confidence_keys:
        selected_stage = select_confidence_head_stage(
            [key for key, _mapped in confidence_keys], n_draft_layers, variant
        )
        assert selected_stage is not None
        dropped_confidence = [
            key
            for key, _mapped in confidence_keys
            if stage_of_released_key(key) != selected_stage
        ]
        for key in dropped_confidence:
            del all_results[key]
        if dropped_confidence:
            logger.warning(
                "DSV4 DSpark: confidence head selected stage %d; dropped keys "
                "from other stages: %s.",
                selected_stage,
                dropped_confidence,
            )

    by_target: dict[str, list[str]] = {}
    for key, (mapped, _tensor) in all_results.items():
        if "_idx_" in mapped and ".experts." in mapped:
            continue  # per-expert targets are unique by construction
        by_target.setdefault(mapped, []).append(key)

    for mapped, keys in by_target.items():
        if len(keys) == 1:
            continue
        ranked = sorted(
            keys,
            key=lambda k: single_instance_key_rank(k, mapped, n_draft_layers),
        )
        for dropped in ranked[1:]:
            del all_results[dropped]
        logger.warning(
            "DSV4 DSpark: released package carries %d copies of %s; kept %r "
            "(dropped %s).",
            len(keys),
            mapped,
            ranked[0],
            ranked[1:],
        )

    # When expert parallelism is active the model holds only its local expert
    # slice, so released experts are routed to their owner rank instead of being
    # written positionally (see the context resolution above).
    for key, (mapped, tensor) in all_results.items():
        if "_idx_" in mapped and ".experts." in mapped:
            base, _, expert_str = mapped.rpartition("_idx_")
            expert_idx = int(expert_str)
            if base not in model_state:
                missing.append((mapped, key))
                continue
            param = model_state[base]
            if experts_per_rank is not None:
                if param.shape[0] != experts_per_rank:
                    raise ValueError(
                        f"DSV4 DSpark expert-parallel context has "
                        f"experts_per_rank={experts_per_rank} but {base} holds "
                        f"{param.shape[0]} local experts; refusing to mis-route "
                        "weights (stale/incorrect EP context)."
                    )
                # Global expert -> owner rank; skip other ranks' experts.
                if expert_idx // experts_per_rank != ep_rank:
                    continue
                local_slot = expert_idx - (ep_rank or 0) * experts_per_rank
            else:
                if total_experts is not None and param.shape[0] != total_experts:
                    raise ValueError(
                        f"DSV4 DSpark model {base} holds {param.shape[0]} experts "
                        f"but no expert-parallel context was provided (expected "
                        f"{total_experts}); refusing to load positionally."
                    )
                local_slot = expert_idx
            if local_slot >= param.shape[0]:
                raise ValueError(
                    f"DSV4 DSpark expert index {expert_idx} maps to local slot "
                    f"{local_slot} out of range for {base} which has "
                    f"{param.shape[0]} local experts; the checkpoint and the "
                    "(EP-sliced) model expert counts disagree."
                )
            if param.shape[1:] == tensor.shape:
                param.data[local_slot].copy_(tensor.to(param.dtype))
                loaded[f"{base}[{local_slot}]"] = key
            else:
                skipped.append(
                    (mapped, key, tuple(tensor.shape), tuple(param.shape[1:]))
                )
            continue

        if mapped in model_state:
            param = model_state[mapped]
            if param.shape == tensor.shape:
                param.data.copy_(tensor.to(param.dtype))
                loaded[mapped] = key
            else:
                skipped.append((mapped, key, tuple(tensor.shape), tuple(param.shape)))
        else:
            missing.append((mapped, key))

    required_missing = []
    optional_missing = []
    for mapped, key in missing:
        if mapped in _MISSING_KEY_ALLOWLIST:
            continue
        if mapped.startswith(_OPTIONAL_MISSING_PREFIXES):
            optional_missing.append((mapped, key))
        else:
            required_missing.append((mapped, key))
    if skipped:
        details = "; ".join(f"{m} <- {k}: {ts} != {ms}" for m, k, ts, ms in skipped[:5])
        raise ValueError(
            f"DSV4 DSpark weight load found {len(skipped)} shape mismatch(es); the "
            f"model config does not match the checkpoint. First: {details}"
        )
    if required_missing:
        details = "; ".join(f"{m} <- {k}" for m, k in required_missing[:5])
        raise ValueError(
            f"DSV4 DSpark weight load produced {len(required_missing)} key(s) "
            f"with no matching model parameter. First: {details}"
        )
    for essential in _ESSENTIAL_LOADED_KEYS:
        if essential not in loaded:
            raise ValueError(
                f"DSV4 DSpark weight load did not populate required key "
                f"{essential!r}; the checkpoint is not a usable DSpark drafter."
            )
    confidence_proj = getattr(getattr(model, "confidence_head", None), "proj", None)
    if (
        confidence_proj is not None
        and "confidence_head.proj.weight" not in loaded
        and not allow_missing_confidence_head
    ):
        raise ValueError(
            "DSV4 DSpark checkpoint declares a confidence head but did not provide "
            "confidence_head.proj.weight; refusing to keep a randomly initialized "
            "confidence head."
        )
    loaded_expert_slots: dict[str, int] = {}
    for loaded_key in loaded:
        if not loaded_key.endswith("]"):
            continue
        base, sep, slot = loaded_key.rpartition("[")
        if sep and slot[:-1].isdigit():
            loaded_expert_slots[base] = loaded_expert_slots.get(base, 0) + 1
    missing_model_params = []
    for name, tensor in model.state_dict().items():
        if name.startswith(_OPTIONAL_MISSING_PREFIXES):
            continue
        if name in loaded:
            continue
        if name in loaded_expert_slots:
            expected_slots = int(tensor.shape[0]) if tensor.ndim else 1
            if loaded_expert_slots[name] >= expected_slots:
                continue
        missing_model_params.append(name)
    if missing_model_params:
        details = ", ".join(missing_model_params[:5])
        raise ValueError(
            f"DSV4 DSpark weight load did not populate {len(missing_model_params)} "
            f"model parameter(s); the checkpoint is incomplete. First: {details}"
        )

    # The released DSV4 confidence head is bias-less (no ``.bias`` key); zero the
    # model bias so it matches the checkpoint instead of keeping nn.Linear init.
    if (
        "confidence_head.proj.weight" in loaded
        and "confidence_head.proj.bias" not in loaded
    ):
        if (
            confidence_proj is not None
            and getattr(confidence_proj, "bias", None) is not None
        ):
            with torch.no_grad():
                confidence_proj.bias.zero_()

    if verbose:
        logger.info(
            "DSV4 DSpark: loaded %d tensors, %d skipped, %d optional missing, "
            "target_dtype=%s",
            len(loaded),
            len(skipped),
            len(optional_missing),
            target_dtype,
        )
    return ReleasedDraftLoadResult(loaded=loaded, skipped=skipped, missing=missing)
