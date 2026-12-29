# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""One-time, validated Qwen3 weight inheritance for GQA draft backbones."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from pathlib import PurePosixPath, PureWindowsPath

import torch
from safetensors import safe_open

from verl_speco.checkpoint_tensor import resolve_checkpoint_path
from verl_speco.models.dflash.configuration_dflash import resolve_rope_theta

logger = logging.getLogger(__name__)

MODULES = {
    "qo": ("self_attn.q_proj", "self_attn.o_proj", "self_attn.q_norm"),
    "kv": ("self_attn.k_proj", "self_attn.v_proj", "self_attn.k_norm"),
    "layer_norm": ("input_layernorm", "post_attention_layernorm"),
    "mlp": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"),
}
MODULES["attention"] = MODULES["qo"] + MODULES["kv"]


def initialize_from_target(
    model, target_config, target_path, options, *, checkpoint_loaded=False
):
    """Copy selected tensors only on cold start, without changing RNG or parameters.

    All selected source tensors are validated before the first write. Existing
    checkpoint parameters take precedence over initialization options.
    """
    if not options or not options.get("enabled", False):
        return None
    if options.get("enabled") is not True:
        raise ValueError("target_init.enabled must be a boolean")
    if checkpoint_loaded:
        logger.info(
            "Skipping target initialization because a draft checkpoint was loaded"
        )
        return None
    unknown = set(options) - {"enabled", "modules", "layer_map", "lr_scale"}
    if unknown:
        raise ValueError(f"Unknown target_init options: {sorted(unknown)}")
    lr_scale = float(options.get("lr_scale", 1.0))
    if not math.isfinite(lr_scale) or lr_scale <= 0:
        raise ValueError("target_init.lr_scale must be finite and positive")
    config = model.config
    target = getattr(target_config, "text_config", target_config)
    if target.model_type != "qwen3" or getattr(config, "draft_attn", "gqa") != "gqa":
        raise ValueError(
            "target_init currently requires a Qwen3 target and GQA draft attention"
        )
    if getattr(target, "quantization_config", None):
        raise ValueError("target_init requires unquantized target weights")
    for key in (
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "rms_norm_eps",
    ):
        if getattr(config, key) != getattr(target, key):
            raise ValueError(f"target_init incompatible {key}")
    target_dim = (
        getattr(target, "head_dim", None)
        or target.hidden_size // target.num_attention_heads
    )
    if config.head_dim != target_dim or resolve_rope_theta(
        config
    ) != resolve_rope_theta(target):
        raise ValueError("target_init incompatible head_dim or RoPE theta")
    if getattr(target, "attention_bias", False):
        raise ValueError("target_init does not support attention bias")
    for source in (config, target):
        for key in ("rope_scaling", "rope_parameters"):
            rope = getattr(source, key, None) or {}
            if (rope.get("rope_type") or rope.get("type") or "default") not in {
                "default",
                "none",
            }:
                raise ValueError("target_init requires unscaled RoPE")

    groups = options.get("modules", ["attention"])
    if (
        isinstance(groups, str)
        or not groups
        or any(group not in MODULES for group in groups)
    ):
        raise ValueError(f"target_init.modules must select from {sorted(MODULES)}")
    if "mlp" in groups and (
        config.intermediate_size != target.intermediate_size
        or getattr(target, "hidden_act", "silu") != "silu"
    ):
        raise ValueError("target_init incompatible MLP dimensions or activation")
    depth = len(model.layers)
    mapping = options.get("layer_map", "top")
    if mapping == "top":
        mapping = list(
            range(target.num_hidden_layers - depth, target.num_hidden_layers)
        )
    if (
        not isinstance(mapping, Sequence)
        or isinstance(mapping, str)
        or len(mapping) != depth
        or any(
            type(i) is not int or not 0 <= i < target.num_hidden_layers for i in mapping
        )
        or list(mapping) != sorted(set(mapping))
    ):
        raise ValueError(
            "target_init.layer_map must contain one distinct ascending target layer per draft layer"
        )
    prefixes = tuple({prefix + "." for group in groups for prefix in MODULES[group]})
    selected = []
    for i, layer in enumerate(model.layers):
        for name, parameter in layer.named_parameters():
            if name.startswith(prefixes):
                selected.append(
                    (
                        f"layers.{i}.{name}",
                        f"model.layers.{mapping[i]}.{name}",
                        parameter,
                    )
                )
    if not selected or any(parameter.is_meta for _, _, parameter in selected):
        raise ValueError("target_init requires materialized draft parameters")

    root = resolve_checkpoint_path(target_path)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = {source: "model.safetensors" for _, source, _ in selected}
    paths = {}
    for _, source, _ in selected:
        if source not in weight_map:
            raise ValueError(f"target_init missing source tensor {source}")
        shard = weight_map[source]
        # Validate the index entry before following filesystem links. HF Hub
        # snapshots legitimately link flat shard names to the cache's blobs/.
        if (
            not isinstance(shard, str)
            or PurePosixPath(shard).name != shard
            or PureWindowsPath(shard).name != shard
            or PureWindowsPath(shard).drive
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(
                f"target_init invalid safetensors shard for {source}: {shard!r}"
            )
        path = root / shard
        if not path.is_file():
            raise ValueError(
                f"target_init missing or invalid safetensors shard for {source}"
            )
        paths[source] = path
    # Inspect slices first, without materializing the full target on CPU or GPU.
    for _, source, parameter in selected:
        with safe_open(paths[source], framework="pt", device="cpu") as reader:
            if source not in reader.keys():
                raise ValueError(f"target_init missing source tensor {source}")
            value = reader.get_slice(source)
            if tuple(value.get_shape()) != tuple(parameter.shape):
                raise ValueError(f"target_init shape mismatch for {source}")
            if value.get_dtype() not in {"F32", "F16", "BF16", "F64"}:
                raise ValueError(f"target_init non-floating source tensor {source}")
    digest = hashlib.sha256()
    manifest = []
    with torch.no_grad():
        for destination, source, parameter in selected:
            with safe_open(paths[source], framework="pt", device="cpu") as reader:
                value = reader.get_tensor(source)
            parameter.copy_(value)
            digest.update(source.encode())
            digest.update(value.contiguous().view(torch.uint8).numpy().tobytes())
            manifest.append(
                {
                    "source": source,
                    "destination": destination,
                    "shape": list(value.shape),
                    "source_dtype": str(value.dtype),
                    "draft_dtype": str(parameter.dtype),
                }
            )
    report = {
        "version": 1,
        "source": str(root.resolve()),
        "source_model_type": target.model_type,
        "layer_map": list(mapping),
        "modules": list(groups),
        "lr_scale": lr_scale,
        "sha256": digest.hexdigest(),
        "numel": sum(parameter.numel() for _, _, parameter in selected),
        "tensors": manifest,
    }
    config.target_init_manifest = report
    logger.info(
        "Initialized draft from target layers=%s parameters=%s sha256=%s",
        mapping,
        report["numel"],
        report["sha256"],
    )
    return report


def validate_inheritance_scope(training, *, standalone, prefixes):
    if standalone:
        return

    def option(name):
        return next(
            (
                training.get(f"{prefix}_{name}")
                for prefix in prefixes
                if training.get(f"{prefix}_{name}") is not None
            ),
            None,
        )

    explicit = option("draft_attn")
    legacy = option("target_aware_attn")
    if explicit == "target" or (explicit is None and legacy in ("target", "mla")):
        raise ValueError(
            "Target attention inheritance requires standalone training; co-train must select gqa / mla explicitly"
        )
    if (training.get("target_init") or {}).get("enabled", False):
        raise ValueError(
            "target_init requires standalone training; train the draft separately and load its checkpoint for co-train"
        )
