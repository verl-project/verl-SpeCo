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
"""Optional Target-to-Drafter embedding synchronization for online co-training."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

CANONICAL_EMBEDDING_PARAM_NAMES: tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)


@dataclass(frozen=True)
class TargetEmbeddingSyncConfig:
    """Validated config for optional Actor-to-Drafter embedding sync."""

    enabled: bool = False
    interval: int = 1

    def should_sync(self, global_step: int | None) -> bool:
        if not self.enabled:
            return False
        if global_step is None:
            return True
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise ValueError(f"global_step must be int or None, got {global_step!r}")
        return global_step > 0 and global_step % self.interval == 0


def parse_target_embedding_sync_config(
    training_cfg: Mapping[str, Any] | Any | None,
) -> TargetEmbeddingSyncConfig:
    """Parse and fail-fast validate ``sync_target_embeddings*`` config values."""
    if training_cfg is None:
        return TargetEmbeddingSyncConfig()
    getter = getattr(training_cfg, "get", None)
    raw_enabled = (
        getter("sync_target_embeddings", False)
        if callable(getter)
        else getattr(training_cfg, "sync_target_embeddings", False)
    )
    raw_interval = (
        getter("sync_target_embeddings_interval", 1)
        if callable(getter)
        else getattr(training_cfg, "sync_target_embeddings_interval", 1)
    )
    if not isinstance(raw_enabled, bool):
        raise ValueError(f"sync_target_embeddings must be bool, got {raw_enabled!r}")
    if (
        isinstance(raw_interval, bool)
        or not isinstance(raw_interval, int)
        or raw_interval < 1
    ):
        raise ValueError(
            f"sync_target_embeddings_interval must be int >= 1, got {raw_interval!r}"
        )
    return TargetEmbeddingSyncConfig(enabled=raw_enabled, interval=raw_interval)


def ensure_frozen_draft_embeddings(trains_draft_embeddings: bool) -> None:
    if trains_draft_embeddings:
        raise ValueError(
            "sync_target_embeddings is unsupported when trains_draft_embeddings=True"
        )


def _strip_wrapper_prefixes(name: str) -> str:
    prefixes = ("_fsdp_wrapped_module.", "_orig_mod.", "module.", "draft_model.")
    while True:
        for prefix in prefixes:
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        else:
            return name


def is_fsdp1_module(module: Any) -> bool:
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:
        return False
    return isinstance(module, FSDP)


def validate_embedding_weight(weight: Any, *, label: str = "embedding") -> torch.Tensor:
    if (
        not torch.is_tensor(weight)
        or weight.dim() != 2
        or not torch.is_floating_point(weight)
    ):
        shape = tuple(weight.shape) if torch.is_tensor(weight) else None
        raise ValueError(
            f"{label} must be a 2D floating tensor, got {type(weight).__name__} "
            f"shape={shape} dtype={getattr(weight, 'dtype', None)}"
        )
    return weight


def extract_embedding_from_named_tensors(
    named_tensors: Iterable[tuple[str, Any]],
) -> tuple[str, torch.Tensor]:
    """Select input ``embed_tokens.weight`` (never falling back to untied lm_head)."""
    canonical_hits: dict[str, tuple[str, torch.Tensor]] = {}
    suffix_hits: list[tuple[str, torch.Tensor]] = []
    seen_ids: set[int] = set()
    for raw_name, tensor in named_tensors:
        if not torch.is_tensor(tensor) or tensor.dim() != 2:
            continue
        name = str(raw_name)
        norm = _strip_wrapper_prefixes(name)
        if norm in CANONICAL_EMBEDDING_PARAM_NAMES:
            canonical_hits.setdefault(norm, (name, tensor))
        elif norm == "embed_tokens.weight" or norm.endswith(".embed_tokens.weight"):
            if id(tensor) not in seen_ids:
                seen_ids.add(id(tensor))
                suffix_hits.append((name, tensor))
    for canonical in CANONICAL_EMBEDDING_PARAM_NAMES:
        if canonical in canonical_hits:
            name, tensor = canonical_hits[canonical]
            return name, validate_embedding_weight(tensor, label=name)
    if len(suffix_hits) == 1:
        name, tensor = suffix_hits[0]
        return name, validate_embedding_weight(tensor, label=name)
    if len(suffix_hits) > 1:
        raise ValueError(
            f"Ambiguous embed_tokens parameters: {[k for k, _ in suffix_hits]}"
        )
    raise ValueError("Unable to locate input embedding parameter (embed_tokens.weight)")


def resolve_embedding_parameter(module: Any) -> tuple[str, torch.Tensor]:
    """Locate the 2D floating input embedding parameter on a model or wrapper."""
    if module is None:
        raise ValueError("Cannot resolve embed_tokens from a None module")
    named_parameters = getattr(module, "named_parameters", None)
    if callable(named_parameters):
        try:
            params = list(named_parameters(remove_duplicate=False))
        except TypeError:
            params = list(named_parameters())
        try:
            return extract_embedding_from_named_tensors(params)
        except ValueError as exc:
            if "Ambiguous" in str(exc):
                raise
    for cand in (
        module,
        getattr(module, "module", None),
        getattr(module, "draft_model", None),
        getattr(getattr(module, "module", None), "draft_model", None),
    ):
        getter = getattr(cand, "get_input_embeddings", None)
        if callable(getter):
            emb_weight = getattr(getter(), "weight", None)
            if torch.is_tensor(emb_weight):
                return "embed_tokens.weight", validate_embedding_weight(
                    emb_weight, label="get_input_embeddings().weight"
                )
    raise ValueError(
        f"{type(module).__name__} does not expose a 2D floating embed_tokens.weight"
    )


def extract_actor_embedding_weight(
    module: Any, *, rank: int | None = 0
) -> tuple[str, torch.Tensor | None]:
    """Gather a detached CPU snapshot of the actor's input embedding weight."""
    if is_fsdp1_module(module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        with FSDP.summon_full_params(module, writeback=False, recurse=True):
            name, weight = resolve_embedding_parameter(module)
            if rank not in (None, 0):
                return name, None
            return name, weight.detach().to(device="cpu", copy=True).contiguous()

    name, weight = resolve_embedding_parameter(module)
    if callable(getattr(weight, "full_tensor", None)):
        tensor = weight.detach()
        mesh_dev = getattr(getattr(tensor, "device_mesh", None), "device_type", None)
        if (
            mesh_dev is not None
            and callable(getattr(tensor, "to_local", None))
            and tensor.to_local().device.type != mesh_dev
        ):
            tensor = tensor.to(device=torch.device(mesh_dev))
        gathered = tensor.full_tensor()
        if rank not in (None, 0):
            return name, None
        return name, gathered.detach().to(device="cpu", copy=True).contiguous()

    if rank not in (None, 0):
        return name, None
    return name, weight.detach().to(device="cpu", copy=True).contiguous()


def _copy_into_dtensor_embedding(
    target_weight: Any, source_weight: torch.Tensor
) -> tuple[float, float]:
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    mesh = getattr(target_weight, "device_mesh", None)
    placements = tuple(getattr(target_weight, "placements", ()))
    if mesh is None or not placements:
        raise NotImplementedError("Target embedding DTensor lacks mesh or placements")
    sharded_dims = []
    for dim_idx, placement in enumerate(placements):
        kind = type(placement).__name__
        if kind == "Shard":
            sharded_dims.append(dim_idx)
        elif kind != "Replicate":
            raise NotImplementedError(f"Unsupported DTensor placement: {kind}")

    local_target = target_weight.to_local()
    local_shape, offset = compute_local_shape_and_global_offset(
        tuple(target_weight.shape), mesh, placements
    )
    if tuple(local_target.shape) != tuple(local_shape):
        raise RuntimeError(
            "DTensor local shard shape mismatch: "
            f"{tuple(local_target.shape)} != {tuple(local_shape)}"
        )
    r0, c0 = int(offset[0]), int(offset[1])
    r1, c1 = r0 + int(local_shape[0]), c0 + int(local_shape[1])
    src_slice = source_weight[r0:r1, c0:c1].to(
        device=local_target.device, dtype=local_target.dtype
    )
    diff = src_slice.detach().float() - local_target.detach().float()
    sq_diff = diff.pow(2).sum()
    max_abs = diff.abs().max() if diff.numel() > 0 else sq_diff.new_zeros(())
    if dist.is_initialized() and sharded_dims:
        mesh_dev = getattr(mesh, "device_type", None)
        reduce_dev = torch.device(mesh_dev) if mesh_dev is not None else sq_diff.device
        sq_buf = sq_diff.to(device=reduce_dev)
        max_buf = max_abs.to(device=reduce_dev)
        for dim_idx in sharded_dims:
            if int(mesh.size(dim_idx)) > 1:
                group = mesh.get_group(dim_idx)
                dist.all_reduce(sq_buf, op=dist.ReduceOp.SUM, group=group)
                dist.all_reduce(max_buf, op=dist.ReduceOp.MAX, group=group)
        sq_diff, max_abs = sq_buf, max_buf
    local_target.copy_(src_slice)
    target_weight.requires_grad_(False)
    l2_val = float(sq_diff.sqrt().detach().cpu().item())
    max_val = float(max_abs.detach().cpu().item())
    return l2_val, max_val


def apply_target_embedding_weight(
    drafter_model: Any,
    source_weight: torch.Tensor,
    *,
    trains_draft_embeddings: bool = False,
    global_step: int | None = None,
) -> dict[str, Any]:
    """Copy actor input embeddings into a drafter model while keeping them frozen."""
    ensure_frozen_draft_embeddings(trains_draft_embeddings)
    source = validate_embedding_weight(source_weight, label="source embedding")
    if is_fsdp1_module(drafter_model):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        with FSDP.summon_full_params(drafter_model, writeback=True, recurse=True):
            return _apply_resolved_embedding(drafter_model, source, global_step)
    return _apply_resolved_embedding(drafter_model, source, global_step)


def _apply_resolved_embedding(
    drafter_model: Any, source_weight: torch.Tensor, global_step: int | None
) -> dict[str, Any]:
    target_name, target_weight = resolve_embedding_parameter(drafter_model)
    if tuple(source_weight.shape) != tuple(target_weight.shape):
        raise ValueError(
            "Target-to-drafter embedding shape mismatch: "
            f"source={tuple(source_weight.shape)}, target={tuple(target_weight.shape)}"
        )
    with torch.no_grad():
        if (
            callable(getattr(target_weight, "to_local", None))
            and getattr(target_weight, "device_mesh", None) is not None
        ):
            l2_diff, max_abs_diff = _copy_into_dtensor_embedding(
                target_weight, source_weight.detach()
            )
        else:
            casted = source_weight.detach().to(
                device=target_weight.device, dtype=target_weight.dtype
            )
            diff = casted.float() - target_weight.detach().float()
            l2_diff = float(torch.linalg.vector_norm(diff).item())
            max_abs_diff = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
            target_weight.copy_(casted)
            target_weight.requires_grad_(False)
    return {
        "accepted": True,
        "applied": True,
        "pending": False,
        "deferred": False,
        "global_step": global_step,
        "name": target_name,
        "shape": tuple(target_weight.shape),
        "l2_diff": l2_diff,
        "max_abs_diff": max_abs_diff,
    }


def aggregate_embedding_sync_metrics(
    results: Any, *, elapsed_sec: float = 0.0
) -> dict[str, float | int]:
    """Aggregate worker acknowledgements into trainer diagnostic metrics."""
    records = results if isinstance(results, (list, tuple)) else [results]
    accepted = [r for r in records if isinstance(r, dict) and r.get("accepted")]
    applied = [r for r in accepted if r.get("applied")]
    metrics: dict[str, float | int] = {
        "drafter/embed_synced": int(bool(accepted)),
        "timing_s/drafter_sync_target_embeddings": float(elapsed_sec),
    }
    l2_vals = [float(r["l2_diff"]) for r in applied if r.get("l2_diff") is not None]
    max_vals = [
        float(r["max_abs_diff"]) for r in applied if r.get("max_abs_diff") is not None
    ]
    if l2_vals:
        metrics["drafter/embed_sync_l2_diff"] = max(l2_vals)
    if max_vals:
        metrics["drafter/embed_sync_max_abs_diff"] = max(max_vals)
    return metrics
