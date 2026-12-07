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
"""Optional Target-to-Drafter embedding synchronization for online co-training.

Version contract:
    Each sync captures the pre-update Actor input embedding weights at
    ``global_step`` (``pi_old``), keyed by ``target_version = global_step`` so
    that drafter input embeddings stay aligned with the cached
    ``target_lm_head`` version.  When enabled, ``embed_tokens.weight`` stays
    frozen (``requires_grad=False``) during drafter optimization and is
    included in drafter hot-publish payloads so online rollout engines receive
    the synchronized rows.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

CANONICAL_EMBEDDING_PARAM_NAMES: tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.text_model.embed_tokens.weight",
    "model.embed_tokens.weight",
    "embed_tokens.weight",
)

DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES = 64 * 1024 * 1024
_NON_OWNING_SKIP_REASONS = frozenset(
    {"disabled", "not_in_training_group", "not_target_worker"}
)


@dataclass(frozen=True)
class TargetEmbeddingSyncConfig:
    """Validated config for optional Actor-to-Drafter embedding sync."""

    enabled: bool = False
    interval: int = 1
    row_restricted: bool = False

    def should_sync(self, global_step: int | None) -> bool:
        if not self.enabled:
            return False
        if global_step is None:
            return True
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise ValueError(  # noqa: TRY004
                f"global_step must be int or None, got {global_step!r}"
            )
        return global_step > 0 and global_step % self.interval == 0


@dataclass(frozen=True)
class EmbeddingSyncPlan:
    """Pure decision produced before launching any Actor/Drafter sync RPC."""

    should_run: bool
    reason: str
    metrics: dict[str, float | int]


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    getter = getattr(obj, "get", None)
    if callable(getter):
        try:
            return getter(key, default)
        except TypeError:
            pass
    return getattr(obj, key, default)


def _cfg_get_nested(obj: Any, path: Sequence[str], default: Any = None) -> Any:
    cur = obj
    for key in path:
        if cur is None:
            return default
        cur = _cfg_get(cur, key, None)
    return default if cur is None else cur


def parse_target_embedding_sync_config(
    training_cfg: Mapping[str, Any] | Any | None,
) -> TargetEmbeddingSyncConfig:
    """Parse and fail-fast validate ``sync_target_embeddings*`` config values."""
    if training_cfg is None:
        return TargetEmbeddingSyncConfig()
    raw_enabled = _cfg_get(training_cfg, "sync_target_embeddings", False)
    raw_interval = _cfg_get(training_cfg, "sync_target_embeddings_interval", 1)
    raw_row_restricted = _cfg_get(
        training_cfg, "sync_target_embeddings_row_restricted", False
    )
    if not isinstance(raw_enabled, bool):
        raise ValueError(  # noqa: TRY004
            f"sync_target_embeddings must be bool, got {raw_enabled!r}"
        )
    if (
        isinstance(raw_interval, bool)
        or not isinstance(raw_interval, int)
        or raw_interval < 1
    ):
        raise ValueError(
            f"sync_target_embeddings_interval must be int >= 1, got {raw_interval!r}"
        )
    if not isinstance(raw_row_restricted, bool):
        raise ValueError(  # noqa: TRY004
            "sync_target_embeddings_row_restricted must be bool, "
            f"got {raw_row_restricted!r}"
        )
    return TargetEmbeddingSyncConfig(
        enabled=raw_enabled,
        interval=raw_interval,
        row_restricted=raw_row_restricted,
    )


def actor_uses_lora(config: Any) -> bool:
    """Return whether the actor configuration enables LoRA adapters."""
    for prefix in ((), ("actor_rollout_ref",)):
        lora_rank = _cfg_get_nested(config, (*prefix, "model", "lora_rank"), 0)
        lora_path = _cfg_get_nested(
            config, (*prefix, "model", "lora_adapter_path"), None
        )
        if (isinstance(lora_rank, int) and not isinstance(lora_rank, bool) and lora_rank > 0) or bool(lora_path):
            return True
    return False


def validate_target_embedding_sync_actor_compatibility(
    config: Any,
    *,
    sync_config: TargetEmbeddingSyncConfig | None = None,
) -> None:
    """Fail-fast on actor configurations incompatible with embedding sync."""
    cfg = sync_config
    if cfg is None:
        training_cfg = _cfg_get_nested(
            config, ("actor_rollout_ref", "rollout", "drafter", "training"), None
        )
        if training_cfg is None:
            training_cfg = _cfg_get_nested(config, ("rollout", "drafter", "training"), None)
        cfg = parse_target_embedding_sync_config(training_cfg)
    if not cfg.enabled:
        return
    if actor_uses_lora(config):
        raise ValueError(
            "sync_target_embeddings is incompatible with LoRA actors "
            "(lora_rank / lora_adapter_path): base actor embeddings are frozen "
            "and LoRA adapter-only export does not contain embed_tokens.weight"
        )


def ensure_frozen_draft_embeddings(trains_draft_embeddings: bool) -> None:
    if trains_draft_embeddings:
        raise ValueError(
            "sync_target_embeddings is unsupported when trains_draft_embeddings=True"
        )


def make_skipped_embedding_sync_metrics(
    *,
    duplicate: bool = False,
    elapsed_sec: float = 0.0,
) -> dict[str, float | int]:
    """Uniform metric schema for skipped sync steps (avoids dashboard gaps)."""
    metrics: dict[str, float | int] = {
        "drafter/embed_staged": 0,
        "drafter/embed_applied": 0,
        "drafter/embed_skipped": 1,
        "drafter/embed_synced": 0,
        "timing_s/drafter_sync_target_embeddings": float(elapsed_sec),
    }
    if duplicate:
        metrics["drafter/embed_sync_skipped_duplicate"] = 1
    return metrics


def plan_embedding_sync(
    config: TargetEmbeddingSyncConfig,
    *,
    global_step: int | None,
    launch: bool = True,
    last_synced_step: int | None = None,
    pending_step: int | None = None,
) -> EmbeddingSyncPlan:
    """Pure decision helper for driver-side target embedding sync gating."""
    if not config.enabled:
        return EmbeddingSyncPlan(should_run=False, reason="disabled", metrics={})
    if not launch:
        return EmbeddingSyncPlan(
            should_run=False,
            reason="not_launched",
            metrics=make_skipped_embedding_sync_metrics(),
        )
    if not config.should_sync(global_step):
        return EmbeddingSyncPlan(
            should_run=False,
            reason="interval_gated",
            metrics=make_skipped_embedding_sync_metrics(),
        )
    if global_step is not None and (
        last_synced_step == global_step or pending_step == global_step
    ):
        return EmbeddingSyncPlan(
            should_run=False,
            reason="duplicate_step",
            metrics=make_skipped_embedding_sync_metrics(duplicate=True),
        )
    return EmbeddingSyncPlan(should_run=True, reason="ready", metrics={})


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


def _find_embedding_fsdp1_wrapper(module: Any) -> tuple[Any, bool]:
    """Return ``(fsdp_unit, recurse)`` scoped as tightly as possible to embeddings.

    When ``embed_tokens`` lives inside a dedicated child ``FSDP`` unit,
    summoning only that unit with ``recurse=False`` avoids materializing the
    entire drafter/actor model.  Otherwise fall back to ``(module, True)``.
    """
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:
        return module, True
    if not isinstance(module, FSDP):
        return module, True
    if not getattr(module, "_is_root", False):
        # Never summon a child FSDP unit before the root module has been
        # lazy-initialized; doing so marks the child as `_is_root=True` and
        # breaks subsequent root forwards and root `summon_full_params`.
        return module, True

    candidate: Any = None
    for sub_name, sub_mod in module.named_modules():
        if (
            not isinstance(sub_mod, FSDP)
            or sub_mod is module
            or getattr(sub_mod, "_is_root", True) is not False
        ):
            continue
        inner = getattr(sub_mod, "_fsdp_wrapped_module", None)
        if inner is None:
            continue
        if isinstance(inner, torch.nn.Embedding) or sub_name.endswith("embed_tokens"):
            candidate = sub_mod
            break
    if candidate is not None:
        return candidate, False
    return module, True


def _normalize_row_indices(row_indices: Any) -> torch.Tensor | None:
    if row_indices is None:
        return None
    if torch.is_tensor(row_indices):
        idx = row_indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    elif isinstance(row_indices, (list, tuple)):
        idx = torch.tensor([int(v) for v in row_indices], dtype=torch.long).reshape(-1)
    else:
        raise ValueError(
            f"row_indices must be a 1D tensor or sequence of ints, got {type(row_indices).__name__}"
        )
    return idx.contiguous()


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
        elif (
            norm == "embed_tokens.weight" or norm.endswith(".embed_tokens.weight")
        ) and id(tensor) not in seen_ids:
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
    for direct in (module, getattr(module, "_fsdp_wrapped_module", None)):
        if isinstance(direct, torch.nn.Embedding):
            return "embed_tokens.weight", validate_embedding_weight(
                direct.weight, label="embed_tokens.weight"
            )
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


def _locate_embedding_module(
    root: Any, target_weight: torch.Tensor
) -> tuple[Any, str, torch.nn.Embedding] | None:
    """Locate ``(parent_module, attr_name, nn.Embedding)`` owning ``target_weight``."""
    if not isinstance(root, torch.nn.Module):
        return None
    for mod_name, mod in root.named_modules():
        if isinstance(mod, torch.nn.Embedding) and mod.weight is target_weight:
            if not mod_name:
                return None
            parts = mod_name.split(".")
            parent: Any = root
            for part in parts[:-1]:
                parent = getattr(parent, part)
            return parent, parts[-1], mod
    return None


def _resize_embedding_module(
    root: Any, target_weight: torch.Tensor, new_num_embeddings: int
) -> tuple[torch.Tensor, bool]:
    """Resize an unsharded frozen ``nn.Embedding`` to ``new_num_embeddings`` rows."""
    located = _locate_embedding_module(root, target_weight)
    if located is None:
        return target_weight, False
    parent, attr_name, old_emb = located
    new_emb = torch.nn.Embedding(
        int(new_num_embeddings),
        int(old_emb.embedding_dim),
        padding_idx=old_emb.padding_idx,
        device=old_emb.weight.device,
        dtype=old_emb.weight.dtype,
    )
    with torch.no_grad():
        new_emb.weight.zero_()
        keep = min(int(old_emb.num_embeddings), int(new_num_embeddings))
        if keep > 0:
            new_emb.weight[:keep].copy_(old_emb.weight[:keep])
    new_emb.weight.requires_grad_(False)
    setattr(parent, attr_name, new_emb)
    logger.info(
        "[drafter target embedding sync] resized %s from vocab=%s to vocab=%s",
        attr_name,
        old_emb.num_embeddings,
        new_num_embeddings,
    )
    return new_emb.weight, True


def _find_t2d_vocab_mask(module: Any) -> torch.Tensor | None:
    for cand in (
        module,
        getattr(module, "module", None),
        getattr(module, "draft_model", None),
        getattr(getattr(module, "module", None), "draft_model", None),
    ):
        t2d = getattr(cand, "t2d", None)
        if torch.is_tensor(t2d) and t2d.dim() == 1 and t2d.dtype == torch.bool:
            return t2d.detach().to(device="cpu")
    return None


def _slice_rows_for_export(
    weight: torch.Tensor, row_indices: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Optionally select requested rows from a full 2D embedding weight."""
    source_vocab_size = int(weight.shape[0])
    if row_indices is None or int(row_indices.numel()) == 0:
        return weight, None, source_vocab_size
    if int(row_indices.numel()) >= source_vocab_size:
        return weight, None, source_vocab_size
    min_idx = int(row_indices.min().item())
    max_idx = int(row_indices.max().item())
    if min_idx < 0 or max_idx >= source_vocab_size:
        raise ValueError(
            f"Embedding row_indices out of range for vocab={source_vocab_size}: "
            f"min={min_idx}, max={max_idx}"
        )
    idx_dev = row_indices.to(device=weight.device, dtype=torch.long)
    selected = weight.index_select(0, idx_dev)
    return selected, row_indices, source_vocab_size


def extract_actor_embedding_snapshot(
    module: Any,
    *,
    rank: int | None = 0,
    row_indices: Any = None,
) -> dict[str, Any] | None:
    """Gather a detached CPU snapshot (full or row-restricted) of actor embeddings."""
    norm_rows = _normalize_row_indices(row_indices)

    def _finalize(name: str, full_weight: torch.Tensor) -> dict[str, Any] | None:
        if rank not in (None, 0):
            return None
        sliced, exported_rows, source_vocab = _slice_rows_for_export(
            full_weight, norm_rows
        )
        cpu_weight = sliced.detach().to(device="cpu", copy=True).contiguous()
        return {
            "name": name,
            "weight": cpu_weight,
            "row_indices": exported_rows,
            "source_vocab_size": source_vocab,
            "selected_rows": (
                int(exported_rows.numel()) if exported_rows is not None else 0
            ),
        }

    if is_fsdp1_module(module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        target_unit, recurse = _find_embedding_fsdp1_wrapper(module)
        if recurse:
            logger.debug(
                "[actor embedding export] FSDP1 root summon_full_params(recurse=True) "
                "materializes full wrapped module temporarily"
            )
        with FSDP.summon_full_params(target_unit, writeback=False, recurse=recurse):
            name, weight = resolve_embedding_parameter(
                target_unit if not recurse else module
            )
            return _finalize(name, weight)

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
        return _finalize(name, gathered)

    return _finalize(name, weight)


def extract_actor_embedding_weight(
    module: Any,
    *,
    rank: int | None = 0,
    row_indices: Any = None,
) -> tuple[str, torch.Tensor | None]:
    """Gather a detached CPU tensor of the actor's input embedding weight."""
    snap = extract_actor_embedding_snapshot(module, rank=rank, row_indices=row_indices)
    if snap is None:
        name, _ = resolve_embedding_parameter(module)
        return name, None
    return str(snap["name"]), snap["weight"]


# ---------------------------------------------------------------------------
# DTensor placement & local shard bounds helpers (torch-version encapsulated)
# ---------------------------------------------------------------------------


def _dtensor_placement_classes() -> tuple[type | None, type | None]:
    try:
        from torch.distributed.tensor.placement_types import Replicate, Shard

        return Shard, Replicate
    except ImportError:
        try:
            from torch.distributed._tensor.placement_types import Replicate, Shard

            return Shard, Replicate
        except ImportError:
            return None, None


def _is_dtensor_shard_placement(placement: Any) -> bool:
    shard_cls, _ = _dtensor_placement_classes()
    if shard_cls is not None and isinstance(placement, shard_cls):
        return True
    return callable(getattr(placement, "is_shard", None)) and bool(placement.is_shard())


def _is_dtensor_replicate_placement(placement: Any) -> bool:
    _, replicate_cls = _dtensor_placement_classes()
    if replicate_cls is not None and isinstance(placement, replicate_cls):
        return True
    return callable(getattr(placement, "is_replicate", None)) and bool(
        placement.is_replicate()
    )


def _compute_dtensor_local_bounds(
    global_shape: tuple[int, ...],
    mesh: Any,
    placements: tuple[Any, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute ``(local_shape, global_offset)`` safely across PyTorch versions."""
    try:
        from torch.distributed.tensor._utils import (
            compute_local_shape_and_global_offset,
        )

        local_shape, global_offset = compute_local_shape_and_global_offset(
            global_shape, mesh, placements
        )
        return tuple(int(v) for v in local_shape), tuple(int(v) for v in global_offset)
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "[drafter target embedding sync] DTensor _utils fallback triggered: %s", exc
        )

    # Pure math fallback matching torch.chunk / DTensor Shard semantics.
    shape = [int(v) for v in global_shape]
    offset = [0] * len(global_shape)
    coords = tuple(int(c) for c in mesh.get_coordinate())
    for mesh_dim, placement in enumerate(placements):
        if not _is_dtensor_shard_placement(placement):
            continue
        tensor_dim = int(placement.dim)
        num_chunks = int(mesh.size(mesh_dim))
        coord = coords[mesh_dim]
        dim_size = shape[tensor_dim]
        chunk_size = (dim_size + num_chunks - 1) // num_chunks
        start = min(coord * chunk_size, dim_size)
        end = min(start + chunk_size, dim_size)
        offset[tensor_dim] += start
        shape[tensor_dim] = end - start
    return tuple(shape), tuple(offset)


def _is_dtensor(tensor: Any) -> bool:
    return (
        callable(getattr(tensor, "to_local", None))
        and getattr(tensor, "device_mesh", None) is not None
    )


# ---------------------------------------------------------------------------
# Chunked copy & streaming diff (avoids full-table .to() and 3x fp32 peaks)
# ---------------------------------------------------------------------------


def _chunked_copy_and_diff(
    target_tensor: torch.Tensor,
    source_tensor: torch.Tensor,
    *,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy ``source_tensor`` into ``target_tensor`` in bounded row chunks.

    Returns scalar CPU ``(sq_diff_sum_f64, max_abs_diff_f64)`` tensors without
    ever materializing a full-table device cast or full-table fp32 diff buffer.
    """
    rows = int(source_tensor.shape[0])
    cols = int(source_tensor.shape[1]) if source_tensor.dim() == 2 else 1
    sq_sum = 0.0
    max_abs = 0.0
    if rows == 0 or cols == 0:
        return (
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
        )
    elem_bytes = max(int(target_tensor.element_size()), 4)
    row_bytes = max(cols * elem_bytes, 1)
    chunk_rows = max(1, int(chunk_bytes) // row_bytes)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        src_chunk = source_tensor[start:end].to(
            device=target_tensor.device, dtype=target_tensor.dtype
        )
        tgt_chunk = target_tensor[start:end]
        diff = src_chunk.detach().float() - tgt_chunk.detach().float()
        sq_sum += float(diff.pow(2).sum().detach().cpu().item())
        chunk_max = float(diff.abs().max().detach().cpu().item())
        max_abs = max(max_abs, chunk_max)
        del diff
        tgt_chunk.copy_(src_chunk, non_blocking=False)
        del src_chunk
    return (
        torch.tensor(sq_sum, dtype=torch.float64),
        torch.tensor(max_abs, dtype=torch.float64),
    )


def _chunked_sparse_copy_and_diff(
    target_tensor: torch.Tensor,
    row_indices: torch.Tensor,
    source_rows: torch.Tensor,
    *,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply row-restricted ``source_rows`` at ``row_indices`` in bounded chunks."""
    num_rows = int(row_indices.numel())
    cols = int(source_rows.shape[1]) if source_rows.dim() == 2 else 1
    sq_sum = 0.0
    max_abs = 0.0
    if num_rows == 0 or cols == 0:
        return (
            torch.tensor(0.0, dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
        )
    elem_bytes = max(int(target_tensor.element_size()), 4)
    row_bytes = max(cols * elem_bytes, 1)
    chunk_rows = max(1, int(chunk_bytes) // row_bytes)
    for start in range(0, num_rows, chunk_rows):
        end = min(start + chunk_rows, num_rows)
        idx_chunk = row_indices[start:end].to(
            device=target_tensor.device, dtype=torch.long
        )
        src_chunk = source_rows[start:end].to(
            device=target_tensor.device, dtype=target_tensor.dtype
        )
        old_chunk = target_tensor.index_select(0, idx_chunk)
        diff = src_chunk.detach().float() - old_chunk.detach().float()
        sq_sum += float(diff.pow(2).sum().detach().cpu().item())
        chunk_max = float(diff.abs().max().detach().cpu().item())
        max_abs = max(max_abs, chunk_max)
        del diff, old_chunk
        target_tensor.index_copy_(0, idx_chunk, src_chunk)
        del src_chunk, idx_chunk
    return (
        torch.tensor(sq_sum, dtype=torch.float64),
        torch.tensor(max_abs, dtype=torch.float64),
    )


def _all_reduce_diff_scalars(
    sq_diff: torch.Tensor,
    max_abs: torch.Tensor,
    *,
    mesh: Any,
    sharded_dims: list[int],
) -> tuple[float, float]:
    if dist.is_initialized() and sharded_dims:
        mesh_dev = getattr(mesh, "device_type", None)
        reduce_dev = torch.device(mesh_dev) if mesh_dev is not None else torch.device("cpu")
        reduce_dtype = torch.float32 if reduce_dev.type == "npu" else torch.float64
        sq_buf = sq_diff.to(device=reduce_dev, dtype=reduce_dtype)
        max_buf = max_abs.to(device=reduce_dev, dtype=reduce_dtype)
        for dim_idx in sharded_dims:
            if int(mesh.size(dim_idx)) > 1:
                group = mesh.get_group(dim_idx)
                dist.all_reduce(sq_buf, op=dist.ReduceOp.SUM, group=group)
                dist.all_reduce(max_buf, op=dist.ReduceOp.MAX, group=group)
        sq_diff = sq_buf.detach().cpu().to(torch.float64)
        max_abs = max_buf.detach().cpu().to(torch.float64)
    return float(sq_diff.sqrt().item()), float(max_abs.item())


def _copy_into_dtensor_embedding(
    target_weight: Any,
    source_weight: torch.Tensor,
    *,
    row_indices: torch.Tensor | None = None,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> tuple[float, float]:
    mesh = getattr(target_weight, "device_mesh", None)
    placements = tuple(getattr(target_weight, "placements", ()))
    if mesh is None or not placements:
        raise NotImplementedError("Target embedding DTensor lacks mesh or placements")
    sharded_dims = []
    for dim_idx, placement in enumerate(placements):
        if _is_dtensor_shard_placement(placement):
            sharded_dims.append(dim_idx)
        elif not _is_dtensor_replicate_placement(placement):
            raise NotImplementedError(
                f"Unsupported DTensor placement: {type(placement).__name__}"
            )

    local_target = target_weight.to_local()
    local_shape, offset = _compute_dtensor_local_bounds(
        tuple(int(d) for d in target_weight.shape), mesh, placements
    )
    if tuple(local_target.shape) != tuple(local_shape):
        raise RuntimeError(
            "DTensor local shard shape mismatch: "
            f"{tuple(local_target.shape)} != {tuple(local_shape)}"
        )
    r0, c0 = int(offset[0]), int(offset[1])
    r1, c1 = r0 + int(local_shape[0]), c0 + int(local_shape[1])

    if row_indices is not None:
        in_shard = (row_indices >= r0) & (row_indices < r1)
        if bool(in_shard.any().item()):
            local_rows = (row_indices[in_shard] - r0).contiguous()
            src_rows = source_weight[in_shard, c0:c1]
            sq_diff, max_abs = _chunked_sparse_copy_and_diff(
                local_target, local_rows, src_rows, chunk_bytes=chunk_bytes
            )
        else:
            sq_diff = torch.tensor(0.0, dtype=torch.float64)
            max_abs = torch.tensor(0.0, dtype=torch.float64)
    else:
        src_rows = int(source_weight.shape[0])
        overlap_r0 = max(r0, 0)
        overlap_r1 = min(r1, src_rows)
        if overlap_r1 > overlap_r0 and c1 > c0:
            local_start = overlap_r0 - r0
            local_end = overlap_r1 - r0
            sq_diff, max_abs = _chunked_copy_and_diff(
                local_target[local_start:local_end],
                source_weight[overlap_r0:overlap_r1, c0:c1],
                chunk_bytes=chunk_bytes,
            )
        else:
            sq_diff = torch.tensor(0.0, dtype=torch.float64)
            max_abs = torch.tensor(0.0, dtype=torch.float64)

    if target_weight.is_leaf:
        target_weight.requires_grad_(False)
    return _all_reduce_diff_scalars(
        sq_diff, max_abs, mesh=mesh, sharded_dims=sharded_dims
    )


def apply_target_embedding_weight(
    drafter_model: Any,
    source_weight: torch.Tensor,
    *,
    trains_draft_embeddings: bool = False,
    global_step: int | None = None,
    row_indices: Any = None,
    source_vocab_size: int | None = None,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
) -> dict[str, Any]:
    """Copy actor input embeddings into a drafter model while keeping them frozen."""
    ensure_frozen_draft_embeddings(trains_draft_embeddings)
    source = validate_embedding_weight(source_weight, label="source embedding")
    norm_rows = _normalize_row_indices(row_indices)
    if is_fsdp1_module(drafter_model):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        target_unit, recurse = _find_embedding_fsdp1_wrapper(drafter_model)
        if recurse:
            logger.warning(
                "[drafter target embedding sync] FSDP1 drafter lacks a dedicated "
                "embedding FSDP unit; summon_full_params(recurse=True) will "
                "temporarily materialize all wrapped drafter parameters"
            )
        with FSDP.summon_full_params(target_unit, writeback=True, recurse=recurse):
            return _apply_resolved_embedding(
                target_unit if not recurse else drafter_model,
                source,
                global_step,
                row_indices=norm_rows,
                source_vocab_size=source_vocab_size,
                chunk_bytes=chunk_bytes,
                allow_resize=False,
            )
    return _apply_resolved_embedding(
        drafter_model,
        source,
        global_step,
        row_indices=norm_rows,
        source_vocab_size=source_vocab_size,
        chunk_bytes=chunk_bytes,
        allow_resize=True,
    )


def _apply_resolved_embedding(
    drafter_model: Any,
    source_weight: torch.Tensor,
    global_step: int | None,
    *,
    row_indices: torch.Tensor | None = None,
    source_vocab_size: int | None = None,
    chunk_bytes: int = DEFAULT_EMBEDDING_APPLY_CHUNK_BYTES,
    allow_resize: bool = True,
) -> dict[str, Any]:
    target_name, target_weight = resolve_embedding_parameter(drafter_model)
    src_rows, src_cols = int(source_weight.shape[0]), int(source_weight.shape[1])
    tgt_rows, tgt_cols = int(target_weight.shape[0]), int(target_weight.shape[1])
    if src_cols != tgt_cols:
        raise ValueError(
            "Target-to-drafter embedding shape mismatch: "
            f"source={tuple(source_weight.shape)}, target={tuple(target_weight.shape)}"
        )

    padded_rows = 0
    resized_from_rows: int | None = None
    selected_rows = 0
    effective_source = source_weight.detach()

    if row_indices is not None:
        if int(row_indices.numel()) != src_rows:
            raise ValueError(
                "Sparse embedding sync row_indices length mismatch: "
                f"len(row_indices)={int(row_indices.numel())}, source_rows={src_rows}"
            )
        selected_rows = src_rows
        if selected_rows > 0:
            min_idx = int(row_indices.min().item())
            max_idx = int(row_indices.max().item())
            if min_idx < 0:
                raise ValueError(
                    f"Sparse embedding sync row index out of range: min={min_idx}"
                )
            req_vocab = max(int(source_vocab_size or 0), max_idx + 1)
            if req_vocab > tgt_rows:
                if allow_resize and not _is_dtensor(target_weight):
                    new_weight, did_resize = _resize_embedding_module(
                        drafter_model, target_weight, req_vocab
                    )
                    if did_resize:
                        resized_from_rows = tgt_rows
                        target_weight = new_weight
                        tgt_rows = int(target_weight.shape[0])
                if max_idx >= tgt_rows:
                    raise ValueError(
                        "Sparse embedding sync row index out of range: "
                        f"max={max_idx}, target_rows={tgt_rows}"
                    )
        if source_vocab_size is not None and int(source_vocab_size) < tgt_rows:
            padded_rows = tgt_rows - int(source_vocab_size)
    else:
        if src_rows < tgt_rows:
            # Target drafter vocab is padded (e.g. TP alignment): copy the
            # first ``src_rows`` rows and preserve existing padding rows.
            padded_rows = tgt_rows - src_rows
        elif src_rows > tgt_rows:
            t2d = _find_t2d_vocab_mask(drafter_model)
            if (
                t2d is not None
                and int(t2d.numel()) == src_rows
                and int(t2d.sum().item()) == tgt_rows
            ):
                effective_source = effective_source[t2d.to(device=effective_source.device)]
                src_rows = int(effective_source.shape[0])
            elif allow_resize and not _is_dtensor(target_weight):
                new_weight, did_resize = _resize_embedding_module(
                    drafter_model, target_weight, src_rows
                )
                if not did_resize:
                    raise ValueError(
                        "Target-to-drafter embedding shape mismatch: "
                        f"source={tuple(source_weight.shape)}, target={tuple(target_weight.shape)}"
                    )
                resized_from_rows = tgt_rows
                target_weight = new_weight
                tgt_rows = int(target_weight.shape[0])
            else:
                raise ValueError(
                    "Target-to-drafter embedding shape mismatch (cannot resize "
                    f"sharded parameter): source={tuple(source_weight.shape)}, "
                    f"target={tuple(target_weight.shape)}"
                )

    with torch.no_grad():
        if _is_dtensor(target_weight):
            l2_diff, max_abs_diff = _copy_into_dtensor_embedding(
                target_weight,
                effective_source,
                row_indices=row_indices,
                chunk_bytes=chunk_bytes,
            )
        elif row_indices is not None:
            sq_diff, max_abs = _chunked_sparse_copy_and_diff(
                target_weight, row_indices, effective_source, chunk_bytes=chunk_bytes
            )
            l2_diff = float(sq_diff.sqrt().item())
            max_abs_diff = float(max_abs.item())
            if target_weight.is_leaf:
                target_weight.requires_grad_(False)
        else:
            sq_diff, max_abs = _chunked_copy_and_diff(
                target_weight[:src_rows], effective_source, chunk_bytes=chunk_bytes
            )
            l2_diff = float(sq_diff.sqrt().item())
            max_abs_diff = float(max_abs.item())
            if target_weight.is_leaf:
                target_weight.requires_grad_(False)

    return {
        "accepted": True,
        "applied": True,
        "pending": False,
        "deferred": False,
        "global_step": global_step,
        "name": target_name,
        "shape": tuple(int(d) for d in target_weight.shape),
        "selected_rows": selected_rows,
        "padded_rows": padded_rows,
        "resized_from_rows": resized_from_rows,
        "l2_diff": l2_diff,
        "max_abs_diff": max_abs_diff,
    }


def _flatten_records(results: Any) -> list[Any]:
    flat: list[Any] = []
    stack = [results]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(reversed(item))
        elif item is not None:
            flat.append(item)
    return flat


def aggregate_embedding_sync_metrics(
    results: Any,
    *,
    elapsed_sec: float = 0.0,
    expected_workers: Sequence[str] | None = None,
) -> dict[str, float | int]:
    """Aggregate worker acknowledgements with strict all-owning-replica accounting."""
    records = _flatten_records(results)
    expected_set = (
        {str(w) for w in expected_workers} if expected_workers else None
    )

    owning_records: list[dict[str, Any]] = []
    acked_workers: set[str] = set()
    applied_records: list[dict[str, Any]] = []
    n_acked = 0
    n_applied = 0
    n_failed = 0

    for rec in records:
        if not isinstance(rec, dict):
            n_failed += 1
            continue
        worker_id = rec.get("worker_id")
        worker_str = str(worker_id) if worker_id is not None else None
        reason = rec.get("reason")
        if (
            not rec.get("accepted")
            and reason in _NON_OWNING_SKIP_REASONS
            and (expected_set is None or worker_str not in expected_set)
        ):
            continue
        owning_records.append(rec)
        if rec.get("accepted"):
            n_acked += 1
            if worker_str is not None:
                acked_workers.add(worker_str)
            if rec.get("applied"):
                n_applied += 1
                applied_records.append(rec)
        else:
            n_failed += 1

    if expected_set is not None:
        n_expected = len(expected_set)
        missing = expected_set - acked_workers
        n_failed = max(n_failed, len(missing))
    else:
        # Preserve exact count of owning replicas plus malformed entries.
        n_expected = len(owning_records) + sum(
            1 for r in records if not isinstance(r, dict)
        )

    all_staged = n_expected > 0 and n_failed == 0 and n_acked == n_expected
    all_applied = n_expected > 0 and n_failed == 0 and n_applied == n_expected
    if n_failed > 0:
        logger.warning(
            "[drafter target embedding sync] partial or failed ACK: "
            "n_acked=%s n_applied=%s n_expected=%s n_failed=%s",
            n_acked,
            n_applied,
            n_expected,
            n_failed,
        )

    metrics: dict[str, float | int] = {
        "drafter/embed_staged": int(all_staged),
        "drafter/embed_applied": int(all_applied),
        "drafter/embed_skipped": int(n_expected == 0),
        "drafter/embed_synced": int(all_applied),
        "drafter/embed_sync_n_acked": int(n_acked),
        "drafter/embed_sync_n_expected": int(n_expected),
        "drafter/embed_sync_n_failed": int(n_failed),
        "timing_s/drafter_sync_target_embeddings": float(elapsed_sec),
    }
    l2_vals = [
        float(r["l2_diff"]) for r in applied_records if r.get("l2_diff") is not None
    ]
    max_vals = [
        float(r["max_abs_diff"])
        for r in applied_records
        if r.get("max_abs_diff") is not None
    ]
    padded_vals = [
        int(r["padded_rows"])
        for r in applied_records
        if r.get("padded_rows") is not None
    ]
    if l2_vals:
        metrics["drafter/embed_sync_l2_diff"] = max(l2_vals)
    if max_vals:
        metrics["drafter/embed_sync_max_abs_diff"] = max(max_vals)
    if padded_vals:
        metrics["drafter/embed_sync_padded_rows"] = max(padded_vals)
    return metrics
