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
"""Draft-weight publishing helpers for SPECO rollout adapters."""

from __future__ import annotations

import atexit
import logging
import json
import os
import time
import threading
from contextlib import contextmanager
from typing import Any, Optional, cast

from omegaconf import OmegaConf, open_dict

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

try:
    from verl.single_controller.base.decorator import Dispatch, register
except Exception:  # noqa: BLE001
    Dispatch = None

    def register(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


def _ray_module():
    import ray

    return ray


def _torch_module():
    import torch

    return torch


def _get_nested(config: Any, path: tuple[str, ...], default=None):
    current = config
    for key in path:
        if current is None:
            return default
        if hasattr(current, "get"):
            current = current.get(key, default)
        else:
            current = getattr(current, key, default)
    return current


@contextmanager
def _without_speco_drafter_rollout_config(worker: Any):
    """Hide SPECO-only rollout config while VERL builds its upstream dataclass."""
    worker_config = getattr(worker, "config", None)
    if worker_config is None:
        yield
        return
    rollout_config = (
        cast(Any, worker_config).get("rollout")
        if hasattr(worker_config, "get")
        else getattr(worker_config, "rollout", None)
    )
    if rollout_config is None or not hasattr(rollout_config, "get"):
        yield
        return

    missing = object()
    drafter_config = rollout_config.get("drafter", missing)
    if drafter_config is missing:
        yield
        return

    if OmegaConf.is_config(rollout_config):
        with open_dict(rollout_config):
            del rollout_config["drafter"]
    else:
        del rollout_config["drafter"]
    try:
        yield
    finally:
        if OmegaConf.is_config(rollout_config):
            with open_dict(rollout_config):
                rollout_config["drafter"] = drafter_config
        else:
            rollout_config["drafter"] = drafter_config


def rollout_backend_name(config: Any) -> Optional[str]:
    return _get_nested(config, ("rollout", "name"), None) or _get_nested(
        config, ("actor_rollout_ref", "rollout", "name"), None
    )


def _gpu_transfer_training_config(worker):
    """Resolve actor settings even when verl strips drafter training metadata."""
    config = getattr(worker, "config", None)
    fallback = None
    for path in (
        ("rollout", "drafter", "training"),
        ("actor_rollout_ref", "rollout", "drafter", "training"),
    ):
        training = _get_nested(config, path, None)
        if training is not None:
            source = ".".join(path)
            if any(
                key in training
                for key in (
                    "gpu_transfer_optimizations",
                    "gpu_head_numpy_transport",
                    "gpu_publish_cast_before_copy",
                )
            ):
                return training, source
            if fallback is None:
                fallback = (training, source)
    serialized = getattr(type(worker), "_speco_drafter_config_env", None) or getattr(
        type(worker), "_speco_sglang_drafter_config_env", None
    )
    if serialized:
        import json

        try:
            drafter = json.loads(serialized)
        except (TypeError, ValueError):
            return None, "invalid_serialized_config"
        if isinstance(drafter, dict) and isinstance(drafter.get("training"), dict):
            return drafter["training"], "serialized_drafter_config"
    return fallback if fallback is not None else (None, "missing_training_config")


def actor_training_backend_name(config: Any) -> str:
    value = _get_nested(config, ("actor", "strategy"), None)
    if value is None:
        value = _get_nested(config, ("actor_rollout_ref", "actor", "strategy"), None)
    if value is None:
        value = _get_nested(config, ("model_engine",), None)
    return str(value or "fsdp").strip().lower()


def veomni_parallel_layout(config: Any) -> dict[str, Any]:
    actor_config = _get_nested(config, ("actor",), None)
    if actor_config is None:
        actor_config = _get_nested(config, ("actor_rollout_ref", "actor"), {})
    veomni_config = _get_nested(actor_config, ("veomni",), {}) or {}
    rollout_config = _get_nested(config, ("rollout",), None)
    if rollout_config is None:
        rollout_config = _get_nested(config, ("actor_rollout_ref", "rollout"), {})
    return {
        "ulysses_parallel_size": int(
            _get_nested(veomni_config, ("ulysses_parallel_size",), 1) or 1
        ),
        "expert_parallel_size": int(
            _get_nested(veomni_config, ("expert_parallel_size",), 1) or 1
        ),
        "router_replay_mode": str(
            _get_nested(veomni_config, ("router_replay", "mode"), "disabled")
            or "disabled"
        ).upper(),
        "rollout_routing_replay": bool(
            _get_nested(rollout_config, ("enable_rollout_routing_replay",), False)
        ),
    }


def validate_veomni_parallel_layout(config: Any) -> dict[str, Any]:
    layout = veomni_parallel_layout(config)
    router_mode = layout["router_replay_mode"]
    rollout_replay = layout["rollout_routing_replay"]
    if router_mode not in {"DISABLED", "R2", "R3"}:
        raise ValueError(
            "VeOmni router_replay.mode must be disabled, R2, or R3, got "
            f"{router_mode!r}"
        )
    if router_mode == "R3" and not rollout_replay:
        raise RuntimeError(
            "VeOmni router_replay.mode=R3 requires "
            "actor_rollout_ref.rollout.enable_rollout_routing_replay=True"
        )
    if router_mode == "R2" and rollout_replay:
        raise RuntimeError(
            "VeOmni router_replay.mode=R2 must not enable rollout routing replay"
        )
    return layout


def pack_target_head_reference(payload: dict, target_version: int) -> dict:
    """Put one immutable CPU snapshot; return only small driver metadata.

    BF16 is carried as uint8 bytes so Ray can use its NumPy object-store
    transport without pickling a large torch storage. No numerical conversion
    or device operation is performed here.
    """
    torch = _torch_module()
    from verl_speco.integration.phase_timing import phase_span

    weight = payload["weight"]
    if weight.device.type != "cpu" or weight.dtype != torch.bfloat16:
        raise RuntimeError("Target head reference requires a CPU BF16 snapshot")
    encoded = dict(payload)
    encoded["weight"] = weight.view(torch.uint8).numpy()
    encoded["head_weight_encoding"] = "bf16_uint8"
    encoded["target_version"] = int(target_version)
    with phase_span("lm_head_object_store_put", target_version=target_version):
        payload_ref = _ray_module().put(encoded)
    return {
        "target_head_ref": payload_ref,
        "target_version": int(target_version),
        "export_strategy": payload.get("export_strategy", "unknown"),
        "source_vocab_size": payload.get("source_vocab_size", 0),
        "head_payload_bytes": int(encoded["weight"].nbytes),
        "export_diagnostics": payload.get("export_diagnostics", {}),
    }


def resolve_target_head_reference(payload: dict, target_version: int | None) -> dict:
    """Resolve on selected drafter ranks, preserving driver-owned safeguards."""
    if "target_head_ref" not in payload:
        return payload
    ray = _ray_module()
    ref = payload["target_head_ref"]
    if (
        target_version is None
        or not isinstance(ref, ray.ObjectRef)
        or payload.get("target_version") != target_version
    ):
        raise RuntimeError("Invalid Bubble target head reference/version")
    from verl_speco.integration.phase_timing import phase_span

    with phase_span("lm_head_worker_resolve", target_version=target_version):
        decoded = ray.get(ref)
        if (
            not isinstance(decoded, dict)
            or decoded.get("target_version") != target_version
            or decoded.get("head_weight_encoding") != "bf16_uint8"
        ):
            raise RuntimeError("Mismatched Bubble target head object-store snapshot")
        import numpy as np
        import warnings

        bits = decoded.get("weight")
        if (
            not isinstance(bits, np.ndarray)
            or bits.dtype != np.uint8
            or bits.ndim != 2
            or bits.shape[-1] % 2
            or not bits.flags.c_contiguous
        ):
            raise RuntimeError("Invalid Bubble target head BF16 bit array")
        torch = _torch_module()
        # The shared CPU snapshot is read-only supervision. Backend sync only
        # reads/caches it; applying it copies into the device head, never back.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable"
            )
            weight = torch.from_numpy(bits).view(torch.bfloat16)
        result = {**decoded, "weight": weight}
        for key in (
            "defer_device_apply",
            "require_target_head_ack",
            "target_worker_ids",
            "protected_target_versions",
            "source_target_version",
        ):
            if key in payload:
                result[key] = payload[key]
        return result


def materialize_draft_weights_payload(weights: Any) -> tuple[Any, bool]:
    """Resolve direct tensor payloads or Ray ObjectRef-backed payloads."""

    try:
        ray = _ray_module()
        object_ref_type = ray.ObjectRef
    except Exception:  # noqa: BLE001
        ray = None
        object_ref_type = ()

    used_ref = False
    if isinstance(weights, dict) and "weights_ref" in weights:
        weights_ref = weights["weights_ref"]
        if object_ref_type and isinstance(weights_ref, object_ref_type):
            weights = ray.get(weights_ref)
        else:
            weights = weights_ref
        used_ref = True
    elif object_ref_type and isinstance(weights, object_ref_type):
        weights, used_ref = ray.get(weights), True
    if isinstance(weights, dict) and "_speco_cpu_tensor_wire_v1" in weights:
        from verl_speco.integration.tensor_wire import (
            decode_cpu_tensors,
            tensor_payload_bytes,
        )

        started = time.perf_counter()
        weights = decode_cpu_tensors(weights)
        logger.warning(
            "[drafter publish wire] action=decode encoding=numpy_bytes_v1 entries=%s bytes=%s elapsed_s=%.4f",
            len(weights),
            tensor_payload_bytes(weights),
            time.perf_counter() - started,
        )
    return weights, used_ref


def _release_publish_host_memory() -> dict[str, Any]:
    """Run the repository's best-effort process-local host-memory reclaim."""

    from verl_speco.trainer.checkpoint import (
        collect_checkpoint_memory_snapshot,
        format_checkpoint_memory_snapshot,
        release_checkpoint_host_memory,
    )

    before = collect_checkpoint_memory_snapshot()
    reclaim = release_checkpoint_host_memory()
    after = collect_checkpoint_memory_snapshot()
    return {
        **reclaim,
        "memory_before": format_checkpoint_memory_snapshot(before),
        "memory_after": format_checkpoint_memory_snapshot(after),
    }


_publish_reclaim_policy = None
_publish_reclaim_lock = threading.Lock()


def _release_publish_host_memory_on_demand(released_bytes):
    from verl_speco.integration.publish_reclaim import (
        PublishReclaimPolicy,
        cgroup_memory_pressure,
    )
    from verl_speco.trainer.checkpoint import (
        collect_checkpoint_memory_snapshot,
        format_checkpoint_memory_snapshot,
    )

    global _publish_reclaim_policy
    with _publish_reclaim_lock:
        if _publish_reclaim_policy is None:
            _publish_reclaim_policy = PublishReclaimPolicy()
            atexit.register(_release_publish_host_memory)
        started = time.perf_counter()
        snapshot = collect_checkpoint_memory_snapshot()
        reason = _publish_reclaim_policy.decide(
            released_bytes, snapshot, cgroup_pressure=cgroup_memory_pressure()
        )
        details = {
            "reclaim_reason": reason,
            "released_bytes": released_bytes,
            "since_reclaim_bytes": _publish_reclaim_policy.pending_bytes,
            "release_count": _publish_reclaim_policy.releases,
        }
        if reason == "deferred":
            memory = format_checkpoint_memory_snapshot(snapshot)
            return {
                **details,
                "reclaim_action": "deferred",
                "heap_trimmed": False,
                "memory_before": memory,
                "memory_after": memory,
                "elapsed_sec": time.perf_counter() - started,
            }
        result = _release_publish_host_memory()
        _publish_reclaim_policy.reset()
        return {**result, **details}


def release_draft_weights_payload(
    weights: Any, *, defer_host_reclaim: bool = False, released_bytes: int = 0
) -> dict[str, Any]:
    """Drop a consumed publish payload before reclaiming allocator pages."""

    try:
        num_weights = len(weights) if weights is not None else 0
    except (TypeError, AttributeError):
        num_weights = 0

    payload_cleared = False
    clear = getattr(weights, "clear", None)
    if callable(clear):
        try:
            clear()
            payload_cleared = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to clear drafter publish payload: %s", exc)

    reclaim = (
        _release_publish_host_memory_on_demand(released_bytes)
        if defer_host_reclaim and payload_cleared
        else _release_publish_host_memory()
    )
    return {
        "num_weights": int(num_weights),
        "payload_cleared": int(payload_cleared),
        **reclaim,
    }


def resolve_drafter_publish_payload(published_payload: Any) -> Any:
    """Normalize direct or Ray-ref draft publish payload."""

    if isinstance(published_payload, dict) and "weights_ref" in published_payload:
        return published_payload

    return published_payload


def drafter_rollout_enabled(config: Any) -> bool:
    missing = object()
    for path in (
        ("rollout", "drafter", "enable"),
        ("actor_rollout_ref", "rollout", "drafter", "enable"),
    ):
        configured = _get_nested(config, path, missing)
        if configured is not missing:
            # An explicit false must win over a stale process-level drafter
            # environment left by a previous rollout configuration.
            return bool(configured)
    try:
        from verl_speco.integration.sglang_runtime import _load_env_drafter_config

        return bool(_load_env_drafter_config().get("enable"))
    except Exception:  # noqa: BLE001
        return False


def drafter_speculative_algorithm(config: Any) -> str:
    value = _get_nested(config, ("rollout", "drafter", "speculative_algorithm"), None)
    if value is None:
        value = _get_nested(
            config,
            ("actor_rollout_ref", "rollout", "drafter", "speculative_algorithm"),
            None,
        )
    return str(value or "").upper()


def install_sglang_runtime_for_worker(worker: Any) -> None:
    """Install SPECO SGLang runtime hooks inside an actor-rollout worker process."""

    try:
        from verl_speco.integration.drafter_config_env import (
            get_drafter_config_env,
            set_drafter_config_env,
        )
        from verl_speco.integration.sglang_runtime import (
            patch_sglang_server_adapter_update,
        )
    except Exception:  # noqa: BLE001
        return

    drafter_env = getattr(type(worker), "_speco_drafter_config_env", None)
    if drafter_env:
        set_drafter_config_env(drafter_env)
    if get_drafter_config_env():
        patch_sglang_server_adapter_update()


def install_vllm_runtime_for_worker(worker: Any) -> None:
    """Install SPECO vLLM runtime hooks inside an actor-rollout worker process."""

    try:
        from verl_speco.integration.vllm_runtime import (
            install_vllm_runtime_for_worker as _install,
        )
    except Exception:  # noqa: BLE001
        return

    _install(worker)


def install_rollout_runtime_for_worker(worker: Any) -> None:
    backend = rollout_backend_name(getattr(worker, "config", None))
    if backend == "vllm":
        install_vllm_runtime_for_worker(worker)
        return
    install_sglang_runtime_for_worker(worker)


def install_oldlogprob_hidden_runtime_for_worker(worker: Any) -> None:
    """Install old-logprob hidden collection hooks inside an actor worker process."""

    if getattr(worker, "_is_actor", True) is False:
        return

    try:
        from verl_speco.integration.oldlogprob_runtime import (
            install_oldlogprob_hidden_runtime_patch,
            install_oldlogprob_hidden_runtime_patch_megatron,
            oldlogprob_hidden_runtime_enabled,
        )
    except Exception:  # noqa: BLE001
        return

    drafter_env = getattr(type(worker), "_speco_drafter_config_env", None) or None
    if not oldlogprob_hidden_runtime_enabled(
        getattr(worker, "config", None), drafter_env=drafter_env
    ):
        return
    actor_backend = actor_training_backend_name(getattr(worker, "config", None))
    if actor_backend != "veomni":
        install_oldlogprob_hidden_runtime_patch()
        install_oldlogprob_hidden_runtime_patch_megatron()
        return

    patched = install_oldlogprob_hidden_runtime_patch(actor_backend="veomni")
    if not patched:
        raise RuntimeError(
            "SPECO could not install VeOmni old-logprob hidden collection. "
            "Verify the installed verl and VeOmni versions before enabling drafter co-training."
        )
    validate_veomni_parallel_layout(getattr(worker, "config", None))


def validate_oldlogprob_hidden_runtime_for_worker(worker: Any) -> None:
    """Validate VeOmni's initialized model contract before the first rollout."""

    if getattr(worker, "_is_actor", True) is False:
        return

    config = getattr(worker, "config", None)
    if actor_training_backend_name(config) != "veomni":
        return

    try:
        from verl_speco.integration.oldlogprob_runtime import (
            _find_layers_and_final_norm,
            oldlogprob_hidden_runtime_enabled,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "SPECO could not import the VeOmni hidden-state validator"
        ) from exc

    drafter_env = getattr(type(worker), "_speco_drafter_config_env", None) or None
    if not oldlogprob_hidden_runtime_enabled(config, drafter_env=drafter_env):
        return

    actor = getattr(worker, "actor", None)
    engine = getattr(actor, "engine", None) if actor is not None else None
    module = getattr(engine, "module", None) if engine is not None else None
    if engine is None or module is None:
        raise RuntimeError(
            "SPECO VeOmni validation requires an initialized actor engine"
        )

    layers, final_norm = _find_layers_and_final_norm(engine)
    if not layers or final_norm is None:
        raise RuntimeError(
            "SPECO could not locate VeOmni transformer layers and final norm; "
            "the installed VeOmni model layout is not supported"
        )
    lm_head_name, lm_head_weight = _select_lm_head_named_tensor(module)
    if lm_head_weight is None:
        raise RuntimeError(
            "SPECO could not locate VeOmni lm_head.weight or tied embed_tokens.weight"
        )

    layout = veomni_parallel_layout(config)
    if getattr(worker, "rank", None) == 0:
        logger.warning(
            "[speco actor backend] strategy=veomni hidden_capture=forward_hook "
            "lm_head_export=veomni_lm_head_only drafter_backend=fsdp2 "
            "layers=%s lm_head=%s sp=%s ep=%s router_replay=%s",
            len(layers),
            lm_head_name,
            layout["ulysses_parallel_size"],
            layout["expert_parallel_size"],
            layout["router_replay_mode"],
        )


def _normalize_lm_head_row_indices(row_indices: Any, *, device: Any = None):
    if row_indices is None:
        return None
    torch = _torch_module()
    if torch.is_tensor(row_indices):
        rows = row_indices.detach().to(dtype=torch.long).reshape(-1)
        return rows.to(device=device) if device is not None else rows
    if isinstance(row_indices, (list, tuple)):
        rows = torch.tensor([int(idx) for idx in row_indices], dtype=torch.long)
        return rows.to(device=device) if device is not None else rows
    return None


def _actor_module_candidates(worker: Any) -> list[Any]:
    actor = getattr(worker, "actor", None)
    engine = getattr(actor, "engine", None) if actor is not None else None
    candidates = []
    for root in (actor, engine, worker):
        if root is None:
            continue
        candidates.append(root)
        for attr in (
            "module",
            "_module",
            "model",
            "_model",
            "actor_module",
            "actor_module_fsdp",
            "fsdp_module",
            "module_fsdp",
            "model_module",
            "transformer",
            "_orig_module",
            "_fsdp_wrapped_module",
            "_fully_sharded_module",
            "_checkpoint_wrapped_module",
            "_wrapped_module",
            "wrapped_module",
            "_forward_module",
        ):
            value = getattr(root, attr, None)
            if value is not None:
                candidates.append(value)

    expanded = []
    for candidate in candidates:
        expanded.append(candidate)
        for attr in (
            "module",
            "_module",
            "model",
            "_model",
            "_orig_module",
            "_fsdp_wrapped_module",
            "_fully_sharded_module",
            "_checkpoint_wrapped_module",
            "_wrapped_module",
            "wrapped_module",
            "_forward_module",
            "lm_head",
        ):
            value = getattr(candidate, attr, None)
            if value is not None:
                expanded.append(value)

    # Preserve order while removing duplicate object identities.
    deduped = []
    seen = set()
    for candidate in expanded:
        ident = id(candidate)
        if ident in seen:
            continue
        seen.add(ident)
        deduped.append(candidate)
    return deduped


def _select_lm_head_named_tensor(module: Any) -> tuple[str | None, Any | None]:
    torch = _torch_module()
    direct_weight = getattr(module, "weight", None)
    if torch.is_tensor(direct_weight):
        direct_weight = cast(Any, direct_weight)
        if direct_weight.dim() == 2:
            return "lm_head.weight", direct_weight

    for attr_name in ("lm_head", "embed_tokens"):
        child = getattr(module, attr_name, None)
        child_weight = getattr(child, "weight", None)
        if torch.is_tensor(child_weight):
            child_weight = cast(Any, child_weight)
            if child_weight.dim() == 2:
                return f"{attr_name}.weight", child_weight

    named_parameters = getattr(module, "named_parameters", None)
    if not callable(named_parameters):
        return None, None

    fallback: tuple[str | None, Any | None] = (None, None)
    try:
        iterator = named_parameters(recurse=True)
    except TypeError:
        iterator = named_parameters()
    except Exception:  # noqa: BLE001
        return None, None

    try:
        for name, tensor in iterator:
            if not torch.is_tensor(tensor) or tensor.dim() != 2:
                continue
            name = str(name)
            if name == "model.embed_tokens.weight" or name.endswith(
                ".embed_tokens.weight"
            ):
                fallback = (name, tensor)
            if name == "lm_head.weight" or name.endswith(".lm_head.weight"):
                return name, tensor
    except Exception:  # noqa: BLE001
        return None, None
    return fallback


def _export_actor_lm_head_rows_direct(worker: Any, row_indices: Any) -> Optional[dict]:
    """Best-effort fast path for sparse target lm_head export.

    This avoids ``engine.get_per_tensor_param()``, which may materialize or
    enumerate the full actor parameter set before slicing.  If the current verl
    worker layout does not expose a full 2D lm_head/embedding tensor directly,
    callers fall back to the original engine path.
    """
    torch = _torch_module()
    row_indices_cpu = _normalize_lm_head_row_indices(row_indices)
    if row_indices_cpu is None or int(row_indices_cpu.numel()) <= 0:
        return None

    last_error: Exception | None = None
    for module in _actor_module_candidates(worker):
        selected_name, selected_weight = _select_lm_head_named_tensor(module)
        if selected_weight is None:
            continue
        try:
            source_vocab_size = int(selected_weight.shape[0])
            if (
                int(row_indices_cpu.max().item()) >= source_vocab_size
                or int(row_indices_cpu.min().item()) < 0
            ):
                continue
            if callable(getattr(selected_weight, "to_local", None)):
                selected_rows = _materialize_veomni_lm_head_rows(
                    selected_weight,
                    row_indices_cpu,
                )
            else:
                rows_on_device = row_indices_cpu.to(
                    device=selected_weight.device, dtype=torch.long
                )
                selected_rows = selected_weight.detach().index_select(0, rows_on_device)
            if getattr(worker, "rank", None) != 0:
                return {"_speco_non_owner_direct_sparse": True}
            weight = selected_rows.to(device="cpu", dtype=torch.bfloat16).contiguous()
            logger.warning(
                "[actor lm_head export] direct_sparse name=%s shape=%s source_vocab=%s selected_rows=%s",
                selected_name,
                tuple(weight.shape),
                source_vocab_size,
                int(row_indices_cpu.numel()),
            )
            return {
                "name": selected_name,
                "weight": weight,
                "row_indices": row_indices_cpu.to(
                    device="cpu", dtype=torch.long
                ).contiguous(),
                "source_vocab_size": source_vocab_size,
                "selected_rows": int(row_indices_cpu.numel()),
                "export_strategy": "direct_sparse",
            }
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue
    if last_error is not None:
        logger.warning(
            "[actor lm_head export] direct_sparse_unavailable reason=%s",
            last_error,
        )
    return None


def _is_veomni_actor_worker(worker: Any) -> bool:
    return actor_training_backend_name(getattr(worker, "config", None)) == "veomni"


def _materialize_veomni_lm_head_rows(selected_weight: Any, row_indices: Any):
    """Collect selected vocab rows without replicating the full DTensor."""

    torch = _torch_module()
    if not callable(getattr(selected_weight, "to_local", None)):
        rows_on_device = row_indices.to(device=selected_weight.device, dtype=torch.long)
        return selected_weight.detach().index_select(0, rows_on_device)

    try:
        import torch.distributed as dist
        from torch.distributed.tensor._utils import (
            compute_local_shape_and_global_offset,
        )
    except (ImportError, AttributeError) as exc:
        raise NotImplementedError(
            "the installed PyTorch DTensor build does not expose shard offsets"
        ) from exc

    placements = tuple(getattr(selected_weight, "placements", ()))
    device_mesh = getattr(selected_weight, "device_mesh", None)
    if device_mesh is None or not placements:
        raise NotImplementedError("missing DTensor placements or device mesh")

    sharded_mesh_dims = []
    for mesh_dim, placement in enumerate(placements):
        placement_name = type(placement).__name__
        if placement_name == "Shard":
            if int(getattr(placement, "dim", -1)) != 0:
                raise NotImplementedError(
                    "lm_head DTensor is sharded on a non-vocab dimension"
                )
            sharded_mesh_dims.append(mesh_dim)
        elif placement_name != "Replicate":
            raise NotImplementedError(
                f"unsupported lm_head DTensor placement {placement_name}"
            )

    local_weight = selected_weight.to_local().detach()
    _local_shape, global_offset = compute_local_shape_and_global_offset(
        tuple(selected_weight.shape), device_mesh, placements
    )
    row_start = int(global_offset[0])
    row_end = row_start + int(local_weight.shape[0])
    global_rows = row_indices.to(device=local_weight.device, dtype=torch.long)
    local_mask = (global_rows >= row_start) & (global_rows < row_end)
    selected_rows = local_weight.new_zeros(
        (int(global_rows.numel()), int(local_weight.shape[1]))
    )
    if bool(local_mask.any().item()):
        output_positions = torch.nonzero(local_mask, as_tuple=False).flatten()
        local_rows = global_rows.index_select(0, output_positions) - row_start
        selected_rows.index_copy_(
            0,
            output_positions,
            local_weight.index_select(0, local_rows),
        )

    for mesh_dim in sharded_mesh_dims:
        if int(device_mesh.size(mesh_dim)) > 1:
            dist.all_reduce(selected_rows, group=device_mesh.get_group(mesh_dim))
    return selected_rows


def _export_veomni_actor_lm_head_weight(
    worker: Any,
    row_indices: Any = None,
    keep_model_on_device: bool = False,
) -> Optional[dict]:
    """Export only VeOmni's lm_head DTensor instead of its full state dict."""

    torch = _torch_module()
    actor = getattr(worker, "actor", None)
    engine = getattr(actor, "engine", None) if actor is not None else None
    module = getattr(engine, "module", None) if engine is not None else None
    if engine is None or module is None:
        raise RuntimeError(
            "SPECO VeOmni lm_head export requires an initialized actor engine"
        )

    offload_model = None
    actor_device_type = None
    materialized_weight = None
    npu_lm_head_export = False
    reclaim_npu_staging = False
    restore_cpu_after_export = bool(getattr(engine, "_is_offload_param", False))
    keep_model_on_device_after_export = False
    if restore_cpu_after_export:
        try:
            from verl.workers.engine.veomni.utils import (
                load_veomni_model_to_gpu,
                offload_veomni_model_to_cpu,
            )

            offload_model = offload_veomni_model_to_cpu
            load_veomni_model_to_gpu(module)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "SPECO failed to activate the VeOmni actor for lm_head-only export"
            ) from exc

    try:
        selected_name, selected_weight = _select_lm_head_named_tensor(module)
        if selected_weight is None:
            raise RuntimeError(
                "SPECO could not find VeOmni lm_head.weight or tied embed_tokens.weight"
            )

        if not torch.is_tensor(selected_weight) or selected_weight.dim() != 2:
            raise RuntimeError("SPECO VeOmni lm_head-only export expected a 2D tensor")

        source_vocab_size = int(selected_weight.shape[0])
        actor_device_type = str(selected_weight.device.type)
        npu_lm_head_export = actor_device_type == "npu"
        normalized_rows = _normalize_lm_head_row_indices(row_indices)
        exported_rows = None
        selected_rows = None
        export_strategy = "veomni_lm_head_full"
        if normalized_rows is not None and int(normalized_rows.numel()) > 0:
            min_row = int(normalized_rows.min().item())
            max_row = int(normalized_rows.max().item())
            if min_row < 0 or max_row >= source_vocab_size:
                raise ValueError(
                    "SPECO VeOmni lm_head row selection is outside the source vocabulary: "
                    f"min={min_row}, max={max_row}, vocab={source_vocab_size}"
                )
            if int(normalized_rows.numel()) < source_vocab_size:
                try:
                    materialized_weight = _materialize_veomni_lm_head_rows(
                        selected_weight,
                        normalized_rows,
                    )
                    if int(materialized_weight.shape[0]) != int(
                        normalized_rows.numel()
                    ):
                        raise RuntimeError(
                            "VeOmni sparse lm_head export returned an unexpected row count"
                        )
                    export_strategy = "veomni_lm_head_sparse"
                except (NotImplementedError, RuntimeError, TypeError) as exc:
                    logger.warning(
                        "VeOmni DTensor row-selective lm_head export is unavailable; "
                        "falling back to full lm_head materialization: %s",
                        exc,
                    )
                exported_rows = normalized_rows.to(
                    device="cpu", dtype=torch.long
                ).contiguous()
                selected_rows = int(normalized_rows.numel())

        if materialized_weight is None:
            full_tensor = getattr(selected_weight, "full_tensor", None)
            materialized_weight = (
                full_tensor() if callable(full_tensor) else selected_weight.detach()
            )
            if exported_rows is not None:
                rows_on_device = normalized_rows.to(
                    device=materialized_weight.device, dtype=torch.long
                )
                materialized_weight = materialized_weight.index_select(
                    0, rows_on_device
                )

        if not torch.is_tensor(materialized_weight) or materialized_weight.dim() != 2:
            raise RuntimeError(
                "SPECO VeOmni lm_head-only export expected a materialized 2D tensor, "
                f"got {type(materialized_weight).__name__}"
            )
        reclaim_npu_staging = bool(
            npu_lm_head_export and export_strategy == "veomni_lm_head_full"
        )

        # The caller enters actor update immediately after this RPC. Keeping the
        # already materialized actor on device avoids a full model offload/load
        # pair when VeOmni parameter offload is enabled.
        keep_model_on_device_after_export = bool(
            keep_model_on_device and restore_cpu_after_export
        )
        # DTensor.full_tensor() is collective, so every rank must execute it.
        # Only rank 0 retains the host payload consumed by the trainer.
        if getattr(worker, "rank", None) != 0:
            return None

        weight = (
            materialized_weight.detach()
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous()
        )
        logger.warning(
            "[actor lm_head export] veomni_lm_head_only name=%s shape=%s "
            "source_vocab=%s selected_rows=%s device=%s reclaim_staging=%s",
            selected_name,
            tuple(weight.shape),
            source_vocab_size,
            selected_rows,
            actor_device_type,
            int(reclaim_npu_staging),
        )
        return {
            "name": selected_name,
            "weight": weight,
            "row_indices": exported_rows,
            "source_vocab_size": source_vocab_size,
            "selected_rows": selected_rows,
            "export_strategy": export_strategy,
            "actor_backend": "veomni",
            "actor_device_type": actor_device_type,
        }
    finally:
        device_module = None
        if reclaim_npu_staging and materialized_weight is not None:
            device_module = getattr(torch, "npu", None)
            if device_module is not None:
                synchronize = getattr(device_module, "synchronize", None)
                if callable(synchronize):
                    synchronize()
        materialized_weight = None
        if (
            restore_cpu_after_export
            and offload_model is not None
            and not keep_model_on_device_after_export
        ):
            offload_model(module)
        if device_module is not None:
            empty_cache = getattr(device_module, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()


def _export_fsdp2_lm_head_full(
    worker: Any, diagnostics: dict | None = None
) -> tuple[bool, dict | None]:
    """Export only an exposed FSDP2 head, without enumerating engine weights.

    Selection must finish before the first collective. Unsupported layouts use
    the engine path; collective/copy failures must propagate on every rank,
    rather than retrying a different collective sequence after partial export.
    """
    diagnostics = diagnostics if diagnostics is not None else {}
    config = getattr(worker, "config", None)
    if actor_training_backend_name(config) != "fsdp2":
        diagnostics["fallback_reason"] = "actor_not_fsdp2"
        return False, None
    # Engine export may merge adapters. A raw parameter is not equivalent then.
    for prefix in ((), ("actor_rollout_ref",)):
        if _get_nested(config, (*prefix, "model", "lora_rank"), 0) or _get_nested(
            config, (*prefix, "model", "lora_adapter_path"), None
        ):
            diagnostics["fallback_reason"] = "lora_export"
            return False, None

    torch = _torch_module()
    from torch.distributed.tensor import DTensor

    selected_name, selected_weight = None, None
    fallback_name, fallback_weight = None, None
    for module in _actor_module_candidates(worker):
        if not isinstance(module, torch.nn.Module):
            continue
        named_parameters = getattr(module, "named_parameters", None)
        if not callable(named_parameters):
            continue
        # Retain aliases so a tied output head is not hidden by embed_tokens.
        for name, tensor in named_parameters(remove_duplicate=False):
            if name == "lm_head.weight" or name.endswith(".lm_head.weight"):
                selected_name, selected_weight = name, tensor
                break
            if name == "model.embed_tokens.weight" or name.endswith(
                ".embed_tokens.weight"
            ):
                fallback_name, fallback_weight = name, tensor
        if selected_weight is not None:
            break
    if selected_weight is None:
        selected_name, selected_weight = fallback_name, fallback_weight
    # A plain parameter may be a local shard under an unsupported wrapper.
    # Do not infer completeness from its 2D shape alone. NPU keeps its old path.
    diagnostics.update(
        head_name=selected_name,
        parameter_type=f"{type(selected_weight).__module__}.{type(selected_weight).__qualname__}",
    )
    if selected_weight is None:
        diagnostics["fallback_reason"] = "head_not_found"
        return False, None
    diagnostics.update(
        shape=list(selected_weight.shape),
        dtype=str(selected_weight.dtype),
        device=str(selected_weight.device),
    )
    if not isinstance(selected_weight, DTensor):
        diagnostics["fallback_reason"] = "head_not_dtensor"
        return False, None
    diagnostics.update(
        mesh=str(selected_weight.device_mesh),
        placements=[str(placement) for placement in selected_weight.placements],
        local_shape=list(selected_weight.to_local().shape),
    )
    if selected_weight.dim() != 2:
        diagnostics["fallback_reason"] = "head_not_2d"
        return False, None
    if selected_weight.device_mesh.device_type == "npu":
        diagnostics["fallback_reason"] = "npu_original_path"
        return False, None

    started = time.perf_counter()
    tensor = selected_weight.detach()
    mesh_device = torch.device(tensor.device_mesh.device_type)
    if tensor.to_local().device.type != mesh_device.type:
        # Parameter offload preserves the mesh; restore only this local shard.
        tensor = tensor.to(device=mesh_device)
    gathered = tensor.full_tensor()
    gather_elapsed = time.perf_counter() - started
    # Every mesh rank must gather, even though only the global leader publishes.
    if getattr(worker, "rank", None) != 0:
        return True, None
    from verl_speco.trainer.gpu_transfer import gpu_transfer_enabled

    training, _ = _gpu_transfer_training_config(worker)
    source_bytes = gathered.numel() * gathered.element_size()
    cast_started = time.perf_counter()
    cast_before_copy = (
        gpu_transfer_enabled(training, "gpu_publish_cast_before_copy")
        and gathered.device.type == "cuda"
    )
    if cast_before_copy:
        gathered = gathered.to(dtype=torch.bfloat16)
    cast_submit_s = time.perf_counter() - cast_started
    copy_started = time.perf_counter()
    # Own the snapshot even for a replicated CPU tensor: actor updates must not
    # mutate an in-flight payload. Keep the original export's BF16 conversion.
    weight = gathered.to(device="cpu", dtype=torch.bfloat16, copy=True).contiguous()
    diagnostics.update(
        fallback_reason="none",
        gather_submit_s=gather_elapsed,
        cast_submit_s=cast_submit_s,
        cast_before_copy=int(cast_before_copy),
        source_bytes=source_bytes,
        payload_bytes=weight.numel() * weight.element_size(),
        host_copy_s=time.perf_counter() - copy_started,
    )
    logger.warning(
        "[actor lm_head export] direct_full name=%s shape=%s gather_submit_s=%.4f host_copy_s=%.4f "
        "cast_before_copy=%s source_bytes=%s payload_bytes=%s",
        selected_name,
        tuple(weight.shape),
        gather_elapsed,
        time.perf_counter() - copy_started,
        cast_before_copy,
        source_bytes,
        weight.numel() * weight.element_size(),
    )
    return True, {
        "name": selected_name,
        "weight": weight,
        "row_indices": None,
        "source_vocab_size": int(weight.shape[0]),
        "selected_rows": None,
        "export_strategy": "direct_full",
    }


_HEAD_EXPORT_FALLBACK_CODES = {
    "none": 0,
    "actor_not_fsdp2": 1,
    "lora_export": 2,
    "head_not_found": 3,
    "head_not_dtensor": 4,
    "head_not_2d": 5,
    "npu_original_path": 6,
    "row_selection_requested": 7,
    "algorithm_not_dspark": 8,
    "veomni_original_path": 9,
}


def target_lm_head_export_metrics(payload: Any) -> dict[str, float | int]:
    """Expose worker export diagnostics as numeric driver metrics.

    Missing metadata means an older worker, not a successful fast path. Gather
    timing measures submission; host copy may also wait for queued device work.
    """
    payload = payload if isinstance(payload, dict) else {}
    diagnostics = payload.get("export_diagnostics", {})
    reason = diagnostics.get("fallback_reason", "unknown")
    metrics: dict[str, float | int] = {
        "drafter/target_lm_head_export_diagnostics_present": int(bool(diagnostics)),
        "drafter/target_lm_head_numpy_transport": int(
            diagnostics.get("numpy_transport", 0)
        ),
        "drafter/target_lm_head_cast_before_copy": int(
            diagnostics.get("cast_before_copy", 0)
        ),
        "drafter/target_lm_head_direct_full_export": int(
            payload.get("export_strategy") == "direct_full"
        ),
        "drafter/target_lm_head_engine_full_export": int(
            payload.get("export_strategy") == "engine_full_param"
        ),
        "drafter/target_lm_head_export_fallback_reason": _HEAD_EXPORT_FALLBACK_CODES.get(
            reason, -1
        ),
    }
    for field in (
        "elapsed_s",
        "gather_submit_s",
        "cast_submit_s",
        "host_copy_s",
        "engine_materialize_s",
    ):
        if field in diagnostics:
            metrics[f"timing_s/drafter_head_export_{field.removesuffix('_s')}"] = float(
                diagnostics[field]
            )
    return metrics


def _finish_head_export(worker: Any, payload: Any, diagnostics: dict, started: float):
    if payload is not None:
        diagnostics.update(
            worker_rank=getattr(worker, "rank", None),
            source_file=os.path.abspath(__file__),
            actor_backend=actor_training_backend_name(getattr(worker, "config", None)),
            elapsed_s=time.perf_counter() - started,
            exported_head_name=payload.get("name"),
        )
        payload["export_diagnostics"] = diagnostics
    return payload


def _worker_bubble_enabled(worker: Any) -> bool:
    strategy = _get_nested(
        getattr(worker, "config", None),
        ("rollout", "drafter", "training", "scheduler", "execution", "strategy"),
        None,
    )
    if strategy is None:
        # verl 0.8 can strip the rollout overlay; TaskRunner preserves it on
        # the wrapped class, as it already does for the runtime adapters.
        raw = getattr(type(worker), "_speco_drafter_config_env", None) or getattr(
            type(worker), "_speco_sglang_drafter_config_env", None
        )
        if raw:
            try:
                strategy = _get_nested(
                    json.loads(raw),
                    ("training", "scheduler", "execution", "strategy"),
                    None,
                )
            except (TypeError, ValueError):
                strategy = None
    return strategy == "rollout_idle_worker"


def _head_only_export_candidate(worker: Any, row_indices: Any = None):
    config = getattr(worker, "config", None)
    if (
        not getattr(worker, "_is_actor", False)
        or getattr(worker, "actor", None) is None
    ):
        return None, None, "not_actor"
    if not _worker_bubble_enabled(worker):
        return None, None, "bubble_overlay_unavailable"
    if actor_training_backend_name(config) != "fsdp2":
        return None, None, "actor_not_fsdp2"
    if row_indices is not None:
        return None, None, "row_restricted_export"
    if _get_nested(config, ("model", "lora_rank"), 0) or _get_nested(
        config, ("model", "lora_adapter_path"), None
    ):
        return None, None, "lora_export"
    for module in _actor_module_candidates(worker):
        name, tensor = _select_lm_head_named_tensor(module)
        if tensor is not None and name is not None and name.endswith("lm_head.weight"):
            return name, tensor, "head_only_ready"
    return None, None, "lm_head_not_found"


def export_actor_lm_head_weight(
    worker: Any,
    row_indices: Any = None,
    keep_model_on_device: bool = False,
    require_head_only: bool = False,
    copy_cpu_snapshot: bool = False,
) -> Optional[dict]:
    """Export actor lm_head or tied embedding rows from an actor-rollout worker."""

    torch = _torch_module()
    export_started = time.perf_counter()
    diagnostics: dict[str, Any] = {}

    if (
        not getattr(worker, "_is_actor", False)
        or getattr(worker, "actor", None) is None
    ):
        return None

    if _is_veomni_actor_worker(worker):
        diagnostics["fallback_reason"] = "veomni_original_path"
        payload = _export_veomni_actor_lm_head_weight(
            worker,
            row_indices=row_indices,
            keep_model_on_device=keep_model_on_device,
        )
        return _finish_head_export(worker, payload, diagnostics, export_started)

    normalized_row_indices = _normalize_lm_head_row_indices(row_indices)
    name, tensor, head_only_reason = _head_only_export_candidate(
        worker, normalized_row_indices
    )
    if tensor is None and not require_head_only and not _worker_bubble_enabled(worker):
        if normalized_row_indices is None:
            supported, payload = _export_fsdp2_lm_head_full(worker, diagnostics)
            if supported:
                return _finish_head_export(worker, payload, diagnostics, export_started)
        else:
            diagnostics["fallback_reason"] = "row_selection_requested"
    else:
        if tensor is not None:
            from verl_speco.integration.phase_timing import phase_span

            trace_labels = {
                "enabled": _worker_bubble_enabled(worker),
                "rank": getattr(worker, "rank", None),
            }
            # FSDP2 exposes each parameter as a DTensor. Export only the projection
            # instead of enumerating/materializing the entire actor checkpoint.
            # All mesh ranks execute full_tensor; only rank zero retains the payload.
            if tensor is not None:
                local = (
                    tensor.to_local()
                    if callable(getattr(tensor, "to_local", None))
                    else tensor
                )
                if callable(getattr(tensor, "full_tensor", None)):
                    if local.device.type == "cpu":
                        from verl.utils.device import get_device_name

                        device = torch.device(get_device_name())
                        with phase_span("lm_head_device_restore", **trace_labels):
                            tensor = tensor.to(device=device)
                    with phase_span("lm_head_gather", **trace_labels):
                        weight = tensor.detach().full_tensor()
                else:
                    weight = tensor.detach()
                if getattr(worker, "rank", None) != 0:
                    return None
                with phase_span("lm_head_cpu_copy", **trace_labels):
                    if copy_cpu_snapshot:
                        weight = weight.to(
                            device="cpu", dtype=torch.bfloat16, copy=True
                        )
                    else:
                        weight = weight.to(device="cpu", dtype=torch.bfloat16)
                with phase_span("lm_head_cpu_contiguous", **trace_labels):
                    weight = weight.contiguous()
                logger.info(
                    "[actor lm_head export] direct_full name=%s shape=%s",
                    name,
                    tuple(weight.shape),
                )
                with phase_span("lm_head_payload_build", **trace_labels):
                    return {
                        "name": name,
                        "weight": weight,
                        "row_indices": None,
                        "source_vocab_size": int(weight.shape[0]),
                        "selected_rows": 0,
                        "export_strategy": "direct_full",
                    }
        if require_head_only:
            raise RuntimeError(
                "Async Bubble export requires the FSDP2 head-only path; refusing full actor reload: "
                + head_only_reason
            )
    # Block drafters that train against the target's own lm_head rows.
    is_dflash = drafter_speculative_algorithm(getattr(worker, "config", None)) in {
        "DFLASH",
        "DFLASH2",
        "DSPARK",
        "DSV4_DSPARK",
        "LILICORR",
    }
    if (
        is_dflash
        and normalized_row_indices is not None
        and int(normalized_row_indices.numel()) > 0
    ):
        direct_payload = _export_actor_lm_head_rows_direct(
            worker, normalized_row_indices
        )
        if isinstance(direct_payload, dict) and direct_payload.get(
            "_speco_non_owner_direct_sparse"
        ):
            return None
        if direct_payload is not None:
            return _finish_head_export(
                worker, direct_payload, diagnostics, export_started
            )

    engine_started = time.perf_counter()
    per_tensor_param, _ = worker.actor.engine.get_per_tensor_param(
        layered_summon=getattr(worker, "layered_summon", False),
        base_sync_done=True,
    )
    selected_name = None
    selected_weight = None
    fallback_name = None
    fallback_weight = None

    for name, tensor in per_tensor_param:
        if not torch.is_tensor(tensor):
            continue
        name = str(name)
        if name == "model.embed_tokens.weight" or name.endswith(".embed_tokens.weight"):
            fallback_name = name
            fallback_weight = tensor
        if name == "lm_head.weight" or name.endswith(".lm_head.weight"):
            selected_name = name
            selected_weight = tensor
            break

    if selected_weight is None:
        selected_name = fallback_name
        selected_weight = fallback_weight

    diagnostics["engine_materialize_s"] = time.perf_counter() - engine_started

    if getattr(worker, "rank", None) != 0:
        return None
    if selected_weight is None:
        logger.warning(
            "Unable to find actor lm_head.weight or tied model.embed_tokens.weight for SPECO sync"
        )
        return None

    selected_rows = None
    source_vocab_size = int(selected_weight.shape[0])
    exported_row_indices = None
    row_indices = normalized_row_indices
    if row_indices is not None:
        row_indices = row_indices.to(device=selected_weight.device, dtype=torch.long)
        if row_indices.numel() > 0 and row_indices.numel() < source_vocab_size:
            selected_weight = selected_weight.index_select(0, row_indices)
            exported_row_indices = (
                row_indices.detach().to(device="cpu", dtype=torch.long).contiguous()
            )
            selected_rows = int(row_indices.numel())
        elif row_indices.numel() == 0:
            logger.warning(
                "Received empty lm_head row_indices for SPECO sync; falling back to full lm_head export"
            )

    copy_started = time.perf_counter()
    weight = (
        selected_weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    )
    diagnostics["host_copy_s"] = time.perf_counter() - copy_started
    logger.warning(
        "[actor lm_head export] name=%s shape=%s dtype=%s source_vocab=%s selected_rows=%s",
        selected_name,
        tuple(weight.shape),
        weight.dtype,
        source_vocab_size,
        selected_rows,
    )
    return _finish_head_export(
        worker,
        {
            "name": selected_name,
            "weight": weight,
            "row_indices": exported_row_indices,
            "source_vocab_size": source_vocab_size,
            "selected_rows": selected_rows,
            "export_strategy": "engine_full_param",
        },
        diagnostics,
        export_started,
    )


def export_actor_embedding_weight(
    worker: Any, row_indices: Any = None
) -> Optional[dict]:
    """Export the actor's input embedding weight (``embed_tokens.weight``)."""
    from verl_speco.trainer.target_embedding_sync import (
        _normalize_row_indices,
        _slice_rows_for_export,
        actor_uses_lora,
        extract_actor_embedding_snapshot,
        extract_embedding_from_named_tensors,
        is_fsdp1_module,
        resolve_embedding_parameter,
    )

    if (
        not getattr(worker, "_is_actor", False)
        or getattr(worker, "actor", None) is None
    ):
        return None
    torch = _torch_module()
    config = getattr(worker, "config", None)
    actor_backend = actor_training_backend_name(config)
    rank = getattr(worker, "rank", None)
    engine = getattr(worker.actor, "engine", None)
    if actor_uses_lora(config):
        raise ValueError(
            "sync_target_embeddings is incompatible with LoRA actors "
            "(lora_rank / lora_adapter_path): base actor embeddings are frozen "
            "and LoRA adapter-only export does not contain embed_tokens.weight"
        )
    norm_rows = _normalize_row_indices(row_indices)

    def _payload(snap: Optional[dict], strategy: str) -> Optional[dict]:
        if snap is None:
            return None
        return {**snap, "export_strategy": strategy}

    if _is_veomni_actor_worker(worker):
        module = getattr(engine, "module", None) if engine is not None else None
        if engine is None or module is None:
            raise RuntimeError("VeOmni embedding export requires an initialized engine")
        restore_cpu = bool(getattr(engine, "_is_offload_param", False))
        offload_model = None
        if restore_cpu:
            from verl.workers.engine.veomni.utils import (
                load_veomni_model_to_gpu,
                offload_veomni_model_to_cpu,
            )

            offload_model = offload_veomni_model_to_cpu
            load_veomni_model_to_gpu(module)
        try:
            snap = extract_actor_embedding_snapshot(
                module, rank=rank, row_indices=norm_rows
            )
        finally:
            if restore_cpu and offload_model is not None:
                offload_model(module)
        return _payload(snap, "veomni_direct")

    get_per_tensor_param = getattr(engine, "get_per_tensor_param", None)
    use_engine = bool(actor_backend == "megatron")
    if use_engine and not callable(get_per_tensor_param):
        raise NotImplementedError(
            "Megatron target embedding sync requires "
            "actor.engine.get_per_tensor_param()"
        )

    if not use_engine:
        direct_fallback_cand: Any = None
        for cand in _actor_module_candidates(worker):
            if not isinstance(cand, torch.nn.Module):
                continue
            if is_fsdp1_module(cand):
                first_param = next(cand.parameters(), None)
                explicit_offload = bool(
                    getattr(worker, "_is_offload_param", False)
                    or getattr(engine, "_is_offload_param", False)
                )
                has_accel = False
                try:
                    from verl.utils.device import get_device_name

                    has_accel = str(get_device_name()).lower() != "cpu"
                except Exception:  # noqa: BLE001
                    has_accel = False
                restore_fsdp1_cpu = bool(
                    first_param is not None
                    and first_param.device.type == "cpu"
                    and (explicit_offload or has_accel)
                )
                offload_fsdp1 = None
                if restore_fsdp1_cpu:
                    try:
                        from verl.utils.fsdp_utils import (
                            load_fsdp_model_to_gpu,
                            offload_fsdp_model_to_cpu,
                        )
                    except ImportError:
                        load_fsdp_model_to_gpu = None
                        offload_fsdp_model_to_cpu = None
                    if callable(load_fsdp_model_to_gpu) and callable(
                        offload_fsdp_model_to_cpu
                    ):
                        load_fsdp_model_to_gpu(cand)
                        offload_fsdp1 = offload_fsdp_model_to_cpu
                    elif callable(get_per_tensor_param):
                        # Fall back to actor.engine.get_per_tensor_param() when
                        # FSDP1 GPU load helpers are unavailable.
                        continue
                try:
                    snap = extract_actor_embedding_snapshot(
                        cand, rank=rank, row_indices=norm_rows
                    )
                finally:
                    if restore_fsdp1_cpu and offload_fsdp1 is not None:
                        offload_fsdp1(cand)
                return _payload(snap, "direct_fsdp1")
            try:
                _, param = resolve_embedding_parameter(cand)
            except ValueError as exc:
                if "Ambiguous" in str(exc):
                    raise
                continue
            is_dtensor = callable(getattr(param, "full_tensor", None))
            if is_dtensor:
                snap = extract_actor_embedding_snapshot(
                    cand, rank=rank, row_indices=norm_rows
                )
                return _payload(snap, "direct_dtensor")
            if actor_backend in {"fsdp", "fsdp2"}:
                # Never short-circuit on an unwrapped local shard while an
                # FSDP1 wrapper, DTensor module, or engine exporter may appear
                # later (e.g. actor_module before actor_module_fsdp).
                if direct_fallback_cand is None and not callable(get_per_tensor_param):
                    direct_fallback_cand = cand
                continue
            snap = extract_actor_embedding_snapshot(
                cand, rank=rank, row_indices=norm_rows
            )
            return _payload(snap, "direct_module")
        if direct_fallback_cand is not None:
            if (
                actor_backend in {"fsdp", "fsdp2"}
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            ):
                raise RuntimeError(
                    "Refusing to export unwrapped local shard for "
                    f"actor_backend={actor_backend!r} without FSDP1 wrapper, "
                    "DTensor, or actor.engine.get_per_tensor_param()"
                )
            snap = extract_actor_embedding_snapshot(
                direct_fallback_cand, rank=rank, row_indices=norm_rows
            )
            return _payload(snap, "direct_module")

    if callable(get_per_tensor_param):
        per_tensor_param, _ = get_per_tensor_param(
            layered_summon=getattr(worker, "layered_summon", False),
            base_sync_done=True,
        )
        if rank not in (None, 0):
            # Drain collective parameter generator on non-zero ranks (e.g.
            # Megatron PP stages that do not own embed_tokens.weight) so every
            # rank executes matching collectives without failing lookup.
            for _ in per_tensor_param:
                pass
            return None
        name, selected = extract_embedding_from_named_tensors(per_tensor_param)
        sliced, exported_rows, source_vocab = _slice_rows_for_export(
            selected, norm_rows
        )
        weight = sliced.detach().to(device="cpu", copy=True).contiguous()
        return _payload(
            {
                "name": name,
                "weight": weight,
                "row_indices": exported_rows,
                "source_vocab_size": source_vocab,
                "selected_rows": (
                    int(exported_rows.numel()) if exported_rows is not None else 0
                ),
            },
            "engine_full_param",
        )

    raise ValueError(
        "Unable to locate actor input embedding weight (embed_tokens.weight)"
    )


class DraftWeightPublishMixin:
    """Mixin for external actor-rollout workers that publish SPECO draft weights."""

    @register(
        dispatch_mode=getattr(
            Dispatch, "DIRECT_ROLLOUT_METHOD", getattr(Dispatch, "ONE_TO_ALL", None)
        )
    )
    def speco_resource_identity(self):
        from verl_speco.integration.resource_identity import resource_identity

        return resource_identity(self.rank)

    config: Any
    rollout: Any

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None))
    def compute_joint_old_log_prob(self, requests, **options):
        """Experimental single-rank joint trajectory/branch scoring RPC.

        Explicit invocation only: normal compute_log_prob and training are not
        intercepted until rollout proposal metadata and distributed routing are
        available. This RPC returns response-ordered logprobs and branch scores
        from the same forward, not an additional forward after old-logprob.
        """
        from verl_speco.joint_actor import score_actor_joint

        return score_actor_joint(self, requests, **options)

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None))
    def init_model(self, *args, **kwargs):
        install_rollout_runtime_for_worker(self)
        install_oldlogprob_hidden_runtime_for_worker(self)
        # VERL 0.10 materializes ``RolloutConfig`` here. Its dataclass does not
        # accept SPECO's nested ``drafter`` extension, which is restored as soon
        # as the upstream initialization finishes.
        with _without_speco_drafter_rollout_config(self):
            result = super().init_model(*args, **kwargs)
        validate_oldlogprob_hidden_runtime_for_worker(self)
        from verl_speco.utils.env import env_flag

        if env_flag("SPECO_ACTOR_PRESYNC_CACHE_TRIM"):
            from verl_speco.integration.actor_presync_cache import (
                install_actor_presync_cache_trim,
            )

            install_actor_presync_cache_trim(self)
        from verl_speco.integration.phase_timing import (
            install_engine_phase_timing,
            install_ref_worker_phase_timing,
            phase_timing_enabled,
        )

        sync_cuda_diagnostics = False
        if phase_timing_enabled():
            import torch

            sync_cuda_diagnostics = torch.cuda.is_available()
        if _worker_bubble_enabled(self) or sync_cuda_diagnostics:
            # Helpers remain no-ops unless VERL_SPECO_PHASE_TIMING is enabled.
            install_ref_worker_phase_timing(self)
            for role in ("actor", "ref"):
                engine = getattr(getattr(self, role, None), "engine", None)
                if engine is not None:
                    install_engine_phase_timing(
                        engine, role=role, rank=getattr(self, "rank", None)
                    )
        return result

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None))
    def get_actor_lm_head_weight(
        self,
        row_indices: Any = None,
        keep_model_on_device: bool = False,
    ):
        from verl_speco.integration.phase_timing import phase_span

        bubble = _worker_bubble_enabled(self)
        with phase_span(
            "lm_head_export", enabled=bubble, rank=getattr(self, "rank", None)
        ):
            payload = export_actor_lm_head_weight(
                self, row_indices=row_indices, keep_model_on_device=keep_model_on_device
            )
        if bubble:
            return payload
        from verl_speco.trainer.gpu_transfer import gpu_transfer_enabled

        training, config_source = _gpu_transfer_training_config(self)
        enabled = gpu_transfer_enabled(training, "gpu_head_numpy_transport")
        if payload is not None and payload.get("row_indices") is None:
            torch = _torch_module()
            reason = "disabled" if training is not None else config_source
            # Only CUDA FSDP2 full-head export; NPU/LoRA/sparse retain their path.
            if (
                enabled
                and payload.get("export_strategy") == "direct_full"
                and torch.cuda.is_available()
            ):
                from verl_speco.integration.tensor_wire import (
                    encode_cpu_tensors,
                    tensor_payload_bytes,
                )

                started = time.perf_counter()
                wire = encode_cpu_tensors({"weight": payload["weight"]})
                reason = "unsupported_tensor_layout"
                if wire is not None:
                    size = tensor_payload_bytes({"weight": payload["weight"]})
                    payload = {**payload, "weight": None, "head_wire": wire}
                    payload["export_diagnostics"]["numpy_transport"] = 1
                    reason = "none"
                    logger.warning(
                        "[drafter head wire] action=encode bytes=%s elapsed_s=%.4f",
                        size,
                        time.perf_counter() - started,
                    )
            elif enabled:
                reason = "unsupported_export_or_device"
            payload.setdefault("export_diagnostics", {})["numpy_transport_reason"] = (
                reason
            )
            logger.warning(
                "[drafter head wire] action=select config_source=%s enabled=%s encoding=%s fallback_reason=%s",
                config_source,
                enabled,
                "numpy_bytes_v1" if "head_wire" in payload else "torch",
                reason,
            )
        return payload

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None))
    def get_actor_embedding_weight(self, row_indices: Any = None):
        return export_actor_embedding_weight(self, row_indices=row_indices)

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None), blocking=False)
    def get_actor_embedding_weight_async(self, row_indices: Any = None):
        # Export remains serialized on the actor worker; caller must fence
        # completion before mutating actor weights during PPO update.
        return export_actor_embedding_weight(self, row_indices=row_indices)

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None))
    def get_actor_lm_head_export_capability(self):
        name, tensor, reason = _head_only_export_candidate(self)
        return {
            "rank": getattr(self, "rank", None),
            "supported": tensor is not None,
            "participating": bool(getattr(self, "_is_actor", False)),
            "reason": reason,
            "name": name,
            "reference_transport": True,
        }

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None), blocking=False)
    def get_actor_lm_head_weight_async(
        self,
        row_indices: Any = None,
        keep_model_on_device: bool = False,
        reference_transport: bool = False,
        target_version: int | None = None,
    ):
        # Export itself remains serialized on the actor. The caller must fence
        # completion before mutating actor weights; only the RPC return is async.
        from verl_speco.integration.phase_timing import phase_span

        with phase_span(
            "lm_head_export",
            enabled=_worker_bubble_enabled(self),
            rank=getattr(self, "rank", None),
        ):
            if reference_transport:
                if target_version is None or not _worker_bubble_enabled(self):
                    raise RuntimeError(
                        "Target head reference export requires a Bubble version"
                    )
                payload = export_actor_lm_head_weight(
                    self,
                    row_indices=row_indices,
                    keep_model_on_device=keep_model_on_device,
                    require_head_only=True,
                    copy_cpu_snapshot=True,
                )
                return (
                    pack_target_head_reference(payload, target_version)
                    if payload is not None
                    else None
                )
            return export_actor_lm_head_weight(
                self,
                row_indices=row_indices,
                keep_model_on_device=keep_model_on_device,
                require_head_only=True,
            )

    @staticmethod
    def _materialize_draft_weights_payload(weights):
        return materialize_draft_weights_payload(weights)

    async def _update_draft_weights_from_payload(
        self,
        weights: dict,
        *,
        global_steps: int | None,
        publish_async: bool,
    ) -> dict[str, Any]:
        self._attach_update_draft_weights_to_rollout()
        materialize_ts = time.perf_counter()
        materialized_weights, used_ref = materialize_draft_weights_payload(weights)
        if used_ref:
            logger.warning(
                "[speco publish materialize] async=%s global_steps=%s "
                "elapsed_sec=%.3f num_weights=%s",
                publish_async,
                global_steps,
                time.perf_counter() - materialize_ts,
                len(materialized_weights) if materialized_weights else 0,
            )
        try:
            await self.rollout.update_draft_weights(
                materialized_weights, global_steps=global_steps
            )
        finally:
            if used_ref:
                reclaim = release_draft_weights_payload(materialized_weights)
                logger.warning(
                    "[speco publish reclaim] role=consumer async=%s "
                    "global_steps=%s num_weights=%s payload_cleared=%s "
                    "allocator=%s action=%s heap_trimmed=%s elapsed_sec=%.3f "
                    "memory_before=(%s) memory_after=(%s)",
                    publish_async,
                    global_steps,
                    reclaim["num_weights"],
                    reclaim["payload_cleared"],
                    reclaim.get("allocator"),
                    reclaim.get("reclaim_action"),
                    reclaim.get("heap_trimmed"),
                    float(reclaim.get("elapsed_sec", 0.0) or 0.0),
                    reclaim.get("memory_before"),
                    reclaim.get("memory_after"),
                )
        return {
            "published": True,
            "staged": False,
            "published_version": global_steps,
            "worker_rank": getattr(self, "rank", None),
        }

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None))
    async def update_draft_weights(
        self, weights: dict, global_steps: int | None = None
    ):
        if not drafter_rollout_enabled(self.config):
            return

        return await self._update_draft_weights_from_payload(
            weights, global_steps=global_steps, publish_async=False
        )

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None), blocking=False)
    async def update_draft_weights_async(
        self, weights: dict, global_steps: int | None = None
    ):
        if not drafter_rollout_enabled(self.config):
            return

        return await self._update_draft_weights_from_payload(
            weights, global_steps=global_steps, publish_async=True
        )

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None), blocking=False)
    async def stage_draft_weights_async(
        self, weights: dict, global_steps: int | None = None
    ):
        if not drafter_rollout_enabled(self.config):
            return {"staged": False, "reason": "drafter_disabled"}
        previous_weights = getattr(self, "_speco_staged_draft_weights", None)
        previous_used_ref = bool(
            getattr(self, "_speco_staged_draft_weights_used_ref", False)
        )
        if previous_weights is not None and previous_used_ref:
            release_draft_weights_payload(previous_weights)
        weights, used_ref = materialize_draft_weights_payload(weights)
        # Two-phase Bubble publication: materialize the immutable snapshot in
        # actor-rollout workers, but do not mutate the live inference engine.
        # The trainer commits this staged payload only at a generation boundary.
        setattr(self, "_speco_staged_draft_weights", weights)
        self._speco_staged_draft_version = global_steps
        self._speco_staged_draft_weights_used_ref = used_ref
        return {
            "published": False,
            "staged": True,
            "staged_version": global_steps,
            "worker_rank": getattr(self, "rank", None),
        }

    @register(dispatch_mode=getattr(Dispatch, "ONE_TO_ALL", None), blocking=False)
    async def commit_staged_draft_weights(self, global_steps: int | None = None):
        if not drafter_rollout_enabled(self.config):
            return {"published": False, "reason": "drafter_disabled"}
        weights = getattr(self, "_speco_staged_draft_weights", None)
        staged_version = getattr(self, "_speco_staged_draft_version", None)
        used_ref = bool(getattr(self, "_speco_staged_draft_weights_used_ref", False))
        if weights is None:
            return {
                "published": False,
                "reason": "no_staged_weights",
                "worker_rank": getattr(self, "rank", None),
            }
        if global_steps is not None and staged_version != global_steps:
            return {
                "published": False,
                "reason": "staged_version_mismatch",
                "staged_version": staged_version,
                "requested_version": global_steps,
                "worker_rank": getattr(self, "rank", None),
            }

        self._attach_update_draft_weights_to_rollout()
        try:
            await self.rollout.update_draft_weights(
                weights,
                global_steps=staged_version,
            )
        finally:
            setattr(self, "_speco_staged_draft_weights", None)
            self._speco_staged_draft_version = None
            self._speco_staged_draft_weights_used_ref = False
            if used_ref:
                release_draft_weights_payload(weights)
        return {
            "published": True,
            "staged": True,
            "published_version": staged_version,
            "worker_rank": getattr(self, "rank", None),
        }

    def _attach_update_draft_weights_to_rollout(self):
        backend = rollout_backend_name(getattr(self, "config", None))
        rollout = getattr(self, "rollout", None)
        if backend == "vllm":
            from verl_speco.integration.native_draft_update import (
                attach_draft_weight_updater,
            )

            attach_draft_weight_updater(getattr(self, "config", None), rollout)
            return

        from verl_speco.integration.sglang_runtime import (
            attach_update_draft_weights_to_rollout,
        )

        attach_update_draft_weights_to_rollout(rollout)
