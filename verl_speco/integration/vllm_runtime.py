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
"""Runtime bridge from SPECO drafter config to upstream verl vLLM rollout.

The upstream verl 0.8/0.9 rollout configs do not know about
``rollout.drafter``.  SPECO therefore injects only the vLLM-native launch
arguments under ``rollout.engine_kwargs.vllm`` before upstream validation, and
keeps draft-only weight publishing as a runtime method on the rollout adapter.
"""

from __future__ import annotations

import atexit
import gc
import hashlib
import inspect
import json
import logging

from verl_speco.integration.specopd_protocol import (
    PROPOSAL_KEY,
    TRACE_KEY as SPECOPD_TRACE_KEY,
)
from verl_speco.specopd_config import spec_opd_enabled
import os
import sys
import threading
import time
import types
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Iterable, cast

from verl_speco.integration import ascend_dspine_update as dspine_update
from verl_speco.integration.verl_npu_vllm_compat import (
    install_verl_npu_vllm_import_compat,
)
from verl_speco.integration.rollout_idle_events import (
    SPECO_ROLLOUT_IDLE_EVENT_BUS_ENV,
    acquire_rollout_resource_lease,
    emit_rollout_idle_event,
    release_rollout_resource_lease,
)
from verl_speco.integration.drafter_config_env import (
    SPECO_DRAFTER_CONFIG_ENV,
    SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY,
    clear_drafter_config_env,
    get_drafter_config_env,
    set_drafter_config_env,
)
from verl_speco.trainer.checkpoint import trim_process_host_memory

from verl_speco.integration.verify_trace import TRACE_KEY

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))
_ACCEPTANCE_HOOK_STATUS: tuple[bool, bool, bool] | None = None

SPECO_VLLM_DRAFT_UPDATE_USE_SHM_ENV = "VERL_SPECO_VLLM_DRAFT_UPDATE_USE_SHM"
SPECO_VLLM_WEIGHT_SYNC_WORKER_EXTENSION_CLS = (
    "verl_speco.integration.vllm_runtime.SpecoVLLMWeightSyncCompatExtension"
)
SPECO_VLLM_WORKER_EXTENSION_CLS = (
    "verl_speco.integration.vllm_runtime.SpecoVLLMColocateWorkerExtension"
)
SPECO_VLLM_SPEC_DECODE_LOG_INTERVAL_ENV = (
    "VERL_SPECO_VLLM_SPEC_DECODE_LOG_INTERVAL_SECONDS"
)
SPECO_VLLM_SPEC_DECODE_PROBE_ENV = "VERL_SPECO_VLLM_SPEC_DECODE_PROBE"
SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX = "_speco_vllm_spec_decode"
_DSPINE_ROLLOUT_CONFIG_KEY = "_speco_dspine_runtime_config"
SPECO_VLLM_DRAFT_DIAG_ENV = "VERL_SPECO_VLLM_DRAFT_DIAG"
SPECO_VLLM_NPU_STAGING_ENV = "VERL_SPECO_VLLM_NPU_STAGING"
SPECO_VLLM_NPU_STAGING_COPY_CHUNK_BYTES = 64 << 20
SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX = "_speco_vllm_request"
SPECO_VLLM_REQUEST_STATS_TRACE_HEADER = "x-speco-vllm-request-accept-stats"
_SPECO_VLLM_REQUEST_OUTPUT_STATS_BY_ID: dict[
    str, tuple[dict[str, dict[str, Any]], list[str]]
] = {}

_VLLM_REPLICA_PATCHED = False
_VLLM_DFLASH_CONFIG_ALIASES_PATCHED = False
_VLLM_DSPARK_RUNTIME_PATCHED = False
_VLLM_DSPARK_REGISTRY_ALIAS_PATCHED = False
_NPU_TARGET_STAGING_STATE = threading.local()

_DSPARK_VLLM_ARCHITECTURES = {
    "DSparkDraftModel",
    "Qwen3DSparkModel",
    "DeepSeekDSparkModel",
}
_TRANSFORMERS_ATTENTION_LAYER_TYPES_FALLBACK = (
    "attention",
    "full_attention",
    "sliding_attention",
    "chunked_attention",
    "linear_attention",
)


def _speco_is_npu_vllm_worker(worker: Any) -> bool:
    try:
        from vllm.platforms import current_platform

        return str(getattr(current_platform, "device_type", "")).lower() == "npu"
    except Exception:  # noqa: BLE001
        device = getattr(worker, "device", None)
        return str(getattr(device, "type", "")).lower() == "npu"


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


def _invoke_bucket_received_callback(
    callback: Any, weights: list[tuple[str, Any]], is_last: bool
) -> Any:
    """Call the release-specific VERL bucket callback without TypeError retry.

    release/v0.8.0 passes a one-argument callback; release/v0.9.0 adds the
    ``is_last`` argument.  Inspecting the signature avoids accidentally
    executing a callback twice when its own body raises ``TypeError``.
    """

    try:
        parameters = tuple(inspect.signature(callback).parameters.values())
    except (TypeError, ValueError):
        parameters = ()
    accepts_two = (
        not parameters
        or any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in parameters
        )
        or sum(
            parameter.kind
            in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }
            for parameter in parameters
        )
        >= 2
    )
    if accepts_two:
        return callback(weights, is_last)
    return callback(weights)


def _plain_container(value: Any):
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
    except Exception:  # noqa: BLE001
        pass

    if isinstance(value, dict):
        return {key: _plain_container(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_container(item) for item in value]
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return {
            key: _plain_container(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    return value


def _open_dict_if_needed(config: Any):
    try:
        from omegaconf import OmegaConf, open_dict

        if OmegaConf.is_config(config):
            return open_dict(config)
    except Exception:  # noqa: BLE001
        pass
    return nullcontext()


def _rollout_config_without_drafter(config: Any) -> Any:
    """Copy a rollout config after removing SPECO-only upstream-incompatible keys."""
    plain_config = _plain_container(config)
    if not isinstance(plain_config, dict):
        return config
    engine_kwargs = plain_config.get("engine_kwargs") or {}
    if (
        "drafter" not in plain_config
        and _DSPINE_ROLLOUT_CONFIG_KEY not in engine_kwargs
    ):
        return config
    engine_kwargs.pop(_DSPINE_ROLLOUT_CONFIG_KEY, None)
    plain_config.pop("drafter", None)
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(config):
            return OmegaConf.create(plain_config)
    except Exception:  # noqa: BLE001
        pass
    return plain_config


def _set_child(container: Any, key: str, value: Any) -> None:
    with _open_dict_if_needed(container):
        if hasattr(container, "__setitem__"):
            container[key] = value
        else:
            setattr(container, key, value)


def _has_config_field(config: Any, key: str) -> bool:
    if config is None:
        return False
    if hasattr(config, "get"):
        try:
            return key in config
        except TypeError:
            return config.get(key, None) is not None
    return hasattr(config, key)


def _ensure_child_mapping(container: Any, key: str) -> Any:
    child = _get_nested(container, (key,), None)
    if child is None:
        child = {}
        _set_child(container, key, child)
    return child


def _ensure_nested_mapping(config: Any, path: tuple[str, ...]) -> Any:
    current = config
    for key in path:
        current = _ensure_child_mapping(current, key)
    return current


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            continue
        return value
    return None


def _positive_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _bool_or_none(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "on", "yes", "y"}:
            return True
        if normalized in {"0", "false", "off", "no", "n", ""}:
            return False
    return bool(value)


def _describe_vllm_draft_logits(draft_logits: Any, *, missing: bool = False) -> str:
    if missing:
        return "missing"
    if draft_logits is None:
        return "None(greedy)"
    shape = getattr(draft_logits, "shape", None)
    if shape is not None:
        try:
            return f"tensor{tuple(shape)}"
        except TypeError:
            return f"shape={shape}"
    return type(draft_logits).__name__


def _resolve_torch_rebuild_func(func: Any):
    if callable(func):
        return func
    if isinstance(func, str):
        from torch.multiprocessing import reductions

        name = func.rsplit(".", 1)[-1]
        if name == "rebuild_npu_tensor":
            from torch_npu.multiprocessing import reductions as npu_reductions

            resolved = getattr(npu_reductions, name, None)
        else:
            resolved = getattr(reductions, name, None)
        if callable(resolved):
            return resolved
    raise TypeError(f"Unsupported IPC rebuild function: {func!r}")


def _speco_rebuild_ipc_compat(handle: tuple[Any, tuple], device_id: int | None = None):
    from torch.multiprocessing import reductions

    func, args = handle
    rebuild = _resolve_torch_rebuild_func(func)
    list_args = list(args)
    is_npu_rebuild = (
        getattr(rebuild, "__name__", None) == "rebuild_npu_tensor"
        and getattr(rebuild, "__module__", None)
        == "torch_npu.multiprocessing.reductions"
    )
    if device_id is not None and (
        rebuild is reductions.rebuild_cuda_tensor or is_npu_rebuild
    ):
        if len(list_args) <= 6:
            raise ValueError(
                f"{'NPU' if is_npu_rebuild else 'CUDA'} IPC rebuild args do not include a device id slot: len={len(list_args)}"
            )
        list_args[6] = device_id
    return rebuild(*list_args)


setattr(_speco_rebuild_ipc_compat, "_speco_compat", True)


def patch_verl_bucketed_weight_transfer_rebuild_ipc(
    bucketed_weight_transfer: Any = None,
) -> bool:
    """Patch verl's bucketed IPC rebuild helper for serialized rebuild names.

    Some environments deserialize the first element of a torch IPC handle as a
    rebuild function name string instead of the callable object. SPECO installs
    this runtime compatibility patch without modifying the vendored verl tree.
    """

    if bucketed_weight_transfer is None:
        try:
            from verl.workers.rollout.vllm_rollout import (
                bucketed_weight_transfer as bucketed_weight_transfer_module,
            )
        except Exception:  # noqa: BLE001
            return False
        bucketed_weight_transfer = bucketed_weight_transfer_module

    current = getattr(bucketed_weight_transfer, "rebuild_ipc", None)
    if getattr(current, "_speco_compat", False):
        return False
    bucketed_weight_transfer.rebuild_ipc = _speco_rebuild_ipc_compat
    return True


def _speco_persistent_weight_shm_name(zmq_handle: str, bucket_size: int) -> str:
    """Return a job/rank/bucket-scoped shared-memory name.

    ``zmq_handle`` contains the Ray job id, replica id, and local rank in verl.
    Including the bucket size keeps target and draft transfers isolated when
    they use different bucket sizes.
    """

    identity = f"{zmq_handle}\0{int(bucket_size)}".encode("utf-8")
    digest = hashlib.sha256(identity).hexdigest()[:24]
    return f"verl_weights_speco_{digest}"


def patch_verl_bucketed_weight_transfer_shm_reuse(
    bucketed_weight_transfer: Any = None,
) -> bool:
    """Reuse one stable SHM mapping per verl weight-transfer channel.

    NPU cannot use torch device IPC, so verl falls back to POSIX shared memory.
    Upstream creates a new UUID-named bucket for every actor update. If an NPU
    runtime keeps the old mmap/pinned registration alive after ``close()``, the
    node can retain one full bucket per rank and update. Keeping the mapping
    open and reusing it bounds host memory to one bucket per channel.

    CUDA/device IPC is delegated to the untouched upstream implementation.
    """

    if bucketed_weight_transfer is None:
        try:
            from verl.workers.rollout.vllm_rollout import (
                bucketed_weight_transfer as bucketed_weight_transfer_module,
            )
        except Exception:  # noqa: BLE001
            return False
        bucketed_weight_transfer = bucketed_weight_transfer_module

    sender_cls = getattr(bucketed_weight_transfer, "BucketedWeightSender", None)
    receiver_cls = getattr(bucketed_weight_transfer, "BucketedWeightReceiver", None)
    if sender_cls is None or receiver_cls is None:
        return False

    sender_init = getattr(sender_cls, "_init_buffer", None)
    receiver_init = getattr(receiver_cls, "_init_buffer", None)
    sender_cleanup = getattr(sender_cls, "_cleanup", None)
    receiver_cleanup = getattr(receiver_cls, "_cleanup", None)
    methods = (sender_init, receiver_init, sender_cleanup, receiver_cleanup)
    if not all(callable(method) for method in methods):
        return False
    if all(getattr(method, "_speco_shm_reuse", False) for method in methods):
        return False

    cache = getattr(
        bucketed_weight_transfer, "_speco_persistent_weight_shm_cache", None
    )
    if cache is None:
        cache = {}
        bucketed_weight_transfer._speco_persistent_weight_shm_cache = cache
    owner_names = getattr(
        bucketed_weight_transfer, "_speco_persistent_weight_shm_owner_names", None
    )
    if owner_names is None:
        owner_names = set()
        bucketed_weight_transfer._speco_persistent_weight_shm_owner_names = owner_names
    reuse_logged = getattr(
        bucketed_weight_transfer, "_speco_persistent_weight_shm_reuse_logged", None
    )
    if reuse_logged is None:
        reuse_logged = set()
        bucketed_weight_transfer._speco_persistent_weight_shm_reuse_logged = (
            reuse_logged
        )
    cache_lock = getattr(
        bucketed_weight_transfer, "_speco_persistent_weight_shm_lock", None
    )
    if cache_lock is None:
        cache_lock = threading.Lock()
        bucketed_weight_transfer._speco_persistent_weight_shm_lock = cache_lock

    if not getattr(
        bucketed_weight_transfer,
        "_speco_persistent_weight_shm_cleanup_registered",
        False,
    ):

        def _cleanup_persistent_weight_shm() -> None:
            with cache_lock:
                entries = list(cache.items())
                cache.clear()
                owned = set(owner_names)
                owner_names.clear()

            # Drop torch.frombuffer views before closing their mmap objects.
            shm_entries = [(name, entry[1]) for name, entry in entries]
            entries.clear()
            gc.collect()
            for name, shm in shm_entries:
                try:
                    shm.close()
                except (BufferError, OSError) as exc:
                    logger.warning(
                        "[speco weight shm] close failed name=%s: %s", name, exc
                    )
                if name in owned:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        logger.warning(
                            "[speco weight shm] unlink failed name=%s: %s", name, exc
                        )

        bucketed_weight_transfer._speco_cleanup_persistent_weight_shm = (
            _cleanup_persistent_weight_shm
        )
        bucketed_weight_transfer._speco_persistent_weight_shm_cleanup_registered = True
        atexit.register(_cleanup_persistent_weight_shm)

    def _get_cached_buffer(shm_name: str, shm_size: int, *, owner: bool):
        with cache_lock:
            cached = cache.get(shm_name)
            if cached is not None:
                buffer, shm = cached
                if int(getattr(shm, "size", shm_size)) < shm_size:
                    raise RuntimeError(
                        f"Persistent weight SHM {shm_name!r} is smaller than requested: "
                        f"{getattr(shm, 'size', None)} < {shm_size}"
                    )
                if owner:
                    owner_names.add(shm_name)
                reuse_key = ("sender" if owner else "receiver", shm_name)
                if reuse_key not in reuse_logged:
                    reuse_logged.add(reuse_key)
                    logger.warning(
                        "[speco weight shm] persistent mapping reused role=%s name=%s "
                        "size_mb=%.1f pid=%s cache_entries=%s",
                        reuse_key[0],
                        shm_name,
                        shm_size / (1 << 20),
                        os.getpid(),
                        len(cache),
                    )
                return buffer, shm

            if owner:
                shm = bucketed_weight_transfer.create_shared_memory(shm_size, shm_name)
                buffer = bucketed_weight_transfer.torch.frombuffer(
                    shm.buf,
                    dtype=bucketed_weight_transfer.torch.uint8,
                )
                owner_names.add(shm_name)
                role = "sender"
            else:
                buffer, shm = bucketed_weight_transfer.rebuild_shared_memory(
                    shm_name,
                    shm_size,
                    dtype=bucketed_weight_transfer.torch.uint8,
                )
                role = "receiver"
            cache[shm_name] = (buffer, shm)
            logger.warning(
                "[speco weight shm] persistent mapping ready role=%s name=%s size_mb=%.1f",
                role,
                shm_name,
                shm_size / (1 << 20),
            )
            return buffer, shm

    def _sender_init_buffer_with_shm_reuse(self):
        if not bool(getattr(self, "use_shm", False)):
            return sender_init(self)
        shm_name = _speco_persistent_weight_shm_name(self.zmq_handle, self.bucket_size)
        buffer, shm = _get_cached_buffer(shm_name, self.bucket_size, owner=True)
        self.socket.send_pyobj({"name": shm_name, "size": self.bucket_size})
        self.socket.recv()
        self.buffer = buffer
        self.shm = shm

    def _receiver_init_buffer_with_shm_reuse(self):
        if not bool(getattr(self, "use_shm", False)):
            return receiver_init(self)
        comm_metadata = self.socket.recv_pyobj()
        shm_name = comm_metadata["name"]
        shm_size = int(comm_metadata["size"])
        buffer, shm = _get_cached_buffer(shm_name, shm_size, owner=False)
        self.socket.send(b"")
        self.buffer = buffer
        self.shm = shm

    def _sender_cleanup_with_shm_reuse(self):
        if not bool(getattr(self, "use_shm", False)):
            return sender_cleanup(self)
        # The module-level cache owns the mapping. Let upstream clean sockets
        # and device caches without closing or unlinking the persistent SHM.
        self.buffer = None
        self.shm = None
        return sender_cleanup(self)

    def _receiver_cleanup_with_shm_reuse(self):
        if not bool(getattr(self, "use_shm", False)):
            return receiver_cleanup(self)
        self.buffer = None
        self.shm = None
        return receiver_cleanup(self)

    for method in (
        _sender_init_buffer_with_shm_reuse,
        _receiver_init_buffer_with_shm_reuse,
        _sender_cleanup_with_shm_reuse,
        _receiver_cleanup_with_shm_reuse,
    ):
        setattr(method, "_speco_shm_reuse", True)

    sender_cls._init_buffer = _sender_init_buffer_with_shm_reuse
    receiver_cls._init_buffer = _receiver_init_buffer_with_shm_reuse
    sender_cls._cleanup = _sender_cleanup_with_shm_reuse
    receiver_cls._cleanup = _receiver_cleanup_with_shm_reuse
    return True


def patch_verl_bucketed_weight_transfer_npu_staging(
    bucketed_weight_transfer: Any = None,
) -> bool:
    """Use one reusable NPU allocation for all SHM buckets in a target reload."""

    if bucketed_weight_transfer is None:
        try:
            from verl.workers.rollout.vllm_rollout import (
                bucketed_weight_transfer as bucketed_weight_transfer_module,
            )
        except Exception:  # noqa: BLE001
            return False
        bucketed_weight_transfer = bucketed_weight_transfer_module

    receiver_cls = getattr(bucketed_weight_transfer, "BucketedWeightReceiver", None)
    if receiver_cls is None:
        return False
    original_receive = getattr(receiver_cls, "receive_weights", None)
    if not callable(original_receive) or getattr(
        original_receive, "_speco_npu_staging", False
    ):
        return False

    logged_pids = getattr(
        bucketed_weight_transfer, "_speco_npu_staging_logged_pids", None
    )
    if logged_pids is None:
        logged_pids = set()
        bucketed_weight_transfer._speco_npu_staging_logged_pids = logged_pids

    def _receive_weights_with_npu_staging(self, on_bucket_received):
        enabled = bool(getattr(_NPU_TARGET_STAGING_STATE, "enabled", False))
        device_type = str(getattr(getattr(self, "device", None), "type", "")).lower()
        if (
            not enabled
            or not bool(getattr(self, "use_shm", False))
            or device_type != "npu"
        ):
            return original_receive(self, on_bucket_received)

        staging_buffer = None
        weights = None
        tensor = None
        metadata = None
        bucket_meta = None
        try:
            self._init_socket()
            self._init_buffer()
            capacity = int(self.buffer.numel())
            staging_buffer = bucketed_weight_transfer.torch.empty(
                capacity,
                dtype=bucketed_weight_transfer.torch.uint8,
                device=self.device,
            )
            if os.getpid() not in logged_pids:
                logged_pids.add(os.getpid())
                logger.warning(
                    "[speco vllm weight sync] using one reusable NPU staging allocation for SHM target reload "
                    "pid=%s capacity_mb=%.1f copy_chunk_mb=%.1f",
                    os.getpid(),
                    capacity / (1 << 20),
                    SPECO_VLLM_NPU_STAGING_COPY_CHUNK_BYTES / (1 << 20),
                )

            while True:
                metadata = self.socket.recv_pyobj()
                bucket_meta = metadata["bucket_meta"]
                used_bytes = max(
                    (
                        int(meta["offset"])
                        + int(meta["dtype"].itemsize * meta["shape"].numel())
                        for meta in bucket_meta.values()
                        if meta["handle"] is None
                    ),
                    default=0,
                )
                if used_bytes > capacity:
                    raise RuntimeError(
                        f"NPU staging bucket overflow: {used_bytes} > {capacity}"
                    )
                if used_bytes:
                    for start in range(
                        0, used_bytes, SPECO_VLLM_NPU_STAGING_COPY_CHUNK_BYTES
                    ):
                        end = min(
                            start + SPECO_VLLM_NPU_STAGING_COPY_CHUNK_BYTES, used_bytes
                        )
                        staging_buffer[start:end].copy_(
                            self.buffer[start:end], non_blocking=False
                        )

                weights = []
                for name, meta in bucket_meta.items():
                    shape = meta["shape"]
                    dtype = meta["dtype"]
                    offset = int(meta["offset"])
                    handle = meta["handle"]
                    if handle is not None:
                        tensor = bucketed_weight_transfer.rebuild_ipc(
                            handle, self.device.index
                        )
                    else:
                        size = int(dtype.itemsize * shape.numel())
                        tensor = (
                            staging_buffer[offset : offset + size]
                            .view(dtype=dtype)
                            .view(shape)
                        )
                    weights.append((name, tensor))

                is_last = bool(metadata["is_last"])
                _invoke_bucket_received_callback(on_bucket_received, weights, is_last)
                bucketed_weight_transfer.get_torch_device().synchronize()
                self.socket.send(b"")
                weights = None
                tensor = None
                if is_last:
                    break
        finally:
            weights = None
            tensor = None
            bucket_meta = None
            metadata = None
            staging_buffer = None
            self._cleanup()

    setattr(_receive_weights_with_npu_staging, "_speco_npu_staging", True)
    receiver_cls.receive_weights = _receive_weights_with_npu_staging
    return True


def _speco_npu_target_staging_decision(
    worker: Any,
    *,
    peft_config: dict | None,
    use_shm: bool,
) -> tuple[bool, str]:
    if _bool_or_none(os.getenv(SPECO_VLLM_NPU_STAGING_ENV)) is False:
        return False, "disabled_by_env"
    if not use_shm:
        return False, "not_shm"
    if peft_config is not None:
        return False, "peft"
    if not _speco_is_npu_vllm_worker(worker):
        return False, "not_npu"
    if bool(getattr(worker, "_is_qat_model", False)) or bool(
        getattr(worker, "_is_modelopt_qat", False)
    ):
        return False, "qat"
    use_mtp_sync = getattr(worker, "_use_mtp_drafter_weight_sync", None)
    if callable(use_mtp_sync) and use_mtp_sync():
        return False, "mtp"
    runner = getattr(worker, "model_runner", None)
    vllm_config = getattr(runner, "vllm_config", None)
    if vllm_config is None:
        return False, "missing_vllm_config"
    quant_config = getattr(vllm_config, "quant_config", None)
    if quant_config is not None:
        return False, f"quantized:{type(quant_config).__name__}"
    return True, "eligible"


def _speco_can_use_npu_target_staging(
    worker: Any, *, peft_config: dict | None, use_shm: bool
) -> bool:
    enabled, _ = _speco_npu_target_staging_decision(
        worker,
        peft_config=peft_config,
        use_shm=use_shm,
    )
    return enabled


@contextmanager
def _speco_npu_target_staging(worker: Any, *, peft_config: dict | None, use_shm: bool):
    previous = bool(getattr(_NPU_TARGET_STAGING_STATE, "enabled", False))
    enabled, reason = _speco_npu_target_staging_decision(
        worker,
        peft_config=peft_config,
        use_shm=use_shm,
    )
    _NPU_TARGET_STAGING_STATE.enabled = enabled
    if not bool(getattr(worker, "_speco_npu_staging_decision_logged", False)):
        worker._speco_npu_staging_decision_logged = True
        print(
            "[speco vllm weight sync] NPU staging decision "
            f"enabled={int(enabled)} reason={reason} pid={os.getpid()} "
            f"local_rank={getattr(worker, 'local_rank', None)} use_shm={int(bool(use_shm))}",
            flush=True,
        )
    try:
        yield
    finally:
        _NPU_TARGET_STAGING_STATE.enabled = previous


@contextmanager
def _speco_canonicalize_target_tied_weights(
    worker: Any, *, peft_config: dict | None = None
) -> Iterator[None]:
    """Normalize aliases only while verl reloads the target model.

    New vLLM loaders require a skipped alias's canonical tensor in the same
    load_weights call. verl supplies one bucket per call, so an alias may arrive
    separately. Rename it rather than retaining tensors from reused IPC/SHM
    buffers. Older vLLM/Ascend loaders without alias detection are left alone.
    """
    model = getattr(getattr(worker, "model_runner", None), "model", None)
    if model is None or peft_config is not None:
        yield
        return
    try:
        from vllm.model_executor.models.utils import _get_tied_embedding_params
    except ImportError:
        yield
        return

    aliases = _get_tied_embedding_params(model)
    if not aliases:
        yield
        return

    original = model.load_weights
    had_override = "load_weights" in vars(model)
    previous_override = vars(model).get("load_weights")

    def load_weights(weights, *args, **kwargs):
        # Materialize names and references only; never clone device tensors.
        weights = list(weights)
        names = {name for name, _ in weights}
        normalized = []
        for name, tensor in weights:
            canonical = aliases.get(name, name)
            if name in aliases and canonical in names:
                continue
            normalized.append((canonical, tensor))
        return original(normalized, *args, **kwargs)

    model.load_weights = load_weights
    try:
        yield
    finally:
        if had_override:
            model.load_weights = previous_override
        else:
            del model.load_weights


def _int_list_or_none(value: Any, field_name: str) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or isinstance(value, dict):
        raise TypeError(f"{field_name} must be a list of integers")
    try:
        return [int(item) for item in value]
    except TypeError as exc:
        raise TypeError(f"{field_name} must be a list of integers") from exc
    except ValueError as exc:
        raise ValueError(f"{field_name} must contain only integers") from exc


def _is_dspark_config(config: Any) -> bool:
    architectures = _get_nested(config, ("architectures",), None) or []
    if isinstance(architectures, str):
        architectures = [architectures]
    architecture_names = {str(name) for name in architectures}
    return bool(
        _has_config_field(config, "markov_head_type")
        or _has_config_field(config, "dspark_config")
        or architecture_names.intersection(_DSPARK_VLLM_ARCHITECTURES)
    )


def _normalize_dflash_target_layer_aliases(config: Any) -> bool:
    """Mirror DFlash/DSpark target layer ids into vLLM alias fields."""

    target_layer_ids = _int_list_or_none(
        _get_nested(config, ("target_layer_ids",), None),
        "target_layer_ids",
    )
    dflash_config = _get_nested(config, ("dflash_config",), None)
    if dflash_config is not None and not hasattr(dflash_config, "get"):
        raise TypeError("DFlash dflash_config must be a mapping when provided")
    nested_target_layer_ids = _int_list_or_none(
        _get_nested(dflash_config, ("target_layer_ids",), None),
        "dflash_config.target_layer_ids",
    )
    dspark_config = _get_nested(config, ("dspark_config",), None)
    if dspark_config is not None and not hasattr(dspark_config, "get"):
        raise TypeError("DSpark dspark_config must be a mapping when provided")
    dspark_target_layer_ids = _int_list_or_none(
        _get_nested(dspark_config, ("target_layer_ids",), None),
        "dspark_config.target_layer_ids",
    )

    if (
        target_layer_ids is not None
        and nested_target_layer_ids is not None
        and target_layer_ids != nested_target_layer_ids
    ):
        raise ValueError(
            "DFlash target_layer_ids conflict with dflash_config.target_layer_ids: "
            f"{target_layer_ids} != {nested_target_layer_ids}"
        )
    if (
        target_layer_ids is not None
        and dspark_target_layer_ids is not None
        and target_layer_ids != dspark_target_layer_ids
    ):
        raise ValueError(
            "DSpark target_layer_ids conflict with dspark_config.target_layer_ids: "
            f"{target_layer_ids} != {dspark_target_layer_ids}"
        )
    if (
        nested_target_layer_ids is not None
        and dspark_target_layer_ids is not None
        and nested_target_layer_ids != dspark_target_layer_ids
    ):
        raise ValueError(
            "DSpark dflash_config.target_layer_ids conflict with dspark_config.target_layer_ids: "
            f"{nested_target_layer_ids} != {dspark_target_layer_ids}"
        )

    selected_layer_ids = _first_present(
        target_layer_ids, nested_target_layer_ids, dspark_target_layer_ids
    )
    if selected_layer_ids is None:
        return False

    changed = False
    if dflash_config is None:
        dflash_config = {}
        _set_child(config, "dflash_config", dflash_config)
        changed = True
    if nested_target_layer_ids is None:
        _set_child(dflash_config, "target_layer_ids", selected_layer_ids)
        changed = True
    if (
        _is_dspark_config(config)
        and _get_nested(dflash_config, ("mask_token_id",), None) is None
        and _get_nested(config, ("mask_token_id",), None) is not None
    ):
        _set_child(
            dflash_config,
            "mask_token_id",
            _get_nested(config, ("mask_token_id",), None),
        )
        changed = True

    expected_aux_layer_ids = [layer_id + 1 for layer_id in selected_layer_ids]
    existing_aux_layer_ids = _int_list_or_none(
        _get_nested(config, ("eagle_aux_hidden_state_layer_ids",), None),
        "eagle_aux_hidden_state_layer_ids",
    )
    if (
        existing_aux_layer_ids is not None
        and existing_aux_layer_ids != expected_aux_layer_ids
    ):
        raise ValueError(
            "DFlash eagle_aux_hidden_state_layer_ids conflict with target_layer_ids: "
            f"{existing_aux_layer_ids} != {expected_aux_layer_ids}"
        )
    if existing_aux_layer_ids is None:
        _set_child(config, "eagle_aux_hidden_state_layer_ids", expected_aux_layer_ids)
        changed = True

    return changed


def _drafter_algorithm(drafter_cfg: dict[str, Any]) -> str:
    return (
        str(drafter_cfg.get("speculative_algorithm", "EAGLE3") or "EAGLE3")
        .strip()
        .upper()
    )


# Draft architectures vLLM can serve through its DFlash speculative path.
# vLLM registers DFlash2DraftModel; trainer-only architecture aliases are excluded.
_DFLASH2_SERVABLE_ARCHITECTURES = frozenset({"DFlash2DraftModel"})
_DFLASH_SERVABLE_ARCHITECTURES = frozenset(
    {"DFlashDraftModel", *_DFLASH2_SERVABLE_ARCHITECTURES}
)
# Hyperparameters vLLM's DFlash2 draft (qwen3_dflash2.py) indexes straight out of
# ``dflash_config`` when it builds the model; a missing key is a KeyError deep in
# engine startup, so the checkpoint contract is checked up front instead.
# Superset lists of the nested-key contract live in
# verl_speco/models/dflash2/configuration_dflash2.py (_NESTED_DFLASH_KEYS) and
# verl_speco/convert_speculators_dflash2.py (_DFLASH2_KEYS); they cannot be
# imported here because this module must stay importable without transformers.
_DFLASH2_RUNTIME_KEYS = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)
# vLLM module that carries the DFlash2 draft class; its presence is the
# capability probe for DFlash2 rollout (vllm-project/vllm#52816, v0.28.0+).
_VLLM_DFLASH2_MODULE = "vllm.model_executor.models.qwen3_dflash2"
# Trainer-side spelling of the DFlash2 selector codebooks. Load-side inverse:
# DFlash2TrainerBackend._CHECKPOINT_KEY_ALIASES — keep the two in sync.
_DFLASH2_CODEBOOK_WEIGHT_SUFFIXES = (
    "candidate_selector.predecessor_codebook.weight",
    "candidate_selector.successor_codebook.weight",
)


def _dflash2_engine_param_name(name: str) -> str:
    """Spell a published DFlash2 parameter the way vLLM's draft names it.

    The trainer keeps the selector codebooks in ``nn.Embedding`` modules
    (``..._codebook.weight``) while vLLM's ``CandidateSelector`` holds them as
    bare parameters (``..._codebook``), like the released z-lab checkpoints;
    every other DFlash2 parameter already matches. vLLM's ``load_weights``
    refuses the trainer spelling ("Attempted to load nested weight ... into a
    single parameter"), so the rename has to happen before the weights reach
    the engine.
    """
    if name.endswith(_DFLASH2_CODEBOOK_WEIGHT_SUFFIXES):
        return name[: -len(".weight")]
    return name


def _normalize_dflash2_runtime_aliases(config: Any) -> bool:
    """Mirror DFlash2 hyperparameters into ``dflash_config`` for vLLM.

    vLLM's DFlash2 draft reads the convolution and selector knobs strictly from
    ``dflash_config`` (the z-lab checkpoint layout), while a checkpoint this
    overlay saved carries them at the top level. Copy missing keys down so both
    layouts serve; a conflicting pair is a corrupt checkpoint and fails loud.
    """
    architectures = _get_nested(config, ("architectures",), None) or []
    if isinstance(architectures, str):
        architectures = [architectures]
    if _DFLASH2_SERVABLE_ARCHITECTURES.isdisjoint(str(name) for name in architectures):
        return False

    dflash_config = _get_nested(config, ("dflash_config",), None)
    if dflash_config is not None and not hasattr(dflash_config, "get"):
        raise TypeError("DFlash2 dflash_config must be a mapping when provided")
    changed = False
    for key in (*_DFLASH2_RUNTIME_KEYS, "block_size"):
        top_level = _get_nested(config, (key,), None)
        nested = _get_nested(dflash_config, (key,), None)
        if top_level is None or top_level == nested:
            continue
        if nested is not None:
            raise ValueError(
                f"DFlash2 {key} conflicts with dflash_config.{key}: {top_level!r} != {nested!r}"
            )
        if dflash_config is None:
            dflash_config = {}
            _set_child(config, "dflash_config", dflash_config)
        _set_child(dflash_config, key, top_level)
        changed = True
    return changed


def _vllm_supports_dflash2() -> bool | None:
    """Whether the installed vLLM ships the DFlash2 draft; ``None`` without vLLM."""
    import importlib.util

    try:
        if importlib.util.find_spec("vllm") is None:
            return None
        return importlib.util.find_spec(_VLLM_DFLASH2_MODULE) is not None
    except (ImportError, ValueError):
        return None


def _assert_vllm_supports_dflash2() -> None:
    if _vllm_supports_dflash2() is False:
        raise ValueError(
            "DFLASH2 rollout needs a vLLM that ships the DFlash2 draft model "
            f"({_VLLM_DFLASH2_MODULE}, vllm-project/vllm#52816, released in vLLM 0.28.0); "
            "the installed vLLM does not have it. Upgrade vLLM, or keep "
            "actor_rollout_ref.rollout.drafter.enable=false and train the DFlash2 drafter offline."
        )


def _dflash2_config_value(config: dict[str, Any], key: str) -> Any:
    """Read a DFlash2 knob from the checkpoint config, top level first."""
    return _first_present(
        _get_nested(config, (key,), None),
        _get_nested(config, ("dflash_config", key), None),
    )


def _resolve_dflash2_block_size(
    drafter_cfg: dict[str, Any], config: dict[str, Any] | None
) -> int | None:
    """The trained DFlash2 conv block size.

    ``drafter.training.dflash2_block_size`` wins over the checkpoint's
    ``dflash_config`` (the trainer pins its convolutions to the former); both
    the vLLM and the SGLang block-size validators resolve through here so the
    precedence cannot drift between engines.
    """
    training_cfg = drafter_cfg.get("training") or {}
    block_size = _positive_int_or_none(training_cfg.get("dflash2_block_size"))
    if block_size is None and config is not None:
        block_size = _positive_int_or_none(_dflash2_config_value(config, "block_size"))
    return block_size


def _validate_vllm_dflash2_block_size(
    config: dict[str, Any] | None,
    drafter_cfg: dict[str, Any],
    num_speculative_tokens: int,
) -> None:
    """Pin the DFlash2 block to the engine's ``1 + num_speculative_tokens``.

    The dynamic convolutions are causal *within* a block: vLLM sizes that block
    as the bonus token plus ``num_speculative_tokens`` mask tokens, while the
    trainer folds the drafted sequence by ``dflash2_block_size``. If the two
    disagree, the served conv reads across positions the trained conv never saw
    (or vice versa), which shows up as a silently weak drafter rather than an
    error, so refuse the mismatch here.
    """
    block_size = _resolve_dflash2_block_size(drafter_cfg, config)
    if block_size is None:
        return
    if int(num_speculative_tokens) + 1 != int(block_size):
        raise ValueError(
            "DFLASH2 rollout requires actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens "
            "== block_size - 1 so the served convolution block matches the trained one: got "
            f"spec_verify_tokens={num_speculative_tokens} but block_size={block_size} "
            "(from drafter.training.dflash2_block_size or the checkpoint's dflash_config)."
        )


def _load_vllm_dflash_drafter_config(spec_model_path: Any) -> dict[str, Any] | None:
    if not spec_model_path:
        return None
    config_path = os.path.join(os.fspath(spec_model_path), "config.json")
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid DFlash drafter config.json at {config_path}: {exc}"
        ) from exc


def _validate_vllm_dflash_drafter_config(
    spec_model_path: Any,
    algorithm: str = "DFLASH",
    config: dict[str, Any] | None = None,
    engine: str = "vLLM",
    num_speculative_tokens: int | None = None,
) -> None:
    if config is None:
        config = _load_vllm_dflash_drafter_config(spec_model_path)
    if config is None:
        return
    config_path = os.path.join(os.fspath(spec_model_path), "config.json")

    architectures = config.get("architectures") or []
    algorithm = str(algorithm or "DFLASH").strip().upper()
    if algorithm == "DFLASH2":
        # vLLM dispatches on the architecture: only the DFlash2 names reach the
        # draft class with the convolutions and the selector. A plain DFlash
        # checkpoint would load fine and silently serve without them.
        if _DFLASH2_SERVABLE_ARCHITECTURES.isdisjoint(architectures):
            raise ValueError(
                f"{engine} DFLASH2 requires actor_rollout_ref.rollout.drafter.model_path to point "
                "to a DFlash2 drafter checkpoint with architectures in "
                f"{sorted(_DFLASH2_SERVABLE_ARCHITECTURES)}; got architectures={architectures!r} "
                f"from {config_path}. Use speculative_algorithm=DFLASH for a plain DFlash drafter."
            )
        missing = [
            key
            for key in _DFLASH2_RUNTIME_KEYS
            if _dflash2_config_value(config, key) is None
        ]
        if missing:
            raise ValueError(
                f"{engine} DFLASH2 requires the drafter config.json to carry the DFlash2 "
                f"hyperparameters {list(_DFLASH2_RUNTIME_KEYS)} (top level or under dflash_config); "
                f"missing {missing} in {config_path}."
            )
        return
    if algorithm == "DSPARK":
        if not _is_dspark_config(config):
            raise ValueError(
                "vLLM DSpark requires "
                "actor_rollout_ref.rollout.drafter.model_path to point to a DSpark drafter "
                "checkpoint with markov_head_type or a DSpark architecture in config.json; "
                f"got architectures={architectures!r} from {config_path}."
            )
        if _use_vllm_v2_model_runner_hint():
            if config.get("sample_from_anchor", True) is not True:
                raise ValueError(
                    "MRV2 DSpark must use sample_from_anchor=true to match "
                    "SpeCo's drafter-training label alignment; the legacy K+1 "
                    f"layout in {config_path} is not compatible."
                )
            model_type = str(config.get("model_type", "") or "").lower()
            if model_type == "qwen3" and "Qwen3DSparkModel" not in {
                str(name) for name in architectures
            }:
                raise ValueError(
                    "MRV2 Qwen3 DSpark requires "
                    "architectures=['Qwen3DSparkModel']; current vLLM maps the "
                    "generic DSparkDraftModel name to DeepSeek-V4. "
                    f"Got architectures={architectures!r} from {config_path}."
                )
            block_size = _positive_int_or_none(config.get("block_size"))
            if (
                block_size is not None
                and num_speculative_tokens is not None
                and num_speculative_tokens > block_size
            ):
                raise ValueError(
                    "MRV2 DSpark verification length exceeds the positions "
                    "covered by drafter training: "
                    f"num_speculative_tokens={num_speculative_tokens}, "
                    f"checkpoint block_size={block_size}."
                )
        return

    # DFlash2 is served as a DFlash checkpoint (the engine reads its convolution
    # and selector hyperparameters out of dflash_config), which is what the
    # DFLASH2 fail-loud above tells users to do, so its architecture has to be
    # accepted here or that advice would be unfollowable.
    if architectures and _DFLASH_SERVABLE_ARCHITECTURES.isdisjoint(architectures):
        raise ValueError(
            "vLLM DFlash requires actor_rollout_ref.rollout.drafter.model_path "
            "to point to a DFlash-family drafter checkpoint with architectures in "
            f"{sorted(_DFLASH_SERVABLE_ARCHITECTURES)}; "
            f"got architectures={architectures!r} from {config_path}. "
            "Do not use an EAGLE/EAGLE3 drafter path with speculative_algorithm=DFLASH."
        )


_LILICORR_SERVABLE_ARCHITECTURES = frozenset(
    {"LiLiCorrDraftModel", "LiLiCorrSpeculator"}
)


def _validate_vllm_lilicorr_drafter_config(
    spec_model_path: Any,
    config: dict[str, Any] | None = None,
    engine: str = "vLLM",
    num_speculative_tokens: int | None = None,
) -> None:
    """Fail loud when a LiLiCorr checkpoint cannot be served.

    vLLM's ``LiLiCorrForCausalLM`` dispatches on the architecture, requires the
    full verifier vocabulary, and derives the lattice geometry from
    ``dflash_config``. Serving also needs eager mode + greedy drafts, which the
    caller enforces; this only checks the checkpoint contract.
    """
    if config is None:
        config = _load_vllm_dflash_drafter_config(spec_model_path)
    if config is None:
        return
    config_path = os.path.join(os.fspath(spec_model_path), "config.json")
    architectures = config.get("architectures") or []
    if _LILICORR_SERVABLE_ARCHITECTURES.isdisjoint(architectures):
        raise ValueError(
            f"{engine} LILICORR requires actor_rollout_ref.rollout.drafter.model_path "
            "to point to a LiLiCorr drafter checkpoint with architectures in "
            f"{sorted(_LILICORR_SERVABLE_ARCHITECTURES)}; got "
            f"architectures={architectures!r} from {config_path}."
        )
    nested = config.get("dflash_config") or {}
    block_size = _positive_int_or_none(
        config.get("block_size", nested.get("block_size"))
    )
    if block_size is None:
        raise ValueError(
            f"{engine} LILICORR requires block_size in {config_path} (top level or "
            "dflash_config)."
        )
    if num_speculative_tokens is not None and num_speculative_tokens != block_size - 1:
        raise ValueError(
            f"{engine} LILICORR requires spec_verify_tokens = block_size - 1 = "
            f"{block_size - 1}; got {num_speculative_tokens}."
        )
    vocab_size = config.get("vocab_size")
    draft_vocab = config.get("draft_vocab_size")
    if vocab_size is not None and draft_vocab not in (None, vocab_size):
        raise ValueError(
            f"{engine} LILICORR requires the full verifier vocabulary; got "
            f"draft_vocab_size={draft_vocab}, vocab_size={vocab_size} in "
            f"{config_path}."
        )
    topk = config.get("lilicorr_candidate_topk", nested.get("lilicorr_candidate_topk"))
    if topk is not None:
        if isinstance(topk, bool) or not isinstance(topk, int):
            raise ValueError(
                f"{engine} LILICORR lilicorr_candidate_topk must be an integer, "
                f"got {topk!r} in {config_path}."
            )
        if topk < 1 or topk > 16 or topk & (topk - 1):
            raise ValueError(
                f"{engine} LILICORR requires lilicorr_candidate_topk to be a power "
                f"of two <= 16; got {topk} in {config_path}."
            )


def _validate_final_eagle3_norm(
    drafter_cfg: dict[str, Any], speculative_config: dict[str, Any]
) -> None:
    if _drafter_algorithm(drafter_cfg) == "EAGLE3":
        from verl_speco.models.draft_norm import (
            is_online_draft_training,
            validate_online_eagle3_norm,
        )

        method = speculative_config.get("method", "eagle3")
        if is_online_draft_training(drafter_cfg) and method != "eagle3":
            raise ValueError(
                f"Online EAGLE3 requires speculative_config.method='eagle3', got {method!r}"
            )
        validate_online_eagle3_norm(
            drafter_cfg,
            "vllm",
            speculative_config.get("model"),
            is_ascend=_is_vllm_ascend_runtime_hint,
        )


def _validate_final_vllm_lilicorr_config(
    drafter_cfg: dict[str, Any],
    speculative_config: Any,
    engine_kwargs: Any = None,
) -> None:
    """Validate the final LiLiCorr config after all override merging.

    LiLiCorr cannot be served with a different speculative width than the
    checkpoint block, probabilistic drafts, or graph mode. The earlier
    checkpoint gate runs before ``speculative_config_overrides`` and
    ``engine_kwargs.vllm.speculative_config`` are applied, so this final gate
    must run after every merge.
    """
    if _drafter_algorithm(drafter_cfg) != "LILICORR":
        return
    if not isinstance(speculative_config, dict):
        raise TypeError("LiLiCorr final speculative_config must be a mapping")

    spec_model_path = _first_present(
        drafter_cfg.get("model_path"),
        drafter_cfg.get("checkpoint_path"),
        _get_nested(drafter_cfg, ("spec_model", "path"), None),
        _get_nested(drafter_cfg, ("model", "path"), None),
        drafter_cfg.get("spec_model_path"),
    )
    final_model_path = speculative_config.get("model")
    if final_model_path is None or spec_model_path is None:
        raise ValueError(
            "vLLM LILICORR requires a canonical drafter model path in the "
            "final speculative_config"
        )
    try:
        same_model = os.path.normcase(
            os.path.abspath(os.fspath(final_model_path))
        ) == os.path.normcase(os.path.abspath(os.fspath(spec_model_path)))
    except TypeError:
        same_model = final_model_path == spec_model_path
    if not same_model:
        raise ValueError(
            "vLLM LILICORR does not allow "
            "speculative_config_overrides/engine_kwargs to replace model; use "
            f"drafter.model_path={spec_model_path!r} instead of "
            f"{final_model_path!r}."
        )

    final_spec_method = str(speculative_config.get("method", "") or "").strip().lower()
    expected_method = _speculative_method_from_drafter(drafter_cfg)
    if final_spec_method != expected_method:
        raise ValueError(
            "vLLM LILICORR final speculative method must remain "
            f"{expected_method!r}; got {speculative_config.get('method')!r}. "
            "Remove the method override."
        )

    checkpoint_config = _load_vllm_dflash_drafter_config(spec_model_path)
    if checkpoint_config is None:
        raise ValueError(
            "LiLiCorr requires a readable checkpoint config to validate the "
            "final vLLM speculative configuration"
        )
    nested = checkpoint_config.get("dflash_config") or {}
    block_size = _positive_int_or_none(
        checkpoint_config.get("block_size", nested.get("block_size"))
    )
    if block_size is None:
        raise ValueError("LiLiCorr checkpoint config is missing block_size")

    final_tokens = _positive_int_or_none(
        speculative_config.get("num_speculative_tokens")
    )
    if final_tokens != block_size - 1:
        raise ValueError(
            "vLLM LILICORR requires final num_speculative_tokens = "
            f"block_size - 1 = {block_size - 1}; got "
            f"{speculative_config.get('num_speculative_tokens')!r}. "
            "Change the SpeCo drafter config or remove the override."
        )

    final_method = (
        str(speculative_config.get("draft_sample_method", "") or "").strip().lower()
    )
    if final_method != "greedy":
        raise ValueError(
            "vLLM LILICORR requires final draft_sample_method='greedy'; got "
            f"{speculative_config.get('draft_sample_method')!r}. Remove the "
            "probabilistic draft-sampling override."
        )

    final_eager = _bool_or_none(speculative_config.get("enforce_eager"))
    if final_eager is not True:
        raise ValueError(
            "vLLM LILICORR requires enforce_eager=true in the final "
            f"speculative_config; got {speculative_config.get('enforce_eager')!r}."
        )
    if engine_kwargs is not None:
        engine_eager = _get_nested(engine_kwargs, ("enforce_eager",), None)
        if engine_eager is not None and _bool_or_none(engine_eager) is not True:
            raise ValueError(
                "vLLM LILICORR does not allow "
                "engine_kwargs.vllm.enforce_eager=false; eager mode is required."
            )


def _load_env_drafter_config() -> dict[str, Any]:
    return _parse_env_drafter_config(get_drafter_config_env())


@lru_cache(maxsize=1)
def _parse_env_drafter_config(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid {SPECO_DRAFTER_CONFIG_ENV}: {exc}") from exc
    return loaded if isinstance(loaded, dict) else {}


def _vllm_drafter_env_payload(drafter_cfg: dict[str, Any]) -> dict[str, Any]:
    return dict(drafter_cfg)


def _ensure_vllm_server_drafter_env(
    config: Any,
    embedded_config_json: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Restore the drafter config inside a remote vLLM HTTP-server process.

    The Trainer mutates the idle-event bus name after Ray actors have started.
    A vLLM HTTP server is another Ray process and does not reliably inherit that
    late environment mutation.  Its local server config is therefore the
    authoritative fallback for the runtime idle callback.
    """

    server_config = _drafter_config_from_config(config)
    embedded_config: dict[str, Any] = {}
    if embedded_config_json:
        try:
            loaded = json.loads(embedded_config_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Invalid embedded vLLM drafter runtime config") from exc
        if isinstance(loaded, dict):
            embedded_config = loaded
    env_config = _load_env_drafter_config()
    candidates = (
        (server_config, "server_config"),
        (embedded_config, "server_class"),
        (env_config, "environment"),
    )

    def restore(candidate, source):
        # The embedded snapshot comes from the launcher; upstream's server
        # config may have lost private drafter fields during validation. Carry
        # this opt-out separately, without changing event-bus source selection.
        resolved = candidate
        embedded_training = embedded_config.get("training") or {}
        if embedded_training.get("collect_hidden_states_from_vllm"):
            # Launcher's full training config survives upstream dataclass
            # filtering. Preserve the selected candidate's live scheduler bus.
            resolved = {**embedded_config, **candidate}
            resolved["training"] = {
                **(candidate.get("training") or {}),
                **embedded_training,
            }
            candidate_scheduler = (candidate.get("training") or {}).get("scheduler")
            if candidate_scheduler:
                resolved["training"]["scheduler"] = candidate_scheduler
        if "drafter_opd" in embedded_training:
            resolved = dict(resolved)
            resolved["training"] = dict(resolved.get("training", {}))
            resolved["training"]["drafter_opd"] = embedded_training["drafter_opd"]
        for control in (embedded_config, candidate, env_config):
            options = control.get("vllm") or {}
            if "acceptance_sidecar_enabled" not in options:
                continue
            resolved = dict(resolved)
            resolved["vllm"] = dict(resolved.get("vllm") or {})
            resolved["vllm"]["acceptance_sidecar_enabled"] = options[
                "acceptance_sidecar_enabled"
            ]
            if not _vllm_acceptance_sidecar_enabled(resolved):
                resolved[SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY] = None
            break
        if source != "environment" or resolved is not candidate:
            set_drafter_config_env(
                json.dumps(_vllm_drafter_env_payload(resolved), sort_keys=True)
            )
        effective_training = resolved.get("training") or {}
        if effective_training.get("collect_hidden_states_from_vllm"):
            logger.warning(
                "[vLLM capture effective_config] pid=%s source=%s "
                "max_samples_per_replica=%s max_tokens_per_replica=%s "
                "window_rows=%s sample_rate=%s embedded_max_samples=%s env_max_samples=%s",
                os.getpid(),
                source,
                effective_training.get("max_collect_samples_per_step_per_replica", 16),
                effective_training.get(
                    "max_collect_tokens_per_step_per_replica", 16384
                ),
                effective_training.get("hidden_state_window_tokens_per_sample", 512),
                effective_training.get("collection_sample_rate", 1.0),
                embedded_training.get("max_collect_samples_per_step_per_replica"),
                (env_config.get("training") or {}).get(
                    "max_collect_samples_per_step_per_replica"
                ),
            )
        if os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1":
            print(
                f"[vLLM capture config_restore] pid={os.getpid()} source={source} "
                f"embedded_capture={embedded_training.get('collect_hidden_states_from_vllm')} "
                f"resolved_capture={(resolved.get('training') or {}).get('collect_hidden_states_from_vllm')}",
                flush=True,
            )
        return resolved, source

    # DSpine is strictly synchronous. A previous job's idle bus should not
    # take precedence over a per-replica snapshot of the fixed/online mode.
    if _drafter_algorithm(embedded_config) == "DSPINE":
        return restore(embedded_config, "server_class")

    for candidate, source in candidates:
        configured_bus_name = _get_nested(
            candidate,
            ("training", "scheduler", "idle_worker", "event_bus_name"),
            "",
        )
        if candidate and configured_bus_name:
            return restore(candidate, source)

    # Sync scheduling has no idle bus. Its embedded launcher snapshot still
    # carries private training fields removed from the upstream server config.
    if embedded_config and not server_config and not env_config:
        return restore(embedded_config, "server_class")

    env_bus_name = _rollout_idle_event_bus_name(env_config)
    server_bus_name = _rollout_idle_event_bus_name(server_config)
    if server_config and (not env_config or server_bus_name or not env_bus_name):
        return restore(server_config, "server_config")
    return restore(env_config, "environment")


def _rollout_idle_worker_config(drafter_cfg: dict[str, Any]) -> dict[str, Any]:
    training_cfg = drafter_cfg.get("training") or {}
    scheduler_cfg = training_cfg.get("scheduler") or {}
    idle_cfg = scheduler_cfg.get("idle_worker") or {}
    execution_cfg = scheduler_cfg.get("execution") or {}
    strategy = (
        str(
            execution_cfg.get(
                "strategy", training_cfg.get("execution_strategy", "sync")
            )
            or "sync"
        )
        .strip()
        .lower()
    )
    return dict(idle_cfg) if strategy == "rollout_idle_worker" else {}


def _rollout_idle_event_bus_name(drafter_cfg: dict[str, Any]) -> str:
    idle_cfg = _rollout_idle_worker_config(drafter_cfg)
    if not idle_cfg:
        return ""
    return str(
        idle_cfg.get("event_bus_name")
        or os.getenv(SPECO_ROLLOUT_IDLE_EVENT_BUS_ENV)
        or ""
    )


def _rollout_idle_worker_id_for_replica(
    drafter_cfg: dict[str, Any],
    replica_rank: int,
) -> str:
    idle_cfg = _rollout_idle_worker_config(drafter_cfg)
    flattened = [
        str(worker_id)
        for group in idle_cfg.get("training_groups") or []
        for worker_id in group
    ]
    if 0 <= int(replica_rank) < len(flattened):
        return flattened[int(replica_rank)]
    return str(replica_rank)


def _rollout_idle_worker_ids_for_replica(
    drafter_cfg: dict[str, Any],
    replica_rank: int,
) -> tuple[str, ...]:
    """Resolve the complete colocated training group owned by a replica."""

    idle_cfg = _rollout_idle_worker_config(drafter_cfg)
    groups = idle_cfg.get("training_groups") or []
    if 0 <= int(replica_rank) < len(groups):
        group = tuple(str(worker_id) for worker_id in groups[int(replica_rank)] or ())
        if group:
            return group
    return (_rollout_idle_worker_id_for_replica(drafter_cfg, replica_rank),)


def _emit_rollout_idle_worker_event(
    *,
    drafter_cfg: dict[str, Any],
    replica_rank: int,
    event_type: str,
    memory_released: bool = False,
    release_source: str = "",
    idle_confidence: str = "speculative",
) -> bool:
    bus_name = _rollout_idle_event_bus_name(drafter_cfg)
    if not bus_name:
        return False
    event_ts = time.time()
    # Runtime callbacks prove that a replica has released resources, but they
    # cannot know when the next rollout request will reclaim them.  Leave the
    # deadline unknown and let the scheduler admit work from observed history;
    # reclaim remains the hard stop signal.
    must_be_ready_at = None
    worker_id = _rollout_idle_worker_id_for_replica(drafter_cfg, replica_rank)
    deadline_source = "runtime_unknown"
    emitted = emit_rollout_idle_event(
        bus_name,
        {
            "event_type": event_type,
            "worker_id": worker_id,
            "replica_rank": int(replica_rank),
            "memory_released": memory_released,
            "release_source": release_source,
            "idle_confidence": idle_confidence,
            "must_be_ready_at": must_be_ready_at,
            "event_ts": event_ts,
        },
    )
    logger.warning(
        "[BubbleTime] emit_rollout_idle_event runtime=vllm bus=%s type=%s "
        "worker_id=%s replica_rank=%s memory_released=%s release_source=%s deadline_in_s=%s "
        "deadline_source=%s emitted=%s",
        bus_name,
        event_type,
        worker_id,
        replica_rank,
        memory_released,
        release_source,
        (
            None
            if must_be_ready_at is None
            else round(max(must_be_ready_at - event_ts, 0.0), 3)
        ),
        deadline_source,
        emitted,
    )
    return emitted


def _vllm_acceptance_sidecar_enabled(drafter_cfg=None) -> bool:
    config = _load_env_drafter_config() if drafter_cfg is None else drafter_cfg
    return (
        _bool_or_none(_get_nested(config, ("vllm", "acceptance_sidecar_enabled"), True))
        is not False
    )


def _vllm_spec_decode_sidecar_dir() -> str | None:
    if not _vllm_acceptance_sidecar_enabled():
        return None
    value = _load_env_drafter_config().get(SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY)
    if not value:
        return None
    return os.path.abspath(os.fspath(value))


def _write_vllm_spec_decode_sidecar(scheduler: Any) -> bool:
    """Publish cumulative model-worker counters without per-request IPC.

    Some vLLM/Ascend combinations do not propagate request speculative stats
    to ``RequestOutput``. EngineCore is a spawned process, so frontend Python
    objects cannot be used as a fallback either. A tiny per-process cumulative
    sidecar gives the trainer a version-independent boundary on shared storage;
    the observer publishes once per completed model batch using atomic replace.
    """

    if not _vllm_acceptance_sidecar_enabled():
        if not getattr(scheduler, "_speco_acceptance_sidecar_disabled_logged", False):
            scheduler._speco_acceptance_sidecar_disabled_logged = True
            logger.warning("[speco acceptance sidecar] disabled by config; no file IO")
        return False
    # Model workers receive VllmConfig through the executor. Ray environment
    # inheritance is not sufficient: V1 worker wrappers replace drafter env.
    additional = getattr(
        getattr(scheduler, "vllm_config", None), "additional_config", {}
    )
    directory = (
        additional.get(SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY)
        if isinstance(additional, dict)
        else None
    )
    directory = directory or _vllm_spec_decode_sidecar_dir()
    if directory is None:
        if not getattr(scheduler, "_speco_acceptance_missing_dir_warned", False):
            scheduler._speco_acceptance_missing_dir_warned = True
            logger.warning(
                "[speco acceptance sidecar] missing stats directory; no counters published"
            )
        return False
    from verl_speco.integration.phase_timing import phase_timing_enabled

    diagnostic_started = time.perf_counter() if phase_timing_enabled() else None
    succeeded = False
    try:
        os.makedirs(directory, exist_ok=True)
        target = os.path.join(directory, f"worker-{os.getpid()}.counters")
        temporary = f"{target}.tmp"
        payload = (
            f"{int(getattr(scheduler, '_speco_spec_decode_total_drafts', 0))} "
            f"{int(getattr(scheduler, '_speco_spec_decode_total_accepted', 0))} "
            f"{int(getattr(scheduler, '_speco_spec_decode_total_draft_tokens', 0))}\n"
        )
        with open(temporary, "w", encoding="ascii") as stream:
            stream.write(payload)
        os.replace(temporary, target)
        succeeded = True
        if not getattr(scheduler, "_speco_acceptance_published", False):
            scheduler._speco_acceptance_published = True
            logger.warning(
                "[speco acceptance sidecar] first worker counters published path=%s",
                target,
            )
        return True
    except OSError as exc:
        if not getattr(scheduler, "_speco_acceptance_write_warned", False):
            scheduler._speco_acceptance_write_warned = True
            logger.warning("Failed to publish vLLM acceptance sidecar: %s", exc)
        return False
    finally:
        if diagnostic_started is not None:
            elapsed = time.perf_counter() - diagnostic_started
            from verl_speco.integration.generation_diagnostics import record_sidecar_io

            record_sidecar_io(scheduler, directory, elapsed, succeeded=succeeded)


def read_vllm_spec_decode_sidecar_totals(
    directory: str | None,
) -> dict[str, float]:
    totals = {"drafts": 0.0, "accepted_tokens": 0.0, "draft_tokens": 0.0}
    if not _vllm_acceptance_sidecar_enabled():
        return totals
    if not directory:
        return totals
    try:
        names = os.listdir(directory)
    except OSError:
        return totals
    # Prefer the worker source as a whole; never add Scheduler and worker
    # counts for the same generation. Old runs remain readable.
    has_worker_files = any(
        name.startswith("worker-") and name.endswith(".counters") for name in names
    )
    prefix = "worker-" if has_worker_files else "engine-"
    for name in names:
        if not name.startswith(prefix) or not name.endswith(".counters"):
            continue
        try:
            with open(os.path.join(directory, name), encoding="ascii") as stream:
                values = stream.read().strip().split()
            if len(values) != 3:
                continue
            drafts, accepted, draft_tokens = (max(0, int(value)) for value in values)
        except (OSError, TypeError, ValueError):
            continue
        totals["drafts"] += float(drafts)
        totals["accepted_tokens"] += float(accepted)
        totals["draft_tokens"] += float(draft_tokens)
    return totals


def _record_vllm_worker_spec_decode_output(
    worker: Any, scheduler_output: Any, model_runner_output: Any
) -> None:
    """Count acceptance at the model-worker output boundary on TP rank zero."""

    parallel = getattr(getattr(worker, "vllm_config", None), "parallel_config", None)
    # Match MultiprocExecutor._get_output_rank (last PP stage, TP rank zero).
    rank = int(getattr(worker, "rank", getattr(worker, "local_rank", 0)) or 0)
    output_rank = (
        int(parallel.world_size)
        - int(parallel.tensor_parallel_size)
        * int(getattr(parallel, "prefill_context_parallel_size", 1))
        if parallel is not None
        else 0
    )
    if rank != output_rank:
        return
    scheduled = getattr(scheduler_output, "scheduled_spec_decode_tokens", None)
    sampled = getattr(model_runner_output, "sampled_token_ids", None)
    req_id_to_index = getattr(model_runner_output, "req_id_to_index", None)
    if (
        not isinstance(scheduled, dict)
        or not sampled
        or not isinstance(req_id_to_index, dict)
    ):
        return
    invalid_by_request = getattr(scheduler_output, "num_invalid_spec_tokens", None)
    before = getattr(worker, "_speco_spec_decode_total_drafts", 0)
    if scheduled and not getattr(worker, "_speco_acceptance_resolved_seen", False):
        worker._speco_acceptance_resolved_seen = True
        logger.warning(
            "[speco acceptance] resolved speculative output rank=%s scheduled_requests=%d sampled_rows=%d",
            rank,
            len(scheduled),
            len(sampled),
        )
    for request_id, draft_token_ids in scheduled.items():
        if not draft_token_ids or request_id not in req_id_to_index:
            continue
        generated_token_ids = sampled[req_id_to_index[request_id]]
        if not generated_token_ids:
            # Chunked prefill/discarded rows were not verification events.
            continue
        accepted_tokens = max(len(generated_token_ids) - 1, 0)
        if not getattr(worker, "_speco_acceptance_first_event_logged", False):
            worker._speco_acceptance_first_event_logged = True
            logger.warning(
                "[speco acceptance] first verification draft_tokens=%d "
                "output_tokens=%d accepted_tokens=%d",
                len(draft_token_ids),
                len(generated_token_ids),
                accepted_tokens,
            )
        _record_vllm_spec_decode_acceptance(
            worker,
            request_id=request_id,
            num_draft_tokens=len(draft_token_ids),
            # vLLM emits accepted draft tokens followed by one target-model
            # sampled token. This is the same formula used by Scheduler.
            num_accepted_tokens=accepted_tokens,
            num_invalid_spec_tokens=invalid_by_request,
        )
    if getattr(worker, "_speco_spec_decode_total_drafts", 0) > before:
        # Publish once per completed model batch, including its final tail.
        # Throttling every 32 requests loses the tail of short/last batches.
        directory = os.environ.get("SPECO_VLLM_ACCEPTANCE_SHM_DIR")
        if directory:
            from verl_speco.integration.acceptance_memory import publish_counts

            publish_counts(worker, directory)
        else:
            _write_vllm_spec_decode_sidecar(worker)


def _observe_vllm_worker_output(worker: Any, scheduler_output: Any, output: Any) -> Any:
    """Observe completed results without moving vLLM's async wait boundary."""
    if output is None:
        return output
    # The next execute_model can start before the output thread finishes this
    # batch. Keep its schedule paired with this output rather than worker state.
    scheduled = getattr(scheduler_output, "scheduled_spec_decode_tokens", {}) or {}
    invalid = getattr(scheduler_output, "num_invalid_spec_tokens", None)
    scheduler_output = types.SimpleNamespace(
        scheduled_spec_decode_tokens={
            key: list(value) for key, value in scheduled.items()
        },
        num_invalid_spec_tokens=dict(invalid) if invalid else None,
    )

    def record(resolved):
        try:
            _record_vllm_worker_spec_decode_output(worker, scheduler_output, resolved)
        except Exception as exc:  # noqa: BLE001
            if not getattr(worker, "_speco_acceptance_record_warned", False):
                worker._speco_acceptance_record_warned = True
                logger.warning(
                    "[speco acceptance] cannot record resolved output: %s", exc
                )

    get_output = getattr(output, "get_output", None)
    if callable(get_output):
        # Keep the exact AsyncModelRunnerOutput instance/type. The executor's
        # output thread calls this later, after enqueueing, at its normal wait.
        def observed_get_output():
            resolved = get_output()
            record(resolved)
            return resolved

        output.get_output = observed_get_output
    else:
        record(output)
    return output


def _rollout_name(config: Any) -> str | None:
    return _get_nested(
        config, ("actor_rollout_ref", "rollout", "name"), None
    ) or _get_nested(config, ("rollout", "name"), None)


def _drafter_config_from_config(config: Any) -> dict[str, Any]:
    drafter = _get_nested(config, ("actor_rollout_ref", "rollout", "drafter"), None)
    if drafter is None:
        drafter = _get_nested(config, ("rollout", "drafter"), {})
    drafter = _plain_container(drafter) or {}
    return drafter if isinstance(drafter, dict) else {}


def _rollout_config_from_config(config: Any) -> Any:
    return _get_nested(config, ("actor_rollout_ref", "rollout"), None) or _get_nested(
        config, ("rollout",), None
    )


def _use_vllm_v2_model_runner_hint() -> bool:
    """Return whether the native vLLM V2 model runner was selected explicitly."""

    raw = os.getenv("VLLM_USE_V2_MODEL_RUNNER")
    if raw is None:
        return False
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "on", "yes", "y"}:
        return True
    if normalized in {"0", "false", "off", "no", "n", ""}:
        return False
    raise ValueError(f"VLLM_USE_V2_MODEL_RUNNER must be a boolean value; got {raw!r}")


def _speculative_method_from_drafter(drafter_cfg: dict[str, Any]) -> str:
    algorithm = _drafter_algorithm(drafter_cfg)
    if algorithm == "DSPINE":
        # The engine dispatches on DSpineDraftModel within its DFlash route.
        return "dflash"
    if algorithm == "PEAGLE":
        # P-EAGLE trains against vLLM's parallel-drafting runtime (speculators
        # PR #480). This overlay wires the training path; enabling vLLM rollout
        # requires that runtime, which is not asserted here yet.
        raise ValueError(
            "P-EAGLE vLLM rollout requires the parallel-drafting runtime and is not wired in this overlay yet; "
            "keep actor_rollout_ref.rollout.drafter.enable=false (train the drafter, serve separately)."
        )
    if algorithm == "DOMINO":
        # Domino is a DFlash variant, not an engine-level method: engines expose it as
        # "dflash" and enable the causal correction head (prefix_gru + embed_proj) from
        # the checkpoint's dflash_config.projector_type="domino" (vllm-project/vllm#48241,
        # sgl-project/sglang#31328). DOMINO is never a valid engine algorithm string, so
        # fail loud and point at DFLASH.
        raise ValueError(
            "DOMINO is not an engine-level speculative algorithm; Domino is served as a DFlash "
            "projector sub-mode. Set actor_rollout_ref.rollout.drafter.speculative_algorithm=DFLASH "
            "for the rollout/serve path; the trained checkpoint's dflash_config.projector_type=domino "
            "enables the Domino correction head on engines that support it, keeping DOMINO for "
            "drafter training."
        )
    if algorithm == "DFLASH2":
        # DFlash2 is a DFlash variant, not an engine-level method: vLLM runs it
        # through the DFlash proposer (method="dflash") and picks the DFlash2 draft
        # class (dynamic convolutions + candidate selector, vllm-project/vllm#52816,
        # first released in v0.28.0) from the checkpoint's ``DFlash2DraftModel``
        # architecture. DFLASH2 itself is never a valid vLLM method string, so map
        # it here; the checkpoint contract is enforced by
        # ``_validate_vllm_dflash_drafter_config`` and the engine capability by
        # ``_assert_vllm_supports_dflash2``.
        return "dflash"
    if algorithm == "LILICORR":
        # LiLiCorr is a DFlash variant, not an engine-level method: vLLM runs it
        # through the DFlash proposer (method="dflash") and dispatches on the
        # checkpoint architecture ``LiLiCorrDraftModel`` to
        # ``vllm/v1/worker/gpu/spec_decode/lilicorr`` (the same shape DFlash2
        # uses). LILICORR is never a valid method string. The engine requires
        # enforce_eager, the full vocab and greedy drafts.
        return "dflash"
    if algorithm == "DSPARK":
        # MRV1 served DSpark through a DFlash compatibility alias. MRV2 owns a
        # native DSpark speculator and must keep method=dspark so the Markov
        # proposal path is not silently replaced.
        if _is_vllm_ascend_runtime_hint() and not _use_vllm_v2_model_runner_hint():
            return "dflash"
        return "dspark"

    method_map = {
        # EAGLE-1 and EAGLE-2 share vLLM's native EAGLE draft (method="eagle");
        # EAGLE-2 is a dynamic-tree decoding policy over the same draft head.
        "EAGLE1": "eagle",
        "EAGLE2": "eagle",
        "EAGLE3": "eagle3",
        "DFLASH": "dflash",
        "DRAFT": "draft_model",
        "DRAFT_MODEL": "draft_model",
        "MTP": "mtp",
    }
    if algorithm not in method_map:
        raise ValueError(
            f"Unsupported SPECO speculative_algorithm for vLLM: {algorithm}"
        )
    return method_map[algorithm]


def _should_force_eager(drafter_cfg: dict[str, Any]) -> bool:
    explicit = _first_present(
        _get_nested(drafter_cfg, ("vllm", "enforce_eager"), None),
        _get_nested(drafter_cfg, ("vllm", "force_eager"), None),
        _get_nested(drafter_cfg, ("training", "draft_update_enforce_eager"), None),
    )
    if explicit is not None:
        return bool(_bool_or_none(explicit))
    if _drafter_algorithm(drafter_cfg) == "LILICORR":
        # LiLiCorr's speculator uses a custom tree-attention path that does not
        # support CUDA graph / piecewise compilation on either vllm-ascend or
        # the GPU vLLM path, so opt out by default on all runtimes.
        return True
    return False


# Acceptance settings that break the exact target-distribution guarantee RL relies
# on. greedy DRAFT sampling is lossless (a one-hot proposal fed into rejection
# sampling); only ACCEPTANCE-relaxing knobs are listed here. This is a best-effort
# denylist of the lossy modes we can name confidently, NOT a proof of losslessness --
# it fails closed on the known silent-degradation paths (config overrides via
# drafter.vllm.speculative_config_overrides or engine_kwargs.vllm.speculative_config).
_LOSSY_VLLM_ACCEPTANCE_CHECKS = (
    (
        "acceptance_method",
        lambda v: str(v).strip().lower() == "typical_acceptance_sampler",
        "typical_acceptance_sampler trades exactness for speed",
    ),
    (
        "spec_decoding_acceptance_method",
        lambda v: str(v).strip().lower() == "typical_acceptance_sampler",
        "typical_acceptance_sampler trades exactness for speed",
    ),
    (
        "rejection_sample_method",
        lambda v: str(v).strip().lower() == "synthetic",
        "synthetic acceptance does not sample from the corrected residual distribution",
    ),
    (
        "posterior_threshold",
        lambda v: v is not None and float(v) > 0.0,
        "a nonzero posterior_threshold enables typical/Medusa relaxed acceptance",
    ),
    (
        "posterior_alpha",
        lambda v: v is not None and float(v) > 0.0,
        "a nonzero posterior_alpha enables typical/Medusa relaxed acceptance",
    ),
)


def assert_lossless_vllm_speculative_config(config: Any, *, allow_lossy: bool) -> None:
    """Fail closed on known-lossy vLLM speculative acceptance settings.

    RL rollout under speculative decoding is only unbiased when the verifier samples
    exactly from the target policy. SPECO recomputes PPO's ``old_log_probs`` as the
    target logprob with no importance-sampling correction, so a relaxed acceptance
    method silently miscalibrates the PPO ratio (uncorrected off-policy bias). This
    turns that implicit assumption into an enforced contract for the acceptance modes
    we can name; set ``allow_lossy`` to opt in knowingly.
    """
    if allow_lossy or not isinstance(config, dict):
        return
    offenders = []
    for key, is_lossy, why in _LOSSY_VLLM_ACCEPTANCE_CHECKS:
        if key not in config:
            continue
        try:
            lossy = bool(is_lossy(config[key]))
        except (TypeError, ValueError):
            lossy = False
        if lossy:
            offenders.append(f"{key}={config[key]!r} ({why})")
    if offenders:
        raise ValueError(
            "SPECO refuses a lossy speculative-decoding config that would break the "
            "target-distribution guarantee RL relies on: " + "; ".join(offenders) + ". "
            "The generated tokens would no longer be exactly sampled from the target policy, so "
            "PPO's old_log_probs (recomputed as the target logprob, with no importance-sampling "
            "correction) would be miscalibrated. Set "
            "actor_rollout_ref.rollout.drafter.vllm.allow_lossy_speculative_sampling=true to opt in knowingly."
        )


def _dspark_dynamic_spec_config_from_rollout(
    rollout_cfg: Any,
) -> dict[str, Any] | None:
    """Return the validated DSpark dynamic-spec config, or ``None`` if unused.

    The dynamic (confidence-threshold) verify-budget path added by
    vllm-ascend#13216 is registered under the native ``dspark`` method on the V1
    model runner, rather than the legacy Ascend ``dflash`` alias used by static
    DSpark. It is opt-in through
    ``rollout.engine_kwargs.vllm.additional_config.dynamic_spec_config``.
    """

    dynamic_config = _get_nested(
        rollout_cfg,
        (
            "engine_kwargs",
            "vllm",
            "additional_config",
            "dynamic_spec_config",
        ),
        None,
    )
    if dynamic_config is None:
        return None
    dynamic_config = _plain_container(dynamic_config)
    if not isinstance(dynamic_config, dict):
        raise TypeError(
            "rollout.engine_kwargs.vllm.additional_config.dynamic_spec_config "
            "must be a mapping"
        )
    method = dynamic_config.get("method")
    if method is None or str(method).strip() == "":
        return None
    if str(method).strip().lower() != "dspark":
        raise ValueError(
            "vLLM-Ascend dynamic speculative decoding currently supports only "
            "dynamic_spec_config.method=dspark"
        )
    method_params = dynamic_config.get("method_params") or {}
    if not isinstance(method_params, dict):
        raise TypeError("dynamic_spec_config.method_params must be a mapping")
    for key in ("initial_verify_budget_per_req", "budget_update_interval"):
        value = method_params.get(key)
        if value is not None and _positive_int_or_none(value) is None:
            raise ValueError(
                f"dynamic_spec_config.method_params.{key} must be positive"
            )
    threshold = method_params.get("budget_threshold")
    if threshold is not None:
        try:
            threshold_value = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "dynamic_spec_config.method_params.budget_threshold must be a number"
            ) from exc
        if not 0.0 <= threshold_value <= 1.0:
            raise ValueError(
                "dynamic_spec_config.method_params.budget_threshold must be in [0, 1]"
            )
    return dynamic_config


def _dspine_spec(drafter, rollout, path):
    """Constrain launch to the Ascend eager proposer and full-snapshot receiver."""
    checkpoint = _load_vllm_dflash_drafter_config(path) or {}
    if not isinstance(checkpoint, dict):
        raise ValueError("DSpine config.json must be a JSON object.")
    block = checkpoint.get("block_size")
    bridge = _get_nested(checkpoint, ("dflash_config", "selected_prefix_code_bridge"))
    weights_path = os.path.join(path, "model.safetensors")
    if (
        checkpoint.get("architectures") != ["DSpineDraftModel"]
        or type(block) is not int
        or block != 16
        or not isinstance(bridge, dict)
        or not bridge
        or not os.path.isfile(weights_path)
        or os.path.getsize(weights_path) == 0
    ):
        raise ValueError(
            "DSpine requires a local b16 DSpineDraftModel checkpoint with a bridge and nonempty model.safetensors."
        )
    width = _get_nested(drafter, ("rollout", "spec_verify_tokens"))
    if type(width) is not int or width != block - 1:
        raise ValueError(
            f"DSpine requires spec_verify_tokens={block - 1} (block_size minus the anchor)."
        )
    options = drafter.get("vllm") or {}
    tp = options.get("draft_tensor_parallel_size")
    eager = options.get("enforce_eager")
    if (
        options.get("draft_sample_method", "greedy") != "greedy"
        or options.get("speculative_config_overrides")
        or (tp is not None and (type(tp) is not int or tp != 1))
        or options.get("max_model_len") is not None
        or (eager is not None and eager is not True)
    ):
        raise ValueError(
            "DSpine requires greedy proposals, eager TP=1 and the built-in verification configuration."
        )
    if _use_vllm_v2_model_runner_hint():
        raise ValueError("This Ascend DSpine receiver requires model runner V1.")
    training = drafter.get("training") or {}
    if _get_nested(training, ("scheduler", "execution", "strategy"), "sync") != "sync":
        raise ValueError("DSpine requires synchronous rollout scheduling.")
    if drafter.get("enable_drafter_training"):
        if training.get("publish_async") or training.get(
            "publish_trainable_only_export"
        ):
            raise ValueError("DSpine requires synchronous full-checkpoint publication.")
        if not training.get("collect_hidden_states_from_old_logprob"):
            raise ValueError(
                "DSpine requires collect_hidden_states_from_old_logprob=true."
            )
    if rollout is not None:
        required = {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "data_parallel_size": 1,
            "dtype": "bfloat16",
            "quantization": None,
            "enforce_eager": True,
            "load_format": "auto",
            "free_cache_engine": False,
            "enable_sleep_mode": False,
            "enable_prefix_caching": False,
        }
        engine = _get_nested(rollout, ("engine_kwargs", "vllm"), {}) or {}
        from verl_speco.dspine_config import _require_value

        for key, expected in required.items():
            engine_key = key.replace("_model_parallel_size", "_parallel_size")
            _require_value(key, _get_nested(rollout, (key,)), expected)
            _require_value(
                f"{key} (engine_kwargs.vllm.{engine_key})",
                _get_nested(engine, (engine_key,), expected),
                expected,
            )
        if _get_nested(rollout, ("mtp", "enable")) and _get_nested(
            rollout, ("mtp", "enable_rollout")
        ):
            raise ValueError("Disable MTP when selecting DSpine.")
    return {
        "method": "dflash",
        "model": path,
        "num_speculative_tokens": width,
        "draft_sample_method": "greedy",
    }


def _is_dspine_worker(worker):
    architectures = _get_nested(
        worker,
        (
            "vllm_config",
            "speculative_config",
            "draft_model_config",
            "hf_config",
            "architectures",
        ),
    )
    return (
        "DSpineDraftModel" in (architectures or ())
        or _drafter_algorithm(_load_env_drafter_config()) == "DSPINE"
    )


def _configure_initial_weights(server, drafter):
    server._speco_ascend_dspine_rl = bool(
        drafter.get("enable") and _drafter_algorithm(drafter) == "DSPINE"
    )
    if server._speco_ascend_dspine_rl:
        if _get_nested(server, ("rollout_mode", "value")) != "hybrid":
            raise ValueError("DSpine requires a synchronous hybrid rollout replica.")
        # load_format=auto has populated the full bridge already. The generic
        # DFlash reload path cannot reconstruct the serial lookup tables.
        server._speco_initial_draft_weights_required = False
    else:
        server._speco_initial_draft_weights_required = bool(
            drafter.get("enable")
            and _speculative_method_from_drafter(drafter) in {"dflash", "dspark"}
        )
    server._speco_initial_draft_weights_ready = False
    server._speco_initial_draft_weights_lock = None


def build_vllm_speculative_config_from_drafter(
    drafter_cfg: dict[str, Any],
    rollout_cfg: Any = None,
) -> dict[str, Any]:
    """Build a vLLM ``speculative_config`` from SPECO drafter config."""

    if not bool(drafter_cfg.get("enable")):
        return {}

    algorithm = _drafter_algorithm(drafter_cfg)
    dynamic_spec_config = _dspark_dynamic_spec_config_from_rollout(rollout_cfg)
    if dynamic_spec_config is not None and algorithm != "DSPARK":
        raise ValueError(
            "dynamic_spec_config.method=dspark requires "
            "drafter.speculative_algorithm=DSPARK"
        )
    method = _speculative_method_from_drafter(drafter_cfg)
    if dynamic_spec_config is not None:
        # Static DSpark keeps the legacy Ascend dflash alias for older runtimes.
        # The dynamic pipeline added by vllm-ascend#13216 is registered under the
        # native dspark method and consumes confidence-head outputs.
        method = "dspark"
    spec_model_path = _first_present(
        drafter_cfg.get("model_path"),
        drafter_cfg.get("checkpoint_path"),
        _get_nested(drafter_cfg, ("spec_model", "path"), None),
        _get_nested(drafter_cfg, ("model", "path"), None),
        drafter_cfg.get("spec_model_path"),
    )
    if (
        method in {"eagle", "eagle3", "draft_model", "dflash", "dspark"}
        and spec_model_path is None
    ):
        raise ValueError(
            "actor_rollout_ref.rollout.drafter.model_path is required for vLLM speculative decoding"
        )

    if algorithm == "DSPINE":
        return _dspine_spec(drafter_cfg, rollout_cfg, spec_model_path)

    rollout_drafter_cfg = drafter_cfg.get("rollout") or {}
    if method in ("dflash", "dspark"):
        num_speculative_tokens = _positive_int_or_none(
            rollout_drafter_cfg.get("spec_verify_tokens")
        )
        if num_speculative_tokens is None:
            raise ValueError(
                "actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens "
                f"must be positive for vLLM {method.upper()} speculative decoding"
            )
        drafter_checkpoint_config = _load_vllm_dflash_drafter_config(spec_model_path)
        if algorithm == "LILICORR":
            _validate_vllm_lilicorr_drafter_config(
                spec_model_path,
                config=drafter_checkpoint_config,
                num_speculative_tokens=num_speculative_tokens,
            )
        elif method == "dflash" or algorithm == "DSPARK":
            _validate_vllm_dflash_drafter_config(
                spec_model_path,
                algorithm=algorithm,
                config=drafter_checkpoint_config,
                num_speculative_tokens=num_speculative_tokens,
            )
        if dynamic_spec_config is not None and not _dspark_confidence_head_enabled(
            drafter_checkpoint_config
        ):
            # The dynamic verify budget is driven by the confidence head; an
            # engine started from a checkpoint that does not declare one cannot
            # consume the trained head and would silently ignore the budget.
            raise ValueError(
                "dynamic_spec_config.method=dspark requires a drafter checkpoint "
                "that declares a confidence head (enable_confidence_head=true or "
                f"confidence_head_alpha>0); got model_path={spec_model_path}. Train "
                "and export the confidence head first (see "
                "examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_vllm_npu.sh)."
            )
        if algorithm == "DFLASH2":
            _assert_vllm_supports_dflash2()
            _validate_vllm_dflash2_block_size(
                drafter_checkpoint_config,
                drafter_cfg,
                num_speculative_tokens,
            )
    else:
        num_speculative_tokens = _positive_int_or_none(
            _first_present(
                rollout_drafter_cfg.get("spec_steps"),
                rollout_drafter_cfg.get("spec_verify_tokens"),
                drafter_cfg.get("num_speculative_tokens"),
            )
        )
        if num_speculative_tokens is None:
            raise ValueError(
                "actor_rollout_ref.rollout.drafter.rollout.spec_steps or spec_verify_tokens "
                "must be positive for vLLM speculative decoding"
            )

    vllm_cfg = drafter_cfg.get("vllm") or {}
    draft_sample_method = (
        str(vllm_cfg.get("draft_sample_method", "greedy") or "greedy").strip().lower()
    )
    if draft_sample_method not in {"greedy", "probabilistic"}:
        raise ValueError(
            "drafter.vllm.draft_sample_method must be 'greedy' or "
            f"'probabilistic', got {draft_sample_method!r}"
        )
    speculative_config: dict[str, Any] = {
        "method": method,
        "num_speculative_tokens": num_speculative_tokens,
        "draft_sample_method": draft_sample_method,
    }
    if method == "dspark":
        # verl launches the target model with load_format=dummy because actor
        # weights are published after vLLM starts. The draft model is a
        # separate checkpoint and must not inherit that target load policy.
        speculative_config["draft_load_config"] = {"load_format": "auto"}
    if spec_model_path is not None:
        speculative_config["model"] = spec_model_path

    draft_tp = _positive_int_or_none(
        _first_present(
            vllm_cfg.get("draft_tensor_parallel_size"),
            drafter_cfg.get("draft_tensor_parallel_size"),
        )
    )
    if draft_tp is not None:
        speculative_config["draft_tensor_parallel_size"] = draft_tp

    max_model_len = _positive_int_or_none(
        _first_present(vllm_cfg.get("max_model_len"), drafter_cfg.get("max_model_len"))
    )
    if max_model_len is not None:
        speculative_config["max_model_len"] = max_model_len

    if _should_force_eager(drafter_cfg):
        speculative_config["enforce_eager"] = True

    # Keep draft sampling greedy by default. Probability-overlap objectives can
    # opt into probabilistic proposals explicitly through the stable config key
    # above (or through low-level speculative_config_overrides).

    overrides = vllm_cfg.get("speculative_config_overrides") or {}
    if not isinstance(overrides, dict):
        raise TypeError(
            "drafter.vllm.speculative_config_overrides must be a mapping when provided"
        )
    canonical_speculative_config = dict(speculative_config)
    speculative_config.update(_plain_container(overrides))
    if dynamic_spec_config is not None and speculative_config.get("method") != "dspark":
        raise ValueError(
            "dynamic_spec_config.method=dspark requires speculative_config.method=dspark"
        )
    if (
        algorithm == "DSPARK"
        and _is_vllm_ascend_runtime_hint()
        and _use_vllm_v2_model_runner_hint()
    ):
        for field_name in (
            "method",
            "model",
            "num_speculative_tokens",
            "draft_sample_method",
            "draft_load_config",
        ):
            expected = canonical_speculative_config.get(field_name)
            actual = speculative_config.get(field_name)
            if actual != expected:
                raise ValueError(
                    "The MRV2 native DSpark contract does not allow "
                    "drafter.vllm.speculative_config_overrides to replace "
                    f"canonical {field_name}={expected!r}; got {actual!r}. "
                    "Change the corresponding SpeCo drafter field instead."
                )
    assert_lossless_vllm_speculative_config(
        speculative_config,
        allow_lossy=bool(
            _bool_or_none(vllm_cfg.get("allow_lossy_speculative_sampling", False))
        ),
    )
    _validate_final_vllm_lilicorr_config(drafter_cfg, speculative_config)
    return speculative_config


def _merge_speculative_config(
    existing: Any, injected: dict[str, Any]
) -> dict[str, Any]:
    if existing in (None, ""):
        return dict(injected)
    if isinstance(existing, str):
        existing = json.loads(existing)
    existing = _plain_container(existing)
    if not isinstance(existing, dict):
        raise TypeError(
            "rollout.engine_kwargs.vllm.speculative_config must be a mapping for SPECO merge"
        )
    merged = dict(injected)
    merged.update(existing)
    return merged


def _enforce_mrv2_dspark_runtime_contract(
    generated_speculative_config: dict[str, Any],
    final_speculative_config: dict[str, Any],
) -> None:
    """Reject engine-level overrides that change native MRV2 DSpark semantics."""

    if not (
        _is_vllm_ascend_runtime_hint()
        and _use_vllm_v2_model_runner_hint()
        and generated_speculative_config.get("method") == "dspark"
    ):
        return
    for field_name in (
        "method",
        "model",
        "num_speculative_tokens",
        "draft_sample_method",
        "draft_load_config",
    ):
        expected = generated_speculative_config.get(field_name)
        actual = final_speculative_config.get(field_name)
        if actual != expected:
            raise ValueError(
                "The MRV2 native DSpark contract requires the final speculative "
                f"config to preserve generated {field_name}={expected!r}; "
                f"got {actual!r}. Override the SpeCo drafter configuration itself "
                "instead of engine_kwargs.vllm.speculative_config."
            )


def _enforce_specopd_proposal_width(drafter_cfg, rollout_cfg, final_speculative_config):
    if not spec_opd_enabled(drafter_cfg.get("training", {})):
        return
    from verl_speco.specopd_config import SpecOPDConfig

    spec = SpecOPDConfig.from_drafter(
        drafter_cfg, rollout_temperature=_get_nested(rollout_cfg, ("temperature",), 1.0)
    )
    actual = final_speculative_config.get("num_speculative_tokens")
    if actual != spec.proposal_width:
        raise ValueError(
            "SpecOPD final num_speculative_tokens must match resolved "
            f"proposal_width={spec.proposal_width}; got {actual!r}. "
            "Change the SpeCo drafter configuration instead of "
            "engine_kwargs.vllm.speculative_config."
        )


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _float_env_or_default(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return default


def _get_vllm_spec_decode_logger():
    try:
        from vllm.logger import init_logger

        spec_logger = init_logger("vllm.spec_decode.acceptance")
    except Exception:  # noqa: BLE001
        spec_logger = logging.getLogger("vllm.spec_decode.acceptance")

    level_name = os.getenv("VLLM_LOGGING_LEVEL")
    if level_name:
        try:
            spec_logger.setLevel(level_name.upper())
        except ValueError:
            pass
    return spec_logger


def _is_vllm_ascend_runtime_hint() -> bool:
    env_hints = (
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_VISIBLE_DEVICES",
        "NPU_VISIBLE_DEVICES",
        "ASCEND_HOME_PATH",
    )
    if any(os.getenv(name) for name in env_hints):
        return True
    if str(os.getenv("VLLM_TARGET_DEVICE", "")).strip().lower() == "npu":
        return True
    if "ascend" in str(os.getenv("VLLM_PLATFORM", "")).strip().lower():
        return True

    try:
        from verl.utils.device import get_device_name

        if str(get_device_name()).lower() == "npu":
            return True
    except Exception:  # noqa: BLE001
        pass

    try:
        from vllm.platforms import current_platform

        return (
            str(
                _first_present(
                    getattr(current_platform, "device_type", None),
                    getattr(current_platform, "device_name", None),
                )
            ).lower()
            == "npu"
        )
    except Exception:  # noqa: BLE001
        return "vllm_ascend" in sys.modules and "torch_npu" in sys.modules


def _maybe_apply_vllm_ascend_global_patch() -> bool:
    patch_transformers_attention_layer_type_constants()
    if not _is_vllm_ascend_runtime_hint():
        return False
    try:
        from vllm_ascend.utils import adapt_patch
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to import vLLM-Ascend global patch hook: %s", exc)
        return False

    try:
        adapt_patch(is_global_patch=True)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to apply vLLM-Ascend global patch hook: %s", exc)
        return False
    return True


def patch_transformers_attention_layer_type_constants() -> bool:
    """Provide the attention layer type aliases expected by mixed vLLM builds."""

    try:
        from transformers import configuration_utils
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Unable to install transformers attention layer type compat: %s", exc
        )
        return False

    has_v5_name = hasattr(configuration_utils, "ALLOWED_ATTENTION_LAYER_TYPES")
    has_v4_name = hasattr(configuration_utils, "ALLOWED_LAYER_TYPES")
    if has_v5_name and has_v4_name:
        return False

    existing = None
    if has_v5_name:
        existing = getattr(configuration_utils, "ALLOWED_ATTENTION_LAYER_TYPES", None)
    elif has_v4_name:
        existing = getattr(configuration_utils, "ALLOWED_LAYER_TYPES", None)

    try:
        allowed_layer_types = (
            tuple(existing)
            if existing is not None
            else _TRANSFORMERS_ATTENTION_LAYER_TYPES_FALLBACK
        )
    except TypeError:
        allowed_layer_types = _TRANSFORMERS_ATTENTION_LAYER_TYPES_FALLBACK
    if not allowed_layer_types:
        allowed_layer_types = _TRANSFORMERS_ATTENTION_LAYER_TYPES_FALLBACK

    patched_names = []
    if not has_v5_name:
        configuration_utils.ALLOWED_ATTENTION_LAYER_TYPES = allowed_layer_types
        patched_names.append("ALLOWED_ATTENTION_LAYER_TYPES")
    if not has_v4_name:
        configuration_utils.ALLOWED_LAYER_TYPES = allowed_layer_types
        patched_names.append("ALLOWED_LAYER_TYPES")

    logger.warning(
        "[speco vllm compat] patched transformers.configuration_utils missing %s for vLLM import",
        ", ".join(patched_names),
    )
    return True


# Ray imports this module to deserialize SpecoVLLMHttpServer before the normal
# worker runtime hooks run. Install both import guards before any top-level
# verl/vLLM import below, including Worker_TP extension class resolution.
patch_transformers_attention_layer_type_constants()
install_verl_npu_vllm_import_compat()


# Drafter params that a served DSpark model may not expose.  A served
# Qwen3DSparkModel registers the confidence head only when the drafter config
# declares one (``enable_confidence_head=true``) and the checkpoint carries
# ``confidence_head.proj.{weight,bias}``; vLLM's load_weights() keeps and loads
# the head when the checkpoint includes it, and drops it otherwise.  Publishing
# a trained head into a served model that does not register it raises on the
# unknown module.
#
# This is a *candidate* list, not an unconditional skip: a backend that DOES
# register the parameter (current vLLM/vllm-ascend do register the confidence
# head, vllm-ascend#13216/#15098) must keep receiving the published tensors, or
# the head would silently stall at its initial values.  Callers must
# additionally confirm the resolved model lacks the parameter before skipping.
_DSPARK_INFERENCE_ONLY_SKIPPED = ("confidence_head",)


def _is_inference_only_skipped_dspark_param(name: str) -> bool:
    return any(marker in name for marker in _DSPARK_INFERENCE_ONLY_SKIPPED)


def _is_dspark_hf_config(hf_config: Any) -> bool:
    architectures = _get_nested(hf_config, ("architectures",), None) or []
    if isinstance(architectures, str):
        architectures = [architectures]
    architecture_names = {str(name).replace("DFlash", "", 1) for name in architectures}
    return bool(
        _has_config_field(hf_config, "markov_head_type")
        or _has_config_field(hf_config, "dspark_config")
        or architecture_names.intersection(_DSPARK_VLLM_ARCHITECTURES)
    )


def _ensure_dspark_dflash_aliases(hf_config: Any) -> bool:
    """Make DSpark HF config consumable by vLLM's DFlash draft model."""

    if not _is_dspark_hf_config(hf_config):
        return False

    target_layer_ids = _int_list_or_none(
        _first_present(
            _get_nested(hf_config, ("target_layer_ids",), None),
            _get_nested(hf_config, ("dflash_config", "target_layer_ids"), None),
            _get_nested(hf_config, ("dspark_config", "target_layer_ids"), None),
        ),
        "DSpark target_layer_ids",
    )
    if target_layer_ids is None:
        return False

    changed = False
    dflash_config = _get_nested(hf_config, ("dflash_config",), None)
    if dflash_config is None:
        dflash_config = {}
        _set_child(hf_config, "dflash_config", dflash_config)
        changed = True
    if _get_nested(dflash_config, ("target_layer_ids",), None) is None:
        _set_child(dflash_config, "target_layer_ids", target_layer_ids)
        changed = True
    if _get_nested(dflash_config, ("mask_token_id",), None) is None:
        mask_token_id = _get_nested(hf_config, ("mask_token_id",), None)
        if mask_token_id is not None:
            _set_child(dflash_config, "mask_token_id", mask_token_id)
            changed = True

    if _get_nested(hf_config, ("eagle_aux_hidden_state_layer_ids",), None) is None:
        _set_child(
            hf_config,
            "eagle_aux_hidden_state_layer_ids",
            [layer_id + 1 for layer_id in target_layer_ids],
        )
        changed = True
    return changed


def _dspark_hf_config_from_vllm_config(vllm_config: Any) -> Any:
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    draft_model_cfg = (
        getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    )
    return getattr(draft_model_cfg, "hf_config", None)


def _dspark_hf_config_from_proposer(proposer: Any) -> Any:
    draft_model_cfg = getattr(proposer, "draft_model_config", None)
    if draft_model_cfg is not None:
        hf_config = getattr(draft_model_cfg, "hf_config", None)
        if hf_config is not None:
            return hf_config
    spec_cfg = getattr(proposer, "speculative_config", None)
    draft_model_cfg = (
        getattr(spec_cfg, "draft_model_config", None) if spec_cfg is not None else None
    )
    return getattr(draft_model_cfg, "hf_config", None)


def _patch_vllm_dspark_parallel_token() -> bool:
    try:
        from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM DSpark parallel-token patch: %s", exc)
        return False

    current = getattr(SpecDecodeBaseProposer, "_init_parallel_drafting_params", None)
    if not callable(current):
        return False
    if getattr(current, "_speco_dspark_parallel_token", False):
        return True

    def patched_init_parallel_drafting_params(self):
        model_hf_config = self.draft_model_config.hf_config
        if _is_dspark_hf_config(model_hf_config):
            _ensure_dspark_dflash_aliases(model_hf_config)
            mask_token_id = _get_nested(model_hf_config, ("mask_token_id",), None)
            if mask_token_id is not None:
                self.parallel_drafting_token_id = int(mask_token_id)
                return
        current(self)

    setattr(patched_init_parallel_drafting_params, "_speco_dspark_parallel_token", True)
    setattr(
        patched_init_parallel_drafting_params,
        "_speco_original_init_parallel_drafting_params",
        current,
    )
    SpecDecodeBaseProposer._init_parallel_drafting_params = (
        patched_init_parallel_drafting_params
    )
    return True


def _dspark_confidence_head_enabled(hf_config: Any) -> bool:
    """Return whether a DSpark checkpoint declares a confidence head.

    The engine must register the head exactly when the checkpoint carries one,
    so a hot-published head is loaded and a head-less checkpoint does not get a
    phantom parameter. Older checkpoints may only record ``confidence_head_alpha``.
    """

    if hf_config is None:
        return False
    enabled = _get_nested(hf_config, ("enable_confidence_head",), None)
    if enabled is not None:
        resolved = _bool_or_none(enabled)
        return bool(resolved)
    alpha = _get_nested(hf_config, ("confidence_head_alpha",), None)
    try:
        return alpha is not None and float(alpha) > 0.0
    except (TypeError, ValueError):
        return False


def _patch_vllm_dspark_qwen3_heads() -> bool:
    try:
        import torch
        from torch import nn
        from vllm.model_executor.layers.linear import ReplicatedLinear
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )
        from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM DSpark Qwen3 head patch: %s", exc)
        return False

    class DSparkConfidenceHead(nn.Module):
        def __init__(self, vllm_config: Any, prefix: str) -> None:
            super().__init__()
            config = vllm_config.model_config.hf_config
            rank = int(
                getattr(
                    config, "markov_rank", getattr(config, "dspark_markov_rank", 256)
                )
            )
            self.with_markov = bool(
                getattr(config, "confidence_head_with_markov", True)
            )
            input_dim = int(config.hidden_size) + (rank if self.with_markov else 0)
            self.proj = ReplicatedLinear(
                input_dim,
                1,
                bias=True,
                params_dtype=torch.float32,
                quant_config=None,
                prefix=f"{prefix}.proj",
            )

        def forward(self, hidden_states: Any, markov_embeds: Any = None) -> Any:
            if self.with_markov:
                if markov_embeds is None:
                    raise ValueError(
                        "DSpark confidence head expects Markov embeddings when "
                        "confidence_head_with_markov=True"
                    )
                x = torch.cat([hidden_states, markov_embeds], dim=-1)
            else:
                x = hidden_states
            confidence, _ = self.proj(x.float())
            return confidence.squeeze(-1)

    class DSparkMarkovHead(nn.Module):
        def __init__(self, vllm_config: Any, prefix: str) -> None:
            super().__init__()
            config = vllm_config.model_config.hf_config
            rank = int(
                getattr(
                    config, "markov_rank", getattr(config, "dspark_markov_rank", 256)
                )
            )
            self.markov_w1 = VocabParallelEmbedding(
                config.vocab_size,
                rank,
                prefix=f"{prefix}.markov_w1",
            )
            self.markov_w2 = ParallelLMHead(
                config.vocab_size,
                rank,
                params_dtype=torch.float32,
                org_num_embeddings=config.vocab_size,
                prefix=f"{prefix}.markov_w2",
            )
            self.logits_processor = LogitsProcessor(config.vocab_size)

        def forward(self, token_ids: Any) -> tuple[Any, Any]:
            embeds = self.markov_w1(token_ids)
            logits = self.logits_processor(
                self.markov_w2,
                embeds.view(-1, embeds.shape[-1]).float(),
            )
            return logits.view(*embeds.shape[:-1], -1), embeds

    current = getattr(DFlashQwen3Model, "__init__", None)
    if not callable(current):
        return False
    if getattr(current, "_speco_dspark_qwen3_heads", False):
        return True

    def patched_dflash_qwen3_init(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config")
        if vllm_config is None and args:
            vllm_config = args[0]
        prefix = kwargs.get("prefix", "")
        hf_config = _dspark_hf_config_from_vllm_config(vllm_config)
        is_dspark = _is_dspark_hf_config(hf_config)
        if is_dspark:
            _ensure_dspark_dflash_aliases(hf_config)

        current(self, *args, **kwargs)

        if is_dspark:
            if not hasattr(self, "markov_head"):
                self.markov_head = DSparkMarkovHead(
                    vllm_config, prefix=f"{prefix}.markov_head"
                )
            # Register the confidence head only for checkpoints that declare it,
            # matching the training-side topology so hot-published weights load
            # with the right shape. The markov-less topology is offline-only and
            # is rejected for online training by the trainer backend.
            if _dspark_confidence_head_enabled(hf_config) and not hasattr(
                self, "confidence_head"
            ):
                self.confidence_head = DSparkConfidenceHead(
                    vllm_config, prefix=f"{prefix}.confidence_head"
                )

    setattr(patched_dflash_qwen3_init, "_speco_dspark_qwen3_heads", True)
    setattr(patched_dflash_qwen3_init, "_speco_original_dflash_qwen3_init", current)
    DFlashQwen3Model.__init__ = patched_dflash_qwen3_init
    return True


def _import_vllm_ascend_dspark_patch() -> bool:
    try:
        import importlib

        importlib.import_module("vllm_ascend.patch.platform.patch_dspark_proposer")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to import vLLM-Ascend DSpark platform patch: %s", exc)
        return False
    return True


def _source_contains_all(obj: Any, markers: tuple[str, ...]) -> bool:
    if obj is None:
        return False
    try:
        import inspect

        source = inspect.getsource(obj)
    except (OSError, TypeError):
        return False
    return all(marker in source for marker in markers)


def _vllm_ascend_has_dspark_pr11153_k_query_runtime() -> bool:
    """Detect the latest PR #11153 DSpark layout in vLLM-Ascend.

    The current PR logic differs from the older fallback in two important ways:
    DSpark uses K query tokens per request instead of DFlash's K+1, and the
    vLLM-Ascend proposer samples the anchor position plus K-1 mask positions.
    """

    try:
        import vllm_ascend.spec_decode.dflash_proposer as dflash_module
        import vllm_ascend.spec_decode.llm_base_proposer as proposer_module
    except Exception:  # noqa: BLE001
        return False

    dflash_cls = getattr(dflash_module, "AscendDflashProposer", None)
    if dflash_cls is None:
        return False

    has_k_query_proposer = _source_contains_all(
        getattr(dflash_cls, "_num_query_per_req", None),
        (
            "self._is_dspark",
            "self.num_speculative_tokens",
            "1 + self.num_speculative_tokens",
        ),
    ) and _source_contains_all(
        getattr(dflash_cls, "set_inputs_first_pass", None),
        ("_num_query_per_req", "IS_DSPARK"),
    )
    if not has_k_query_proposer:
        return False

    for candidate in vars(proposer_module).values():
        if not isinstance(candidate, type) or "Proposer" not in candidate.__name__:
            continue
        method = getattr(candidate, "_run_merged_draft", None)
        if _source_contains_all(
            method,
            (
                "markov_head_type",
                "blk = self.num_speculative_tokens",
                "markov_head",
                "draft_token_ids[:, 1:]",
            ),
        ):
            return True
    return False


def patch_vllm_dspark_draft_load_config(
    dspark_utils_module: Any = None,
    dspark_speculator_module: Any = None,
) -> bool:
    """Make native DSpark honor its draft-specific weight load policy.

    verl intentionally starts the target vLLM model with ``load_format=dummy``
    and publishes actor weights afterwards. Upstream native DSpark currently
    copies the target ``VllmConfig`` without applying
    ``SpeculativeConfig.draft_load_config``. Consequently the draft checkpoint
    is also initialized with random weights. Temporarily swapping only the
    load config while the draft is constructed preserves the target startup
    contract and loads the real draft checkpoint.
    """

    if dspark_utils_module is None or dspark_speculator_module is None:
        try:
            from vllm.v1.worker.gpu.spec_decode.dspark import (
                speculator as imported_dspark_speculator_module,
            )
            from vllm.v1.worker.gpu.spec_decode.dspark import (
                utils as imported_dspark_utils_module,
            )

            dspark_speculator_module = imported_dspark_speculator_module
            dspark_utils_module = imported_dspark_utils_module
        except Exception as exc:  # noqa: BLE001
            logger.debug("Unable to install vLLM DSpark draft-load patch: %s", exc)
            return False

    current = getattr(dspark_utils_module, "load_dspark_model", None)
    if not callable(current):
        return False
    if getattr(current, "_speco_draft_load_config", False):
        dspark_speculator_module.load_dspark_model = current
        return True

    def load_dspark_model_with_draft_load_config(target_model, vllm_config):
        speculative_config = getattr(vllm_config, "speculative_config", None)
        draft_load_config = getattr(speculative_config, "draft_load_config", None)
        if draft_load_config is None:
            return current(target_model, vllm_config)

        target_load_config = getattr(vllm_config, "load_config", None)
        if draft_load_config is target_load_config:
            return current(target_model, vllm_config)

        logger.warning(
            "[speco dspark] loading draft checkpoint with draft_load_format=%s "
            "instead of target_load_format=%s",
            getattr(draft_load_config, "load_format", None),
            getattr(target_load_config, "load_format", None),
        )
        vllm_config.load_config = draft_load_config
        try:
            return current(target_model, vllm_config)
        finally:
            vllm_config.load_config = target_load_config

    setattr(
        load_dspark_model_with_draft_load_config,
        "_speco_draft_load_config",
        True,
    )
    setattr(
        load_dspark_model_with_draft_load_config,
        "_speco_original_load_dspark_model",
        current,
    )
    dspark_utils_module.load_dspark_model = load_dspark_model_with_draft_load_config
    # speculator imports the function by name, so patch its captured reference
    # as well as the defining module.
    dspark_speculator_module.load_dspark_model = (
        load_dspark_model_with_draft_load_config
    )
    return True


def patch_vllm_dspark_runtime() -> bool:
    """Install DSpark hooks for vLLM-Ascend PR #11153's K-query runtime."""

    global _VLLM_DSPARK_RUNTIME_PATCHED

    if _use_vllm_v2_model_runner_hint():
        # MRV2 owns a native DSpark speculator. Installing the MRV1 K-query
        # fallback would replace its model/runtime contract with the legacy
        # DFlash compatibility path.
        return False

    ascend_has_pr11153_k_query = _vllm_ascend_has_dspark_pr11153_k_query_runtime()
    if not ascend_has_pr11153_k_query:
        logger.debug(
            "vLLM-Ascend DSpark runtime does not match PR #11153's latest K-query "
            "layout; SpeCo will not install legacy DSpark fallback patches."
        )
        return False

    patched = bool(_VLLM_DSPARK_RUNTIME_PATCHED)
    patched = _import_vllm_ascend_dspark_patch() or patched
    patched = _patch_vllm_dspark_parallel_token() or patched
    patched = _patch_vllm_dspark_qwen3_heads() or patched
    if patched:
        _VLLM_DSPARK_RUNTIME_PATCHED = True
    return patched


def _record_vllm_spec_decode_acceptance(
    scheduler: Any,
    *,
    request_id: Any,
    num_draft_tokens: Any,
    num_accepted_tokens: Any,
    num_invalid_spec_tokens: Any,
) -> None:
    draft_tokens = _int_or_zero(num_draft_tokens)
    accepted = max(0, _int_or_zero(num_accepted_tokens))
    if draft_tokens <= 0:
        return
    if num_invalid_spec_tokens:
        draft_tokens -= _int_or_zero(num_invalid_spec_tokens.get(request_id, 0))
    if draft_tokens <= 0:
        return

    total_drafts = int(getattr(scheduler, "_speco_spec_decode_log_drafts", 0)) + 1
    total_accepted = (
        int(getattr(scheduler, "_speco_spec_decode_log_accepted", 0)) + accepted
    )
    scheduler._speco_spec_decode_log_drafts = total_drafts
    scheduler._speco_spec_decode_log_accepted = total_accepted

    cumulative_drafts = (
        int(getattr(scheduler, "_speco_spec_decode_total_drafts", 0)) + 1
    )
    scheduler._speco_spec_decode_total_drafts = cumulative_drafts
    scheduler._speco_spec_decode_total_accepted = int(
        getattr(scheduler, "_speco_spec_decode_total_accepted", 0)
    ) + min(accepted, draft_tokens)
    scheduler._speco_spec_decode_total_draft_tokens = (
        int(getattr(scheduler, "_speco_spec_decode_total_draft_tokens", 0))
        + draft_tokens
    )
    # ``disable_log_stats`` controls vLLM's periodic log output, not trainer
    # metrics. The worker output observer publishes these cumulative counts
    # after recording the entire model batch, independently of this flag.
    if not getattr(scheduler, "log_stats", True):
        return

    now = time.monotonic()
    last_log_time = float(getattr(scheduler, "_speco_spec_decode_last_log_time", 0.0))
    interval = _float_env_or_default(SPECO_VLLM_SPEC_DECODE_LOG_INTERVAL_ENV, 10.0)
    if last_log_time > 0.0 and interval > 0.0 and now - last_log_time < interval:
        return

    spec_logger = getattr(scheduler, "_speco_spec_decode_logger", None)
    if spec_logger is None:
        spec_logger = _get_vllm_spec_decode_logger()
        scheduler._speco_spec_decode_logger = spec_logger

    spec_logger.info(
        "[speco vllm spec decode] mean_acceptance_length=%.3f",
        1.0 + total_accepted / max(1, total_drafts),
    )
    scheduler._speco_spec_decode_last_log_time = now
    scheduler._speco_spec_decode_log_drafts = 0
    scheduler._speco_spec_decode_log_accepted = 0


def patch_vllm_spec_decode_acceptance_logging() -> bool:
    """Lightly restore vLLM speculative acceptance logging as INFO logs."""

    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Unable to install vLLM spec decode acceptance logging patch: %s", exc
        )
        return False

    original = getattr(Scheduler, "make_spec_decoding_stats", None)
    if not callable(original):
        return False
    if getattr(original, "_speco_spec_decode_acceptance_logging", False):
        return True

    def patched_make_spec_decoding_stats(
        self,
        spec_decoding_stats,
        num_draft_tokens,
        num_accepted_tokens,
        num_invalid_spec_tokens,
        request_id,
    ):
        result = original(
            self,
            spec_decoding_stats,
            num_draft_tokens,
            num_accepted_tokens,
            num_invalid_spec_tokens,
            request_id,
        )
        try:
            _record_vllm_spec_decode_acceptance(
                self,
                request_id=request_id,
                num_draft_tokens=num_draft_tokens,
                num_accepted_tokens=num_accepted_tokens,
                num_invalid_spec_tokens=num_invalid_spec_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to log vLLM spec decode acceptance stats: %s", exc)
        return result

    setattr(
        patched_make_spec_decoding_stats,
        "_speco_spec_decode_acceptance_logging",
        True,
    )
    setattr(
        patched_make_spec_decoding_stats,
        "_speco_original_make_spec_decoding_stats",
        original,
    )
    Scheduler.make_spec_decoding_stats = patched_make_spec_decoding_stats
    return True


def _speco_vllm_request_stats_store(scheduler: Any) -> dict[str, dict[str, float]]:
    stats = getattr(scheduler, "_speco_vllm_request_accept_stats", None)
    if not isinstance(stats, dict):
        stats = {}
        scheduler._speco_vllm_request_accept_stats = stats
    return stats


def _record_vllm_request_acceptance_stats(
    scheduler: Any,
    *,
    request_id: Any,
    num_draft_tokens: Any,
    num_accepted_tokens: Any,
    num_invalid_spec_tokens: Any,
) -> None:
    if request_id is None:
        return
    draft_tokens = _int_or_zero(num_draft_tokens)
    accepted_tokens = _int_or_zero(num_accepted_tokens)
    if isinstance(num_invalid_spec_tokens, dict):
        num_invalid_spec_tokens = num_invalid_spec_tokens.get(str(request_id), 0)
    invalid_tokens = _int_or_zero(num_invalid_spec_tokens)
    if draft_tokens <= 0 and accepted_tokens <= 0 and invalid_tokens <= 0:
        return
    stats = _speco_vllm_request_stats_store(scheduler)
    key = str(request_id)
    now = time.perf_counter()
    item = stats.setdefault(
        key,
        {
            "verify_rounds": 0,
            "draft_tokens": 0,
            "accepted_tokens": 0,
            "invalid_spec_tokens": 0,
            "started_sec": now,
            "last_update_sec": now,
        },
    )
    item["verify_rounds"] += 1
    item["draft_tokens"] += max(draft_tokens - invalid_tokens, 0)
    item["accepted_tokens"] += accepted_tokens
    item["invalid_spec_tokens"] += invalid_tokens
    item["last_update_sec"] = now
    scheduler._speco_vllm_request_accept_record_count = (
        _int_or_zero(getattr(scheduler, "_speco_vllm_request_accept_record_count", 0))
        + 1
    )


def _request_ids_from_scheduler_output(output: Any) -> list[str]:
    candidates = []
    for name in (
        "finished_req_ids",
        "finished_request_ids",
        "finished_requests",
        "request_ids",
    ):
        value = getattr(output, name, None)
        if value is not None:
            candidates.append(value)
    request_outputs = getattr(output, "request_outputs", None) or getattr(
        output, "outputs", None
    )
    if isinstance(request_outputs, dict):
        candidates.append(request_outputs.keys())
    elif isinstance(request_outputs, (list, tuple)):
        candidates.append(
            [getattr(item, "request_id", None) for item in request_outputs]
        )

    request_ids: list[str] = []
    for candidate in candidates:
        if isinstance(candidate, (str, bytes)):
            values = [candidate]
        else:
            try:
                values = list(candidate)
            except TypeError:
                values = [candidate]
        for value in values:
            if value is not None:
                request_ids.append(str(value))
    return list(dict.fromkeys(request_ids))


def _pop_vllm_request_stats_for_ids(
    scheduler: Any,
    request_ids: Iterable[Any],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    stats = getattr(scheduler, "_speco_vllm_request_accept_stats", None)
    if not isinstance(stats, dict) or not stats:
        return {}, []
    summaries: dict[str, dict[str, Any]] = {}
    completion_order: list[str] = []
    completion_counter = _int_or_zero(
        getattr(scheduler, "_speco_vllm_request_completion_counter", 0)
    )
    for request_id in request_ids:
        request_id = str(request_id)
        item = stats.pop(request_id, None)
        if item is None:
            continue
        item = dict(item)
        item["completion_index"] = completion_counter
        completed_sec = time.perf_counter()
        item["completed_sec"] = completed_sec
        item["completed_time"] = time.time()
        started_sec = item.get("started_sec")
        if isinstance(started_sec, (int, float)):
            item["elapsed_sec"] = max(0.0, completed_sec - float(started_sec))
        completion_counter += 1
        completion_order.append(request_id)
        summaries[request_id] = dict(item)
    if summaries:
        scheduler._speco_vllm_request_completion_counter = completion_counter
    return summaries, completion_order


def _set_vllm_request_stats_on_output(
    output: Any,
    summaries: dict[str, dict[str, Any]],
    completion_order: list[str],
) -> bool:
    if not summaries:
        return False
    try:
        setattr(output, "_speco_vllm_request_accept_stats", summaries)
        setattr(output, "_speco_vllm_request_completion_order", completion_order)
    except Exception:  # noqa: BLE001
        return False
    return True


def _stage_vllm_request_stats_for_rollout_output(
    request_id: Any,
    summaries: dict[str, dict[str, Any]],
    completion_order: list[str],
) -> None:
    if request_id is None or not summaries:
        return
    if any(PROPOSAL_KEY in item for item in summaries.values()):
        # Keep the former proposal channel's lifetime/size bounds in this store.
        now, pending = time.monotonic(), 0
        for key, (stored, _) in list(_SPECO_VLLM_REQUEST_OUTPUT_STATS_BY_ID.items()):
            stamps = [
                item["_specopd_staged_sec"]
                for item in stored.values()
                if "_specopd_staged_sec" in item
            ]
            if stamps and now - max(stamps) > 300:
                _SPECO_VLLM_REQUEST_OUTPUT_STATS_BY_ID.pop(key, None)
            elif stamps:
                pending += 1
        if pending >= 4096:
            raise RuntimeError(
                "SpecOPD completed request transport is not being drained"
            )
        for item in summaries.values():
            if PROPOSAL_KEY in item:
                item["_specopd_staged_sec"] = now
    _SPECO_VLLM_REQUEST_OUTPUT_STATS_BY_ID[str(request_id)] = (
        summaries,
        completion_order,
    )


def _pop_vllm_request_stats_for_rollout_output(
    request_id: Any,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    if request_id is None:
        return {}, []
    return _SPECO_VLLM_REQUEST_OUTPUT_STATS_BY_ID.pop(str(request_id), ({}, []))


def _vllm_generate_request_id(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if "request_id" in kwargs:
        return kwargs["request_id"]
    if len(args) >= 3:
        return args[2]
    return None


def _encode_vllm_request_stats_trace_header(summary: dict[str, Any]) -> str:
    return json.dumps(summary, ensure_ascii=True, separators=(",", ":"))


def _decode_vllm_request_stats_trace_header(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        decoded = json.loads(value)
    except Exception:  # noqa: BLE001
        return None
    return decoded if isinstance(decoded, dict) else None


def _attach_vllm_request_stats_to_trace_headers(
    engine_core_output: Any, summary: dict[str, Any]
) -> None:
    if not summary:
        return
    trace_headers = getattr(engine_core_output, "trace_headers", None)
    try:
        headers = dict(trace_headers) if trace_headers is not None else {}
        headers[SPECO_VLLM_REQUEST_STATS_TRACE_HEADER] = (
            _encode_vllm_request_stats_trace_header(summary)
        )
        setattr(engine_core_output, "trace_headers", headers)
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Failed to attach SPECO request stats to EngineCoreOutput trace headers: %s",
            exc,
        )


def _attach_vllm_request_stats_to_output(scheduler: Any, output: Any) -> None:
    stats = getattr(scheduler, "_speco_vllm_request_accept_stats", None)
    if not isinstance(stats, dict) or not stats:
        return
    request_ids = _request_ids_from_scheduler_output(output)
    if not request_ids:
        return
    summaries, completion_order = _pop_vllm_request_stats_for_ids(
        scheduler, request_ids
    )
    if not summaries:
        return
    _set_vllm_request_stats_on_output(output, summaries, completion_order)


def patch_vllm_request_acceptance_stats() -> bool:
    """Carry request-level speculative acceptance summaries to rollout outputs.

    vLLM V1 emits final request data through EngineCoreOutput -> RequestOutput,
    while SchedulerOutput.finished_req_ids is only a cache-release signal in
    newer commits. Record counters in the scheduler, transport them through an
    internal trace header on final EngineCoreOutput objects, then restore them
    on the RequestOutput consumed by verl.
    """

    try:
        from vllm.v1.core.sched.scheduler import Scheduler
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM request acceptance stats patch: %s", exc)
        return False

    original_make_stats = getattr(Scheduler, "make_spec_decoding_stats", None)
    if callable(original_make_stats) and not getattr(
        original_make_stats, "_speco_request_acceptance_stats", False
    ):

        def patched_make_spec_decoding_stats(
            self,
            spec_decoding_stats,
            num_draft_tokens,
            num_accepted_tokens,
            num_invalid_spec_tokens,
            request_id,
        ):
            result = original_make_stats(
                self,
                spec_decoding_stats,
                num_draft_tokens,
                num_accepted_tokens,
                num_invalid_spec_tokens,
                request_id,
            )
            try:
                _record_vllm_request_acceptance_stats(
                    self,
                    request_id=request_id,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted_tokens,
                    num_invalid_spec_tokens=num_invalid_spec_tokens,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to record vLLM request acceptance stats: %s", exc)
            return result

        setattr(
            patched_make_spec_decoding_stats, "_speco_request_acceptance_stats", True
        )
        setattr(
            patched_make_spec_decoding_stats,
            "_speco_original_make_spec_decoding_stats",
            original_make_stats,
        )
        Scheduler.make_spec_decoding_stats = patched_make_spec_decoding_stats

    original_update_from_output = getattr(Scheduler, "update_from_output", None)
    if callable(original_update_from_output) and not getattr(
        original_update_from_output,
        "_speco_request_acceptance_stats",
        False,
    ):

        def patched_update_from_output(self, scheduler_output, model_runner_output):
            opd_cfg = _load_env_drafter_config()
            capture = (
                opd_cfg.get("training", {})
                .get("drafter_opd", {})
                .get("capture_verify_trace", False)
            )
            if capture:
                from verl_speco.integration.verify_trace import snapshot_verify_step

                if self.num_sampled_tokens_per_step != 1:
                    raise ValueError(
                        "Draft-OPD requires one target correction/bonus token per step"
                    )
                snapshots = snapshot_verify_step(
                    self, scheduler_output, model_runner_output
                )
            # Scheduler error handling can finish requests before constructing
            # their terminal outputs. Keep their counters until those outputs
            # carry the summary, including the last verification step.
            update_depth = getattr(self, "_speco_request_stats_update_depth", 0)
            self._speco_request_stats_update_depth = update_depth + 1
            try:
                engine_core_outputs = original_update_from_output(
                    self, scheduler_output, model_runner_output
                )
            finally:
                self._speco_request_stats_update_depth = update_depth
            if capture:
                from verl_speco.integration.verify_trace import (
                    TRACE_DELTA_KEY,
                    TRACE_KEY,
                    finish_verify_step,
                )

                traces = finish_verify_step(
                    snapshots,
                    layout=_drafter_algorithm(opd_cfg).lower(),
                    capacity=int(self.num_spec_tokens),
                )
                store = _speco_vllm_request_stats_store(self)
                for rid, trace in traces.items():
                    item = store.setdefault(
                        rid,
                        {
                            "verify_rounds": 0,
                            "draft_tokens": 0,
                            "accepted_tokens": 0,
                            "invalid_spec_tokens": 0,
                            "started_sec": time.perf_counter(),
                        },
                    )
                    item[TRACE_KEY] = trace
            try:
                finished_outputs = []
                for client_outputs in engine_core_outputs.values():
                    for engine_core_output in (
                        getattr(client_outputs, "outputs", None) or ()
                    ):
                        is_finished = bool(
                            getattr(engine_core_output, "finished", False)
                        )
                        request_id = getattr(engine_core_output, "request_id", None)
                        if request_id is None:
                            continue
                        if (
                            is_finished
                            or getattr(engine_core_output, "finish_reason", None)
                            is not None
                        ):
                            finished_outputs.append(
                                (str(request_id), engine_core_output)
                            )
                        elif capture and engine_core_output.new_token_ids:
                            trace = traces.get(request_id)
                            if trace is not None:
                                # A core-generated abort can bypass the scheduler's
                                # terminal output. Mirror each emitted step once so
                                # RequestState can finalize the delivered prefix.
                                request = self.requests.get(request_id)
                                initialized = bool(
                                    getattr(
                                        request,
                                        "_speco_trace_header_initialized",
                                        False,
                                    )
                                )
                                delta = {
                                    "response_length": trace["response_length"],
                                    "steps": trace["steps"][-1:],
                                }
                                if not initialized:
                                    delta.update(
                                        {
                                            key: trace[key]
                                            for key in (
                                                "layout",
                                                "num_spec_tokens",
                                                "prompt_length",
                                            )
                                        }
                                    )
                                _attach_vllm_request_stats_to_trace_headers(
                                    engine_core_output, {TRACE_DELTA_KEY: delta}
                                )
                                if request is not None:
                                    request._speco_trace_header_initialized = True
                        elif not capture and engine_core_output.new_token_ids:
                            # Native abort outputs bypass Scheduler.update_from_output.
                            # Retain cumulative counters in the frontend for the
                            # delivered prefix even when Draft-OPD capture is off.
                            item = _speco_vllm_request_stats_store(self).get(
                                str(request_id), {}
                            )
                            _attach_vllm_request_stats_to_trace_headers(
                                engine_core_output,
                                {
                                    key: item.get(key, 0)
                                    for key in (
                                        "verify_rounds",
                                        "draft_tokens",
                                        "accepted_tokens",
                                        "invalid_spec_tokens",
                                    )
                                },
                            )
                if finished_outputs:
                    summaries, _ = _pop_vllm_request_stats_for_ids(
                        self,
                        [request_id for request_id, _ in finished_outputs],
                    )
                    for request_id, engine_core_output in finished_outputs:
                        summary = summaries.get(request_id)
                        if summary is not None:
                            _attach_vllm_request_stats_to_trace_headers(
                                engine_core_output, summary
                            )
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Failed to attach vLLM request stats to EngineCoreOutputs: %s", exc
                )
            return engine_core_outputs

        setattr(patched_update_from_output, "_speco_request_acceptance_stats", True)
        setattr(
            patched_update_from_output,
            "_speco_original_update_from_output",
            original_update_from_output,
        )
        Scheduler.update_from_output = patched_update_from_output

    original_finish_requests = getattr(Scheduler, "finish_requests", None)
    if callable(original_finish_requests) and not getattr(
        original_finish_requests, "_speco_request_acceptance_stats", False
    ):

        def patched_finish_requests(self, request_ids, *args, **kwargs):
            store = getattr(self, "_speco_vllm_request_accept_stats", None)
            if not isinstance(store, dict) or not store:
                # No evidence to move: preserve upstream inputs/return value and
                # avoid scanning requests at every pause/sleep boundary.
                return original_finish_requests(self, request_ids, *args, **kwargs)
            # None means finish all (EngineCore pause/sleep with mode=abort).
            # Preserve it for upstream; materialize only explicit ID iterables.
            ids = (
                None
                if request_ids is None
                else [request_ids]
                if isinstance(request_ids, str)
                else list(request_ids)
            )
            updating = bool(getattr(self, "_speco_request_stats_update_depth", 0))
            requests = getattr(self, "requests", {})
            # Older schedulers return None. Retain request objects so we can
            # identify actual completions and preserve their core-output headers.
            before = (
                {
                    rid: requests[rid]
                    for rid in (requests if ids is None else ids)
                    if rid in requests
                }
                if not updating
                else {}
            )
            result = original_finish_requests(self, ids, *args, **kwargs)
            if updating:
                # patched_update_from_output attaches and consumes the summary.
                return result
            if result is not None:
                completed = {request.request_id: request for request in result}
            else:
                remaining = getattr(self, "requests", {})
                completed = {
                    rid: request
                    for rid, request in before.items()
                    if rid not in remaining
                    or (
                        callable(getattr(request, "is_finished", None))
                        and request.is_finished()
                    )
                }
            # This finalizes actual requests, not arbitrary store entries.
            # A previously removed ID can still await a terminal output or the
            # scheduler's finished-ID release signal; do not discard its stats.
            summaries, _ = _pop_vllm_request_stats_for_ids(self, completed)
            for rid, summary in summaries.items():
                # External finishes can still produce core terminal outputs.
                # Move evidence to their headers before releasing the store.
                _attach_vllm_request_stats_to_trace_headers(completed[rid], summary)
            return result

        setattr(patched_finish_requests, "_speco_request_acceptance_stats", True)
        Scheduler.finish_requests = patched_finish_requests

    original_schedule = getattr(Scheduler, "schedule", None)
    if callable(original_schedule) and not getattr(
        original_schedule, "_speco_request_acceptance_stats", False
    ):

        def patched_schedule(self, *args, **kwargs):
            output = original_schedule(self, *args, **kwargs)
            try:
                _attach_vllm_request_stats_to_output(self, output)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to attach vLLM request acceptance stats: %s", exc)
            return output

        setattr(patched_schedule, "_speco_request_acceptance_stats", True)
        setattr(patched_schedule, "_speco_original_schedule", original_schedule)
        Scheduler.schedule = patched_schedule

    try:
        from vllm.v1.engine.output_processor import OutputProcessor, RequestState
    except Exception as exc:  # noqa: BLE001
        logger.debug(
            "Unable to install vLLM output processor request stats patch: %s", exc
        )
        return True

    original_process_outputs = getattr(OutputProcessor, "process_outputs", None)
    if callable(original_process_outputs) and not getattr(
        original_process_outputs,
        "_speco_request_acceptance_stats",
        False,
    ):

        def patched_process_outputs(self, engine_core_outputs, *args, **kwargs):
            from verl_speco.integration.verify_trace import TRACE_DELTA_KEY, TRACE_KEY

            try:
                for engine_core_output in engine_core_outputs:
                    request_id = getattr(engine_core_output, "request_id", None)
                    req_state = getattr(self, "request_states", {}).get(request_id)
                    if req_state is None:
                        continue
                    trace_headers = getattr(engine_core_output, "trace_headers", None)
                    if not isinstance(trace_headers, dict):
                        try:
                            trace_headers = (
                                dict(trace_headers) if trace_headers is not None else {}
                            )
                        except Exception:  # noqa: BLE001
                            trace_headers = {}
                    summary = _decode_vllm_request_stats_trace_header(
                        trace_headers.get(SPECO_VLLM_REQUEST_STATS_TRACE_HEADER)
                    )
                    if summary and TRACE_DELTA_KEY in summary:
                        delta = summary[TRACE_DELTA_KEY]
                        prefix = getattr(req_state, TRACE_KEY, None)
                        if prefix is None:
                            setattr(req_state, TRACE_KEY, delta)
                        else:
                            prefix["steps"].extend(delta["steps"])
                            prefix["response_length"] = delta["response_length"]
                    wire = trace_headers.get(SPECOPD_TRACE_KEY)
                    if wire is not None:
                        summary = dict(summary or {})
                        summary[PROPOSAL_KEY] = wire
                    if summary and (TRACE_DELTA_KEY not in summary or wire is not None):
                        setattr(
                            req_state, "_speco_vllm_request_accept_summary", summary
                        )
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "Failed to stage vLLM request stats on RequestState: %s", exc
                )
            return original_process_outputs(self, engine_core_outputs, *args, **kwargs)

        setattr(patched_process_outputs, "_speco_request_acceptance_stats", True)
        setattr(
            patched_process_outputs,
            "_speco_original_process_outputs",
            original_process_outputs,
        )
        OutputProcessor.process_outputs = patched_process_outputs

    original_make_request_output = getattr(RequestState, "make_request_output", None)
    if callable(original_make_request_output) and not getattr(
        original_make_request_output,
        "_speco_request_acceptance_stats",
        False,
    ):

        def patched_make_request_output(self, *args, **kwargs):
            from verl_speco.integration.verify_trace import TRACE_KEY

            request_output = original_make_request_output(self, *args, **kwargs)
            if request_output is None:
                return request_output
            summary = getattr(self, "_speco_vllm_request_accept_summary", None)
            if summary is None and getattr(request_output, "finished", False):
                prefix = getattr(self, TRACE_KEY, None)
                if prefix is not None:
                    summary = {
                        TRACE_KEY: prefix,
                        "verify_rounds": sum(
                            step["drafts"] > 0 for step in prefix["steps"]
                        ),
                        "draft_tokens": sum(step["drafts"] for step in prefix["steps"]),
                        "accepted_tokens": sum(
                            step["accepted"] for step in prefix["steps"]
                        ),
                    }
            if not isinstance(summary, dict) or not summary:
                return request_output
            request_id = getattr(request_output, "request_id", None) or getattr(
                self,
                "external_req_id",
                None,
            )
            if request_id is not None:
                request_id = str(request_id)
                summaries = {request_id: summary}
                completion_order = [request_id]
                _set_vllm_request_stats_on_output(
                    request_output, summaries, completion_order
                )
                if not getattr(request_output, "finished", True):
                    return request_output
                _stage_vllm_request_stats_for_rollout_output(
                    request_id, summaries, completion_order
                )
                try:
                    delattr(self, "_speco_vllm_request_accept_summary")
                except Exception:  # noqa: BLE001
                    pass
            return request_output

        setattr(patched_make_request_output, "_speco_request_acceptance_stats", True)
        setattr(
            patched_make_request_output,
            "_speco_original_make_request_output",
            original_make_request_output,
        )
        RequestState.make_request_output = patched_make_request_output

    return True


def patch_vllm_dflash_config_aliases() -> bool:
    """Let vLLM consume SPECO DFlash top-level target layer ids."""

    global _VLLM_DFLASH_CONFIG_ALIASES_PATCHED
    if _VLLM_DFLASH_CONFIG_ALIASES_PATCHED:
        return True
    try:
        from vllm.transformers_utils.configs.eagle import EAGLEConfig
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM DFlash config alias patch: %s", exc)
        return False

    current = getattr(EAGLEConfig, "__init__", None)
    if not callable(current):
        return False
    if getattr(current, "_speco_dflash_config_aliases", False):
        _VLLM_DFLASH_CONFIG_ALIASES_PATCHED = True
        return True

    def patched_eagle_config_init(self, *args, **kwargs):
        method = kwargs.get("method", None)
        if method is None and len(args) >= 3:
            method = args[2]
        current(self, *args, **kwargs)
        if str(method or "eagle").strip().lower() == "dflash":
            _normalize_dflash_target_layer_aliases(self)
            _normalize_dflash2_runtime_aliases(self)
            if _is_dspark_hf_config(self):
                _set_child(self, "architectures", ["DFlashDraftModel"])

    setattr(patched_eagle_config_init, "_speco_dflash_config_aliases", True)
    setattr(patched_eagle_config_init, "_speco_original_eagle_config_init", current)
    EAGLEConfig.__init__ = patched_eagle_config_init
    _VLLM_DFLASH_CONFIG_ALIASES_PATCHED = True
    return True


def patch_vllm_dspark_registry_aliases() -> bool:
    """Let vLLM resolve DSpark draft architectures through the DFlash model."""

    global _VLLM_DSPARK_REGISTRY_ALIAS_PATCHED
    if _use_vllm_v2_model_runner_hint():
        if _VLLM_DSPARK_REGISTRY_ALIAS_PATCHED:
            raise RuntimeError(
                "MRV2 native DSpark was selected after the legacy DFlash model "
                "registry alias had already been installed in this process"
            )
        return False
    if _VLLM_DSPARK_REGISTRY_ALIAS_PATCHED:
        return True
    try:
        from vllm.model_executor.models import registry
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM DSpark registry aliases: %s", exc)
        return False

    model_registry = getattr(registry, "ModelRegistry", None)
    register_model = getattr(model_registry, "register_model", None)
    if not callable(register_model):
        return False

    existing_models = getattr(model_registry, "models", {})
    for architecture in sorted(
        _DSPARK_VLLM_ARCHITECTURES
        | {"DFlashDSparkDraftModel", "DFlashQwen3DSparkModel"}
    ):
        if architecture not in existing_models:
            register_model(
                architecture,
                "vllm.model_executor.models.qwen3_dflash:DFlashQwen3ForCausalLM",
            )
    _VLLM_DSPARK_REGISTRY_ALIAS_PATCHED = True
    return True


def _speco_vllm_run_engine_core_with_acceptance_logging(*args, **kwargs):
    _maybe_apply_vllm_ascend_global_patch()
    patch_vllm_dflash_config_aliases()
    patch_vllm_dspark_registry_aliases()
    patch_vllm_dspark_runtime()
    # Umbrella installer: also patches per-request acceptance stats
    # (make_spec_decoding_stats/update_from_output) inside this EngineCore
    # child process, where the Scheduler instance actually lives.
    install_vllm_spec_decode_acceptance_logging()
    patch_vllm_worker_proc_entrypoint()

    from vllm.v1.engine.core import EngineCoreProc

    original = getattr(EngineCoreProc, "_speco_original_run_engine_core", None)
    if original is None:
        original = EngineCoreProc.run_engine_core
    return original(*args, **kwargs)


def patch_vllm_engine_core_entrypoint() -> bool:
    """Install the scheduler logging patch inside vLLM EngineCore subprocesses."""

    try:
        from vllm.v1.engine.core import EngineCoreProc
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM EngineCore entrypoint patch: %s", exc)
        return False

    current = getattr(EngineCoreProc, "run_engine_core", None)
    if not callable(current):
        return False
    if getattr(current, "_speco_engine_core_acceptance_logging", False):
        return True

    EngineCoreProc._speco_original_run_engine_core = current
    setattr(
        _speco_vllm_run_engine_core_with_acceptance_logging,
        "_speco_engine_core_acceptance_logging",
        True,
    )
    EngineCoreProc.run_engine_core = staticmethod(
        _speco_vllm_run_engine_core_with_acceptance_logging
    )
    return True


def _speco_vllm_worker_main_with_runtime_observability(*args, **kwargs):
    _maybe_apply_vllm_ascend_global_patch()
    patch_vllm_dflash_config_aliases()
    patch_vllm_dspark_registry_aliases()
    patch_vllm_dspark_runtime()
    # Umbrella installer: per-request stats patches must reach worker
    # processes too (spawn start method re-imports everything fresh).
    install_vllm_spec_decode_acceptance_logging()

    original = getattr(
        _speco_vllm_worker_main_with_runtime_observability,
        "_speco_original_worker_main",
        None,
    )
    if not callable(original):
        from vllm.v1.executor import multiproc_executor

        original = multiproc_executor.WorkerProc.worker_main
    return original(*args, **kwargs)


def patch_vllm_worker_proc_entrypoint() -> bool:
    """Install runtime patches inside vLLM worker subprocesses."""

    if not _maybe_apply_vllm_ascend_global_patch():
        return False
    try:
        from vllm.v1.executor import multiproc_executor
    except Exception as exc:  # noqa: BLE001
        logger.debug("Unable to install vLLM WorkerProc entrypoint patch: %s", exc)
        return False

    WorkerProc = getattr(multiproc_executor, "WorkerProc", None)
    if WorkerProc is None:
        return False
    current = getattr(WorkerProc, "worker_main", None)
    if not callable(current):
        return False
    if getattr(current, "_speco_worker_proc_runtime_observability", False):
        return True

    WorkerProc._speco_original_worker_main = current
    setattr(
        _speco_vllm_worker_main_with_runtime_observability,
        "_speco_worker_proc_runtime_observability",
        True,
    )
    setattr(
        _speco_vllm_worker_main_with_runtime_observability,
        "_speco_original_worker_main",
        current,
    )
    WorkerProc.worker_main = staticmethod(
        _speco_vllm_worker_main_with_runtime_observability
    )
    return True


def install_vllm_spec_decode_acceptance_logging() -> bool:
    """Install speculative acceptance logs in parent and EngineCore processes."""

    global _ACCEPTANCE_HOOK_STATUS
    scheduler_patched = patch_vllm_spec_decode_acceptance_logging()
    request_acceptance_patched = patch_vllm_request_acceptance_stats()
    if spec_opd_enabled(_load_env_drafter_config().get("training", {})):
        from verl_speco.integration.specopd_vllm import (
            install_specopd_vllm_patch,
            install_specopd_draft_token_transport_patch,
        )

        install_specopd_vllm_patch()
        install_specopd_draft_token_transport_patch()
    engine_core_patched = patch_vllm_engine_core_entrypoint()
    status = (scheduler_patched, request_acceptance_patched, engine_core_patched)
    if status != _ACCEPTANCE_HOOK_STATUS:
        _ACCEPTANCE_HOOK_STATUS = status
        logger.warning(
            "[SpeCoAcceptance] hooks: vllm_version=%s scheduler=%s request=%s engine_core=%s",
            getattr(sys.modules.get("vllm"), "__version__", "unknown"),
            *status,
        )
    return scheduler_patched or request_acceptance_patched or engine_core_patched


def install_vllm_runtime_observability() -> bool:
    """Install lightweight vLLM logging hooks for all rollout modes."""

    _maybe_apply_vllm_ascend_global_patch()
    dflash_config_patched = patch_vllm_dflash_config_aliases()
    dspark_registry_patched = patch_vllm_dspark_registry_aliases()
    dspark_draft_load_patched = patch_vllm_dspark_draft_load_config()
    dspark_runtime_patched = patch_vllm_dspark_runtime()
    acceptance_patched = install_vllm_spec_decode_acceptance_logging()
    request_acceptance_patched = patch_vllm_request_acceptance_stats()
    worker_proc_patched = patch_vllm_worker_proc_entrypoint()
    return (
        dflash_config_patched
        or dspark_registry_patched
        or dspark_draft_load_patched
        or dspark_runtime_patched
        or acceptance_patched
        or request_acceptance_patched
        or worker_proc_patched
    )


def _new_vllm_spec_decode_stats() -> dict[str, float]:
    return {
        "drafts": 0,
        "draft_tokens": 0,
        "accepted_tokens": 0,
    }


def _record_vllm_spec_decode_scheduler_stats(
    target: dict[str, float], scheduler_stats: Any, iteration_stats: Any = None
) -> str | None:
    """Read one counter source per callback; never sum mirrored API fields."""
    for source, record in (
        ("scheduler", scheduler_stats),
        ("iteration", iteration_stats),
    ):
        spec_stats = _get_nested(record, ("spec_decoding_stats",), None)
        raw_drafts = _get_nested(spec_stats, ("num_drafts",), None)
        raw_accepted = _get_nested(spec_stats, ("num_accepted_tokens",), None)
        if raw_drafts is None or raw_accepted is None:
            continue
        try:
            drafts = _int_or_zero(raw_drafts)
            accepted_tokens = _int_or_zero(raw_accepted)
        except OverflowError:
            continue
        if drafts <= 0 or accepted_tokens < 0:
            continue
        draft_tokens = _int_or_zero(_get_nested(spec_stats, ("num_draft_tokens",), 0))
        target["draft_tokens"] += draft_tokens
        target["drafts"] += drafts
        target["accepted_tokens"] += accepted_tokens
        return source
    return None


def _vllm_spec_decode_stats_to_metrics(stats: dict[str, float]) -> dict[str, float]:
    drafts = float(stats.get("drafts", 0.0) or 0.0)
    draft_tokens = float(stats.get("draft_tokens", 0.0) or 0.0)
    accepted_tokens = float(stats.get("accepted_tokens", 0.0) or 0.0)
    return {
        # Use verl's native rollout protocol so AgentLoop accumulates these
        # counters across turns and V1 can consume them without MTP-specific
        # backend knowledge.
        "spec_num_draft_tokens": draft_tokens,
        "spec_num_accepted_tokens": accepted_tokens,
        "spec_num_verify_steps": drafts,
        # Preserve the legacy SPECO keys for the pre-V1 trainer path.
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_drafts": drafts,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_accepted_tokens": accepted_tokens,
    }


def _vllm_request_spec_decode_stats_to_metrics(request_stats: Any) -> dict[str, float]:
    """Convert one final ``RequestOutput``'s speculative stats for V1 TQ.

    vLLM only exposes scheduler-wide ``spec_decoding_stats`` through its stats
    logger, and some Ascend/MRV2 scheduler paths do not invoke that logger at
    all.  The final request output is the authoritative, backend-independent
    hand-off point used by upstream verl as well.  ``num_verify_steps`` is the
    request-level equivalent of vLLM's ``num_drafts`` denominator.
    """

    if request_stats is None:
        return {}
    verify_steps = _int_or_zero(getattr(request_stats, "num_verify_steps", 0))
    draft_tokens = _int_or_zero(getattr(request_stats, "num_draft_tokens", 0))
    accepted_tokens = _int_or_zero(getattr(request_stats, "num_accepted_tokens", 0))
    if verify_steps <= 0:
        return {}
    return _vllm_spec_decode_stats_to_metrics(
        {
            "drafts": verify_steps,
            "draft_tokens": max(0, draft_tokens),
            "accepted_tokens": max(0, accepted_tokens),
        }
    )


def _vllm_request_accept_fields_from_summaries(
    summaries: dict[str, dict[str, Any]],
    ordered_ids: list[str],
) -> dict[str, Any]:
    verify_rounds = []
    draft_tokens = []
    accepted_tokens = []
    invalid_tokens = []
    completion_indices = []
    mean_accept_len = []
    elapsed_sec = []
    for request_id in ordered_ids:
        item = summaries.get(request_id) or {}
        rounds = _int_or_zero(item.get("verify_rounds", 0))
        accepted = _int_or_zero(item.get("accepted_tokens", 0))
        request_mean_accept_len = 1.0 + accepted / rounds if rounds > 0 else None
        elapsed_value = item.get("elapsed_sec")
        request_elapsed_sec = (
            float(elapsed_value) if isinstance(elapsed_value, (int, float)) else None
        )
        verify_rounds.append(rounds)
        draft_tokens.append(_int_or_zero(item.get("draft_tokens", 0)))
        accepted_tokens.append(accepted)
        invalid_tokens.append(_int_or_zero(item.get("invalid_spec_tokens", 0)))
        completion_indices.append(_int_or_zero(item.get("completion_index", 0)))
        mean_accept_len.append(request_mean_accept_len)
        elapsed_sec.append(request_elapsed_sec)
    fields = {
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_id": ordered_ids,
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_verify_rounds": verify_rounds,
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_draft_tokens": draft_tokens,
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_accepted_tokens": accepted_tokens,
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_invalid_spec_tokens": invalid_tokens,
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_completion_index": completion_indices,
        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_elapsed_sec": elapsed_sec,
        "_verl_request_mean_accept_len": mean_accept_len,
    }
    if any(TRACE_KEY in summaries[rid] for rid in ordered_ids):
        fields[TRACE_KEY] = [summaries[rid].get(TRACE_KEY) for rid in ordered_ids]
    if any(PROPOSAL_KEY in summaries[rid] for rid in ordered_ids):
        fields[PROPOSAL_KEY] = [summaries[rid].get(PROPOSAL_KEY) for rid in ordered_ids]
    return fields


def _ordered_request_ids_from_summaries(
    summaries: dict[str, dict[str, Any]],
    completion_order: Any = None,
    preferred_request_id: Any = None,
) -> list[str]:
    if preferred_request_id is not None and str(preferred_request_id) in summaries:
        return [str(preferred_request_id)]
    if isinstance(completion_order, (list, tuple)):
        ordered_ids = [
            str(request_id)
            for request_id in completion_order
            if str(request_id) in summaries
        ]
        ordered_ids.extend(
            str(request_id)
            for request_id in summaries
            if str(request_id) not in set(ordered_ids)
        )
        return ordered_ids
    return list(summaries)


def _vllm_request_accept_stats_to_extra_fields(output: Any) -> dict[str, Any]:
    summaries = getattr(output, "_speco_vllm_request_accept_stats", None)
    if not isinstance(summaries, dict) or not summaries:
        return {}
    ordered_ids = _ordered_request_ids_from_summaries(
        summaries,
        completion_order=getattr(output, "_speco_vllm_request_completion_order", None),
        preferred_request_id=getattr(output, "request_id", None),
    )
    return _vllm_request_accept_fields_from_summaries(summaries, ordered_ids)


def _vllm_staged_request_accept_stats_to_extra_fields(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Per-request stats for servers that rebuild the rollout output object.

    Fully-async verl servers (vllm_async_server.vLLMHttpServer) consume the
    vLLM ``RequestOutput`` internally and return a fresh ``TokenOutput``, so
    attribute-based attachment never reaches the returned object. The
    OutputProcessor patch stages the same summary by request id; pop it here
    using the request id of this ``generate()`` call.
    """
    request_id = _vllm_generate_request_id(args, kwargs)
    summaries, completion_order = _pop_vllm_request_stats_for_rollout_output(request_id)
    if not summaries:
        return {}
    ordered_ids = _ordered_request_ids_from_summaries(
        summaries,
        completion_order=completion_order,
        preferred_request_id=request_id,
    )
    fields = _vllm_request_accept_fields_from_summaries(summaries, ordered_ids)
    # Agent-loop fans n out into one n=1 generate call per completion, so each
    # field holds exactly one value; flatten lists to scalars so non_tensor_batch
    # cells are plain numbers/strings (matches the hard_sample reference
    # deployment's scalar override in the mixin generate()).
    scalar_fields = {}
    for key, value in fields.items():
        if isinstance(value, (list, tuple)):
            scalar_fields[key] = value[0] if value else None
        else:
            scalar_fields[key] = value
    return scalar_fields


def _vllm_request_accept_stats_to_scalar_extra_fields(output: Any) -> dict[str, Any]:
    fields = _vllm_request_accept_stats_to_extra_fields(output)
    scalar_fields = {}
    for key, value in fields.items():
        if isinstance(value, (list, tuple)):
            scalar_fields[key] = value[0] if value else None
        else:
            scalar_fields[key] = value
    return scalar_fields


def _build_speco_vllm_stat_logger(server: Any):
    from vllm.v1.metrics.loggers import StatLoggerBase

    class SpecoVLLMSpecDecodeStatLogger(StatLoggerBase):
        def __init__(self, vllm_config, engine_index: int = 0):
            del vllm_config
            self.engine_index = engine_index
            logger.warning(
                "[speco acceptance bridge] stat logger initialized engine_index=%s",
                engine_index,
            )

        def record(
            self,
            scheduler_stats=None,
            iteration_stats=None,
            mm_cache_stats=None,
            engine_idx: int = 0,
        ):
            del mm_cache_stats
            server._speco_vllm_spec_decode_logger_record_count = (
                int(getattr(server, "_speco_vllm_spec_decode_logger_record_count", 0))
                + 1
            )
            if server._speco_vllm_spec_decode_logger_record_count == 1:
                logger.warning(
                    "[speco acceptance bridge] first stat logger record "
                    "has_spec_stats=%s",
                    getattr(scheduler_stats, "spec_decoding_stats", None) is not None,
                )
            stats = getattr(server, "_speco_vllm_spec_decode_pending_stats", None)
            if not isinstance(stats, dict):
                stats = _new_vllm_spec_decode_stats()
                server._speco_vllm_spec_decode_pending_stats = stats
            drafts_before = float(stats.get("drafts", 0.0) or 0.0)
            source = _record_vllm_spec_decode_scheduler_stats(
                stats, scheduler_stats, iteration_stats
            )
            if (
                source
                and getattr(server, "_speco_acceptance_stats_source", None) != source
            ):
                server._speco_acceptance_stats_source = source
                logger.warning(
                    "[SpeCoAcceptance] stats_source_ready: source=%s engine_idx=%s",
                    source,
                    engine_idx,
                )
            if float(stats.get("drafts", 0.0) or 0.0) > drafts_before:
                server._speco_vllm_spec_decode_logger_nonempty_count = (
                    int(
                        getattr(
                            server,
                            "_speco_vllm_spec_decode_logger_nonempty_count",
                            0,
                        )
                    )
                    + 1
                )
            if bool(os.getenv(SPECO_VLLM_SPEC_DECODE_PROBE_ENV)):
                probe_count = int(
                    getattr(server, "_speco_vllm_spec_decode_probe_scheduler_count", 0)
                )
                if probe_count < 2:
                    spec_stats = getattr(scheduler_stats, "spec_decoding_stats", None)
                    logger.warning(
                        "[speco acceptance probe] scheduler_record=%s "
                        "has_spec_stats=%s drafts=%s accepted=%s",
                        probe_count + 1,
                        spec_stats is not None,
                        getattr(spec_stats, "num_drafts", None),
                        getattr(spec_stats, "num_accepted_tokens", None),
                    )
                    server._speco_vllm_spec_decode_probe_scheduler_count = (
                        probe_count + 1
                    )

        def log_engine_initialized(self):
            return None

    SpecoVLLMSpecDecodeStatLogger.__module__ = __name__
    return SpecoVLLMSpecDecodeStatLogger


def _ensure_vllm_drafter_speculative_config_from_env(rollout_cfg: Any) -> None:
    drafter_cfg = _load_env_drafter_config()
    if not bool(drafter_cfg.get("enable")):
        return

    speculative_config = build_vllm_speculative_config_from_drafter(
        drafter_cfg, rollout_cfg=rollout_cfg
    )
    engine_kwargs_root = _ensure_child_mapping(rollout_cfg, "engine_kwargs")
    engine_kwargs = _ensure_child_mapping(engine_kwargs_root, "vllm")
    existing_spec = _get_nested(engine_kwargs, ("speculative_config",), None)
    merged_speculative_config = _merge_speculative_config(
        existing_spec, speculative_config
    )
    # Authoritative check: engine_kwargs.vllm.speculative_config (existing_spec) takes
    # priority in the merge, so a lossy acceptance mode injected there must be caught here.
    assert_lossless_vllm_speculative_config(
        merged_speculative_config,
        allow_lossy=bool(
            _bool_or_none(
                _get_nested(
                    drafter_cfg, ("vllm", "allow_lossy_speculative_sampling"), False
                )
            )
        ),
    )
    _enforce_specopd_proposal_width(drafter_cfg, rollout_cfg, merged_speculative_config)
    _enforce_mrv2_dspark_runtime_contract(speculative_config, merged_speculative_config)
    _validate_final_eagle3_norm(drafter_cfg, merged_speculative_config)
    _validate_final_vllm_lilicorr_config(
        drafter_cfg, merged_speculative_config, engine_kwargs
    )
    if (
        _drafter_algorithm(drafter_cfg) == "DSPINE"
        and merged_speculative_config != speculative_config
    ):
        raise ValueError(
            "engine_kwargs.vllm.speculative_config cannot override the DSpine contract."
        )
    _set_child(engine_kwargs, "speculative_config", merged_speculative_config)
    if bool(merged_speculative_config.get("enforce_eager")):
        _set_child(engine_kwargs, "enforce_eager", True)


class _SpecoVLLMHttpServerMixin:
    engine: Any

    async def speco_dspine_reset_kv_cache(self) -> bool:
        """Return the engine's reset receipt without the upstream void wrapper.

        verl 0.8's ``clear_kv_cache`` awaits the reset but drops its boolean
        result. Keep this operation on the mixin itself so dynamically built
        Ray server classes expose the same acknowledgement contract as the
        upstream-method bridge.
        """
        reset = await self.engine.reset_prefix_cache(reset_connector=True)
        if reset is not True:
            raise RuntimeError(
                "Ascend DSpine KV cache reset failed at the weight update boundary: "
                f"engine acknowledgement={reset!r}"
            )
        return True

    async def speco_dspine_update_rpc(self, method: str, kwargs=None):
        # verl 0.8's collective_rpc waits for completion but discards the
        # return value. The caller must see the engine worker's receipt.
        if method not in {
            "speco_check_dspine_online_receiver",
            "update_dspine_weights_from_ipc",
        }:
            raise ValueError(f"Unknown DSpine weight update operation: {method}")
        return await self.engine.collective_rpc(method=method, kwargs=kwargs or {})

    @staticmethod
    def _speco_request_id_from_generate_call(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> Any:
        """Read ``vLLMHttpServer.generate``'s request id in either call form.

        verl 0.9 calls its server with ``request_id`` as the third positional
        argument. The HTTP wrapper is also used by integrations that pass it
        by keyword. The per-request stats cache must use the exact same id at
        both boundaries; otherwise concurrent positional calls overwrite one
        another under a shared ``None`` key.
        """

        request_id = kwargs.get("request_id")
        if request_id is None and len(args) >= 3:
            request_id = args[2]
        return request_id

    def _speco_pop_vllm_spec_decode_stats(self) -> dict[str, float]:
        stats = getattr(self, "_speco_vllm_spec_decode_pending_stats", None)
        if not isinstance(stats, dict):
            return _new_vllm_spec_decode_stats()
        snapshot = dict(stats)
        self._speco_vllm_spec_decode_pending_stats = _new_vllm_spec_decode_stats()
        return snapshot

    def _speco_capture_request_spec_decode_stats(
        self, request_id: Any, request_output: Any
    ) -> None:
        metrics = getattr(request_output, "metrics", None)
        request_stats = getattr(metrics, "request_spec_decode_stats", None)
        converted = _vllm_request_spec_decode_stats_to_metrics(request_stats)
        if bool(os.getenv(SPECO_VLLM_SPEC_DECODE_PROBE_ENV)):
            probe_count = int(
                getattr(self, "_speco_vllm_spec_decode_probe_request_count", 0)
            )
            if probe_count < 2:
                logger.warning(
                    "[speco acceptance probe] request_capture=%s has_metrics=%s "
                    "has_request_stats=%s converted=%s",
                    probe_count + 1,
                    metrics is not None,
                    request_stats is not None,
                    bool(converted),
                )
                self._speco_vllm_spec_decode_probe_request_count = probe_count + 1
        if not converted:
            return
        pending = getattr(self, "_speco_vllm_request_spec_decode_stats", None)
        if not isinstance(pending, dict):
            pending = {}
            self._speco_vllm_request_spec_decode_stats = pending
        pending[str(request_id)] = converted

    def _speco_install_request_spec_decode_capture(self) -> None:
        """Capture final per-request stats without copying verl's generate()."""

        engine = getattr(self, "engine", None)
        if engine is None or bool(
            getattr(engine, "_speco_request_spec_decode_capture_installed", False)
        ):
            return
        original_generate = getattr(engine, "generate", None)
        if not callable(original_generate):
            return
        from verl_speco.integration.phase_timing import phase_timing_enabled

        capture_timing = phase_timing_enabled()

        def generate_with_speco_capture(*args, **kwargs):
            request_id = self._speco_request_id_from_generate_call(args, kwargs)
            generator = original_generate(*args, **kwargs)
            observation = (
                getattr(self, "_speco_vllm_request_engine_timings", {}).get(
                    str(request_id)
                )
                if capture_timing
                else None
            )

            async def capture_outputs():
                async for request_output in generator:
                    if observation is not None:
                        from verl_speco.integration.generation_diagnostics import (
                            observe_engine_output,
                        )

                        observe_engine_output(observation, request_output)
                    self._speco_capture_request_spec_decode_stats(
                        request_id, request_output
                    )
                    yield request_output

            return capture_outputs()

        engine.generate = generate_with_speco_capture
        engine._speco_request_spec_decode_capture_installed = True

    def _speco_add_vllm_spec_decode_extra_fields(
        self, extra_fields: dict[str, Any], *, request_id: Any
    ) -> None:
        # Always drain the logger fallback so a later request cannot double
        # count stats already transported by the request-level path.
        fallback_stats = self._speco_pop_vllm_spec_decode_stats()
        pending = getattr(self, "_speco_vllm_request_spec_decode_stats", None)
        request_metrics = (
            pending.pop(str(request_id), None) if isinstance(pending, dict) else None
        )
        if request_metrics:
            extra_fields.update(request_metrics)
            # MRV2 exposes authoritative final-request counters even when its
            # scheduler/OutputProcessor metadata path is unavailable. Bridge
            # those (never the aggregate logger fallback) to hard/freeze cells.
            rounds = request_metrics["spec_num_verify_steps"]
            accepted = request_metrics["spec_num_accepted_tokens"]
            extra_fields.update(
                {
                    f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_verify_rounds": rounds,
                    f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_draft_tokens": request_metrics[
                        "spec_num_draft_tokens"
                    ],
                    f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_accepted_tokens": accepted,
                    "_verl_request_mean_accept_len": 1.0 + accepted / rounds,
                }
            )
        else:
            extra_fields.update(_vllm_spec_decode_stats_to_metrics(fallback_stats))
            if float(fallback_stats.get("drafts", 0.0) or 0.0) > 0.0:
                # Engine-wide counters cannot safely be mixed with exact request
                # totals in a partial V1 batch. The final bridge clears this flag
                # only after authoritative request counters become available.
                extra_fields["_speco_acceptance_engine_fallback"] = True
        if (
            not request_metrics
            and float(fallback_stats.get("drafts", 0.0) or 0.0) <= 0.0
            and not bool(
                getattr(self, "_speco_vllm_spec_decode_empty_source_warned", False)
            )
        ):
            logger.warning(
                "[speco acceptance bridge] no counters at first completed request: "
                "factory_installed=%s logger_records=%s nonempty_records=%s",
                bool(
                    getattr(
                        self,
                        "_speco_vllm_spec_decode_logger_factory_installed",
                        False,
                    )
                ),
                int(getattr(self, "_speco_vllm_spec_decode_logger_record_count", 0)),
                int(
                    getattr(
                        self,
                        "_speco_vllm_spec_decode_logger_nonempty_count",
                        0,
                    )
                ),
            )
            self._speco_vllm_spec_decode_empty_source_warned = True

    def _speco_add_vllm_request_accept_extra_fields(
        self, output: Any, extra_fields: dict[str, Any]
    ) -> None:
        extra_fields.update(_vllm_request_accept_stats_to_scalar_extra_fields(output))

    def _speco_add_staged_request_accept_extra_fields(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        extra_fields: dict[str, Any],
    ) -> None:
        # Fully-async verl servers return a rebuilt TokenOutput; recover the
        # per-request summary staged by the OutputProcessor patch via request
        # id. The staged values are scalars and override any list-valued
        # fields attached from the (possibly n>1) output object.
        extra_fields.update(
            _vllm_staged_request_accept_stats_to_extra_fields(args, kwargs)
        )

    async def launch_server(self, *args, **kwargs):
        self._speco_vllm_spec_decode_pending_stats = _new_vllm_spec_decode_stats()
        self._speco_vllm_request_spec_decode_stats = {}
        self._speco_vllm_spec_decode_logger_factory_installed = False
        self._speco_vllm_spec_decode_logger_record_count = 0
        self._speco_vllm_spec_decode_logger_nonempty_count = 0
        self._speco_vllm_spec_decode_empty_source_warned = False
        drafter_cfg, config_source = _ensure_vllm_server_drafter_env(
            self.config,
            getattr(type(self), "_speco_drafter_config_env", None),
        )
        _log_capture_server_binding(self)
        _configure_initial_weights(self, drafter_cfg)
        install_vllm_runtime_observability()
        idle_cfg = _rollout_idle_worker_config(drafter_cfg)
        logger.warning(
            "[BubbleTime] vLLM idle hook ready: replica_rank=%s source=%s "
            "strategy=%s event_bus=%s enabled=%s",
            getattr(self, "replica_rank", 0),
            config_source,
            _get_nested(
                drafter_cfg, ("training", "scheduler", "execution", "strategy"), "sync"
            ),
            _rollout_idle_event_bus_name(drafter_cfg),
            bool(idle_cfg),
        )
        _ensure_vllm_drafter_speculative_config_from_env(self.config)
        return await super().launch_server(*args, **kwargs)

    async def run_server(self, args):
        try:
            import inspect

            from vllm.v1.engine.async_llm import AsyncLLM
        except Exception:  # noqa: BLE001
            return await super().run_server(args)

        original_from_vllm_config_attr = inspect.getattr_static(
            AsyncLLM, "from_vllm_config"
        )
        original_from_vllm_config = AsyncLLM.from_vllm_config
        try:
            original_signature = inspect.signature(
                original_from_vllm_config_attr.__func__
            )
        except (AttributeError, TypeError, ValueError):
            original_signature = None

        def from_vllm_config_with_speco_stats(cls, *call_args, **call_kwargs):
            del cls
            install_vllm_runtime_observability()
            stat_loggers = list(call_kwargs.get("stat_loggers") or [])
            stat_loggers.append(_build_speco_vllm_stat_logger(self))
            call_kwargs["stat_loggers"] = stat_loggers
            logger.warning(
                "[SpeCoAcceptance] stat_logger_registered: vllm_version=%s "
                "replica_rank=%s enable_log_stats=%s",
                getattr(sys.modules.get("vllm"), "__version__", "unknown"),
                getattr(self, "replica_rank", 0),
                call_kwargs.get("enable_log_stats", "runtime_default"),
            )

            self._speco_vllm_spec_decode_logger_factory_installed = True
            return original_from_vllm_config(*call_args, **call_kwargs)

        if original_signature is not None:
            from_vllm_config_with_speco_stats.__signature__ = original_signature
        AsyncLLM.from_vllm_config = classmethod(from_vllm_config_with_speco_stats)
        try:
            return await super().run_server(args)
        finally:
            AsyncLLM.from_vllm_config = original_from_vllm_config_attr

    async def _speco_ensure_initial_draft_weights(self) -> None:
        """Initialize the serving drafter before admitting the first request."""
        if not bool(getattr(self, "_speco_initial_draft_weights_required", False)):
            return
        if bool(getattr(self, "_speco_initial_draft_weights_ready", False)):
            return

        import asyncio

        lock = getattr(self, "_speco_initial_draft_weights_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._speco_initial_draft_weights_lock = lock

        from verl_speco.integration.lifecycle_timing import lifecycle_span

        wait_started = time.perf_counter()
        async with lock:
            if bool(getattr(self, "_speco_initial_draft_weights_ready", False)):
                return
            from verl_speco.integration.phase_timing import phase_timing_enabled

            if phase_timing_enabled():
                logger.warning(
                    "[speco initial draft] lock_wait_s=%.6f replica_rank=%s",
                    time.perf_counter() - wait_started,
                    getattr(self, "replica_rank", None),
                )
            collective_rpc = getattr(self, "collective_rpc", None)
            if not callable(collective_rpc):
                raise RuntimeError(
                    "vLLM HTTP server does not expose collective_rpc for "
                    "initial drafter weight loading"
                )
            with lifecycle_span(self, "initial_draft_load"):
                await collective_rpc("speco_ensure_draft_initialized")
            self._speco_initial_draft_weights_ready = True

    async def generate(self, *args, **kwargs):
        return await _speco_generate_with_request_stats(
            self, super().generate, args, kwargs
        )

    def _speco_rollout_admission(self):
        from verl_speco.integration.rollout_admission import RolloutAdmission

        gate = getattr(self, "_speco_rollout_admission_gate", None)
        if gate is None:
            gate = RolloutAdmission()
            self._speco_rollout_admission_gate = gate
        return gate

    async def speco_close_rollout_admission(self):
        self._speco_rollout_admission().close()

    async def speco_wait_rollout_idle(
        self, abort_racing_requests=False, timeout_s=None
    ):
        import asyncio
        import math

        if timeout_s is None:
            if not abort_racing_requests:
                # Bubble's admitted requests are allowed to finish naturally.
                await self._speco_rollout_admission().wait_idle()
                return
            timeout_s = 120.0
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("rollout drain timeout_s must be finite and positive")
        admission = self._speco_rollout_admission()

        async def drain():
            if not abort_racing_requests:
                await admission.wait_idle()
                return
            while True:
                try:
                    await asyncio.wait_for(admission.wait_idle(), timeout=0.05)
                    return
                except asyncio.TimeoutError:
                    result = await self.abort_all_requests(reset_prefix_cache=False)
                    if result and result.get("error"):
                        raise RuntimeError(
                            f"Unable to drain Draft-OPD rollout: {result['error']}"
                        )

        try:
            await asyncio.wait_for(drain(), timeout=timeout_s)
        except asyncio.TimeoutError as exc:
            raise RuntimeError(
                f"Rollout drain timed out after {timeout_s}s; "
                f"active_requests={admission.active_requests}; "
                f"target_revision={getattr(self, 'global_steps', None)}; "
                f"drafter_revision={getattr(self, '_speco_serving_drafter_revision', None)}"
            ) from exc

    async def speco_resume_rollout_admission(self):
        self._speco_rollout_admission().resume()

    async def speco_set_rollout_capture_allowed(self, allowed):
        self._speco_rollout_capture_allowed = bool(allowed)
        return {"capture_allowed": self._speco_rollout_capture_allowed}

    async def speco_set_serving_drafter_revision(
        self, revision, *, collection_quota=None
    ):
        # The trainer calls this only after all weight commit RPCs have settled,
        # while ordinary serving is quiescent behind the admission boundary.
        if collection_quota is not None:
            if type(collection_quota) is not int or collection_quota < 0:
                raise ValueError(
                    "SpecOPD replica collection quota must be a nonnegative integer"
                )
            self._specopd_collection_quota = collection_quota
        self._speco_serving_drafter_revision = int(revision)
        reply = {
            "drafter_revision": self._speco_serving_drafter_revision,
            "actor_revision": self.global_steps,
        }
        if collection_quota is not None:
            reply["collection_quota"] = collection_quota
        return reply

    async def speco_generate_probe(self, *args, **kwargs):
        # Dedicated RPC: public generation cannot opt out of admission by
        # supplying a request ID or a private sampling parameter.
        return await _speco_generate_with_request_stats_unblocked(
            self, super().generate, args, kwargs
        )


async def _speco_generate_with_request_stats(self, generate, args, kwargs):
    from verl_speco.integration.phase_timing import phase_timing_enabled

    if not phase_timing_enabled():
        async with self._speco_rollout_admission().request():
            return await _speco_generate_with_request_stats_unblocked(
                self, generate, args, kwargs, use_idle_lease=True
            )
    from verl_speco.integration.generation_diagnostics import (
        flush_requests,
        record_request,
        request_metadata,
    )

    trace = request_metadata(args, kwargs)
    started = time.perf_counter()
    failed = True
    admission = self._speco_rollout_admission()
    try:
        async with admission.request():
            trace["admission_s"] = time.perf_counter() - started
            output = await _speco_generate_with_request_stats_unblocked(
                self, generate, args, kwargs, use_idle_lease=True, diagnostics=trace
            )
            failed = False
            return output
    finally:
        trace["total_s"] = time.perf_counter() - started
        if "admission_s" not in trace:
            trace["admission_s"] = trace["total_s"]
        trace["wrapper_s"] = max(
            trace["total_s"]
            - sum(
                trace.get(f"{name}_s", 0.0)
                for name in (
                    "admission",
                    "initialize",
                    "lease_lock",
                    "lease_acquire",
                    "generate",
                    "release",
                )
            ),
            0.0,
        )
        record_request(self, trace, failed=failed)
        if admission._active == 0:
            flush_requests(self)


async def _speco_generate_with_request_stats_unblocked(
    self, generate, args, kwargs, *, use_idle_lease=False, diagnostics=None
):
    # Agent-loop metadata is not a vLLM SamplingParams field. SGLang consumes
    # these hints separately; native vLLM returns its actual serving target
    # revision through output.extra_fields["global_steps"]. Do not replace that
    # revision with the potentially stale async prompt submission step.
    sampling_params = kwargs.get("sampling_params")
    positional_params = "sampling_params" not in kwargs and len(args) >= 2
    if positional_params:
        sampling_params = args[1]
    collection_step = (
        sampling_params.get("_verl_global_steps")
        if isinstance(sampling_params, dict)
        else None
    )
    capture_skip = not bool(
        getattr(self, "_speco_rollout_capture_allowed", True)
    ) or bool(
        isinstance(sampling_params, dict)
        and sampling_params.get("_verl_skip_drafter_collection", False)
    )
    if isinstance(sampling_params, dict):
        clean_params = dict(sampling_params)
        specopd_revision = clean_params.pop("_specopd_drafter_revision", None)
        from verl_speco.specopd_config import SpecOPDConfig
        from verl_speco.integration.specopd_window import make_window
        from verl_speco.integration.specopd_protocol import PLAN_KEY

        drafter_cfg = _load_env_drafter_config()
        specopd_config = SpecOPDConfig.from_drafter(
            drafter_cfg,
            rollout_temperature=_get_nested(self, ("config", "temperature"), 1.0),
        )
        specopd_collect = specopd_config.enable and not clean_params.get(
            "_verl_skip_drafter_collection", False
        )
        if specopd_collect:
            if specopd_revision is None:
                raise RuntimeError(
                    "SpecOPD request is missing its acknowledged drafter revision"
                )
            if specopd_revision != getattr(
                self, "_speco_serving_drafter_revision", None
            ):
                raise RuntimeError(
                    "SpecOPD request differs from the acknowledged serving drafter revision"
                )
            for key, default in (
                ("top_p", 1.0),
                ("top_k", -1),
                ("min_p", 0.0),
                ("repetition_penalty", 1.0),
            ):
                if clean_params.get(key, default) != default:
                    raise ValueError(
                        f"SpecOPD does not support modified proposal processing: {key}"
                    )
            for key, default in (
                ("min_tokens", 0),
                ("frequency_penalty", 0.0),
                ("presence_penalty", 0.0),
                ("logit_bias", None),
                ("allowed_token_ids", None),
                ("bad_words", None),
                ("structured_outputs", None),
                ("guided_decoding", None),
                ("stop", None),
                ("n", 1),
            ):
                if clean_params.get(key, default) != default:
                    raise ValueError(
                        f"SpecOPD cannot reconstruct this sampling modifier: {key}"
                    )
            if (
                float(clean_params.get("temperature", 1.0))
                != specopd_config.temperature
            ):
                raise ValueError("rollout and SpecOPD proposal temperatures differ")
            prompt = kwargs.get("prompt_ids", args[0] if args else None)
            rid = self._speco_request_id_from_generate_call(args, kwargs)
            budget = int(
                clean_params.get(
                    "max_tokens",
                    clean_params.get("max_new_tokens", self.config.response_length),
                )
            )
            native_extra = dict(clean_params.get("extra_args") or {})
            native_extra[PLAN_KEY] = make_window(
                specopd_config,
                rid,
                self.global_steps,
                specopd_revision,
                len(prompt),
                budget,
            )
            # Reuse the existing request-count budget, with an explicit empty
            # bundle for unselected requests so normal old-logprob still runs.
            training_cfg = drafter_cfg.get("training", {})
            epoch = int(self.global_steps)
            if getattr(self, "_specopd_collection_epoch", None) != epoch:
                self._specopd_collection_epoch = epoch
                self._specopd_collection_requests = 0
            rate = float(training_cfg.get("collection_sample_rate", 1.0))
            sample_hash = (
                int.from_bytes(
                    hashlib.sha256(f"{rid}:{epoch}".encode()).digest()[:8], "little"
                )
                / 2**64
            )
            limit = int(
                training_cfg.get("max_collect_samples_per_step_per_replica", 16)
            )
            quota = None
            if specopd_config.max_collect_samples_per_step is not None:
                quota = getattr(self, "_specopd_collection_quota", None)
                if quota is None:
                    raise RuntimeError(
                        "SpecOPD global collection limit has no acknowledged replica quota"
                    )
            captured = self._specopd_collection_requests
            if (
                sample_hash >= rate
                or (limit > 0 and captured >= limit)
                or (quota is not None and captured >= quota)
            ):
                native_extra[PLAN_KEY]["max_branches"] = 0
            else:
                self._specopd_collection_requests += 1
            clean_params["extra_args"] = native_extra
        clean_params.pop("_verl_global_steps", None)
        clean_params.pop("_verl_skip_drafter_collection", None)
        if positional_params:
            args = (args[0], clean_params, *args[2:])
        else:
            kwargs = {**kwargs, "sampling_params": clean_params}
    from verl_speco.integration.vllm_rollout_capture import (
        enabled,
        generate_with_capture,
    )

    capture_config = _load_env_drafter_config()
    if enabled(capture_config) or os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1":
        from verl_speco.integration.vllm_rollout_capture import capture_trace

        capture_trace(
            "vLLM capture entry enabled=%s serving_step=%s submission_step=%s skip=%s replica=%s",
            enabled(capture_config),
            getattr(self, "global_steps", None),
            sampling_params.get("_verl_global_steps")
            if isinstance(sampling_params, dict)
            else None,
            capture_skip,
            getattr(self, "replica_rank", None),
        )
    if enabled(capture_config):
        original_generate = generate

        async def generate(*call_args, **call_kwargs):
            return await generate_with_capture(
                self,
                original_generate,
                call_args,
                call_kwargs,
                capture_config,
                skip=capture_skip,
                collection_step=collection_step,
            )

    if not bool(getattr(self, "_speco_vllm_generate_entered", False)):
        logger.warning(
            "[speco acceptance bridge] generate wrapper entered class=%s mro=%s",
            type(self).__name__,
            [cls.__name__ for cls in type(self).__mro__[:4]],
        )
        self._speco_vllm_generate_entered = True
    request_id = _vllm_generate_request_id(args, kwargs)
    if diagnostics is not None:
        timings = getattr(self, "_speco_vllm_request_engine_timings", None)
        if timings is None:
            timings = self._speco_vllm_request_engine_timings = {}
        timings[str(request_id)] = {
            "state": "engine_output_not_observed",
            "outputs": 0,
            "final_outputs": 0,
        }
    try:
        self._speco_install_request_spec_decode_capture()
        if diagnostics is not None:
            from verl_speco.integration.generation_diagnostics import (
                emit_runtime_identity,
            )

            emit_runtime_identity(
                self,
                "vllm_server",
                _speco_generate_with_request_stats_unblocked,
                self._speco_install_request_spec_decode_capture,
            )
        initialize_started = time.perf_counter() if diagnostics is not None else None
        await self._speco_ensure_initial_draft_weights()
        if diagnostics is not None:
            diagnostics["initialize_s"] = time.perf_counter() - initialize_started
        from verl_speco.integration.rollout_performance import enabled as perf_enabled

        if perf_enabled() and not getattr(self, "_speco_perf_snapshot_done", False):
            import asyncio

            lock = getattr(self, "_speco_perf_snapshot_lock", None)
            if lock is None:
                lock = self._speco_perf_snapshot_lock = asyncio.Lock()
            async with lock:
                if not getattr(self, "_speco_perf_snapshot_done", False):
                    self._speco_perf_snapshot_done = True
                    from verl_speco.integration.generation_diagnostics import (
                        emit_summary,
                    )
                    from verl_speco.integration.rollout_performance import (
                        safe_runtime_snapshot,
                    )

                    snapshot_started = time.perf_counter()
                    safe_runtime_snapshot(self, "vllm_server", "before_first_generate")
                    try:
                        snapshots = await self.collective_rpc(
                            "speco_performance_snapshot"
                        )
                        emit_summary(
                            "rollout_perf_worker_snapshots",
                            replica_rank=getattr(self, "replica_rank", None),
                            snapshots=snapshots,
                        )
                    except Exception as error:
                        emit_summary(
                            "rollout_perf_worker_snapshots_failed",
                            error=type(error).__name__,
                        )
                    emit_summary(
                        "rollout_perf_snapshot_rpc",
                        elapsed_s=time.perf_counter() - snapshot_started,
                    )
        request_started = time.perf_counter()
        revision_before = int(getattr(self, "_speco_serving_drafter_revision", 0))
        target_before = getattr(self, "global_steps", None)
        if use_idle_lease and _rollout_idle_worker_config(_load_env_drafter_config()):
            output = await _speco_generate_with_idle_lease(
                self, generate, args, kwargs, diagnostics=diagnostics
            )
        else:
            try:
                from verl_speco.integration.rollout_performance import (
                    generation_execution,
                )

                with generation_execution(self):
                    output = await generate(*args, **kwargs)
            finally:
                if diagnostics is not None:
                    diagnostics["generate_s"] = time.perf_counter() - request_started
        request_elapsed = time.perf_counter() - request_started
        extra_fields = getattr(output, "extra_fields", None)
        if isinstance(extra_fields, dict):
            revision_after = int(getattr(self, "_speco_serving_drafter_revision", 0))
            # Unscored requests must carry the same provenance key as requests
            # with exact counters or an engine fallback before batch merging.
            extra_fields.setdefault("_speco_acceptance_engine_fallback", False)
            extra_fields["_speco_drafter_revision_min"] = min(
                revision_before, revision_after
            )
            extra_fields["_speco_drafter_revision_max"] = max(
                revision_before, revision_after
            )
            extra_fields.setdefault(
                f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_id",
                str(request_id) if request_id is not None else None,
            )
            for suffix in (
                "verify_rounds",
                "draft_tokens",
                "accepted_tokens",
                "invalid_spec_tokens",
                "completion_index",
                "elapsed_sec",
            ):
                extra_fields.setdefault(
                    f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_{suffix}", None
                )
            extra_fields.setdefault("_verl_request_mean_accept_len", None)
            self._speco_add_vllm_spec_decode_extra_fields(
                extra_fields, request_id=request_id
            )
            self._speco_add_vllm_request_accept_extra_fields(output, extra_fields)
            summaries, completion_order = _pop_vllm_request_stats_for_rollout_output(
                request_id
            )
            if summaries:
                proxy_output = SimpleNamespace(
                    request_id=request_id,
                    _speco_vllm_request_accept_stats=summaries,
                    _speco_vllm_request_completion_order=completion_order,
                )
                extra_fields.update(
                    _vllm_request_accept_stats_to_scalar_extra_fields(proxy_output)
                )
            if (
                isinstance(sampling_params, dict)
                and specopd_collect
                and not extra_fields.get(PROPOSAL_KEY)
            ):
                raise RuntimeError(
                    "SpecOPD proposal channel missing from vLLM final output"
                )
            from verl_speco.integration.acceptance_metrics import (
                bridge_request_acceptance_counters,
            )

            bridge_request_acceptance_counters(extra_fields)
            if enabled(capture_config):
                from verl_speco.integration.vllm_rollout_capture import (
                    finalize_rollout_sample,
                )

                finalize_rollout_sample(output, capture_config.get("training") or {})
            if (
                _load_env_drafter_config()
                .get("training", {})
                .get("drafter_opd", {})
                .get("capture_verify_trace", False)
            ):
                from verl_speco.integration.verify_trace import finish_serving_trace

                prompt_ids = kwargs["prompt_ids"] if "prompt_ids" in kwargs else args[0]
                finish_serving_trace(
                    output,
                    prompt_ids,
                    revision_before,
                    revision_after,
                    target_version=target_before,
                )
            elapsed_key = f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_elapsed_sec"
            if (
                extra_fields.get("_verl_request_mean_accept_len") is not None
                and extra_fields.get(elapsed_key) is None
            ):
                extra_fields[elapsed_key] = request_elapsed
            if diagnostics is not None:
                for name, key in (
                    (
                        "verify_rounds",
                        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_verify_rounds",
                    ),
                    (
                        "accepted_tokens",
                        f"{SPECO_VLLM_REQUEST_STATS_EXTRA_PREFIX}_accepted_tokens",
                    ),
                    ("mean_accept_len", "_verl_request_mean_accept_len"),
                ):
                    value = extra_fields.get(key)
                    if isinstance(value, (int, float)):
                        diagnostics[name] = float(value)
        elif not bool(getattr(self, "_speco_vllm_bad_extra_fields_warned", False)):
            logger.warning(
                "[speco acceptance bridge] completed output has unsupported "
                "extra_fields type=%s output_type=%s",
                type(extra_fields).__name__,
                type(output).__name__,
            )
            self._speco_vllm_bad_extra_fields_warned = True
        if diagnostics is not None:
            tokens = getattr(output, "token_ids", None)
            diagnostics["response_tokens"] = (
                len(tokens) if isinstance(tokens, (list, tuple)) else None
            )
        return output
    finally:
        timings = getattr(self, "_speco_vllm_request_engine_timings", None)
        if isinstance(timings, dict):
            observation = timings.pop(str(request_id), None)
            if diagnostics is not None and observation is not None:
                timing = observation.pop("timing", None)
                diagnostics["engine_timing_status"] = observation
                if timing:
                    diagnostics["engine_timing"] = timing
        pending = getattr(self, "_speco_vllm_request_spec_decode_stats", None)
        if isinstance(pending, dict):
            pending.pop(str(request_id), None)
        _pop_vllm_request_stats_for_rollout_output(request_id)


async def _speco_generate_with_idle_lease(
    self, generate, args, kwargs, *, diagnostics=None
):
    import asyncio

    initialize_started = time.perf_counter() if diagnostics is not None else None
    await self._speco_ensure_initial_draft_weights()
    if diagnostics is not None:
        diagnostics["idle_lease_path"] = True
        diagnostics["initialize_s"] = (
            diagnostics.get("initialize_s", 0.0)
            + time.perf_counter()
            - initialize_started
        )
    drafter_cfg = _load_env_drafter_config()
    replica_rank = int(getattr(self, "replica_rank", 0) or 0)
    lease_lock = getattr(self, "_speco_rollout_lease_lock", None)
    if lease_lock is None:
        lease_lock = asyncio.Lock()
        self._speco_rollout_lease_lock = lease_lock
    lock_started = time.perf_counter() if diagnostics is not None else None
    async with lease_lock:
        if diagnostics is not None:
            diagnostics["lease_lock_s"] = time.perf_counter() - lock_started
        active_requests = int(getattr(self, "_speco_rollout_active_requests", 0) or 0)
        if active_requests == 0:
            self._speco_rollout_release_verified = True
            lease_workers = _rollout_idle_worker_ids_for_replica(
                drafter_cfg,
                replica_rank,
            )
            acquire_started = time.perf_counter() if diagnostics is not None else None
            if diagnostics is not None:
                diagnostics["lease_acquire_called"] = True
            lease_acquired, lease_wait_s = await acquire_rollout_resource_lease(
                _rollout_idle_event_bus_name(drafter_cfg),
                worker_ids=lease_workers,
                event={
                    "worker_id": _rollout_idle_worker_id_for_replica(
                        drafter_cfg, replica_rank
                    ),
                    "replica_rank": replica_rank,
                    "memory_released": False,
                    "idle_confidence": "confirmed",
                    "release_source": "runtime_request_started",
                },
            )
            if diagnostics is not None:
                diagnostics["lease_acquire_s"] = time.perf_counter() - acquire_started
                diagnostics["lease_acquired"] = bool(lease_acquired)
            self._speco_rollout_resource_lease_active = lease_acquired
            self._speco_rollout_resource_lease_workers = lease_workers
            if lease_acquired:
                logger.warning(
                    "[BubbleTime] rollout_resource_lease_acquired "
                    "runtime=vllm replica_rank=%s workers=%s wait_s=%.4f",
                    replica_rank,
                    lease_workers,
                    lease_wait_s,
                )
            else:
                logger.warning(
                    "[BubbleTime] rollout_resource_lease_unavailable "
                    "runtime=vllm replica_rank=%s workers=%s "
                    "fallback=speculative_event",
                    replica_rank,
                    lease_workers,
                )
                _emit_rollout_idle_worker_event(
                    drafter_cfg=drafter_cfg,
                    replica_rank=replica_rank,
                    event_type="GENERATION_STARTED",
                )
        self._speco_rollout_active_requests = active_requests + 1
    request_completed = False
    request_completed_ts = None
    generate_started = time.perf_counter() if diagnostics is not None else None
    try:
        from verl_speco.integration.rollout_performance import generation_execution

        with generation_execution(self):
            output = await generate(*args, **kwargs)
        request_completed = True
        request_completed_ts = time.time()
    finally:
        release_started = time.perf_counter() if diagnostics is not None else None
        if diagnostics is not None:
            diagnostics["generate_s"] = release_started - generate_started
        if not request_completed:
            self._speco_rollout_release_verified = False
        async with lease_lock:
            remaining_requests = max(
                int(getattr(self, "_speco_rollout_active_requests", 1) or 1) - 1,
                0,
            )
            self._speco_rollout_active_requests = remaining_requests
            if remaining_requests == 0:
                release_verified = bool(
                    getattr(self, "_speco_rollout_release_verified", False)
                )
                lease_active = bool(
                    getattr(self, "_speco_rollout_resource_lease_active", False)
                )
                released = False
                if lease_active:
                    released = await release_rollout_resource_lease(
                        _rollout_idle_event_bus_name(drafter_cfg),
                        worker_ids=tuple(
                            getattr(
                                self,
                                "_speco_rollout_resource_lease_workers",
                                (),
                            )
                        ),
                        event={
                            "worker_id": _rollout_idle_worker_id_for_replica(
                                drafter_cfg, replica_rank
                            ),
                            "replica_rank": replica_rank,
                            "memory_released": release_verified,
                            "request_completed_ts": request_completed_ts,
                            "release_source": (
                                "runtime_request_finalized"
                                if release_verified
                                else "runtime_request_failed"
                            ),
                        },
                    )
                if not released:
                    if lease_active:
                        logger.warning(
                            "[BubbleTime] rollout_resource_lease_release_failed "
                            "runtime=vllm replica_rank=%s workers=%s "
                            "fallback=speculative_event",
                            replica_rank,
                            tuple(
                                getattr(
                                    self,
                                    "_speco_rollout_resource_lease_workers",
                                    (),
                                )
                            ),
                        )
                    _emit_rollout_idle_worker_event(
                        drafter_cfg=drafter_cfg,
                        replica_rank=replica_rank,
                        event_type="WORKER_IDLE",
                        memory_released=release_verified,
                        release_source=(
                            "runtime_request_finalized"
                            if release_verified
                            else "runtime_request_failed"
                        ),
                    )
                self._speco_rollout_resource_lease_active = False
                self._speco_rollout_release_verified = False
        if diagnostics is not None:
            diagnostics["release_s"] = time.perf_counter() - release_started
    # Only the outer generate() drains acceptance counters. Draining here
    # consumed them before that wrapper overwrote the output with zeros.
    return output


def _build_speco_vllm_http_server_class(upstream_module: Any):
    upstream_cls = upstream_module.vLLMHttpServer
    from verl_speco.integration.lifecycle_timing import install_server_lifecycle_timing

    install_server_lifecycle_timing(upstream_cls)
    drafter_config_env = os.getenv(SPECO_DRAFTER_CONFIG_ENV)
    if issubclass(upstream_cls, _SpecoVLLMHttpServerMixin):
        # A disabled run clears the environment. Do not restore a previous
        # job's drafter from the shared server class when that happens.
        upstream_cls._speco_drafter_config_env = drafter_config_env
        return upstream_cls
    if bool(getattr(upstream_cls, "_speco_vllm_http_methods_patched", False)):
        # Ray imports the base by reference in a fresh process. Keep the
        # patched methods on the by-value subclass as well; inheriting them
        # loses launch config restoration and proposal capture after import.
        namespace = {
            "__module__": __name__,
            "_speco_drafter_config_env": drafter_config_env,
        }
        from functools import wraps

        def own_bridge(method):
            @wraps(method)
            async def routed(self, *args, **kwargs):
                return await method(self, *args, **kwargs)

            return routed

        for name in (
            "launch_server",
            "run_server",
            "generate",
            "speco_generate_probe",
            "clear_kv_cache",
        ):
            method = getattr(upstream_cls, name, None)
            if method is not None:
                # Cloudpickle removes class entries identical to inherited
                # entries. A distinct forwarding closure must retain this
                # bridge even when the imported base is pristine remotely.
                namespace[name] = own_bridge(method)
        return type(
            "SpecoVLLMHttpServer",
            (_SpecoVLLMHttpServerMixin, upstream_cls),
            namespace,
        )
    return type(
        "SpecoVLLMHttpServer",
        (_SpecoVLLMHttpServerMixin, upstream_cls),
        {
            "__module__": __name__,
            "_speco_drafter_config_env": drafter_config_env,
        },
    )


def _log_capture_server_binding(server):
    config = _load_env_drafter_config()
    if not (
        (config.get("training") or {}).get("collect_hidden_states_from_vllm")
        or os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1"
    ):
        return
    method = getattr(server, "generate", None)
    function = getattr(method, "__func__", method)
    code = getattr(function, "__code__", None)
    from verl_speco.integration import vllm_rollout_capture as capture_module

    capture_path = capture_module.__file__
    with open(capture_path, "rb") as capture_file:
        capture_hash = hashlib.sha256(capture_file.read()).hexdigest()[:16]
    print(
        "[vLLM capture server_binding] "
        f"pid={os.getpid()} class={type(server).__module__}.{type(server).__qualname__} "
        f"generate={getattr(function, '__module__', None)}.{getattr(function, '__qualname__', None)} "
        f"file={getattr(code, 'co_filename', None)} "
        f"bridge={getattr(function, '_speco_vllm_http_method_bridge', False)} "
        f"mixin={isinstance(server, _SpecoVLLMHttpServerMixin)} "
        f"diagnostic_revision=3 capture_file={capture_path} capture_disk_sha256={capture_hash}",
        flush=True,
    )


class _SpecoVLLMHttpServerActorClass:
    """Keep the worker setup hook when upstream supplies its own runtime env."""

    _SETUP_HOOK_PATH = (
        "verl_speco.integration.verl_npu_vllm_compat."
        "install_verl_npu_vllm_worker_process_compat"
    )
    _SETUP_HOOK_ENV_VAR = "__RAY_WORKER_PROCESS_SETUP_HOOK_ENV_VAR"

    def __init__(self, actor_class: Any, drafter_config_env: str | None = None):
        self._actor_class = actor_class
        self._drafter_config_env = drafter_config_env

    def options(self, **options):
        runtime_env = dict(options.get("runtime_env", {}) or {})
        env_vars = dict(runtime_env.get("env_vars", {}) or {})
        if self._drafter_config_env:
            env_vars[SPECO_DRAFTER_CONFIG_ENV] = self._drafter_config_env
        for name in ("VERL_SPECO_PHASE_TIMING", "VERL_SPECO_DIAGNOSTIC_ROLLOUT_PERF"):
            if name in os.environ:
                env_vars.setdefault(name, os.environ[name])
        env_vars[self._SETUP_HOOK_ENV_VAR] = self._SETUP_HOOK_PATH
        # The HTTP server is a new Ray actor, not a child process of the
        # rollout WorkerDict. Ray does not inherit WorkerDict's process env.
        # Its EngineCore/model workers do inherit the HTTP actor env, so carry
        # the run-scoped acceptance sidecar locator across this actor boundary.
        drafter_env = get_drafter_config_env()
        if drafter_env and _vllm_spec_decode_sidecar_dir():
            env_vars.setdefault(SPECO_DRAFTER_CONFIG_ENV, drafter_env)
        runtime_env["env_vars"] = env_vars
        # Ray serializes per-actor runtime_env values as JSON before starting
        # the worker.  A callable works for ray.init(), but remains a raw
        # function in ActorClass.options() on supported Ray releases.  Use the
        # importable module path and populate Ray's worker bootstrap env var so
        # the guard runs before the actor class is deserialized.
        runtime_env["worker_process_setup_hook"] = self._SETUP_HOOK_PATH
        return self._actor_class.options(**{**options, "runtime_env": runtime_env})

    def remote(self, *args, **kwargs):
        return self.options().remote(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._actor_class, name)


def _remote_speco_vllm_http_server(
    ray_module: Any, server_cls: type[Any], *, drafter_config_env: str | None = None
) -> Any:
    """Create the HTTP actor with import compatibility active at process start."""
    if drafter_config_env is not None:
        snapshot = _parse_env_drafter_config(drafter_config_env)
        if _drafter_algorithm(snapshot) != "DSPINE" or not isinstance(
            snapshot.get("enable_drafter_training"), bool
        ):
            raise RuntimeError(
                "Missing DSpine fixed/online configuration before creating the rollout server."
            )
        # An earlier bridge installation may hold the opposite training
        # mode. Capture a private class AND the actor birth environment:
        # a cached forkserver cannot observe a later os.environ mutation.
        server_cls = type(
            server_cls.__name__,
            (server_cls,),
            {"__module__": __name__, "_speco_drafter_config_env": drafter_config_env},
        )
    return _SpecoVLLMHttpServerActorClass(
        ray_module.remote(server_cls),
        getattr(server_cls, "_speco_drafter_config_env", None)
        or get_drafter_config_env(),
    )


def _patch_upstream_vllm_http_server_methods(upstream_cls: type[Any]) -> bool:
    """Patch methods before ``ray.remote`` builds the actor method table.

    Ray discovers actor methods when ``ray.remote(cls)`` is evaluated.  A
    dynamically-created subclass can retain its class name while inherited
    remote method metadata still points at functions collected from the
    upstream class.  Install the bridge on that class first so both Ray's
    method table and normal Python dispatch see the same wrappers.
    """

    from verl_speco.integration.lifecycle_timing import install_server_lifecycle_timing

    install_server_lifecycle_timing(upstream_cls)
    current_generate = getattr(upstream_cls, "generate", None)
    if bool(getattr(current_generate, "_speco_vllm_http_method_bridge", False)):
        return True

    import inspect

    helper_names = (
        "speco_dspine_reset_kv_cache",
        "speco_dspine_update_rpc",
        "_speco_rollout_admission",
        "speco_close_rollout_admission",
        "speco_wait_rollout_idle",
        "speco_resume_rollout_admission",
        "speco_set_serving_drafter_revision",
        "speco_set_rollout_capture_allowed",
        "_speco_request_id_from_generate_call",
        "_speco_pop_vllm_spec_decode_stats",
        "_speco_capture_request_spec_decode_stats",
        "_speco_install_request_spec_decode_capture",
        "_speco_add_vllm_spec_decode_extra_fields",
        "_speco_ensure_initial_draft_weights",
        "_speco_add_vllm_request_accept_extra_fields",
    )
    for name in helper_names:
        setattr(
            upstream_cls,
            name,
            inspect.getattr_static(_SpecoVLLMHttpServerMixin, name),
        )

    original_launch_server = upstream_cls.launch_server
    original_run_server = upstream_cls.run_server
    original_generate = upstream_cls.generate

    original_clear_cache = getattr(upstream_cls, "clear_kv_cache", None)
    if callable(original_clear_cache):

        async def clear_cache(self, *args, **kwargs):
            if getattr(self, "_speco_ascend_dspine_rl", False):
                return await self.speco_dspine_reset_kv_cache(*args, **kwargs)
            return await original_clear_cache(self, *args, **kwargs)

        upstream_cls.clear_kv_cache = clear_cache

    async def launch_server_with_speco_stats(self, *args, **kwargs):
        self._speco_vllm_spec_decode_pending_stats = _new_vllm_spec_decode_stats()
        self._speco_vllm_request_spec_decode_stats = {}
        self._speco_vllm_spec_decode_logger_factory_installed = False
        self._speco_vllm_spec_decode_logger_record_count = 0
        self._speco_vllm_spec_decode_logger_nonempty_count = 0
        self._speco_vllm_spec_decode_empty_source_warned = False
        install_vllm_runtime_observability()
        drafter_cfg, _ = _ensure_vllm_server_drafter_env(
            self.config, getattr(type(self), "_speco_drafter_config_env", None)
        )
        _log_capture_server_binding(self)
        _configure_initial_weights(self, drafter_cfg)
        _ensure_vllm_drafter_speculative_config_from_env(self.config)
        return await original_launch_server(self, *args, **kwargs)

    async def run_server_with_speco_stats(self, args):
        try:
            from vllm.v1.engine.async_llm import AsyncLLM
        except Exception:  # noqa: BLE001
            return await original_run_server(self, args)

        original_from_vllm_config_attr = inspect.getattr_static(
            AsyncLLM, "from_vllm_config"
        )
        original_from_vllm_config = AsyncLLM.from_vllm_config
        try:
            original_signature = inspect.signature(
                original_from_vllm_config_attr.__func__
            )
        except (AttributeError, TypeError, ValueError):
            original_signature = None

        def from_vllm_config_with_speco_stats(cls, *call_args, **call_kwargs):
            del cls
            install_vllm_runtime_observability()
            stat_loggers = list(call_kwargs.get("stat_loggers") or [])
            stat_loggers.append(_build_speco_vllm_stat_logger(self))
            call_kwargs["stat_loggers"] = stat_loggers
            self._speco_vllm_spec_decode_logger_factory_installed = True
            return original_from_vllm_config(*call_args, **call_kwargs)

        if original_signature is not None:
            from_vllm_config_with_speco_stats.__signature__ = original_signature
        AsyncLLM.from_vllm_config = classmethod(from_vllm_config_with_speco_stats)
        try:
            return await original_run_server(self, args)
        finally:
            AsyncLLM.from_vllm_config = original_from_vllm_config_attr

    async def generate_with_speco_stats(self, *args, **kwargs):
        return await _speco_generate_with_request_stats(
            self, original_generate.__get__(self, type(self)), args, kwargs
        )

    async def generate_probe_with_speco_stats(self, *args, **kwargs):
        return await _speco_generate_with_request_stats_unblocked(
            self, original_generate.__get__(self, type(self)), args, kwargs
        )

    setattr(launch_server_with_speco_stats, "_speco_vllm_http_method_bridge", True)
    setattr(run_server_with_speco_stats, "_speco_vllm_http_method_bridge", True)
    setattr(generate_with_speco_stats, "_speco_vllm_http_method_bridge", True)
    upstream_cls.launch_server = launch_server_with_speco_stats
    upstream_cls.run_server = run_server_with_speco_stats
    upstream_cls.generate = generate_with_speco_stats
    upstream_cls.speco_generate_probe = generate_probe_with_speco_stats
    upstream_cls._speco_vllm_http_methods_patched = True
    return True


def install_upstream_vllm_runtime_bridge() -> bool:
    """Patch upstream verl vLLM rollout classes in the current process."""

    global _VLLM_REPLICA_PATCHED
    install_vllm_runtime_observability()

    try:
        import ray

        from verl.workers.rollout import replica as replica_module
        from verl.workers.rollout.vllm_rollout import vllm_async_server
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[BubbleTime] unable to install SPECO vLLM runtime bridge: %s",
            exc,
            exc_info=True,
        )
        return False

    upstream_replica = getattr(vllm_async_server, "vLLMReplica", None)
    if upstream_replica is None:
        logger.warning(
            "[BubbleTime] unable to install SPECO vLLM runtime bridge: "
            "vLLMReplica not found"
        )
        return False

    _patch_upstream_vllm_http_server_methods(vllm_async_server.vLLMHttpServer)
    # Early worker bootstrap can precede configuration; refresh on reinstall.
    speco_http_server_cls = _build_speco_vllm_http_server_class(vllm_async_server)
    if bool(getattr(upstream_replica, "_speco_vllm_replica_bridge", False)):
        # configure_vllm_runtime_from_config can run again after the worker has
        # restored its full config. Do not retain the earlier class snapshot.
        vllm_async_server.vLLMHttpServer = _build_speco_vllm_http_server_class(
            vllm_async_server
        )
        registry = getattr(replica_module, "RolloutReplicaRegistry", None)
        if registry is not None and hasattr(registry, "_registry"):
            registry._registry["vllm"] = lambda: upstream_replica
        _VLLM_REPLICA_PATCHED = True
        return True

    upstream_replica_base = cast(type[Any], upstream_replica)

    def _speco_vllm_replica_init(self, *args, **kwargs):
        # ``LLMServerManager`` creates replicas after the actor worker has
        # restored its raw config. Pass the upstream replica a private copy that
        # excludes SPECO's extension while the runtime receives it via env.
        replica_args = list(args)
        replica_kwargs = dict(kwargs)
        replica_config = replica_kwargs.get(
            "config", replica_args[1] if len(replica_args) >= 2 else None
        )
        context = _get_nested(
            replica_config, ("engine_kwargs", _DSPINE_ROLLOUT_CONFIG_KEY)
        )
        if "config" in replica_kwargs:
            replica_kwargs["config"] = _rollout_config_without_drafter(
                replica_kwargs["config"]
            )
        elif len(replica_args) >= 2:
            replica_args[1] = _rollout_config_without_drafter(replica_args[1])
        upstream_replica_base.__init__(self, *replica_args, **replica_kwargs)
        live_server_cls = _build_speco_vllm_http_server_class(vllm_async_server)
        self.server_class = _remote_speco_vllm_http_server(
            ray, live_server_cls, drafter_config_env=context
        )

    SpecoVLLMReplica = types.new_class(
        "SpecoVLLMReplica",
        (upstream_replica_base,),
        exec_body=lambda namespace: namespace.update(
            {"__init__": _speco_vllm_replica_init}
        ),
    )

    SpecoVLLMReplica.__module__ = __name__
    setattr(SpecoVLLMReplica, "_speco_vllm_replica_bridge", True)
    # Some verl 0.9 Ray workers resolve the server class from the module at
    # actor construction time rather than from ``replica.server_class``. Patch
    # both entry points; otherwise the replica bridge is present but the live
    # HTTP actor remains the unmodified upstream class.
    vllm_async_server.vLLMHttpServer = speco_http_server_cls
    vllm_async_server.vLLMReplica = SpecoVLLMReplica
    registry = getattr(replica_module, "RolloutReplicaRegistry", None)
    if registry is not None and hasattr(registry, "_registry"):
        registry._registry["vllm"] = lambda: SpecoVLLMReplica
    patch_vllm_server_adapter_update()
    _VLLM_REPLICA_PATCHED = True
    logger.warning(
        "[BubbleTime] installed SPECO vLLM runtime bridge: replica_cls=%s "
        "server_cls=%s",
        getattr(SpecoVLLMReplica, "__name__", type(SpecoVLLMReplica).__name__),
        getattr(
            speco_http_server_cls, "__name__", type(speco_http_server_cls).__name__
        ),
    )
    return True


def configure_vllm_runtime_from_config(config: Any) -> dict[str, Any]:
    """Inject vLLM launch kwargs needed by SPECO online drafter rollout."""

    if _rollout_name(config) != "vllm":
        return {}
    drafter_cfg = _drafter_config_from_config(config)
    rollout_cfg = _rollout_config_from_config(config)
    rollout_engine_kwargs = _get_nested(rollout_cfg, ("engine_kwargs",))
    if _has_config_field(rollout_engine_kwargs, _DSPINE_ROLLOUT_CONFIG_KEY):
        with _open_dict_if_needed(rollout_engine_kwargs):
            del rollout_engine_kwargs[_DSPINE_ROLLOUT_CONFIG_KEY]
    enabled = bool(drafter_cfg.get("enable"))
    opd_cfg = drafter_cfg.get("training", {}).get("drafter_opd", {})
    if opd_cfg.get("enable", False):
        if not enabled or not opd_cfg.get("capture_verify_trace", False):
            raise ValueError(
                "Draft-OPD requires drafter.enable and capture_verify_trace"
            )
        if _drafter_algorithm(drafter_cfg) not in {"DFLASH", "DSPARK"}:
            raise ValueError("Draft-OPD supports DFLASH and DSPARK")
        is_dflash = _drafter_algorithm(drafter_cfg) == "DFLASH"
        block_key = "dflash_block_size" if is_dflash else "dspark_block_size"
        block_size = int(drafter_cfg["training"].get(block_key, 16 if is_dflash else 7))
        capacity = block_size - int(is_dflash)
        verify_tokens = drafter_cfg.get("rollout", {}).get("spec_verify_tokens")
        if verify_tokens != capacity:
            raise ValueError(
                "Draft-OPD requires rollout.spec_verify_tokens to match training draft capacity: "
                f"spec_verify_tokens={verify_tokens}, {block_key}={block_size}, "
                f"expected spec_verify_tokens={capacity}. "
                "DFlash block_size includes the anchor; DSpark block_size counts draft positions."
            )
        if _get_nested(config, ("trainer", "device"), "cuda") not in {"cuda", "npu"}:
            raise ValueError("Draft-OPD requires CUDA or Ascend NPU")
        if drafter_cfg["training"].get("packing", {}).get("enable", False):
            raise ValueError("Draft-OPD currently requires packing.enable=false")
    if not enabled:
        clear_drafter_config_env()
        # V1 creates standalone rollout replicas even without speculative
        # decoding.  They still receive the SPECO extension field in the raw
        # config, so install the replica bridge that removes it before VERL
        # instantiates its upstream RolloutConfig dataclass.
        install_upstream_vllm_runtime_bridge()
        return {}

    run_dir = _get_nested(config, ("trainer", "default_local_dir"), None)
    engine_kwargs = _ensure_nested_mapping(
        config, ("actor_rollout_ref", "rollout", "engine_kwargs", "vllm")
    )
    from verl_speco.integration.vllm_rollout_capture import validate_config

    validate_config(drafter_cfg, _rollout_config_from_config(config), engine_kwargs)
    if (drafter_cfg.get("training") or {}).get("collect_hidden_states_from_vllm"):
        from verl_speco.integration import vllm_rollout_capture as capture_module

        logger.warning(
            "vLLM capture startup diagnostic_revision=3 runtime_file=%s capture_file=%s "
            "algorithm=%s diagnostics=%s",
            __file__,
            capture_module.__file__,
            drafter_cfg.get("speculative_algorithm"),
            os.getenv("SPECO_CAPTURE_DIAGNOSTICS"),
        )
    # SpecOPD MRV2 transports complete verified proposals in their own model
    # results. Preserve vLLM's async scheduling default and explicit overrides,
    # exactly as for Draft-OPD; placeholders are never used as proposal IDs.
    additional_config = _get_nested(engine_kwargs, ("additional_config",), {}) or {}
    additional_config = dict(additional_config)
    # Keep private transport metadata out of platform additional_config: some
    # Ascend paths expand that dictionary into a strict VllmConfig constructor.
    sidecar_dir = additional_config.pop(SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY, None)
    sidecar_dir = sidecar_dir or drafter_cfg.get(SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY)
    sidecar_enabled = _vllm_acceptance_sidecar_enabled(drafter_cfg)
    if not sidecar_enabled:
        sidecar_dir = None
    if sidecar_enabled and run_dir and not sidecar_dir:
        # Checkpoint directories are commonly reused for retries and resumes.
        # Keep cumulative worker counters per run so stale PID files cannot
        # affect the first acceptance metric of a new launch.
        sidecar_dir = os.path.join(
            os.fspath(run_dir), ".spec_decode_stats", f"run-{uuid.uuid4().hex}"
        )
        sidecar_dir = os.path.abspath(sidecar_dir)

    drafter_env_payload = _vllm_drafter_env_payload(drafter_cfg)
    if run_dir or not sidecar_enabled:
        runtime_drafter = _ensure_nested_mapping(
            config, ("actor_rollout_ref", "rollout", "drafter")
        )
        _set_child(runtime_drafter, SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY, sidecar_dir)
        drafter_env_payload[SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY] = sidecar_dir
    drafter_config_env = json.dumps(drafter_env_payload, sort_keys=True)
    set_drafter_config_env(drafter_config_env)
    if _drafter_algorithm(drafter_cfg) == "DSPINE":
        # The trainer temporarily hides rollout.drafter from verl. Pass the
        # mode via the typed engine_kwargs container, outside its vllm map.
        # The replica bridge removes it before creating the upstream engine.
        _set_child(
            _ensure_child_mapping(rollout_cfg, "engine_kwargs"),
            _DSPINE_ROLLOUT_CONFIG_KEY,
            drafter_config_env,
        )

    speculative_config = build_vllm_speculative_config_from_drafter(
        drafter_cfg, rollout_cfg=rollout_cfg
    )
    bridge_installed = install_upstream_vllm_runtime_bridge()
    idle_bus_name = _get_nested(
        drafter_cfg,
        ("training", "scheduler", "idle_worker", "event_bus_name"),
        "",
    )
    idle_strategy = _get_nested(
        drafter_cfg,
        ("training", "scheduler", "execution", "strategy"),
        "",
    )
    logger.warning(
        "[BubbleTime] configured vLLM SPECO runtime: bridge_installed=%s "
        "idle_strategy=%s idle_event_bus=%s drafter_enabled=%s",
        bridge_installed,
        idle_strategy,
        idle_bus_name or os.getenv(SPECO_ROLLOUT_IDLE_EVENT_BUS_ENV) or "",
        enabled,
    )

    if run_dir:
        _set_child(engine_kwargs, "additional_config", additional_config)
    existing_spec = _get_nested(engine_kwargs, ("speculative_config",), None)
    merged_speculative_config = _merge_speculative_config(
        existing_spec, speculative_config
    )
    assert_lossless_vllm_speculative_config(
        merged_speculative_config,
        allow_lossy=bool(
            _bool_or_none(
                _get_nested(
                    drafter_cfg, ("vllm", "allow_lossy_speculative_sampling"), False
                )
            )
        ),
    )
    _enforce_specopd_proposal_width(drafter_cfg, rollout_cfg, merged_speculative_config)
    _enforce_mrv2_dspark_runtime_contract(speculative_config, merged_speculative_config)
    _validate_final_eagle3_norm(drafter_cfg, merged_speculative_config)
    _validate_final_vllm_lilicorr_config(
        drafter_cfg, merged_speculative_config, engine_kwargs
    )
    if (
        _drafter_algorithm(drafter_cfg) == "DSPINE"
        and merged_speculative_config != speculative_config
    ):
        raise ValueError(
            "engine_kwargs.vllm.speculative_config cannot override the DSpine contract."
        )
    _set_child(engine_kwargs, "speculative_config", merged_speculative_config)
    if bool(drafter_cfg.get("enable")):
        _set_child(
            engine_kwargs, "worker_extension_cls", SPECO_VLLM_WORKER_EXTENSION_CLS
        )
    if bool(merged_speculative_config.get("enforce_eager")):
        _set_child(engine_kwargs, "enforce_eager", True)
    return speculative_config


def _draft_zmq_handle_from_base(zmq_handle: str) -> str:
    if zmq_handle.endswith(".sock"):
        return f"{zmq_handle[:-5]}-draft.sock"
    return f"{zmq_handle}-draft"


def _named_weight_iter(weights: Any) -> Iterable[tuple[str, Any]]:
    if hasattr(weights, "items"):
        return weights.items()
    return weights


def _draft_publish_bucket_plan(
    weights: Any, configured_mb: int
) -> tuple[int, int, int]:
    """Bound a bucket by the complete payload; never split or reorder weights.

    Only inspect repeatable mappings. One-shot iterators retain upstream sizing
    and report unknown bytes, so planning cannot consume their contents.
    """
    if not isinstance(weights, dict):
        return configured_mb, -1, -1
    payload_bytes = 0
    for tensor in weights.values():
        if not hasattr(tensor, "numel") or not hasattr(tensor, "element_size"):
            return configured_mb, -1, -1
        payload_bytes += tensor.numel() * tensor.element_size()
    required_mb = max(1, (payload_bytes + (1 << 20) - 1) // (1 << 20))
    return min(configured_mb, required_mb), payload_bytes, len(weights)


def _resolve_vllm_draft_update_use_shm(
    adapter: Any, training_cfg: dict[str, Any]
) -> bool:
    env_forced = _bool_or_none(os.getenv(SPECO_VLLM_DRAFT_UPDATE_USE_SHM_ENV))
    if env_forced is not None:
        return env_forced
    forced = _bool_or_none(training_cfg.get("draft_update_use_shm", None))
    if forced is not None:
        return forced
    config_forced = _bool_or_none(
        _first_present(
            _get_nested(
                getattr(adapter, "config", None),
                ("drafter", "training", "draft_update_use_shm"),
                None,
            ),
            _get_nested(
                getattr(adapter, "config", None),
                ("rollout", "drafter", "training", "draft_update_use_shm"),
                None,
            ),
            _get_nested(
                getattr(adapter, "config", None),
                (
                    "actor_rollout_ref",
                    "rollout",
                    "drafter",
                    "training",
                    "draft_update_use_shm",
                ),
                None,
            ),
        )
    )
    if config_forced is not None:
        return config_forced
    return bool(getattr(adapter, "use_shm", False)) or _is_vllm_ascend_runtime_hint()


def _draft_param_name_candidates(name: str) -> list[str]:
    prefixes = ("module.", "_orig_mod.", "draft_model.", "model.draft_model.")
    bases = []
    pending = [name]
    while pending:
        candidate = pending.pop(0)
        if candidate in bases:
            continue
        bases.append(candidate)
        for prefix in prefixes:
            if candidate.startswith(prefix):
                pending.append(candidate[len(prefix) :])

    candidates = []
    for candidate in bases:
        candidates.append(candidate)
        if "midlayer." in candidate:
            candidates.append(candidate.replace("midlayer.", "model.layers.0."))
        engine_name = _dflash2_engine_param_name(candidate)
        if engine_name != candidate:
            candidates.append(engine_name)
    for candidate in list(candidates):
        if not candidate.startswith("model."):
            candidates.append(f"model.{candidate}")
    return list(dict.fromkeys(candidates))


def _draft_fused_param_candidates(name: str) -> list[tuple[str, Any]]:
    mappings = (
        (".qkv_proj.", ".q_proj.", "q"),
        (".qkv_proj.", ".k_proj.", "k"),
        (".qkv_proj.", ".v_proj.", "v"),
        (".gate_up_proj.", ".gate_proj.", 0),
        (".gate_up_proj.", ".up_proj.", 1),
    )
    candidates = []
    for candidate in _draft_param_name_candidates(name):
        for fused_name, shard_name, shard_id in mappings:
            if shard_name in candidate:
                candidates.append((candidate.replace(shard_name, fused_name), shard_id))
    return list(dict.fromkeys(candidates))


def _load_draft_param(param: Any, tensor: Any, shard_id: Any = None) -> None:
    param_data = getattr(param, "data", None)
    device = getattr(param, "device", getattr(param_data, "device", None))
    dtype = getattr(param, "dtype", getattr(param_data, "dtype", None))
    tensor = tensor.to(device=device, dtype=dtype)
    weight_loader = getattr(param, "weight_loader", None)
    if callable(weight_loader):
        if shard_id is None:
            weight_loader(param, tensor)
        else:
            weight_loader(param, tensor, shard_id)
        return
    param.data.copy_(tensor, non_blocking=True)


def _ensure_vllm_server_handle(adapter: Any) -> None:
    if (
        getattr(adapter, "rollout_rank", None) != 0
        or getattr(adapter, "server_handle", None) is not None
    ):
        return
    import ray

    prefix = adapter._get_server_name_prefix()
    adapter.server_handle = ray.get_actor(
        f"{prefix}server_{adapter.replica_rank}_{adapter.node_rank}"
    )


async def _maybe_call_vllm_server_method(
    adapter: Any, method_name: str, *args, **kwargs
) -> Any:
    if getattr(adapter, "rollout_rank", None) != 0:
        return None
    _ensure_vllm_server_handle(adapter)
    method = getattr(adapter.server_handle, method_name, None)
    if method is None or not hasattr(method, "remote"):
        return None
    from verl_speco.integration.phase_timing import phase_span

    with phase_span(
        "draft_control_rpc",
        method=method_name,
        replica_rank=getattr(adapter, "replica_rank", None),
    ):
        return await method.remote(*args, **kwargs)


@contextmanager
def _ipc_safe_allocator(enabled: bool):
    """Stage the IPC buckets in non-expandable CUDA segments.

    CUDA tensors shared over IPC out of an expandable segment carry an fd-based
    handle that the receiver can only import through ``pidfd_getfd`` (Linux >=
    5.6); on older kernels the rollout worker fails the whole draft update with
    "does not support the pidfd_getfd syscall". verl's own actor->rollout sync
    flips expandable segments off around its send for the same reason. Torch has
    no public getter for the prior state, so this guard deliberately leaves them
    OFF instead of guessing: turning them on after the send would poison later
    allocations in environments that never enabled them (e.g.
    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False``), while verl's own
    sync re-enables them at the end of every step on the verl versions that use
    them at all. A verl without the helper never enabled expandable segments,
    and the ImportError guard then leaves the allocator untouched.
    """
    if not enabled:
        yield
        return
    try:
        from verl.utils.device import set_expandable_segments
    except ImportError:
        yield
        return
    set_expandable_segments(False)
    try:
        yield
    finally:
        # Torch has no getter for the live setting, so restore only what the
        # process explicitly asked for: re-enable expandable segments when
        # PYTORCH_CUDA_ALLOC_CONF requests them, and otherwise leave them off
        # (re-enabling unconditionally would poison later allocations in runs
        # that never turned them on; verl's own per-step sync re-enables them
        # where it wants them).
        if "expandable_segments:True" in os.getenv("PYTORCH_CUDA_ALLOC_CONF", ""):
            set_expandable_segments(True)


class _DraftShmAckSocket:
    """Bound the synchronous reply wait of a draft-only SHM sender."""

    def __init__(
        self,
        socket,
        receiver_future,
        channel: str,
        timeout_s: int,
        *,
        send_deadline=None,
    ):
        self.socket = socket
        self.receiver_future = receiver_future
        self.channel = channel
        self.timeout_s = timeout_s
        self.send_deadline = send_deadline

    def __getattr__(self, name):
        return getattr(self.socket, name)

    def recv(self, flags=0, *args, **kwargs):
        import zmq

        deadline = self.send_deadline
        if deadline is None:
            deadline = time.monotonic() + self.timeout_s
        while True:
            if self.receiver_future is not None and self.receiver_future.done():
                self.receiver_future.result()
                self.receiver_future = None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"SPECO draft SHM ACK timed out for {self.channel}")
            if self.socket.poll(min(1000, max(1, int(remaining * 1000))), zmq.POLLIN):
                try:
                    return self.socket.recv(flags | zmq.NOBLOCK, *args, **kwargs)
                except zmq.Again:
                    continue


async def speco_vllm_update_draft_weights(
    self, weights: Any, *args, global_steps: int | None = None, **kwargs
):
    """Update only vLLM draft/speculative model weights from a ServerAdapter."""

    del args
    drafter_cfg = _load_env_drafter_config()
    is_dspine = _drafter_algorithm(drafter_cfg) == "DSPINE"
    if is_dspine and drafter_cfg.get("enable_drafter_training") is not True:
        raise RuntimeError("Fixed DSpine does not accept draft-weight publication.")
    if not weights:
        if is_dspine:
            raise ValueError("Empty DSpine weight publication.")
        return
    training_cfg = drafter_cfg.get("training") or {}
    shm_ack_timeout = training_cfg.get("draft_update_shm_ack_timeout_s")
    if shm_ack_timeout is not None:
        shm_ack_timeout = _positive_int_or_none(shm_ack_timeout)
        if shm_ack_timeout is None:
            raise ValueError("draft_update_shm_ack_timeout_s must be positive")
    bucket_mb = _positive_int_or_none(
        training_cfg.get("draft_update_weights_bucket_megabytes")
    )
    if bucket_mb is None:
        bucket_mb = self.config.checkpoint_engine.update_weights_bucket_megabytes
    configured_bucket_mb = int(bucket_mb)
    bucket_mb, payload_bytes, tensor_count = _draft_publish_bucket_plan(
        weights, configured_bucket_mb
    )
    pause_generation = bool(training_cfg.get("draft_update_pause_generation", True))
    flush_before = bool(training_cfg.get("draft_update_flush_before", True))
    flush_after = bool(training_cfg.get("draft_update_flush_after", True))
    generation_paused = False
    use_shm = _resolve_vllm_draft_update_use_shm(self, training_cfg)
    if is_dspine:
        if not (
            self.rollout_rank == 0
            and use_shm
            and pause_generation
            and flush_before
            and flush_after
        ):
            raise ValueError(
                "DSpine requires TP=1, SHM, generation pause and pre/post cache flush."
            )
        if tensor_count <= 0:
            raise ValueError("DSpine requires a complete, named tensor snapshot.")
        if type(global_steps) is not int or global_steps < 0:
            raise ValueError("DSpine publication requires a nonnegative GRPO step.")
        _ensure_vllm_server_handle(self)
        dspine_update.require_server_methods(self.server_handle)
    if (
        getattr(self, "replica_rank", -1) == 0
        and getattr(self, "rollout_rank", -1) == 0
    ):
        logger.warning(
            "[speco vllm draft update] starting global_steps=%s transfer=%s env_%s=%r cfg_draft_update_use_shm=%r adapter_use_shm=%r",
            global_steps,
            "shm" if use_shm else "ipc",
            SPECO_VLLM_DRAFT_UPDATE_USE_SHM_ENV,
            os.getenv(SPECO_VLLM_DRAFT_UPDATE_USE_SHM_ENV),
            training_cfg.get("draft_update_use_shm", None),
            getattr(self, "use_shm", None),
        )

    patch_verl_bucketed_weight_transfer_shm_reuse()
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
        BucketedWeightSender,
    )

    start_time = time.time()
    phase_times: dict[str, float | int] = {
        "configured_bucket_mb": configured_bucket_mb,
        "effective_bucket_mb": bucket_mb,
        "payload_bytes": payload_bytes,
        "tensor_count": tensor_count,
    }
    phase_started = time.perf_counter()
    update_committed = False
    try:
        if self.rollout_rank == 0 and pause_generation:
            pause_result = await _maybe_call_vllm_server_method(
                self, "abort_all_requests", reset_prefix_cache=flush_before
            )
            generation_paused = True
            if is_dspine:
                if (
                    not isinstance(pause_result, dict)
                    or "error" in pause_result
                    or pause_result.get("request_ids")
                    or type(pause_result.get("aborted_count")) is not int
                    or pause_result.get("aborted_count") != 0
                ):
                    raise RuntimeError(
                        f"DSpine update requires an idle, paused rollout: {pause_result!r}"
                    )
                if (
                    await _maybe_call_vllm_server_method(
                        self, "speco_dspine_reset_kv_cache"
                    )
                    is not True
                ):
                    raise RuntimeError(
                        "Missing DSpine KV reset acknowledgement before draft publication."
                    )
        elif self.rollout_rank == 0 and flush_before:
            await _maybe_call_vllm_server_method(self, "clear_kv_cache")

        phase_times["pause_s"] = time.perf_counter() - phase_started
        phase_started = time.perf_counter()
        if is_dspine:
            future = await dspine_update.start_publication(
                self, _draft_zmq_handle_from_base(self.zmq_handle), global_steps
            )
        else:
            future = await self._execute_method(
                "update_draft_weights_from_ipc",
                non_block=True,
                kwargs={**kwargs, "use_shm": use_shm},
            )

        # Only the CUDA-IPC transport shares device allocations; shm stages
        # through host memory and is unaffected by the allocator mode.
        with _ipc_safe_allocator(not use_shm):
            channel = _draft_zmq_handle_from_base(self.zmq_handle)
            sender_cls = BucketedWeightSender
            if use_shm and shm_ack_timeout is not None:
                timeout_s = shm_ack_timeout
                # The rolling-window recipe budgets the full send, including
                # host staging before the first acknowledgement.
                send_deadline = (
                    time.monotonic() + timeout_s
                    if training_cfg.get("collect_hidden_states_from_rollout", False)
                    else None
                )
                to_future = getattr(future, "future", None)
                receiver = to_future() if callable(to_future) else None

                class BoundedDraftSender(BucketedWeightSender):
                    def _init_socket(self):
                        super()._init_socket()
                        self.socket = _DraftShmAckSocket(
                            self.socket,
                            receiver,
                            channel,
                            timeout_s,
                            send_deadline=send_deadline,
                        )

                sender_cls = BoundedDraftSender
            sender = sender_cls(
                zmq_handle=channel,
                bucket_size_mb=int(bucket_mb),
                use_shm=use_shm,
            )
            if is_dspine:
                # The optional ACK wrapper only bounds recv. Always bound
                # sends and disable linger on the underlying socket as well.
                dspine_update.bound_shm_waits(sender)
            await sender.async_send_weights(_named_weight_iter(weights))

        phase_times["send_s"] = time.perf_counter() - phase_started
        phase_started = time.perf_counter()
        ack = await future if future is not None else None
        if is_dspine:
            receipt = dspine_update.validate_receipt(ack, global_steps, tensor_count)
        phase_times["receiver_wait_s"] = time.perf_counter() - phase_started
        phase_started = time.perf_counter()

        if self.rollout_rank == 0:
            if flush_after:
                reset = await _maybe_call_vllm_server_method(
                    self,
                    "speco_dspine_reset_kv_cache" if is_dspine else "clear_kv_cache",
                )
                if is_dspine and reset is not True:
                    raise RuntimeError(
                        "Missing DSpine KV reset acknowledgement after draft publication."
                    )
            # Native global_steps identifies the target/actor snapshot. SpecOPD
            # acknowledges its drafter revision separately; a draft-only publish
            # must not relabel target weights (including the initial bootstrap).
            if is_dspine:
                await dspine_update.confirm_control(
                    self.server_handle, "set_global_steps", global_steps
                )
            elif global_steps is not None and not spec_opd_enabled(training_cfg):
                await _maybe_call_vllm_server_method(
                    self, "set_global_steps", global_steps
                )

        phase_times["cache_and_step_s"] = time.perf_counter() - phase_started
        update_committed = True
    finally:
        if generation_paused and update_committed:
            phase_started = time.perf_counter()
            if is_dspine:
                await dspine_update.confirm_control(
                    self.server_handle, "resume_generation"
                )
            else:
                await _maybe_call_vllm_server_method(self, "resume_generation")
            phase_times["resume_s"] = time.perf_counter() - phase_started
        elif generation_paused:
            logger.error(
                "SPECO drafter update failed before commit; generation remains "
                "paused so a partial online revision cannot be served"
            )
    if (
        getattr(self, "replica_rank", -1) == 0
        and getattr(self, "rollout_rank", -1) == 0
    ):
        logger.warning(
            "[speco vllm draft update] done global_steps=%s transfer=%s bucket_mb=%s elapsed_sec=%.3f phases=%s",
            global_steps,
            "shm" if use_shm else "ipc",
            bucket_mb,
            time.time() - start_time,
            phase_times,
        )
    if is_dspine:
        return {
            **receipt,
            "replica_rank": self.replica_rank,
            "cache_reset": True,
            "step_updated": True,
            "resumed": True,
        }


def attach_update_draft_weights_to_rollout(rollout: Any) -> Any:
    """Attach ``update_draft_weights`` to an upstream vLLM ServerAdapter."""

    if rollout is not None and not callable(
        getattr(rollout, "update_draft_weights", None)
    ):
        rollout.update_draft_weights = speco_vllm_update_draft_weights.__get__(
            rollout, type(rollout)
        )
    return rollout


def patch_vllm_server_adapter_update() -> None:
    """Install SPECO vLLM weight-transfer IPC patches.

    The compat ``update_draft_weights`` method is **not** injected here.  It
    is attached per-instance by ``attach_draft_weight_updater`` only after
    ``select_draft_update_strategy`` selects the compat path, so the
    native/compat strategy selector is never short-circuited by a pre-injected
    class-level method.
    """

    patch_verl_bucketed_weight_transfer_rebuild_ipc()
    patch_verl_bucketed_weight_transfer_shm_reuse()


def install_vllm_runtime_for_worker(worker: Any) -> None:
    """Install SPECO vLLM runtime hooks inside an actor-rollout worker process."""

    drafter_env = getattr(type(worker), "_speco_drafter_config_env", None)
    if drafter_env:
        set_drafter_config_env(drafter_env)
    install_vllm_runtime_observability()
    # The rollout replica and its Ray HTTP actors are constructed inside the
    # WorkerDict process.  Patching only the driver leaves that process with
    # upstream server methods, even when the serialized actor class keeps the
    # ``SpecoVLLMHttpServer`` name.  Install before WorkerDict.__init__ resolves
    # RolloutReplicaRegistry and calls ray.remote(server_class).
    install_upstream_vllm_runtime_bridge()
    patch_verl_bucketed_weight_transfer_rebuild_ipc()
    patch_verl_bucketed_weight_transfer_shm_reuse()
    patch_verl_bucketed_weight_transfer_npu_staging()
    patch_vllm_server_adapter_update()


try:
    from verl.workers.rollout.vllm_rollout.utils import (
        vLLMColocateWorkerExtension as _VLLMWorkerExtensionBase,
    )
except Exception:  # noqa: BLE001
    # vLLM launches EngineCore outside the Ray setup hook. Fail at import
    # for DSpine because the object fallback cannot receive actor weights.
    if _drafter_algorithm(_load_env_drafter_config()) == "DSPINE":
        raise
    _VLLMWorkerExtensionBase = object


class SpecoVLLMWeightSyncCompatExtension(_VLLMWorkerExtensionBase):
    """Apply tied-weight and NPU transport compatibility during target sync."""

    def speco_performance_snapshot(self):
        from verl_speco.integration.rollout_performance import safe_runtime_snapshot

        return safe_runtime_snapshot(
            self, "vllm_worker", "before_first_generate", requested=True
        )

    def update_weights_from_ipc(
        self,
        peft_config: dict | None = None,
        base_sync_done=False,
        use_shm: bool = False,
    ):
        patched = patch_verl_bucketed_weight_transfer_rebuild_ipc()
        patch_verl_bucketed_weight_transfer_shm_reuse()
        patch_verl_bucketed_weight_transfer_npu_staging()
        if patched and int(getattr(self, "local_rank", 0) or 0) == 0:
            logger.warning(
                "[speco vllm weight sync] installed IPC rebuild compatibility"
            )
        if not _speco_is_npu_vllm_worker(self):
            with _speco_canonicalize_target_tied_weights(self, peft_config=peft_config):
                return super().update_weights_from_ipc(
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                    use_shm=use_shm,
                )

        try:
            with (
                _speco_npu_target_staging(
                    self, peft_config=peft_config, use_shm=use_shm
                ),
                _speco_canonicalize_target_tied_weights(self, peft_config=peft_config),
            ):
                return super().update_weights_from_ipc(
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                    use_shm=use_shm,
                )
        finally:
            trim_process_host_memory()


class SpecoVLLMColocateWorkerExtension(_VLLMWorkerExtensionBase):
    """vLLM worker extension that can update only the speculative draft model."""

    _speco_draft_level2_snapshot: dict[str, Any] | None = None
    _speco_draft_level2_snapshot_source: str | None = None
    _speco_draft_level2_snapshot_revision: int | None = None
    _speco_draft_level2_restore_pending = False
    _speco_draft_runtime_revision = 0

    def speco_performance_snapshot(self):
        from verl_speco.integration.rollout_performance import safe_runtime_snapshot

        return safe_runtime_snapshot(
            self, "vllm_worker", "before_first_generate", requested=True
        )

    def __new__(cls, **kwargs):
        # WorkerWrapperBase resolves and injects this extension before the
        # concrete vLLM worker is constructed. Install the native DSpark loader
        # patch here so it is active before GPUModelRunner.load_model(); the
        # WorkerDict-side installer runs in a different process and is too
        # early only for the frontend, not for this model-worker process.
        patch_vllm_dspark_draft_load_config()
        from verl_speco.integration.vllm_rollout_capture import (
            enabled,
            install_runner_capture,
        )

        capture_config = _load_env_drafter_config()
        training_config = capture_config.get("training") or {}
        if training_config.get("collect_hidden_states_from_rollout", False):
            from verl_speco.integration.vllm_rolling_window_capture import (
                install_rolling_window_capture,
            )

            install_rolling_window_capture(
                node_local=bool(training_config.get("rollout_hidden_node_local", False))
            )
        if enabled(capture_config):
            if str(capture_config.get("speculative_algorithm", "")).upper() == "DSPARK":
                patch_vllm_dspark_registry_aliases()
                patch_vllm_dspark_runtime()
            install_runner_capture(
                reference_enabled=bool(
                    (capture_config.get("training") or {}).get("vllm_capture_reference")
                )
            )
        # Spawned model workers need their own capture hooks. Installing on the
        # frontend/EngineCore class alone does not survive every vLLM launcher.
        if spec_opd_enabled(_load_env_drafter_config().get("training", {})):
            from verl_speco.integration.specopd_vllm import (
                install_specopd_draft_token_transport_patch,
            )

            if not install_specopd_draft_token_transport_patch():
                raise RuntimeError(
                    "SpecOPD worker requires the MRV2 proposal capture hooks"
                )
            logger.warning("[SpecOPDCapture] model-worker proposal hooks installed")
        try:
            instance = super().__new__(cls, **kwargs)
        except TypeError:
            instance = super().__new__(cls)
        # A worker may share its interpreter with other extension instances.
        # Keep the revision/snapshot lifecycle on the instance so an online
        # update can never consume stale class-level recovery state.
        instance._speco_draft_level2_snapshot = None
        instance._speco_draft_level2_snapshot_source = None
        instance._speco_draft_level2_snapshot_revision = None
        instance._speco_draft_level2_restore_pending = False
        instance._speco_draft_runtime_revision = 0
        instance._speco_draft_weight_source = None
        # vLLM's extension mechanism forbids overriding methods that already
        # exist on Worker (e.g. sleep/wake_up). Use __new__ (dunder, skipped by
        # the conflict check) to install instance-level wrappers instead.
        # Python resolves instance attributes before class methods.
        _orig_sleep = getattr(type(instance), "sleep", None)
        _orig_wake_up = getattr(type(instance), "wake_up", None)
        _orig_execute_model = getattr(instance, "execute_model", None)
        _orig_sample_tokens = getattr(instance, "sample_tokens", None)
        instance._speco_acceptance_pending_schedule = None

        if callable(_orig_execute_model):

            def _speco_execute_model_hook(*args, **kwargs):
                scheduler_output = kwargs.get(
                    "scheduler_output", args[0] if args else None
                )
                instance._speco_acceptance_pending_schedule = scheduler_output
                result = _orig_execute_model(*args, **kwargs)
                if not getattr(instance, "_speco_acceptance_execute_seen", False):
                    instance._speco_acceptance_execute_seen = True
                    logger.warning(
                        "[speco acceptance] execute_model entered result_type=%s sample_hook=%s",
                        type(result).__name__,
                        callable(_orig_sample_tokens),
                    )
                if result is not None:
                    instance._speco_acceptance_pending_schedule = None
                return _observe_vllm_worker_output(instance, scheduler_output, result)

            instance.execute_model = _speco_execute_model_hook

        if callable(_orig_sample_tokens):

            def _speco_sample_tokens_hook(*args, **kwargs):
                # Ascend execute_model stores state and returns None. Sampling
                # owns the final ModelRunnerOutput (possibly async).
                scheduler_output = instance._speco_acceptance_pending_schedule
                instance._speco_acceptance_pending_schedule = None
                result = _orig_sample_tokens(*args, **kwargs)
                if not getattr(instance, "_speco_acceptance_sample_seen", False):
                    instance._speco_acceptance_sample_seen = True
                    logger.warning(
                        "[speco acceptance] sample_tokens entered result_type=%s schedule_present=%s",
                        type(result).__name__,
                        scheduler_output is not None,
                    )
                return _observe_vllm_worker_output(instance, scheduler_output, result)

            instance.sample_tokens = _speco_sample_tokens_hook

        if callable(_orig_sleep):

            def _speco_sleep_hook(*args, **kwargs):
                runner = getattr(instance, "model_runner", None)
                collector = getattr(runner, "_speco_online_rollout_collector", None)
                drain = getattr(collector, "drain", None)
                if callable(drain):
                    drain()
                level = kwargs.get("level", args[0] if args else 1)
                if int(level) == 2:
                    saved = instance._speco_prepare_draft_for_sleep(level)
                    if saved > 0:
                        logger.warning(
                            "[speco draft sleep] drafter state saved before "
                            "level-2 sleep (%d tensors)",
                            saved,
                        )
                return _orig_sleep(instance, *args, **kwargs)

            instance.sleep = _speco_sleep_hook

        if not callable(_orig_wake_up):
            return instance

        def _speco_wake_up_hook(*args, **kwargs):
            result = _orig_wake_up(instance, *args, **kwargs)
            tags = kwargs.get("tags", args[0] if args else None)
            if tags is None or "kv_cache" in tags:
                # Ascend wake can remap KV cache buffers. Refresh the cached
                # pointers before the next scheduler step uses them.
                runner = getattr(instance, "model_runner", None)
                block_tables = getattr(runner, "block_tables", None)
                refresh = getattr(block_tables, "init_block_table_layout_tensors", None)
                if callable(refresh):
                    # Extension methods can lack a Python signature. Let those
                    # run, and preserve errors raised inside a supported hook.
                    try:
                        signature = inspect.signature(refresh)
                    except (ValueError, TypeError):
                        signature = None
                    if signature is not None:
                        try:
                            signature.bind()
                        except TypeError as exc:
                            raise RuntimeError(
                                "Incompatible vLLM KV-cache wake hook: expected "
                                "init_block_table_layout_tensors() without arguments, "
                                f"got {signature}"
                            ) from exc
                    refresh()
            wakes_weights = tags is None or "weights" in tags
            if not wakes_weights:
                return result

            recovery_source, restored = instance._speco_restore_draft_for_wake(tags)
            if recovery_source == "snapshot":
                logger.warning(
                    "[speco draft wake_up] drafter state restored after "
                    "level-2 wake_up (%d tensors, revision=%d)",
                    restored,
                    instance._speco_draft_runtime_revision,
                )
            elif recovery_source == "checkpoint":
                logger.warning(
                    "[speco draft wake_up] cold-start drafter restored from "
                    "checkpoint after level-2 wake_up (%d tensors)",
                    restored,
                )
            return result

        instance.wake_up = _speco_wake_up_hook
        return instance

    def _get_speco_draft_zmq_handle(self) -> str:
        get_base = getattr(self, "_get_zmq_handle", None)
        if callable(get_base):
            return _draft_zmq_handle_from_base(get_base())
        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        return f"ipc:///tmp/rl-colocate-zmq-replica-{replica_rank}-rank-{self.local_rank}-draft.sock"

    def _speco_resolve_draft_proposer(self):
        runner = getattr(self, "model_runner", None)
        if runner is None:
            return None
        for attr in ("drafter", "speculator"):
            proposer = getattr(runner, attr, None)
            if proposer is not None:
                return proposer
        return None

    def _speco_resolve_draft_model(self):
        proposer = self._speco_resolve_draft_proposer()
        if proposer is None:
            return None, None
        get_model = getattr(proposer, "get_model", None)
        if callable(get_model):
            try:
                return get_model(), proposer
            except AttributeError:
                return None, proposer
        model = getattr(proposer, "model", None)
        if model is not None:
            return model, proposer
        return None, proposer

    def speco_check_dspine_online_receiver(
        self,
        require_training: bool = False,
        expected_replica_rank: int | None = None,
        expected_draft_socket: str | None = None,
        publish_step: int | None = None,
    ) -> bool:
        config = _load_env_drafter_config()
        if _drafter_algorithm(config) != "DSPINE" or not isinstance(
            config.get("enable_drafter_training"), bool
        ):
            raise RuntimeError(
                "Missing DSpine drafter training configuration on the engine worker."
            )
        if require_training and not config["enable_drafter_training"]:
            raise RuntimeError("Fixed DSpine does not accept draft-weight publication.")
        if expected_replica_rank is not None:
            rank = int(os.environ.get("VERL_REPLICA_RANK", "0"))
            if rank != expected_replica_rank:
                raise RuntimeError(
                    f"Draft publisher for replica {expected_replica_rank} reached replica {rank}."
                )
        if (
            expected_draft_socket is not None
            and expected_draft_socket != self._get_speco_draft_zmq_handle()
        ):
            raise RuntimeError(
                "Draft publisher and engine worker resolved different SHM control sockets."
            )
        dspine_update.validate_receiver(self, publish_step)
        return True

    def update_dspine_weights_from_ipc(self, *, use_shm: bool, publish_step: int):
        if not use_shm:
            raise RuntimeError("DSpine draft publication requires SHM.")
        self.speco_check_dspine_online_receiver(
            require_training=True, publish_step=publish_step
        )
        patch_verl_bucketed_weight_transfer_shm_reuse()
        return dspine_update.receive_weights(self, publish_step)

    def _speco_draft_method(self) -> str:
        proposer = self._speco_resolve_draft_proposer()
        spec_cfg = (
            getattr(proposer, "speculative_config", None)
            if proposer is not None
            else None
        )
        method = str(getattr(spec_cfg, "method", "") or "").strip().lower()
        if method:
            return method
        draft_model, _ = self._speco_resolve_draft_model()
        model_type = (
            type(draft_model).__name__.lower() if draft_model is not None else ""
        )
        if "dspark" in model_type:
            return "dspark"
        if "dflash" in model_type:
            return "dflash"
        if "eagle3" in model_type:
            return "eagle3"
        return method

    def _speco_is_dflash_draft(self) -> bool:
        return self._speco_draft_method() in ("dflash", "dspark")

    def _speco_is_dspark_algorithm(self) -> bool:
        """Identify DSpark independently of Ascend's MRV1 ``dflash`` alias."""

        if self._speco_draft_method() == "dspark":
            return True
        if _drafter_algorithm(_load_env_drafter_config()) == "DSPARK":
            return True
        draft_model, _ = self._speco_resolve_draft_model()
        model_type = (
            type(draft_model).__name__.lower() if draft_model is not None else ""
        )
        return "dspark" in model_type

    def _speco_snapshot_draft_for_level2(self) -> int:
        """Keep the current TP-local draft state across level-2 sleep.

        vLLM allocates target and draft parameters in the ``weights`` CuMem
        pool. Level-2 sleep discards that pool, while verl reloads only the
        target model from the actor. Snapshotting the draft preserves the
        latest online-published state for every speculative method.
        """
        source = getattr(self, "_speco_draft_weight_source", None)
        if source not in {"checkpoint", "online"}:
            if int(getattr(self, "_speco_draft_runtime_revision", 0) or 0) > 0:
                source = "online"
                self._speco_draft_weight_source = source
            elif self._speco_is_dflash_draft():
                return 0
            # Other speculative methods are loaded by vLLM before this
            # extension observes the model, so their initial state is a
            # checkpoint-derived one.
            if source not in {"checkpoint", "online"}:
                source = "checkpoint"
                self._speco_draft_weight_source = source

        draft_model, _ = self._speco_resolve_draft_model()
        if draft_model is None:
            return 0

        snapshot = {
            name: tensor.detach().to(device="cpu", copy=True)
            for named_tensors in (
                draft_model.named_parameters(),
                draft_model.named_buffers(),
            )
            for name, tensor in named_tensors
        }
        if not snapshot:
            return 0

        self._speco_draft_level2_snapshot = snapshot
        self._speco_draft_level2_snapshot_source = source
        self._speco_draft_level2_snapshot_revision = int(
            getattr(self, "_speco_draft_runtime_revision", 0) or 0
        )
        return len(snapshot)

    def _speco_prepare_draft_for_sleep(self, level: int) -> int:
        """Snapshot only a level-2 sleep, which discards the weights pool."""

        if int(level) != 2:
            return 0
        self._speco_draft_level2_restore_pending = True
        return self._speco_snapshot_draft_for_level2()

    def _speco_restore_draft_after_level2(self) -> int:
        snapshot = getattr(self, "_speco_draft_level2_snapshot", None)
        if snapshot is None:
            return 0
        snapshot_source = getattr(self, "_speco_draft_level2_snapshot_source", None)
        if snapshot_source not in {"checkpoint", "online"}:
            raise RuntimeError(
                "Cannot restore the draft level-2 snapshot: weight source is unknown"
            )

        snapshot_revision = getattr(self, "_speco_draft_level2_snapshot_revision", None)
        runtime_revision = int(getattr(self, "_speco_draft_runtime_revision", 0) or 0)
        if snapshot_revision is None or int(snapshot_revision) != runtime_revision:
            raise RuntimeError(
                "Cannot restore the draft level-2 snapshot because its online "
                "revision does not match the current runtime: "
                f"snapshot={snapshot_revision!r} runtime={runtime_revision}"
            )

        draft_model, _ = self._speco_resolve_draft_model()
        if draft_model is None:
            raise RuntimeError(
                "Cannot restore the draft level-2 snapshot: draft model not found"
            )

        current_tensors = dict(draft_model.named_parameters())
        current_tensors.update(draft_model.named_buffers())
        restore_errors = []

        import torch

        with torch.no_grad():
            for name, saved_tensor in snapshot.items():
                current_tensor = current_tensors.get(name)
                if current_tensor is None:
                    restore_errors.append(f"missing tensor {name}")
                    continue
                if tuple(current_tensor.shape) != tuple(saved_tensor.shape):
                    restore_errors.append(
                        f"shape mismatch for {name}: expected {tuple(saved_tensor.shape)}, "
                        f"got {tuple(current_tensor.shape)}"
                    )
                    continue
                try:
                    current_tensor.copy_(saved_tensor, non_blocking=False)
                except Exception as exc:  # noqa: BLE001
                    restore_errors.append(f"failed to restore {name}: {exc}")

        if restore_errors:
            raise RuntimeError(
                "Failed to restore the draft after level-2 wake-up: "
                + "; ".join(restore_errors[:8])
            )

        self._speco_rebuild_draft_metadata_buffers(draft_model)
        self._speco_draft_weight_source = snapshot_source
        restored = len(snapshot)
        self._speco_draft_level2_snapshot = None
        self._speco_draft_level2_snapshot_source = None
        self._speco_draft_level2_snapshot_revision = None
        return restored

    def _speco_restore_draft_for_wake(self, tags: Any = None) -> tuple[str | None, int]:
        """Recover only a pending level-2 weights wake without revision rollback.

        Level-1 sleep keeps the vLLM weights pool. Reloading the startup
        checkpoint on that path discards every online-trained revision and was
        the reason trained rollout repeatedly served the frozen drafter.
        """

        wakes_weights = tags is None or "weights" in tags
        if not wakes_weights or not bool(
            getattr(self, "_speco_draft_level2_restore_pending", False)
        ):
            return None, 0

        restored = self._speco_restore_draft_after_level2()
        if restored > 0:
            self._speco_draft_level2_restore_pending = False
            return "snapshot", restored

        runtime_revision = int(getattr(self, "_speco_draft_runtime_revision", 0) or 0)
        if runtime_revision > 0:
            raise RuntimeError(
                "Cannot recover the online DSpark drafter after level-2 wake_up: "
                f"revision={runtime_revision} has no matching snapshot. Refusing "
                "to roll back online-trained weights to the initial checkpoint."
            )

        reloaded = self._speco_reload_draft_from_checkpoint()
        if reloaded <= 0 and self._speco_resolve_draft_model()[0] is not None:
            raise RuntimeError(
                "Cannot recover the cold-start drafter after level-2 wake_up: "
                "no snapshot and checkpoint reload failed"
            )
        self._speco_draft_level2_restore_pending = False
        return ("checkpoint", reloaded) if reloaded > 0 else (None, 0)

    @staticmethod
    def _speco_rebuild_draft_metadata_buffers(draft_model) -> None:
        """Refresh derived draft tensors without replacing graph-captured storage.

        Qwen3 DFlash/DSpark builds fused KV and K-norm tensors with
        ``torch.cat``/``torch.stack``. Some vLLM versions instead keep K-norm
        weights as a per-layer tensor sequence. Re-running the upstream builder
        therefore allocates new storage or containers, while a FULL graph still
        references the old tensor addresses. Keep every existing derived tensor
        object and copy rebuilt contents back into it before restoring the
        attribute.
        """

        def restore_captured_storage(old_value: Any, new_value: Any, path: str) -> Any:
            if old_value is new_value:
                return old_value

            sequence_types = (list, tuple)
            old_is_sequence = isinstance(old_value, sequence_types)
            new_is_sequence = isinstance(new_value, sequence_types)
            if old_is_sequence or new_is_sequence:
                if type(old_value) is not type(new_value):
                    raise RuntimeError(
                        "Draft metadata rebuild changed a graph-captured sequence "
                        f"contract for {path}: old_type={type(old_value).__name__}, "
                        f"new_type={type(new_value).__name__}"
                    )
                if len(old_value) != len(new_value):
                    raise RuntimeError(
                        "Draft metadata rebuild changed a graph-captured sequence "
                        f"length for {path}: old={len(old_value)}, "
                        f"new={len(new_value)}"
                    )
                for index, (old_item, new_item) in enumerate(
                    zip(old_value, new_value, strict=True)
                ):
                    restore_captured_storage(old_item, new_item, f"{path}[{index}]")
                return old_value

            required_attributes = ("shape", "dtype", "device")
            missing_attributes = [
                attribute
                for attribute in required_attributes
                if not hasattr(old_value, attribute)
                or not hasattr(new_value, attribute)
            ]
            if missing_attributes:
                raise RuntimeError(
                    "Draft metadata rebuild produced an unsupported graph-captured "
                    f"value for {path}: old_type={type(old_value).__name__}, "
                    f"new_type={type(new_value).__name__}, "
                    f"missing={sorted(set(missing_attributes))}"
                )
            if (
                tuple(old_value.shape) != tuple(new_value.shape)
                or old_value.dtype != new_value.dtype
                or old_value.device != new_value.device
            ):
                raise RuntimeError(
                    "Draft metadata rebuild changed a graph-captured tensor "
                    f"contract for {path}: old=(shape={tuple(old_value.shape)}, "
                    f"dtype={old_value.dtype}, device={old_value.device}), "
                    f"new=(shape={tuple(new_value.shape)}, "
                    f"dtype={new_value.dtype}, device={new_value.device})"
                )
            copy = getattr(old_value, "copy_", None)
            if not callable(copy):
                raise RuntimeError(
                    "Draft metadata rebuild cannot restore graph-captured storage "
                    f"for {path}: {type(old_value).__name__}.copy_ is unavailable"
                )
            try:
                import torch

                inference_context = torch.inference_mode()
            except ImportError:
                # Lightweight contract tests use tensor-like buffers without
                # installing torch. Their copy contract is identical and does
                # not require inference-mode version-counter suppression.
                inference_context = nullcontext()

            with inference_context:
                copy(new_value, non_blocking=False)
            return old_value

        inner_model = getattr(draft_model, "model", None)
        rebuild = getattr(inner_model, "_build_fused_kv_buffers", None)
        if not callable(rebuild):
            return

        missing = object()
        graph_buffer_names = (
            "_fused_kv_weight",
            "_fused_kv_bias",
            "_k_norm_weights",
        )
        previous = {
            name: getattr(inner_model, name, missing) for name in graph_buffer_names
        }
        rebuild()

        for name, old_buffer in previous.items():
            if old_buffer is missing or old_buffer is None:
                continue
            new_buffer = getattr(inner_model, name, missing)
            if new_buffer is missing or new_buffer is None:
                raise RuntimeError(
                    f"Draft metadata rebuild removed a graph-captured tensor: {name}"
                )
            setattr(
                inner_model,
                name,
                restore_captured_storage(old_buffer, new_buffer, name),
            )

    @staticmethod
    def _speco_npu_memory_snapshot(torch_module: Any) -> dict[str, int]:
        """Return best-effort allocator and device memory counters in bytes."""

        npu = getattr(torch_module, "npu", None)
        if npu is None:
            return {}

        snapshot: dict[str, int] = {}
        for key, method_name in (
            ("allocated", "memory_allocated"),
            ("reserved", "memory_reserved"),
        ):
            method = getattr(npu, method_name, None)
            if not callable(method):
                continue
            try:
                snapshot[key] = int(method())
            except Exception:  # noqa: BLE001
                continue

        mem_get_info = getattr(npu, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free_bytes, total_bytes = mem_get_info()
                snapshot["free"] = int(free_bytes)
                snapshot["total"] = int(total_bytes)
            except Exception:  # noqa: BLE001
                pass
        return snapshot

    @staticmethod
    def _speco_format_npu_memory_snapshot(snapshot: dict[str, int]) -> str:
        if not snapshot:
            return "unavailable"
        mib = float(1 << 20)
        return ",".join(
            f"{key}={float(snapshot[key]) / mib:.1f}"
            for key in ("allocated", "reserved", "free", "total")
            if key in snapshot
        )

    @staticmethod
    def _speco_reclaim_draft_update_device_cache(torch_module: Any) -> bool:
        """Release only inactive NPU cache after temporary fused-buffer rebuilds.

        The bucket receiver reclaims its transfer cache before the derived
        fused KV tensors are rebuilt. The rebuild itself allocates temporary
        concatenation buffers, so a second reclaim is required at the paused
        update boundary before validation restores a nearly full KV cache.
        """

        npu = getattr(torch_module, "npu", None)
        synchronize = getattr(npu, "synchronize", None)
        empty_cache = getattr(npu, "empty_cache", None)
        if not callable(empty_cache):
            return False
        if callable(synchronize):
            synchronize()
        empty_cache()
        return True

    @staticmethod
    def _speco_parameter_storage_signatures(
        draft_model,
    ) -> dict[str, tuple[Any, ...]]:
        """Capture Parameter storage identities referenced by FULL graphs."""

        named_parameters = getattr(draft_model, "named_parameters", None)
        if not callable(named_parameters):
            raise RuntimeError(
                "Resolved vLLM draft model does not expose named_parameters() "
                "for FULL-graph storage validation"
            )
        return {
            str(name): (
                id(parameter),
                int(parameter.data_ptr()),
                tuple(parameter.shape),
                tuple(parameter.stride()),
                parameter.dtype,
                parameter.device,
            )
            for name, parameter in named_parameters()
        }

    @classmethod
    def _speco_assert_parameter_storage_unchanged(
        cls,
        draft_model,
        before: dict[str, tuple[Any, ...]],
    ) -> None:
        """Fail closed if an online loader invalidates captured pointers."""

        after = cls._speco_parameter_storage_signatures(draft_model)
        changed = [
            name
            for name in sorted(set(before) | set(after))
            if before.get(name) != after.get(name)
        ]
        if not changed:
            return
        details = [
            {
                "name": name,
                "before": before.get(name),
                "after": after.get(name),
            }
            for name in changed[:8]
        ]
        raise RuntimeError(
            "SPECO draft hot update replaced Parameter storage used by the "
            "captured FULL graph; refusing to commit the revision. Rebuild the "
            f"rollout worker before resuming generation. changed={details!r}"
        )

    def _speco_update_draft_weights(self, weights: list[tuple[str, Any]]) -> int:
        if _is_dspine_worker(self):
            raise RuntimeError("DSpine requires the full-checkpoint receiver.")
        draft_model, proposer = self._speco_resolve_draft_model()
        if draft_model is None:
            return 0
        del proposer
        named_parameters = getattr(draft_model, "named_parameters", None)
        if not callable(named_parameters):
            raise RuntimeError(
                "Resolved vLLM draft model does not expose named_parameters() for graph-safe update"
            )

        named_params = dict(named_parameters())
        updated = 0
        missing = []
        incompatible = []
        for name, tensor in weights:
            param = None
            matched_name = None
            for candidate in _draft_param_name_candidates(str(name)):
                param = named_params.get(candidate)
                if param is not None:
                    matched_name = candidate
                    break
            shard_id = None
            if param is None:
                for candidate, candidate_shard_id in _draft_fused_param_candidates(
                    str(name)
                ):
                    param = named_params.get(candidate)
                    if param is not None:
                        matched_name = candidate
                        shard_id = candidate_shard_id
                        break
                if param is None:
                    missing.append(name)
                    continue
            if (
                shard_id is None
                and not callable(getattr(param, "weight_loader", None))
                and tuple(param.shape) != tuple(tensor.shape)
            ):
                incompatible.append(
                    f"{name}->{matched_name}: expected {tuple(param.shape)}, got {tuple(tensor.shape)}"
                )
                continue
            try:
                _load_draft_param(param, tensor, shard_id=shard_id)
            except Exception as exc:  # noqa: BLE001
                incompatible.append(
                    f"{name}->{matched_name}: loader failed for shape {tuple(tensor.shape)}: {exc}"
                )
                continue
            updated += 1

        if missing or incompatible:
            details = []
            if missing:
                details.append(f"missing={missing[:8]}")
            if incompatible:
                details.append(f"incompatible={incompatible[:8]}")
            raise RuntimeError(
                "SPECO vLLM graph-safe draft update could not load all weights: "
                + "; ".join(details)
            )
        return updated

    @staticmethod
    def _speco_normalize_loaded_draft_weight_names(
        loaded_names: Any,
        *,
        draft_method: str,
    ) -> set[str]:
        """Normalize a vLLM loader result without retaining weight tensors."""

        if loaded_names is None:
            raise RuntimeError(
                "SPECO draft hot update requires load_weights() to return the "
                f"loaded parameter-name set; {draft_method or 'unknown'} returned None"
            )
        if isinstance(loaded_names, (str, bytes)):
            raise RuntimeError(
                "SPECO draft hot update received a scalar load_weights() result; "
                "expected an iterable of parameter names"
            )
        try:
            return {str(name) for name in loaded_names}
        except TypeError as exc:
            raise RuntimeError(
                "SPECO draft hot update received an invalid load_weights() result: "
                f"{type(loaded_names).__name__}"
            ) from exc

    @classmethod
    def _speco_validate_loaded_draft_weights(
        cls,
        requested_names: list[str],
        loaded_names: Any,
        *,
        draft_method: str,
    ) -> int:
        """Fail closed when a vLLM loader reports a partial online update."""
        requested = set(requested_names)
        loaded = cls._speco_normalize_loaded_draft_weight_names(
            loaded_names, draft_method=draft_method
        )

        def loaded_candidates(name: str) -> set[str]:
            candidates = set(_draft_param_name_candidates(name))
            candidates.update(
                candidate for candidate, _ in _draft_fused_param_candidates(name)
            )
            return candidates

        missing = {
            name for name in requested if loaded.isdisjoint(loaded_candidates(name))
        }
        if missing:
            raise RuntimeError(
                "SPECO vLLM draft loader did not apply the complete online update: "
                f"missing={sorted(missing)[:8]}"
            )
        return len(requested)

    def update_draft_weights_from_ipc(self, use_shm: bool = False):
        """Receive and load draft-model weights through the verl bucketed IPC path.

        Streams each transfer bucket through the model loader (the same path as
        checkpoint reload) so SHM-backed tensors are consumed before reuse
        without retaining a second complete drafter on the rollout device.
        """

        if _is_dspine_worker(self):
            raise RuntimeError("DSpine requires the full-checkpoint receiver.")
        import os

        import torch
        from vllm.platforms import current_platform

        receiver_entry_started = time.perf_counter()
        patch_verl_bucketed_weight_transfer_rebuild_ipc()
        patch_verl_bucketed_weight_transfer_shm_reuse()
        from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
            BucketedWeightReceiver,
        )

        setup_import_s = time.perf_counter() - receiver_entry_started

        is_npu = str(getattr(current_platform, "device_type", "")).lower() == "npu"
        use_shm = bool(use_shm)
        if is_npu and not use_shm:
            raise RuntimeError(
                "SPECO vLLM draft weight update on NPU requires shared-memory transfer"
            )

        if is_npu and getattr(self, "device", None) is None:
            self.device = torch.device(f"npu:{self.local_rank}")
        assert self.device is not None
        memory_at_entry = self._speco_npu_memory_snapshot(torch) if is_npu else {}
        memory_before_reclaim: dict[str, int] = {}
        memory_after_reclaim: dict[str, int] = {}

        draft_model, _ = self._speco_resolve_draft_model()
        if draft_model is None:
            raise RuntimeError(
                "SPECO draft IPC update cannot start because the configured "
                "vLLM speculative model is unavailable"
            )

        draft_method = self._speco_draft_method()
        is_dflash = draft_method == "dflash"
        is_dspark = draft_method == "dspark"
        is_eagle3 = draft_method == "eagle3"

        # Translate training-side names.  DFlash/DSpark publish into the inner
        # DFlashQwen3Model/Qwen3DSparkModel, while EAGLE3 publishes into the
        # outer Eagle3LlamaForCausalLM because lm_head.weight lives outside
        # ``draft_model.model`` in vLLM.
        _strip_prefixes: tuple[str, ...] = (
            "module.",
            "_orig_mod.",
            "draft_model.",
            "model.draft_model.",
        )
        if is_dflash or is_dspark:
            _strip_prefixes = (*_strip_prefixes, "model.")

        def translate_name(name: str) -> str:
            n = name
            changed = True
            while changed:
                changed = False
                for pfx in _strip_prefixes:
                    if n.startswith(pfx):
                        n = n[len(pfx) :]
                        changed = True
            if "midlayer." in n:
                n = n.replace("midlayer.", "layers.0.")
            if is_dflash:
                # DFlash2 selector codebooks: trainer ``.weight`` -> engine bare
                # parameter; vLLM's load_weights rejects the trainer spelling.
                n = _dflash2_engine_param_name(n)
            if (
                is_eagle3
                and n != "lm_head.weight"
                and "." in n
                and not n.startswith("model.")
            ):
                n = f"model.{n}"
            return n

        inner_model: Any = None
        storage_signatures: dict[str, tuple[Any, ...]] = {}
        if not is_eagle3:
            inner_model = getattr(draft_model, "model", None)
            if inner_model is None:
                raise RuntimeError(
                    "SPECO draft IPC update cannot load DFlash/DSpark weights: "
                    "the resolved vLLM draft model has no inner model"
                )
            storage_signatures = self._speco_parameter_storage_signatures(draft_model)

        # Which parameters the resolved draft model actually exposes.  The skip
        # below is gated on this rather than on ``is_dspark`` so that a backend
        # which does register the confidence head (vllm-ascend is adding it)
        # keeps receiving its updates without another change here.
        target_param_names: set[str] = set()
        if inner_model is not None:
            target_param_names = {name for name, _ in inner_model.named_parameters()}
            target_param_names.update(name for name, _ in inner_model.named_buffers())

        requested_names: list[str] = []
        loaded_names: set[str] = set()
        first_keys: list[str] = []
        bucket_count = 0
        loaded_params = 0
        warned_skipped = False
        callback_s = 0.0
        load_submit_s = 0.0
        received_bytes = 0
        update_started = time.perf_counter()

        def on_bucket_received(bucket_weights, _is_last: bool = False):
            nonlocal \
                bucket_count, \
                loaded_params, \
                warned_skipped, \
                callback_s, \
                load_submit_s, \
                received_bytes
            callback_started = time.perf_counter()
            # VERL synchronizes the device after this callback and before it
            # acknowledges/reuses the SHM bucket. Loading here therefore keeps
            # the source tensor alive long enough without cloning a complete
            # second drafter onto the already graph-heavy rollout device.
            translated_bucket = [
                (translate_name(str(name)), tensor) for name, tensor in bucket_weights
            ]
            if is_dspark and target_param_names:
                skipped = {
                    name
                    for name, _ in translated_bucket
                    if _is_inference_only_skipped_dspark_param(name)
                    and name not in target_param_names
                }
                if skipped:
                    translated_bucket = [
                        (name, tensor)
                        for name, tensor in translated_bucket
                        if name not in skipped
                    ]
                    if not warned_skipped:
                        warned_skipped = True
                        logger.warning(
                            "[speco draft ipc] %s does not register %d "
                            "inference-only drafter param(s); skipping them so "
                            "the publish can proceed: %s",
                            type(inner_model).__name__,
                            len(skipped),
                            sorted(skipped)[:5],
                        )
            received_bytes += sum(
                t.numel() * t.element_size() for _, t in translated_bucket
            )
            if not translated_bucket:
                return
            bucket_count += 1
            bucket_names = [name for name, _ in translated_bucket]
            requested_names.extend(bucket_names)
            if len(first_keys) < 5:
                first_keys.extend(bucket_names[: 5 - len(first_keys)])

            if is_eagle3:
                load_started = time.perf_counter()
                loaded_params += self._speco_update_draft_weights(translated_bucket)
                load_submit_s += time.perf_counter() - load_started
                callback_s += time.perf_counter() - callback_started
                return

            if os.environ.get("SPECO_DRAFT_WEIGHT_LOAD_DEBUG") == "1":
                target_params = dict(inner_model.named_parameters())
                start_index = len(requested_names) - len(translated_bucket)
                for offset, (name, tensor) in enumerate(translated_bucket):
                    target = target_params.get(name)
                    logger.warning(
                        "[speco draft ipc debug] tp_rank=%s index=%s name=%s "
                        "source=(shape=%s dtype=%s device=%s contiguous=%s) "
                        "target=(shape=%s dtype=%s device=%s)",
                        getattr(self, "rank", getattr(self, "local_rank", "unknown")),
                        start_index + offset,
                        name,
                        tuple(tensor.shape),
                        tensor.dtype,
                        tensor.device,
                        tensor.is_contiguous(),
                        tuple(target.shape) if target is not None else None,
                        target.dtype if target is not None else None,
                        target.device if target is not None else None,
                    )

            load_started = time.perf_counter()
            bucket_loaded_names = inner_model.load_weights(iter(translated_bucket))
            load_submit_s += time.perf_counter() - load_started
            loaded_names.update(
                self._speco_normalize_loaded_draft_weight_names(
                    bucket_loaded_names, draft_method=draft_method
                )
            )
            callback_s += time.perf_counter() - callback_started

        receiver_setup_started = time.perf_counter()
        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_speco_draft_zmq_handle(),
            device=self.device,
            use_shm=use_shm,
        )
        receiver_setup_s = time.perf_counter() - receiver_setup_started
        receive_started = time.perf_counter()
        receiver.receive_weights(on_bucket_received=on_bucket_received)
        receive_s = time.perf_counter() - receive_started
        metadata_started = time.perf_counter()

        if not requested_names:
            raise RuntimeError(
                "SPECO draft IPC update received zero tensors; refusing to "
                "report or serve an uncommitted drafter revision"
            )

        if not is_eagle3:
            logger.warning(
                "[speco draft ipc] streamed %d translated weights in %d buckets "
                "into %s (method=%s), first 5 keys: %s",
                len(requested_names),
                bucket_count,
                type(inner_model).__name__,
                draft_method,
                first_keys,
            )
            loaded_params = self._speco_validate_loaded_draft_weights(
                requested_names,
                loaded_names,
                draft_method=draft_method,
            )

            # Rebuild fused KV buffers (torch.cat snapshot, not a view).
            try:
                self._speco_rebuild_draft_metadata_buffers(draft_model)
            except Exception as exc:
                raise RuntimeError(
                    "SPECO draft hot update rebuilt model parameters but failed to "
                    "refresh fused KV metadata; refusing to commit a mixed revision"
                ) from exc
            self._speco_assert_parameter_storage_unchanged(
                draft_model, storage_signatures
            )

            # ``BucketedWeightReceiver._cleanup`` empties the device cache
            # before the fused KV rebuild above. Reclaim again after those
            # temporary tensors are dead; otherwise periodic validation can
            # hit 99% KV usage with several GiB still held as inactive cache.
            if is_npu:
                memory_before_reclaim = self._speco_npu_memory_snapshot(torch)
                self._speco_reclaim_draft_update_device_cache(torch)
                memory_after_reclaim = self._speco_npu_memory_snapshot(torch)

        self._speco_draft_weight_source = "online"
        self._speco_draft_runtime_revision = (
            int(getattr(self, "_speco_draft_runtime_revision", 0) or 0) + 1
        )
        runner = getattr(self, "model_runner", None)
        if runner is not None and os.getenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"):
            runner._speco_online_draft_revision = self._speco_draft_runtime_revision
        logger.warning(
            "SPECO committed online drafter revision=%d loaded_params=%d "
            "buckets=%d payload_bytes=%d receive_s=%.6f callback_submit_s=%.6f "
            "validation_and_metadata_s=%.6f elapsed_s=%.6f",
            self._speco_draft_runtime_revision,
            loaded_params,
            bucket_count,
            received_bytes,
            receive_s,
            callback_s,
            time.perf_counter() - metadata_started,
            time.perf_counter() - update_started,
        )
        if is_npu:
            logger.warning(
                "[speco draft memory] revision=%d MiB entry={%s} "
                "pre_reclaim={%s} post_reclaim={%s}",
                self._speco_draft_runtime_revision,
                self._speco_format_npu_memory_snapshot(memory_at_entry),
                self._speco_format_npu_memory_snapshot(memory_before_reclaim),
                self._speco_format_npu_memory_snapshot(memory_after_reclaim),
            )
        from verl_speco.integration.phase_timing import phase_timing_enabled

        if phase_timing_enabled():
            from verl_speco.integration.phase_timing import (
                configure_phase_logger,
                logger as phase_logger,
            )

            configure_phase_logger()
            phase_logger.warning(
                "[SpecoDraftReceive] revision=%s setup_import_s=%.6f "
                "prepare_model_s=%.6f receiver_init_s=%.6f receive_s=%.6f "
                "load_submit_s=%.6f callback_other_s=%.6f "
                "receive_outside_callback_s=%.6f total_s=%.6f",
                self._speco_draft_runtime_revision,
                setup_import_s,
                receiver_setup_started - receiver_entry_started - setup_import_s,
                receiver_setup_s,
                receive_s,
                load_submit_s,
                max(0.0, callback_s - load_submit_s),
                max(0.0, receive_s - callback_s),
                time.perf_counter() - receiver_entry_started,
            )
        self._speco_diag_draft_state("after_draft_ipc_update")
        # One-time diagnostic: check whether probabilistic sampling is active
        proposer = self._speco_resolve_draft_proposer()
        if proposer is not None and not getattr(
            self, "_speco_logged_sampling_mode", False
        ):
            self._speco_logged_sampling_mode = True
            missing_draft_logits = not hasattr(proposer, "draft_logits")
            draft_logits = getattr(proposer, "draft_logits", None)
            spec_cfg = getattr(
                getattr(getattr(self, "model_runner", None), "vllm_config", None),
                "speculative_config",
                None,
            )
            dsm = (
                getattr(spec_cfg, "draft_sample_method", "UNKNOWN")
                if spec_cfg
                else "NO_SPEC_CFG"
            )
            logger.warning(
                "[speco-diag:sampling_mode] draft_sample_method=%s draft_logits=%s proposer=%s",
                dsm,
                _describe_vllm_draft_logits(draft_logits, missing=missing_draft_logits),
                type(proposer).__name__,
            )
        if is_npu:
            trim_process_host_memory()
        return {"loaded_params": loaded_params, "has_draft_model": True}

    # ----------------------------------------------------------------
    # Initial DFlash/DSpark checkpoint load and level-2 wake-up fallback
    # ----------------------------------------------------------------

    def _speco_get_draft_checkpoint_path(self) -> str | None:
        """Resolve the DFlash drafter checkpoint path from speculative_config."""
        if not self._speco_is_dflash_draft():
            return None
        runner = getattr(self, "model_runner", None)
        if runner is None:
            return None
        vllm_cfg = getattr(runner, "vllm_config", None)
        spec_cfg = getattr(vllm_cfg, "speculative_config", None) if vllm_cfg else None
        draft_model_cfg = (
            getattr(spec_cfg, "draft_model_config", None) if spec_cfg else None
        )
        if draft_model_cfg is None:
            return None
        return getattr(draft_model_cfg, "model", None)

    def _speco_reload_draft_from_checkpoint(self) -> int:
        """Reload DFlash/DSpark drafter weights from checkpoint (safetensors).

        Used before the first serving request and as the fallback after
        sleep(level=2). Returns the number of weight tensors loaded.
        """
        import glob as _glob

        if not self._speco_is_dflash_draft():
            return 0

        draft_model, _ = self._speco_resolve_draft_model()
        if draft_model is None:
            logger.warning("[speco draft reload] no draft model found, skip")
            return 0

        ckpt_path = self._speco_get_draft_checkpoint_path()
        if not ckpt_path:
            logger.warning(
                "[speco draft reload] no draft checkpoint path configured, skip"
            )
            return 0

        st_files = sorted(_glob.glob(os.path.join(ckpt_path, "*.safetensors")))
        if not st_files:
            logger.warning(
                "[speco draft reload] no safetensors files in %s, skip", ckpt_path
            )
            return 0

        try:
            from safetensors.torch import load_file
        except ImportError:
            logger.warning("[speco draft reload] safetensors not available, skip")
            return 0

        weights_iter = []
        for st_file in st_files:
            state_dict = load_file(st_file, device="cpu")
            for name, tensor in state_dict.items():
                weights_iter.append((name, tensor))

        if not weights_iter:
            logger.warning("[speco draft reload] checkpoint empty, skip")
            return 0

        try:
            draft_model.load_weights(iter(weights_iter))
            self._speco_rebuild_draft_metadata_buffers(draft_model)
            loaded_count = len(weights_iter)
        except Exception as exc:
            logger.warning("[speco draft reload] load_weights failed: %s", exc)
            return 0

        self._speco_draft_weight_source = "checkpoint"
        return loaded_count

    def speco_ensure_draft_initialized(self) -> dict[str, Any]:
        """Load the base drafter once, before its first serving request."""
        source = getattr(self, "_speco_draft_weight_source", None)
        if source in {"checkpoint", "online"}:
            return {"initialized": True, "source": source, "loaded_params": 0}
        if not self._speco_is_dflash_draft():
            return {
                "initialized": False,
                "source": "not_applicable",
                "loaded_params": 0,
            }

        loaded_params = self._speco_reload_draft_from_checkpoint()
        if loaded_params <= 0:
            raise RuntimeError(
                "Failed to initialize the serving drafter from its configured "
                "checkpoint before the first rollout request"
            )
        return {
            "initialized": True,
            "source": "checkpoint",
            "loaded_params": loaded_params,
        }

    def _speco_resolve_target_model(self):
        runner = getattr(self, "model_runner", None)
        if runner is None:
            return None
        get_model = getattr(runner, "get_model", None)
        if callable(get_model):
            try:
                return get_model()
            except (AttributeError, ValueError):
                return None
        return getattr(runner, "model", None)

    @staticmethod
    def _speco_resolve_lm_head_weight(model: Any):
        lm_head = getattr(model, "lm_head", None)
        weight = getattr(lm_head, "weight", None)
        if weight is not None:
            return weight
        get_language_model = getattr(model, "get_language_model", None)
        if callable(get_language_model):
            language_model = get_language_model()
            lm_head = getattr(language_model, "lm_head", None)
            weight = getattr(lm_head, "weight", None)
            if weight is not None:
                return weight
        return None

    def _speco_sync_dspark_lm_head_from_target(self) -> int:
        """Update only the Actor-owned LM head and preserve trained draft weights."""

        if not self._speco_is_dspark_algorithm():
            return 0

        import torch

        target_model = self._speco_resolve_target_model()
        draft_model, _ = self._speco_resolve_draft_model()
        if target_model is None or draft_model is None:
            raise RuntimeError(
                "Cannot synchronize the DSpark rollout LM head after target update: "
                "target or draft model is unavailable"
            )

        target_weight = self._speco_resolve_lm_head_weight(target_model)
        draft_weight = self._speco_resolve_lm_head_weight(draft_model)
        if target_weight is None or draft_weight is None:
            raise RuntimeError(
                "Cannot synchronize the DSpark rollout LM head: target or draft "
                "lm_head.weight is unavailable on this TP rank"
            )
        if tuple(target_weight.shape) != tuple(draft_weight.shape):
            draft_config = getattr(draft_model, "config", None)
            draft_vocab = getattr(draft_config, "draft_vocab_size", None)
            target_vocab = getattr(draft_model, "target_vocab_size", None)
            draft_to_target = getattr(draft_model, "draft_id_to_target_id", None)
            if (
                _load_env_drafter_config().get("enable_drafter_training") is False
                and getattr(draft_model, "has_own_lm_head", False)
                and isinstance(draft_vocab, int)
                and isinstance(target_vocab, int)
                and 0 < draft_vocab < target_vocab
                and tuple(getattr(draft_to_target, "shape", ())) == (draft_vocab,)
                and target_weight.ndim == draft_weight.ndim == 2
                and target_weight.shape[1] == draft_weight.shape[1]
            ):
                # d2t stores offsets from draft IDs. Validate against the full
                # target vocabulary, even when this worker holds a TP shard.
                if not isinstance(
                    draft_to_target, torch.Tensor
                ) or draft_to_target.dtype not in (
                    torch.int32,
                    torch.int64,
                ):
                    raise RuntimeError(
                        "Fixed DSpark checkpoint d2t must be an integer tensor"
                    )
                draft_ids = torch.arange(draft_vocab, device=draft_to_target.device)
                target_ids = draft_ids + draft_to_target
                if not bool(((target_ids >= 0) & (target_ids < target_vocab)).all()):
                    raise RuntimeError(
                        "Fixed DSpark checkpoint d2t maps a token outside the target vocabulary"
                    )
                # Duplicate target ids would leave the preserved checkpoint head
                # with a mapping that does not describe a subset of the target
                # vocabulary. Offsets themselves may repeat, so validate the
                # resolved target ids on CPU to stay device-agnostic.
                if int(torch.unique(target_ids.cpu()).numel()) != int(draft_vocab):
                    raise RuntimeError(
                        "Fixed DSpark checkpoint d2t maps multiple draft tokens "
                        "to the same target token"
                    )
                logger.info(
                    "SPECO preserved the fixed DSpark checkpoint LM head "
                    "(draft vocabulary=%d, target vocabulary=%d)",
                    draft_vocab,
                    target_vocab,
                )
                return 0
            raise RuntimeError(
                "Cannot synchronize the DSpark rollout LM head because TP-local "
                f"shapes differ: target={tuple(target_weight.shape)} "
                f"draft={tuple(draft_weight.shape)}"
            )

        with torch.no_grad():
            draft_weight.copy_(
                target_weight.to(
                    device=draft_weight.device,
                    dtype=draft_weight.dtype,
                ),
                non_blocking=False,
            )
        return 1

    def update_weights_from_ipc(
        self,
        peft_config: dict | None = None,
        base_sync_done=False,
        use_shm: bool = False,
    ):
        """Update target weights while preserving online-owned drafter state."""
        is_dspine = _is_dspine_worker(self)
        if is_dspine:
            if peft_config is not None:
                raise ValueError("DSpine requires a full actor weight update.")
            self.speco_check_dspine_online_receiver()
        patch_verl_bucketed_weight_transfer_rebuild_ipc()
        patch_verl_bucketed_weight_transfer_shm_reuse()
        patch_verl_bucketed_weight_transfer_npu_staging()
        is_npu = _speco_is_npu_vllm_worker(self)
        # Diagnostic: check draft state BEFORE target sync.
        self._speco_diag_draft_state("before_target_sync")
        try:
            with (
                _speco_npu_target_staging(
                    self, peft_config=peft_config, use_shm=use_shm
                ),
                _speco_canonicalize_target_tied_weights(self, peft_config=peft_config),
            ):
                result = super().update_weights_from_ipc(
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                    use_shm=use_shm,
                )
            if is_dspine:
                # Both fixed and online drafts use a materialized table derived
                # from the shared target head. Refresh it after every actor sync.
                import torch

                self.speco_check_dspine_online_receiver()
                draft, _ = self._speco_resolve_draft_model()
                draft.build_dspine_serial_tables()
                torch.npu.synchronize()
                dspine_update.record_target_refresh(self)
                return result
            # Target synchronization must not roll the online drafter back to
            # its startup checkpoint. DSpark's outer proposal LM head is
            # Actor-owned, so update only that tensor after the target update.
            self._speco_diag_draft_state("after_target_sync")
            synced_lm_head = self._speco_sync_dspark_lm_head_from_target()
            if synced_lm_head > 0:
                logger.info(
                    "SPECO synchronized the Actor LM head into the DSpark rollout "
                    "drafter without replacing online weights (revision=%d)",
                    int(getattr(self, "_speco_draft_runtime_revision", 0) or 0),
                )
            self._speco_diag_draft_state("after_dspark_lm_head_sync")
            return result
        except BaseException:
            if is_dspine:
                # Teardown can remove the proposer. Preserve the refresh error.
                with suppress(Exception):
                    _, proposer = self._speco_resolve_draft_model()
                    if proposer is not None:
                        proposer._speco_publish_failed = True
            raise
        finally:
            if is_npu:
                trim_process_host_memory()

    def _speco_diag_draft_state(self, phase: str):
        """Log norms of key draft model parameters for debugging."""
        if not bool(_bool_or_none(os.getenv(SPECO_VLLM_DRAFT_DIAG_ENV))):
            return

        draft_model, _ = self._speco_resolve_draft_model()
        if draft_model is None:
            logger.warning("[speco-diag:%s] no draft model found", phase)
            return
        try:
            params = dict(draft_model.named_parameters())
            diag_keys = [
                k
                for k in params
                if any(s in k for s in ("markov", "fc.", "norm.", "layers.0."))
            ]
            if not diag_keys:
                diag_keys = list(params.keys())[:5]
            norms = {
                k: f"{params[k].data.float().norm().item():.4f}" for k in diag_keys[:6]
            }
            logger.warning("[speco-diag:%s] draft param norms: %s", phase, norms)
        except Exception as exc:
            logger.warning("[speco-diag:%s] failed: %s", phase, exc)
