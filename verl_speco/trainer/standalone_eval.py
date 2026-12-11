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
"""Periodic fixed-dataset validation and best-checkpoint saving for standalone drafters."""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
import random
import shutil
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from verl_speco.config import config_int
from verl_speco.trainer.checkpoint import (
    DrafterCheckpointMetadataError,
    all_ranks_true,
    atomic_write_json,
    get_drafter_checkpoint_metadata,
    get_drafter_checkpoint_step,
    is_pretrained_drafter_checkpoint,
    release_checkpoint_host_memory,
)
from verl_speco.trainer.draft_dataset import (
    DraftFeatureDataLoader,
    DraftFeatureDataLoaderConfig,
)
from verl_speco.trainer.feature_store import (
    MANIFEST_NAME,
    METADATA_NAME,
    build_feature_store_from_config,
)
from verl_speco.trainer.standalone_resume import (
    parse_bool_setting,
    validate_eval_state,
)

logger = logging.getLogger(__name__)

BEST_CHECKPOINT_DIRNAME = "best"
_ALLOWED_VAL_STORE_TYPES = frozenset({"torch_shard", "vllm_safetensors", "safetensors"})
_ALLOWED_METRIC_MODES = frozenset({"min", "max"})
_STAT_KEYS = (
    "loss",
    "vloss",
    "ploss",
    "tokens",
    "correct",
    "eval_tokens",
    "top1",
    "top5",
    "quality_tokens",
    "accept_sum",
    "scored_blocks",
    "sim_accept_sum",
    "sim_blocks",
    "batches",
    "nonfinite",
    "read_errors",
)
_DIAG_ACCUM = (
    ("correct", "correct_count"),
    ("eval_tokens", "eval_token_count"),
    ("top1", "top1_correct_count"),
    ("top5", "top5_correct_count"),
    ("quality_tokens", "quality_token_count"),
    ("accept_sum", "accepted_length_sum"),
    ("scored_blocks", "scored_block_count"),
    ("sim_accept_sum", "simulated_accept_length_sum"),
    ("sim_blocks", "simulated_accept_block_count"),
)


@dataclass(frozen=True)
class StandaloneEvalConfig:
    """Validated settings for periodic standalone drafter validation."""

    interval_steps: int
    eval_on_final_step: bool = True
    max_batches: int = 0
    batch_size_per_gpu: int | None = None
    val_feature_store: dict[str, Any] = field(default_factory=dict)
    save_best_checkpoint: bool = True
    best_metric_name: str = "val/loss"
    best_metric_mode: str = "min"
    seed: int = 0


def _non_neg_int(value: Any, name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _plain_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if OmegaConf.is_config(value):
        raw = OmegaConf.to_container(value, resolve=True)
        return dict(raw) if isinstance(raw, dict) else {}
    if isinstance(value, Mapping):
        return {str(k): v for k, v in value.items()}
    raise ValueError(
        f"Expected mapping for validation config, got {type(value).__name__}"
    )


def effective_eval_batch_size(eval_cfg: StandaloneEvalConfig, training_cfg: Any) -> int:
    """Resolve the per-rank validation batch size."""
    if eval_cfg.batch_size_per_gpu is not None:
        return int(eval_cfg.batch_size_per_gpu)
    return int(training_cfg.get("batch_size_per_gpu", 4))


def parse_standalone_eval_config(training_cfg: Any) -> StandaloneEvalConfig | None:
    """Parse validation config; return ``None`` when ``eval_interval_steps == 0``.

    ``eval_interval_steps == 0`` disables all validation, including
    ``eval_on_final_step``, with zero extra runtime overhead.
    """
    interval = _non_neg_int(
        training_cfg.get("eval_interval_steps", 0), "eval_interval_steps"
    )
    if interval == 0:
        return None
    raw_bs = training_cfg.get("eval_batch_size_per_gpu", None)
    if raw_bs is not None and (
        isinstance(raw_bs, bool) or not isinstance(raw_bs, int) or raw_bs <= 0
    ):
        raise ValueError(
            "eval_batch_size_per_gpu must be a positive integer or null, "
            f"got {raw_bs!r}"
        )
    metric_name = training_cfg.get("best_metric_name", "val/loss")
    if not isinstance(metric_name, str) or not metric_name.strip():
        raise ValueError(
            f"best_metric_name must be a non-empty string, got {metric_name!r}"
        )
    raw_mode = training_cfg.get("best_metric_mode", "min") or "min"
    metric_mode = str(raw_mode).strip().lower()
    if metric_mode not in _ALLOWED_METRIC_MODES:
        raise ValueError(
            f"best_metric_mode must be 'min' or 'max', got {metric_mode!r}"
        )

    val_store_cfg = _plain_dict(training_cfg.get("val_feature_store"))
    val_path = val_store_cfg.get("path")
    if not isinstance(val_path, (str, os.PathLike)) or not str(val_path).strip():
        raise ValueError(
            "eval_interval_steps > 0 requires "
            "actor_rollout_ref.rollout.drafter.training.val_feature_store.path"
        )
    val_path_obj = Path(os.fspath(val_path))
    if not val_path_obj.is_dir():
        raise ValueError(
            f"val_feature_store.path does not exist or is not a directory: {val_path!r}"
        )
    train_store_cfg = _plain_dict(training_cfg.get("feature_store"))
    train_path = train_store_cfg.get("path")
    if (
        isinstance(train_path, (str, os.PathLike))
        and str(train_path).strip()
        and val_path_obj.resolve() == Path(os.fspath(train_path)).resolve()
    ):
        raise ValueError(
            "val_feature_store.path must differ from training feature_store.path: "
            f"{val_path_obj.resolve()}"
        )
    train_type = str(train_store_cfg.get("type") or "torch_shard").strip().lower()
    raw_type = val_store_cfg.get("type")
    store_type = (
        str(raw_type).strip().lower()
        if raw_type is not None and str(raw_type).strip()
        else (train_type if train_type in _ALLOWED_VAL_STORE_TYPES else "torch_shard")
    )
    if store_type not in _ALLOWED_VAL_STORE_TYPES:
        allowed = sorted(_ALLOWED_VAL_STORE_TYPES)
        raise ValueError(
            f"val_feature_store.type must be one of {allowed}, got {store_type!r}"
        )
    return StandaloneEvalConfig(
        interval_steps=interval,
        eval_on_final_step=parse_bool_setting(
            training_cfg.get("eval_on_final_step", True), default=True
        ),
        max_batches=_non_neg_int(
            training_cfg.get("eval_max_batches", 0), "eval_max_batches"
        ),
        batch_size_per_gpu=int(raw_bs) if raw_bs is not None else None,
        val_feature_store={
            **val_store_cfg,
            "type": store_type,
            "path": os.fspath(val_path),
        },
        save_best_checkpoint=parse_bool_setting(
            training_cfg.get("save_best_checkpoint", True), default=True
        ),
        best_metric_name=metric_name.strip(),
        best_metric_mode=metric_mode,
        seed=int(training_cfg.get("seed", 0) or 0),
    )


def _eval_config_agreement_summary(
    eval_cfg: StandaloneEvalConfig | None, training_cfg: Any
) -> dict[str, Any] | None:
    if eval_cfg is None:
        return None
    vc = eval_cfg.val_feature_store
    return {
        "interval_steps": int(eval_cfg.interval_steps),
        "eval_on_final_step": bool(eval_cfg.eval_on_final_step),
        "max_batches": int(eval_cfg.max_batches),
        "batch_size_per_gpu": effective_eval_batch_size(eval_cfg, training_cfg),
        "save_best_checkpoint": bool(eval_cfg.save_best_checkpoint),
        "best_metric_name": eval_cfg.best_metric_name,
        "best_metric_mode": eval_cfg.best_metric_mode,
        "seed": int(eval_cfg.seed),
        "val_store_type": str(vc.get("type", "")),
        "val_store_path": str(Path(str(vc["path"])).resolve()),
        "strict_schema": bool(vc.get("strict_schema", True)),
        "min_sample_step": (
            None if vc.get("min_sample_step") is None else int(vc["min_sample_step"])
        ),
        "max_sample_step": (
            None if vc.get("max_sample_step") is None else int(vc["max_sample_step"])
        ),
        "on_error": str(vc.get("on_error", "skip") or "skip"),
        "max_consecutive_errors": config_int(vc, "max_consecutive_errors", 20),
        "min_supervised_tokens": int(vc.get("min_supervised_tokens", 1) or 0),
        "strict_token_alignment": str(
            vc.get("strict_token_alignment", "warn") or "warn"
        ),
    }


def validate_standalone_eval_config_across_ranks(
    eval_cfg: StandaloneEvalConfig | None,
    training_cfg: Any,
    *,
    rank: int,
    device: torch.device,
) -> None:
    """Fail fast if ranks disagree on validation enablement or configuration."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    local_summary = _eval_config_agreement_summary(eval_cfg, training_cfg)
    leader_summary: list[Any] = [local_summary if rank == 0 else None]
    dist.broadcast_object_list(leader_summary, src=0)
    if not all_ranks_true(local_summary == leader_summary[0], device):
        raise ValueError(
            "Standalone evaluation settings must agree across all ranks "
            "(interval, store path/type, save_best_checkpoint, metric, seed, filters)"
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _val_store_content_identity(
    val_root: Path,
    val_store: Any | None = None,
    *,
    store_type: str | None = None,
) -> dict[str, Any]:
    """Build an O(1)-file structural identity from manifest and metadata.

    Hashes ``manifest.jsonl`` and ``metadata.json`` (when present) rather than
    issuing per-shard ``stat()`` calls, avoiding O(N) metadata storms on large
    ``vllm_safetensors`` stores. This is a structural manifest/metadata
    fingerprint rather than a full tensor-content hash.
    """
    manifest_path = val_root / MANIFEST_NAME
    metadata_path = val_root / METADATA_NAME
    identity: dict[str, Any] = {"resolved_path": str(val_root)}
    if store_type is not None:
        identity["store_type"] = str(store_type)
    if manifest_path.is_file():
        identity["manifest_sha256"] = _file_sha256(manifest_path)
        identity["metadata_sha256"] = (
            _file_sha256(metadata_path) if metadata_path.is_file() else None
        )
        return identity
    if metadata_path.is_file():
        identity["metadata_sha256"] = _file_sha256(metadata_path)
    if val_store is not None and callable(getattr(val_store, "get_metadata", None)):
        meta = val_store.get_metadata()
        identity["store_metadata"] = {
            "format": meta.get("format"),
            "num_samples": meta.get("num_samples"),
            "num_shards": meta.get("num_shards"),
        }
    return identity


def compute_eval_config_fingerprint(
    eval_cfg: StandaloneEvalConfig,
    training_cfg: Any,
    *,
    val_store: Any | None = None,
) -> str:
    """Compute a deterministic fingerprint covering validation config and manifest."""
    summary = _eval_config_agreement_summary(eval_cfg, training_cfg)
    assert summary is not None
    # Interval and save_best_checkpoint do not alter scores on a fixed val pass.
    comparable = {
        "max_batches": summary["max_batches"],
        "batch_size_per_gpu": summary["batch_size_per_gpu"],
        "seed": summary["seed"],
        "val_store_type": summary["val_store_type"],
        "val_store_path": summary["val_store_path"],
        "strict_schema": summary["strict_schema"],
        "min_sample_step": summary["min_sample_step"],
        "max_sample_step": summary["max_sample_step"],
        "on_error": summary["on_error"],
        "max_consecutive_errors": summary["max_consecutive_errors"],
        "min_supervised_tokens": summary["min_supervised_tokens"],
        "strict_token_alignment": summary["strict_token_alignment"],
        "val_store_content": _val_store_content_identity(
            Path(summary["val_store_path"]),
            val_store=val_store,
            store_type=summary["val_store_type"],
        ),
    }
    encoded = json.dumps(comparable, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def validate_eval_fingerprint_across_ranks(
    fingerprint: str, *, rank: int, device: torch.device
) -> None:
    """Verify every rank sees the exact same validation dataset content and config."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return
    leader: list[Any] = [fingerprint if rank == 0 else None]
    dist.broadcast_object_list(leader, src=0)
    if not all_ranks_true(fingerprint == leader[0], device):
        raise ValueError(
            "Validation feature store content or evaluation config fingerprint "
            "differs across ranks"
        )


class BestCheckpointTracker:
    """Tracks the best finite validation metric across steps and resumes."""

    def __init__(
        self,
        metric_name: str = "val/loss",
        mode: str = "min",
        *,
        config_fingerprint: str | None = None,
    ):
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError(
                f"best_metric_name must be a non-empty string, got {metric_name!r}"
            )
        normalized = str(mode).strip().lower()
        if normalized not in _ALLOWED_METRIC_MODES:
            raise ValueError(f"best_metric_mode must be 'min' or 'max', got {mode!r}")
        if config_fingerprint is not None and (
            not isinstance(config_fingerprint, str) or not config_fingerprint.strip()
        ):
            raise ValueError(
                f"config_fingerprint must be a non-empty string or None, got {config_fingerprint!r}"
            )
        self.metric_name = metric_name.strip()
        self.mode = normalized
        self.config_fingerprint = (
            config_fingerprint.strip() if config_fingerprint is not None else None
        )
        self.best_value: float | None = None
        self.best_step: int | None = None

    def is_better(self, value: float) -> bool:
        if not math.isfinite(value):
            return False
        if self.best_value is None:
            return True
        if self.mode == "min":
            return value < self.best_value
        return value > self.best_value

    def update(self, metrics: Mapping[str, float], step: int) -> bool:
        nonfinite_batches = metrics.get("val/nonfinite_batches", 0.0)
        valid_flag = metrics.get("val/valid", 1.0)
        if (
            not math.isfinite(float(nonfinite_batches))
            or float(nonfinite_batches) > 0.0
            or not math.isfinite(float(valid_flag))
            or float(valid_flag) <= 0.0
        ):
            logger.warning(
                "[standalone eval] skipping best-checkpoint update at step=%s due to "
                "non-finite validation batches (val/nonfinite_batches=%s, val/valid=%s)",
                step,
                nonfinite_batches,
                valid_flag,
            )
            return False
        if self.metric_name not in metrics:
            logger.warning(
                "[standalone eval] best_metric_name=%r missing from metrics %s",
                self.metric_name,
                sorted(metrics.keys()),
            )
            return False
        value = float(metrics[self.metric_name])
        if not self.is_better(value):
            return False
        self.best_value = value
        self.best_step = int(step)
        return True

    def to_resume_state(self) -> dict[str, Any] | None:
        if self.best_value is None or self.best_step is None:
            return None
        state: dict[str, Any] = {
            "metric_name": self.metric_name,
            "mode": self.mode,
            "best_value": float(self.best_value),
            "best_step": int(self.best_step),
        }
        if self.config_fingerprint is not None:
            state["config_fingerprint"] = self.config_fingerprint
        return state

    def _is_compatible_state(
        self, validated: Mapping[str, Any], *, source: str
    ) -> bool:
        if (
            validated["metric_name"] != self.metric_name
            or validated["mode"] != self.mode
        ):
            logger.warning(
                "[standalone eval] ignoring %s best state (%s, %s); target is (%s, %s)",
                source,
                validated["metric_name"],
                validated["mode"],
                self.metric_name,
                self.mode,
            )
            return False
        saved_fp = validated.get("config_fingerprint")
        if self.config_fingerprint is not None:
            if saved_fp is not None and saved_fp != self.config_fingerprint:
                logger.warning(
                    "[standalone eval] ignoring %s best state: eval config/store "
                    "fingerprint changed (%s != %s)",
                    source,
                    saved_fp[:12],
                    self.config_fingerprint[:12],
                )
                return False
            if saved_fp is None:
                logger.warning(
                    "[standalone eval] %s best state has no eval config fingerprint; "
                    "reconciling by metric name/mode only",
                    source,
                )
        return True

    def load_resume_state(
        self,
        state: Mapping[str, Any] | None,
        *,
        source: str = "resume sidecar",
    ) -> bool:
        if state is None:
            return False
        validated = validate_eval_state(state)
        if not self._is_compatible_state(validated, source=source):
            return False
        self.best_value = validated["best_value"]
        self.best_step = validated["best_step"]
        return True


def _device_rng_module(device: torch.device) -> Any | None:
    device_type = getattr(device, "type", None) or torch.device(device).type
    if device_type == "cpu":
        return None
    mod = getattr(torch, device_type, None)
    avail = getattr(mod, "is_available", None)
    if mod is None or not callable(avail) or not avail():
        return None
    count_fn = getattr(mod, "device_count", None)
    if callable(count_fn) and int(count_fn()) <= 0:
        return None
    has_all = callable(getattr(mod, "get_rng_state_all", None)) and callable(
        getattr(mod, "set_rng_state_all", None)
    )
    has_single = callable(getattr(mod, "get_rng_state", None)) and callable(
        getattr(mod, "set_rng_state", None)
    )
    return mod if (has_all or has_single) else None


def _call_device_rng(fn: Callable[..., Any], *args: Any, device: torch.device) -> Any:
    try:
        return fn(*args, device)
    except TypeError:
        return fn(*args)


def _capture_accelerator_rng_states(
    device: torch.device,
) -> list[tuple[Any, str, Any, torch.device]]:
    """Save RNG state across all visible devices for active accelerator backends."""
    device_type = getattr(device, "type", None) or torch.device(device).type
    candidates: list[torch.device] = []
    seen_types: set[str] = set()
    if device_type != "cpu":
        candidates.append(torch.device(device))
        seen_types.add(device_type)
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None:
        try:
            acc_dev = accelerator.current_accelerator()
        except (RuntimeError, AssertionError, ValueError, AttributeError):
            acc_dev = None
        if (
            acc_dev is not None
            and acc_dev.type != "cpu"
            and acc_dev.type not in seen_types
        ):
            candidates.append(torch.device(acc_dev.type))
            seen_types.add(acc_dev.type)
    if not candidates:
        candidates.append(torch.device(device))

    captured: list[tuple[Any, str, Any, torch.device]] = []
    seen_mods: set[int] = set()
    for candidate in candidates:
        mod = _device_rng_module(candidate)
        if mod is None or id(mod) in seen_mods:
            continue
        seen_mods.add(id(mod))
        if callable(getattr(mod, "get_rng_state_all", None)) and callable(
            getattr(mod, "set_rng_state_all", None)
        ):
            states = [
                s.clone() if torch.is_tensor(s) else s for s in mod.get_rng_state_all()
            ]
            captured.append((mod, "all", states, candidate))
        else:
            state = _call_device_rng(mod.get_rng_state, device=candidate)
            if torch.is_tensor(state):
                state = state.clone()
            captured.append((mod, "single", state, candidate))
    return captured


def _restore_accelerator_rng_states(
    captured: list[tuple[Any, str, Any, torch.device]],
) -> None:
    for mod, mode, state, candidate in captured:
        if mode == "all":
            mod.set_rng_state_all(state)
        else:
            _call_device_rng(mod.set_rng_state, state, device=candidate)


@contextlib.contextmanager
def isolated_eval_context(
    model: Any, device: torch.device, *, eval_seed: int | None = None
):
    """Run eval under ``no_grad`` while strictly isolating model mode and RNG state."""
    import numpy as np

    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state().clone()
    dev_states = _capture_accelerator_rng_states(device)
    dev_mod = _device_rng_module(device)
    if model is None:
        saved_modes: list[tuple[Any, bool]] = []
    elif hasattr(model, "modules"):
        saved_modes = [(m, bool(m.training)) for m in model.modules()]
    else:
        saved_modes = [(model, bool(getattr(model, "training", True)))]
    try:
        if eval_seed is not None:
            seed = int(eval_seed) % (2**63)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            if dev_mod is not None and callable(getattr(dev_mod, "manual_seed", None)):
                dev_mod.manual_seed(seed)
        if model is not None:
            model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, was_training in saved_modes:
            module.train(was_training)
        _restore_accelerator_rng_states(dev_states)
        torch.set_rng_state(cpu_state)
        np.random.set_state(np_state)
        random.setstate(py_state)


def _store_has_at_least_samples(store: Any, min_samples: int) -> bool:
    """Bounded streaming check that ``store`` has at least ``min_samples`` entries."""
    needed = max(1, int(min_samples))
    manifest_path = getattr(store, "manifest_path", None)
    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        if not manifest_file.is_file():
            return False
        total = 0
        with manifest_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                entry = json.loads(stripped)
                total += max(0, int(entry.get("num_samples", 1)))
                if total >= needed:
                    return True
        return False
    if hasattr(store, "iter_keys"):
        count = sum(
            1 for _ in itertools.islice(store.iter_keys(shuffle=False, seed=0), needed)
        )
        return count >= needed
    return True


def _verify_initial_store_shards(
    store: Any,
    val_root: Path,
    *,
    store_type: str,
    min_samples: int,
) -> None:
    """Verify referenced validation shard files exist and are non-empty.

    Checks every manifest shard for ``torch_shard`` stores and a bounded prefix
    covering at least ``min_samples`` entries for ``vllm_safetensors`` /
    ``safetensors`` stores to avoid O(N) startup ``stat()`` storms.
    """
    manifest_path = getattr(store, "manifest_path", None)
    if manifest_path is None:
        return
    manifest_file = Path(manifest_path)
    if not manifest_file.is_file():
        return
    check_all = store_type == "torch_shard"
    needed = max(1, int(min_samples))
    total_samples = 0
    checked_shards = 0
    with manifest_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            entry = json.loads(stripped)
            shard_name = entry.get("path")
            if not isinstance(shard_name, str) or not shard_name.strip():
                raise ValueError(
                    f"Validation manifest entry in {manifest_file} is missing 'path'"
                )
            shard_path = val_root / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(
                    f"Validation feature store shard does not exist: {shard_path}"
                )
            if shard_path.stat().st_size <= 0:
                raise ValueError(
                    f"Validation feature store shard is empty (0 bytes): {shard_path}"
                )
            checked_shards += 1
            total_samples += max(0, int(entry.get("num_samples", 1)))
            if not check_all and total_samples >= needed:
                break
    if checked_shards == 0:
        raise ValueError(
            f"Validation feature store manifest {manifest_file} references no shards"
        )


def build_validation_store_and_loader(
    eval_cfg: StandaloneEvalConfig,
    training_cfg: Any,
    *,
    rank: int,
    world_size: int,
) -> tuple[Any, DraftFeatureDataLoader]:
    """Open the fixed read-only validation store and build a deterministic loader."""
    vc = eval_cfg.val_feature_store
    val_path = Path(str(vc["path"]))
    if not val_path.is_dir():
        raise FileNotFoundError(
            f"Validation feature store directory does not exist: {val_path}"
        )
    store = build_feature_store_from_config(vc, read_only=True)
    try:
        min_needed = max(1, int(world_size))
        if not _store_has_at_least_samples(store, min_needed):
            raise ValueError(
                f"Validation feature store at {str(val_path)!r} is empty or has "
                f"fewer than world_size={min_needed} sample(s)"
            )
        _verify_initial_store_shards(
            store,
            val_path,
            store_type=str(vc.get("type", "torch_shard")),
            min_samples=min_needed,
        )
        batch_size = effective_eval_batch_size(eval_cfg, training_cfg)
        loader_cfg = DraftFeatureDataLoaderConfig(
            batch_size=batch_size,
            rank=rank,
            world_size=world_size,
            shuffle=False,
            seed=eval_cfg.seed,
            repeat=False,
            min_sample_step=(
                None
                if vc.get("min_sample_step") is None
                else int(vc["min_sample_step"])
            ),
            max_sample_step=(
                None
                if vc.get("max_sample_step") is None
                else int(vc["max_sample_step"])
            ),
            group_by_length=False,
            on_error=str(vc.get("on_error", "skip") or "skip"),
            max_consecutive_errors=config_int(vc, "max_consecutive_errors", 20),
            min_supervised_tokens=int(vc.get("min_supervised_tokens", 1) or 0),
            strict_token_alignment=str(
                vc.get("strict_token_alignment", "warn") or "warn"
            ),
        )
        loader = DraftFeatureDataLoader(store, loader_cfg)
    except BaseException:
        try:
            store.close()
        except Exception:
            logger.exception("Failed to close validation store after setup error")
        raise
    return store, loader


def _scalar_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if torch.is_tensor(value):
        return float(value.detach().float().item())
    return float(value)


def _sync_flags_max(
    flags: tuple[bool, ...], device: torch.device, *, distributed: bool
) -> tuple[bool, ...]:
    if not distributed:
        return flags
    tensor = torch.tensor(
        [1 if flag else 0 for flag in flags], dtype=torch.int32, device=device
    )
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tuple(bool(x) for x in tensor.cpu().tolist())


def all_ranks_agree(flag: bool, device: torch.device) -> bool:
    """Return True iff every rank in the default process group passes the same boolean."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return True
    any_true, any_false = _sync_flags_max(
        (bool(flag), not bool(flag)),
        device,
        distributed=True,
    )
    return not (any_true and any_false)


def _prepare_eval_batch(
    trainer: Any, raw_item: Any, step: int
) -> dict[str, Any] | None:
    if isinstance(raw_item, Mapping):
        return dict(raw_item)
    samples = list(raw_item)
    had_bs = hasattr(trainer, "batch_size")
    prev_bs = getattr(trainer, "batch_size", None)
    had_pad = hasattr(trainer, "_current_pad_size")
    prev_pad = getattr(trainer, "_current_pad_size", 0)
    if had_bs and samples:
        trainer.batch_size = len(samples)
    try:
        return trainer.prepare_training_batch_from_samples(samples, step=step)
    finally:
        if had_bs:
            trainer.batch_size = prev_bs
        if had_pad:
            trainer._current_pad_size = prev_pad


def _step_window_bounds(eval_loader: Any) -> tuple[int | None, int | None]:
    cfg = getattr(eval_loader, "config", None)
    if cfg is None:
        return None, None
    min_step = getattr(cfg, "min_sample_step", None)
    max_step = getattr(cfg, "max_sample_step", None)
    return (
        None if min_step is None else int(min_step),
        None if max_step is None else int(max_step),
    )


def evaluate_standalone_drafter(
    trainer: Any,
    eval_loader: Iterable[Any],
    *,
    step: int,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    max_batches: int = 0,
    eval_seed: int | None = None,
    min_sample_step: int | None = None,
    max_sample_step: int | None = None,
) -> dict[str, float]:
    """Run one deterministic validation pass and all-reduce weighted metrics across ranks."""
    del world_size
    started = time.perf_counter()
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    loader_min_step, loader_max_step = _step_window_bounds(eval_loader)
    eff_min_step = loader_min_step if min_sample_step is None else int(min_sample_step)
    eff_max_step = loader_max_step if max_sample_step is None else int(max_sample_step)
    uses_step_window = eff_min_step is not None or eff_max_step is not None
    filter_stats = getattr(eval_loader, "filter_stats", None)
    kept_before = (
        int(filter_stats.get("kept", 0)) if isinstance(filter_stats, Mapping) else None
    )
    read_errors_before = (
        int(filter_stats.get("read_errors", 0))
        if isinstance(filter_stats, Mapping)
        else None
    )

    acc = {name: 0.0 for name in _STAT_KEYS}
    ulysses_ctx = getattr(trainer, "_ulysses_group_context", contextlib.nullcontext)
    device_type = getattr(device, "type", None) or torch.device(device).type
    seed: int | None = None
    if eval_seed is not None:
        digest = hashlib.sha256(
            f"eval:{int(eval_seed)}:{int(rank)}".encode("ascii")
        ).digest()[:8]
        seed = int.from_bytes(digest, "big") % (2**63)

    with isolated_eval_context(getattr(trainer, "model", None), device, eval_seed=seed):
        iter_error: BaseException | None = None
        iterator = None
        try:
            iterator = iter(eval_loader)
        except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
            iter_error = exc
        if not all_ranks_true(iter_error is None, device):
            raise RuntimeError(
                f"Standalone evaluation loader initialization failed at step={step}"
            ) from iter_error
        assert iterator is not None

        while True:
            if max_batches > 0 and int(acc["batches"]) >= max_batches:
                break

            fetch_error: BaseException | None = None
            no_usable = False
            exhausted = False
            prep_error: BaseException | None = None
            batch_none = False
            batch: dict[str, Any] | None = None
            try:
                raw_item = next(iterator)
            except StopIteration:
                exhausted = True
            except RuntimeError as exc:
                if "produced no usable samples" in str(exc) and acc["batches"] == 0.0:
                    no_usable = True
                fetch_error = exc
            except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
                fetch_error = exc
            else:
                try:
                    batch = _prepare_eval_batch(trainer, raw_item, step)
                    batch_none = batch is None
                except Exception as exc:  # noqa: BLE001 - sync failure across ranks
                    prep_error = exc

            (
                any_fetch_error,
                any_no_usable,
                any_exhausted,
                any_prep_error,
                any_batch_none,
            ) = _sync_flags_max(
                (
                    fetch_error is not None,
                    no_usable,
                    exhausted,
                    prep_error is not None,
                    batch_none,
                ),
                device,
                distributed=distributed,
            )
            if any_no_usable:
                raise RuntimeError(
                    "Standalone evaluation produced no usable samples after "
                    f"filtering at step={step}; check val_feature_store and "
                    "read-side filters"
                ) from fetch_error
            if any_fetch_error:
                raise RuntimeError(
                    f"Standalone evaluation batch fetch failed at step={step}"
                ) from fetch_error
            if any_prep_error:
                raise RuntimeError(
                    f"Standalone evaluation batch preparation failed at step={step}"
                ) from prep_error
            if any_exhausted:
                break
            if any_batch_none:
                continue
            assert batch is not None

            compute_error: BaseException | None = None
            parsed: (
                tuple[float, float, float, float, Mapping[str, Any] | None] | None
            ) = None
            try:
                default_pad = getattr(trainer, "_current_pad_size", 0)
                pad_size = int(batch.get("_speco_pad_size", default_pad) or 0)
                loss_batch = {
                    k: v for k, v in batch.items() if not str(k).startswith("_speco_")
                }
                amp_ctx: contextlib.AbstractContextManager[Any] = (
                    torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16)
                    if device_type != "cpu"
                    else contextlib.nullcontext()
                )
                with ulysses_ctx(), amp_ctx:
                    out = trainer.backend.compute_loss(
                        trainer.model, loss_batch, pad_size
                    )
                lv = _scalar_float(out.get("total_local_vloss"))
                lp = _scalar_float(out.get("total_local_ploss"))
                ln = _scalar_float(out.get("local_num_tokens"))
                weighted = (
                    _scalar_float(out.get("v_weight"), 1.0) * lv
                    + _scalar_float(out.get("p_weight"), 1.0) * lp
                )
                diag = out.get("diagnostics")
                parsed = (
                    weighted,
                    lv,
                    lp,
                    ln,
                    diag if isinstance(diag, Mapping) else None,
                )
            except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
                compute_error = exc

            if not all_ranks_true(compute_error is None, device):
                raise RuntimeError(
                    f"Standalone evaluation compute_loss failed at step={step}"
                ) from compute_error
            assert parsed is not None
            weighted, lv, lp, ln, diag = parsed
            acc["batches"] += 1.0
            if not all(math.isfinite(x) for x in (weighted, lv, lp, ln)):
                acc["nonfinite"] += 1.0
                continue
            if ln <= 0.0:
                continue
            acc["loss"] += weighted
            acc["vloss"] += lv
            acc["ploss"] += lp
            acc["tokens"] += ln
            if diag is not None:
                for dst, src in _DIAG_ACCUM:
                    acc[dst] += _scalar_float(diag.get(src))

    local_read_errors_delta = (
        max(0, int(filter_stats.get("read_errors", 0)) - read_errors_before)
        if isinstance(filter_stats, Mapping) and read_errors_before is not None
        else 0
    )
    acc["read_errors"] = float(local_read_errors_delta)

    stats = torch.tensor(
        [acc[k] for k in _STAT_KEYS], dtype=torch.float32, device=device
    )
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    g = dict(zip(_STAT_KEYS, (float(x) for x in stats.cpu().tolist()), strict=True))
    total_read_errors_delta = int(round(g["read_errors"]))

    elapsed = max(time.perf_counter() - started, 0.0)
    if distributed:
        t = torch.tensor([elapsed], dtype=torch.float32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        elapsed = float(t.item())

    if g["tokens"] <= 0.0 and g["nonfinite"] <= 0.0:
        kept_delta = (
            int(filter_stats.get("kept", 0)) - kept_before
            if isinstance(filter_stats, Mapping) and kept_before is not None
            else None
        )
        local_empty_step_window = (
            uses_step_window
            and g["batches"] <= 0.0
            and total_read_errors_delta == 0
            and (kept_delta is None or kept_delta > 0)
        )
        if all_ranks_true(local_empty_step_window, device):
            if rank == 0:
                logger.warning(
                    "[standalone eval] step=%s: step-window filter "
                    "(min_sample_step=%s, max_sample_step=%s) matched 0 usable "
                    "validation batches; skipping evaluation and best-checkpoint update",
                    step,
                    eff_min_step,
                    eff_max_step,
                )
            return {}
        if total_read_errors_delta > 0:
            raise RuntimeError(
                "Standalone evaluation encountered shard read errors "
                f"(read_errors_delta={total_read_errors_delta}, "
                f"local={local_read_errors_delta}) and produced 0 usable "
                f"validation tokens at step={step}; refusing to skip validation"
            )
        raise RuntimeError(
            "Standalone evaluation produced 0 usable validation tokens across "
            f"{int(g['batches'])} batches at step={step}; check val_feature_store "
            "contents and read-side filters (min_supervised_tokens, "
            "strict_token_alignment, min_sample_step/max_sample_step)"
        )

    if total_read_errors_delta > 0 and (rank == 0 or local_read_errors_delta > 0):
        logger.warning(
            "[standalone eval] rank=%s step=%s: skipped %s shard read error(s) "
            "(local=%s) during validation under on_error=skip; validation metrics "
            "reflect only readable batches. Set val_feature_store.on_error=raise "
            "for strict validation sets.",
            rank,
            step,
            total_read_errors_delta,
            local_read_errors_delta,
        )

    has_nonfinite = g["nonfinite"] > 0.0
    metrics: dict[str, float] = {
        "val/tokens": g["tokens"],
        "val/batches": g["batches"],
        "val/elapsed_sec": elapsed,
        "val/nonfinite_batches": g["nonfinite"],
        "val/valid": 0.0 if has_nonfinite else 1.0,
    }
    if has_nonfinite:
        metrics["val/loss"] = float("nan")
    else:
        metrics["val/loss"] = g["loss"] / g["tokens"]
        metrics["val/vloss"] = g["vloss"] / g["tokens"]
        metrics["val/ploss"] = g["ploss"] / g["tokens"]
    if g["quality_tokens"] > 0.0:
        metrics["val/top1_acc"] = g["top1"] / g["quality_tokens"]
        metrics["val/top5_acc"] = g["top5"] / g["quality_tokens"]
    if g["eval_tokens"] > 0.0:
        metrics["val/accuracy"] = g["correct"] / g["eval_tokens"]
        metrics.setdefault("val/top1_acc", metrics["val/accuracy"])
    if g["scored_blocks"] > 0.0:
        metrics["val/mean_accept_length"] = 1.0 + g["accept_sum"] / g["scored_blocks"]
    if g["sim_blocks"] > 0.0:
        metrics["val/simulated_acc_len"] = g["sim_accept_sum"] / g["sim_blocks"]
    return metrics


def format_standalone_eval_log(
    step: int,
    metrics: Mapping[str, float],
    tracker: BestCheckpointTracker,
    *,
    is_best: bool,
) -> str:
    """Format a concise console summary for rank-0 validation logs."""
    fields = [f"step={int(step)}"]
    for key, label in (
        ("val/loss", "val_loss"),
        ("val/top1_acc", "top1"),
        ("val/top5_acc", "top5"),
        ("val/accuracy", "acc"),
        ("val/mean_accept_length", "mean_accept_len"),
        ("val/tokens", "tokens"),
        ("val/valid", "valid"),
        ("val/nonfinite_batches", "nonfinite"),
        ("val/elapsed_sec", "elapsed"),
    ):
        if key not in metrics:
            continue
        val = float(metrics[key])
        if key in {"val/tokens", "val/nonfinite_batches"}:
            fields.append(
                f"{label}={int(val)}" if math.isfinite(val) else f"{label}={val}"
            )
        elif key == "val/valid":
            fields.append(f"{label}={1 if (math.isfinite(val) and val > 0.0) else 0}")
        elif key == "val/elapsed_sec":
            fields.append(f"{label}={val:.3f}s")
        else:
            fields.append(f"{label}={val:.4f}")
    if tracker.best_value is not None and tracker.best_step is not None:
        fields.append(
            f"best_{tracker.metric_name}="
            f"{tracker.best_value:.4f}@step_{tracker.best_step}"
        )
    if is_best:
        fields.append("new_best=true")
    return " ".join(fields)


def _fsync_dir(path: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_replace_directory(staging_dir: Path, target_dir: Path) -> None:
    """Publish ``staging_dir`` at ``target_dir`` via same-FS rename with backup.

    Uses a backup rename (``target -> .best.prev.<id>``, ``staging -> target``)
    with rollback on failure. Startup recovery (:func:`recover_best_checkpoint_directory`)
    follows a conservative published-``best/``-first policy: it promotes the
    latest valid complete candidate across ``.best.tmp.*`` and ``.best.prev.*``
    only when ``best/`` is missing or invalid, and cleans remaining incomplete
    or stale leftovers (including complete staging directories when ``best/`` is
    already valid).
    """
    if target_dir.is_symlink():
        raise ValueError(f"Best checkpoint target must not be a symlink: {target_dir}")
    _fsync_dir(staging_dir)
    if not target_dir.exists():
        os.replace(staging_dir, target_dir)
        _fsync_dir(target_dir.parent)
        return
    backup_dir = target_dir.parent / f".{target_dir.name}.prev.{uuid.uuid4().hex}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(staging_dir, target_dir)
    except BaseException:
        if backup_dir.exists() and not target_dir.exists():
            os.replace(backup_dir, target_dir)
            _fsync_dir(target_dir.parent)
        raise
    _fsync_dir(target_dir.parent)
    shutil.rmtree(backup_dir, ignore_errors=True)


_CHECKPOINT_OWNER_MARKER = ".standalone-checkpoint-owner"


def _safe_is_pretrained_drafter_checkpoint(
    path: str | os.PathLike[str] | None,
) -> bool:
    """Return ``False`` instead of raising when checkpoint metadata is corrupted."""
    if not path:
        return False
    try:
        return bool(is_pretrained_drafter_checkpoint(path))
    except (DrafterCheckpointMetadataError, ValueError, OSError) as exc:
        logger.warning(
            "[standalone eval] treating checkpoint %s as invalid due to "
            "metadata/IO error: %s",
            path,
            exc,
        )
        return False


def _safe_checkpoint_step(path: Path) -> int:
    try:
        step = get_drafter_checkpoint_step(path)
        return int(step) if step is not None else -1
    except (DrafterCheckpointMetadataError, ValueError, OSError):
        return -1


def _safe_checkpoint_mtime(path: Path) -> float:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return -1.0


def _safe_is_complete_best_checkpoint(candidate: Path) -> bool:
    """Verify ``candidate`` is a complete, non-corrupt best checkpoint (incl. EP).

    Requires canonical lowercase ``best_metric_mode`` (``"min"`` or ``"max"``),
    matching :func:`validate_eval_state`. Legacy or custom ``best/metadata.json``
    files missing ``best_metric_mode`` are treated as invalid so startup recovery
    and resume do not guess the optimization direction.
    """
    if candidate.is_symlink() or not candidate.is_dir():
        return False
    metadata_path = candidate / "metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        return False
    if not _safe_is_pretrained_drafter_checkpoint(candidate):
        return False
    try:
        meta = get_drafter_checkpoint_metadata(candidate)
    except (DrafterCheckpointMetadataError, ValueError, OSError) as exc:
        logger.warning(
            "[standalone eval] treating checkpoint %s as invalid: %s",
            candidate,
            exc,
        )
        return False
    if not meta or meta.get("complete", True) is not True:
        return False
    metric_name = meta.get("best_metric_name")
    best_value = meta.get("best_metric_value")
    step = meta.get("step")
    if (
        not isinstance(metric_name, str)
        or not metric_name.strip()
        or isinstance(best_value, bool)
        or not isinstance(best_value, (int, float))
        or not math.isfinite(float(best_value))
        or isinstance(step, bool)
        or not isinstance(step, int)
        or step < 0
    ):
        return False
    metric_mode = meta.get("best_metric_mode")
    if not isinstance(metric_mode, str) or metric_mode not in _ALLOWED_METRIC_MODES:
        return False
    ep_world_size: int | None = None
    ep_rel = "ep_experts"
    ep_experts = meta.get("ep_experts")
    if ep_experts is not None:
        if not isinstance(ep_experts, Mapping):
            return False
        raw_rel = ep_experts.get("path", "ep_experts")
        if not isinstance(raw_rel, str) or not raw_rel.strip():
            return False
        ep_rel = raw_rel
        raw_ws = ep_experts.get("world_size")
        if isinstance(raw_ws, bool) or not isinstance(raw_ws, int) or raw_ws <= 0:
            return False
        ep_world_size = raw_ws
    elif meta.get("ep_enabled") is True:
        raw_ws = meta.get("ep_world_size")
        if isinstance(raw_ws, bool) or not isinstance(raw_ws, int) or raw_ws <= 0:
            return False
        ep_world_size = raw_ws
    elif (candidate / "ep_experts").is_dir():
        # EP slices directory exists without EP metadata -> incomplete staging.
        return False
    if ep_world_size is not None:
        try:
            _verify_ep_slices_complete(candidate, ep_world_size, ep_rel=ep_rel)
        except (RuntimeError, OSError) as exc:
            logger.warning(
                "[standalone eval] incomplete EP slices in %s: %s",
                candidate,
                exc,
            )
            return False
    return True


def _check_recovery_directory_ownership(
    root: Path,
    *,
    directory_lease: Any | None = None,
    require_lease: bool = False,
) -> str | None:
    """Return a skip reason if the caller does not own ``root`` for recovery."""
    if directory_lease is not None:
        try:
            lease_dir = getattr(directory_lease, "directory", None)
            if lease_dir is None or Path(lease_dir).resolve() != root.resolve():
                logger.warning(
                    "[standalone eval] skipping best-checkpoint recovery in %s: "
                    "checkpoint directory lease targets a different directory (%s)",
                    root,
                    lease_dir,
                )
                return "lease_directory_mismatch"
            directory_lease.verify()
        except Exception as exc:  # noqa: BLE001 - fail safe without deleting files
            logger.warning(
                "[standalone eval] skipping best-checkpoint recovery in %s: "
                "checkpoint directory lease verification failed (%s)",
                root,
                exc,
            )
            return "lease_verification_failed"
        return None
    owner_marker = root / _CHECKPOINT_OWNER_MARKER
    if os.path.lexists(owner_marker):
        logger.warning(
            "[standalone eval] skipping best-checkpoint recovery in %s: "
            "exclusive ownership marker %s is held by another run",
            root,
            owner_marker,
        )
        return "foreign_owner_marker"
    if require_lease:
        logger.warning(
            "[standalone eval] skipping best-checkpoint recovery in %s: "
            "exclusive checkpoint directory lease is required but not held",
            root,
        )
        return "lease_required"
    return None


def _remove_leftover_path(path: Path) -> None:
    if path.is_symlink():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def recover_best_checkpoint_directory(
    checkpoint_dir: str | os.PathLike[str] | None,
    *,
    directory_lease: Any | None = None,
    require_lease: bool = False,
) -> dict[str, Any]:
    """Recover crash leftovers from previous ``best/`` swaps and clean staging dirs.

    Follows a conservative published-``best/``-first policy: complete
    ``.best.tmp.*`` / ``.best.prev.*`` candidates are promoted only when
    ``best/`` is missing or invalid; when ``best/`` is already valid, complete
    ``.best.tmp.*`` leftovers are deleted as stale because ``best/`` does not
    carry per-file integrity checksums.
    """
    report: dict[str, Any] = {
        "restored_from": None,
        "cleaned_tmp": [],
        "cleaned_prev": [],
        "skipped": False,
        "skip_reason": None,
    }
    if not checkpoint_dir:
        return report
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return report

    skip_reason = _check_recovery_directory_ownership(
        root, directory_lease=directory_lease, require_lease=require_lease
    )
    if skip_reason is not None:
        report["skipped"] = True
        report["skip_reason"] = skip_reason
        return report

    best_dir = root / BEST_CHECKPOINT_DIRNAME
    tmp_prefix = f".{BEST_CHECKPOINT_DIRNAME}.tmp."
    prev_prefix = f".{BEST_CHECKPOINT_DIRNAME}.prev."

    tmp_entries = [p for p in sorted(root.glob(f"{tmp_prefix}*")) if not p.is_symlink()]
    prev_dirs = [
        p
        for p in sorted(root.glob(f"{prev_prefix}*"))
        if p.is_dir() and not p.is_symlink()
    ]
    if not tmp_entries and not prev_dirs:
        return report

    valid_tmp: list[Path] = []
    for candidate in tmp_entries:
        if _safe_is_complete_best_checkpoint(candidate):
            valid_tmp.append(candidate)
        else:
            _remove_leftover_path(candidate)
            report["cleaned_tmp"].append(str(candidate))
            logger.warning(
                "[standalone eval] removed incomplete best staging directory: %s",
                candidate,
            )

    if best_dir.is_symlink():
        logger.warning(
            "[standalone eval] refusing to replace symlinked best target: %s",
            best_dir,
        )
        return report

    best_valid = best_dir.is_dir() and _safe_is_complete_best_checkpoint(best_dir)
    if not best_valid:
        valid_prev = [p for p in prev_dirs if _safe_is_complete_best_checkpoint(p)]
        candidates: list[tuple[Path, str]] = [
            *((p, "tmp") for p in valid_tmp),
            *((p, "prev") for p in valid_prev),
        ]
        if candidates:
            candidates.sort(
                key=lambda item: (
                    _safe_checkpoint_step(item[0]),
                    1 if item[1] == "tmp" else 0,
                    _safe_checkpoint_mtime(item[0]),
                ),
                reverse=True,
            )
            chosen, chosen_kind = candidates[0]
            if best_dir.exists() and not best_dir.is_symlink():
                _remove_leftover_path(best_dir)
            os.replace(chosen, best_dir)
            _fsync_dir(root)
            report["restored_from"] = str(chosen)
            logger.warning(
                "[standalone eval] promoted best checkpoint from %s %s -> %s",
                "complete staging" if chosen_kind == "tmp" else "crash backup",
                chosen,
                best_dir,
            )
            if chosen_kind == "tmp":
                valid_tmp = [p for p in valid_tmp if p != chosen]
            else:
                prev_dirs = [p for p in prev_dirs if p != chosen]

    for leftover in valid_tmp:
        if leftover.exists():
            _remove_leftover_path(leftover)
            report["cleaned_tmp"].append(str(leftover))
            logger.warning(
                "[standalone eval] cleaned stale best staging directory: %s",
                leftover,
            )

    for leftover in prev_dirs:
        if leftover.exists():
            _remove_leftover_path(leftover)
            report["cleaned_prev"].append(str(leftover))
            logger.warning(
                "[standalone eval] cleaned stale best backup directory: %s",
                leftover,
            )
    return report


def load_best_checkpoint_eval_state(
    best_dir: str | os.PathLike[str] | None,
) -> dict[str, Any] | None:
    """Read validated eval tracker state from ``<checkpoint_dir>/best/metadata.json``."""
    if not best_dir:
        return None
    path = Path(best_dir)
    if not _safe_is_complete_best_checkpoint(path):
        return None
    try:
        meta = get_drafter_checkpoint_metadata(path)
    except (DrafterCheckpointMetadataError, ValueError, OSError) as exc:
        logger.warning(
            "[standalone eval] unable to read best checkpoint metadata from %s: %s",
            path,
            exc,
        )
        return None
    if not meta:
        return None
    metric_name = meta.get("best_metric_name")
    mode = meta.get("best_metric_mode")
    best_value = meta.get("best_metric_value")
    best_step = meta.get("step")
    if metric_name is None or mode is None or best_value is None or best_step is None:
        return None
    raw_state: dict[str, Any] = {
        "metric_name": metric_name,
        "mode": mode,
        "best_value": best_value,
        "best_step": best_step,
    }
    if meta.get("eval_config_fingerprint") is not None:
        raw_state["config_fingerprint"] = meta["eval_config_fingerprint"]
    try:
        return validate_eval_state(raw_state)
    except ValueError as exc:
        logger.warning(
            "[standalone eval] ignoring invalid best checkpoint metadata at %s: %s",
            path,
            exc,
        )
        return None


def restore_best_tracker_on_resume(
    tracker: BestCheckpointTracker,
    *,
    sidecar_state: Mapping[str, Any] | None,
    best_ckpt_dir: str | os.PathLike[str] | None,
    save_best_checkpoint: bool,
    rank: int = 0,
    sidecar_max_step: int | None = None,
    max_disk_best_step: int | None = None,
) -> dict[str, Any]:
    """Restore ``tracker`` on resume using an explicit artifact-first policy.

    When ``save_best_checkpoint=True``, a valid matching ``best/metadata.json``
    on disk is the authoritative baseline (even if the resume sidecar recorded
    a better value not backed by ``best/``); if ``best/`` is missing or invalid,
    the tracker is cleared so the next validation recreates ``best/``.

    When ``save_best_checkpoint=False``, the resume sidecar state is restored
    directly and logged with ``best_artifact_present=False``.

    Rollback and consistency bounds are intentionally separate:

    - ``sidecar_max_step`` caps ``sidecar_state["best_step"]`` (rejecting
      same-checkpoint internal inconsistency where ``best_step > sidecar_max_step``,
      including when ``sidecar_max_step == 0``).
    - ``max_disk_best_step`` optionally caps ``best/metadata.json`` ``step``.
      It defaults to ``None`` so rolling back to an earlier ``draft_step_*``
      checkpoint preserves a structurally complete, metric- and
      fingerprint-compatible historical ``best/`` from a later step instead of
      wiping the tracker and allowing a worse evaluation to overwrite ``best/``.
    """
    sidecar_probe = BestCheckpointTracker(
        tracker.metric_name,
        tracker.mode,
        config_fingerprint=tracker.config_fingerprint,
    )
    sidecar_loaded = sidecar_probe.load_resume_state(
        sidecar_state, source="resume sidecar"
    )
    if (
        sidecar_loaded
        and sidecar_max_step is not None
        and sidecar_probe.best_step is not None
        and sidecar_probe.best_step > sidecar_max_step
    ):
        logger.warning(
            "[standalone rank=%s] ignoring resume sidecar best_step=%s > "
            "current_step=%s",
            rank,
            sidecar_probe.best_step,
            sidecar_max_step,
        )
        sidecar_probe.best_value = None
        sidecar_probe.best_step = None
        sidecar_loaded = False

    if not save_best_checkpoint:
        if sidecar_loaded:
            tracker.best_value = sidecar_probe.best_value
            tracker.best_step = sidecar_probe.best_step
            logger.info(
                "[standalone rank=%s] restored best eval state from resume sidecar "
                "%s=%.4f@step_%s best_artifact_present=False "
                "(save_best_checkpoint=False)",
                rank,
                tracker.metric_name,
                tracker.best_value,
                tracker.best_step,
            )
            return {"source": "sidecar", "best_artifact_present": False}
        tracker.best_value = None
        tracker.best_step = None
        return {"source": None, "best_artifact_present": False}

    disk_state = load_best_checkpoint_eval_state(best_ckpt_dir)
    tracker.best_value = None
    tracker.best_step = None
    disk_loaded = tracker.load_resume_state(disk_state, source="best/metadata.json")
    if (
        disk_loaded
        and max_disk_best_step is not None
        and tracker.best_step is not None
        and tracker.best_step > max_disk_best_step
    ):
        logger.warning(
            "[standalone rank=%s] ignoring disk best artifact %s with "
            "best_step=%s > max_disk_best_step=%s; resetting tracker",
            rank,
            best_ckpt_dir,
            tracker.best_step,
            max_disk_best_step,
        )
        tracker.best_value = None
        tracker.best_step = None
        return {"source": None, "best_artifact_present": False}
    if disk_loaded:
        assert tracker.best_value is not None and tracker.best_step is not None
        historical_rollback = (
            sidecar_max_step is not None and tracker.best_step > sidecar_max_step
        )
        if sidecar_loaded:
            assert (
                sidecar_probe.best_value is not None
                and sidecar_probe.best_step is not None
            )
            sidecar_differs = (
                sidecar_probe.best_step != tracker.best_step
                or not math.isclose(
                    sidecar_probe.best_value,
                    tracker.best_value,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            )
            if sidecar_differs and tracker.is_better(sidecar_probe.best_value):
                logger.warning(
                    "[standalone rank=%s] resume sidecar claimed better "
                    "%s=%.4f@step_%s not backed by disk best artifact %s "
                    "(%.4f@step_%s); anchoring tracker to disk best "
                    "(best_artifact_present=True)",
                    rank,
                    tracker.metric_name,
                    sidecar_probe.best_value,
                    sidecar_probe.best_step,
                    best_ckpt_dir,
                    tracker.best_value,
                    tracker.best_step,
                )
            elif historical_rollback:
                logger.info(
                    "[standalone rank=%s] preserving historical disk best artifact %s: "
                    "%s=%.4f@step_%s (> resumed current_step=%s, sidecar had "
                    "%.4f@step_%s, best_artifact_present=True)",
                    rank,
                    best_ckpt_dir,
                    tracker.metric_name,
                    tracker.best_value,
                    tracker.best_step,
                    sidecar_max_step,
                    sidecar_probe.best_value,
                    sidecar_probe.best_step,
                )
            elif sidecar_differs:
                logger.info(
                    "[standalone rank=%s] anchored best eval state to disk "
                    "artifact %s: %s=%.4f@step_%s (sidecar had %.4f@step_%s, "
                    "best_artifact_present=True)",
                    rank,
                    best_ckpt_dir,
                    tracker.metric_name,
                    tracker.best_value,
                    tracker.best_step,
                    sidecar_probe.best_value,
                    sidecar_probe.best_step,
                )
            else:
                logger.info(
                    "[standalone rank=%s] restored best eval state "
                    "%s=%.4f@step_%s (best_artifact_present=True)",
                    rank,
                    tracker.metric_name,
                    tracker.best_value,
                    tracker.best_step,
                )
        elif historical_rollback:
            logger.info(
                "[standalone rank=%s] preserving historical disk best artifact %s: "
                "%s=%.4f@step_%s (> resumed current_step=%s, "
                "best_artifact_present=True)",
                rank,
                best_ckpt_dir,
                tracker.metric_name,
                tracker.best_value,
                tracker.best_step,
                sidecar_max_step,
            )
        else:
            logger.info(
                "[standalone rank=%s] anchored best eval state from %s: "
                "%s=%.4f@step_%s (best_artifact_present=True)",
                rank,
                best_ckpt_dir,
                tracker.metric_name,
                tracker.best_value,
                tracker.best_step,
            )
        return {"source": "disk_best", "best_artifact_present": True}

    if sidecar_loaded:
        logger.warning(
            "[standalone rank=%s] resume sidecar recorded best %s=%.4f@step_%s "
            "but no valid matching best checkpoint artifact exists at %s "
            "(best_artifact_present=False); resetting best tracker so the next "
            "validation recreates best/",
            rank,
            tracker.metric_name,
            sidecar_probe.best_value,
            sidecar_probe.best_step,
            best_ckpt_dir,
        )
    return {"source": None, "best_artifact_present": False}


def _verify_ep_slices_complete(
    staging_dir: Path, expected_world_size: int, *, ep_rel: str = "ep_experts"
) -> None:
    root_resolved = staging_dir.resolve()
    ep_dir = staging_dir / ep_rel
    if not ep_dir.is_dir():
        raise RuntimeError(
            f"EP best checkpoint staging directory is missing {ep_rel}/: {staging_dir}"
        )
    ep_dir_resolved = ep_dir.resolve()
    try:
        ep_dir_resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeError(
            f"EP best checkpoint directory escapes candidate root: {ep_dir}"
        ) from exc
    if ep_dir_resolved == root_resolved:
        raise RuntimeError(
            f"EP best checkpoint directory must be a subdirectory of {staging_dir}: {ep_dir}"
        )
    missing: list[int] = []
    for rank in range(expected_world_size):
        slice_path = ep_dir / f"rank_{rank}.pt"
        if os.path.lexists(slice_path):
            try:
                slice_path.resolve().relative_to(ep_dir_resolved)
            except ValueError as exc:
                raise RuntimeError(
                    f"EP best checkpoint slice escapes candidate directory: {slice_path}"
                ) from exc
        if not slice_path.is_file() or slice_path.stat().st_size <= 0:
            missing.append(rank)
    if missing:
        raise RuntimeError(
            f"EP best checkpoint is missing expert slice(s) for rank(s) {missing} "
            f"under {ep_dir}; all EP ranks must share access to checkpoint_dir"
        )


def save_best_standalone_checkpoint_across_ranks(
    trainer: Any,
    step: int,
    *,
    device: torch.device,
    tracker: BestCheckpointTracker,
    val_metrics: Mapping[str, float],
    rewrite_runtime_config: Callable[[Any, str], None] | None = None,
    wait_previous: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Collectively export and publish ``<checkpoint_dir>/best`` across ranks.

    Requires exactly one checkpoint writer across all participating ranks. When
    DSV4 DSpark expert parallelism is active, every EP rank dumps its local
    ``ep_experts/rank_<r>.pt`` into the shared staging directory and all ranks
    synchronize success before the writer publishes ``best/``.
    """
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1

    checkpoint_dir = getattr(trainer, "checkpoint_dir", None)
    has_dir = bool(checkpoint_dir)
    if distributed:
        dir_count = torch.tensor([int(has_dir)], dtype=torch.int32, device=device)
        dist.all_reduce(dir_count, op=dist.ReduceOp.SUM)
        total_with_dir = int(dir_count.item())
        if total_with_dir == 0:
            return {"saved": False, "reason": "missing_checkpoint_dir"}
        if total_with_dir != world_size:
            raise RuntimeError(
                "checkpoint_dir presence disagrees across ranks during best save"
            )
    elif not has_dir:
        return {"saved": False, "reason": "missing_checkpoint_dir"}

    assert checkpoint_dir is not None
    best_dir = Path(checkpoint_dir) / BEST_CHECKPOINT_DIRNAME

    # Validate writer uniqueness and EP agreement collectively before touching disk.
    is_leader = bool(
        callable(getattr(trainer, "_is_checkpoint_leader", None))
        and trainer._is_checkpoint_leader()
    )
    ep_active = bool(
        callable(getattr(trainer, "_is_ep_active", None)) and trainer._is_ep_active()
    )
    if distributed:
        pre = torch.tensor(
            [int(is_leader), rank + 1 if is_leader else 0, int(ep_active)],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(pre, op=dist.ReduceOp.SUM)
        writers, writer_rank_plus_one, ep_count = (int(x) for x in pre.cpu().tolist())
    else:
        writers = int(is_leader)
        writer_rank_plus_one = 1 if is_leader else 0
        ep_count = int(ep_active)

    if writers != 1:
        raise RuntimeError(
            "Best standalone checkpoint requires exactly one checkpoint writer across "
            f"ranks, got {writers}"
        )
    if ep_count not in (0, world_size):
        raise RuntimeError(
            f"EP active state disagrees across ranks during best save ({ep_count}/{world_size})"
        )
    writer_rank = writer_rank_plus_one - 1

    wait_error: BaseException | None = None
    try:
        if wait_previous is not None:
            wait_previous(trainer)
        pending = getattr(trainer, "_pending_full_checkpoint_future", None)
        if pending is not None and is_leader:
            try:
                timeout = getattr(trainer, "_standalone_checkpoint_timeout", None)
                pending.result(timeout=timeout)
            finally:
                if pending.done():
                    trainer._pending_full_checkpoint_future = None
    except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
        wait_error = exc
    if not all_ranks_true(wait_error is None, device):
        raise RuntimeError(
            f"Previous checkpoint finalization failed before best save at step={step}"
        ) from wait_error

    # Create shared staging directory on the unique writer and broadcast its path.
    staging_dir: Path | None = None
    stage_error: BaseException | None = None
    if is_leader:
        try:
            lease = getattr(trainer, "_standalone_checkpoint_directory_lease", None)
            if lease is not None:
                lease.verify()
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
            staging_name = f".{BEST_CHECKPOINT_DIRNAME}.tmp.{uuid.uuid4().hex}"
            staging_dir = Path(checkpoint_dir) / staging_name
            staging_dir.mkdir(parents=True, exist_ok=False)
        except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
            stage_error = exc
    if not all_ranks_true(stage_error is None, device):
        if is_leader and staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError(
            f"Best standalone checkpoint staging directory creation failed at step={step}"
        ) from stage_error

    if distributed:
        shared_stage: list[Any] = [str(staging_dir) if is_leader else None]
        dist.broadcast_object_list(shared_stage, src=writer_rank)
        assert shared_stage[0] is not None
        staging_dir = Path(str(shared_stage[0]))
    assert staging_dir is not None

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    model = getattr(trainer, "model", None)
    first_param = next(model.parameters(), None) if model is not None else None
    device_type = getattr(device, "type", None) or torch.device(device).type
    was_on_device = first_param is not None and first_param.device.type == device_type
    has_mesh = getattr(trainer, "training_device_mesh", None) is not None
    need_fsdp_reload = (
        (isinstance(model, FSDP) or has_mesh)
        and not was_on_device
        and model is not None
    )
    if need_fsdp_reload:
        from verl.utils.fsdp_utils import load_fsdp_model_to_gpu

        load_fsdp_model_to_gpu(model)

    local_error: BaseException | None = None
    state_dict: dict[str, torch.Tensor] = {}
    saved_by_leader = False
    try:
        if ep_active:
            ep_error: BaseException | None = None
            try:
                dump_or_fail = getattr(trainer, "_dump_ep_expert_slices_or_fail", None)
                dump_local = getattr(trainer, "_dump_local_expert_slices", None)
                if callable(dump_or_fail):
                    dump_or_fail(str(staging_dir))
                elif callable(dump_local):
                    slice_path = dump_local(str(staging_dir))
                    if not slice_path or not os.path.isfile(slice_path):
                        raise RuntimeError(
                            "EP expert slice dump produced no file; refusing to "
                            "publish an incomplete best checkpoint"
                        )
                else:
                    raise TypeError(
                        "EP is active but trainer does not expose EP expert slice export"
                    )
            except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
                ep_error = exc
            if not all_ranks_true(ep_error is None, device):
                raise RuntimeError(
                    f"Best standalone checkpoint EP expert slice dump failed at step={step}"
                ) from ep_error

        export_model, _ = trainer._get_pretrained_export_model()
        state_dict = trainer._get_pretrained_export_state_dict()
        if is_leader:
            if not state_dict:
                raise RuntimeError(
                    "Best checkpoint export returned an empty state dict"
                )
            if not hasattr(export_model, "save_pretrained"):
                raise TypeError(
                    "Drafter export model does not support save_pretrained: "
                    f"{type(export_model)}"
                )
            if ep_active:
                _verify_ep_slices_complete(staging_dir, world_size)
            save_kwargs = (
                trainer._infer_pretrained_save_kwargs()
                if callable(getattr(trainer, "_infer_pretrained_save_kwargs", None))
                else {"safe_serialization": False}
            )
            export_model.save_pretrained(
                str(staging_dir), state_dict=state_dict, **save_kwargs
            )
            copy_aux = getattr(trainer, "_copy_drafter_auxiliary_files", None)
            if callable(copy_aux):
                copy_aux(str(staging_dir))
            if rewrite_runtime_config is not None:
                rewrite_runtime_config(trainer, str(staging_dir))
            best_metric_value = (
                float(tracker.best_value) if tracker.best_value is not None else None
            )
            metadata_payload: dict[str, Any] = {
                "step": int(step),
                "format": "pretrained_drafter_checkpoint",
                "serialization": "pytorch",
                "complete": True,
                "best_metric_name": tracker.metric_name,
                "best_metric_mode": tracker.mode,
                "best_metric_value": best_metric_value,
                "val_metrics": {
                    str(k): float(v)
                    for k, v in val_metrics.items()
                    if math.isfinite(float(v))
                },
            }
            if tracker.config_fingerprint is not None:
                metadata_payload["eval_config_fingerprint"] = tracker.config_fingerprint
            if ep_active:
                metadata_payload["ep_experts"] = {
                    "path": "ep_experts",
                    "world_size": int(world_size),
                }
            atomic_write_json(staging_dir / "metadata.json", metadata_payload)
            if not is_pretrained_drafter_checkpoint(staging_dir):
                raise RuntimeError(
                    f"Staged best checkpoint failed completeness validation: {staging_dir}"
                )
            if ep_active and (staging_dir / "ep_experts").is_dir():
                _fsync_dir(staging_dir / "ep_experts")
            _atomic_replace_directory(staging_dir, best_dir)
            if not is_pretrained_drafter_checkpoint(best_dir):
                raise RuntimeError(
                    f"Published best checkpoint failed completeness validation: {best_dir}"
                )
            saved_by_leader = True
    except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
        local_error = exc
    finally:
        state_dict.clear()
        if need_fsdp_reload:
            from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu

            offload_fsdp_model_to_cpu(model)

    if distributed:
        post = torch.tensor(
            [int(local_error is not None), int(saved_by_leader)],
            dtype=torch.int32,
            device=device,
        )
        dist.all_reduce(post, op=dist.ReduceOp.SUM)
        failures, saved_writers = (int(x) for x in post.cpu().tolist())
    else:
        failures = int(local_error is not None)
        saved_writers = int(saved_by_leader)

    # Only clean up shared staging_dir on the writer AFTER all ranks finish using it.
    if is_leader and staging_dir.exists():
        shutil.rmtree(staging_dir, ignore_errors=True)

    release_checkpoint_host_memory(
        str(best_dir) if saved_by_leader else None,
        drop_file_cache=saved_by_leader,
    )

    if failures > 0:
        detail = f": {local_error}" if local_error is not None else ""
        raise RuntimeError(
            f"Best standalone checkpoint save failed at step={step}{detail}"
        ) from local_error
    if saved_writers != 1:
        raise RuntimeError(
            "Best standalone checkpoint expected exactly 1 writer to publish, "
            f"got {saved_writers}"
        )
    return {
        "saved": bool(saved_writers == 1),
        "path": str(best_dir),
        "step": int(step),
        "metric_name": tracker.metric_name,
        "metric_value": tracker.best_value,
    }


def sync_best_tracker_across_ranks(
    tracker: BestCheckpointTracker, *, rank: int, world_size: int
) -> None:
    """Broadcast rank-0 best tracker state so all ranks agree after resume."""
    if not dist.is_initialized() or world_size <= 1:
        return
    synced: list[Any] = [tracker.to_resume_state() if rank == 0 else None]
    dist.broadcast_object_list(synced, src=0)
    if synced[0] is None:
        if rank != 0:
            tracker.best_value = None
            tracker.best_step = None
        return
    if rank != 0:
        tracker.load_resume_state(synced[0])


def restore_best_tracker_on_resume_across_ranks(
    tracker: BestCheckpointTracker,
    *,
    sidecar_state: Mapping[str, Any] | None,
    best_ckpt_dir: str | os.PathLike[str] | None,
    save_best_checkpoint: bool,
    rank: int,
    world_size: int,
    device: torch.device,
    should_restore: bool = True,
    sidecar_max_step: int | None = None,
    max_disk_best_step: int | None = None,
) -> dict[str, Any]:
    """Restore ``tracker`` on rank 0 with collective entry/error sync before broadcast."""
    distributed = dist.is_initialized() and world_size > 1
    if not all_ranks_agree(bool(should_restore), device):
        raise RuntimeError(
            "Ranks disagreed on whether to restore best checkpoint tracker on resume "
            f"(rank={rank}, should_restore={bool(should_restore)})"
        )
    if not should_restore:
        return {"source": None, "best_artifact_present": False, "skipped": True}

    restore_error: BaseException | None = None
    result: dict[str, Any] | None = None
    if rank == 0:
        try:
            restored = restore_best_tracker_on_resume(
                tracker,
                sidecar_state=sidecar_state,
                best_ckpt_dir=best_ckpt_dir,
                save_best_checkpoint=save_best_checkpoint,
                rank=rank,
                sidecar_max_step=sidecar_max_step,
                max_disk_best_step=max_disk_best_step,
            )
            result = {**restored, "skipped": False}
        except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
            restore_error = exc
    if not all_ranks_true(restore_error is None, device):
        raise RuntimeError(
            "Best checkpoint tracker resume restoration failed on rank 0"
        ) from restore_error
    sync_best_tracker_across_ranks(tracker, rank=rank, world_size=world_size)
    if distributed:
        synced_result: list[Any] = [result if rank == 0 else None]
        dist.broadcast_object_list(synced_result, src=0)
        result = synced_result[0]
    assert result is not None
    return result


def run_standalone_eval_step(
    trainer: Any,
    val_loader: Iterable[Any],
    eval_cfg: StandaloneEvalConfig,
    tracker: BestCheckpointTracker,
    *,
    step: int,
    device: torch.device,
    rank: int,
    world_size: int,
    log_metrics_fn: Callable[[dict[str, float], int], None],
    before_best_save: Callable[[], None],
    rewrite_runtime_config: Callable[[Any, str], None],
    wait_previous: Callable[[Any], None],
) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
    """Evaluate once, log finite metrics, and publish ``best/`` on improvement."""
    vc = eval_cfg.val_feature_store
    raw_min_step = vc.get("min_sample_step")
    raw_max_step = vc.get("max_sample_step")
    val_metrics = evaluate_standalone_drafter(
        trainer,
        val_loader,
        step=step,
        device=device,
        rank=rank,
        world_size=world_size,
        max_batches=eval_cfg.max_batches,
        eval_seed=eval_cfg.seed,
        min_sample_step=None if raw_min_step is None else int(raw_min_step),
        max_sample_step=None if raw_max_step is None else int(raw_max_step),
    )
    if not val_metrics:
        return None, None
    is_best = tracker.update(val_metrics, step)
    if dist.is_initialized() and world_size > 1:
        decision: list[Any] = [
            (is_best, tracker.best_value, tracker.best_step) if rank == 0 else None
        ]
        dist.broadcast_object_list(decision, src=0)
        assert decision[0] is not None
        is_best, tracker.best_value, tracker.best_step = decision[0]
    if rank == 0:
        logger.info(
            "[standalone drafter eval] %s",
            format_standalone_eval_log(step, val_metrics, tracker, is_best=is_best),
        )
    finite_metrics = {
        k: float(v) for k, v in val_metrics.items() if math.isfinite(float(v))
    }
    if finite_metrics:
        log_metrics_fn(finite_metrics, step)
    best_save: dict[str, Any] | None = None
    if is_best and eval_cfg.save_best_checkpoint:
        before_best_save()
        best_save = save_best_standalone_checkpoint_across_ranks(
            trainer,
            step,
            device=device,
            tracker=tracker,
            val_metrics=val_metrics,
            rewrite_runtime_config=rewrite_runtime_config,
            wait_previous=wait_previous,
        )
        if rank == 0 and best_save.get("saved"):
            best_val = (
                float(tracker.best_value) if tracker.best_value is not None else 0.0
            )
            logger.info(
                "[standalone rank=%s] best checkpoint saved step=%s %s=%.4f path=%s",
                rank,
                step,
                tracker.metric_name,
                best_val,
                best_save.get("path"),
            )
    return val_metrics, best_save
