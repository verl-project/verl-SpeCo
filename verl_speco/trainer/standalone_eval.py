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
import logging
import math
import os
import random
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from verl_speco.config import config_int
from verl_speco.trainer.checkpoint import (
    atomic_write_json,
    release_checkpoint_host_memory,
)
from verl_speco.trainer.draft_dataset import (
    DraftFeatureDataLoader,
    DraftFeatureDataLoaderConfig,
)
from verl_speco.trainer.feature_store import build_feature_store_from_config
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
    "topk",
    "quality_tokens",
    "accept_sum",
    "scored_blocks",
    "sim_accept_sum",
    "sim_blocks",
    "batches",
    "nonfinite",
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


def parse_standalone_eval_config(training_cfg: Any) -> StandaloneEvalConfig | None:
    """Parse validation config; return ``None`` when ``eval_interval_steps == 0``."""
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
    train_type = (
        str(_plain_dict(training_cfg.get("feature_store")).get("type") or "torch_shard")
        .strip()
        .lower()
    )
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


class BestCheckpointTracker:
    """Tracks the best finite validation metric across steps and resumes."""

    def __init__(self, metric_name: str = "val/loss", mode: str = "min"):
        if not isinstance(metric_name, str) or not metric_name.strip():
            raise ValueError(
                f"best_metric_name must be a non-empty string, got {metric_name!r}"
            )
        normalized = str(mode).strip().lower()
        if normalized not in _ALLOWED_METRIC_MODES:
            raise ValueError(f"best_metric_mode must be 'min' or 'max', got {mode!r}")
        self.metric_name = metric_name.strip()
        self.mode = normalized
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
        return {
            "metric_name": self.metric_name,
            "mode": self.mode,
            "best_value": float(self.best_value),
            "best_step": int(self.best_step),
        }

    def load_resume_state(self, state: Mapping[str, Any] | None) -> bool:
        if state is None:
            return False
        validated = validate_eval_state(state)
        if (
            validated["metric_name"] != self.metric_name
            or validated["mode"] != self.mode
        ):
            logger.warning(
                "[standalone eval] ignoring resumed best state (%s, %s); target is (%s, %s)",
                validated["metric_name"],
                validated["mode"],
                self.metric_name,
                self.mode,
            )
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
    if (
        mod is not None
        and callable(avail)
        and avail()
        and callable(getattr(mod, "get_rng_state", None))
        and callable(getattr(mod, "set_rng_state", None))
    ):
        return mod
    return None


def _call_device_rng(fn: Callable[..., Any], *args: Any, device: torch.device) -> Any:
    try:
        return fn(*args, device)
    except TypeError:
        return fn(*args)


@contextlib.contextmanager
def isolated_eval_context(
    model: Any, device: torch.device, *, eval_seed: int | None = None
):
    """Run eval under ``no_grad`` while strictly isolating model mode and RNG state."""
    import numpy as np

    py_state, np_state, cpu_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    dev_mod = _device_rng_module(device)
    dev_state = (
        _call_device_rng(dev_mod.get_rng_state, device=device)
        if dev_mod is not None
        else None
    )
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
        if dev_mod is not None and dev_state is not None:
            _call_device_rng(dev_mod.set_rng_state, dev_state, device=device)
        torch.set_rng_state(cpu_state)
        np.random.set_state(np_state)
        random.setstate(py_state)


def build_validation_store_and_loader(
    eval_cfg: StandaloneEvalConfig,
    training_cfg: Any,
    *,
    rank: int,
    world_size: int,
) -> tuple[Any, DraftFeatureDataLoader]:
    """Open the fixed read-only validation store and build a deterministic loader."""
    store = build_feature_store_from_config(eval_cfg.val_feature_store, read_only=True)
    vc = eval_cfg.val_feature_store
    batch_size = (
        eval_cfg.batch_size_per_gpu
        if eval_cfg.batch_size_per_gpu is not None
        else int(training_cfg.get("batch_size_per_gpu", 4))
    )
    loader_cfg = DraftFeatureDataLoaderConfig(
        batch_size=batch_size,
        rank=rank,
        world_size=world_size,
        shuffle=False,
        seed=eval_cfg.seed,
        repeat=False,
        min_sample_step=(
            None if vc.get("min_sample_step") is None else int(vc["min_sample_step"])
        ),
        max_sample_step=(
            None if vc.get("max_sample_step") is None else int(vc["max_sample_step"])
        ),
        group_by_length=False,
        on_error=str(vc.get("on_error", "skip") or "skip"),
        max_consecutive_errors=config_int(vc, "max_consecutive_errors", 20),
        min_supervised_tokens=int(vc.get("min_supervised_tokens", 1) or 0),
        strict_token_alignment=str(vc.get("strict_token_alignment", "warn") or "warn"),
    )
    return store, DraftFeatureDataLoader(store, loader_cfg)


def _scalar_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if torch.is_tensor(value):
        return float(value.detach().float().item())
    return float(value)


def _all_ranks_true_eval(value: bool, device: torch.device) -> bool:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return bool(value)
    flag = torch.tensor(1 if value else 0, dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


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
) -> dict[str, float]:
    """Run one deterministic validation pass and all-reduce weighted metrics across ranks."""
    started = time.perf_counter()
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    store = getattr(eval_loader, "store", None)
    has_samples = (
        len(list(store.iter_keys(shuffle=False, seed=0))) >= max(1, int(world_size))
        if store is not None and hasattr(store, "iter_keys")
        else True
    )
    if not _all_ranks_true_eval(has_samples, device):
        if rank == 0:
            logger.warning(
                "[standalone eval] validation store has fewer samples than world_size=%s at step=%s; skipping",
                world_size,
                step,
            )
        return {}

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
        try:
            for raw_item in eval_loader:
                if max_batches > 0 and int(acc["batches"]) >= max_batches:
                    break
                batch = _prepare_eval_batch(trainer, raw_item, step)
                if not _all_ranks_true_eval(batch is not None, device):
                    continue
                assert batch is not None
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
                acc["batches"] += 1.0
                lv = _scalar_float(out.get("total_local_vloss"))
                lp = _scalar_float(out.get("total_local_ploss"))
                ln = _scalar_float(out.get("local_num_tokens"))
                weighted = (
                    _scalar_float(out.get("v_weight"), 1.0) * lv
                    + _scalar_float(out.get("p_weight"), 1.0) * lp
                )
                if not all(math.isfinite(x) for x in (weighted, lv, lp, ln)):
                    acc["nonfinite"] += 1.0
                    continue
                if ln <= 0.0:
                    continue
                acc["loss"] += weighted
                acc["vloss"] += lv
                acc["ploss"] += lp
                acc["tokens"] += ln
                diag = out.get("diagnostics")
                if isinstance(diag, Mapping):
                    for dst, src in _DIAG_ACCUM:
                        acc[dst] += _scalar_float(diag.get(src))
                    acc["topk"] += _scalar_float(
                        diag.get("topk_correct_count", diag.get("top5_correct_count"))
                    )
        except RuntimeError as exc:
            if "produced no usable samples" in str(exc) and acc["batches"] == 0.0:
                if rank == 0:
                    logger.warning(
                        "[standalone eval] validation store produced no usable samples at step=%s; skipping",
                        step,
                    )
                return {}
            raise

    stats = torch.tensor(
        [acc[k] for k in _STAT_KEYS], dtype=torch.float32, device=device
    )
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    g = dict(zip(_STAT_KEYS, (float(x) for x in stats.cpu().tolist()), strict=True))

    elapsed = max(time.perf_counter() - started, 0.0)
    if distributed:
        t = torch.tensor([elapsed], dtype=torch.float32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        elapsed = float(t.item())

    if g["tokens"] <= 0.0 and g["nonfinite"] <= 0.0:
        if rank == 0:
            logger.warning(
                "[standalone eval] step=%s produced 0 valid tokens across %d batches; skipping",
                step,
                int(g["batches"]),
            )
        return {}

    metrics: dict[str, float] = {
        "val/tokens": g["tokens"],
        "val/batches": g["batches"],
        "val/elapsed_sec": elapsed,
    }
    if g["nonfinite"] > 0.0:
        metrics["val/loss"] = float("nan")
        metrics["val/nonfinite_batches"] = g["nonfinite"]
    else:
        metrics["val/loss"] = g["loss"] / g["tokens"]
        metrics["val/vloss"] = g["vloss"] / g["tokens"]
        metrics["val/ploss"] = g["ploss"] / g["tokens"]
    if g["quality_tokens"] > 0.0:
        metrics["val/top1_acc"] = g["top1"] / g["quality_tokens"]
        metrics["val/top5_acc"] = g["top5"] / g["quality_tokens"]
        metrics["val/topk_acc"] = g["topk"] / g["quality_tokens"]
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
        ("val/topk_acc", "topk"),
        ("val/accuracy", "acc"),
        ("val/mean_accept_length", "mean_accept_len"),
        ("val/tokens", "tokens"),
        ("val/elapsed_sec", "elapsed"),
    ):
        if key not in metrics:
            continue
        val = float(metrics[key])
        if key == "val/tokens":
            fields.append(f"{label}={int(val)}")
        elif key == "val/elapsed_sec":
            fields.append(f"{label}={val:.3f}s")
        else:
            fields.append(f"{label}={val:.4f}")
    if tracker.best_value is not None and tracker.best_step is not None:
        fields.append(
            f"best_{tracker.metric_name}={tracker.best_value:.4f}@step_{tracker.best_step}"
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
    """Atomically publish ``staging_dir`` at ``target_dir``, preserving prior dir on failure."""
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
        raise
    _fsync_dir(target_dir.parent)
    shutil.rmtree(backup_dir, ignore_errors=True)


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
    """Collectively export and atomically publish ``<checkpoint_dir>/best``."""
    checkpoint_dir = getattr(trainer, "checkpoint_dir", None)
    if not checkpoint_dir:
        return {"saved": False, "reason": "missing_checkpoint_dir"}

    best_dir = Path(checkpoint_dir) / BEST_CHECKPOINT_DIRNAME
    wait_error: BaseException | None = None
    try:
        if wait_previous is not None:
            wait_previous(trainer)
        pending = getattr(trainer, "_pending_full_checkpoint_future", None)
        if (
            pending is not None
            and callable(getattr(trainer, "_is_checkpoint_leader", None))
            and trainer._is_checkpoint_leader()
        ):
            try:
                timeout = getattr(trainer, "_standalone_checkpoint_timeout", None)
                pending.result(timeout=timeout)
            finally:
                if pending.done():
                    trainer._pending_full_checkpoint_future = None
    except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
        wait_error = exc
    if not _all_ranks_true_eval(wait_error is None, device):
        raise RuntimeError(
            f"Previous checkpoint finalization failed before best save at step={step}"
        ) from wait_error

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    model = getattr(trainer, "model", None)
    first_param = next(model.parameters(), None) if model is not None else None
    device_type = getattr(device, "type", None) or torch.device(device).type
    was_on_device = first_param is not None and first_param.device.type == device_type
    has_mesh = getattr(trainer, "training_device_mesh", None) is not None
    need_fsdp_reload = (
        (isinstance(model, FSDP) or has_mesh) and not was_on_device and model is not None
    )
    if need_fsdp_reload:
        from verl.utils.fsdp_utils import load_fsdp_model_to_gpu

        load_fsdp_model_to_gpu(model)

    local_error: BaseException | None = None
    staging_dir: Path | None = None
    state_dict: dict[str, torch.Tensor] = {}
    saved_by_leader = False
    try:
        export_model, _ = trainer._get_pretrained_export_model()
        state_dict = trainer._get_pretrained_export_state_dict()
        if bool(trainer._is_checkpoint_leader()):
            if not state_dict:
                raise RuntimeError(
                    "Best checkpoint export returned an empty state dict"
                )
            if not hasattr(export_model, "save_pretrained"):
                raise TypeError(
                    "Drafter export model does not support save_pretrained: "
                    f"{type(export_model)}"
                )
            lease = getattr(trainer, "_standalone_checkpoint_directory_lease", None)
            if lease is not None:
                lease.verify()
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
            staging_name = f".{BEST_CHECKPOINT_DIRNAME}.tmp.{uuid.uuid4().hex}"
            staging_dir = Path(checkpoint_dir) / staging_name
            staging_dir.mkdir(parents=True, exist_ok=False)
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
            atomic_write_json(
                staging_dir / "metadata.json",
                {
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
                },
            )
            _atomic_replace_directory(staging_dir, best_dir)
            staging_dir = None
            saved_by_leader = True
    except Exception as exc:  # noqa: BLE001 - synchronize failure across ranks
        local_error = exc
    finally:
        state_dict.clear()
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        if need_fsdp_reload:
            from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu

            offload_fsdp_model_to_cpu(model)
        release_checkpoint_host_memory(
            str(best_dir) if saved_by_leader else None,
            drop_file_cache=saved_by_leader,
        )

    if not _all_ranks_true_eval(local_error is None, device):
        raise RuntimeError(
            f"Best standalone checkpoint save failed at step={step}"
        ) from local_error
    return {
        "saved": True,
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
    if synced[0] is not None:
        tracker.load_resume_state(synced[0])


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
    """Evaluate once, log finite metrics, and atomically save ``best/`` on improvement."""
    val_metrics = evaluate_standalone_drafter(
        trainer,
        val_loader,
        step=step,
        device=device,
        rank=rank,
        world_size=world_size,
        max_batches=eval_cfg.max_batches,
        eval_seed=eval_cfg.seed,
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
