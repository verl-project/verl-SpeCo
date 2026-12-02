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
"""Standalone torchrun training loop for SPECO draft models."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from copy import deepcopy
from dataclasses import fields
from datetime import timedelta
from functools import partial
from typing import Any, cast

import torch
import torch.distributed as dist
from omegaconf import OmegaConf, open_dict
from torch.distributed.device_mesh import DeviceMesh
from verl.utils.device import get_device_name, get_torch_device

from verl_speco.backends.factory import build_trainer_backend
from verl_speco.config import config_int, prefetch_depth
from verl_speco.standalone_layer_ids import normalize_standalone_layer_ids
from verl_speco.standalone_ray_runtime import put_queue
from verl_speco.trainer.base_trainer import (
    DrafterBaseTrainer,
    resolve_drafter_strategy,
)
from verl_speco.trainer.draft_dataset import (
    DraftFeatureDataLoader,
    DraftFeatureDataLoaderConfig,
)
from verl_speco.trainer.feature_store import (
    build_feature_store_from_config,
)
from verl_speco.trainer.reference_batch_prefetch import ReferenceBatchPrefetchIterator
from verl_speco.trainer.reference_sample_source import ReferenceFeatureDataLoader
from verl_speco.trainer.standalone_batch_finalize import AsyncBatchFinalizer
from verl_speco.trainer.standalone_data import (
    StandaloneLocalBatch,
    validate_standalone_training_source,
)
from verl_speco.trainer.standalone_prefetch import StandalonePrefetchIterator
from verl_speco.trainer.standalone_resume import (
    build_input_fingerprint,
    load_standalone_resume,
    parse_bool_setting,
    save_standalone_resume,
    validate_standalone_loader_config,
)
from verl_speco.trainer.standalone_retry import retry_io
from verl_speco.trainer.standalone_tracking import (
    _build_standalone_tracking,
    _finish_standalone_tracking,
    _log_standalone_tracking_metrics,
    _select_standalone_tracking_metrics,
)

logger = logging.getLogger(__name__)

_TQ_GET_MAX_SYNC_INTERVAL_STEPS = 50
_TQ_CLEAR_MAX_ATTEMPTS = 3
_TQ_CLEAR_RETRY_BACKOFF_SECONDS = 0.5

_FILE_LOADER_CONFIG_FIELDS = frozenset(
    field.name for field in fields(DraftFeatureDataLoaderConfig) if field.init
)
_FILE_STORE_ONLY_CONFIG_KEYS = frozenset(
    {
        "strict_schema",
        "max_seq_len",
        "window_mode",
        "tokenizer_path",
        "train_on",
        "trust_remote_code",
    }
)


def _should_log_batch_progress(attempted_batches: int) -> bool:
    return attempted_batches <= 3 or attempted_batches % 100 == 0


def _is_out_of_memory_error(error: BaseException) -> bool:
    message = str(error).lower()
    if "out of memory" in message or "oom" in message:
        return True
    return error.__class__.__name__ in {"OutOfMemoryError", "CudaOutOfMemoryError"}


def run_standalone_draft_training(config) -> dict[str, Any]:
    """Run independent draft training from a feature store."""
    return asyncio.run(_run_standalone_draft_training_async(config))


async def _run_standalone_draft_training_async(
    config,
    *,
    scheduled_commands: Any | None = None,
    training_events: Any | None = None,
) -> dict[str, Any]:
    rank, local_rank, world_size = _init_distributed()
    standalone_trackers: list[Any] = []
    logger.info(
        "[standalone rank=%s] distributed runtime initialized local_rank=%s world_size=%s",
        rank,
        local_rank,
        world_size,
    )
    draft_config = config.actor_rollout_ref
    drafter_cfg = draft_config.rollout.drafter
    training_cfg = drafter_cfg.training
    feature_store_cfg = training_cfg.feature_store
    feature_store_type = (
        str(feature_store_cfg.get("type", "torch_shard") or "torch_shard")
        .strip()
        .lower()
    )
    training_mode = (
        str(training_cfg.get("mode", "offline") or "offline").strip().lower()
    )
    validate_standalone_training_source(
        training_cfg, scheduled_commands=scheduled_commands
    )
    if feature_store_type not in {"tq", "ray_reference"} and not feature_store_cfg.get(
        "path"
    ):
        raise ValueError(
            "actor_rollout_ref.rollout.drafter.training.feature_store.path is required"
        )
    if feature_store_type in {"tq", "ray_reference"} and training_mode != "offline":
        raise ValueError(
            f"feature_store.type={feature_store_type} requires standalone training.mode=offline"
        )
    _disable_standalone_sequence_parallel(draft_config)
    _apply_standalone_fsdp_shard_default(draft_config)

    _configure_device(local_rank)
    backend = _build_backend(draft_config)
    setattr(backend, "enable_standalone_training_metrics", True)
    training_device_mesh = _build_training_device_mesh(draft_config, world_size)
    trainer = DrafterBaseTrainer(
        config=draft_config,
        world_size=world_size,
        # Standalone ranks form one training replica. Keep rollout_dp_rank at
        # zero on every rank so all ranks participate in optimizer DCP while
        # _is_checkpoint_leader still selects SP rank zero for metadata/model IO.
        rollout_dp_rank=0,
        training_device_mesh=training_device_mesh,
        training_process_group=(
            None
            if training_device_mesh is not None
            else dist.group.WORLD
            if dist.is_initialized() and world_size > 1
            else None
        ),
        data_parallel_process_group=None,
        backend=backend,
    )
    # Fail in the main thread before the first batch when a resumed checkpoint
    # declares another layer-ID convention. The export path repeats this check
    # while rewriting the runtime config, but only on the writer thread.
    _assert_standalone_layer_migration(trainer, getattr(backend, "model_type", None))
    max_steps = int(training_cfg.get("max_steps", training_cfg.get("step", 1000)) or 0)
    save_interval = int(training_cfg.get("save_interval_steps", 0) or 0)
    successful_steps = 0
    initial_optimizer_step = 0
    optimizer_step = 0
    attempted_batches = 0
    last_save_result: dict[str, Any] | None = None
    last_saved_step = 0
    consumed_sequence_nos: set[int] = set()
    standalone_producer_shuffle = _standalone_producer_shuffle(config)
    trainer.combine_standalone_metrics = feature_store_type == "ray_reference"
    store = None
    tq_prefetch: StandalonePrefetchIterator | ReferenceBatchPrefetchIterator | None = (
        None
    )
    tq_prefetch_group = None
    batch_finalizer = None
    current_stage = "activate_training_model"
    try:
        # Scheduled Ray training delegates tracking to its Driver, which also
        # receives Producer windows. Subprocess/file training logs locally.
        if training_events is None:
            standalone_trackers = _build_standalone_tracking(config, rank=rank)
        stage_started = time.perf_counter()
        logger.info(
            "[standalone rank=%s] activating drafter model algorithm=%s",
            rank,
            drafter_cfg.speculative_algorithm,
        )
        activated = await trainer.activate_training_model()
        if not activated:
            err = getattr(trainer, "last_activation_error", None)
            logger.error(
                "[standalone rank=%s] activate_training_model returned False: "
                "last_activation_error=%r",
                rank,
                err,
            )
            raise RuntimeError(
                f"Failed to activate standalone drafter trainer on rank={rank}: "
                f"last_activation_error={err}"
            )
        logger.info(
            "[standalone rank=%s] drafter model activated elapsed=%.3fs",
            rank,
            time.perf_counter() - stage_started,
        )
        initial_optimizer_step = int(trainer.optimizer_steps_total)
        optimizer_step = initial_optimizer_step
        last_saved_step = optimizer_step
        resume_input_path = _standalone_resume_input_path(
            config, feature_store_type, feature_store_cfg
        )
        resume_input_fingerprint = _resolve_input_fingerprint(
            resume_input_path, rank=rank
        )
        file_loader_config = (
            _standalone_loader_config(
                training_cfg,
                feature_store_cfg,
                world_size=world_size,
                feature_store_type=feature_store_type,
            )
            if feature_store_type not in {"tq", "ray_reference"}
            else None
        )
        resume_enabled = _standalone_resume_enabled(training_cfg)
        file_data_progress = None
        if resume_enabled and resume_input_path is not None:
            consumed_sequence_nos, resume_metadata = load_standalone_resume(
                drafter_cfg.get("model_path"),
                input_path=resume_input_path,
                current_fingerprint=resume_input_fingerprint,
            )
            if initial_optimizer_step > 0 and resume_metadata is None:
                if feature_store_type in {"tq", "ray_reference"}:
                    raise ValueError(
                        "Standalone TQ checkpoint restored optimizer state but has no "
                        "standalone_resume.json; exact data resume is unavailable"
                    )
                logger.warning(
                    "[standalone rank=%s] checkpoint restored optimizer state but has "
                    "no standalone_resume.json; file-store data cursor restarts at "
                    "batch 0 (functional, not exact resume)",
                    rank,
                )
            if feature_store_type not in {"tq", "ray_reference"} and resume_metadata:
                file_data_progress = resume_metadata.get("data_progress")
                if file_data_progress is None:
                    logger.warning(
                        "[standalone rank=%s] checkpoint sidecar has no data_progress; "
                        "file-store data cursor restarts at batch 0 (functional, not "
                        "exact resume)",
                        rank,
                    )
                elif file_loader_config is not None:
                    saved_loader = resume_metadata.get("data_loader")
                    validate_standalone_loader_config(saved_loader, file_loader_config)
                    if saved_loader is None:
                        logger.warning(
                            "[standalone rank=%s] checkpoint has no data_loader "
                            "fingerprint; resume settings cannot be validated",
                            rank,
                        )
                    read_errors_exact = file_data_progress.get("read_errors_exact")
                    if read_errors_exact is False:
                        raise ValueError(
                            "Standalone file-store resume cursor is not exact: the "
                            "checkpoint was saved after unreadable samples changed the "
                            "batch composition. Fix the feature store or start a fresh "
                            "run."
                        )
                    if read_errors_exact is None:
                        logger.warning(
                            "[standalone rank=%s] checkpoint has no read-error marker; "
                            "the saved batch cursor cannot be verified",
                            rank,
                        )
            logger.info(
                "[standalone rank=%s] resume progress optimizer_step=%s consumed=%s "
                "data_progress=%s",
                rank,
                initial_optimizer_step,
                len(consumed_sequence_nos),
                file_data_progress,
            )
        elif resume_input_path is not None:
            logger.info(
                "[standalone rank=%s] resume_trainer_state_from_checkpoint=false; "
                "ignoring the standalone resume sidecar under %s and starting fresh",
                rank,
                drafter_cfg.get("model_path"),
            )
        current_stage = "open_feature_store"
        stage_started = time.perf_counter()
        logger.info(
            "[standalone rank=%s] opening feature store type=%s path=%s",
            rank,
            feature_store_type,
            feature_store_cfg.get("path"),
        )
        store = build_feature_store_from_config(
            feature_store_cfg,
            read_only=True,
            transfer_queue_cfg=training_cfg.get("transfer_queue"),
            hidden_states_store_cfg=(
                training_cfg.get("target_feature_replay") or {}
            ).get("hidden_states_store"),
            reference_lifetime=(
                "persistent"
                if config.speco.draft_training.get("data_source", "online")
                == "saved_hidden"
                else "temporary"
            ),
        )
        if feature_store_type in {"tq", "ray_reference"}:
            current_stage = "connect_feature_store"
            _connect_tq_store_across_ranks(
                store,
                rank=rank,
                device=trainer.runtime_device,
            )
        logger.info(
            "[standalone rank=%s] feature store opened elapsed=%.3fs",
            rank,
            time.perf_counter() - stage_started,
        )
        current_stage = "create_dataloader"
        loader: Any
        if feature_store_type in {"tq", "ray_reference"}:
            tq_cfg = training_cfg.get("transfer_queue") or {}
            depth = prefetch_depth(tq_cfg)
            if feature_store_type == "ray_reference" and rank == 0:
                batch_finalizer = AsyncBatchFinalizer(capacity=depth + 1)
            hidden_references = (tq_cfg.get("expected_feature") or {}).get(
                "payload_kind"
            ) == "vllm_reference"
            if feature_store_type == "ray_reference" and not hidden_references:
                raise ValueError(
                    "ray_reference requires launcher-provided hidden reference metadata"
                )
            prepare_batch = None
            if hidden_references:
                if not depth or scheduled_commands is None:
                    raise ValueError(
                        "Reference input requires scheduler-controlled Consumer prefetch"
                    )
                if int(training_cfg.get("gradient_accumulation_steps", 1)) != 1:
                    raise ValueError(
                        "Reference input currently requires one optimizer step per scheduled batch"
                    )
                algorithm = str(drafter_cfg.speculative_algorithm).lower()
                packing_cfg = training_cfg.get("packing") or {}
                prepare_batch = partial(
                    store.prepare_batch,
                    max_window=training_cfg.get(
                        f"{algorithm}_max_window",
                        512 if algorithm == "dflash" else None,
                    ),
                    packing=bool(packing_cfg.get("enable", False)),
                    block_size=int(
                        getattr(
                            trainer.model_config,
                            "block_size",
                            training_cfg.get(f"{algorithm}_block_size", 16),
                        )
                    ),
                    max_packed_len=int(packing_cfg.get("max_packed_len", 0) or 0),
                )
            if depth and scheduled_commands is None:
                raise ValueError(
                    "consumer_prefetch_batches requires the scheduled Ray Consumer"
                )
            if depth:
                io_timeout = float(tq_cfg.get("io_timeout_seconds", 30))
                io_attempts = int(tq_cfg.get("io_retry_max_attempts", 3))
                collective_timeout = float(
                    tq_cfg.get("prefetch_collective_timeout_seconds", 180)
                )
                retry_deadline = io_attempts * (io_timeout + 5) + sum(
                    min(0.2 * 2**attempt, 2.0) * 1.1
                    for attempt in range(max(0, io_attempts - 1))
                )
                if (
                    io_timeout <= 0
                    or io_attempts < 1
                    or collective_timeout <= retry_deadline
                ):
                    raise ValueError(
                        "Prefetch collective timeout must exceed the complete data preparation retry deadline"
                    )
            if depth and world_size > 1:
                tq_prefetch_group = dist.new_group(
                    backend="gloo",
                    timeout=timedelta(
                        seconds=float(
                            tq_cfg.get("prefetch_collective_timeout_seconds", 180)
                        )
                    ),
                )
            loader_cls: Any
            if feature_store_type == "ray_reference":
                loader_cls = ReferenceFeatureDataLoader
            else:
                from verl_speco.trainer.tq_sample_source import TQFeatureDataLoader

                loader_cls = TQFeatureDataLoader
            loader = loader_cls(
                store,
                batch_size=int(training_cfg.get("batch_size_per_gpu", 4)),
                rank=rank,
                world_size=world_size,
                poll_interval_seconds=float(
                    tq_cfg.get("poll_interval_seconds", 0.5) or 0.5
                ),
                drop_last=bool(tq_cfg.get("drop_last", True)),
                scheduled_commands=scheduled_commands,
                process_group=tq_prefetch_group,
                io_retry_max_attempts=int(tq_cfg.get("io_retry_max_attempts", 3)),
                io_timeout_seconds=float(tq_cfg.get("io_timeout_seconds", 30)),
                prepare_batch=prepare_batch,
                cleanup_after_load=feature_store_type == "ray_reference",
            )
            if training_events is not None and rank == 0:
                ready_error = None
                try:
                    retry_io(
                        lambda: put_queue(
                            training_events,
                            {
                                "kind": "consumer_ready",
                                "initial_optimizer_step": initial_optimizer_step,
                            },
                        ),
                        name="Consumer ready event",
                        attempts=int(tq_cfg.get("io_retry_max_attempts", 3)),
                    )
                except Exception as exc:  # noqa: BLE001 - communicate event failure to every rank
                    ready_error = exc
            else:
                ready_error = None
            if not _all_ranks_true(ready_error is None, trainer.runtime_device):
                raise RuntimeError(
                    "Failed to notify Scheduler that Consumer is ready"
                ) from ready_error
        else:
            if file_loader_config is None:
                raise RuntimeError("File feature store requires a loader config")
            loader = _build_file_feature_data_loader(
                store,
                file_loader_config,
                rank=rank,
                data_progress=file_data_progress,
            )
        logger.info(
            "[standalone rank=%s] dataloader ready batch_size_per_gpu=%s "
            "shuffle=%s repeat=%s",
            rank,
            int(training_cfg.get("batch_size_per_gpu", 4)),
            bool(feature_store_cfg.get("shuffle", True)),
            bool(feature_store_cfg.get("repeat", True)),
        )
        sample_source = loader
        if feature_store_type in {"tq", "ray_reference"} and depth:
            batch_workers = int(tq_cfg.get("consumer_batch_workers", 2))
            if batch_workers < 0:
                raise ValueError("consumer_batch_workers must be non-negative")
            prefetch_options = {
                "close_timeout": float(
                    tq_cfg.get("prefetch_collective_timeout_seconds", 180)
                )
                + 10,
                "pin_device": trainer.runtime_device,
            }
            if feature_store_type == "ray_reference" and batch_workers:
                assert prepare_batch is not None
                tq_prefetch = ReferenceBatchPrefetchIterator(
                    loader,
                    depth,
                    workers=batch_workers,
                    prepare_options=prepare_batch.keywords,
                    **prefetch_options,
                )
            else:
                tq_prefetch = StandalonePrefetchIterator(
                    loader,
                    depth,
                    pin_memory=hidden_references,
                    prepare_workers=int(tq_cfg.get("consumer_prepare_workers", 4)),
                    **prefetch_options,
                )
            sample_source = tq_prefetch
        sample_iterator = iter(sample_source)
        while max_steps <= 0 or optimizer_step < max_steps:
            current_stage = "load_next_batch"
            load_started = time.perf_counter()
            fetch_timings: dict[str, float] = {}
            loaded_batch = _next_batch_across_ranks(
                sample_iterator,
                rank=rank,
                device=trainer.runtime_device,
                require_prepared=feature_store_type == "ray_reference",
                timings=fetch_timings,
            )
            batch_ready_wait_seconds = time.perf_counter() - load_started
            if loaded_batch is None:
                break
            tq_local_batch = (
                loaded_batch if isinstance(loaded_batch, StandaloneLocalBatch) else None
            )
            samples = (
                tq_local_batch.local_samples
                if tq_local_batch is not None
                else loaded_batch
            )
            processing_started = time.perf_counter()
            batch_prepare_seconds = 0.0
            train_seconds = 0.0
            tq_clear_seconds = 0.0
            tq_get_seconds = (
                float(tq_local_batch.tq_get_seconds)
                if tq_local_batch is not None
                else 0.0
            )
            attempted_batches += 1
            # Computing the slowest-rank TQ fetch time requires a collective.
            # Keep per-step precision while debugging, but avoid paying for a
            # logging-only all-reduce on every normal training step.
            if (
                tq_local_batch is not None
                and tq_local_batch.prepared_batch is None
                and (
                    logger.isEnabledFor(logging.DEBUG)
                    or attempted_batches % _TQ_GET_MAX_SYNC_INTERVAL_STEPS == 0
                )
            ):
                tq_get_seconds = _max_across_ranks_float(
                    tq_get_seconds,
                    trainer.runtime_device,
                )
            log_batch_progress = _should_log_batch_progress(attempted_batches)
            if log_batch_progress:
                logger.info(
                    "[standalone rank=%s] batch=%s loaded samples=%s "
                    "successful_steps=%s",
                    rank,
                    attempted_batches,
                    len(tq_local_batch.local_keys)
                    if tq_local_batch is not None
                    else len(samples),
                    successful_steps,
                )
            current_stage = "prepare_training_batch"
            batch: dict[str, Any] | None
            batch_prepare_started = time.perf_counter()
            if tq_local_batch is not None and tq_local_batch.prepared_batch is not None:
                batch = tq_local_batch.prepared_batch
                # Background work is not part of this main-thread wall time.
                batch_prepare_seconds = 0.0
            else:
                batch = trainer.prepare_training_batch_from_samples(
                    cast(list[Any], samples),
                    step=optimizer_step,
                )
                batch_prepare_seconds = time.perf_counter() - batch_prepare_started
            has_batch = batch is not None
            current_stage = "synchronize_batch_readiness"
            if feature_store_type != "ray_reference" and not _all_ranks_true(
                has_batch, trainer.runtime_device
            ):
                if tq_local_batch is not None:
                    raise RuntimeError(
                        "Standalone Consumer could not prepare a valid batch on every rank; "
                        "the source samples were intentionally retained"
                    )
                if rank == 0:
                    logger.warning(
                        "Skipping standalone drafter batch: at least one rank has no valid batch"
                    )
                continue
            if batch is None:
                continue
            trainer.reset_training_metrics()
            current_stage = "training_step"
            if log_batch_progress:
                logger.info(
                    "[standalone rank=%s] batch=%s starting drafter training step "
                    "optimizer_step=%s",
                    rank,
                    attempted_batches,
                    optimizer_step,
                )
            train_started = time.perf_counter()
            if feature_store_type == "ray_reference":
                ok = await trainer.training_step_from_batch(
                    batch, optimizer_step, raise_on_error=True
                )
            else:
                ok = await trainer.training_step_from_batch(batch, optimizer_step)
            train_seconds = time.perf_counter() - train_started
            step_error = getattr(trainer, "last_standalone_training_error", None)
            if step_error is not None and _is_out_of_memory_error(step_error):
                raise RuntimeError(
                    "Standalone drafter training hit an unrecoverable OOM during "
                    f"batch={attempted_batches} optimizer_step={optimizer_step}. "
                    "Reduce batch_size_per_gpu, feature_store.max_seq_len, "
                    "dspark_num_anchors/block_size or disable DSpark L1 loss."
                ) from step_error
            current_stage = "synchronize_training_step"
            if feature_store_type == "ray_reference" and not ok:
                raise RuntimeError(
                    "Standalone file training did not complete an optimizer step"
                )
            if feature_store_type != "ray_reference" and not _all_ranks_true(
                ok, trainer.runtime_device
            ):
                if tq_local_batch is not None:
                    raise RuntimeError(
                        "Standalone Consumer training_step_from_batch failed on at least one rank; "
                        "the source samples were intentionally retained"
                    )
                continue
            if tq_local_batch is not None:
                current_stage = "finalize_completed_batch"
                tq_clear_started = time.perf_counter()
                _clear_tq_batch_across_ranks(
                    loader,
                    tq_local_batch.global_keys,
                    rank=rank,
                    device=trainer.runtime_device,
                    training_events=training_events,
                    completion_event={
                        "kind": "training_completed",
                        "plan_id": tq_local_batch.plan_id,
                        "keys": list(tq_local_batch.global_keys or []),
                        "successful": True,
                    },
                    finalizer=batch_finalizer,
                    synchronize=feature_store_type != "ray_reference",
                    cleanup_after_load=tq_local_batch.cleanup_after_load,
                )
                tq_clear_seconds = time.perf_counter() - tq_clear_started
                if rank == 0:
                    consumed_sequence_nos.update(
                        tq_local_batch.global_sequence_nos or []
                    )
            successful_steps += 1
            optimizer_step = int(trainer.optimizer_steps_total)
            if optimizer_step <= initial_optimizer_step:
                optimizer_step = initial_optimizer_step + successful_steps
            step_metrics = _standalone_step_metrics(
                trainer,
                successful_steps=successful_steps,
                attempted_batches=attempted_batches,
                step_elapsed_sec=(
                    time.perf_counter() - load_started
                    if tq_local_batch is not None
                    else time.perf_counter() - processing_started
                ),
            )
            step_metrics["perf/batch_prepare_time"] = batch_prepare_seconds
            step_metrics["perf/train_time"] = train_seconds
            step_metrics["perf/batch_finalize_time"] = tq_clear_seconds
            if tq_local_batch is not None:
                step_metrics["perf/batch_ready_wait_time"] = batch_ready_wait_seconds
                step_metrics.update(
                    (f"perf/{key}", value) for key, value in fetch_timings.items()
                )
                step_metrics.update(
                    (f"perf/{key}", value)
                    for key, value in tq_local_batch.delivery_times.items()
                )
                step_metrics["perf/loader_plan_wait_time"] = float(
                    tq_local_batch.command_wait_seconds
                )
                if getattr(tq_local_batch, "prepared_batch", None) is None:
                    step_metrics["perf/loader_tq_get_time"] = tq_get_seconds
                else:
                    step_metrics["perf/loader_batch_prepare_time"] = float(
                        tq_local_batch.batch_prepare_seconds
                    )
            _log_standalone_step_metrics(step_metrics, rank=rank)
            tracking_metrics = _select_standalone_tracking_metrics(step_metrics)
            if training_events is not None and rank == 0:
                event = {
                    "kind": "training_metrics",
                    "step": optimizer_step,
                    "metrics": tracking_metrics,
                }
                if batch_finalizer is not None:
                    _submit_standalone_metrics(
                        batch_finalizer, training_events, event, tq_cfg
                    )
                else:
                    training_events.put(event)
            else:
                _log_standalone_tracking_metrics(
                    standalone_trackers,
                    tracking_metrics,
                    step=optimizer_step,
                )
            if save_interval > 0 and optimizer_step % save_interval == 0:
                if feature_store_type == "ray_reference":
                    _drain_batch_finalizer_across_ranks(
                        batch_finalizer, trainer.runtime_device
                    )
                _sync_standalone_export_error(trainer, trainer.runtime_device)
                current_stage = "save_checkpoint"
                checkpoint_started = time.perf_counter()
                if rank == 0:
                    logger.info(
                        "[standalone rank=%s] checkpoint saving step=%s",
                        rank,
                        optimizer_step,
                    )
                data_progress = (
                    _standalone_data_progress(loader, trainer)
                    if feature_store_type not in {"tq", "ray_reference"}
                    else None
                )
                last_save_result = _save_standalone_checkpoint(
                    trainer,
                    optimizer_step,
                    consumed_sequence_nos=consumed_sequence_nos,
                    input_path=resume_input_path,
                    producer_shuffle=(
                        standalone_producer_shuffle
                        if feature_store_type in {"tq", "ray_reference"}
                        else None
                    ),
                    data_progress=data_progress,
                    loader_config=file_loader_config,
                    input_fingerprint=resume_input_fingerprint,
                )
                if rank == 0:
                    logger.info(
                        "[standalone rank=%s] checkpoint saved step=%s elapsed=%.3fs",
                        rank,
                        optimizer_step,
                        time.perf_counter() - checkpoint_started,
                    )
                if _sync_any_rank_saved_checkpoint(last_save_result.get("saved")):
                    last_saved_step = optimizer_step
                _barrier()
            current_stage = "load_next_batch"
        if feature_store_type == "ray_reference":
            _drain_batch_finalizer_across_ranks(batch_finalizer, trainer.runtime_device)
        # Catch an export failure reported after the last in-loop check, before
        # the final save can succeed and end the run as a silent partial export.
        _sync_standalone_export_error(trainer, trainer.runtime_device)
        final_save = bool(training_cfg.get("save_final_checkpoint", True))
        if final_save and successful_steps > 0 and optimizer_step != last_saved_step:
            current_stage = "save_final_checkpoint"
            checkpoint_started = time.perf_counter()
            if rank == 0:
                logger.info(
                    "[standalone rank=%s] final checkpoint saving step=%s",
                    rank,
                    optimizer_step,
                )
            data_progress = (
                _standalone_data_progress(loader, trainer)
                if feature_store_type not in {"tq", "ray_reference"}
                else None
            )
            last_save_result = _save_standalone_checkpoint(
                trainer,
                optimizer_step,
                wait=True,
                consumed_sequence_nos=consumed_sequence_nos,
                input_path=resume_input_path,
                producer_shuffle=(
                    standalone_producer_shuffle
                    if feature_store_type in {"tq", "ray_reference"}
                    else None
                ),
                data_progress=data_progress,
                loader_config=file_loader_config,
                input_fingerprint=resume_input_fingerprint,
            )
            if rank == 0:
                logger.info(
                    "[standalone rank=%s] final checkpoint saved step=%s elapsed=%.3fs",
                    rank,
                    optimizer_step,
                    time.perf_counter() - checkpoint_started,
                )
            _barrier()
    except Exception as training_error:
        logger.exception(
            "[standalone rank=%s] training failed stage=%s attempted_batches=%s "
            "successful_steps=%s optimizer_step=%s",
            rank,
            current_stage,
            attempted_batches,
            successful_steps,
            optimizer_step,
        )
        if feature_store_type == "ray_reference" and training_events is not None:
            try:
                put_queue(
                    training_events,
                    {
                        "kind": "consumer_failed",
                        "rank": rank,
                        "error": str(training_error),
                    },
                    timeout=30,
                )
            except Exception:
                logger.exception("Failed to notify Driver of Consumer failure")
        raise
    finally:
        original_error = sys.exc_info()[1]
        prefetch_cleanup_error = None
        if batch_finalizer is not None:
            try:
                batch_finalizer.close()
            except Exception as error:  # noqa: BLE001 - still close the remaining resources
                prefetch_cleanup_error = error
                logger.exception("Failed to drain completed file batches")
        _finish_standalone_tracking(standalone_trackers, rank=rank)
        logger.info(
            "[standalone rank=%s] cleanup starting stage=%s attempted_batches=%s "
            "successful_steps=%s",
            rank,
            current_stage,
            attempted_batches,
            successful_steps,
        )
        if tq_prefetch is not None:
            try:
                tq_prefetch.close()
            except Exception as error:  # noqa: BLE001 - still release the remaining resources
                prefetch_cleanup_error = error
                logger.exception("Failed to close TQ prefetch thread")
        if tq_prefetch_group is not None:
            try:
                dist.destroy_process_group(tq_prefetch_group)
            except Exception as error:  # noqa: BLE001 - still close the client and trainer
                if prefetch_cleanup_error is None:
                    prefetch_cleanup_error = error
                logger.exception("Failed to destroy TQ prefetch process group")
        if store is not None:
            store.close()
        logger.info("[standalone rank=%s] cleaning trainer resources", rank)
        await trainer.cleanup_training(clear_data=True)
        failed_file_run = (
            feature_store_type == "ray_reference" and original_error is not None
        )
        final_export_failed = (
            False
            if failed_file_run
            else _sync_standalone_export_error(
                trainer, trainer.runtime_device, raise_on_error=False
            )
        )
        if dist.is_initialized():
            if not failed_file_run:
                logger.info(
                    "[standalone rank=%s] entering final process-group barrier", rank
                )
                dist.barrier()
                logger.info(
                    "[standalone rank=%s] final process-group barrier complete", rank
                )
            dist.destroy_process_group()
        logger.info("[standalone rank=%s] cleanup complete", rank)
        # cleanup_training waits for the pending full-checkpoint writer. Its
        # standalone finalize callback may only report an export failure while
        # that wait is completing, after the last check in the training loop.
        if final_export_failed:
            _raise_standalone_export_error(trainer)
            raise RuntimeError("Standalone checkpoint export failed on another rank")
        if prefetch_cleanup_error is not None and original_error is None:
            raise prefetch_cleanup_error

    return {
        "rank": rank,
        "world_size": world_size,
        "attempted_batches": attempted_batches,
        "successful_steps": successful_steps,
        "initial_optimizer_step": initial_optimizer_step,
        "optimizer_steps_total": optimizer_step,
        "last_save": last_save_result,
    }


def _build_backend(draft_config):
    return build_trainer_backend(draft_config, draft_config.model)


def _save_standalone_checkpoint(
    trainer: DrafterBaseTrainer,
    step: int,
    *,
    wait: bool = False,
    consumed_sequence_nos: set[int] | None = None,
    input_path: str | None = None,
    producer_shuffle: dict[str, Any] | None = None,
    data_progress: dict[str, Any] | None = None,
    loader_config: dict[str, Any] | None = None,
    input_fingerprint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    consumed_snapshot = torch.tensor(
        sorted(consumed_sequence_nos or ()), dtype=torch.int64
    )
    save_checkpoint = getattr(trainer, "save_checkpoint", None)
    if callable(save_checkpoint):
        result = save_checkpoint(int(step), wait=wait, defer_completion=True)
        checkpoint_path = result.get("path")
        is_export_leader = result.get("reason") in {"saved", "scheduled"}
        if result.get("saved") and checkpoint_path and is_export_leader:
            if wait:
                _finalize_standalone_checkpoint_files(
                    trainer,
                    checkpoint_path,
                    consumed_snapshot=consumed_snapshot,
                    step=step,
                    input_path=input_path,
                    producer_shuffle=producer_shuffle,
                    data_progress=data_progress,
                    loader_config=loader_config,
                    input_fingerprint=input_fingerprint,
                )
            else:
                future = getattr(trainer, "_pending_full_checkpoint_future", None)
                if future is not None:
                    future.add_done_callback(
                        lambda completed: _finalize_standalone_checkpoint(
                            trainer,
                            checkpoint_path,
                            completed,
                            consumed_snapshot=consumed_snapshot,
                            step=step,
                            input_path=input_path,
                            producer_shuffle=producer_shuffle,
                            data_progress=data_progress,
                            loader_config=loader_config,
                            input_fingerprint=input_fingerprint,
                        )
                    )
        return result

    # Keep the small PR #13 test double and older trainer adapters usable.
    checkpoint_dir = getattr(trainer, "checkpoint_dir", None)
    if not checkpoint_dir:
        return {"saved": False, "reason": "missing_checkpoint_dir"}
    checkpoint_path = os.path.join(checkpoint_dir, f"draft_step_{int(step)}")
    pending_full_checkpoint = getattr(trainer, "_pending_full_checkpoint_future", None)
    pending_done = getattr(pending_full_checkpoint, "done", None)
    if callable(pending_done) and not pending_done():
        return {
            "saved": False,
            "path": checkpoint_path,
            "reason": "previous_save_running",
        }

    save_async = getattr(trainer, "_save_checkpoint_async", None)
    if not callable(save_async):
        return {
            "saved": False,
            "path": checkpoint_path,
            "reason": "unsupported_trainer",
        }
    future = save_async(int(step))
    if future is not None and wait:
        future.result()
        trainer._pending_full_checkpoint_future = None
        _finalize_standalone_checkpoint_files(
            trainer,
            checkpoint_path,
            consumed_snapshot=consumed_snapshot,
            step=step,
            input_path=input_path,
            producer_shuffle=producer_shuffle,
            data_progress=data_progress,
            loader_config=loader_config,
            input_fingerprint=input_fingerprint,
        )
    elif future is not None:
        future.add_done_callback(
            lambda completed: _finalize_standalone_checkpoint(
                trainer,
                checkpoint_path,
                completed,
                consumed_snapshot=consumed_snapshot,
                step=step,
                input_path=input_path,
                producer_shuffle=producer_shuffle,
                data_progress=data_progress,
                loader_config=loader_config,
                input_fingerprint=input_fingerprint,
            )
        )
    return {
        "saved": future is not None,
        "path": checkpoint_path,
        "reason": (
            "saved"
            if future is not None and wait
            else "scheduled"
            if future is not None
            else "not_checkpoint_leader"
        ),
    }


def _load_tensor_from_safetensors(
    path: str, keys: tuple[str, ...]
) -> tuple[str, torch.Tensor] | None:
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as f:
            available_keys = set(f.keys())
            for key in keys:
                if key in available_keys:
                    return key, f.get_tensor(key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load any of %s from %s: %s", keys, path, exc)
    return None


def _finalize_standalone_checkpoint(
    trainer: DrafterBaseTrainer,
    checkpoint_path: str,
    completed_future,
    *,
    consumed_snapshot: torch.Tensor | None = None,
    step: int | None = None,
    input_path: str | None = None,
    producer_shuffle: dict[str, Any] | None = None,
    data_progress: dict[str, Any] | None = None,
    loader_config: dict[str, Any] | None = None,
    input_fingerprint: dict[str, Any] | None = None,
) -> None:
    try:
        completed_future.result()
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "[standalone] checkpoint writer failed step=%s path=%s",
            step,
            checkpoint_path,
        )
        try:
            _set_standalone_checkpoint_complete(checkpoint_path, complete=False)
        except Exception:  # noqa: BLE001
            logger.exception(
                "[standalone] failed to invalidate checkpoint step=%s path=%s",
                step,
                checkpoint_path,
            )
        if getattr(trainer, "_standalone_export_error", None) is None:
            setattr(trainer, "_standalone_export_error", exc)
        return

    # This callback runs on the checkpoint writer thread, where concurrent.futures
    # only logs a raise. Record it so the training loop can fail from the main
    # thread instead of finishing with an unmigrated runtime config.
    try:
        _finalize_standalone_checkpoint_files(
            trainer,
            checkpoint_path,
            consumed_snapshot=consumed_snapshot,
            step=step,
            input_path=input_path,
            producer_shuffle=producer_shuffle,
            data_progress=data_progress,
            loader_config=loader_config,
            input_fingerprint=input_fingerprint,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "[standalone] checkpoint export failed step=%s path=%s",
            step,
            checkpoint_path,
        )
        if getattr(trainer, "_standalone_export_error", None) is None:
            setattr(trainer, "_standalone_export_error", exc)


def _finalize_standalone_checkpoint_files(
    trainer: DrafterBaseTrainer,
    checkpoint_path: str,
    *,
    consumed_snapshot: torch.Tensor | None,
    step: int | None,
    input_path: str | None,
    producer_shuffle: dict[str, Any] | None = None,
    data_progress: dict[str, Any] | None = None,
    loader_config: dict[str, Any] | None = None,
    input_fingerprint: dict[str, Any] | None = None,
) -> None:
    """Commit standalone-only files before publishing a managed checkpoint.

    ``complete=true`` is only written after every sidecar is durable. A crash
    or export failure in between leaves ``complete=false`` so the checkpoint is
    never resumed with a partial cursor.
    """

    _set_standalone_checkpoint_complete(checkpoint_path, complete=False)
    _rewrite_standalone_block_runtime_config(trainer, checkpoint_path)
    _save_resume_sidecar(
        checkpoint_path,
        consumed_snapshot,
        step=step,
        input_path=input_path,
        producer_shuffle=producer_shuffle,
        data_progress=data_progress,
        loader_config=loader_config,
        input_fingerprint=input_fingerprint,
    )
    _set_standalone_checkpoint_complete(checkpoint_path, complete=True)


def _set_standalone_checkpoint_complete(
    checkpoint_path: str, *, complete: bool
) -> None:
    """Atomically publish or invalidate an existing managed checkpoint."""

    metadata_path = os.path.join(checkpoint_path, "metadata.json")
    if not os.path.exists(metadata_path):
        return
    try:
        with open(metadata_path, encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot update standalone checkpoint metadata {metadata_path}: {exc}"
        ) from exc
    if not isinstance(metadata, dict):
        raise TypeError(
            f"Cannot update standalone checkpoint metadata {metadata_path}: "
            "expected object"
        )
    metadata["complete"] = bool(complete)
    DrafterBaseTrainer._atomic_json_dump(metadata, metadata_path)


def _save_resume_sidecar(
    checkpoint_path: str,
    consumed_snapshot: torch.Tensor | None,
    *,
    step: int | None,
    input_path: str | None,
    producer_shuffle: dict[str, Any] | None = None,
    data_progress: dict[str, Any] | None = None,
    loader_config: dict[str, Any] | None = None,
    input_fingerprint: dict[str, Any] | None = None,
) -> None:
    if consumed_snapshot is None or step is None or input_path is None:
        return
    save_standalone_resume(
        checkpoint_path,
        consumed_snapshot,
        optimizer_step=step,
        input_path=input_path,
        producer_shuffle=producer_shuffle,
        data_progress=data_progress,
        loader_config=loader_config,
        input_fingerprint=input_fingerprint,
    )


def _standalone_input_path(config: Any) -> str | None:
    data_cfg = getattr(config, "data", None)
    train_files = getattr(data_cfg, "train_files", None)
    if train_files is None and isinstance(data_cfg, dict):
        train_files = data_cfg.get("train_files")
    if isinstance(train_files, str):
        return train_files
    if train_files is not None and len(train_files) == 1:
        return str(train_files[0])
    return None


def _standalone_resume_enabled(training_cfg: Any) -> bool:
    """Match the trainer's resume setting for standalone sidecar state.

    ``base_trainer`` and ``speco_ray_trainer`` use
    ``resume_trainer_state_from_checkpoint`` (falling back to
    ``resume_lr_scheduler_from_checkpoint``) to decide whether optimizer state
    is restored. Standalone data progress must follow the same setting: a
    weights-only initialization must not skip batches from the saved cursor.
    """

    resume_setting = training_cfg.get("resume_trainer_state_from_checkpoint", None)
    if resume_setting is None:
        resume_setting = training_cfg.get("resume_lr_scheduler_from_checkpoint", True)
    if resume_setting is None:
        # Match base_trainer's bool(None) for an explicit null fallback.
        return False
    return parse_bool_setting(resume_setting, default=True)


def _resolve_input_fingerprint(path: str | None, *, rank: int) -> dict[str, Any] | None:
    """Build the resume input fingerprint once and share it across ranks.

    Content fingerprints can touch every JSONL/shard file. Computing them on
    every rank multiplies network-filesystem I/O by the world size, so rank 0
    computes and broadcasts the result. A rank-0 failure is broadcast too so
    every rank fails together instead of waiting on a different collective.
    """

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return build_input_fingerprint(path) if path is not None else None

    # All ranks call the broadcast even when path is None so a per-rank config
    # inconsistency cannot leave one rank waiting in a different collective.
    payload: list[Any] = [None, None]
    if rank == 0 and path is not None:
        try:
            payload[0] = build_input_fingerprint(path)
        except Exception as exc:  # noqa: BLE001 - broadcast to every rank
            payload[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(payload, src=0)
    if payload[1] is not None:
        raise RuntimeError(
            f"Failed to fingerprint standalone resume input {path!r} on rank 0: "
            f"{payload[1]}"
        )
    if payload[0] is None:
        return None
    if not isinstance(payload[0], dict):
        raise RuntimeError("Rank 0 returned an invalid input fingerprint")
    return payload[0]


def _standalone_resume_input_path(
    config: Any, feature_store_type: str, feature_store_cfg: Any
) -> str | None:
    """Input identity used by the standalone resume sidecar.

    TQ/ray-reference producers consume ``data.train_files``; deterministic file
    stores with metadata and a manifest are identified by their directory so
    metadata, manifest and shard sizes are all fingerprinted. Other file stores
    fall back to the manifest file or the store path.
    """
    if feature_store_type in {"tq", "ray_reference"}:
        return _standalone_input_path(config)
    path = feature_store_cfg.get("path")
    if not path:
        return None
    path = str(path)
    metadata = os.path.join(path, "metadata.json")
    manifest = os.path.join(path, "manifest.jsonl")
    if os.path.isfile(metadata) and os.path.isfile(manifest):
        # Return the directory so build_input_fingerprint hashes both the
        # metadata and the manifest (and the shard sizes listed by it), not
        # just the manifest file.
        return path
    return manifest if os.path.isfile(manifest) else path


def _standalone_loader_config(
    training_cfg: Any,
    feature_store_cfg: Any,
    *,
    world_size: int,
    feature_store_type: str,
) -> dict[str, Any]:
    """Effective file-store loader settings that define the resume cursor.

    Every field here changes the filtered key order or the batch boundary, so
    the same dict is persisted beside the cursor and validated on resume.
    ``rank`` is intentionally absent: it is a per-process view of the same
    global order, while ``world_size`` changes the sharding and must match.
    Rank-to-shard placement is assumed stable for an exact resume. Stores that
    rewrite rows (JSONL token replay) also expose length/window and tokenizer
    settings that change sequence lengths and therefore filtering and
    length-based ordering. Only ``tokenizer_path`` is validated today; a
    tokenizer content fingerprint can be added later (for example, reusing the
    launcher's ``_saved_hidden_tokenizer_fingerprint``).
    """

    config: dict[str, Any] = {
        "batch_size": int(training_cfg.get("batch_size_per_gpu", 4)),
        "world_size": int(world_size),
        "shuffle": bool(feature_store_cfg.get("shuffle", True)),
        "repeat": bool(feature_store_cfg.get("repeat", True)),
        "seed": int(training_cfg.get("seed", 0) or 0),
        "min_sample_step": _optional_int(feature_store_cfg.get("min_sample_step")),
        "max_sample_step": _optional_int(feature_store_cfg.get("max_sample_step")),
        "group_by_length": bool(training_cfg.get("group_by_length", False)),
        "group_by_length_megabatch": int(
            training_cfg.get("group_by_length_megabatch", 8) or 8
        ),
        "on_error": str(feature_store_cfg.get("on_error", "skip") or "skip"),
        "max_consecutive_errors": config_int(
            feature_store_cfg, "max_consecutive_errors", 20
        ),
        "min_supervised_tokens": int(
            feature_store_cfg.get("min_supervised_tokens", 1) or 0
        ),
        "strict_token_alignment": str(
            feature_store_cfg.get("strict_token_alignment", "warn") or "warn"
        ),
        "strict_schema": bool(feature_store_cfg.get("strict_schema", True)),
    }
    if feature_store_type in {"jsonl_token_replay", "jsonl"}:
        tokenizer_path = feature_store_cfg.get("tokenizer_path")
        config.update(
            {
                "max_seq_len": int(feature_store_cfg.get("max_seq_len", 512) or 0),
                "window_mode": str(
                    feature_store_cfg.get("window_mode", "loss") or "loss"
                ),
                # Path-only validation: a tokenizer updated in place at the
                # same path is not detected until a content fingerprint is
                # added (reuse _saved_hidden_tokenizer_fingerprint if needed).
                "tokenizer_path": (
                    os.fspath(tokenizer_path) if tokenizer_path else None
                ),
                "train_on": str(
                    feature_store_cfg.get("train_on", "last_assistant")
                    or "last_assistant"
                ),
                "trust_remote_code": bool(
                    feature_store_cfg.get("trust_remote_code", False)
                ),
            }
        )
    return config


def _build_file_feature_data_loader(
    store: Any,
    file_loader_config: dict[str, Any],
    *,
    rank: int,
    data_progress: dict[str, Any] | None,
) -> DraftFeatureDataLoader:
    """Build the file-store loader from the loader fingerprint.

    The fingerprint also carries store-only settings (``strict_schema`` and the
    JSONL decoding keys) so they can be validated on resume. Those keys are not
    part of ``DraftFeatureDataLoaderConfig`` and must not be forwarded.
    """

    unsupported = (
        set(file_loader_config)
        - _FILE_LOADER_CONFIG_FIELDS
        - _FILE_STORE_ONLY_CONFIG_KEYS
    )
    if unsupported:
        raise ValueError(
            f"Unsupported file feature loader config keys: {sorted(unsupported)}"
        )
    kwargs = {
        key: value
        for key, value in file_loader_config.items()
        if key in _FILE_LOADER_CONFIG_FIELDS
    }
    kwargs.update(
        rank=rank,
        start_epoch=int((data_progress or {}).get("epoch", 0) or 0),
        skip_batches=int((data_progress or {}).get("batch_index", 0) or 0),
    )
    return DraftFeatureDataLoader(store, DraftFeatureDataLoaderConfig(**kwargs))


def _standalone_data_progress(
    loader: Any, trainer: DrafterBaseTrainer
) -> dict[str, Any] | None:
    """Cursor plus a cluster-wide "the saved epoch had no read errors" flag.

    The cursor is only exact when every rank rebuilt the epoch from the same
    readable samples. A rank-local read failure changes the post-filter list,
    so persist the all-reduced result and reject the cursor on resume if any
    rank skipped a sample.
    """

    if not hasattr(loader, "progress"):
        return None
    progress = loader.progress()
    read_errors = int(getattr(loader, "epoch_read_errors", lambda: 0)())
    read_errors = _max_across_ranks_int(read_errors, trainer.runtime_device)
    progress["read_errors"] = read_errors
    progress["read_errors_exact"] = read_errors == 0
    return progress


def _standalone_producer_shuffle(config: Any) -> dict[str, Any] | None:
    """Producer shuffle settings to persist beside standalone checkpoints.

    Consumed sequence numbers are permutation positions, so a resumed Producer
    must see the settings that produced them (see ``_assert_resume_shuffle_
    alignment`` in the producer).
    """
    speco_cfg = getattr(config, "speco", None)
    if speco_cfg is None and isinstance(config, dict):
        speco_cfg = config.get("speco")
    producer_cfg = getattr(speco_cfg, "standalone_tq_producer", None)
    if producer_cfg is None and isinstance(speco_cfg, dict):
        producer_cfg = speco_cfg.get("standalone_tq_producer")
    if producer_cfg is None:
        return None
    try:
        return {
            "shuffle": bool(producer_cfg.get("shuffle", False)),
            "shuffle_seed": int(producer_cfg.get("shuffle_seed", 42)),
        }
    except (AttributeError, TypeError, ValueError):
        return None


def _ensure_dict_child(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if isinstance(value, dict):
        return value
    value = {}
    config[key] = value
    return value


def _load_source_drafter_config(trainer: DrafterBaseTrainer) -> dict[str, Any] | None:
    model_path = getattr(
        getattr(getattr(trainer, "config", None), "rollout", None), "drafter", None
    )
    model_path = getattr(model_path, "model_path", None)
    if not model_path:
        return None
    config_path = os.path.join(os.fspath(model_path), "config.json")
    if not os.path.exists(config_path):
        return None
    try:
        with open(config_path, encoding="utf-8") as f:
            loaded = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to load source drafter config %s: %s", config_path, exc)
        return None
    return loaded if isinstance(loaded, dict) else None


def _fill_if_missing(
    dst: dict[str, Any], src: dict[str, Any], keys: tuple[str, ...]
) -> None:
    for key in keys:
        if key in src and key not in dst:
            dst[key] = deepcopy(src[key])


# Extra runtime-facing config a DFlash variant needs on top of the shared DFlash
# aliases, as (config child, keys copied from the training config). Domino writes
# into dflash_config because engines serve it as a DFlash projector sub-mode
# (dflash_config.projector_type="domino"), while DSpark is its own serve method.
_VARIANT_RUNTIME_ALIASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "domino": (
        "dflash_config",
        (
            "block_size",
            "num_anchors",
            "loss_decay_gamma",
            "emb_dim",
            "gru_hidden_dim",
            "pure_draft_prefix_len",
            "num_target_layers",
            "target_num_hidden_layers",
        ),
    ),
    # LiLiCorr is served by vLLM's native lilicorr method; the head geometry
    # travels in dflash_config so the released checkpoint layout matches.
    "lilicorr": (
        "dflash_config",
        (
            "block_size",
            "num_anchors",
            "loss_decay_gamma",
            "mask_token_id",
            "lilicorr_candidate_topk",
            "lilicorr_hidden_size",
            "lilicorr_factor_dim",
            "lilicorr_num_layers",
            "lilicorr_num_heads",
            "lilicorr_mlp_ratio",
            "lilicorr_logit_scale",
            "lilicorr_vector_eps",
            "sample_from_anchor",
            "causal",
        ),
    ),
    # DFlash2 is served as a DFlash checkpoint whose dflash_config carries the
    # selector/conv hyperparameters, matching the released z-lab layout.
    "dflash2": (
        "dflash_config",
        (
            "block_size",
            "num_anchors",
            "loss_decay_gamma",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
            "target_layer_ids",
            "num_context_layers",
            "num_target_layers",
            "target_num_hidden_layers",
            "mask_token_id",
        ),
    ),
    "dspark": (
        "dspark_config",
        (
            "block_size",
            "num_anchors",
            "markov_rank",
            "markov_head_type",
            "confidence_head_alpha",
            "confidence_head_with_markov",
            "ce_loss_alpha",
            "l1_loss_alpha",
            "loss_decay_gamma",
            "target_layer_ids",
            "num_context_layers",
            "num_target_layers",
            "target_num_hidden_layers",
            "mask_token_id",
        ),
    ),
    "dsv4_dspark": (
        "dsv4_dspark_config",
        (
            "block_size",
            "num_anchors",
            "markov_rank",
            "markov_head_type",
            "confidence_head_alpha",
            "confidence_head_with_markov",
            "ce_loss_alpha",
            "l1_loss_alpha",
            "loss_decay_gamma",
            "target_layer_ids",
            "num_context_layers",
            "num_target_layers",
            "target_num_hidden_layers",
            "mask_token_id",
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
        ),
    ),
}

_STANDALONE_TRAINING_LAYER_KEYS = {
    "dflash": "dflash_target_layer_ids",
    "dflash2": "dflash2_target_layer_ids",
    "dspark": "dspark_target_layer_ids",
    "dsv4_dspark": "dsv4_dspark_target_layer_ids",
    "domino": "domino_target_layer_ids",
    "lilicorr": "lilicorr_target_layer_ids",
}


def _standalone_training_layer_ids(
    trainer: DrafterBaseTrainer, backend_type: str
) -> list[int] | None:
    drafter_cfg = getattr(
        getattr(getattr(trainer, "config", None), "rollout", None), "drafter", None
    )
    training_cfg = getattr(drafter_cfg, "training", None)
    key = _STANDALONE_TRAINING_LAYER_KEYS.get(backend_type)
    if training_cfg is None or key is None:
        return None
    value = (
        training_cfg.get(key, None)
        if hasattr(training_cfg, "get")
        else getattr(training_cfg, key, None)
    )
    if value is None:
        return None
    layer_ids = [int(layer_id) for layer_id in value]
    if not layer_ids or any(layer_id < 0 for layer_id in layer_ids):
        raise ValueError(
            f"Invalid standalone {key}={layer_ids}: expected non-negative "
            "decoder-layer IDs"
        )
    return layer_ids


def _source_vllm_aux_layer_ids(
    source_config: dict[str, Any] | None,
) -> list[int] | None:
    if source_config is None:
        return None
    for key in (
        "aux_hidden_state_layer_ids",
        "eagle_aux_hidden_state_layer_ids",
    ):
        value = source_config.get(key)
        if value is not None:
            return [int(layer_id) for layer_id in value]
    return None


def _source_target_layer_ids(
    source_config: dict[str, Any], backend_type: str
) -> list[int] | None:
    """Read the layer IDs a source drafter config declares as decoder indices."""

    candidates = [source_config]
    for child_key in ("dflash_config", f"{backend_type}_config"):
        child = source_config.get(child_key)
        if isinstance(child, dict):
            candidates.append(child)
    for candidate in candidates:
        value = candidate.get("target_layer_ids")
        if value is not None:
            return [int(layer_id) for layer_id in value]
    return None


def _assert_standalone_layer_migration(
    trainer: DrafterBaseTrainer, backend_type: str | None
) -> None:
    """Reject a resumed checkpoint whose layer IDs use another convention.

    The checkpoint export path performs the same comparison while rewriting the
    runtime config, but that runs on the async checkpoint writer thread where a
    raise cannot reach the training loop.  Running the check up front keeps the
    failure in the main thread, before the run spends any GPU time.
    """

    if backend_type is None:
        return
    launcher_layer_ids = _standalone_training_layer_ids(trainer, backend_type)
    if launcher_layer_ids is None:
        return
    source_config = _load_source_drafter_config(trainer)
    if source_config is None:
        return
    _, expected_vllm_ids = normalize_standalone_layer_ids(
        backend_type, launcher_layer_ids, None
    )
    source_vllm_ids = _source_vllm_aux_layer_ids(source_config)
    if source_vllm_ids is not None:
        if source_vllm_ids != list(expected_vllm_ids):
            raise ValueError(
                "Standalone layer-ID migration mismatch: source checkpoint "
                f"vLLM IDs are {source_vllm_ids}, but launcher decoder IDs "
                f"{launcher_layer_ids} imply {list(expected_vllm_ids)}"
            )
        return
    source_target_ids = _source_target_layer_ids(source_config, backend_type)
    if source_target_ids is not None and source_target_ids != launcher_layer_ids:
        raise ValueError(
            "Cannot safely migrate standalone checkpoint target_layer_ids "
            f"{source_target_ids}: source config has no explicit vLLM auxiliary "
            f"IDs and launcher expects {launcher_layer_ids}"
        )


def _raise_standalone_export_error(trainer: DrafterBaseTrainer) -> None:
    """Re-raise a checkpoint export failure captured on the writer thread."""

    error = getattr(trainer, "_standalone_export_error", None)
    if error is not None:
        raise RuntimeError(
            "Standalone checkpoint export failed; the writer thread logged the "
            "underlying traceback"
        ) from error


def _sync_standalone_export_error(
    trainer: DrafterBaseTrainer,
    device: torch.device,
    *,
    raise_on_error: bool = True,
) -> bool:
    """Make a checkpoint export failure visible to every distributed rank."""

    error = getattr(trainer, "_standalone_export_error", None)
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        failed = error is not None
    else:
        failed_tensor = torch.tensor(
            [1 if error is not None else 0], dtype=torch.int32, device=device
        )
        dist.all_reduce(failed_tensor, op=dist.ReduceOp.MAX)
        failed = bool(failed_tensor.item())

    if failed and raise_on_error:
        if error is not None:
            _raise_standalone_export_error(trainer)
        raise RuntimeError("Standalone checkpoint export failed on another rank")
    return failed


_QWEN_TARGET_MODEL_TYPES = frozenset({"qwen2", "qwen3", "qwen2_moe", "qwen3_moe"})


def _resolve_target_model_type(
    trainer: DrafterBaseTrainer,
    runtime_config: dict[str, Any],
    training_config: dict[str, Any],
) -> str:
    """Resolve the target family written into a LiLiCorr runtime config.

    A LiLiCorr checkpoint keeps the target-family ``model_type`` so
    transformers AutoConfig can parse it; vLLM dispatches on the architecture.
    Fail closed instead of hardcoding ``qwen3`` when the target is unknown.
    """
    for source in (runtime_config, training_config):
        value = source.get("target_model_type")
        if value:
            return str(value).strip().lower()

    backend = getattr(trainer, "backend", None)
    getter = getattr(backend, "_get_target_hf_config", None)
    if callable(getter):
        try:
            target_hf_config = getter()
        except Exception:  # noqa: BLE001
            target_hf_config = None
        if target_hf_config is not None:
            for config in (
                target_hf_config,
                getattr(target_hf_config, "text_config", None),
            ):
                model_type = (
                    getattr(config, "model_type", None) if config is not None else None
                )
                if model_type:
                    return str(model_type).strip().lower()

    current = runtime_config.get("model_type")
    if current in _QWEN_TARGET_MODEL_TYPES:
        return str(current).strip().lower()

    raise ValueError(
        "Cannot determine the target model family for LiLiCorr export; "
        "set a Qwen-family target_model_type or keep a Qwen target config."
    )


def _rewrite_standalone_block_runtime_config(
    trainer: DrafterBaseTrainer,
    checkpoint_path: str,
    completed_future=None,
) -> None:
    """Export standalone DFlash/DSpark/Domino checkpoints with runtime-facing config.

    The training wrapper saves an internal SpeCo config.  For standalone
    checkpoints we keep the original drafter ``config.json`` as the runtime
    contract and only merge the alias fields needed by vLLM/SGLang.
    """
    backend_type = getattr(getattr(trainer, "backend", None), "model_type", None)
    if backend_type not in {
        "dflash",
        "dflash2",
        "dspark",
        "dsv4_dspark",
        "domino",
        "lilicorr",
    }:
        return

    if completed_future is not None:
        try:
            completed_future.result()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Skip standalone runtime config rewrite because checkpoint save failed: %s",
                exc,
            )
            return

    config_path = os.path.join(checkpoint_path, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Cannot rewrite standalone runtime config: missing {config_path}"
        )

    try:
        with open(config_path, encoding="utf-8") as f:
            training_config = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot rewrite standalone runtime config {config_path}: {exc}"
        ) from exc
    if not isinstance(training_config, dict):
        raise TypeError(
            f"Cannot rewrite standalone runtime config {config_path}: expected object"
        )

    variant_child_key, variant_alias_keys = _VARIANT_RUNTIME_ALIASES.get(
        backend_type, (None, ())
    )
    source_runtime_config = _load_source_drafter_config(trainer)
    training_dflash_config = training_config.get("dflash_config")
    training_variant_config = (
        training_config.get(variant_child_key) if variant_child_key else None
    )
    training_target_layer_ids = (
        training_config.get("target_layer_ids")
        or (
            training_dflash_config.get("target_layer_ids")
            if isinstance(training_dflash_config, dict)
            else None
        )
        or (
            training_variant_config.get("target_layer_ids")
            if isinstance(training_variant_config, dict)
            else None
        )
    )
    launcher_target_layer_ids = _standalone_training_layer_ids(trainer, backend_type)
    if launcher_target_layer_ids is not None:
        expected_vllm_ids = [layer_id + 1 for layer_id in launcher_target_layer_ids]
        source_vllm_ids = _source_vllm_aux_layer_ids(source_runtime_config)
        saved_layer_ids = (
            [int(layer_id) for layer_id in training_target_layer_ids]
            if training_target_layer_ids is not None
            else None
        )
        if source_vllm_ids is not None:
            if source_vllm_ids != expected_vllm_ids:
                raise ValueError(
                    "Standalone layer-ID migration mismatch: source checkpoint "
                    f"vLLM IDs are {source_vllm_ids}, but launcher decoder IDs "
                    f"{launcher_target_layer_ids} imply {expected_vllm_ids}"
                )
        elif saved_layer_ids not in (None, launcher_target_layer_ids):
            raise ValueError(
                "Cannot safely migrate standalone checkpoint target_layer_ids "
                f"{saved_layer_ids}: source config has no explicit vLLM auxiliary "
                f"IDs and launcher expects {launcher_target_layer_ids}"
            )
        # save_pretrained may have serialized a released speculators config whose
        # target_layer_ids were copied verbatim from output-index aux IDs. The
        # standalone launcher's decoder IDs are authoritative for this run.
        training_target_layer_ids = launcher_target_layer_ids
        training_config["target_layer_ids"] = list(launcher_target_layer_ids)
        if isinstance(training_dflash_config, dict):
            training_dflash_config["target_layer_ids"] = list(launcher_target_layer_ids)
        if isinstance(training_variant_config, dict):
            training_variant_config["target_layer_ids"] = list(
                launcher_target_layer_ids
            )
    training_decoder_layer_ids: list[int] | None = None
    if training_target_layer_ids is not None:
        try:
            training_decoder_layer_ids = [
                int(layer_id) for layer_id in training_target_layer_ids
            ]
        except (TypeError, ValueError):
            logger.warning(
                "Invalid target_layer_ids in standalone exported config: %r",
                training_target_layer_ids,
            )
        else:
            if any(layer_id < 0 for layer_id in training_decoder_layer_ids):
                raise ValueError(
                    "Cannot export standalone DFlash runtime config with "
                    f"target_layer_ids={training_decoder_layer_ids}: each decoder "
                    "layer id must be non-negative."
                )

    training_config_path = os.path.join(checkpoint_path, "speco_training_config.json")
    DrafterBaseTrainer._atomic_json_dump(training_config, training_config_path)

    runtime_config = source_runtime_config
    if runtime_config is None:
        runtime_config = deepcopy(training_config)
        logger.warning(
            "Source drafter config is unavailable; deriving runtime config from SpeCo training config"
        )

    if (
        source_runtime_config is None
        and backend_type == "dspark"
        and runtime_config.get("model_type") == "dspark"
        and runtime_config.get("architectures")
        in (["DSparkDraftModel"], ["Qwen3DSparkModel"])
        and runtime_config.get("speculators_config") is None
    ):
        # save_pretrained records SpeCo's training class name. vLLM uses that
        # name for DeepSeek-V4, so export the identity of this draft backbone.
        runtime_config["model_type"] = "qwen3"
        runtime_config["architectures"] = ["Qwen3DSparkModel"]

    if backend_type == "lilicorr":
        # Match the released checkpoint layout: ``model_type`` stays a target
        # family so transformers AutoConfig can parse it, and vLLM dispatches
        # to the lattice head from the architecture name. Keep the full
        # verifier vocabulary (lilicorr cannot d2t).
        target_model_type = _resolve_target_model_type(
            trainer, runtime_config, training_config
        )
        if target_model_type not in _QWEN_TARGET_MODEL_TYPES:
            raise ValueError(
                "LiLiCorr export requires a Qwen-family target; got "
                f"target_model_type={target_model_type!r}."
            )
        runtime_config["model_type"] = target_model_type
        runtime_config["architectures"] = ["LiLiCorrDraftModel"]
        runtime_config["draft_vocab_size"] = runtime_config.get(
            "vocab_size", runtime_config.get("draft_vocab_size")
        )
    runtime_config["speco_training_model_type"] = backend_type
    common_alias_keys = ("target_layer_ids", "mask_token_id", "num_context_layers")
    _fill_if_missing(runtime_config, training_config, common_alias_keys)

    dflash_config = _ensure_dict_child(runtime_config, "dflash_config")
    _fill_if_missing(dflash_config, training_config, common_alias_keys)

    variant_config = (
        _ensure_dict_child(runtime_config, variant_child_key)
        if variant_child_key
        else {}
    )
    _fill_if_missing(variant_config, training_config, variant_alias_keys)
    if backend_type == "domino":
        variant_config["projector_type"] = str(
            training_config.get("projector_type", "domino") or "domino"
        )

    if training_decoder_layer_ids is not None:
        # Training and runtime configs use zero-based decoder-layer indices.
        # vLLM's EAGLE auxiliary alias addresses layer outputs, so it is the
        # same capture plan shifted by one.
        runtime_target_layer_ids = list(training_decoder_layer_ids)
        runtime_config["eagle_aux_hidden_state_layer_ids"] = [
            layer_id + 1 for layer_id in training_decoder_layer_ids
        ]
        runtime_config["target_layer_ids"] = runtime_target_layer_ids
        dflash_config["target_layer_ids"] = runtime_target_layer_ids
        if variant_child_key:
            variant_config["target_layer_ids"] = runtime_target_layer_ids

    DrafterBaseTrainer._atomic_json_dump(runtime_config, config_path)


def _disable_standalone_sequence_parallel(draft_config) -> None:
    rollout_cfg = draft_config.rollout
    rollout_tp_size = int(rollout_cfg.get("tensor_model_parallel_size", 1) or 1)
    if rollout_tp_size <= 1:
        return
    logger.warning(
        "Standalone draft training disables Ulysses sequence parallelism: "
        "actor_rollout_ref.rollout.tensor_model_parallel_size=%s is treated as 1 for offline drafter training",
        rollout_tp_size,
    )
    with open_dict(rollout_cfg):
        rollout_cfg.tensor_model_parallel_size = 1


def _apply_standalone_fsdp_shard_default(draft_config) -> None:
    """Standalone drafters replicate by default; fsdp_shard_size>1 opts into sharding."""

    training_cfg = draft_config.rollout.drafter.training
    with open_dict(training_cfg):
        if training_cfg.get("fsdp_shard_size", None) is None:
            training_cfg.fsdp_shard_size = 1


def _build_training_device_mesh(draft_config, world_size: int) -> DeviceMesh | None:
    if world_size <= 1 or not dist.is_initialized():
        return None
    strategy = resolve_drafter_strategy(draft_config)
    if strategy != "fsdp2":
        return None
    return DeviceMesh(
        device_type=get_device_name(),
        mesh=torch.arange(world_size, dtype=torch.int64).reshape(1, world_size),
        mesh_dim_names=("dp", "sp"),
    )


def _block_metric_prefix(trainer: DrafterBaseTrainer) -> str | None:
    model_type = str(getattr(getattr(trainer, "backend", None), "model_type", "") or "")
    if model_type in {
        "dflash",
        "dspark",
        "eagle3",
        "dflash2",
        "dsv4_dspark",
        "lilicorr",
    }:
        return model_type
    return None


def _current_learning_rate(trainer: DrafterBaseTrainer) -> float:
    optimizer = getattr(trainer, "optimizer", None)
    param_groups = getattr(optimizer, "param_groups", None)
    if not param_groups:
        return 0.0
    return float(param_groups[0].get("lr", 0.0))


def _position_metric_series(
    metrics: dict[str, float], prefix: str, name: str
) -> list[float]:
    values: list[float] = []
    pos = 0
    while True:
        key = f"{prefix}/{name}/{pos}"
        if key not in metrics:
            break
        values.append(float(metrics[key]))
        pos += 1
    return values


def _weighted_average(values: list[float], counts: list[float]) -> float | None:
    if not values or not counts:
        return None
    total_count = sum(counts[: len(values)])
    if total_count <= 0:
        return None
    return (
        sum(value * count for value, count in zip(values, counts, strict=False))
        / total_count
    )


def _simulated_accept_length(accuracies: list[float]) -> float:
    cumulative = 1.0
    simulated = 0.0
    for accuracy in accuracies:
        cumulative *= max(0.0, min(1.0, float(accuracy)))
        simulated += cumulative
    return simulated


def _standalone_step_metrics(
    trainer: DrafterBaseTrainer,
    *,
    successful_steps: int,
    attempted_batches: int,
    step_elapsed_sec: float,
) -> dict[str, float]:
    raw_metrics = trainer.get_training_metrics()
    metrics: dict[str, float] = {
        key: float(value) for key, value in raw_metrics.items()
    }
    prefix = _block_metric_prefix(trainer)
    if prefix is not None:
        anchor_offset = 1 if prefix in {"dflash", "dflash2", "lilicorr"} else 0
        losses = _position_metric_series(raw_metrics, prefix, "loss_per_position")
        accuracies = _position_metric_series(
            raw_metrics, prefix, "accuracy_per_position"
        )
        counts = _position_metric_series(raw_metrics, prefix, "count_per_position")
        pred_losses = losses[anchor_offset:]
        pred_accuracies = accuracies[anchor_offset:]
        pred_counts = counts[anchor_offset:]

        avg_loss = _weighted_average(pred_losses, pred_counts)
        avg_acc = _weighted_average(pred_accuracies, pred_counts)
        if avg_loss is not None:
            metrics["train/avg_loss"] = avg_loss
        if avg_acc is not None:
            metrics["train/avg_acc"] = avg_acc
        if f"{prefix}/mean_acceptance_length" in raw_metrics:
            metrics["train/mean_accept_length"] = float(
                raw_metrics[f"{prefix}/mean_acceptance_length"]
            )
        if f"{prefix}/simulated_acc_len" in raw_metrics:
            metrics["train/simulated_acc_len"] = float(
                raw_metrics[f"{prefix}/simulated_acc_len"]
            )
        elif pred_accuracies:
            metrics["train/simulated_acc_len"] = _simulated_accept_length(
                pred_accuracies
            )
        if f"{prefix}/top1_acc" in raw_metrics:
            metrics["train/top1_acc"] = float(raw_metrics[f"{prefix}/top1_acc"])
        if f"{prefix}/top5_acc" in raw_metrics:
            metrics["train/top5_acc"] = float(raw_metrics[f"{prefix}/top5_acc"])
        for lilicorr_name in (
            "lilicorr_ce",
            "lilicorr_penalty",
            "lilicorr_eal",
            "lilicorr_top1_eal",
            "lilicorr_oracle_eal",
            "lilicorr_supervised_tokens",
        ):
            raw_key = f"{prefix}/{lilicorr_name}"
            if raw_key in raw_metrics:
                metrics[f"train/{lilicorr_name}"] = float(raw_metrics[raw_key])
        for idx, value in enumerate(pred_losses):
            metrics[f"train/ploss_{idx}"] = float(value)
        for idx, value in enumerate(pred_accuracies):
            metrics[f"train/acc_{idx}"] = float(value)
    metrics["train/step"] = float(successful_steps)
    metrics["train/global_step"] = float(
        getattr(trainer, "training_steps", successful_steps)
    )
    metrics["train/lr"] = _current_learning_rate(trainer)
    metrics["drafter/train_successful_steps"] = float(successful_steps)
    metrics["drafter/train_attempted_batches"] = float(attempted_batches)
    metrics["perf/step_time"] = float(step_elapsed_sec)
    return metrics


def _log_standalone_step_metrics(metrics: dict[str, float], *, rank: int) -> None:
    if rank != 0:
        return
    fields = [f"step={int(metrics.get('train/step', 0.0))}"]
    for key, label in (
        ("train/avg_loss", "avg_loss"),
        ("train/avg_acc", "avg_acc"),
        ("train/top1_acc", "top1"),
        ("train/top5_acc", "top5"),
        ("train/mean_accept_length", "mean_accept_length"),
        ("train/lilicorr_ce", "lilicorr_ce"),
        ("train/lilicorr_penalty", "lilicorr_penalty"),
        ("train/lilicorr_eal", "lilicorr_eal"),
        ("train/lilicorr_top1_eal", "lilicorr_top1_eal"),
        ("train/lilicorr_oracle_eal", "lilicorr_oracle_eal"),
        ("train/lilicorr_supervised_tokens", "lilicorr_sup_tokens"),
        ("train/lr", "lr"),
        ("perf/step_time", "step_time"),
        ("perf/loader_plan_wait_time", "loader_plan_wait_time"),
        ("perf/loader_tq_get_time", "loader_tq_get_time"),
        ("perf/loader_batch_prepare_time", "loader_batch_prepare_time"),
        ("perf/batch_ready_wait_time", "batch_ready_wait_time"),
        *[
            (f"perf/{key}", key)
            for key in (
                "local_batch_wait_time",
                "rank_ready_sync_time",
                "metadata_event_age_time",
                "scheduler_ready_wait_time",
                "command_delivery_time",
                "loader_worker_result_wait_time",
                "loader_ipc_collect_time",
                "loader_pin_queue_time",
                "loader_pin_time",
                "loader_ready_queue_time",
            )
        ],
        ("perf/batch_prepare_time", "batch_prepare_time"),
        ("perf/train_time", "train_time"),
        ("perf/batch_finalize_time", "batch_finalize_time"),
    ):
        if key not in metrics:
            continue
        value = float(metrics[key])
        if key == "train/lr":
            fields.append(f"{label}={value:.3e}")
        elif (
            key.endswith("_time_total")
            or key.startswith("perf/")
            or key == "perf/step_time"
        ):
            fields.append(f"{label}={value:.3f}s")
        else:
            fields.append(f"{label}={value:.4f}")
    logger.info("[standalone drafter metrics] %s", " ".join(fields))


def _init_distributed() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        _configure_device(local_rank)
        device_name = str(get_device_name()).lower()
        if device_name == "npu":
            backend = "hccl"
        elif device_name == "cuda":
            backend = "nccl"
        elif device_name == "cpu":
            backend = "gloo"
        else:
            raise ValueError(
                f"Unsupported standalone drafter device_name={device_name!r}"
            )
        dist.init_process_group(backend=backend)
    return rank, local_rank, world_size


def _configure_device(local_rank: int) -> None:
    device_name = get_device_name()
    device_module = get_torch_device()
    if device_name == "cpu":
        return
    if device_name == "npu":
        # torch_npu exposes set_device on the ``torch_npu.npu`` submodule, not on
        # the top-level module get_torch_device() returns, so bind explicitly.
        import torch_npu

        torch_npu.npu.set_device(int(local_rank))
        return
    set_device = getattr(device_module, "set_device", None)
    if callable(set_device):
        set_device(int(local_rank))


def _optional_int(value: object) -> int | None:
    return None if value is None else int(cast(Any, value))


def _barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def _max_across_ranks_int(value: int, device: torch.device) -> int:
    """Return the cluster-wide maximum for a small integer counter."""

    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return int(value)
    maximum = torch.tensor(int(value), dtype=torch.int32, device=device)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return int(maximum.item())


def _all_ranks_true(value: bool, device: torch.device) -> bool:
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return bool(value)
    ready = torch.tensor(1 if value else 0, dtype=torch.int32, device=device)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    return bool(ready.item())


def _max_across_ranks_float(value: float, device: torch.device) -> float:
    """Return the slowest-rank duration for a distributed standalone stage."""

    maximum = torch.tensor(float(value), dtype=torch.float32, device=device)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    return float(maximum.item())


def _submit_standalone_metrics(finalizer, events, event, config) -> None:
    """Keep every metrics snapshot on the bounded ACK executor, never on GPU."""

    def send() -> None:
        try:
            retry_io(
                lambda: put_queue(
                    events, event, timeout=config.get("io_timeout_seconds", 30)
                ),
                name="Standalone metrics event",
                attempts=int(config.get("io_retry_max_attempts", 3)),
            )
        except Exception:
            try:
                put_queue(
                    events,
                    {
                        "kind": "finalization_failed",
                        "step": event["step"],
                        "phase": "metrics",
                    },
                    timeout=config.get("io_timeout_seconds", 30),
                )
            except Exception:
                logger.exception(
                    "Failed to notify Driver of metrics publication failure"
                )
            raise

    finalizer.submit(send)


def _clear_tq_batch_across_ranks(
    loader: Any,
    global_keys: list[str] | None,
    *,
    rank: int,
    device: torch.device,
    training_events: Any | None = None,
    completion_event: dict[str, Any] | None = None,
    finalizer: AsyncBatchFinalizer | None = None,
    synchronize: bool = True,
    cleanup_after_load: bool = False,
) -> None:
    """Finalize on rank 0; ray_reference uses async ACK without a per-step collective."""

    def complete() -> None:
        retry_io(
            lambda: (
                loader.clear_completed_batch(global_keys, cleanup_after_load=True)
                if cleanup_after_load
                else loader.clear_completed_batch(global_keys)
            ),
            name="Consumer batch cleanup",
            attempts=_TQ_CLEAR_MAX_ATTEMPTS,
            initial_backoff=_TQ_CLEAR_RETRY_BACKOFF_SECONDS,
            jitter=False,
            # Keep the existing clear policy: retry ordinary exceptions,
            # including TQ's RuntimeError wrappers, not only network errors.
            retry_if=lambda error: True,
        )
        if training_events is not None:
            retry_io(
                lambda: put_queue(
                    training_events,
                    completion_event,
                    timeout=getattr(loader, "io_timeout_seconds", 30),
                ),
                name="Training completion event",
                attempts=getattr(loader, "io_retry_max_attempts", 3),
            )

    local_error: BaseException | None = None
    if rank == 0:
        try:
            if finalizer is None:
                complete()
            else:

                def complete_async() -> None:
                    try:
                        complete()
                    except Exception:
                        # Wake the Driver even if training is waiting for a new plan.
                        # The Future retains the original failure for the main thread.
                        if training_events is not None:
                            try:
                                put_queue(
                                    training_events,
                                    {
                                        "kind": "finalization_failed",
                                        "plan_id": (completion_event or {}).get(
                                            "plan_id"
                                        ),
                                    },
                                    timeout=getattr(loader, "io_timeout_seconds", 30),
                                )
                            except Exception:
                                logger.exception(
                                    "Failed to notify Driver of file finalization failure"
                                )
                        raise

                finalizer.submit(complete_async)
        except BaseException as exc:  # noqa: BLE001 - synchronize failures before the next training collective
            local_error = exc
    if not synchronize:
        if local_error is not None:
            raise local_error
        return
    failed = torch.tensor(
        1 if local_error is not None else 0,
        dtype=torch.int32,
        device=device,
    )
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    if bool(failed.item()):
        if local_error is not None:
            raise RuntimeError(
                "rank 0 failed to clear a completed batch"
            ) from local_error
        raise RuntimeError("rank 0 failed to clear a completed batch")


def _drain_batch_finalizer_across_ranks(finalizer, device) -> None:
    error = None
    if finalizer is not None:
        try:
            finalizer.drain()
        except Exception as exc:  # noqa: BLE001 - every rank must stop before saving
            error = exc
    if not _all_ranks_true(error is None, device):
        raise RuntimeError("Failed to finalize completed file batches") from error


def _connect_tq_store_across_ranks(store, *, rank: int, device: torch.device) -> None:
    """Connect every rank before any rank enters TQ key-discovery broadcasts."""

    local_error: BaseException | None = None
    try:
        store.connect()
    except BaseException as exc:  # noqa: BLE001
        local_error = exc
    connected = _all_ranks_true(local_error is None, device)
    if connected:
        return
    if local_error is not None:
        raise RuntimeError(
            f"TQ Consumer failed to connect on rank={rank}"
        ) from local_error
    raise RuntimeError(
        f"TQ Consumer failed to connect on another rank; rank={rank} is stopping"
    )


def _next_batch_across_ranks(
    source,
    *,
    rank: int,
    device: torch.device,
    require_prepared: bool = False,
    timings: dict[str, float] | None = None,
) -> Any | None:
    """Fetch one batch and make producer failures visible to every rank.

    Producer and feature-loading errors happen before the FSDP training step. Every
    rank therefore reports its fetch result through the same collective before
    any rank is allowed to enter model collectives.  This prevents healthy
    ranks from waiting in FSDP after another rank has already started cleanup.
    """
    wait_started = time.perf_counter() if timings is not None else 0.0
    samples: Any | None = None
    local_error: BaseException | None = None
    exhausted = False
    try:
        samples = next(source)
        if samples is None:
            raise RuntimeError("Successful batch fetch returned no samples")
        if require_prepared and (
            not isinstance(samples, StandaloneLocalBatch) or not samples.prepared_batch
        ):
            raise RuntimeError("Reference input returned no prepared training batch")
    except StopIteration:
        exhausted = True
    except BaseException as exc:  # noqa: BLE001
        local_error = exc

    sync_started = time.perf_counter() if timings is not None else 0.0
    state = torch.tensor(
        [1 if local_error is not None else 0, 1 if exhausted else 0],
        dtype=torch.int32,
        device=device,
    )
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(state, op=dist.ReduceOp.MAX)

    any_failed = bool(state[0].item())
    any_exhausted = bool(state[1].item())
    if timings is not None:
        timings["local_batch_wait_time"] = sync_started - wait_started
        timings["rank_ready_sync_time"] = time.perf_counter() - sync_started
    if any_failed:
        if local_error is not None:
            logger.error(
                "[standalone rank=%s] local batch error: %r",
                rank,
                local_error,
                exc_info=local_error,
            )
            raise RuntimeError(
                f"Standalone target-feature producer failed on rank={rank}: "
                f"{type(local_error).__name__}: {local_error}; "
                "all ranks are stopping before the next training collective"
            ) from local_error
        raise RuntimeError(
            "Standalone target-feature producer failed on another rank; "
            f"rank={rank} is stopping before the next training collective"
        )
    if any_exhausted:
        if not exhausted:
            logger.warning(
                "[standalone rank=%s] discarding a prefetched batch because "
                "another rank exhausted its data source",
                rank,
            )
        return None
    if samples is None:
        raise RuntimeError(
            f"Rank={rank} reported a successful batch fetch without samples"
        )
    return samples


def _sync_any_rank_saved_checkpoint(saved: Any) -> bool:
    if not dist.is_initialized():
        return bool(saved)
    device = torch.device(get_device_name())
    flag = torch.tensor([1 if saved else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def log_resolved_config(config) -> None:
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        logger.warning(
            "Resolved SPECO standalone draft trainer config:\n%s",
            OmegaConf.to_yaml(config),
        )
