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
"""Standalone vLLM Producer with batched Ray hidden references or legacy TQ features."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from collections import Counter, deque
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from verl_speco.config import config_int, validate_dspine_source
from verl_speco.data.render_boundary import RenderRequestError, RenderRouteError
from verl_speco.integration.oldlogprob_layer_ids import (
    resolve_drafter_hidden_states_layout,
)
from verl_speco.producer.hidden_states_store import (
    HiddenStatesStoreConfig,
    build_hidden_states_store,
)
from verl_speco.producer.input_reader import (
    DEFAULT_MAX_INDEXED_RECORDS,
    DEFAULT_MAX_JSONL_LINE_BYTES,
    GenerationRequest,
    SampleFilteredError,
    ShuffledJsonlReader,
    TokenizedRequest,
    build_render_fn,
    iter_input_records,
    prepare_generated_prefill_request,
    prepare_generation_request,
    tokenize_record,
    tokenize_record_with_render_boundary,
)
from verl_speco.producer.metrics import ProducerDiagnostics, producer_window_metrics
from verl_speco.producer.target_config import (
    resolve_local_num_hidden_layers,
    resolve_num_hidden_layers_from_config,
    resolve_strict_local_num_hidden_layers,
)
from verl_speco.producer.vllm_feature_client import (
    RawVllmFeature,
    VllmEndpoint,
    VllmFeatureClientPool,
    VllmResponse,
    delete_temporary_result,
)
from verl_speco.standalone_layer_ids import (
    canonical_dsv4_variant,
    normalize_standalone_layer_ids,
)
from verl_speco.trainer.feature_store import DraftFeatureSample
from verl_speco.trainer.standalone_resume import (
    build_input_fingerprint,
    input_content_identity,
    load_standalone_resume,
    producer_data_recipe,
    validate_input_identity,
)
from verl_speco.trainer.standalone_retry import retry_io
from verl_speco.trainer.target_feature_replay import (
    FeatureContract,
    HiddenStateAlignmentError,
    feature_from_vllm_payload,
    load_vllm_final_norm,
)
from verl_speco.transport.drafter_sample_protocol import (
    DRAFTER_TQ_PARTITION,
    PROTOCOL_SCHEMA_VERSION,
    SampleMetadata,
    encode_sample,
    is_ready_sample_tag,
    make_eos_record,
    make_ready_tag,
    make_reference_tag,
    make_sample_key,
)

logger = logging.getLogger(__name__)
_INPUT_DONE = object()
_PUBLISH_DONE = object()
_FEATURE_CONVERSION_WORKERS = 8
_HEARTBEAT_INTERVAL_SECONDS = 60.0
_PERF_WINDOW_SAMPLES = 100
_CLEANUP_MAX_ATTEMPTS = 3


@dataclass
class ProducerStats:
    input_count: int = 0
    published_count: int = 0
    failed_count: int = 0
    dropped_count: int = 0
    filtered_count: int = 0
    request_failed_count: int = 0
    pending_bytes: int = 0


@dataclass(frozen=True)
class PreparedFeature:
    request: TokenizedRequest
    raw: RawVllmFeature | VllmResponse
    sample: DraftFeatureSample | None
    metadata: SampleMetadata
    timing: dict[str, float]
    reference_tag: dict[str, Any] | None = None


def _encode_publish_payload(
    result: PreparedFeature,
) -> tuple[str, dict[str, torch.Tensor] | None, dict[str, Any], float]:
    encode_started = time.monotonic()
    key = make_sample_key(result.metadata)
    if result.reference_tag is not None:
        return key, None, result.reference_tag, time.monotonic() - encode_started
    if result.sample is None:
        raise ValueError(
            "Feature publishing requires a sample or a hidden reference tag"
        )
    fields = encode_sample(result.sample, result.metadata)
    tag = make_ready_tag(result.metadata)
    encode_seconds = time.monotonic() - encode_started
    return key, fields, tag, encode_seconds


def _put_sample_sync(
    transport: Any,
    key: str,
    fields: dict[str, torch.Tensor] | None,
    tag: dict[str, Any],
) -> None:
    if fields is None:
        transport.put_metadata(key, tag=tag)
    else:
        transport.put_sample(key, fields, tag=tag)


def _cleanup_result_sync(result: PreparedFeature) -> float:
    cleanup_started = time.monotonic()
    if result.reference_tag is None:
        delete_temporary_result(result.raw)
    return time.monotonic() - cleanup_started


def _as_vllm_reference(result: RawVllmFeature | VllmResponse) -> VllmResponse:
    if not isinstance(result, VllmResponse):
        raise TypeError("hidden reference publish requires a vLLM reference result")
    return result


async def _delete_result_best_effort(result: RawVllmFeature | VllmResponse) -> None:
    """Best-effort cleanup for call sites without a retry policy.

    ``HiddenStatesStore.release`` propagates deletion failures so the publish
    cleanup loop can retry them; drop/filter paths must not abort on a
    transient store error.
    """
    try:
        await asyncio.to_thread(delete_temporary_result, result)
    except Exception as exc:  # noqa: BLE001 - cleanup must not break the producer
        logger.warning(
            "Standalone Producer best-effort temporary cleanup failed; "
            "ignoring path=%s error=%r",
            getattr(result, "temporary_path", getattr(result, "reference", "")),
            exc,
        )


async def _finish_reference_io(operation, *, discard=None, should_drain=None):
    """Resolve in-flight reference I/O before propagating a task cancellation."""
    task = asyncio.ensure_future(operation)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as error:
            if not task.done() and should_drain is not None and not should_drain():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
            cancelled = error
    result = task.result()
    if cancelled is not None:
        if discard is not None:
            await _finish_reference_io(discard(result))
        raise cancelled
    return result


async def publish_one(
    result: PreparedFeature,
    transport: Any,
    *,
    executor: ThreadPoolExecutor | None = None,
    max_attempts: int = 3,
    retry_backoff_seconds: float = 0.5,
) -> tuple[str, float, float, float, int, float]:
    """Publish one sample with bounded retries without blocking the event loop."""

    loop = asyncio.get_running_loop()
    key, fields, tag, encode_seconds = await loop.run_in_executor(
        executor, partial(_encode_publish_payload, result)
    )
    transport_seconds = 0.0
    retry_wait_seconds = 0.0
    published_attempt = 0
    for attempt in range(1, max_attempts + 1):
        transport_started = time.monotonic()
        try:
            await loop.run_in_executor(
                executor,
                partial(_put_sample_sync, transport, key, fields, tag),
            )
        except Exception as exc:
            transport_seconds += time.monotonic() - transport_started
            if attempt >= max_attempts:
                raise
            delay = retry_backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "Standalone Producer publish retry sample_id=%s sequence_no=%s "
                "attempt=%s/%s retry_in=%.3fs error=%r",
                result.request.sample_id,
                result.request.sequence_no,
                attempt,
                max_attempts,
                delay,
                exc,
            )
            retry_wait_started = time.monotonic()
            await asyncio.sleep(delay)
            retry_wait_seconds += time.monotonic() - retry_wait_started
        else:
            transport_seconds += time.monotonic() - transport_started
            published_attempt = attempt
            break

    if published_attempt <= 0:
        raise AssertionError("unreachable")

    # Publishing and cleanup are separate commit points. Once put_sample has
    # succeeded, a cleanup failure must never cause the sample to be published
    # again: the Consumer may already have consumed and cleared its key.
    cleanup_started = time.monotonic()
    for cleanup_attempt in range(1, _CLEANUP_MAX_ATTEMPTS + 1):
        try:
            await loop.run_in_executor(executor, partial(_cleanup_result_sync, result))
            break
        except Exception as exc:  # noqa: BLE001
            if cleanup_attempt >= _CLEANUP_MAX_ATTEMPTS:
                logger.warning(
                    "Standalone Producer temporary cleanup failed; ignoring "
                    "sample_id=%s sequence_no=%s path=%s attempts=%s error=%r",
                    result.request.sample_id,
                    result.request.sequence_no,
                    getattr(
                        result.raw,
                        "temporary_path",
                        getattr(result.raw, "reference", ""),
                    ),
                    cleanup_attempt,
                    exc,
                )
                break
            delay = retry_backoff_seconds * (2 ** (cleanup_attempt - 1))
            logger.warning(
                "Standalone Producer temporary cleanup retry sample_id=%s "
                "sequence_no=%s path=%s attempt=%s/%s retry_in=%.3fs error=%r",
                result.request.sample_id,
                result.request.sequence_no,
                getattr(
                    result.raw, "temporary_path", getattr(result.raw, "reference", "")
                ),
                cleanup_attempt,
                _CLEANUP_MAX_ATTEMPTS,
                delay,
                exc,
            )
            await asyncio.sleep(delay)
    cleanup_seconds = time.monotonic() - cleanup_started
    return (
        key,
        encode_seconds,
        transport_seconds,
        cleanup_seconds,
        published_attempt,
        retry_wait_seconds,
    )


def _assert_resume_shuffle_alignment(
    resume_metadata: dict[str, Any] | None,
    *,
    shuffle: bool,
    shuffle_seed: int,
    consumed_sequence_nos: set[int],
    deterministic_publication: bool = False,
    source_proportional_field: str | None = None,
    data_recipe: dict[str, Any] | None = None,
) -> None:
    """Refuse a resume whose checkpoint was written under another shuffle config.

    Consumed sequence numbers are positions in the per-epoch permutations, so
    changing shuffle settings between runs silently duplicates or skips
    samples instead of failing loudly. A legacy checkpoint that predates the
    saved shuffle metadata cannot be verified either: with existing consumed
    progress the original (sequential) ordering is the only safe replay, so a
    shuffled resume is rejected. An empty progress set is a fresh run and may
    start shuffled freely.
    """
    saved = (resume_metadata or {}).get("producer_shuffle")
    saved_recipe = saved.get("data_recipe") if saved else None
    epoch_identity = (data_recipe or {}).get("epoch_pipeline_identity")
    if consumed_sequence_nos and epoch_identity:
        saved_identity = ((resume_metadata or {}).get("training_plan") or {}).get(
            "epoch_pipeline_identity"
        )
        if saved_identity != epoch_identity:
            raise ValueError("Epoch checkpoint has a different dataset or schedule")
        # Earlier epoch checkpoints stored the legacy raw-input recipe. The
        # matching epoch identity proves their prepared data/plan is unchanged.
        if saved_recipe is not None and saved_recipe.get("version") == 1:
            saved_recipe = data_recipe
    if (
        consumed_sequence_nos
        and saved_recipe is not None
        and saved_recipe != data_recipe
    ):
        raise ValueError("Standalone resume Producer data recipe changed")
    saved_source = saved.get("source_proportional_field") if saved else None
    if consumed_sequence_nos and saved_source != source_proportional_field:
        raise ValueError("Standalone resume source-proportional ordering changed")
    saved_ordered = (
        bool(saved.get("deterministic_publication", False)) if saved else False
    )
    if consumed_sequence_nos and saved_ordered != deterministic_publication:
        raise ValueError("Standalone resume deterministic publication setting changed")
    if saved is None:
        if shuffle and consumed_sequence_nos:
            raise ValueError(
                "Standalone resume checkpoint has consumed progress "
                f"({len(consumed_sequence_nos)} sequence numbers) but predates "
                "shuffle metadata, so its ordering cannot be verified: with "
                "shuffle=true the replayed permutation would silently skip "
                "unconsumed samples and repeat consumed ones. Keep "
                "shuffle=false to continue this run, or clear the resume "
                "checkpoint to start a fresh data-progress run."
            )
        return
    saved_shuffle = bool(saved.get("shuffle", False))
    saved_seed = int(saved.get("shuffle_seed", 42))
    if saved_shuffle != shuffle or (shuffle and saved_seed != shuffle_seed):
        raise ValueError(
            "Standalone resume shuffle config changed since the checkpoint was "
            f"saved: saved shuffle={saved_shuffle} shuffle_seed={saved_seed}, "
            f"current shuffle={shuffle} shuffle_seed={shuffle_seed}; consumed "
            "sequence numbers are permutation positions and would silently "
            "misalign"
        )


def _read_on_missing_response(producer_cfg: Any) -> str:
    """Return the validated ``on_missing_response`` policy ('skip'|'generate')."""
    value = str(producer_cfg.get("on_missing_response", "skip") or "skip").lower()
    if value not in {"skip", "generate"}:
        raise ValueError(
            "standalone_tq_producer.on_missing_response must be 'skip' or "
            f"'generate', got {value!r}"
        )
    return value


def _minimum_response_feature_rows(training_cfg: Mapping[str, Any]) -> int:
    algorithm = str(training_cfg.get("speculative_algorithm", "")).strip().upper()
    if algorithm in ("DSPARK", "DSV4_DSPARK"):
        return 2
    if algorithm in {"DFLASH", "DFLASH2", "LILICORR"}:
        block_size_key = f"{algorithm.lower()}_block_size"
        if algorithm == "DFLASH2":
            from verl_speco.data.prepare_policy import resolve_dflash2_block_size

            block_size = resolve_dflash2_block_size(training_cfg)
        else:
            block_size = int(training_cfg.get(block_size_key, 16))
        if block_size < 2:
            raise ValueError(f"{block_size_key} must be at least 2 for training")
        return block_size
    return 1


def standalone_token_config(producer_cfg, training_cfg):
    """Keep saved features under the same supervision constraints as live features."""
    algorithm = str(training_cfg["speculative_algorithm"]).strip().upper()
    config = dict(producer_cfg)
    config["response_feature_budget"] = algorithm in {
        "DFLASH",
        "DFLASH2",
        "LILICORR",
        "DSPARK",
        "DSV4_DSPARK",
    }
    config["min_feature_rows"] = 3 if algorithm == "EAGLE3" else 1
    config["min_response_feature_rows"] = _minimum_response_feature_rows(training_cfg)
    config["response_block_size"] = (
        config["min_response_feature_rows"]
        if algorithm in {"DFLASH", "DFLASH2", "LILICORR"}
        else 0
    )
    config["preserve_prompt_context"] = config["response_feature_budget"] and bool(
        training_cfg.get("preserve_prompt_hidden_states", True)
    )
    return config


def validate_producer_config(config: Any, *, allow_native: bool = False) -> str:
    producer_cfg, training_cfg, tq_cfg = _config_sections(config)
    validate_dspine_source(
        str(training_cfg.get("speculative_algorithm")), streaming=True
    )
    required = (
        "input_path",
        "tokenizer_path",
        "tokenizer_fingerprint",
        "target_model_id",
        "target_model_revision",
        "vllm_model",
    )
    missing = [name for name in required if not producer_cfg.get(name)]
    if missing:
        raise ValueError(f"standalone_tq_producer missing required fields: {missing}")
    source_field = producer_cfg.get("source_proportional_field")
    journal_path = producer_cfg.get("reference_lease_journal_path")
    if journal_path is not None and (
        not isinstance(journal_path, str) or not os.path.isabs(journal_path)
    ):
        raise ValueError(
            "reference_lease_journal_path must be an absolute path or null"
        )
    for name, default in (
        ("source_route_wave_samples", 0),
        ("source_route_max_samples", 64),
        ("source_route_max_tokens", 1048576),
        ("source_route_max_sequence_tokens", 65536),
    ):
        value = producer_cfg.get(name, default)
        if type(value) is not int or value < (
            0 if name == "source_route_wave_samples" else 1
        ):
            raise ValueError(f"Invalid {name}")
    if type(producer_cfg.get("stable_source_ids", False)) is not bool:
        raise ValueError("stable_source_ids must be a boolean")
    for name, default in (
        ("max_jsonl_line_bytes", DEFAULT_MAX_JSONL_LINE_BYTES),
        ("max_indexed_records", DEFAULT_MAX_INDEXED_RECORDS),
        ("max_json_array_bytes", 0),
    ):
        value = producer_cfg.get(name, default)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if type(producer_cfg.get("verify_indexed_input", False)) is not bool:
        raise ValueError("verify_indexed_input must be a boolean")
    if source_field is not None and (
        not isinstance(source_field, str)
        or not source_field.strip()
        or source_field != source_field.strip()
    ):
        raise ValueError(
            "source_proportional_field must be a nonempty field name or null"
        )
    if os.path.isdir(str(producer_cfg["input_path"])):
        raise ValueError("Online standalone training requires an input file")
    if bool(producer_cfg.get("shuffle", False)) or source_field is not None:
        input_path = str(producer_cfg.get("input_path") or "")
        if input_path.lower().endswith((".parquet", ".pq")):
            # No bounded shuffled Parquet reader exists: rows have no cheap
            # byte offsets to index, so shuffling would materialize the whole
            # dataset before the first request. Fail at startup instead of
            # taking that path silently.
            raise ValueError(
                "standalone_tq_producer.shuffle=true requires a line-seekable "
                f"JSONL input, got Parquet {input_path!r}; convert the input "
                "to JSONL or set shuffle=false"
            )
    endpoints = producer_cfg.get("vllm_endpoints")
    if not isinstance(endpoints, list) or not endpoints or not all(endpoints):
        raise ValueError(
            "standalone_tq_producer.vllm_endpoints must be a non-empty list"
        )
    wave = producer_cfg.get("source_route_wave_samples", 0)
    if wave:
        if (
            not all(isinstance(endpoint, str) for endpoint in endpoints)
            or len(set(endpoints)) != len(endpoints)
            or len(endpoints) > 4096
            or wave
            > min(
                5_000_000,
                len(endpoints) * producer_cfg.get("source_route_max_samples", 64),
            )
        ):
            raise ValueError("Invalid source route endpoints or wave sample capacity")
    algorithm = str(training_cfg.get("speculative_algorithm", "") or "").strip()
    if not algorithm:
        raise ValueError("drafter.speculative_algorithm must not be empty")
    minimum_rows = _minimum_response_feature_rows(training_cfg)
    budget = int(producer_cfg.get("max_feature_length", 0) or 0)
    if not training_cfg.get("_epoch_pipeline") and 0 < budget < minimum_rows:
        raise ValueError(
            f"{algorithm} max_feature_length must be 0 or at least {minimum_rows}; "
            f"got {budget}"
        )
    raw_variant = training_cfg.get("dsv4_dspark_variant")
    if raw_variant is not None:
        raw_variant_token = str(raw_variant).strip().lower()
        if (
            raw_variant_token
            and raw_variant_token != "auto"
            and canonical_dsv4_variant(raw_variant_token) is None
        ):
            raise ValueError(
                f"Unsupported dsv4_dspark_variant={raw_variant!r}; "
                "expected 'auto', 'v4', or 'v41'."
            )
    normalize_standalone_layer_ids(
        algorithm,
        producer_cfg.get("target_layer_ids"),
        producer_cfg.get("vllm_aux_hidden_state_layer_ids"),
        variant=training_cfg.get("dsv4_dspark_variant"),
        num_hidden_layers=resolve_local_num_hidden_layers(
            producer_cfg.get("target_model_id")
        ),
    )
    if bool(training_cfg.get("use_logits", False)):
        raise ValueError("Standalone Producer does not support use_logits=true")
    if int(tq_cfg.get("schema_version", 0)) != PROTOCOL_SCHEMA_VERSION:
        raise ValueError(
            f"transfer_queue.schema_version must be {PROTOCOL_SCHEMA_VERSION}"
        )
    if tq_cfg.get("package_version") != "0.1.10":
        raise ValueError("transfer_queue.package_version must be '0.1.10'")
    if tq_cfg.get("partition_id") != DRAFTER_TQ_PARTITION:
        raise ValueError(
            f"transfer_queue.partition_id must be {DRAFTER_TQ_PARTITION!r}"
        )
    if not tq_cfg.get("run_id"):
        raise ValueError("transfer_queue.run_id must not be empty")
    ray_cfg = tq_cfg.get("ray") or {}
    if not isinstance(ray_cfg, Mapping) or not ray_cfg.get("address"):
        raise ValueError(
            "transfer_queue.ray.address must point to a running Ray cluster"
        )
    positive_fields = (
        "max_inflight_requests",
        "per_endpoint_concurrency",
        "input_queue_size",
        "publish_queue_size",
        "max_pending_samples",
        "generation_max_tokens",
    )
    invalid = [name for name in positive_fields if int(producer_cfg.get(name, 0)) <= 0]
    if invalid:
        raise ValueError(f"standalone_tq_producer fields must be positive: {invalid}")
    if int(producer_cfg.get("publish_workers", 4)) <= 0:
        raise ValueError("standalone_tq_producer.publish_workers must be positive")
    if int(producer_cfg.get("publish_max_attempts", 3)) <= 0:
        raise ValueError("standalone_tq_producer.publish_max_attempts must be positive")
    if float(producer_cfg.get("publish_retry_backoff_seconds", 0.5)) < 0:
        raise ValueError(
            "standalone_tq_producer.publish_retry_backoff_seconds must be non-negative"
        )
    if int(producer_cfg.get("vllm_success_log_interval", 100)) < 0:
        raise ValueError("vllm_success_log_interval must be non-negative")
    store_cfg = producer_cfg.get("hidden_states_store")
    if store_cfg and store_cfg.get("backend") == "native":
        if not allow_native:
            raise ValueError(
                "Native producer store requires an injected native reference store"
            )
    elif store_cfg:
        # Raises on an unsupported backend before the pool is built, without
        # constructing a throwaway store (the pool builds the real one).
        HiddenStatesStoreConfig.from_mapping(store_cfg)
    return _read_on_missing_response(producer_cfg)


def _should_log_sample_progress(count: int) -> bool:
    return count <= 3 or count % 50 == 0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _timing_value(timing: Mapping[str, float], name: str) -> float:
    return max(float(timing.get(name, 0.0)), 0.0)


def _tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def _sample_bytes(sample: DraftFeatureSample | None) -> int:
    if sample is None:
        return 0
    return sum(
        _tensor_bytes(getattr(sample, name))
        for name in (
            "input_ids",
            "loss_mask",
            "hidden_states",
            "last_hidden_states",
            "target",
            "target_logprobs",
            "position_ids",
        )
    )


def _format_perf_sample(row: Mapping[str, Any]) -> str:
    timing = row["timing"]
    return (
        f"sample_id={row['sample_id']} sequence_no={row['sequence_no']} "
        f"endpoint={row['endpoint']} prompt_tokens={row['prompt_tokens']} "
        f"generated_tokens={row['generated_tokens']} tensor_payload_mb={row['mb']:.2f} "
        f"e2e={_timing_value(timing, 'e2e'):.3f}s "
        f"input_prepare={_timing_value(timing, 'input_prepare'):.3f}s "
        f"input_queue={_timing_value(timing, 'input_queue'):.3f}s "
        f"scheduler_wait={_timing_value(timing, 'scheduler_wait'):.3f}s "
        f"publish_capacity={_timing_value(timing, 'publish_capacity'):.3f}s "
        f"generate={_timing_value(timing, 'generate'):.3f}s "
        f"prefill={_timing_value(timing, 'prefill'):.3f}s "
        f"feature_slot={_timing_value(timing, 'feature_slot'):.3f}s "
        f"conversion={_timing_value(timing, 'conversion'):.3f}s "
        f"publish_queue={_timing_value(timing, 'publish_queue'):.3f}s "
        f"publish_encode={_timing_value(timing, 'publish_encode'):.3f}s "
        f"publish_transport={_timing_value(timing, 'publish_transport'):.3f}s "
        f"publish_attempts={int(_timing_value(timing, 'publish_attempts'))} "
        f"publish_retry_wait={_timing_value(timing, 'publish_retry_wait'):.3f}s "
        f"temp_cleanup={_timing_value(timing, 'temp_cleanup'):.3f}s "
        f"active={_timing_value(timing, 'active'):.3f}s "
        f"backpressure={_timing_value(timing, 'backpressure'):.3f}s"
    )


@dataclass(frozen=True)
class _SkippedReference:
    sequence_no: int
    release_slot: bool


class _OrderedReferenceQueue:
    """Expose completed references in admitted order with a bounded upstream window."""

    def __init__(self, queue, order_by_sequence, order_slots=None):
        self.queue = queue
        self.order_by_sequence = order_by_sequence
        self.order_slots = order_slots
        self.next_order = 0
        self.pending = {}
        self.ended = False

    async def get(self):
        while True:
            while self.next_order not in self.pending:
                if self.ended:
                    if self.pending:
                        raise RuntimeError(
                            "Ordered publication ended with missing requests"
                        )
                    return _PUBLISH_DONE
                item = await self.queue.get()
                if item is _PUBLISH_DONE:
                    self.ended = True
                    continue
                sequence_no = int(
                    item.sequence_no
                    if isinstance(item, _SkippedReference)
                    else item.request.sequence_no
                )
                order = self.order_by_sequence[sequence_no]
                if order < self.next_order or order in self.pending:
                    raise ValueError("Duplicate ordered publication")
                self.pending[order] = item
            item = self.pending.pop(self.next_order)
            self.next_order += 1
            if isinstance(item, _SkippedReference):
                del self.order_by_sequence[item.sequence_no]
                if item.release_slot:
                    self.order_slots.release()
                continue
            return item


class _EpochPublishQueue:
    """Async I/O adapter; local batch selection belongs to the scheduler policy."""

    def __init__(self, queue, recipe, consumed):
        from verl_speco.trainer.scheduler.epoch_pipeline import (
            EpochReferencePipeline,
            LocalBatchPublication,
        )

        self.queue = queue
        self.policy = LocalBatchPublication(EpochReferencePipeline(recipe), consumed)

    async def get_batch(self):
        while True:
            ready = self.policy.pop()
            if ready is not None:
                return ready
            item = await self.queue.get()
            if item is _PUBLISH_DONE:
                self.policy.finish()
                return None
            self.policy.add(int(item.request.sequence_no), item)


async def _collect_reference_batch(
    queue, first, batch_size: int, *, timeout: float = 0.2, on_dequeue=None
):
    """Collect one training batch, flushing partial data on timeout or EOS."""
    batch = [first]
    if on_dequeue is not None:
        on_dequeue(first)
    deadline = time.monotonic() + timeout
    while len(batch) < batch_size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            item = await asyncio.wait_for(queue.get(), remaining)
        except TimeoutError:
            break
        if item is _PUBLISH_DONE:
            return batch, True
        if on_dequeue is not None:
            on_dequeue(item)
        batch.append(item)
    return batch, False


def _saved_hidden_training_request(request, producer_cfg, training_cfg):
    """Apply the existing Producer window rules to a full saved conversation."""
    from verl_speco.producer.input_reader import _build_tokenized_request

    mask = request["loss_mask"]
    prompt_length = next(
        (index for index, value in enumerate(mask) if value > 0), len(mask)
    )
    prepared = _build_tokenized_request(
        sequence_no=0,
        sample_id="saved_hidden",
        prompt_length=prompt_length,
        full_ids=request["input_ids"],
        source_metadata=request["source_metadata"],
        config=standalone_token_config(producer_cfg, training_cfg),
        vllm_prompt_token_ids=request["vllm_prompt_token_ids"],
    )
    positions = prepared.feature_positions.tolist()
    # Keep saved masks and original positions; select only the feature window.
    return {
        **request,
        "feature_positions": positions,
        "draft_position_ids": [
            request["position_ids"][position] + 1 for position in positions
        ],
    }


async def _publish_saved_hidden(
    config,
    *,
    before_publish,
    on_references,
    reference_batch_size,
    on_metrics=None,
) -> ProducerStats:
    """Index permanent files once; publish the existing reference protocol only."""
    from verl_speco.producer.hidden_states_store import (
        bind_raw_hidden_contract,
        load_raw_hidden_manifest,
    )
    from verl_speco.transport.drafter_sample_protocol import validate_reference_tag

    plain = _plain_config(config)
    producer_cfg, training_cfg, tq_cfg = _config_sections(config)
    deterministic_publication = producer_cfg.get("deterministic_publication", False)
    if type(deterministic_publication) is not bool:
        raise ValueError("deterministic_publication must be a boolean")
    if producer_cfg.get("source_proportional_field") is not None:
        raise ValueError("saved_hidden does not support source_proportional_field")
    if (
        plain["speco"]["draft_training"].get("data_transport", "ray_reference")
        != "ray_reference"
    ):
        raise ValueError("saved_hidden requires data_transport=ray_reference")
    if on_references is None or reference_batch_size < 1:
        raise ValueError(
            "saved_hidden requires scheduler reference publication with a positive batch size"
        )
    algorithm = str(training_cfg["speculative_algorithm"]).upper()
    if algorithm not in {"DSPARK", "DFLASH", "DFLASH2", "EAGLE3"}:
        raise ValueError(
            "saved_hidden supports DSPARK, DFLASH, DFLASH2 and EAGLE3 "
            "reference training; "
            f"{algorithm} does not support saved_hidden. Set "
            "speco.draft_training.data_source=online, or use one of the "
            "supported algorithms."
        )
    if training_cfg.get("use_logits", False):
        raise ValueError(
            "saved_hidden reference training does not support use_logits=true"
        )
    if int(training_cfg.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError(
            "saved_hidden reference training requires gradient_accumulation_steps=1"
        )
    root = Path(producer_cfg["input_path"]).resolve()
    if not root.is_dir():
        raise ValueError("saved_hidden input_path must be a dataset directory")
    rows = await asyncio.to_thread(load_raw_hidden_manifest, root)
    if not rows:
        raise ValueError("Saved hidden dataset contains no committed samples")
    expected = {
        "algorithm": str(training_cfg["speculative_algorithm"]).upper(),
        "target_model_id": producer_cfg["target_model_id"],
        "target_model_revision": producer_cfg["target_model_revision"],
        "tokenizer_fingerprint": producer_cfg["tokenizer_fingerprint"],
        "target_layer_ids": list(producer_cfg["target_layer_ids"]),
        "vllm_aux_hidden_state_layer_ids": list(
            producer_cfg["vllm_aux_hidden_state_layer_ids"]
        ),
        "dtype": str(_parse_dtype(producer_cfg["hidden_dtype"])),
        "hidden_states_layout": resolve_drafter_hidden_states_layout(
            training_cfg["speculative_algorithm"], training_cfg
        ),
        "require_full_alignment": True,
        "use_logits": False,
    }
    logger.info(
        "Saved hidden Producer indexed directory=%s samples=%s", root, len(rows)
    )
    epoch_recipe = training_cfg.get("_epoch_pipeline")
    if epoch_recipe:
        from verl_speco.trainer.scheduler.epoch_pipeline import EpochReferencePipeline

        prepared_schedule = EpochReferencePipeline(epoch_recipe)
        prepared_indices = {
            e["sample_id"]: i for i, e in enumerate(prepared_schedule.dataset.entries)
        }
    first_contract = rows[0]["feature_contract"]
    training_rows: dict[int, dict[str, Any]] = {}
    for index, row in enumerate(rows):
        stored = row["feature_contract"]
        if stored != first_contract:
            raise ValueError("Saved hidden dataset contains mixed feature contracts")
        contract = bind_raw_hidden_contract(stored, expected)
        request = row["request"]
        if epoch_recipe:
            if row["sample_id"] not in prepared_indices:
                continue
            prepared_sample = prepared_schedule.dataset[
                prepared_indices[row["sample_id"]]
            ]
            request = prepared_sample.get("request", request)
        elif stored.get("contract_type") == "raw_capture":
            try:
                request = _saved_hidden_training_request(
                    request, producer_cfg, training_cfg
                )
            except SampleFilteredError as exc:
                logger.info(
                    "Skipping saved hidden sample %s: %s", row["sample_id"], exc
                )
                continue
        row = {**row, "feature_contract": contract, "request": request}
        # Validate arrays and metadata before exposing any sample to the scheduler.
        tag = make_reference_tag(
            SampleMetadata(
                PROTOCOL_SCHEMA_VERSION, str(tq_cfg["run_id"]), row["sample_id"], 0
            ),
            path=str(root / row["path"]),
            request=row["request"],
            feature_contract=row["feature_contract"],
        )
        validate_reference_tag(tag)
        positions = row["request"]["feature_positions"]
        masks = row["request"]["loss_mask"]
        if any(
            int(position) < 0 or int(position) >= len(masks) for position in positions
        ):
            raise ValueError(
                "Saved hidden feature positions are outside the token sequence"
            )
        supervised = sum(masks[int(position)] > 0 for position in positions)
        minimum = _minimum_response_feature_rows(training_cfg)
        if (
            supervised < minimum
            or len(positions) < (3 if algorithm == "EAGLE3" else 1)
            or (
                algorithm in {"DFLASH", "DFLASH2", "LILICORR"}
                and len(positions) <= minimum
            )
        ):
            if epoch_recipe:
                raise ValueError(
                    "Prepared sample has insufficient training rows for this recipe"
                )
            logger.info(
                "Skipping saved hidden sample %s: insufficient training rows",
                row["sample_id"],
            )
            continue
        training_rows[index] = row
    if not training_rows:
        raise ValueError(
            "Saved hidden dataset has no samples with sufficient training rows"
        )
    consumed, resume_metadata = load_standalone_resume(
        producer_cfg.get("resume_checkpoint_path"),
        input_path=root,
    )
    shuffle, seed = (
        bool(producer_cfg.get("shuffle", False)),
        int(producer_cfg.get("shuffle_seed", 42)),
    )
    _assert_resume_shuffle_alignment(
        resume_metadata,
        shuffle=shuffle,
        shuffle_seed=seed,
        consumed_sequence_nos=consumed,
        deterministic_publication=deterministic_publication,
        data_recipe=producer_data_recipe(producer_cfg),
    )
    if epoch_recipe:
        from verl_speco.trainer.epoch_saved_references import SavedEpochReferences

        schedule = prepared_schedule
        bound = bind_raw_hidden_contract(
            schedule.dataset.metadata["feature_contract"], expected
        )
        resolver = SavedEpochReferences(
            root, schedule.dataset, bound, str(tq_cfg["run_id"])
        )
        from verl_speco.trainer.scheduler.epoch_pipeline import LocalBatchPublication

        publication = LocalBatchPublication(schedule, consumed)
        stats = ProducerStats()
        for sequence, sample in schedule.publications(consumed, resume_metadata):
            if before_publish is not None:
                await before_publish()
            # Validate freshness and use the prepared request without recropping.
            entry = resolver(sample, 0)
            tag = dict(entry.tag)
            tag["sequence_no"] = sequence
            tag["epoch_context_limit"] = epoch_recipe["context_limit"]
            tag["epoch_feature_recovery"] = dict(
                epoch_recipe.get("feature_recovery", {})
            )
            meta = SampleMetadata.from_dict(tag)
            publication.add(sequence, {"key": make_sample_key(meta), "tag": tag})
            stats.input_count += 1
            while (ready_batch := publication.pop()) is not None:
                await on_references(ready_batch)
                stats.published_count += len(ready_batch)
        publication.finish()
        if on_metrics is not None:
            await on_metrics(
                stats.published_count,
                {"producer/saved_hidden_samples": float(stats.published_count)},
            )
        return stats
    budget = int(producer_cfg.get("max_samples", 0) or 0)
    if budget < 0:
        raise ValueError("max_samples must be non-negative")
    stats = ProducerStats()
    epoch = 0
    pending: list[dict[str, Any]] = []
    while True:
        order = (
            np.random.default_rng(seed + epoch).permutation(len(rows))
            if shuffle
            else range(len(rows))
        )
        for position, index in enumerate(order):
            sequence_no = epoch * len(rows) + position
            if sequence_no in consumed:
                continue
            selected_row = training_rows.get(int(index))
            if selected_row is None:
                stats.filtered_count += 1
                continue
            if budget > 0 and stats.published_count + len(pending) >= budget:
                break
            if before_publish is not None:
                await before_publish()
            meta = SampleMetadata(
                PROTOCOL_SCHEMA_VERSION,
                str(tq_cfg["run_id"]),
                selected_row["sample_id"],
                sequence_no,
            )
            tag = make_reference_tag(
                meta,
                path=str(root / selected_row["path"]),
                request=selected_row["request"],
                feature_contract=selected_row["feature_contract"],
            )
            pending.append({"key": make_sample_key(meta), "tag": tag})
            stats.input_count += 1
            if len(pending) >= reference_batch_size:
                await on_references(pending)
                stats.published_count += len(pending)
                pending = []
        if budget == 0 or stats.published_count + len(pending) >= budget:
            break
        epoch += 1
    if pending:
        await on_references(pending)
        stats.published_count += len(pending)
    if on_metrics is not None:
        await on_metrics(
            stats.published_count,
            {"producer/saved_hidden_samples": float(stats.published_count)},
        )
    logger.info(
        "Saved hidden Producer finished directory=%s published=%s",
        root,
        stats.published_count,
    )
    return stats


async def run_producer(
    config: Any,
    *,
    transport: Any = None,
    tokenizer: Any | None = None,
    client_pool: Any | None = None,
    hidden_states_store: Any | None = None,
    before_request: Any | None = None,
    acquire_reference_slot: Any | None = None,
    release_unpublished_slot: Any | None = None,
    transfer_unpublished_slot: Any | None = None,
    expected_input_identity: dict[str, Any] | None = None,
    on_published: Any | None = None,
    on_references: Any | None = None,
    reference_batch_size: int = 1,
    on_metrics: Any | None = None,
    get_runtime_state: Any | None = None,
    is_graceful_stop: Any | None = None,
    resume_state: tuple[set[int], dict[str, Any]] | None = None,
) -> ProducerStats:
    """Publish references from online vLLM or a persistent raw-hidden dataset."""

    source = (
        _plain_config(config)
        .get("speco", {})
        .get("draft_training", {})
        .get("data_source", "online")
    )
    should_drain = is_graceful_stop or (lambda: False)
    if source == "saved_hidden":

        async def publish_saved(entries):
            return await _finish_reference_io(
                on_references(entries), should_drain=should_drain
            )

        return await _publish_saved_hidden(
            config,
            before_publish=before_request,
            on_references=publish_saved if on_references is not None else None,
            reference_batch_size=reference_batch_size,
            on_metrics=on_metrics,
        )
    if source != "online":
        raise ValueError("data_source must be online or saved_hidden")
    callbacks = (
        acquire_reference_slot,
        release_unpublished_slot,
        transfer_unpublished_slot,
    )
    if any(callback is not None for callback in callbacks) and any(
        callback is None for callback in callbacks
    ):
        raise ValueError("Reference execution slot callbacks must be supplied together")
    if acquire_reference_slot is not None and on_references is None:
        raise ValueError("Reference execution slots require reference publication")
    if hidden_states_store is not None and (
        client_pool is not None or on_references is None
    ):
        raise ValueError(
            "An injected producer store requires reference publication and an internally built client pool"
        )
    epoch_recipe = _config_sections(config)[1].get("_epoch_pipeline")
    if epoch_recipe and on_references is None:
        raise ValueError(
            "Epoch requests require the shared reference publication pipeline"
        )
    on_missing_response = validate_producer_config(
        config, allow_native=getattr(hidden_states_store, "backend", None) == "native"
    )
    producer_cfg, drafter_cfg, tq_cfg = _config_sections(config)
    run_id = str(tq_cfg["run_id"])
    if (
        producer_cfg.get("reference_lease_journal_path") is not None
        and on_references is None
    ):
        raise ValueError(
            "reference_lease_journal_path requires Ray reference publication"
        )
    stats = ProducerStats()
    if reference_batch_size < 1:
        raise ValueError("reference_batch_size must be positive")
    deterministic_publication = producer_cfg.get("deterministic_publication", False)
    max_ordered_inflight = producer_cfg.get("max_ordered_inflight", 0)
    if type(deterministic_publication) is not bool:
        raise ValueError("deterministic_publication must be a boolean")
    if type(max_ordered_inflight) is not int or max_ordered_inflight < 0:
        raise ValueError("max_ordered_inflight must be a non-negative integer")
    if deterministic_publication and on_references is None:
        raise ValueError("deterministic_publication requires ray_reference publication")
    if (
        producer_cfg.get("source_route_wave_samples", 0)
        and on_references is not None
        and not deterministic_publication
    ):
        raise ValueError(
            "Fixed source routing requires deterministic_publication for ray_reference publication"
        )
    max_consecutive_feature_drops = config_int(
        producer_cfg, "max_consecutive_feature_drops", 20
    )
    if max_consecutive_feature_drops < 0:
        raise ValueError("max_consecutive_feature_drops must be >= 0")
    generation_validation_retries = config_int(
        producer_cfg, "generation_validation_retries", 2
    )
    if generation_validation_retries < 0:
        raise ValueError("generation_validation_retries must be >= 0")
    connected = False
    completed = False
    pool = client_pool
    feature_executor: ThreadPoolExecutor | None = None
    publish_executor: ThreadPoolExecutor | None = None
    try:
        if expected_input_identity is not None:
            fingerprint = await asyncio.to_thread(
                build_input_fingerprint,
                producer_cfg["input_path"],
                include_content_hash=True,
            )
            if input_content_identity(fingerprint) != validate_input_identity(
                expected_input_identity
            ):
                raise ValueError("Standalone Producer input changed before reading")
        logger.info(
            "Standalone Producer starting run_id=%s input=%s endpoints=%s",
            run_id,
            producer_cfg["input_path"],
            producer_cfg["vllm_endpoints"],
        )
        if on_references is None:
            if transport is None:
                from verl_speco.integration import (
                    transferqueue_bridge as transport_module,
                )

                transport = transport_module

            if not transport.configure_transfer_queue(tq_cfg):
                raise RuntimeError("Standalone Producer requires TransferQueue==0.1.10")
            ray_cfg = tq_cfg["ray"]
            logger.info(
                "Standalone Producer connecting Ray address=%s namespace=%s",
                ray_cfg["address"],
                ray_cfg.get("namespace"),
            )
            transport.connect_ray_cluster(
                str(ray_cfg["address"]),
                str(ray_cfg["namespace"]) if ray_cfg.get("namespace") else None,
            )
            logger.info("Standalone Producer connected Ray; initializing TQ client")
            transport.connect_transfer_queue_client()
            connected = True
            logger.info("Standalone Producer connected TQ; waiting for owner_ready")
            await _wait_for_owner_ready(
                transport,
                run_id,
                timeout=float(producer_cfg["owner_ready_timeout_seconds"]),
                poll_interval=float(producer_cfg["pending_poll_interval_seconds"]),
            )
            logger.info("Standalone Producer observed owner_ready run_id=%s", run_id)

        consumed_sequence_nos, resume_metadata = (
            resume_state
            if resume_state is not None
            else load_standalone_resume(
                producer_cfg.get("resume_checkpoint_path"),
                input_path=str(producer_cfg["input_path"]),
            )
        )
        _assert_resume_shuffle_alignment(
            resume_metadata,
            shuffle=bool(producer_cfg.get("shuffle", False)),
            shuffle_seed=int(producer_cfg.get("shuffle_seed", 42)),
            consumed_sequence_nos=consumed_sequence_nos,
            deterministic_publication=deterministic_publication,
            source_proportional_field=producer_cfg.get("source_proportional_field"),
            data_recipe=producer_data_recipe(producer_cfg),
        )
        logger.info(
            "Standalone Producer resume progress checkpoint=%s consumed=%s step=%s",
            producer_cfg.get("resume_checkpoint_path"),
            len(consumed_sequence_nos),
            None if resume_metadata is None else resume_metadata.get("optimizer_step"),
        )

        if tokenizer is None and not epoch_recipe:
            logger.info(
                "Standalone Producer loading tokenizer path=%s",
                producer_cfg["tokenizer_path"],
            )
            tokenizer = await asyncio.to_thread(_load_tokenizer, producer_cfg)
            logger.info("Standalone Producer tokenizer loaded")
        if pool is None:
            endpoint_concurrency = int(producer_cfg["per_endpoint_concurrency"])
            pool = VllmFeatureClientPool(
                [
                    VllmEndpoint(str(url).rstrip("/"), endpoint_concurrency)
                    for url in producer_cfg["vllm_endpoints"]
                ],
                model=str(producer_cfg["vllm_model"]),
                max_inflight_requests=int(producer_cfg["max_inflight_requests"]),
                request_timeout=float(producer_cfg["request_timeout"]),
                token_balanced=producer_cfg.get("token_balanced", False),
                max_inflight_tokens=producer_cfg.get("max_inflight_tokens", 0),
                max_inflight_tokens_per_endpoint=producer_cfg.get(
                    "max_inflight_tokens_per_endpoint", 0
                ),
                success_log_interval=int(
                    producer_cfg.get("vllm_success_log_interval", 100)
                ),
                hidden_states_store=(
                    hidden_states_store
                    if hidden_states_store is not None
                    else build_hidden_states_store(
                        producer_cfg.get("hidden_states_store")
                    )
                ),
            )
        await pool.start()
        logger.info("Standalone Producer vLLM client pool started")

        algorithm = str(drafter_cfg["speculative_algorithm"]).strip().upper()
        producer_cfg = standalone_token_config(producer_cfg, drafter_cfg)
        variant = canonical_dsv4_variant(drafter_cfg.get("dsv4_dspark_variant"))
        target_layer_ids, vllm_aux_layer_ids = normalize_standalone_layer_ids(
            algorithm,
            producer_cfg.get("target_layer_ids"),
            producer_cfg.get("vllm_aux_hidden_state_layer_ids"),
            variant=variant,
            num_hidden_layers=resolve_local_num_hidden_layers(
                producer_cfg.get("target_model_id")
            ),
        )
        feature_contract = FeatureContract(
            algorithm=algorithm,
            target_layer_ids=list(target_layer_ids),
            vllm_aux_hidden_state_layer_ids=list(vllm_aux_layer_ids),
            hidden_states_layout=resolve_drafter_hidden_states_layout(
                algorithm, drafter_cfg
            ),
            dtype=_parse_dtype(producer_cfg["hidden_dtype"]),
            target_model_id=str(producer_cfg["target_model_id"]),
            target_model_revision=str(producer_cfg["target_model_revision"]),
            tokenizer_fingerprint=str(producer_cfg["tokenizer_fingerprint"]),
            use_logits=False,
            require_full_alignment=True,
        )
        hidden_references = (tq_cfg.get("expected_feature") or {}).get(
            "payload_kind"
        ) == "vllm_reference"
        if on_references is not None and not hidden_references:
            raise ValueError(
                "Ray metadata publication requires hidden reference payloads"
            )
        final_norm = None
        if hidden_references:
            feature_contract = replace(
                feature_contract,
                target_num_hidden_layers=await asyncio.to_thread(
                    _load_target_depth,
                    feature_contract.target_model_id,
                    bool(producer_cfg.get("trust_remote_code", False)),
                ),
            )
        elif feature_contract.hidden_states_layout.endswith("_plus_last"):
            final_norm = await asyncio.to_thread(
                load_vllm_final_norm,
                feature_contract.target_model_id,
                dtype=feature_contract.dtype,
                trust_remote_code=bool(producer_cfg.get("trust_remote_code", False)),
            )
            target_num_hidden_layers = getattr(
                final_norm, "_speco_target_num_hidden_layers", None
            )
            if target_num_hidden_layers is not None:
                feature_contract = replace(
                    feature_contract,
                    target_num_hidden_layers=int(target_num_hidden_layers),
                )
        feature_executor = ThreadPoolExecutor(
            max_workers=_FEATURE_CONVERSION_WORKERS,
            thread_name_prefix="speco-feature",
        )
        publish_workers = (
            1
            if on_references is not None
            else int(producer_cfg.get("publish_workers", 4))
        )
        publish_executor = ThreadPoolExecutor(
            max_workers=publish_workers,
            thread_name_prefix="speco-publish",
        )
        logger.info(
            "Standalone Producer pipeline workers requests=%s features=%s "
            "publishers=%s",
            int(producer_cfg["max_inflight_requests"]),
            _FEATURE_CONVERSION_WORKERS,
            publish_workers,
        )
        feature_slots = asyncio.Semaphore(_FEATURE_CONVERSION_WORKERS)
        event_loop = asyncio.get_running_loop()
        worker_count = int(producer_cfg["max_inflight_requests"])
        input_queue: asyncio.Queue[Any] = asyncio.Queue(
            maxsize=int(producer_cfg["input_queue_size"])
        )
        publish_queue: asyncio.Queue[Any] = asyncio.Queue(
            maxsize=int(producer_cfg["publish_queue_size"])
        )
        order_by_sequence: dict[int, int] = {}
        next_admission_order = 0
        order_slots = (
            asyncio.Semaphore(
                max_ordered_inflight
                or (worker_count + input_queue.maxsize + publish_queue.maxsize)
            )
            if deterministic_publication or epoch_recipe
            else None
        )
        ordered_publish_queue = (
            _OrderedReferenceQueue(publish_queue, order_by_sequence, order_slots)
            if deterministic_publication
            else publish_queue
        )
        epoch_publish_queue = (
            _EpochPublishQueue(publish_queue, epoch_recipe, consumed_sequence_nos)
            if epoch_recipe
            else None
        )
        stages: dict[str, tuple[str, float, str]] = {}
        sample_timings: dict[int, dict[str, float]] = {}
        unsubmitted_references: dict[str, VllmResponse] = {}

        async def discard_reference(raw):
            await asyncio.to_thread(
                retry_io,
                partial(delete_temporary_result, raw),
                name="Unsubmitted hidden reference cleanup",
                retry_if=lambda exc: True,
            )

        perf_rows: list[dict[str, Any]] = []
        diagnostics = getattr(pool, "diagnostics", None) or ProducerDiagnostics()
        diagnostics.snapshot()  # Exclude model/client initialization from occupancy.
        perf_window_started = time.monotonic()
        peak_publish_queue = 0
        publish_inflight = 0
        peak_publish_inflight = 0
        peak_pending_bytes = 0
        last_published_at = time.monotonic()
        producer_started_at = last_published_at
        max_samples = int(producer_cfg.get("max_samples", 0) or 0)
        # validate_producer_config already parsed the policy; surface it so the
        # (default) skip behaviour is not silent.
        if on_missing_response == "skip":
            logger.warning(
                "Standalone Producer will skip prompt-only rows "
                "(on_missing_response=skip); set on_missing_response=generate to "
                "teacher-target them instead"
            )
        else:
            logger.info(
                "Standalone Producer will generate responses for prompt-only "
                "rows (on_missing_response=generate)"
            )

        def mark_stage(worker: str, stage: str, sample_id: str = "") -> None:
            stages[worker] = (stage, time.monotonic(), sample_id)

        async def monitor_event_loop():
            while True:
                expected = time.monotonic() + 0.1
                await asyncio.sleep(0.1)
                diagnostics.loop_lag(max(0.0, time.monotonic() - expected))

        async def log_heartbeat() -> None:
            last_inputs = 0
            last_published = 0
            last_heartbeat_at = producer_started_at
            while True:
                await asyncio.sleep(_HEARTBEAT_INTERVAL_SECONDS)
                now = time.monotonic()
                elapsed = max(now - last_heartbeat_at, 1e-9)
                oldest = sorted(
                    (
                        (now - started, worker, stage, sample_id)
                        for worker, (stage, started, sample_id) in stages.items()
                    ),
                    reverse=True,
                )[:3]
                logger.info(
                    "Standalone Producer heartbeat state=%s inputs=%s "
                    "published=%s filtered=%s dropped=%s request_failed=%s "
                    "input_rate=%.2f/s "
                    "publish_rate=%.2f/s input_queue=%s/%s publish_queue=%s/%s "
                    "pending_tensor_bytes=%s seconds_since_publish=%.0f stages=%s oldest=%s "
                    "http_inflight=%s loop_lag_max=%.3fs",
                    get_runtime_state() if get_runtime_state is not None else "running",
                    stats.input_count,
                    stats.published_count,
                    stats.filtered_count,
                    stats.dropped_count,
                    stats.request_failed_count,
                    (stats.input_count - last_inputs) / elapsed,
                    (stats.published_count - last_published) / elapsed,
                    input_queue.qsize(),
                    input_queue.maxsize,
                    publish_queue.qsize(),
                    publish_queue.maxsize,
                    stats.pending_bytes,
                    now - last_published_at,
                    dict(Counter(stage for stage, _, _ in stages.values())),
                    [
                        (worker, stage, sample_id, round(age))
                        for age, worker, stage, sample_id in oldest
                    ],
                    diagnostics.http_inflight,
                    diagnostics.snapshot(reset=False)["loop_lag_max"],
                )
                last_inputs = stats.input_count
                last_published = stats.published_count
                last_heartbeat_at = now

        def iter_epoch_requests():
            schedule = epoch_publish_queue.policy.pipeline
            for sequence, sample in schedule.publications(
                consumed_sequence_nos, resume_metadata
            ):
                values = sample["request"]
                yield TokenizedRequest(
                    sequence_no=sequence,
                    sample_id=sample["sample_id"],
                    **{
                        key: torch.tensor(
                            values[key],
                            dtype=torch.float32 if key == "loss_mask" else torch.long,
                        )
                        for key in (
                            "input_ids",
                            "loss_mask",
                            "position_ids",
                            "feature_positions",
                            "draft_position_ids",
                        )
                    },
                    source_metadata=values.get("source_metadata", {}),
                    vllm_prompt_token_ids=tuple(values["vllm_prompt_token_ids"]),
                )

        def iter_requests():
            shuffle = bool(producer_cfg.get("shuffle", False))
            shuffle_seed = int(producer_cfg.get("shuffle_seed", 42))
            source_field = producer_cfg.get("source_proportional_field")
            shuffled_reader: ShuffledJsonlReader | None = None
            if shuffle or source_field is not None:
                # Parquet+shuffle is rejected up front in
                # validate_producer_config; ShuffledInputUnsupportedError here
                # only fires for Parquet content behind a non-Parquet name.
                shuffled_reader = ShuffledJsonlReader(
                    str(producer_cfg["input_path"]),
                    on_error=str(producer_cfg.get("on_error", "skip") or "skip"),
                    max_consecutive_errors=config_int(
                        producer_cfg, "max_consecutive_errors", 20
                    ),
                    parser_strict_roles=bool(
                        producer_cfg.get("parser_strict_roles", False)
                    ),
                    source_field=source_field,
                    stable_source_ids=producer_cfg.get("stable_source_ids", False),
                    max_json_array_bytes=producer_cfg.get("max_json_array_bytes", 0),
                    max_jsonl_line_bytes=producer_cfg.get(
                        "max_jsonl_line_bytes", DEFAULT_MAX_JSONL_LINE_BYTES
                    ),
                    max_indexed_records=producer_cfg.get(
                        "max_indexed_records", DEFAULT_MAX_INDEXED_RECORDS
                    ),
                    verify_indexed_input=producer_cfg.get(
                        "verify_indexed_input", False
                    ),
                )
                logger.info(
                    "Standalone TQ Producer indexed %s JSONL lines for shuffle_seed=%s",
                    shuffled_reader.record_count,
                    shuffle_seed,
                )
            epoch = 0
            source_sequence_no = 0
            render_boundary_cfg = producer_cfg.get("render_boundary", {}) or {}
            render_fn = None
            if bool(render_boundary_cfg.get("enabled", False)):
                endpoints = list(producer_cfg.get("vllm_endpoints") or [])
                if not endpoints:
                    raise ValueError(
                        "render_boundary.enabled requires a vllm_endpoints entry"
                    )
                render_fn = build_render_fn(
                    str(endpoints[0]),
                    timeout=float(render_boundary_cfg.get("timeout", 10.0) or 10.0),
                )
                logger.info(
                    "Standalone Producer using render-boundary loss masks endpoint=%s",
                    endpoints[0],
                )
            while True:
                scanned_count = 0
                considered_count = 0
                produced_count = 0
                if shuffled_reader is not None:
                    # Deterministic per-epoch permutation (seed + epoch), so a
                    # resumed run replays the same order and the consumed
                    # sequence set stays aligned across restarts. Uses the
                    # speculators RNG recipe (NumPy default_rng(seed + epoch)
                    # .permutation, cf. distributed_batch_sampler) so the same
                    # seed produces the same order there and here.
                    if source_field is not None:
                        record_order = shuffled_reader.source_proportional_order(
                            seed=shuffle_seed + epoch if shuffle else None
                        )
                    else:
                        record_order = np.random.default_rng(
                            shuffle_seed + epoch
                        ).permutation(shuffled_reader.record_count)
                    record_iter = shuffled_reader.iter_records(record_order)
                else:
                    record_iter = iter_input_records(
                        str(producer_cfg["input_path"]),
                        max_json_array_bytes=producer_cfg.get(
                            "max_json_array_bytes", 0
                        ),
                        max_jsonl_line_bytes=producer_cfg.get(
                            "max_jsonl_line_bytes", DEFAULT_MAX_JSONL_LINE_BYTES
                        ),
                        on_error=str(producer_cfg.get("on_error", "skip") or "skip"),
                        max_consecutive_errors=config_int(
                            producer_cfg, "max_consecutive_errors", 20
                        ),
                        parser_strict_roles=bool(
                            producer_cfg.get("parser_strict_roles", False)
                        ),
                    )
                for source_record in record_iter:
                    sequence_no = source_sequence_no
                    source_sequence_no += 1
                    scanned_count += 1
                    if sequence_no in consumed_sequence_nos and not producer_cfg.get(
                        "source_route_wave_samples", 0
                    ):
                        # Already consumed by a previous run; not a filtered row.
                        continue
                    considered_count += 1
                    # iter_input_records restarts sequence_no at zero on every
                    # pass. TQ keys require a run-global sequence number so a
                    # repeated sample never overwrites an earlier pending copy.
                    record = replace(source_record, sequence_no=sequence_no)
                    try:
                        if record.response is None:
                            if on_missing_response == "skip":
                                raise SampleFilteredError(
                                    f"Producer sample {record.sample_id!r} has no "
                                    "assistant response; skipping "
                                    "(on_missing_response=skip)"
                                )
                            request = prepare_generation_request(
                                record, tokenizer, producer_cfg
                            )
                        elif render_fn is not None:
                            try:
                                request = tokenize_record_with_render_boundary(
                                    record, tokenizer, producer_cfg, render_fn
                                )
                            except SampleFilteredError:
                                raise
                            except RenderRouteError:
                                # A missing/misconfigured render route cannot be
                                # fixed per row; falling back would silently
                                # change tokenization semantics.
                                raise
                            except RenderRequestError as exc:
                                # Do not fall back to the local tokenizer; let
                                # the configured row policy decide whether to skip.
                                if (
                                    str(producer_cfg.get("on_error", "skip") or "skip")
                                    == "raise"
                                ):
                                    raise
                                raise SampleFilteredError(str(exc)) from exc
                            except Exception as exc:  # noqa: BLE001 - fall back locally
                                logger.warning(
                                    "Render-boundary tokenization failed for %s (%s); "
                                    "falling back to the local tokenizer",
                                    record.sample_id,
                                    exc,
                                )
                                request = tokenize_record(
                                    record, tokenizer, producer_cfg
                                )
                        else:
                            request = tokenize_record(record, tokenizer, producer_cfg)
                    except SampleFilteredError as exc:
                        stats.filtered_count += 1
                        logger.warning(
                            "Standalone Producer filtered sample "
                            "sequence_no=%s sample_id=%s filtered=%s reason=%s",
                            sequence_no,
                            record.sample_id,
                            stats.filtered_count,
                            exc,
                        )
                        continue
                    produced_count += 1
                    yield request
                if scanned_count == 0:
                    raise ValueError("Standalone Producer input contains no samples")
                if (
                    produced_count == 0
                    and considered_count == scanned_count
                    and max_samples > 0
                ):
                    # Only a complete unskipped epoch proves every row is filtered.
                    # Previously consumed rows may become usable in the next epoch.
                    raise ValueError(
                        "Standalone Producer filtered every newly considered "
                        f"sample (scanned={scanned_count}, "
                        f"resumed={scanned_count - considered_count}) but still "
                        f"needs max_samples={max_samples}; refusing to rescan "
                        "the input forever"
                    )
                if max_samples <= 0:
                    return
                epoch += 1
                logger.info(
                    "Standalone Producer restarting input epoch=%s attempts=%s "
                    "target_published=%s",
                    epoch,
                    stats.input_count,
                    max_samples,
                )

        requests = iter(iter_epoch_requests() if epoch_recipe else iter_requests())
        if producer_cfg.get("source_route_wave_samples", 0):
            from verl_speco.producer.source_routing import iter_source_route_waves

            requests = iter_source_route_waves(
                requests,
                wave_samples=producer_cfg["source_route_wave_samples"],
                endpoints=list(producer_cfg.get("vllm_endpoints") or []),
                max_samples=producer_cfg.get("source_route_max_samples", 64),
                max_tokens=producer_cfg.get("source_route_max_tokens", 1048576),
                max_sequence_tokens=producer_cfg.get(
                    "source_route_max_sequence_tokens", 65536
                ),
                consumed=consumed_sequence_nos,
            )
        # Tokenization (and the synchronous vLLM /render calls it can make when
        # render-boundary is enabled) runs inside this generator. Advance it on a
        # worker thread so a slow render never blocks the event loop, which also
        # drives the other workers, the publisher and the heartbeat.
        request_generation_lock = asyncio.Lock()

        def next_request() -> Any:
            input_started = time.monotonic()
            try:
                request = next(requests)
            except StopIteration:
                # ``StopIteration`` cannot be raised across the thread/future
                # boundary used by ``asyncio.to_thread``; signal exhaustion
                # with a sentinel instead.
                return _INPUT_DONE
            sample_timings[int(request.sequence_no)] = {
                "e2e_started": input_started,
                "input_prepare": time.monotonic() - input_started,
            }
            stats.input_count += 1
            if _should_log_sample_progress(stats.input_count):
                logger.info(
                    "Standalone Producer queued input count=%s sample_id=%s",
                    stats.input_count,
                    request.sample_id,
                )
            return request

        async def next_request_async(*, acquire_slot: bool = True) -> Any:
            nonlocal next_admission_order
            started = time.monotonic()
            async with request_generation_lock:
                request = await asyncio.to_thread(next_request)
                if request is not _INPUT_DONE and (
                    deterministic_publication or epoch_recipe
                ):
                    order_by_sequence[int(request.sequence_no)] = next_admission_order
                    next_admission_order += 1
            if (
                request is not _INPUT_DONE
                and acquire_slot
                and acquire_reference_slot is not None
            ):
                # FIFO admission prevents starving the next ordered publication.
                await acquire_reference_slot(request)
            if request is not _INPUT_DONE:
                timing = sample_timings[int(request.sequence_no)]
                timing["input_dispatch"] = max(
                    0.0, time.monotonic() - started - timing["input_prepare"]
                )
            return request

        async def read_inputs() -> None:
            initial_count = 0
            while max_samples <= 0 or initial_count < max_samples:
                if order_slots is not None:
                    await order_slots.acquire()
                try:
                    request = await next_request_async()
                except BaseException:
                    if order_slots is not None:
                        order_slots.release()
                    raise
                if request is _INPUT_DONE:
                    if order_slots is not None:
                        order_slots.release()
                    break
                mark_stage("input", "input_queue_put", request.sample_id)
                sample_timings[int(request.sequence_no)]["input_queue_started"] = (
                    time.monotonic()
                )
                await input_queue.put(request)
                initial_count += 1
            for _ in range(worker_count):
                await input_queue.put(_INPUT_DONE)
            logger.info(
                "Standalone Producer input exhausted total=%s", stats.input_count
            )
            stages.pop("input", None)

        consecutive_replacements = 0
        consecutive_epoch_failures = 0

        async def next_replacement(
            *,
            cause: BaseException | None = None,
            transfer_from: Any | None = None,
            ordered_filtered: bool = False,
        ) -> TokenizedRequest | GenerationRequest | None:
            """Count a dropped sample and return the next replacement request.

            Enforces the consecutive-replacement circuit breaker so a systemic
            outage (a persistently failing endpoint, or every sample filtered
            after generation) aborts instead of looping forever over
            replacements. Returns None in unbounded mode (max_samples <= 0).
            """
            nonlocal consecutive_replacements
            if epoch_recipe or (deterministic_publication and not ordered_filtered):
                raise RuntimeError(
                    "Ordered publication cannot replace a failed request; restart from the last checkpoint"
                ) from cause
            consecutive_replacements += 1
            if (
                max_samples > 0
                and consecutive_replacements > max_consecutive_feature_drops
            ):
                message = (
                    "Standalone Producer exceeded "
                    f"max_consecutive_feature_drops={max_consecutive_feature_drops} "
                    "consecutive replacements without a successful feature "
                    "conversion; aborting instead of requesting replacement "
                    "samples forever"
                )
                if cause is not None:
                    raise RuntimeError(message) from cause
                raise RuntimeError(message)
            if max_samples <= 0:
                if transfer_from is not None:
                    assert release_unpublished_slot is not None
                    await release_unpublished_slot(transfer_from)
                return None
            replacement = await next_request_async(acquire_slot=transfer_from is None)
            # Bounded-mode generators never terminate, so this guard is only
            # defensive; in unbounded mode we returned None above.
            if replacement is _INPUT_DONE:
                if transfer_from is not None:
                    assert release_unpublished_slot is not None
                    await release_unpublished_slot(transfer_from)
                return None
            if transfer_from is not None:
                assert transfer_unpublished_slot is not None
                await transfer_unpublished_slot(transfer_from, replacement)
            logger.info(
                "Standalone Producer requesting replacement sample "
                "sequence_no=%s sample_id=%s",
                replacement.sequence_no,
                replacement.sample_id,
            )
            return replacement

        def account_request_failure(
            request: Any, exc: BaseException, *, stage: str
        ) -> None:
            """Count and log a sample dropped after a terminal vLLM request failure.

            The client pool already retries transient errors with endpoint
            failover; reaching here means those retries were exhausted. Dropping
            the sample keeps the producer (and therefore training) alive instead
            of tearing down the whole run over one unrecoverable request.
            """
            stats.request_failed_count += 1
            sample_timings.pop(int(request.sequence_no), None)
            logger.error(
                "Standalone Producer dropped sample after vLLM %s failure "
                "sequence_no=%s sample_id=%s failed=%s",
                stage,
                request.sequence_no,
                request.sample_id,
                stats.request_failed_count,
                exc_info=exc,
            )

        async def request_worker() -> None:
            nonlocal peak_pending_bytes, peak_publish_queue, consecutive_replacements
            nonlocal consecutive_epoch_failures
            current = asyncio.current_task()
            worker = current.get_name() if current is not None else "request-unknown"
            replacement_request = None
            while True:
                if replacement_request is None:
                    mark_stage(worker, "input_queue_get")
                    input_wait_started = time.monotonic()
                    request = await input_queue.get()
                    input_get_wait = time.monotonic() - input_wait_started
                else:
                    request = replacement_request
                    replacement_request = None
                    input_get_wait = 0.0
                if request is _INPUT_DONE:
                    stages.pop(worker, None)
                    return
                timing = sample_timings[int(request.sequence_no)]
                timing["input_get_wait"] = input_get_wait
                now = time.monotonic()
                input_queue_started = timing.pop("input_queue_started", now)
                timing["input_queue"] = now - input_queue_started
                if before_request is not None:
                    scheduler_wait_started = time.monotonic()
                    if (
                        get_runtime_state is not None
                        and get_runtime_state() == "paused"
                    ):
                        mark_stage(worker, "scheduler_paused", request.sample_id)
                    await before_request()
                    timing["scheduler_wait"] = time.monotonic() - scheduler_wait_started
                mark_stage(worker, "publish_capacity", request.sample_id)
                capacity_started = time.monotonic()
                # The scheduled Ray path applies high/low-watermark control in
                # the Driver. Keep legacy polling only for the subprocess path.
                if before_request is None and on_references is None:
                    await _wait_for_pending_capacity(
                        transport,
                        run_id,
                        max_pending_samples=int(producer_cfg["max_pending_samples"]),
                        poll_interval=float(
                            producer_cfg["pending_poll_interval_seconds"]
                        ),
                    )
                timing["publish_capacity"] = time.monotonic() - capacity_started
                if _should_log_sample_progress(int(request.sequence_no) + 1):
                    logger.info(
                        "Standalone Producer requesting vLLM sequence_no=%s "
                        "sample_id=%s mode=%s",
                        request.sequence_no,
                        request.sample_id,
                        "generate_then_prefill"
                        if isinstance(request, GenerationRequest)
                        else "prefill",
                    )
                if isinstance(request, GenerationRequest):
                    mark_stage(worker, "vllm_generate", request.sample_id)
                    generate_started = time.monotonic()
                    try:
                        generated = await (
                            _finish_reference_io(
                                pool.generate_reference(request),
                                discard=discard_reference,
                                should_drain=should_drain,
                            )
                            if hidden_references
                            else pool.generate(request)
                        )
                    except Exception as exc:  # noqa: BLE001 - keep the producer alive
                        timing["generate"] = time.monotonic() - generate_started
                        account_request_failure(request, exc, stage="generate")
                        if acquire_reference_slot is not None:
                            raise RuntimeError(
                                "Reference generation failed; execution slot retained"
                            ) from exc
                        replacement_request = await next_replacement(cause=exc)
                        continue
                    timing["generate"] = time.monotonic() - generate_started
                    generated_deleted = False
                    try:
                        try:
                            generation_request = request
                            request = prepare_generated_prefill_request(
                                request,
                                generated.generated_token_ids,
                                producer_cfg,
                            )
                            request = replace(
                                request,
                                source_route=generation_request.source_route,
                                source_plan_sha256=generation_request.source_plan_sha256,
                            )
                        except SampleFilteredError as exc:
                            stats.filtered_count += 1
                            sample_timings.pop(int(request.sequence_no), None)
                            logger.warning(
                                "Standalone Producer filtered generated sample "
                                "sequence_no=%s sample_id=%s filtered=%s reason=%s",
                                request.sequence_no,
                                request.sample_id,
                                stats.filtered_count,
                                exc,
                            )
                            if (
                                acquire_reference_slot is not None
                                or deterministic_publication
                            ):
                                await asyncio.to_thread(
                                    retry_io,
                                    partial(delete_temporary_result, generated),
                                    name="Filtered generated reference cleanup",
                                    retry_if=lambda error: True,
                                )
                                generated_deleted = True
                            if deterministic_publication:
                                # A replacement inherits the filtered request's order slot.
                                await publish_queue.put(
                                    _SkippedReference(
                                        int(request.sequence_no),
                                        release_slot=max_samples <= 0,
                                    )
                                )
                            replacement_request = await next_replacement(
                                cause=exc,
                                transfer_from=request
                                if acquire_reference_slot is not None
                                else None,
                                ordered_filtered=deterministic_publication,
                            )
                            continue
                    finally:
                        # The generation request may still produce a prompt-only
                        # connector file. It is not the training payload; the
                        # following full-sequence prefill produces that payload.
                        if not generated_deleted:
                            if acquire_reference_slot is not None:
                                # Reusing a slot while its generation payload remains
                                # allocated would invalidate the admission bound.
                                await _finish_reference_io(
                                    discard_reference(generated),
                                    should_drain=should_drain,
                                )
                            else:
                                await _delete_result_best_effort(generated)
                mark_stage(worker, "vllm_prefill", request.sample_id)
                prefill_started = time.monotonic()
                try:
                    raw = await (
                        _finish_reference_io(
                            pool.prefill_reference(request),
                            discard=discard_reference,
                            should_drain=should_drain,
                        )
                        if hidden_references
                        else pool.prefill(request)
                    )
                except Exception as exc:  # noqa: BLE001 - keep the producer alive
                    timing["prefill"] = time.monotonic() - prefill_started
                    account_request_failure(request, exc, stage="prefill")
                    if epoch_recipe:
                        consecutive_epoch_failures += 1
                        if (
                            consecutive_epoch_failures
                            >= max_consecutive_feature_drops
                            > 0
                        ):
                            raise RuntimeError(
                                "Epoch feature generation exceeded consecutive failure limit "
                                f"{max_consecutive_feature_drops}"
                            ) from exc
                        # Publish an explicit terminal outcome for this occurrence.
                        # Keeping its key lets scheduler/resume count the planned batch
                        # without replacing it with a different dataset sample.
                        raw = VllmResponse(
                            f".speco-unavailable-{run_id}-{request.sequence_no}",
                            "unavailable",
                        )
                        tag = _reference_tag(
                            request, raw, feature_contract, run_id, tq_cfg
                        )
                        tag["sample_unavailable"] = True
                        tag["failure_reason"] = str(exc)[:1024]
                        tag["epoch_context_limit"] = epoch_recipe["context_limit"]
                        tag["request"]["loss_mask"] = [0] * len(
                            tag["request"]["input_ids"]
                        )
                        now = time.monotonic()
                        timing.update(
                            reference_ready_at=now,
                            reference_enqueued_at=now,
                            publish_queue_started=now,
                        )
                        await publish_queue.put(
                            PreparedFeature(
                                request=request,
                                raw=raw,
                                sample=None,
                                metadata=_sample_metadata(
                                    request, None, feature_contract, run_id, tq_cfg
                                ),
                                timing=timing,
                                reference_tag=tag,
                            )
                        )
                        continue
                    if acquire_reference_slot is not None:
                        raise RuntimeError(
                            "Reference prefill failed; execution slot retained"
                        ) from exc
                    replacement_request = await next_replacement(cause=exc)
                    continue
                consecutive_epoch_failures = 0
                reference_ready_at = time.monotonic()
                timing["prefill"] = reference_ready_at - prefill_started
                timing.update(
                    (f"prefill_{key}", value) for key, value in raw.timings.items()
                )
                timing["reference_ready_at"] = reference_ready_at
                if algorithm == "LILICORR" and not raw.is_handle:
                    path = (
                        raw.hidden_states_path
                        if isinstance(raw, VllmResponse)
                        else raw.temporary_path
                    )
                    if path:
                        try:
                            await asyncio.to_thread(
                                _validate_lilicorr_capture_layers,
                                path,
                                feature_contract,
                            )
                        except (OSError, ValueError):
                            await _delete_result_best_effort(raw)
                            raise
                if hidden_references:
                    reference = _as_vllm_reference(raw)
                    unsubmitted_references[reference.reference] = reference
                stats.pending_bytes += int(getattr(raw, "byte_size", 0))
                peak_pending_bytes = max(peak_pending_bytes, stats.pending_bytes)
                try:
                    sample = None
                    if not hidden_references:
                        mark_stage(worker, "feature_conversion", request.sample_id)
                        feature_slot_started = time.monotonic()
                        async with feature_slots:
                            timing["feature_slot"] = (
                                time.monotonic() - feature_slot_started
                            )
                            conversion_started = time.monotonic()
                            sample = await event_loop.run_in_executor(
                                feature_executor,
                                partial(
                                    feature_from_vllm_payload,
                                    raw,
                                    request,
                                    feature_contract,
                                    final_norm=final_norm,
                                ),
                            )
                            timing["conversion"] = time.monotonic() - conversion_started
                except HiddenStateAlignmentError as exc:
                    stats.dropped_count += 1
                    stats.pending_bytes = max(
                        stats.pending_bytes - int(getattr(raw, "byte_size", 0)), 0
                    )
                    await _delete_result_best_effort(raw)
                    sample_timings.pop(int(request.sequence_no), None)
                    logger.warning(
                        "Standalone Producer dropped misaligned sample "
                        "sequence_no=%s sample_id=%s dropped=%s reason=%s",
                        request.sequence_no,
                        request.sample_id,
                        stats.dropped_count,
                        exc,
                    )
                    replacement_request = await next_replacement(cause=exc)
                    continue
                # A successful feature conversion resets the replacement breaker.
                consecutive_replacements = 0
                mark_stage(worker, "publish_queue_put", request.sample_id)
                timing["publish_queue_started"] = time.monotonic()
                enqueue_started = time.monotonic()
                metadata_started = time.monotonic()
                reference_tag = (
                    _reference_tag(request, raw, feature_contract, run_id, tq_cfg)
                    if hidden_references
                    else None
                )
                if epoch_recipe and reference_tag is not None:
                    reference_tag["epoch_context_limit"] = epoch_recipe["context_limit"]
                    reference_tag["epoch_feature_recovery"] = {
                        "retries": generation_validation_retries,
                        "max_consecutive_failures": max_consecutive_feature_drops,
                    }
                prepared = PreparedFeature(
                    request=request,
                    raw=raw,
                    sample=sample,
                    metadata=_sample_metadata(
                        request, sample, feature_contract, run_id, tq_cfg
                    ),
                    timing=timing,
                    reference_tag=reference_tag,
                )
                timing["metadata_build"] = time.monotonic() - metadata_started
                put_started = time.monotonic()
                await publish_queue.put(prepared)
                timing["reference_enqueued_at"] = time.monotonic()
                timing["publish_enqueue"] = (
                    timing["reference_enqueued_at"] - put_started
                )
                timing["publish_queue_wait"] = time.monotonic() - enqueue_started
                peak_publish_queue = max(peak_publish_queue, publish_queue.qsize())

        def log_perf_window(*, force: bool = False) -> dict[str, float] | None:
            nonlocal perf_window_started, peak_publish_queue
            nonlocal peak_publish_inflight, peak_pending_bytes
            if not perf_rows or (not force and len(perf_rows) < _PERF_WINDOW_SAMPLES):
                return None
            now = time.monotonic()
            window = max(now - perf_window_started, 1e-9)
            tracking_metrics = producer_window_metrics(perf_rows, window)
            if on_references is not None:
                logger.info(
                    "Standalone Producer metadata samples=%s batch_size_avg=%.2f "
                    "submit_avg=%.3fs enqueue_wait_avg=%.3fs "
                    "build_avg=%.3fs enqueue_block_avg=%.3fs residence_avg=%.3fs "
                    "batch_wait_avg=%.3fs latest_ready_delay_avg=%.3fs full_sample_frac=%.3f",
                    len(perf_rows),
                    tracking_metrics["producer/metadata_batch_size"],
                    tracking_metrics["producer/metadata_submit_time"],
                    tracking_metrics["producer/publish_queue_wait_time"],
                    *[
                        sum(_timing_value(row["timing"], key) for row in perf_rows)
                        / len(perf_rows)
                        for key in (
                            "metadata_build",
                            "publish_enqueue",
                            "publish_residence",
                            "publish_batch_wait",
                            "metadata_ready_delay",
                            "metadata_full_batch",
                        )
                    ],
                )
            timing_names = (
                "e2e",
                "input_prepare",
                "input_queue",
                "scheduler_wait",
                "publish_capacity",
                "generate",
                "prefill",
                "feature_slot",
                "conversion",
                "publish_queue",
                "publish_encode",
                "publish_transport",
                "publish_retry_wait",
                "temp_cleanup",
                "active",
                "backpressure",
            )
            averages = {
                name: sum(_timing_value(row["timing"], name) for row in perf_rows)
                / len(perf_rows)
                for name in timing_names
            }
            e2e = [_timing_value(row["timing"], "e2e") for row in perf_rows]
            transport_times = [
                _timing_value(row["timing"], "publish_transport") for row in perf_rows
            ]
            total_mb = sum(float(row["mb"]) for row in perf_rows)
            diagnostic_window = diagnostics.snapshot()
            diagnostic_text = " ".join(
                f"{key}={value:.4f}" for key, value in diagnostic_window.items()
            )
            diagnostic_text += " " + " ".join(
                f"{key}_avg={sum(_timing_value(row['timing'], key) for row in perf_rows) / len(perf_rows):.4f}s"
                for key in (
                    "input_dispatch",
                    "input_get_wait",
                    "prefill_global_wait",
                    "prefill_endpoint_wait",
                    "prefill_http",
                    "prefill_retry_backoff",
                )
            )
            tracking_metrics.update(
                (f"producer/{key}", float(value))
                for key, value in diagnostic_window.items()
            )
            logger.info(
                "Standalone Producer perf samples=%s window=%.3fs rate=%.2f/s "
                "e2e_avg=%.3fs e2e_p95=%.3fs e2e_max=%.3fs "
                "input_prepare_avg=%.3fs input_queue_avg=%.3fs "
                "scheduler_wait_avg=%.3fs publish_capacity_avg=%.3fs "
                "generate_avg=%.3fs prefill_avg=%.3fs "
                "feature_slot_avg=%.3fs conversion_avg=%.3fs "
                "publish_queue_avg=%.3fs publish_encode_avg=%.3fs "
                "publish_transport_avg=%.3fs publish_transport_p95=%.3fs "
                "publish_transport_max=%.3fs temp_cleanup_avg=%.3fs "
                "publish_retry_wait_avg=%.3fs publish_retried_samples=%s "
                "active_avg=%.3fs backpressure_avg=%.3fs tensor_payload_mb=%.2f "
                "tensor_payload_mb_per_second=%.2f tensor_payload_mb_per_transport_second=%.2f "
                "prefill_tokens=%s prefill_tokens_per_second=%.2f "
                "publish_queue_peak=%s "
                "publish_inflight_peak=%s pending_tensor_mb_peak=%.2f %s",
                len(perf_rows),
                window,
                len(perf_rows) / window,
                sum(e2e) / len(e2e),
                _percentile(e2e, 0.95),
                max(e2e),
                averages["input_prepare"],
                averages["input_queue"],
                averages["scheduler_wait"],
                averages["publish_capacity"],
                averages["generate"],
                averages["prefill"],
                averages["feature_slot"],
                averages["conversion"],
                averages["publish_queue"],
                averages["publish_encode"],
                averages["publish_transport"],
                _percentile(transport_times, 0.95),
                max(transport_times),
                averages["temp_cleanup"],
                averages["publish_retry_wait"],
                sum(
                    1
                    for row in perf_rows
                    if _timing_value(row["timing"], "publish_attempts") > 1
                ),
                averages["active"],
                averages["backpressure"],
                total_mb,
                total_mb / window,
                total_mb / max(sum(transport_times), 1e-9),
                sum(int(row["prompt_tokens"]) for row in perf_rows),
                sum(int(row["prompt_tokens"]) for row in perf_rows) / window,
                peak_publish_queue,
                peak_publish_inflight,
                peak_pending_bytes / (1024 * 1024),
                diagnostic_text,
            )
            ordered_by_sequence = sorted(
                perf_rows, key=lambda row: int(row["sequence_no"])
            )
            middle_index = max((len(ordered_by_sequence) // 2) - 1, 0)
            middle = ordered_by_sequence[middle_index : middle_index + 2]
            slowest_e2e = sorted(
                perf_rows,
                key=lambda row: _timing_value(row["timing"], "e2e"),
                reverse=True,
            )[:2]
            slowest_transport = sorted(
                perf_rows,
                key=lambda row: _timing_value(row["timing"], "publish_transport"),
                reverse=True,
            )[:2]
            logger.info(
                "Standalone Producer perf middle samples: %s",
                " | ".join(_format_perf_sample(row) for row in middle),
            )
            logger.info(
                "Standalone Producer perf slowest e2e samples: %s",
                " | ".join(_format_perf_sample(row) for row in slowest_e2e),
            )
            logger.info(
                "Standalone Producer perf slowest transport samples: %s",
                " | ".join(_format_perf_sample(row) for row in slowest_transport),
            )
            perf_rows.clear()
            perf_window_started = now
            peak_publish_queue = publish_queue.qsize()
            peak_publish_inflight = publish_inflight
            peak_pending_bytes = stats.pending_bytes
            return tracking_metrics

        async def publish_results() -> None:
            nonlocal last_published_at, publish_inflight, peak_publish_inflight
            current = asyncio.current_task()
            worker = current.get_name() if current is not None else "publisher-unknown"
            buffered: deque[PreparedFeature] = deque()
            ending = False
            while True:
                mark_stage(worker, "publish_queue_get")
                if on_references is not None and not buffered:
                    if ending:
                        stages.pop(worker, None)
                        return
                    if epoch_publish_queue is not None:
                        batch = await epoch_publish_queue.get_batch()
                        if batch is None:
                            stages.pop(worker, None)
                            return
                        first = batch[0]
                        for item in batch:
                            item.timing["publisher_dequeued_at"] = time.monotonic()
                    else:
                        first = await ordered_publish_queue.get()
                        if first is _PUBLISH_DONE:
                            stages.pop(worker, None)
                            return
                        batch, ending = await _collect_reference_batch(
                            ordered_publish_queue,
                            first,
                            reference_batch_size,
                            on_dequeue=lambda item: item.timing.update(
                                publisher_dequeued_at=time.monotonic()
                            ),
                        )
                    buffered.extend(batch)
                    entries = []
                    for item in buffered:
                        if item.reference_tag is None:
                            raise ValueError(
                                "Ray reference publication requires hidden reference metadata"
                            )
                        entries.append(
                            {
                                "key": make_sample_key(item.metadata),
                                "tag": item.reference_tag,
                            }
                        )
                    submitted_at = time.monotonic()
                    latest_ready_at = max(
                        item.timing["reference_ready_at"] for item in buffered
                    )
                    for item in buffered:
                        item.timing["publish_residence"] = (
                            item.timing["publisher_dequeued_at"]
                            - item.timing["reference_enqueued_at"]
                        )
                        item.timing["publish_batch_wait"] = (
                            submitted_at - item.timing["publisher_dequeued_at"]
                        )
                        item.timing["metadata_ready_delay"] = (
                            submitted_at - latest_ready_at
                        )
                        item.timing["metadata_full_batch"] = float(
                            len(entries) == reference_batch_size
                        )
                        # Queue residence includes batching, but ends before the RPC.
                        item.timing["publish_queue"] = submitted_at - item.timing.pop(
                            "publish_queue_started"
                        )
                    mark_stage(worker, "metadata_submit", first.request.sample_id)
                    publish_inflight += 1
                    peak_publish_inflight = max(peak_publish_inflight, publish_inflight)

                    async def submit_references():
                        unpublished = set()
                        try:
                            result = await on_references(entries)
                            unpublished.update(
                                (result or {}).get("unsubmitted_keys", ())
                            )
                            return result
                        finally:
                            # Unknown delivery belongs to the Driver. Keep only
                            # explicitly rejected payloads for local cleanup.
                            for item, entry in zip(buffered, entries, strict=True):
                                if entry["key"] not in unpublished:
                                    unsubmitted_references.pop(
                                        _as_vllm_reference(item.raw).reference, None
                                    )

                    try:
                        publication = await _finish_reference_io(
                            submit_references(), should_drain=should_drain
                        )
                        if publication and publication.get("unsubmitted_keys"):
                            return
                        for item in buffered:
                            if order_slots is not None:
                                del order_by_sequence[int(item.request.sequence_no)]
                                order_slots.release()
                    except BaseException:
                        logger.warning(
                            "Preserving %s references after uncertain metadata delivery; "
                            "reclaim only after remote readers are fenced",
                            len(entries),
                        )
                        raise
                    finally:
                        publish_inflight -= 1
                    published_at = time.monotonic()
                    publication = publication or {}
                    for item in buffered:
                        item.timing.update(
                            {
                                "publish_encode": 0.0,
                                "publish_transport": float(
                                    publication.get(
                                        "transport_seconds", published_at - submitted_at
                                    )
                                ),
                                "publish_retry_wait": float(
                                    publication.get("retry_wait_seconds", 0.0)
                                ),
                                "publish_attempts": float(
                                    publication.get("attempts", 1)
                                ),
                                "metadata_batch_size": float(len(entries)),
                                "metadata_submit": published_at - submitted_at,
                                "temp_cleanup": 0.0,
                                "e2e": published_at - item.timing.pop("e2e_started"),
                            }
                        )
                    if published_at - submitted_at >= 30:
                        logger.warning(
                            "Standalone Producer slow metadata submit samples=%s elapsed=%.1fs",
                            len(entries),
                            published_at - submitted_at,
                        )
                result = (
                    buffered.popleft()
                    if on_references is not None
                    else await publish_queue.get()
                )
                if result is _PUBLISH_DONE:
                    stages.pop(worker, None)
                    return
                if on_references is None:
                    result.timing["publish_queue"] = (
                        time.monotonic() - result.timing.pop("publish_queue_started")
                    )
                mark_stage(
                    worker,
                    "publish_accounting"
                    if on_references is not None
                    else "publish_submit",
                    result.request.sample_id,
                )
                put_started = time.monotonic()
                publish_inflight += 1
                peak_publish_inflight = max(peak_publish_inflight, publish_inflight)
                try:
                    if on_references is not None:
                        encode_seconds = cleanup_seconds = retry_wait_seconds = 0.0
                        transport_seconds = result.timing["publish_transport"]
                        retry_wait_seconds = result.timing["publish_retry_wait"]
                        attempts = int(result.timing["publish_attempts"])
                    else:
                        (
                            _,
                            encode_seconds,
                            transport_seconds,
                            cleanup_seconds,
                            attempts,
                            retry_wait_seconds,
                        ) = await publish_one(
                            result,
                            transport,
                            executor=publish_executor,
                            max_attempts=int(
                                producer_cfg.get("publish_max_attempts", 3)
                            ),
                            retry_backoff_seconds=float(
                                producer_cfg.get("publish_retry_backoff_seconds", 0.5)
                            ),
                        )
                finally:
                    publish_inflight -= 1
                put_elapsed = time.monotonic() - put_started
                result.timing["publish_encode"] = encode_seconds
                result.timing["publish_transport"] = transport_seconds
                result.timing["publish_attempts"] = float(attempts)
                result.timing["publish_retry_wait"] = retry_wait_seconds
                result.timing["temp_cleanup"] = cleanup_seconds
                if on_references is None:
                    result.timing["e2e"] = time.monotonic() - result.timing.pop(
                        "e2e_started"
                    )
                result.timing["active"] = sum(
                    _timing_value(result.timing, name)
                    for name in (
                        "input_prepare",
                        "generate",
                        "prefill",
                        "conversion",
                        "publish_encode",
                        "publish_transport",
                        "temp_cleanup",
                    )
                )
                result.timing["backpressure"] = sum(
                    _timing_value(result.timing, name)
                    for name in (
                        "input_queue",
                        "scheduler_wait",
                        "publish_capacity",
                        "feature_slot",
                        "publish_queue",
                        "publish_retry_wait",
                    )
                )
                if put_elapsed >= 30:
                    logger.warning(
                        "Standalone Producer slow publish sample_id=%s elapsed=%.1fs",
                        result.request.sample_id,
                        put_elapsed,
                    )
                if hidden_references:
                    unsubmitted_references.pop(
                        _as_vllm_reference(result.raw).reference, None
                    )
                stats.published_count += 1
                last_published_at = time.monotonic()
                if _should_log_sample_progress(stats.published_count):
                    logger.info(
                        "Standalone Producer published count=%s sequence_no=%s "
                        "sample_id=%s",
                        stats.published_count,
                        result.request.sequence_no,
                        result.request.sample_id,
                    )
                stats.pending_bytes = max(
                    stats.pending_bytes - int(getattr(result.raw, "byte_size", 0)), 0
                )
                sample_timings.pop(int(result.request.sequence_no), None)
                perf_rows.append(
                    {
                        "sample_id": result.request.sample_id,
                        "sequence_no": result.request.sequence_no,
                        "endpoint": result.raw.endpoint_url,
                        "prompt_tokens": len(result.request.prompt_token_ids),
                        "generated_tokens": len(result.raw.generated_token_ids),
                        "mb": _sample_bytes(result.sample) / (1024 * 1024),
                        "timing": result.timing,
                    }
                )
                window_metrics = log_perf_window()
                published_total = stats.published_count
                if window_metrics is not None and on_metrics is not None:
                    await on_metrics(published_total, window_metrics)
                if on_published is not None:
                    await on_published(result.request.sequence_no)

        request_tasks = [
            asyncio.create_task(request_worker(), name=f"request-{index}")
            for index in range(worker_count)
        ]

        async def finish_requests() -> None:
            await asyncio.gather(*request_tasks)
            for _ in range(publish_workers):
                await publish_queue.put(_PUBLISH_DONE)

        tasks = [asyncio.create_task(read_inputs(), name="input")]
        tasks.append(asyncio.create_task(finish_requests(), name="request-coordinator"))
        tasks.extend(
            asyncio.create_task(publish_results(), name=f"publisher-{index}")
            for index in range(publish_workers)
        )
        heartbeat = asyncio.create_task(log_heartbeat(), name="producer-heartbeat")
        loop_monitor = asyncio.create_task(
            monitor_event_loop(), name="producer-loop-monitor"
        )
        try:
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_EXCEPTION
            )
            failure_task = next(
                (task for task in done if task.exception() is not None), None
            )
            failure_error = (
                failure_task.exception() if failure_task is not None else None
            )
            if failure_task is not None and failure_error is not None:
                stats.failed_count += 1
                logger.error(
                    "Standalone Producer task failed task=%s stages=%s "
                    "input_queue=%s publish_queue=%s",
                    failure_task.get_name(),
                    stages,
                    input_queue.qsize(),
                    publish_queue.qsize(),
                    exc_info=(
                        type(failure_error),
                        failure_error,
                        failure_error.__traceback__,
                    ),
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                raise failure_error
            await asyncio.gather(*pending)
        finally:
            # Stop publishers before flushing so cancellation cannot race with
            # late appends or leave request tasks writing into a closed client.
            for task in [*tasks, *request_tasks]:
                if not task.done():
                    task.cancel()
            outcomes = await asyncio.gather(
                *tasks, *request_tasks, return_exceptions=True
            )
            cleanup_error = next(
                (item for item in outcomes if isinstance(item, Exception)), None
            )
            for raw in unsubmitted_references.values():
                try:
                    await discard_reference(raw)
                except Exception as error:
                    if cleanup_error is None:
                        cleanup_error = error
                    logger.exception(
                        "Failed to release unsubmitted hidden reference %s",
                        raw.reference,
                    )
            unsubmitted_references.clear()
            window_metrics = log_perf_window(force=True)
            if window_metrics is not None and on_metrics is not None:
                await on_metrics(stats.published_count, window_metrics)
            heartbeat.cancel()
            loop_monitor.cancel()
            await asyncio.gather(heartbeat, loop_monitor, return_exceptions=True)
            if cleanup_error is not None and acquire_reference_slot is not None:
                raise cleanup_error

        if stats.published_count == 0:
            logger.error(
                "Standalone Producer published no samples inputs=%s filtered=%s "
                "dropped=%s; emitting EOS with total_samples=0",
                stats.input_count,
                stats.filtered_count,
                stats.dropped_count,
            )
        if on_references is None:
            eos_key, eos_fields, eos_tag = make_eos_record(
                run_id, stats.published_count
            )
            await asyncio.to_thread(
                transport.put_sample, eos_key, eos_fields, tag=eos_tag
            )
        completed = True
        logger.info(
            "Standalone Producer completed inputs=%s published=%s filtered=%s "
            "dropped=%s request_failed=%s failed=%s elapsed=%.3fs average_rate=%.2f/s",
            stats.input_count,
            stats.published_count,
            stats.filtered_count,
            stats.dropped_count,
            stats.request_failed_count,
            stats.failed_count,
            time.monotonic() - producer_started_at,
            stats.published_count / max(time.monotonic() - producer_started_at, 1e-9),
        )
        return stats
    finally:
        try:
            if feature_executor is not None:
                feature_executor.shutdown(wait=True)
            if publish_executor is not None:
                publish_executor.shutdown(wait=True)
            if connected and completed:
                # Keep every producer-side segment mounted until the consumer
                # has fetched and cleared all samples. Mooncake allocates
                # objects across a process's registered segments
                # (allocation_strategy=random by default), so closing the
                # hidden-state store first can unmount a segment that still
                # holds unconsumed TQ fields; the consumer then fails with
                # batch_get_into error -704 (object not found).
                await _drain_pending_samples(
                    transport,
                    run_id,
                    timeout=float(
                        os.environ.get(
                            "SPECO_TQ_PRODUCER_DRAIN_TIMEOUT_SECONDS", "1800"
                        )
                        or 0
                    ),
                    poll_interval=float(producer_cfg["pending_poll_interval_seconds"]),
                )
        finally:
            try:
                if pool is not None:
                    await pool.close()
            finally:
                if connected:
                    transport.close_transfer_queue_client()


async def _wait_for_owner_ready(
    transport: Any,
    run_id: str,
    *,
    timeout: float,
    poll_interval: float,
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        records = await asyncio.to_thread(transport.list_samples)
        if any(
            tag.get("record_type") == "control"
            and tag.get("status") == "owner_ready"
            and tag.get("run_id") == run_id
            for tag in records.values()
        ):
            return
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for TQ owner_ready for run_id={run_id!r}"
            )
        await asyncio.sleep(poll_interval)


async def _wait_for_pending_capacity(
    transport: Any,
    run_id: str,
    *,
    max_pending_samples: int,
    poll_interval: float,
) -> None:
    while True:
        records = await asyncio.to_thread(transport.list_samples)
        ready_count = sum(
            1
            for tag in records.values()
            if is_ready_sample_tag(
                tag,
                run_id=run_id,
                schema_version=PROTOCOL_SCHEMA_VERSION,
            )
        )
        if ready_count < max_pending_samples:
            return
        await asyncio.sleep(poll_interval)


async def _drain_pending_samples(
    transport: Any,
    run_id: str,
    *,
    timeout: float,
    poll_interval: float,
) -> None:
    """Wait until the consumer has fetched and cleared every published sample.

    Closing a remote store client unmounts the producer segment, so samples a
    slow consumer has not fetched yet would be dropped. The consumer deletes
    consumed records, therefore an empty ready set means everything was acked.
    A fixed linger cannot guarantee this; ``timeout`` only bounds a stalled
    consumer and logs a warning instead of failing the (already completed) run.
    """

    if timeout <= 0:
        return
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        records = await asyncio.to_thread(transport.list_samples)
        pending = sum(
            1
            for tag in records.values()
            if is_ready_sample_tag(
                tag,
                run_id=run_id,
                schema_version=PROTOCOL_SCHEMA_VERSION,
            )
        )
        if pending == 0:
            logger.info("Standalone Producer drained; the consumer cleared all samples")
            return
        if asyncio.get_running_loop().time() >= deadline:
            logger.warning(
                "Standalone Producer drain timed out with %s unconsumed "
                "samples; closing the client may drop them",
                pending,
            )
            return
        await asyncio.sleep(poll_interval)


def _load_target_depth(model_path: str, trust_remote_code: bool) -> int:
    # DeepSeek-V4.1 ships a custom ``deepseek_v41`` config that public
    # Transformers does not know yet. The depth rule lives in one shared
    # resolver (issue #169) so the launcher and hidden-feature capture agree;
    # AutoConfig remains the fallback only for hub ids / non-local checkpoints.
    depth = resolve_strict_local_num_hidden_layers(model_path)
    if depth is not None:
        return depth

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    depth = resolve_num_hidden_layers_from_config(config)
    if depth is None:
        raise ValueError(
            f"Target model config exposes no positive num_hidden_layers: {model_path}"
        )
    return depth


def _validate_lilicorr_capture_layers(path: str, contract: FeatureContract) -> None:
    """Check the capture plan published beside files by the vLLM service script."""
    try:
        with (
            Path(path)
            .with_name("speco_capture_layer_ids.json")
            .open(encoding="utf-8") as stream
        ):
            actual = json.load(stream)
    except FileNotFoundError:
        # External services may use the stock connector without a capture plan.
        return
    expected = [
        *(contract.vllm_aux_hidden_state_layer_ids or []),
        contract.target_num_hidden_layers,
    ]
    if (
        not isinstance(actual, list)
        or any(type(layer_id) is not int for layer_id in actual)
        or actual != expected
    ):
        raise ValueError(
            f"LiLiCorr vLLM capture layer IDs {actual!r} do not match "
            f"the Producer's expected IDs {expected!r} for {path}"
        )


def _reference_tag(request, response, contract, run_id, tq_cfg):
    values = asdict(contract)
    values["dtype"] = str(contract.dtype)
    return make_reference_tag(
        _sample_metadata(request, None, contract, run_id, tq_cfg),
        backend=(
            "native"
            if response.is_handle
            and getattr(getattr(response, "store", None), "backend", None) == "native"
            else "mooncake"
            if response.is_handle
            else "file"
        ),
        path=response.hidden_states_path,
        handle=response.handle,
        transfer_params=response.transfer_params,
        request={
            **{
                name: getattr(request, name).tolist()
                for name in (
                    "input_ids",
                    "loss_mask",
                    "position_ids",
                    "feature_positions",
                    "draft_position_ids",
                )
            },
            "vllm_prompt_token_ids": list(request.prompt_token_ids),
            "source_metadata": request.source_metadata,
        },
        feature_contract=values,
    )


def _sample_metadata(
    request: TokenizedRequest,
    sample: DraftFeatureSample | None,
    contract: FeatureContract,
    run_id: str,
    tq_cfg: Mapping[str, Any],
) -> SampleMetadata:
    del sample, contract
    return SampleMetadata(
        schema_version=int(tq_cfg["schema_version"]),
        run_id=run_id,
        sample_id=request.sample_id,
        sequence_no=request.sequence_no,
    )


def _config_sections(
    config: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    plain = _plain_config(config)
    try:
        producer_cfg = plain["speco"]["standalone_tq_producer"]
        drafter = plain["actor_rollout_ref"]["rollout"]["drafter"]
        training_cfg = drafter["training"]
        tq_cfg = training_cfg["transfer_queue"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Producer configuration missing section {exc}") from exc
    if not all(
        isinstance(value, dict) for value in (producer_cfg, training_cfg, tq_cfg)
    ):
        raise TypeError("Producer configuration sections must resolve to mappings")
    return (
        producer_cfg,
        {**training_cfg, "speculative_algorithm": drafter.get("speculative_algorithm")},
        tq_cfg,
    )


def _plain_config(config: Any) -> dict[str, Any]:
    value = config
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(config):
            value = OmegaConf.to_container(config, resolve=True)
    except ImportError:
        pass
    if not isinstance(value, Mapping):
        raise TypeError("Producer configuration must be a mapping")
    return dict(value)


def _load_tokenizer(config: Mapping[str, Any]) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Standalone Producer requires transformers") from exc
    return AutoTokenizer.from_pretrained(
        str(config["tokenizer_path"]),
        trust_remote_code=bool(config.get("trust_remote_code", False)),
    )


def _parse_dtype(value: Any) -> torch.dtype:
    name = str(value).strip().lower().removeprefix("torch.")
    aliases = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
    dtype = getattr(torch, aliases.get(name, name), None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"Unsupported standalone_tq_producer.hidden_dtype={value!r}")
    return dtype


__all__ = [
    "PreparedFeature",
    "ProducerStats",
    "publish_one",
    "run_producer",
    "validate_producer_config",
]
