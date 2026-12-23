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
"""Generate response JSONL or persistent hidden features using external vLLM or SGLang servers."""

from __future__ import annotations

import asyncio
import contextvars
import errno
import hashlib
import json
import logging
import math
import os
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import hydra
from omegaconf import OmegaConf

from verl_speco.data.render_boundary import RenderRequestError, RenderRouteError

logger = logging.getLogger(__name__)


@dataclass
class _GenerationResult:
    value: dict
    timings: dict
    diagnostics: object | None = None


def _tokenize_hidden_record(record, tokenizer, token_config, render_fn):
    from verl_speco.producer.input_reader import (
        SampleFilteredError,
        tokenize_record,
        tokenize_record_with_render_boundary,
    )

    if render_fn is not None:
        try:
            return tokenize_record_with_render_boundary(
                record, tokenizer, token_config, render_fn
            )
        except SampleFilteredError:
            raise
        except (RenderRouteError, RenderRequestError):
            # Render failures must not fall back to the local tokenizer.
            # RenderRouteError always aborts; RenderRequestError then
            # follows the configured per-row on_error policy.
            raise
        except Exception as exc:  # noqa: BLE001 - match Producer fallback
            logger.warning(
                "Render-boundary tokenization failed for %s (%s); "
                "falling back to the local tokenizer",
                record.sample_id,
                exc,
            )
    return tokenize_record(record, tokenizer, token_config)


def _log_generation_timing(rows, elapsed, stats, inputs, results, diagnostics):
    elapsed = max(elapsed, 1e-9)
    total_bytes = sum(row.get("file_bytes", 0) for row in rows)
    logger.info(
        "Standalone generation timing samples=%s written=%s filtered=%s failed=%s "
        "window=%.3fs samples_per_s=%.3f input_tokens_per_s=%.1f "
        "payload_MiB_per_s=%.1f cross_fs=%s input_queue=%s result_queue=%s",
        len(rows),
        stats["written"],
        stats.get("filtered", 0),
        stats["failed"],
        elapsed,
        sum(row.get("ok", 0) for row in rows) / elapsed,
        sum(row.get("input_tokens", 0) for row in rows) / elapsed,
        total_bytes / 1024**2 / elapsed,
        sum(row.get("cross_fs", 0) for row in rows),
        inputs.qsize(),
        results.qsize(),
    )
    names = (
        "input_read",
        "input_wait",
        "tokenize",
        "request",
        "global_wait",
        "endpoint_wait",
        "http",
        "retry_backoff",
        "file_slot_wait",
        "file_thread_wait",
        "file_total",
        "file_lock",
        "file_inspect",
        "file_validate",
        "trace_wait",
        "trace_load",
        "trace_validate",
        "file_move",
        "file_copy",
        "handle_load",
        "payload_save",
        "cleanup_thread_wait",
        "cleanup_io",
        "cleanup",
        "result_wait",
        "commit_thread_wait",
        "commit_io",
        "commit",
        "process",
        "e2e",
    )
    fields = []
    for name in names:
        values = [row[name] for row in rows if name in row]
        if values:
            fields.append(
                f"{name}={1000 * sum(values) / len(values):.2f}/{1000 * max(values):.2f}"
            )
    logger.info("Standalone generation stages_ms(avg/max) %s", " ".join(fields))
    output_tokens = sum(row.get("output_tokens", 0) for row in rows)
    verify_rounds = sum(row.get("verify_rounds", 0) for row in rows)
    if output_tokens or verify_rounds:
        logger.info(
            "Standalone generation rollout output_tokens=%s output_tokens_per_s=%.1f "
            "verify_rounds=%s tokens_per_verify=%.3f",
            output_tokens,
            output_tokens / elapsed,
            verify_rounds,
            output_tokens / verify_rounds if verify_rounds else 0.0,
        )
    if diagnostics is not None:
        snapshot = diagnostics.snapshot()
        logger.info(
            "Standalone generation HTTP inflight_avg=%.2f inflight_peak=%s "
            "inflight_now=%s calls=%s",
            snapshot["http_inflight_avg"],
            snapshot["http_inflight_peak"],
            snapshot["http_inflight_now"],
            snapshot["http_calls"],
        )


async def _await_output_io(pending):
    """Finish an owning I/O thread before cancellation can release its resources."""
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        # Pipeline shutdown can cancel a worker through more than one gather.
        while not pending.done():
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                pass
        pending.result()
        raise


async def _run_output_io(func, *args, **kwargs):
    """Keep the output lock until state writes and tail repairs have finished.

    If the worker fails during cancellation, its error takes precedence.
    """
    # Loop shutdown cancels all Tasks, including shielded to_thread Tasks.
    # A shielded executor Future remains tied to the actual worker.
    call = partial(contextvars.copy_context().run, func, *args, **kwargs)
    pending = asyncio.get_running_loop().run_in_executor(None, call)
    return await _await_output_io(pending)


def response_messages(record):
    """Discard only the last answer, retaining all earlier conversation turns."""
    if isinstance(record.prompt, str):
        return [{"role": "user", "content": record.prompt}]
    return [dict(message) for message in record.prompt]


def response_row(record, text):
    messages = [*response_messages(record), {"role": "assistant", "content": text}]
    roles = {"user": "human", "assistant": "assistant", "system": "system"}
    return {
        "sample_id": record.sample_id,
        "conversations": [
            {
                "from": roles.get(message["role"], message["role"]),
                "value": message["content"],
            }
            for message in messages
        ],
    }


def normalize_response(choice, *, allow_length_truncation: bool = False):
    """Preserve visible reasoning as one complete leading think block.

    This handles non-streaming Chat Completions text only. Ambiguous or
    incomplete outputs fail rather than silently discarding training text.
    """
    finish_reason = choice.get("finish_reason")
    allowed = (None, "stop", "length") if allow_length_truncation else (None, "stop")
    if finish_reason not in allowed:
        raise ValueError(
            f"Incomplete/non-text generation: finish_reason={finish_reason!r}"
        )
    message = choice["message"]
    if (
        message.get("tool_calls")
        or message.get("function_call")
        or message.get("refusal")
    ):
        raise ValueError("Tool calls/refusals cannot be saved as a plain-text answer")
    content = message.get("content")
    if not isinstance(content, str):
        raise TypeError("Generation must contain a text content field")

    def split_thinking(text):
        if "</think>" not in text:
            if "<think>" in text:
                raise ValueError("Unclosed think block in generation")
            return None, text
        if text.count("</think>") != 1 or text.count("<think>") > 1:
            raise ValueError("Multiple think blocks in generation")
        reasoning, answer = text.split("</think>", 1)
        if "<think>" in reasoning:
            if not reasoning.lstrip().startswith("<think>"):
                raise ValueError("Think block must precede the answer")
            reasoning = reasoning.lstrip()[len("<think>") :]
        if "<think>" in answer:
            raise ValueError("Unexpected think block after the answer")
        return reasoning.strip(), answer.lstrip()

    inline_reasoning, answer = split_thinking(content)
    reasoning_parts = []
    if inline_reasoning is not None:
        reasoning_parts.append(inline_reasoning)
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            raise TypeError(f"Unsupported non-text {key} field")
        wrapped, remainder = split_thinking(value)
        if wrapped is not None:
            if remainder.strip():
                raise ValueError(f"Unexpected answer inside {key} field")
            value = wrapped
        reasoning_parts.append(value.strip())
    if message.get("reasoning_details") and not reasoning_parts:
        raise ValueError("Unsupported reasoning_details without text reasoning")
    # Some gateways send both aliases or duplicate reasoning inside content.
    nonempty = {part for part in reasoning_parts if part}
    if len(nonempty) > 1:
        raise ValueError("Conflicting inline/separate reasoning fields")
    if not answer.strip():
        raise ValueError("Generation has no final answer")
    if reasoning_parts:
        reasoning = next(iter(nonempty), "")
        return f"<think>\n{reasoning}\n</think>\n\n{answer}"
    return answer


class ResponseClient:
    """Bounded endpoint dispatch with retries across manually configured services."""

    def __init__(self, config):
        from verl_speco.producer.metrics import ProducerDiagnostics

        self.config = config
        self.diagnostics = ProducerDiagnostics()
        self.clients = []
        self.inflight = []

    async def start(self):
        import httpx

        per_endpoint = int(self.config["per_endpoint_concurrency"])
        limits = httpx.Limits(
            max_connections=max(100, per_endpoint * 2),
            max_keepalive_connections=max(20, per_endpoint),
        )
        for endpoint in self.config["endpoints"]:
            self.clients.append(
                httpx.AsyncClient(
                    base_url=str(endpoint).rstrip("/") + "/",
                    headers={
                        "Authorization": "Bearer " + self.config.get("api_key", "EMPTY")
                    },
                    timeout=float(self.config["request_timeout"]),
                    limits=limits,
                )
            )
            self.inflight.append(0)
        self.slots = [asyncio.Semaphore(per_endpoint) for _ in self.clients]

    async def close(self):
        await asyncio.gather(*(client.aclose() for client in self.clients))

    async def generate(self, record, sampling):
        allow_length = bool(sampling.get("allow_length_truncation", False))
        request_sampling = {
            key: value
            for key, value in sampling.items()
            if value is not None and key != "allow_length_truncation"
        }
        previous = None
        timings = {"endpoint_wait": 0.0, "http": 0.0, "retry_backoff": 0.0}
        for attempt in range(int(self.config["max_retries"]) + 1):
            candidates = [i for i in range(len(self.clients)) if i != previous] or [0]
            index = min(candidates, key=lambda i: (self.inflight[i], i))
            previous = index
            self.inflight[index] += 1
            try:
                waiting = perf_counter()
                async with self.slots[index]:
                    timings["endpoint_wait"] += perf_counter() - waiting
                    started = perf_counter()
                    self.diagnostics.http_start()
                    try:
                        result = await self.clients[index].post(
                            "chat/completions",
                            json={
                                "model": self.config["model"],
                                "messages": response_messages(record),
                                **request_sampling,
                            },
                        )
                    finally:
                        timings["http"] += perf_counter() - started
                        self.diagnostics.http_finish()
                    result.raise_for_status()
                    text = normalize_response(
                        result.json()["choices"][0],
                        allow_length_truncation=allow_length,
                    )
                    return _GenerationResult(
                        response_row(record, text), timings, self.diagnostics
                    )
            except Exception:
                if attempt >= int(self.config["max_retries"]):
                    raise
                # Hold this endpoint's load reservation during cooldown so other
                # workers choose another server while it recovers.
                started = perf_counter()
                await asyncio.sleep(float(self.config["endpoint_cooldown"]))
                timings["retry_backoff"] += perf_counter() - started
            finally:
                self.inflight[index] -= 1


async def _hidden_components(config, stack):
    hidden, vllm = config["hidden"], config["vllm"]
    file_concurrency = int(hidden.get("file_concurrency", 4))
    if file_concurrency <= 0:
        raise ValueError("hidden.file_concurrency must be positive")

    from transformers import AutoConfig, AutoTokenizer

    from verl_speco.checkpoint_tensor import (
        checkpoint_fingerprint,
        resolve_checkpoint_path,
    )
    from verl_speco.producer.hidden_states_store import (
        RawHiddenDatasetWriter,
        build_hidden_states_store,
        load_raw_hidden_manifest,
        prepare_raw_hidden_sample,
        require_saved_hidden_checkpoint_fingerprint,
    )
    from verl_speco.producer.input_reader import build_render_fn
    from verl_speco.producer.target_config import (
        resolve_num_hidden_layers_from_config,
        resolve_strict_local_num_hidden_layers,
    )
    from verl_speco.producer.vllm_feature_client import (
        VllmEndpoint,
        VllmFeatureClientPool,
        delete_temporary_result,
        load_hidden_state_result,
    )
    from verl_speco.standalone_tq_training_launcher import (
        _saved_hidden_tokenizer_fingerprint,
    )

    target_path = hidden["target_model_path"]
    checkpoint_path = await asyncio.to_thread(resolve_checkpoint_path, target_path)
    tokenizer_path = hidden["tokenizer_path"]
    if not tokenizer_path or tokenizer_path == target_path:
        tokenizer_path = str(checkpoint_path)
    tokenizer = await asyncio.to_thread(
        AutoTokenizer.from_pretrained,
        tokenizer_path,
        trust_remote_code=hidden["trust_remote_code"],
    )
    target_depth = await asyncio.to_thread(
        resolve_strict_local_num_hidden_layers, checkpoint_path
    )
    if target_depth is None:
        model_config = await asyncio.to_thread(
            AutoConfig.from_pretrained,
            str(checkpoint_path),
            trust_remote_code=bool(hidden["trust_remote_code"]),
        )
        target_depth = resolve_num_hidden_layers_from_config(model_config)
        if target_depth is None:
            raise ValueError(
                "Target model config exposes no positive num_hidden_layers: "
                f"{checkpoint_path}"
            )
    aux_ids = [int(value) for value in hidden["vllm_aux_hidden_state_layer_ids"]]
    if (
        not aux_ids
        or len(set(aux_ids)) != len(aux_ids)
        or any(value < 1 or value > target_depth for value in aux_ids)
    ):
        raise ValueError(
            "Configure distinct auxiliary output IDs within the target depth"
        )
    store = RawHiddenDatasetWriter(config["output_path"])
    stack.callback(store.close)
    existing = load_raw_hidden_manifest(store.path)
    previous_contract = existing[0]["feature_contract"] if existing else {}
    if previous_contract:
        require_saved_hidden_checkpoint_fingerprint(previous_contract)
    contract = {
        "contract_type": "raw_capture",
        "vllm_aux_hidden_state_layer_ids": aux_ids,
        "include_final_hidden": bool(hidden["include_final_hidden"]),
        "target_num_hidden_layers": target_depth,
        "target_model_id": target_path,
        "target_model_revision": await asyncio.to_thread(
            checkpoint_fingerprint, checkpoint_path
        ),
        "tokenizer_fingerprint": await asyncio.to_thread(
            _saved_hidden_tokenizer_fingerprint, tokenizer_path
        ),
        "source": "standalone_data_generate",
    }
    if previous_contract:
        for name in ("target_model_revision", "tokenizer_fingerprint"):
            if previous_contract.get(name) != contract[name]:
                raise ValueError(f"Saved hidden capture identity changed: {name}")
    pool = VllmFeatureClientPool(
        [
            VllmEndpoint(url.rstrip("/"), int(vllm["per_endpoint_concurrency"]))
            for url in vllm["endpoints"]
        ],
        model=vllm["model"],
        max_inflight_requests=int(vllm["concurrency"]),
        request_timeout=float(vllm["request_timeout"]),
        hidden_states_store=build_hidden_states_store(hidden["hidden_states_store"]),
    )
    stack.push_async_callback(pool.close)
    await pool.start()
    # Capture the full tokenized conversation. Training windows, block-size
    # filtering and conversion dtype belong to the training Producer.
    token_config = {
        "max_sequence_length": hidden["max_sequence_length"],
        "preserve_prompt_context": True,
        "max_feature_length": 0,
        "min_supervised_tokens": 1,
    }
    render_cfg = hidden.get("render_boundary", {})
    render_fn = (
        build_render_fn(vllm["endpoints"][0], timeout=render_cfg["timeout"])
        if render_cfg.get("enabled", False)
        else None
    )

    file_slots = asyncio.Semaphore(file_concurrency)
    file_executor = ThreadPoolExecutor(
        max_workers=file_concurrency, thread_name_prefix="hidden-file"
    )
    stack.callback(file_executor.shutdown, wait=True)
    loop = asyncio.get_running_loop()

    logged_locations = set()

    def stage(response, request, timings, submitted):
        started = perf_counter()
        timings["file_thread_wait"] = started - submitted
        validate = bool(hidden.get("validate_outputs", False))
        if not response.is_handle:
            entry = store.stage_file(
                response.reference,
                request,
                contract,
                validate_outputs=validate,
                timings=timings,
            )
        else:
            before = perf_counter()
            raw = load_hidden_state_result(response, response.store)
            timings["handle_load"] = perf_counter() - before
            timings["file_bytes"] = raw.byte_size
            before = perf_counter()
            sample = prepare_raw_hidden_sample(
                raw, request, contract, validate_outputs=validate
            )
            timings["file_inspect"] = perf_counter() - before
            before = perf_counter()
            entry = store.stage_sample(sample)
            timings["payload_save"] = perf_counter() - before
        timings["file_total"] = perf_counter() - started
        return entry

    async def process(record):
        timings = {}
        started = perf_counter()
        request = await asyncio.to_thread(
            _tokenize_hidden_record, record, tokenizer, token_config, render_fn
        )
        timings["tokenize"] = perf_counter() - started
        timings["input_tokens"] = len(request.prompt_token_ids)
        # Only HTTP occupies the request slots; file I/O has its own budget.
        started = perf_counter()
        reference = await pool.prefill_reference(request)
        timings["request"] = perf_counter() - started
        timings.update(reference.timings)
        try:
            if not reference.is_handle:
                location = (
                    reference.endpoint_url,
                    str(Path(reference.reference).parent),
                )
                if location not in logged_locations:
                    logged_locations.add(location)
                    logger.info(
                        "Hidden file transfer endpoint=%s source_dir=%s output_dir=%s",
                        *location,
                        store.path,
                    )
            started = perf_counter()
            async with file_slots:
                timings["file_slot_wait"] = perf_counter() - started
                pending = loop.run_in_executor(
                    file_executor, stage, reference, request, timings, perf_counter()
                )
                entry = await _await_output_io(pending)
        finally:
            started = perf_counter()

            def cleanup():
                timings["cleanup_thread_wait"] = perf_counter() - started
                before = perf_counter()
                delete_temporary_result(reference)
                timings["cleanup_io"] = perf_counter() - before

            await asyncio.to_thread(cleanup)
            timings["cleanup"] = perf_counter() - started
        return _GenerationResult(entry, timings, getattr(pool, "diagnostics", None))

    process.diagnostics = getattr(pool, "diagnostics", None)
    return process, store


def _validate_sglang_rollout_config(sglang):
    from verl_speco.producer.sglang_feature_client import (
        VALID_CAPTURE_MODES,
        VALID_TRACE_DELIVERIES,
        load_dflash2_contract,
        validate_sglang_sampling,
    )

    if not isinstance(sglang, Mapping):
        raise ValueError("sglang config must be a mapping")

    def _parse_int(name: str, default: int) -> int:
        raw = sglang.get(name, default)
        if type(raw) is bool or isinstance(raw, float):
            raise ValueError(f"sglang.{name} must be an integer")
        try:
            return int(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"sglang.{name} must be an integer") from exc

    def _parse_finite_float(name: str, default: float) -> float:
        raw = sglang.get(name, default)
        if type(raw) is bool:
            raise ValueError(f"sglang.{name} must be a finite number")
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"sglang.{name} must be a finite number") from exc
        if not math.isfinite(value):
            raise ValueError(f"sglang.{name} must be a finite number")
        return value

    def _parse_bool(name: str, default: bool) -> bool:
        if name not in sglang:
            return default
        value = sglang[name]
        if type(value) is not bool:
            raise ValueError(f"sglang.{name} must be a boolean")
        return value

    endpoints = sglang.get("endpoints")
    if (
        not isinstance(endpoints, Sequence)
        or isinstance(endpoints, (str, bytes))
        or not endpoints
        or any(not isinstance(url, str) or not url.strip() for url in endpoints)
    ):
        raise ValueError("sglang.endpoints must be a non-empty list of endpoint URLs")
    concurrency = _parse_int("concurrency", 0)
    per_endpoint_concurrency = _parse_int("per_endpoint_concurrency", 0)
    request_timeout = _parse_finite_float("request_timeout", 600.0)
    max_retries = _parse_int("max_retries", -1)
    endpoint_cooldown = _parse_finite_float("endpoint_cooldown", -1.0)
    if (
        concurrency <= 0
        or per_endpoint_concurrency <= 0
        or request_timeout <= 0
        or max_retries < 0
        or endpoint_cooldown < 0
    ):
        raise ValueError(
            "Configure sglang endpoints, positive concurrency/timeout, and retries/cooldown >= 0"
        )
    file_concurrency = _parse_int("file_concurrency", 4)
    if file_concurrency <= 0:
        raise ValueError("sglang.file_concurrency must be positive")
    output_format = str(sglang.get("output_format", "torch_shard") or "torch_shard")
    if output_format != "torch_shard":
        raise ValueError(
            f"Unsupported sglang.output_format={output_format!r}; currently only 'torch_shard' is supported"
        )
    max_sequence_length = _parse_int("max_sequence_length", 4096)
    if max_sequence_length <= 0:
        raise ValueError("sglang.max_sequence_length must be positive")
    min_supervised_tokens = _parse_int("min_supervised_tokens", 1)
    if min_supervised_tokens <= 0:
        raise ValueError("sglang.min_supervised_tokens must be positive")
    min_verify_rounds = _parse_int("min_verify_rounds", 1)
    if min_verify_rounds < 0:
        raise ValueError("sglang.min_verify_rounds must be non-negative")
    max_samples_per_shard = _parse_int("max_samples_per_shard", 8)
    if max_samples_per_shard <= 0:
        raise ValueError("sglang.max_samples_per_shard must be positive")
    trace_ready_timeout = _parse_finite_float("trace_ready_timeout", 2.0)
    if trace_ready_timeout < 0:
        raise ValueError("sglang.trace_ready_timeout must be finite and non-negative")
    probe_capture_on_start = _parse_bool("probe_capture_on_start", True)
    keep_failed_traces = _parse_bool("keep_failed_traces", True)
    verify_server_paths = _parse_bool("verify_server_paths", True)
    validate_outputs = _parse_bool("validate_outputs", False)
    trust_remote_code = _parse_bool("trust_remote_code", False)
    raw_probe_prompt_ids = sglang.get("probe_prompt_ids")
    probe_prompt_ids: list[int] | None = None
    if raw_probe_prompt_ids is not None:
        if (
            not isinstance(raw_probe_prompt_ids, (list, tuple))
            or not raw_probe_prompt_ids
            or any(type(tok) is not int or tok < 0 for tok in raw_probe_prompt_ids)
        ):
            raise ValueError(
                "sglang.probe_prompt_ids must be a non-empty list of non-negative integers"
            )
        probe_prompt_ids = list(raw_probe_prompt_ids)
    target_path = sglang.get("target_model_path")
    draft_path = sglang.get("draft_model_path")
    if not target_path or not draft_path:
        raise ValueError(
            "Configure sglang.target_model_path and sglang.draft_model_path"
        )
    capture_mode = str(sglang.get("capture_mode", "trace_dir") or "trace_dir")
    if capture_mode not in VALID_CAPTURE_MODES:
        raise ValueError(
            f"sglang.capture_mode must be one of {VALID_CAPTURE_MODES}, got {capture_mode!r}"
        )
    trace_id_delivery = str(
        sglang.get("trace_id_delivery", "custom_params") or "custom_params"
    )
    if trace_id_delivery not in VALID_TRACE_DELIVERIES:
        raise ValueError(
            f"sglang.trace_id_delivery must be one of {VALID_TRACE_DELIVERIES}, got {trace_id_delivery!r}"
        )
    trace_dir_value = sglang.get("trace_dir")
    if not trace_dir_value:
        raise ValueError("sglang.trace_dir is required for trace_dir capture")
    trace_dir = Path(str(trace_dir_value))
    if not trace_dir.is_absolute() or not trace_dir.is_dir():
        raise ValueError(
            f"sglang.trace_dir must be an existing absolute directory: {trace_dir}"
        )

    contract = load_dflash2_contract(target_path, draft_path)
    expected_rs_filter = sglang.get("expected_rs_filter")
    if probe_capture_on_start and (
        len(probe_prompt_ids or [1]) + contract.probe_tokens(expected_rs_filter)
        > max_sequence_length
    ):
        raise ValueError(
            "sglang.probe_prompt_ids plus probe output exceed max_sequence_length"
        )
    raw_sampling = sglang.get("sampling")
    if raw_sampling is None:
        raw_sampling = {}
    elif not isinstance(raw_sampling, Mapping):
        raise ValueError("sglang.sampling must be a mapping")
    sampling = validate_sglang_sampling(
        raw_sampling,
        block_size=contract.block_size,
        expected_rs_filter=expected_rs_filter,
    )
    return {
        "endpoints": list(endpoints),
        "concurrency": concurrency,
        "per_endpoint_concurrency": per_endpoint_concurrency,
        "request_timeout": request_timeout,
        "max_retries": max_retries,
        "endpoint_cooldown": endpoint_cooldown,
        "file_concurrency": file_concurrency,
        "max_sequence_length": max_sequence_length,
        "min_supervised_tokens": min_supervised_tokens,
        "min_verify_rounds": min_verify_rounds,
        "max_samples_per_shard": max_samples_per_shard,
        "trace_ready_timeout": trace_ready_timeout,
        "probe_capture_on_start": probe_capture_on_start,
        "keep_failed_traces": keep_failed_traces,
        "verify_server_paths": verify_server_paths,
        "validate_outputs": validate_outputs,
        "trust_remote_code": trust_remote_code,
        "probe_prompt_ids": probe_prompt_ids,
        "target_path": target_path,
        "capture_mode": capture_mode,
        "trace_id_delivery": trace_id_delivery,
        "trace_dir": trace_dir,
        "contract": contract,
        "expected_rs_filter": expected_rs_filter,
        "sampling": sampling,
    }


async def _sglang_rollout_hidden_components(
    config,
    stack,
    *,
    validated=None,
    output: Path | None = None,
    fingerprint: str | None = None,
    state_existed: bool = False,
):
    sglang = config["sglang"]
    if validated is None:
        validated = await asyncio.to_thread(_validate_sglang_rollout_config, sglang)
    file_concurrency = validated["file_concurrency"]
    max_sequence_length = validated["max_sequence_length"]
    min_supervised_tokens = validated["min_supervised_tokens"]
    min_verify_rounds = validated["min_verify_rounds"]
    max_samples_per_shard = validated["max_samples_per_shard"]
    trace_ready_timeout = validated["trace_ready_timeout"]
    probe_capture_on_start = validated["probe_capture_on_start"]
    target_path = validated["target_path"]
    capture_mode = validated["capture_mode"]
    trace_id_delivery = validated["trace_id_delivery"]
    trace_dir = validated["trace_dir"]
    contract = validated["contract"]
    expected_rs_filter = validated["expected_rs_filter"]
    sampling = validated["sampling"]
    max_new_tokens = int(sampling["max_new_tokens"])
    keep_failed_traces = validated["keep_failed_traces"]
    verify_server_paths = validated["verify_server_paths"]
    validate_outputs = validated["validate_outputs"]
    trust_remote_code = validated["trust_remote_code"]

    from verl_speco.producer.input_reader import (
        SampleFilteredError,
        iter_input_records,
        tokenize_prompt_ids,
    )
    from verl_speco.producer.sglang_feature_client import (
        MissingCaptureError,
        SGLangCaptureError,
        SGLangFeatureClientPool,
        TorchShardResumeWriter,
        load_torch_shard_committed_ids,
        read_and_validate_trace,
    )

    explicit_tokenizer_path = sglang.get("tokenizer_path")
    tokenizer_path = explicit_tokenizer_path or target_path
    tokenizer_lock = threading.Lock()
    tokenizer_holder: list[object] = []

    def get_tokenizer():
        if tokenizer_holder:
            return tokenizer_holder[0]
        with tokenizer_lock:
            if not tokenizer_holder:
                from transformers import AutoTokenizer

                tokenizer_holder.append(
                    AutoTokenizer.from_pretrained(
                        str(tokenizer_path), trust_remote_code=trust_remote_code
                    )
                )
        return tokenizer_holder[0]

    def _preflight_tokenizer_if_needed(committed: set[str]) -> None:
        if explicit_tokenizer_path is not None:
            get_tokenizer()
            return
        # Mirror read()'s selection (skip committed IDs, respect max_samples) so
        # pure prompt_ids slices never require loading AutoTokenizer while any
        # selected text/chat row fails fast before .generation.json is created.
        max_samples = int(config["max_samples"])
        seen: set[str] = set()
        selected = 0
        records = iter_input_records(
            config["input_path"],
            on_error=config["on_error"],
            max_consecutive_errors=int(config.get("max_consecutive_errors", 20)),
            parser_strict_roles=bool(config.get("parser_strict_roles", False)),
        )
        for record in records:
            if record.sample_id in seen:
                raise ValueError(f"Duplicate sample id: {record.sample_id}")
            seen.add(record.sample_id)
            if record.sample_id in committed:
                continue
            if max_samples > 0 and selected >= max_samples:
                break
            if record.source_metadata.get("prompt_ids") is None:
                get_tokenizer()
                return
            selected += 1

    target_output = output if output is not None else Path(config["output_path"])
    state_path = Path(str(target_output) + ".generation.json")
    completed: set[str] = set()
    if state_existed:
        # Recover local state before any endpoint probes or metadata writes.
        completed = await _run_output_io(
            load_torch_shard_committed_ids, target_output, require_counts=True
        )
    await asyncio.to_thread(_preflight_tokenizer_if_needed, completed)

    pool = SGLangFeatureClientPool(
        validated["endpoints"],
        contract=contract,
        max_inflight_requests=validated["concurrency"],
        per_endpoint_concurrency=validated["per_endpoint_concurrency"],
        request_timeout=validated["request_timeout"],
        max_retries=validated["max_retries"],
        endpoint_cooldown=validated["endpoint_cooldown"],
        capture_mode=capture_mode,
        trace_id_delivery=trace_id_delivery,
        expected_rs_filter=expected_rs_filter,
        verify_server_paths=verify_server_paths,
        min_verify_rounds=min_verify_rounds,
        trace_dir=trace_dir,
        keep_failed_traces=keep_failed_traces,
        probe_capture_on_start=probe_capture_on_start,
        probe_prompt_ids=validated["probe_prompt_ids"],
        trace_ready_timeout=trace_ready_timeout,
        probe_sampling=sampling,
    )
    stack.push_async_callback(pool.close)
    await pool.start()

    if not state_existed and fingerprint is not None:
        await _run_output_io(_write_state_file_atomic, state_path, fingerprint)

    writer = TorchShardResumeWriter(
        target_output,
        max_samples_per_shard=max_samples_per_shard,
        metadata={
            "algorithm": "DFLASH2",
            **contract.capture_metadata(),
            "target_model_path": contract.target_model_path,
            "drafter_model_path": contract.draft_model_path,
            "source": "standalone_sglang_dflash2_rollout",
            "rs_filter": expected_rs_filter,
            "request_concurrency": validated["concurrency"],
        },
    )
    stack.callback(writer.close)

    def extract_prompt_ids(record) -> list[int]:
        pretokenized = record.source_metadata.get("prompt_ids")
        if pretokenized is not None:
            if (
                not isinstance(pretokenized, list)
                or not pretokenized
                or any(type(token) is not int or token < 0 for token in pretokenized)
            ):
                raise ValueError(
                    f"Invalid pre-tokenized prompt_ids for {record.sample_id}"
                )
            prompt_ids = list(pretokenized)
        else:
            tokenizer = get_tokenizer()
            prompt_ids = tokenize_prompt_ids(
                record.prompt, tokenizer, tools=record.tools
            )
        if not prompt_ids:
            raise SampleFilteredError(f"Empty prompt_ids for {record.sample_id}")
        if len(prompt_ids) + max_new_tokens > max_sequence_length:
            raise SampleFilteredError(
                f"Prompt ({len(prompt_ids)}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds sglang.max_sequence_length ({max_sequence_length})"
            )
        return prompt_ids

    file_slots = asyncio.Semaphore(file_concurrency)
    file_executor = ThreadPoolExecutor(
        max_workers=file_concurrency, thread_name_prefix="sglang-trace"
    )
    stack.callback(file_executor.shutdown, wait=True)
    loop = asyncio.get_running_loop()
    request_concurrency = validated["concurrency"]

    def load_trace(response, record, timings, submitted):
        started = perf_counter()
        timings["file_thread_wait"] = started - submitted
        sample = read_and_validate_trace(
            trace_dir=trace_dir,
            response=response,
            contract=contract,
            expected_rs_filter=expected_rs_filter,
            min_supervised_tokens=min_supervised_tokens,
            validate_outputs=validate_outputs,
            keep_failed_traces=keep_failed_traces,
            sample_id=record.sample_id,
            sequence_no=record.sequence_no,
            source_metadata=record.source_metadata,
            sampling_params=sampling,
            request_concurrency=request_concurrency,
            timings=timings,
            trace_ready_timeout=trace_ready_timeout,
        )
        timings["file_total"] = perf_counter() - started
        return sample

    async def process(record):
        timings: dict[str, float | int] = {}
        started = perf_counter()
        prompt_ids = await asyncio.to_thread(extract_prompt_ids, record)
        timings["tokenize"] = perf_counter() - started
        timings["input_tokens"] = len(prompt_ids)

        started = perf_counter()
        response = await pool.generate_and_capture(
            prompt_ids, sampling, sample_id=record.sample_id
        )
        timings["request"] = perf_counter() - started
        timings.update(response.timings)
        timings["output_tokens"] = len(response.output_ids)
        timings["verify_rounds"] = int(response.meta_info.get("spec_verify_ct", 0) or 0)

        started = perf_counter()
        async with file_slots:
            timings["file_slot_wait"] = perf_counter() - started
            pending = loop.run_in_executor(
                file_executor, load_trace, response, record, timings, perf_counter()
            )
            try:
                sample = await _await_output_io(pending)
            except (SampleFilteredError, OSError):
                raise
            except Exception as exc:
                # Only the trace reader runs here. Input/tokenizer errors stay skippable.
                error = (
                    MissingCaptureError
                    if isinstance(exc, MissingCaptureError)
                    else SGLangCaptureError
                )
                raise error(
                    f"endpoint={response.endpoint_url} sample_id={record.sample_id} "
                    f"capture_id={response.capture_id}: {exc}"
                ) from exc
        return _GenerationResult((sample, record.sample_id), timings, pool.diagnostics)

    setattr(process, "diagnostics", pool.diagnostics)
    return process, writer, completed


def _compute_generation_fingerprint(config, capture_metadata=None) -> str:
    """Compute a deterministic config+input fingerprint for resume verification."""
    task = config["task"]
    if task == "sglang_rollout_hidden":
        if capture_metadata is None:
            capture_metadata = _validate_sglang_rollout_config(config["sglang"])[
                "contract"
            ].capture_metadata()
        sglang_cfg = dict(config.get("sglang") or {})
        runtime_only = {
            "endpoints",
            "concurrency",
            "per_endpoint_concurrency",
            "request_timeout",
            "max_retries",
            "endpoint_cooldown",
            "file_concurrency",
            "validate_outputs",
            "keep_failed_traces",
            "verify_server_paths",
            "max_samples_per_shard",
            "trace_dir",
            "trace_id_delivery",
            "trace_ready_timeout",
            "probe_capture_on_start",
            "probe_prompt_ids",
        }
        identity = {
            "task": task,
            "input_path": config["input_path"],
            "output_path": config["output_path"],
            "parser_strict_roles": config.get("parser_strict_roles", False),
            "sglang": {
                key: value
                for key, value in sglang_cfg.items()
                if key not in runtime_only
            },
            "sglang_format": "standalone_sglang_torch_shard_v2",
            "capture": capture_metadata,
        }
    else:
        identity = {
            key: value
            for key, value in config.items()
            if key
            not in {
                "resume",
                "on_error",
                "max_samples",
                "log_interval",
                "log_interval_seconds",
                "sglang",
            }
        }
        if "responses" in identity and isinstance(identity["responses"], dict):
            responses_id = dict(identity["responses"])
            if not responses_id.get("allow_length_truncation", False):
                responses_id.pop("allow_length_truncation", None)
            identity["responses"] = responses_id
        # Runtime I/O/validation settings do not change data; preserve existing resumes.
        identity["hidden"] = {
            key: value
            for key, value in identity["hidden"].items()
            if key not in {"validate_outputs", "file_concurrency"}
        }
        # Keep fingerprints compatible with configs that exposed unused null identities.
        identity["hidden"].setdefault("target_model_revision", None)
        identity["hidden"].setdefault("tokenizer_fingerprint", None)
        if task == "responses":
            identity["response_format_version"] = 1
        if task == "hidden":
            identity["hidden_format"] = "standalone_raw_hidden_capture_v1"
    input_digest = hashlib.sha256()
    with Path(config["input_path"]).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            input_digest.update(chunk)
    identity["input_sha256"] = input_digest.hexdigest()
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _check_resume_identity(
    config, output: Path, capture_metadata=None
) -> tuple[str, bool]:
    """Read-only verification of resume state without writing any files."""
    state_path = Path(str(output) + ".generation.json")
    fingerprint = _compute_generation_fingerprint(config, capture_metadata)
    if state_path.exists():
        if not config["resume"]:
            raise FileExistsError(f"Generation output already initialized: {output}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        saved_fingerprint = (
            state.get("fingerprint") if isinstance(state, dict) else None
        )
        if not isinstance(saved_fingerprint, str) or not saved_fingerprint:
            raise ValueError(f"Invalid generation fingerprint in {state_path}")
        if saved_fingerprint != fingerprint:
            hint = (
                ". Use a new output for changed or legacy capture contracts."
                if capture_metadata is not None
                else ""
            )
            raise ValueError(
                "Resume input/config differs from the original generation" + hint
            )
        if capture_metadata is not None:
            path = output / "metadata.json"
            if path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict) or any(
                    saved.get(k) != v for k, v in capture_metadata.items()
                ):
                    raise ValueError(
                        f"Resume metadata differs from capture contract: {path}"
                    )
            elif (output / "manifest.jsonl").exists():
                raise ValueError(f"Missing resume metadata: {path}")
        return fingerprint, True
    if output.exists() and (output.is_file() or any(output.iterdir())):
        raise FileExistsError(f"Refusing to append to unmanaged output: {output}")
    if config["task"] == "sglang_rollout_hidden":
        committed_sidecar = Path(str(output) + ".committed.jsonl")
        if committed_sidecar.exists():
            raise FileExistsError(
                "Refusing to start a new generation with leftover committed sidecar: "
                f"{committed_sidecar}"
            )
    return fingerprint, False


_ACTIVE_OUTPUT_LOCKS_GUARD = threading.Lock()
_ACTIVE_OUTPUT_LOCKS: set[Path] = set()
_FLOCK_UNSUPPORTED_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "ENOLCK", None),
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOTSUP", None),
    )
    if code is not None
)


@contextmanager
def _acquire_output_lock(output: Path):
    """Enforce single-writer exclusivity for an output path across tasks and processes."""
    resolved = output.resolve()
    lock_path = Path(str(resolved) + ".lock")
    with _ACTIVE_OUTPUT_LOCKS_GUARD:
        if resolved in _ACTIVE_OUTPUT_LOCKS:
            raise RuntimeError(
                f"Another standalone generation writer is already active for output: {output}"
            )
        _ACTIVE_OUTPUT_LOCKS.add(resolved)

    lock_file = None
    flock_acquired = False
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = lock_path.open("a+", encoding="utf-8")
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            flock_acquired = True
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another standalone generation writer already holds {lock_path}; "
                "refusing concurrent writes to the same output path"
            ) from exc
        except ImportError:
            logger.warning(
                "Cross-process flock unavailable for %s (fcntl not available); "
                "falling back to in-process output lock only; "
                "ensure a single writer process",
                lock_path,
            )
        except OSError as exc:
            if exc.errno not in _FLOCK_UNSUPPORTED_ERRNOS:
                raise
            logger.warning(
                "Cross-process flock unsupported for %s (%s); "
                "falling back to in-process output lock only; "
                "ensure a single writer process",
                lock_path,
                exc,
            )
        yield lock_path
    finally:
        if lock_file is not None:
            if flock_acquired:
                try:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except (ImportError, OSError):
                    pass
            lock_file.close()
        with _ACTIVE_OUTPUT_LOCKS_GUARD:
            _ACTIVE_OUTPUT_LOCKS.discard(resolved)


def _write_state_file_atomic(state_path: Path, fingerprint: str) -> None:
    """Atomically create or replace the generation identity sidecar."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(f".{state_path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps({"fingerprint": fingerprint}), encoding="utf-8")
        os.replace(tmp_path, state_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _resume_state(config, output):
    """Validate dataset/config identity and derive progress from committed outputs."""
    state_path = Path(str(output) + ".generation.json")
    task = config["task"]
    fingerprint, state_existed = _check_resume_identity(config, output)
    if not state_existed:
        _write_state_file_atomic(state_path, fingerprint)
    if task == "sglang_rollout_hidden":
        from verl_speco.producer.sglang_feature_client import (
            load_torch_shard_committed_ids,
        )

        return load_torch_shard_committed_ids(output, require_counts=True)
    from verl_speco.producer.hidden_states_store import repair_jsonl_tail

    repair_jsonl_tail(output / "manifest.jsonl" if task == "hidden" else output)
    if task == "hidden":
        from verl_speco.producer.hidden_states_store import load_raw_hidden_manifest

        return (
            {entry["sample_id"] for entry in load_raw_hidden_manifest(output)}
            if output.exists() and any(output.iterdir())
            else set()
        )
    completed = set()
    if output.exists():
        with output.open(encoding="utf-8") as stream:
            for line in stream:
                completed.add(json.loads(line)["sample_id"])
    return completed


async def generate(config):
    """One pass with bounded input/results queues and one persistent writer."""
    from verl_speco.producer.input_reader import (
        SampleFilteredError,
        iter_input_records,
    )

    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    config = dict(config)
    task = config["task"]
    if task not in {"responses", "hidden", "sglang_rollout_hidden"}:
        raise ValueError("task must be responses, hidden, or sglang_rollout_hidden")
    if config["on_error"] not in {"skip", "raise"}:
        raise ValueError("on_error must be skip or raise")
    if int(config["input_queue_size"]) <= 0 or int(config["publish_queue_size"]) <= 0:
        raise ValueError("input_queue_size and publish_queue_size must be positive")
    log_interval = int(config.get("log_interval", 20))
    if log_interval <= 0:
        raise ValueError("log_interval must be positive")
    log_seconds = float(config.get("log_interval_seconds", 10))
    if log_seconds <= 0:
        raise ValueError("log_interval_seconds must be positive")
    output = Path(config["output_path"])
    if output.resolve() == Path(config["input_path"]).resolve():
        raise ValueError("input_path and output_path must differ")

    validated_sglang = None
    if task == "sglang_rollout_hidden":
        sglang = {} if config.get("sglang") is None else config["sglang"]
        validated_sglang = await asyncio.to_thread(
            _validate_sglang_rollout_config, sglang
        )
        concurrency = validated_sglang["concurrency"]
        per_endpoint = validated_sglang["per_endpoint_concurrency"]
        endpoint_count = len(validated_sglang["endpoints"])
        file_limit = validated_sglang["file_concurrency"]
        validate_outputs = validated_sglang["validate_outputs"]
        completed: set[str] = set()
    else:
        vllm = config["vllm"]
        if (
            not vllm["endpoints"]
            or not vllm["model"]
            or int(vllm["concurrency"]) <= 0
            or int(vllm["per_endpoint_concurrency"]) <= 0
            or int(vllm["max_retries"]) < 0
            or float(vllm["endpoint_cooldown"]) < 0
        ):
            raise ValueError(
                "Configure model, endpoints and positive concurrency; retries/cooldown >= 0"
            )
        concurrency = int(vllm["concurrency"])
        per_endpoint = int(vllm["per_endpoint_concurrency"])
        endpoint_count = len(vllm["endpoints"])
        file_limit = (
            int(config["hidden"].get("file_concurrency", 4)) if task == "hidden" else 0
        )
        validate_outputs = bool(config["hidden"].get("validate_outputs", False))
        completed = set()
    # As in speculators, extra workers overlap post-request file handling with HTTP.
    worker_count = concurrency * (
        2 if task in {"hidden", "sglang_rollout_hidden"} else 1
    )
    inputs = asyncio.Queue(int(config["input_queue_size"]))
    results = asyncio.Queue(int(config["publish_queue_size"]))
    store = None

    @asynccontextmanager
    async def resources():
        try:
            async with AsyncExitStack() as stack:
                yield stack
        finally:
            # A cancelled writer can still finish a commit and close flushes the tail.
            if task == "sglang_rollout_hidden" and store is not None:
                logger.info(
                    "SGLang final committed=%d resumed=%d",
                    store.committed_count,
                    len(completed),
                )

    async with resources() as stack:
        # Hold single-writer exclusivity across all tasks (responses, hidden,
        # sglang_rollout_hidden) from before identity/state checks through the
        # final writer/stream close (LIFO exit stack).
        stack.enter_context(_acquire_output_lock(output))
        if task != "sglang_rollout_hidden":
            output.parent.mkdir(parents=True, exist_ok=True)
            completed = await _run_output_io(_resume_state, config, output)
        commit_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="generation-commit"
        )
        stack.callback(commit_executor.shutdown, wait=True)
        loop = asyncio.get_running_loop()
        if task == "responses":
            client = ResponseClient(config["vllm"])
            stack.push_async_callback(client.close)
            await client.start()

            async def process(record):
                started = perf_counter()
                result = await client.generate(record, config["responses"])
                if isinstance(result, _GenerationResult):
                    result.timings["request"] = perf_counter() - started
                return result

            stream = stack.enter_context(output.open("a", encoding="utf-8"))  # noqa: ASYNC230

            def write(value):
                stream.write(json.dumps(value, ensure_ascii=False) + "\n")
                stream.flush()
        elif task == "sglang_rollout_hidden":
            sglang_fingerprint, sglang_state_existed = await asyncio.to_thread(
                _check_resume_identity,
                config,
                output,
                validated_sglang["contract"].capture_metadata(),
            )
            process, store, completed = await _sglang_rollout_hidden_components(
                config,
                stack,
                validated=validated_sglang,
                output=output,
                fingerprint=sglang_fingerprint,
                state_existed=sglang_state_existed,
            )

            def write(value):
                sample, sample_id = value
                store.commit(sample, sample_id)
        else:
            process, store = await _hidden_components(config, stack)

            def write(value):
                store.commit(value)

        errors = stack.enter_context(
            Path(str(output) + ".errors.jsonl").open("a", encoding="utf-8")  # noqa: ASYNC230, SIM115
        )
        stats = {
            "written": 0,
            "failed": 0,
            "filtered": 0,
            "resumed": len(completed),
        }

        window_started = perf_counter()
        timing_rows = []
        last_diagnostics = (
            client.diagnostics
            if task == "responses"
            else getattr(process, "diagnostics", None)
        )
        active_workers = 0
        logger.info(
            "Standalone generation pipeline task=%s workers=%s request_limit=%s "
            "per_endpoint=%s endpoints=%s file_limit=%s validate_outputs=%s log_interval=%s",
            task,
            worker_count,
            concurrency,
            per_endpoint,
            endpoint_count,
            file_limit,
            validate_outputs,
            log_interval,
        )

        def log_window():
            nonlocal window_started
            if timing_rows:
                now = perf_counter()
                _log_generation_timing(
                    timing_rows,
                    now - window_started,
                    stats,
                    inputs,
                    results,
                    last_diagnostics,
                )
                timing_rows.clear()
                window_started = now

        async def heartbeat():
            while True:
                await asyncio.sleep(log_seconds)
                log_window()
                occupancy = (
                    last_diagnostics.snapshot(reset=False)["http_inflight_now"]
                    if last_diagnostics is not None
                    else "unknown"
                )
                logger.info(
                    "Standalone generation status written=%s failed=%s "
                    "active_workers=%s http_inflight=%s input_queue=%s result_queue=%s",
                    stats["written"],
                    stats["failed"],
                    active_workers,
                    occupancy,
                    inputs.qsize(),
                    results.qsize(),
                )

        async def read():
            count = 0
            seen = set()
            records = iter(
                iter_input_records(
                    config["input_path"],
                    on_error=config["on_error"],
                    parser_strict_roles=bool(config["parser_strict_roles"]),
                    max_consecutive_errors=int(config["max_consecutive_errors"]),
                )
            )
            while True:
                # Parsing/index reads stay off the event loop; a sentinel avoids
                # propagating StopIteration through an asyncio Future.
                started = perf_counter()
                record = await asyncio.to_thread(next, records, None)
                read_time = perf_counter() - started
                if record is None:
                    break
                if record.sample_id in seen:
                    raise ValueError(f"Duplicate sample id: {record.sample_id}")
                seen.add(record.sample_id)
                if record.sample_id in completed:
                    continue
                if int(config["max_samples"]) > 0 and count >= int(
                    config["max_samples"]
                ):
                    break
                await inputs.put((record, read_time, perf_counter()))
                count += 1
            for _ in range(worker_count):
                await inputs.put(None)

        def write_error(value):
            errors.write(json.dumps(value, ensure_ascii=False) + "\n")
            errors.flush()

        async def worker():
            nonlocal active_workers
            while (item := await inputs.get()) is not None:
                record, read_time, queued = item
                started = perf_counter()
                active_workers += 1
                try:
                    value = await process(record)
                except Exception as exc:
                    if (
                        config["on_error"] == "raise"
                        or isinstance(exc, RenderRouteError)
                        or (
                            task in {"hidden", "sglang_rollout_hidden"}
                            and isinstance(exc, OSError)
                        )
                    ):
                        raise
                    if task == "sglang_rollout_hidden":
                        from verl_speco.producer.sglang_feature_client import (
                            SGLangCaptureError,
                        )

                        if isinstance(exc, SGLangCaptureError):
                            # Preserve skip-mode diagnostics on the serialized I/O path.
                            failure = {
                                "sample_id": record.sample_id,
                                "kind": "failed",
                                "error": str(exc),
                            }
                            await _await_output_io(
                                loop.run_in_executor(
                                    commit_executor, write_error, failure
                                )
                            )
                            raise
                    is_filtered = isinstance(exc, SampleFilteredError)
                    await results.put(
                        (
                            "filtered" if is_filtered else "failed",
                            _GenerationResult(
                                {
                                    "sample_id": record.sample_id,
                                    "kind": "filtered" if is_filtered else "failed",
                                    "error": str(exc),
                                },
                                {"process": perf_counter() - started},
                            ),
                            perf_counter(),
                            queued,
                        )
                    )
                else:
                    if not isinstance(value, _GenerationResult):
                        value = _GenerationResult(value, {})
                    value.timings.update(
                        input_read=read_time,
                        input_wait=started - queued,
                        process=perf_counter() - started,
                    )
                    await results.put(("ok", value, perf_counter(), queued))
                finally:
                    active_workers -= 1

        async def write_results():
            nonlocal last_diagnostics

            def commit(status, value, timings, submitted):
                timings["commit_thread_wait"] = perf_counter() - submitted
                before = perf_counter()
                if status == "ok":
                    write(value)
                else:
                    write_error(value)
                timings["commit_io"] = perf_counter() - before

            while (item := await results.get()) is not None:
                status, result, queued, input_queued = item
                value, timings = result.value, result.timings
                timings["result_wait"] = perf_counter() - queued
                started = perf_counter()

                # Metadata/error writes must neither queue behind large copies
                # nor block the event loop when the output filesystem is slow.
                pending_write = loop.run_in_executor(
                    commit_executor, commit, status, value, timings, started
                )
                await _await_output_io(pending_write)
                if status == "ok":
                    stats["written"] += 1
                elif status == "filtered":
                    stats["filtered"] += 1
                    if stats["filtered"] <= 5 or stats["filtered"] % 100 == 0:
                        logger.warning(
                            "Standalone generation filtered sample_id=%s reason=%s",
                            value["sample_id"],
                            value["error"],
                        )
                else:
                    stats["failed"] += 1
                    if stats["failed"] <= 5 or stats["failed"] % 100 == 0:
                        logger.warning(
                            "Standalone generation skipped sample_id=%s error=%s",
                            value["sample_id"],
                            value["error"],
                        )
                timings.update(
                    commit=perf_counter() - started,
                    e2e=perf_counter() - input_queued,
                    ok=int(status == "ok"),
                )
                timing_rows.append(timings)
                last_diagnostics = result.diagnostics or last_diagnostics
                count = stats["written"] + stats["failed"] + stats["filtered"]
                if count == 1 or count % log_interval == 0:
                    log_window()

        workers = [asyncio.create_task(worker()) for _ in range(worker_count)]

        async def finish():
            await asyncio.gather(*workers)
            await results.put(None)

        tasks = [
            *workers,
            asyncio.create_task(read()),
            asyncio.create_task(write_results()),
            asyncio.create_task(finish()),
        ]
        monitor = asyncio.create_task(heartbeat())
        try:
            await asyncio.gather(*tasks)
        finally:
            monitor.cancel()
            for pending_task in tasks:
                pending_task.cancel()
            await asyncio.gather(*tasks, monitor, return_exceptions=True)
            log_window()
    logger.info("Standalone generation finished: %s", stats)
    return stats


@hydra.main(
    config_path="config", config_name="standalone_data_generation", version_base=None
)
def main(config):
    logging.basicConfig(level=logging.INFO)
    asyncio.run(generate(config.standalone_data_generation))


if __name__ == "__main__":
    main()
