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
"""Async SGLang DFlash2 rollout-and-capture client for standalone generation."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep
from typing import Any, Coroutine, Mapping, Sequence, TypeGuard
from uuid import uuid4

from verl_speco.integration.dflash2_contract import (
    DFLASH2_RUNTIME_KEYS,
    dflash2_config_value,
    load_dflash_drafter_config,
    validate_dflash2_drafter_config,
)
from verl_speco.producer.input_reader import SampleFilteredError
from verl_speco.producer.metrics import ProducerDiagnostics
from verl_speco.producer.target_config import resolve_num_hidden_layers_from_config

logger = logging.getLogger(__name__)

TRACE_ID_PARAM = "speco_dflash2_trace_id"
VALID_CAPTURE_MODES = ("trace_dir",)
VALID_TRACE_DELIVERIES = ("custom_params", "rid")
VALID_RS_FILTERS = ("off", "split_rows", "split_shadow")


class SGLangCaptureError(RuntimeError):
    """Terminal capture failure, independent of the per-record skip policy."""


class MissingCaptureError(SGLangCaptureError):
    """A completed rollout produced no readable capture files."""


class _TraceNotReadyError(RuntimeError):
    """Transient visibility gap while waiting for trace segments on shared storage."""

    def __init__(self, message: str, *, missing_files: bool = False):
        super().__init__(message)
        self.missing_files = missing_files


@dataclass(frozen=True)
class SGLangDFlash2Contract:
    """Target/drafter layout verified against SGLang and captured trace rows."""

    target_layer_ids: tuple[int, ...]
    block_size: int
    target_hidden_size: int
    target_model_path: str
    draft_model_path: str

    def capture_metadata(self) -> dict[str, Any]:
        return {
            "hidden_states_layout": "dflash_aux",
            "target_layer_ids": list(self.target_layer_ids),
            "block_size": self.block_size,
            "target_hidden_size": self.target_hidden_size,
        }

    def probe_tokens(self, expected_rs_filter: str | None) -> int:
        return self.block_size + 1 if expected_rs_filter is not None else 2

    @property
    def width(self) -> int:
        return len(self.target_layer_ids) * self.target_hidden_size


@dataclass(frozen=True)
class SGLangRolloutResponse:
    """Completed SGLang `/generate` response paired with its capture handle."""

    capture_id: str
    endpoint_url: str
    prompt_ids: list[int]
    output_ids: list[int]
    meta_info: dict[str, Any]
    timings: dict[str, float]


def _is_nonneg_int(value: Any) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def load_dflash2_contract(
    target_model_path: str | Path,
    draft_model_path: str | Path,
) -> SGLangDFlash2Contract:
    """Read target hidden size and DFlash2 draft metadata from local checkpoints."""
    target_dir = Path(target_model_path)
    draft_dir = Path(draft_model_path)
    target_config_path = target_dir / "config.json"
    draft_config_path = draft_dir / "config.json"
    if not target_config_path.is_file():
        raise FileNotFoundError(
            f"Missing target config.json for SGLang DFlash2 capture: {target_config_path}"
        )
    if not draft_config_path.is_file():
        raise FileNotFoundError(
            f"Missing draft config.json for SGLang DFlash2 capture: {draft_config_path}"
        )

    target_raw = json.loads(target_config_path.read_text(encoding="utf-8"))
    if not isinstance(target_raw, dict):
        raise ValueError(f"{target_config_path} must be a JSON object")
    target_text = target_raw.get("text_config")
    if target_text is None:
        target_text = target_raw
    if not isinstance(target_text, dict):
        raise ValueError(f"text_config in {target_config_path} must be a JSON object")
    hidden_size = target_text.get("hidden_size")
    if not _is_nonneg_int(hidden_size) or hidden_size <= 0:
        raise ValueError(
            f"Target config.json must declare a positive integer hidden_size: {target_config_path}"
        )

    draft_raw = load_dflash_drafter_config(draft_dir)
    if draft_raw is None:
        raise FileNotFoundError(
            f"Missing draft config.json for SGLang DFlash2 capture: {draft_config_path}"
        )
    nested = draft_raw.get("dflash_config", {})
    if not isinstance(nested, Mapping):
        raise ValueError(f"dflash_config must be a mapping in {draft_config_path}")
    # External capture may read nested values first, unlike the online adapters.
    for key in ("target_layer_ids", "block_size", *DFLASH2_RUNTIME_KEYS):
        # Training only falls back to nested values for absent keys.
        for scope, values in (("", draft_raw), ("dflash_config.", nested)):
            if key in values and values[key] is None:
                raise ValueError(
                    f"{scope}{key} is null in {draft_config_path}. Remove the null field "
                    "and keep a valid declaration, or set matching explicit values."
                )
        # Compare JSON types too: Python considers True == 1 and 4.0 == 4.
        if (
            key in draft_raw
            and key in nested
            and json.dumps(draft_raw[key]) != json.dumps(nested[key])
        ):
            raise ValueError(f"Conflicting {key} declarations in {draft_config_path}")
    validate_dflash2_drafter_config(
        draft_dir,
        config=draft_raw,
        engine="SGLang",
        model_path_arg="sglang.draft_model_path",
    )

    for key in DFLASH2_RUNTIME_KEYS:
        value = dflash2_config_value(draft_raw, key)
        if not _is_nonneg_int(value) or value == 0:
            raise ValueError(f"{key} must be a positive integer in {draft_config_path}")

    depth = resolve_num_hidden_layers_from_config(target_raw)
    layers = dflash2_config_value(draft_raw, "target_layer_ids")
    if (
        not isinstance(layers, list)
        or not layers
        or any(not _is_nonneg_int(layer_id) for layer_id in layers)
        or len(set(layers)) != len(layers)
        or (depth is not None and max(layers) >= depth)
    ):
        raise ValueError(
            f"DFlash2 capture requires unique in-range integer target_layer_ids in {draft_config_path}"
        )
    block_size = dflash2_config_value(draft_raw, "block_size")
    if not _is_nonneg_int(block_size) or block_size <= 0:
        raise ValueError(
            f"DFlash2 capture requires a positive integer block_size in {draft_config_path}"
        )

    return SGLangDFlash2Contract(
        target_layer_ids=tuple(layers),
        block_size=int(block_size),
        target_hidden_size=int(hidden_size),
        target_model_path=str(target_dir.resolve()),
        draft_model_path=str(draft_dir.resolve()),
    )


def validate_sglang_sampling(
    sampling: Mapping[str, Any],
    *,
    block_size: int,
    expected_rs_filter: str | None,
) -> dict[str, Any]:
    """Validate and normalize sampling parameters before dispatching to SGLang."""
    if not isinstance(sampling, Mapping):
        raise ValueError("sglang.sampling must be a mapping")
    normalized = {key: value for key, value in sampling.items() if value is not None}
    max_new_tokens = normalized.get("max_new_tokens")
    if (
        max_new_tokens is None
        or not _is_nonneg_int(max_new_tokens)
        or max_new_tokens <= 0
    ):
        raise ValueError("sglang.sampling.max_new_tokens must be a positive integer")
    if "ignore_eos" in sampling and type(sampling["ignore_eos"]) is not bool:
        raise ValueError("sglang.sampling.ignore_eos must be a boolean")
    for key in ("temperature", "top_p"):
        value = normalized.get(key)
        if value is None:
            continue
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError(f"sglang.sampling.{key} must be a finite number")
        if key == "top_p" and not 0 < value <= 1:
            raise ValueError("sglang.sampling.top_p must be in (0, 1]")
        if key == "temperature" and value < 0:
            raise ValueError("sglang.sampling.temperature must be non-negative")
    top_k = normalized.get("top_k")
    if top_k is not None and (type(top_k) is not int or (top_k != -1 and top_k <= 0)):
        raise ValueError("sglang.sampling.top_k must be -1 or a positive integer")
    if expected_rs_filter is not None and expected_rs_filter not in VALID_RS_FILTERS:
        raise ValueError(
            f"sglang.expected_rs_filter must be one of {VALID_RS_FILTERS} or null, got {expected_rs_filter!r}"
        )
    if expected_rs_filter is not None:
        if max_new_tokens < block_size + 1:
            raise ValueError(
                f"sglang.sampling.max_new_tokens ({max_new_tokens}) must be >= block_size + 1 ({block_size + 1}) "
                "to exercise DFlash2 verification"
            )
        temperature = normalized.get("temperature")
        top_p = normalized.get("top_p")
        if temperature is None or float(temperature) <= 0 or top_k == 1:
            raise ValueError(
                "Native Ascend DFlash2 RS capture requires non-greedy sampling "
                "(temperature > 0 and top_k != 1)"
            )
        if expected_rs_filter != "off":
            if (
                top_k is None
                or int(top_k) <= 1
                or top_p is None
                or not (0.0 < float(top_p) < 1.0)
            ):
                raise ValueError(
                    f"RS filter {expected_rs_filter!r} requires nontrivial top_k > 1 and 0 < top_p < 1"
                )
    return normalized


def validate_sglang_server_info(
    server: Mapping[str, Any],
    contract: SGLangDFlash2Contract,
    *,
    capture_mode: str,
    expected_rs_filter: str | None,
    verify_server_paths: bool,
) -> None:
    """Ensure an SGLang endpoint satisfies the DFlash2 capture contract."""
    if capture_mode not in VALID_CAPTURE_MODES:
        raise ValueError(
            f"Unsupported sglang.capture_mode={capture_mode!r}; expected one of {VALID_CAPTURE_MODES}"
        )
    if server.get("dflash2_feature_capture") is False:
        raise ValueError(
            "SGLang server reports dflash2_feature_capture=false; enable the DFlash2 "
            "capture patch and DFLASH2_FEATURE_TRACE_DIR"
        )
    algorithm = str(server.get("speculative_algorithm") or "").upper()
    if algorithm != "DFLASH":
        raise ValueError(
            f"SGLang server must run speculative_algorithm=DFLASH, got {algorithm!r}"
        )
    draft_tokens = server.get("speculative_num_draft_tokens")
    if not _is_nonneg_int(draft_tokens) or draft_tokens != contract.block_size:
        raise ValueError(
            f"SGLang speculative_num_draft_tokens must be an integer matching "
            f"drafter block_size={contract.block_size}, got {draft_tokens!r}"
        )
    if capture_mode == "trace_dir":
        if not server.get("disable_radix_cache") or not server.get(
            "disable_overlap_schedule"
        ):
            raise ValueError(
                "SGLang trace_dir capture requires disable_radix_cache=true and "
                "disable_overlap_schedule=true"
            )
    if expected_rs_filter is not None and not server.get(
        "speculative_use_rejection_sampling"
    ):
        raise ValueError(
            "SGLang server must enable speculative_use_rejection_sampling for native RS capture"
        )
    if verify_server_paths:
        for key, expected in (
            ("model_path", contract.target_model_path),
            ("speculative_draft_model_path", contract.draft_model_path),
        ):
            actual = server.get(key)
            if not actual or str(Path(str(actual)).resolve()) != expected:
                raise ValueError(
                    f"SGLang server {key}={actual!r} does not match configured {expected!r}"
                )


def _sorted_trace_segments(folder: Path) -> list[tuple[int, Path]]:
    """Return trace segment files sorted by parsed numeric start offset."""
    if not folder.is_dir():
        return []
    entries: list[tuple[int, Path]] = []
    for path in folder.glob("*.pt"):
        if not path.is_file():
            raise ValueError(f"Expected a trace file at {path}")
        stem = path.stem
        if not stem or not stem.isascii() or not stem.isdigit():
            raise ValueError(
                f"Invalid trace segment filename {path.name!r} in {folder}; "
                "expected non-negative integer start offset"
            )
        entries.append((int(stem), path))
    entries.sort(key=lambda item: (item[0], item[1].name))
    return entries


def _load_segments_once(
    *,
    folder: Path,
    prompt_ids: list[int],
    served: list[int],
    expected_verify_ct: int,
    contract: SGLangDFlash2Contract,
    expected_rs_filter: str | None,
    require_verify_segment: bool = False,
    cache: dict[Path, tuple[int, int, int, Any]],
) -> tuple[list[Any], set[str], int, int]:
    """Read and validate one snapshot of a trace folder.

    Raises ``_TraceNotReadyError`` for transient visibility gaps (missing folder,
    missing files, late-arriving segment gap, incomplete coverage, or fewer
    verify segments than reported ``spec_verify_ct``). Deterministic corruption
    (overlaps, wrong shapes/dtypes, mismatched tokens, filter conflicts) raises
    ``ValueError`` immediately.
    """
    import torch

    valid_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    segment_entries = _sorted_trace_segments(folder)
    if not segment_entries:
        raise _TraceNotReadyError(
            f"No trace files found in {folder}; verify SGLang DFLASH2_FEATURE_TRACE_DIR",
            missing_files=True,
        )

    total_bytes = 0
    offset = 0
    visible_verify_ct = 0
    tensors: list[torch.Tensor] = []
    observed_filters: set[str] = set()
    observed_dtype: Any = None

    for stem_start, path in segment_entries:
        if stem_start > offset:
            raise _TraceNotReadyError(
                f"Unexpected segment start {stem_start} != expected {offset} at {path}"
                + (" (missing prefill prefix from offset 0)" if offset == 0 else "")
            )
        try:
            stat = path.stat()
            total_bytes += stat.st_size
            identity = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
            cached = cache.get(path)
            if cached is not None and cached[:3] == identity:
                part = cached[3]
            else:
                part = torch.load(path, map_location="cpu", weights_only=True)
        except FileNotFoundError as exc:
            raise _TraceNotReadyError(
                f"Trace segment vanished while loading {path}", missing_files=True
            ) from exc

        if not isinstance(part, dict):
            raise ValueError(f"Invalid trace segment payload at {path}")
        phase = part.get("phase")
        rs_filter = part.get("rs_filter")
        start = part.get("start")
        ids = part.get("token_ids")
        hidden = part.get("hidden_states")

        if not isinstance(rs_filter, str) or not rs_filter:
            raise ValueError(f"Missing rs_filter in trace segment {path}")
        observed_filters.add(rs_filter)
        if expected_rs_filter is not None and rs_filter != expected_rs_filter:
            raise ValueError(
                f"Expected rs_filter={expected_rs_filter!r}, got {rs_filter!r} at {path}"
            )
        if not _is_nonneg_int(start) or start != stem_start:
            raise ValueError(
                f"Trace segment start {start!r} does not match filename offset {stem_start} at {path}"
            )
        if start < offset:
            raise ValueError(
                f"Overlapping segment start {start} < expected {offset} at {path}"
            )
        if (
            ids is None
            or not torch.is_tensor(ids)
            or ids.ndim != 1
            or ids.dtype != torch.int64
            or not ids.numel()
        ):
            raise ValueError(f"Invalid token_ids tensor at {path}")
        if (
            hidden is None
            or not torch.is_tensor(hidden)
            or hidden.shape != (ids.numel(), contract.width)
            or hidden.dtype not in valid_dtypes
        ):
            if hidden is not None and torch.is_tensor(hidden):
                hidden_desc: Any = tuple(hidden.shape)
            else:
                hidden_desc = type(hidden)
            raise ValueError(
                f"Unexpected hidden_states shape/dtype at {path}: "
                f"got {hidden_desc}, {getattr(hidden, 'dtype', None)}, "
                f"expected ({ids.numel()}, {contract.width}) in {valid_dtypes}"
            )
        if observed_dtype is None:
            observed_dtype = hidden.dtype
        elif hidden.dtype != observed_dtype:
            raise ValueError(
                f"Conflicting hidden_states dtypes in {folder}: "
                f"{observed_dtype} vs {hidden.dtype} at {path}"
            )

        end = offset + int(ids.numel())
        if offset < len(prompt_ids):
            if phase != "prefill" or end > len(prompt_ids):
                raise ValueError(f"Invalid prefill span [{offset}, {end}) at {path}")
        else:
            # In SGLang DFlash, block_size == speculative_num_draft_tokens includes
            # the 1 anchor token plus (block_size - 1) draft tokens, so a verify
            # step commits at most block_size rows starting at len(prompt_ids).
            if phase != "verify" or int(ids.numel()) > contract.block_size:
                raise ValueError(f"Invalid verify span [{offset}, {end}) at {path}")
            visible_verify_ct += 1

        # Final verify block may overhang served tokens (including an
        # overhang-only trailing block where offset >= len(served)); clip cleanly.
        keep = min(end, len(served)) - offset
        if keep > 0:
            if ids[:keep].tolist() != served[offset : offset + keep]:
                raise ValueError(
                    f"Captured token_ids disagree with served sequence at {path}"
                )
            tensors.append(hidden[:keep])
        elif offset < len(served):
            raise ValueError(
                f"Captured token_ids disagree with served sequence at {path}"
            )
        # The hook publishes complete segments by atomic rename. Revalidate
        # coverage on every poll, but deserialize unchanged segments only once.
        cache[path] = (*identity, part)
        offset = end

    if len(observed_filters) != 1:
        raise ValueError(
            f"Conflicting rs_filter modes in {folder}: {sorted(observed_filters)}"
        )

    min_required = max(len(prompt_ids), len(served) - 1)
    if not tensors or offset < min_required:
        raise _TraceNotReadyError(
            f"Incomplete DFlash2 trace in {folder}: "
            f"captured {offset} rows for {len(served)} served tokens"
        )
    if expected_verify_ct > 0 and visible_verify_ct < expected_verify_ct:
        raise _TraceNotReadyError(
            f"Incomplete DFlash2 verify segments in {folder}: "
            f"saw {visible_verify_ct} verify segments, expected >= {expected_verify_ct}"
        )
    if require_verify_segment and visible_verify_ct == 0:
        raise _TraceNotReadyError(
            f"DFlash2 trace in {folder} has no verify segment (prefill only)"
        )
    return tensors, observed_filters, total_bytes, visible_verify_ct


def _check_capture_error(folder: Path) -> None:
    marker = folder / "capture_error.json"
    try:
        payload = marker.read_bytes()
    except FileNotFoundError:
        return  # Older hooks and healthy requests have no failure marker.
    except OSError as exc:
        raise SGLangCaptureError(f"Cannot read {marker}: {exc}") from exc
    try:
        failure = json.loads(payload)
    except ValueError as exc:
        raise SGLangCaptureError(f"Invalid {marker}") from exc
    if (
        isinstance(failure, dict)
        and failure.get("code") == "nonzero_first_prefix"
        and _is_nonneg_int(failure.get("prefix_len"))
        and failure["prefix_len"] > 0
    ):
        raise SGLangCaptureError(
            f"Unsupported nonzero_first_prefix: prefix_len={failure['prefix_len']}"
        )
    raise SGLangCaptureError(f"Invalid {marker}")


def _load_segments_with_wait(
    *,
    folder: Path,
    prompt_ids: list[int],
    served: list[int],
    expected_verify_ct: int,
    contract: SGLangDFlash2Contract,
    expected_rs_filter: str | None,
    trace_ready_timeout: float,
    trace_poll_interval: float,
    require_verify_segment: bool = False,
) -> tuple[list[Any], set[str], int, int, float]:
    """Poll briefly for shared-filesystem trace visibility before failing."""
    timeout = max(0.0, float(trace_ready_timeout))
    deadline = perf_counter() + timeout
    poll = max(0.005, float(trace_poll_interval))
    wait_time = 0.0
    cache: dict[Path, tuple[int, int, int, Any]] = {}

    while True:
        _check_capture_error(folder)
        try:
            tensors, filters, total_bytes, verify_ct = _load_segments_once(
                folder=folder,
                prompt_ids=prompt_ids,
                served=served,
                expected_verify_ct=expected_verify_ct,
                contract=contract,
                expected_rs_filter=expected_rs_filter,
                require_verify_segment=require_verify_segment,
                cache=cache,
            )
            return tensors, filters, total_bytes, verify_ct, wait_time
        except _TraceNotReadyError as exc:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                if exc.missing_files:
                    raise MissingCaptureError(str(exc)) from None
                raise ValueError(str(exc)) from None
            sleep_for = min(poll, remaining)
            wait_started = perf_counter()
            sleep(sleep_for)
            wait_time += perf_counter() - wait_started
            poll = min(poll * 1.5, 0.1)


def _prefill_ended_generation(
    output_ids: list[int], meta_info: Mapping[str, Any], sampling: Mapping[str, Any]
) -> bool:
    """SGLang omits speculative stats when prefill produces the only token."""
    count = meta_info.get("completion_tokens")
    reason = meta_info.get("finish_reason")
    if len(output_ids) != 1 or not _is_nonneg_int(count) or count != 1:
        return False
    if not isinstance(reason, dict):
        return False
    return (reason.get("type") == "stop" and not sampling.get("ignore_eos")) or (
        reason.get("type") == "length" and sampling.get("max_new_tokens") == 1
    )


async def _finish_probe_work(work: Coroutine[Any, Any, Any]) -> None:
    """Defer repeated cancellation until the owned read or cleanup finishes."""
    task = asyncio.create_task(work)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # Cancelling to_thread does not stop the filesystem thread. Keep the
        # drain shielded too, and retrieve any late exception before re-raising.
        drain = asyncio.gather(task, return_exceptions=True)
        while not drain.done():
            try:
                await asyncio.shield(drain)
            except asyncio.CancelledError:
                continue
        raise


class SGLangFeatureClientPool:
    """Bounded least-inflight HTTP pool for native SGLang `/generate` endpoints."""

    def __init__(
        self,
        endpoints: list[str],
        *,
        contract: SGLangDFlash2Contract,
        max_inflight_requests: int,
        per_endpoint_concurrency: int,
        request_timeout: float = 600.0,
        max_retries: int = 2,
        endpoint_cooldown: float = 2.0,
        capture_mode: str = "trace_dir",
        trace_id_delivery: str = "custom_params",
        expected_rs_filter: str | None = "split_rows",
        verify_server_paths: bool = True,
        min_verify_rounds: int = 1,
        trace_dir: Path | None = None,
        keep_failed_traces: bool = True,
        probe_capture_on_start: bool = True,
        probe_prompt_ids: list[int] | None = None,
        trace_ready_timeout: float = 2.0,
        probe_sampling: Mapping[str, Any] | None = None,
    ):
        if (
            not isinstance(endpoints, Sequence)
            or isinstance(endpoints, (str, bytes))
            or not endpoints
            or any(not isinstance(url, str) or not url.strip() for url in endpoints)
        ):
            raise ValueError("Configure at least one SGLang endpoint")
        if (
            not _is_nonneg_int(max_inflight_requests)
            or max_inflight_requests <= 0
            or not _is_nonneg_int(per_endpoint_concurrency)
            or per_endpoint_concurrency <= 0
        ):
            raise ValueError(
                "sglang.concurrency and sglang.per_endpoint_concurrency must be positive"
            )
        if any(
            type(value) is bool
            for value in (request_timeout, endpoint_cooldown, trace_ready_timeout)
        ):
            raise ValueError(
                "sglang.request_timeout, endpoint_cooldown and trace_ready_timeout must be finite numbers"
            )
        try:
            req_timeout = float(request_timeout)
            cooldown = float(endpoint_cooldown)
            ready_timeout = float(trace_ready_timeout)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "sglang.request_timeout, endpoint_cooldown and trace_ready_timeout must be finite numbers"
            ) from exc
        if not math.isfinite(req_timeout) or req_timeout <= 0:
            raise ValueError("sglang.request_timeout must be a finite positive number")
        if (
            not _is_nonneg_int(max_retries)
            or not math.isfinite(cooldown)
            or cooldown < 0
        ):
            raise ValueError(
                "sglang.max_retries and sglang.endpoint_cooldown must be finite and non-negative"
            )
        if capture_mode not in VALID_CAPTURE_MODES:
            raise ValueError(
                f"sglang.capture_mode must be one of {VALID_CAPTURE_MODES}, got {capture_mode!r}"
            )
        if trace_id_delivery not in VALID_TRACE_DELIVERIES:
            raise ValueError(
                f"sglang.trace_id_delivery must be one of {VALID_TRACE_DELIVERIES}, got {trace_id_delivery!r}"
            )
        if not _is_nonneg_int(min_verify_rounds):
            raise ValueError("sglang.min_verify_rounds must be non-negative")
        if not math.isfinite(ready_timeout) or ready_timeout < 0:
            raise ValueError(
                "sglang.trace_ready_timeout must be finite and non-negative"
            )
        if probe_prompt_ids is not None:
            if (
                not isinstance(probe_prompt_ids, (list, tuple))
                or not probe_prompt_ids
                or any(not _is_nonneg_int(tok) for tok in probe_prompt_ids)
            ):
                raise ValueError(
                    "sglang.probe_prompt_ids must be a non-empty list of non-negative integers"
                )

        self.endpoints = [str(url).rstrip("/") for url in endpoints]
        self.contract = contract
        self.max_inflight_requests = int(max_inflight_requests)
        self.per_endpoint_concurrency = int(per_endpoint_concurrency)
        self.request_timeout = float(request_timeout)
        self.max_retries = int(max_retries)
        self.endpoint_cooldown = float(endpoint_cooldown)
        self.capture_mode = capture_mode
        self.trace_id_delivery = trace_id_delivery
        self.expected_rs_filter = expected_rs_filter
        self.verify_server_paths = bool(verify_server_paths)
        self.min_verify_rounds = int(min_verify_rounds)
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.keep_failed_traces = bool(keep_failed_traces)
        self.probe_capture_on_start = bool(probe_capture_on_start)
        self.probe_prompt_ids = (
            [int(tok) for tok in probe_prompt_ids]
            if probe_prompt_ids is not None
            else [1]
        )
        self.trace_ready_timeout = float(trace_ready_timeout)
        self.probe_sampling = dict(probe_sampling or {})

        self.diagnostics = ProducerDiagnostics()
        self.clients: list[Any] = []
        self.slots: list[asyncio.Semaphore] = []
        self.inflight: list[int] = []
        self.global_semaphore = asyncio.Semaphore(self.max_inflight_requests)
        self.server_infos: list[dict[str, Any]] = []
        self.probe_count = 0

    def _build_generate_payload(
        self,
        prompt_ids: list[int],
        sampling: Mapping[str, Any],
        capture_id: str,
        *,
        sample_id: str | None = None,
    ) -> dict[str, Any]:
        req_sampling = dict(sampling)
        payload: dict[str, Any] = {
            "input_ids": prompt_ids,
            "stream": False,
            "sampling_params": req_sampling,
        }
        if self.trace_id_delivery == "custom_params":
            custom_params = dict(req_sampling.get("custom_params") or {})
            custom_params[TRACE_ID_PARAM] = capture_id
            req_sampling["custom_params"] = custom_params
            if sample_id:
                payload["rid"] = f"{sample_id}-{uuid4().hex[:8]}"
        else:
            payload["rid"] = capture_id
        return payload

    def _cleanup_trace_folder(self, capture_id: str) -> None:
        if self.trace_dir is None:
            return
        folder = self.trace_dir / capture_id
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)

    async def _probe_endpoint_capture(self, client: Any, endpoint: str) -> None:
        if self.trace_dir is None:
            raise ValueError(
                "sglang.trace_dir is required when probe_capture_on_start=true"
            )
        probe_id = f"speco-feature-{uuid4().hex}"
        probe_prompt = list(self.probe_prompt_ids)
        sampling = {
            key: value
            for key, value in self.probe_sampling.items()
            if key in {"temperature", "top_k", "top_p"} and value is not None
        }
        min_probe_tokens = self.contract.probe_tokens(self.expected_rs_filter)
        sampling["max_new_tokens"] = min_probe_tokens
        sampling["ignore_eos"] = True
        payload = self._build_generate_payload(
            probe_prompt, sampling, probe_id, sample_id="startup-probe"
        )
        self.probe_count += 1
        try:
            response = await client.post("generate", json=payload)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Invalid /generate JSON response")
            output_ids = body.get("output_ids")
            meta_info = body.get("meta_info")
            if not isinstance(meta_info, dict) or not _is_nonneg_int(
                meta_info.get("spec_verify_ct")
            ):
                raise ValueError("Missing or invalid meta_info.spec_verify_ct")
            if (
                not isinstance(output_ids, list)
                or len(output_ids) < 2
                or any(not _is_nonneg_int(tok) for tok in output_ids)
            ):
                raise ValueError(
                    f"Startup probe returned insufficient output_ids ({output_ids!r}); "
                    "need >= 2 tokens to verify prefill and verify capture hooks"
                )
            verify_rounds = meta_info["spec_verify_ct"]
            if verify_rounds < 1:
                raise ValueError(
                    f"Startup probe ran {verify_rounds} verify rounds (expected >= 1)"
                )
            served = probe_prompt + list(output_ids)
            read = asyncio.to_thread(
                _load_segments_with_wait,
                folder=self.trace_dir / probe_id,
                prompt_ids=probe_prompt,
                served=served,
                expected_verify_ct=verify_rounds,
                contract=self.contract,
                expected_rs_filter=self.expected_rs_filter,
                trace_ready_timeout=self.trace_ready_timeout,
                trace_poll_interval=0.02,
                require_verify_segment=True,
            )
            await _finish_probe_work(read)
        except Exception as exc:
            raise SGLangCaptureError(
                f"Startup capture probe failed for endpoint={endpoint} "
                f"capture_id={probe_id} trace_dir={self.trace_dir}: {exc}. "
                "Verify the SGLang DFlash2 capture patch is installed, "
                f"trace_id_delivery={self.trace_id_delivery!r} matches the server hook, "
                f"and DFLASH2_FEATURE_TRACE_DIR maps to {self.trace_dir}."
            ) from exc
        finally:
            await _finish_probe_work(
                asyncio.to_thread(self._cleanup_trace_folder, probe_id)
            )

    async def start(self) -> None:
        import httpx

        limits = httpx.Limits(
            max_connections=max(100, self.per_endpoint_concurrency * 2),
            max_keepalive_connections=max(20, self.per_endpoint_concurrency),
        )
        self.clients = [
            httpx.AsyncClient(
                base_url=endpoint + "/",
                timeout=self.request_timeout,
                limits=limits,
            )
            for endpoint in self.endpoints
        ]
        self.slots = [
            asyncio.Semaphore(self.per_endpoint_concurrency) for _ in self.endpoints
        ]
        self.inflight = [0 for _ in self.endpoints]

        async def probe(client: Any, endpoint: str) -> dict[str, Any]:
            response = await client.get("server_info")
            response.raise_for_status()
            info = response.json()
            if not isinstance(info, dict):
                raise ValueError(f"Invalid /server_info payload from {endpoint}")
            validate_sglang_server_info(
                info,
                self.contract,
                capture_mode=self.capture_mode,
                expected_rs_filter=self.expected_rs_filter,
                verify_server_paths=self.verify_server_paths,
            )
            if self.capture_mode == "trace_dir" and self.probe_capture_on_start:
                context = info.get("context_length")
                if (
                    _is_nonneg_int(context)
                    and context
                    and (
                        len(self.probe_prompt_ids)
                        + self.contract.probe_tokens(self.expected_rs_filter)
                        > context
                    )
                ):
                    raise ValueError(
                        f"sglang.probe_prompt_ids plus probe output exceed context_length={context} at {endpoint}"
                    )
                await self._probe_endpoint_capture(client, endpoint)
            return info

        probes = [
            asyncio.create_task(probe(client, endpoint))
            for client, endpoint in zip(self.clients, self.endpoints)
        ]
        try:
            self.server_infos = list(await asyncio.gather(*probes))
            if not self.probe_capture_on_start and any(
                info.get("dflash2_feature_capture") is not True
                for info in self.server_infos
            ):
                logger.warning(
                    "SGLang capture capability unverified: startup probe disabled and server capability unknown"
                )
            if self.probe_count > 0:
                logger.info(
                    "SGLang startup capture probe passed on %d endpoint(s) (probes=%d)",
                    len(self.endpoints),
                    self.probe_count,
                )
        except BaseException:
            for task in probes:
                task.cancel()

            async def drain_and_close() -> None:
                await asyncio.gather(*probes, return_exceptions=True)
                await self.close()

            await _finish_probe_work(drain_and_close())
            raise

    async def close(self) -> None:
        if self.clients:
            await asyncio.gather(
                *(client.aclose() for client in self.clients),
                return_exceptions=True,
            )
            self.clients = []

    async def generate_and_capture(
        self,
        prompt_ids: list[int],
        sampling: Mapping[str, Any],
        *,
        sample_id: str | None = None,
    ) -> SGLangRolloutResponse:
        if not self.clients:
            raise RuntimeError("SGLangFeatureClientPool.start() must be called first")

        import httpx

        previous: int | None = None
        timings = {
            "global_wait": 0.0,
            "endpoint_wait": 0.0,
            "http": 0.0,
            "retry_backoff": 0.0,
        }
        for attempt in range(self.max_retries + 1):
            capture_id = f"speco-feature-{uuid4().hex}"
            payload = self._build_generate_payload(
                prompt_ids, sampling, capture_id, sample_id=sample_id
            )

            global_wait_started = perf_counter()
            async with self.global_semaphore:
                timings["global_wait"] += perf_counter() - global_wait_started
                candidates = [i for i in range(len(self.clients)) if i != previous] or [
                    0
                ]
                index = min(candidates, key=lambda i: (self.inflight[i], i))
                previous = index
                self.inflight[index] += 1
                try:
                    endpoint_wait_started = perf_counter()
                    async with self.slots[index]:
                        timings["endpoint_wait"] += (
                            perf_counter() - endpoint_wait_started
                        )
                        http_started = perf_counter()
                        self.diagnostics.http_start()
                        try:
                            response = await self.clients[index].post(
                                "generate", json=payload
                            )
                        finally:
                            timings["http"] += perf_counter() - http_started
                            self.diagnostics.http_finish()
                        response.raise_for_status()
                        body = response.json()
                    if not isinstance(body, dict):
                        raise ValueError("Invalid /generate JSON response")
                    output_ids = body.get("output_ids")
                    meta_info = body.get("meta_info")
                    if not isinstance(meta_info, dict):
                        raise ValueError("Invalid meta_info")
                    if (
                        not isinstance(output_ids, list)
                        or not output_ids
                        or any(not _is_nonneg_int(tok) for tok in output_ids)
                    ):
                        raise ValueError(
                            f"SGLang /generate returned empty or invalid output_ids for {capture_id}"
                        )
                    if sampling.get("ignore_eos") and len(output_ids) != int(
                        sampling["max_new_tokens"]
                    ):
                        raise ValueError(
                            f"Expected {sampling['max_new_tokens']} tokens with ignore_eos=true, "
                            f"got {len(output_ids)} for {capture_id}"
                        )
                    if "spec_verify_ct" not in meta_info and _prefill_ended_generation(
                        output_ids, meta_info, sampling
                    ):
                        meta_info = {**meta_info, "spec_verify_ct": 0}
                    verify_rounds = meta_info.get("spec_verify_ct")
                    if not _is_nonneg_int(verify_rounds):
                        raise ValueError("Missing or invalid meta_info.spec_verify_ct")
                    if verify_rounds < self.min_verify_rounds:
                        # A published failure takes precedence over normal filtering.
                        if self.trace_dir is not None:
                            await _finish_probe_work(
                                asyncio.to_thread(
                                    _check_capture_error, self.trace_dir / capture_id
                                )
                            )
                        # Valid short completion hitting EOS before verification:
                        # filter immediately without pointless HTTP retries.
                        if not self.keep_failed_traces:
                            await asyncio.to_thread(
                                self._cleanup_trace_folder, capture_id
                            )
                        raise SampleFilteredError(
                            f"SGLang request {capture_id} ran {verify_rounds} verify rounds "
                            f"(required >= {self.min_verify_rounds})"
                        )
                    return SGLangRolloutResponse(
                        capture_id=capture_id,
                        endpoint_url=self.endpoints[index],
                        prompt_ids=prompt_ids,
                        output_ids=output_ids,
                        meta_info=meta_info,
                        timings=timings,
                    )
                except SampleFilteredError:
                    raise
                except (httpx.HTTPError, ValueError, SGLangCaptureError) as exc:
                    service_error = isinstance(exc, httpx.TransportError) or (
                        isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.is_server_error
                    )
                    retry = service_error and attempt < self.max_retries
                    if retry or not self.keep_failed_traces:
                        await asyncio.to_thread(self._cleanup_trace_folder, capture_id)
                    if not retry:
                        if (
                            isinstance(exc, httpx.HTTPStatusError)
                            and exc.response.is_client_error
                        ):
                            raise
                        raise SGLangCaptureError(
                            f"endpoint={self.endpoints[index]} sample_id={sample_id} "
                            f"capture_id={capture_id}: {exc}"
                        ) from exc
                    backoff_started = perf_counter()
                    await asyncio.sleep(self.endpoint_cooldown)
                    timings["retry_backoff"] += perf_counter() - backoff_started
                finally:
                    self.inflight[index] -= 1

        raise RuntimeError("Unreachable retry exhaustion in SGLangFeatureClientPool")


def read_and_validate_trace(
    *,
    trace_dir: Path,
    response: SGLangRolloutResponse,
    contract: SGLangDFlash2Contract,
    expected_rs_filter: str | None,
    min_supervised_tokens: int,
    validate_outputs: bool,
    keep_failed_traces: bool,
    sample_id: str,
    sequence_no: int,
    source_metadata: Mapping[str, Any],
    sampling_params: Mapping[str, Any],
    request_concurrency: int,
    timings: dict[str, Any],
    trace_ready_timeout: float = 2.0,
    trace_poll_interval: float = 0.02,
):
    """Load, validate and align one request's prefill/verify trace into a DraftFeatureSample."""
    import torch

    from verl_speco.trainer.feature_store import DraftFeatureSample

    folder = trace_dir / response.capture_id
    succeeded = False
    try:
        load_started = perf_counter()
        prompt_ids = list(response.prompt_ids)
        served = prompt_ids + list(response.output_ids)
        meta_info = response.meta_info
        expected_verify_ct = int(meta_info.get("spec_verify_ct") or 0)

        tensors, observed_filters, total_bytes, _, wait_time = _load_segments_with_wait(
            folder=folder,
            prompt_ids=prompt_ids,
            served=served,
            expected_verify_ct=expected_verify_ct,
            contract=contract,
            expected_rs_filter=expected_rs_filter,
            trace_ready_timeout=trace_ready_timeout,
            trace_poll_interval=trace_poll_interval,
        )
        timings["file_bytes"] = total_bytes
        timings["trace_wait"] = wait_time
        timings["trace_load"] = max(0.0, perf_counter() - load_started - wait_time)

        validate_started = perf_counter()
        rows = torch.cat(tensors, dim=0).contiguous()
        tensors.clear()
        kept = int(rows.size(0))
        supervised_tokens = kept - len(prompt_ids)
        if supervised_tokens < min_supervised_tokens:
            raise SampleFilteredError(
                f"Trace for {response.capture_id} has only {supervised_tokens} supervised "
                f"response tokens (required >= {min_supervised_tokens})"
            )
        if validate_outputs and any(
            not torch.isfinite(chunk).all().item() for chunk in rows.split(256)
        ):
            raise ValueError(
                f"Non-finite hidden_states values in trace for {response.capture_id}"
            )
        timings["trace_validate"] = perf_counter() - validate_started

        rs_filter_value = next(iter(observed_filters))
        input_ids = torch.tensor(served[:kept], dtype=torch.long)
        loss_mask = (torch.arange(kept) >= len(prompt_ids)).float()
        sample_metadata: dict[str, Any] = {
            "sample_id": sample_id,
            "sequence_no": int(sequence_no),
            "source": "standalone_sglang_dflash2_rollout",
            "sglang_capture_version": 2,
            **contract.capture_metadata(),
            "hidden_dtype": str(rows.dtype).replace("torch.", ""),
            "target_model_path": contract.target_model_path,
            "drafter_model_path": contract.draft_model_path,
            "request_id": response.capture_id,
            "endpoint_url": response.endpoint_url,
            "rs_filter": rs_filter_value,
            "request_concurrency": int(request_concurrency),
            "prompt_length": len(prompt_ids),
            "response_length": len(response.output_ids),
            "sequence_length": kept,
            "loss_tokens": int(supervised_tokens),
            "spec_verify_ct": expected_verify_ct,
            "spec_num_correct_drafts": int(
                meta_info.get("spec_num_correct_drafts", 0) or 0
            ),
            "sampling_params": dict(sampling_params),
            "source_metadata": {
                key: value
                for key, value in source_metadata.items()
                if key != "prompt_ids"
            },
        }
        if (
            "spec_num_proposed_drafts" in meta_info
            and meta_info["spec_num_proposed_drafts"] is not None
        ):
            sample_metadata["spec_num_proposed_drafts"] = int(
                meta_info["spec_num_proposed_drafts"]
            )
        sample = DraftFeatureSample(
            input_ids=input_ids,
            loss_mask=loss_mask,
            hidden_states=rows,
            algorithm="DFLASH2",
            metadata=sample_metadata,
        )
        succeeded = True
        return sample
    finally:
        if folder.exists() and (succeeded or not keep_failed_traces):
            cleanup_started = perf_counter()
            shutil.rmtree(folder, ignore_errors=True)
            timings["cleanup_io"] = perf_counter() - cleanup_started


class TorchShardResumeWriter:
    """Append-safe TorchShardFeatureStore writer with fast committed-ID resume."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_samples_per_shard: int = 8,
        metadata: dict[str, Any] | None = None,
    ):
        from verl_speco.trainer.feature_store import TorchShardFeatureStore

        if max_samples_per_shard <= 0:
            raise ValueError("sglang.max_samples_per_shard must be positive")
        self.path = Path(path)
        self.max_samples_per_shard = int(max_samples_per_shard)
        self.sidecar_path = Path(str(self.path) + ".committed.jsonl")
        self.store = TorchShardFeatureStore(
            self.path,
            max_samples_per_shard=self.max_samples_per_shard,
            metadata=metadata,
            strict_schema=True,
        )
        self.committed_count = 0
        self._buffer: list[tuple[Any, str]] = []
        self._sidecar: Any = None
        self._closed = False
        self._failed = False

    def _sidecar_stream(self):
        if self._sidecar is None:
            self._sidecar = self.sidecar_path.open("a", encoding="utf-8")
        return self._sidecar

    def commit(self, sample: Any, sample_id: str) -> None:
        if self._closed:
            raise RuntimeError("TorchShardResumeWriter is closed")
        if self._failed:
            raise RuntimeError(
                "TorchShardResumeWriter entered a failed state; reopen to resume safely"
            )
        self._buffer.append((sample, sample_id))
        if len(self._buffer) >= self.max_samples_per_shard:
            self.flush()

    def flush(self) -> list[str]:
        if self._failed or not self._buffer:
            return []
        batch = self._buffer
        self._buffer = []
        samples = [sample for sample, _ in batch]
        sample_ids = [sample_id for _, sample_id in batch]
        try:
            shard_name, keys = self.store.write_one_shard(samples)
        except Exception:
            self._failed = True
            raise
        if shard_name:
            self.committed_count += len(keys)
            try:
                stream = self._sidecar_stream()
                stream.write(
                    json.dumps(
                        {"path": shard_name, "sample_ids": sample_ids},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                stream.flush()
            except Exception:
                self._failed = True
                raise
        return keys

    def close(self) -> None:
        if self._closed:
            return
        try:
            if not self._failed:
                self.flush()
        finally:
            self._closed = True
            if self._sidecar is not None:
                self._sidecar.close()
                self._sidecar = None


def load_torch_shard_committed_ids(
    output: Path, *, require_counts: bool = False
) -> set[str]:
    """Recover committed sample IDs from a TorchShardFeatureStore directory."""
    import torch

    from verl_speco.producer.hidden_states_store import repair_jsonl_tail

    manifest_path = output / "manifest.jsonl"
    sidecar_path = Path(str(output) + ".committed.jsonl")
    repair_jsonl_tail(manifest_path)
    repair_jsonl_tail(sidecar_path)

    sidecar_by_shard: dict[str, list[str]] = {}
    if sidecar_path.exists():
        with sidecar_path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    not isinstance(row, dict)
                    or not isinstance(row.get("path"), str)
                    or not row["path"]
                    or not isinstance(row.get("sample_ids"), list)
                    or not row["sample_ids"]
                    or not all(isinstance(i, str) and i for i in row["sample_ids"])
                ):
                    raise ValueError(
                        f"Invalid committed IDs at {sidecar_path}:{number}"
                    )
                if row["path"] in sidecar_by_shard:
                    raise ValueError(
                        f"Duplicate shard {row['path']} at {sidecar_path}:{number}"
                    )
                sidecar_by_shard[row["path"]] = row["sample_ids"]

    committed_shards: dict[str, int | None] = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                entry = json.loads(line)
                name = entry.get("path") if isinstance(entry, dict) else None
                if not isinstance(name, str) or not name:
                    raise ValueError(f"Invalid shard path at {manifest_path}:{number}")
                if name in committed_shards:
                    raise ValueError(
                        f"Duplicate shard {name} at {manifest_path}:{number}"
                    )
                count = entry.get("num_samples")
                ids = sidecar_by_shard.get(name)
                # ID extraction can read legacy shards, but training enumerates
                # zero keys for a path-only entry. Never resume generation on it.
                if require_counts or ids is not None or "num_samples" in entry:
                    if not _is_nonneg_int(count) or count == 0:
                        raise ValueError(
                            f"Invalid num_samples at {manifest_path}:{number}"
                        )
                if ids is not None and (len(ids) != count or len(set(ids)) != len(ids)):
                    raise ValueError(
                        f"Inconsistent committed IDs for {name} in {sidecar_path}. "
                        "Check the shard and manifest before rebuilding the index."
                    )
                committed_shards[name] = count

    missing_in_manifest = [
        shard_name
        for shard_name in sidecar_by_shard
        if shard_name not in committed_shards
    ]
    if missing_in_manifest:
        raise RuntimeError(
            f"Resume aborted: {sidecar_path} records committed shard(s) "
            f"{missing_in_manifest} missing from {manifest_path}; "
            "refusing to overwrite existing shards"
        )
    if not committed_shards:
        return set()

    completed: set[str] = set()
    for shard_name, count in committed_shards.items():
        shard_path = output / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(
                f"Committed torch_shard file missing during resume: {shard_path}"
            )
        if shard_name in sidecar_by_shard:
            ids = sidecar_by_shard[shard_name]
            if not completed.isdisjoint(ids):
                raise ValueError(f"Duplicate sample ID in {shard_name}")
            completed.update(ids)
            continue
        try:
            payload = torch.load(shard_path, map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError(
                "Safe torch_shard resume requires PyTorch with torch.load(..., weights_only=True); "
                f"refusing unrestricted pickle deserialization for {shard_path}"
            ) from exc
        samples = payload.get("samples") if isinstance(payload, dict) else None
        if not isinstance(samples, list) or not samples:
            raise ValueError(f"Invalid samples in {shard_name}")
        if count is not None and len(samples) != count:
            raise ValueError(f"Inconsistent sample count for {shard_name}")
        for index, sample in enumerate(samples):
            metadata = sample.get("metadata") if isinstance(sample, dict) else None
            sample_id = (
                metadata.get("sample_id") if isinstance(metadata, dict) else None
            )
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(f"Invalid sample_id in {shard_name}:{index}")
            if sample_id in completed:
                raise ValueError(f"Duplicate sample ID in {shard_name}")
            completed.add(sample_id)
    return completed
