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
"""JSONL, JSON-array and Parquet input and token preparation for the Producer."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
from array import array
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import torch

from verl_speco.data.parse import clean_conversation_roles

logger = logging.getLogger(__name__)
DEFAULT_MAX_JSONL_LINE_BYTES = 0
DEFAULT_MAX_INDEXED_RECORDS = 10_000_000
# Arrays are materialized in memory. Large datasets must use JSONL/Parquet.
DEFAULT_MAX_JSON_ARRAY_BYTES = 0


def _bounded_jsonl_line(stream, limit: int) -> bytes:
    line = stream.readline(limit + 1) if limit else stream.readline()
    if limit and len(line) > limit:
        raise ValueError(f"JSONL input line exceeds max_jsonl_line_bytes={limit}")
    return line


class SampleFilteredError(ValueError):
    """A parsed sample is valid JSON but must not be trained on.

    Raised for rows whose feature window leaves too few supervised tokens or
    cuts the supervised response. Callers skip the row and pull the next input
    instead of aborting the Producer.
    """


@dataclass(frozen=True)
class InputRecord:
    sequence_no: int
    sample_id: str
    prompt: str | tuple[dict[str, str], ...]
    response: str | None
    source_metadata: dict[str, Any]
    tools: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class TokenizedRequest:
    sequence_no: int
    sample_id: str
    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    position_ids: torch.Tensor
    feature_positions: torch.Tensor
    draft_position_ids: torch.Tensor
    source_metadata: dict[str, Any]
    vllm_prompt_token_ids: tuple[int, ...]
    source_route: int | None = None
    source_plan_sha256: str | None = None

    @property
    def prompt_token_ids(self) -> list[int]:
        return list(self.vllm_prompt_token_ids)


@dataclass(frozen=True)
class GenerationRequest:
    """One prompt-only row that needs target-model response generation."""

    sequence_no: int
    sample_id: str
    prompt_token_ids: tuple[int, ...]
    max_tokens: int
    source_metadata: dict[str, Any]
    source_route: int | None = None
    source_plan_sha256: str | None = None


def iter_input_records(
    path: str | os.PathLike[str],
    *,
    on_error: str = "skip",
    max_consecutive_errors: int = 20,
    parser_strict_roles: bool = False,
    max_jsonl_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
    max_json_array_bytes: int = DEFAULT_MAX_JSON_ARRAY_BYTES,
) -> Iterator[InputRecord]:
    """Yield prompt/response records from one JSONL, JSON-array or Parquet file.

    Args:
        path: Input file.
        on_error: ``skip`` drops an unparseable JSON line or malformed record,
            warns, and counts it; ``raise`` aborts on the first failure.
        max_consecutive_errors: In ``skip`` mode, escalate to a hard error after
            this many consecutive skipped rows (circuit breaker).
        parser_strict_roles: Disable tolerant role cleaning.
    """
    if on_error not in {"skip", "raise"}:
        raise ValueError(f"on_error must be 'skip' or 'raise', got {on_error!r}")
    if max_consecutive_errors < 0:
        raise ValueError("max_consecutive_errors must be >= 0")
    if type(max_jsonl_line_bytes) is not int or max_jsonl_line_bytes < 0:
        raise ValueError("max_jsonl_line_bytes must be a non-negative integer")

    if type(max_json_array_bytes) is not int or max_json_array_bytes < 0:
        raise ValueError("max_json_array_bytes must be a non-negative integer")

    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Producer input file not found: {input_path}")

    state = {"consecutive": 0, "skipped": 0}

    def handle_error(location: str, error: Exception) -> None:
        if on_error == "raise":
            raise ValueError(
                f"Producer input at {location} is invalid: {error}"
            ) from error
        state["consecutive"] += 1
        state["skipped"] += 1
        logger.warning(
            "Skipping invalid Producer input at %s (consecutive: %d/%d): %s",
            location,
            state["consecutive"],
            max_consecutive_errors,
            error,
        )
        if state["consecutive"] > max_consecutive_errors:
            raise RuntimeError(
                f"Exceeded max_consecutive_errors={max_consecutive_errors} while "
                f"reading {input_path} (last: {location}): {error}"
            ) from error

    sequence_no = 0
    for location, payload in _iter_payloads(
        input_path, handle_error, max_jsonl_line_bytes, max_json_array_bytes
    ):
        try:
            record = _record_from_payload(
                payload, location, sequence_no, parser_strict_roles
            )
        except Exception as error:  # noqa: BLE001 - policy decides skip vs raise
            handle_error(location, error)
            continue
        state["consecutive"] = 0
        yield record
        sequence_no += 1


class ShuffledInputUnsupportedError(ValueError):
    """The input format cannot be indexed for shuffled replay (e.g. Parquet)."""


class ShuffledJsonlReader:
    """Shuffled replay of JSONL offsets or in-memory JSON-array records.

    Replacement for buffering the parsed dataset in memory: the index pass
    stores one (byte offset, line number) pair per non-empty line and records
    are re-read lazily in the caller's order, so memory stays at a few bytes
    per line instead of one parsed record per line.
    JSON arrays are loaded once in memory; use JSONL for large datasets.

    Parsing and the ``on_error`` policy match :func:`iter_input_records`. The
    ``max_consecutive_errors`` breaker counts consecutive failures in the
    shuffled order, which is a different grouping than the sequential order.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        on_error: str = "skip",
        max_consecutive_errors: int = 20,
        parser_strict_roles: bool = False,
        source_field: str | None = None,
        stable_source_ids: bool = False,
        max_jsonl_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
        max_json_array_bytes: int = DEFAULT_MAX_JSON_ARRAY_BYTES,
        max_indexed_records: int = DEFAULT_MAX_INDEXED_RECORDS,
        verify_indexed_input: bool = False,
    ) -> None:
        if on_error not in {"skip", "raise"}:
            raise ValueError(f"on_error must be 'skip' or 'raise', got {on_error!r}")
        if max_consecutive_errors < 0:
            raise ValueError("max_consecutive_errors must be >= 0")
        if type(stable_source_ids) is not bool:
            raise ValueError("stable_source_ids must be a boolean")
        if (
            type(max_jsonl_line_bytes) is not int
            or max_jsonl_line_bytes < 0
            or type(max_indexed_records) is not int
            or max_indexed_records < 0
        ):
            raise ValueError(
                "JSONL line and index limits must be non-negative integers"
            )
        if type(verify_indexed_input) is not bool:
            raise ValueError("verify_indexed_input must be a boolean")
        if type(max_json_array_bytes) is not int or max_json_array_bytes < 0:
            raise ValueError("max_json_array_bytes must be a non-negative integer")
        input_path = Path(path)
        if not input_path.is_file():
            raise FileNotFoundError(f"Producer input file not found: {input_path}")
        if _is_parquet(input_path):
            raise ShuffledInputUnsupportedError(
                f"Shuffled replay needs JSONL or JSON-array input, got {input_path}"
            )
        self._input_path = input_path
        self._on_error = on_error
        self._max_consecutive_errors = max_consecutive_errors
        self._parser_strict_roles = parser_strict_roles
        self._offsets = array("q")
        self._line_numbers = array("q")
        self._source_field = source_field
        self._stable_source_ids = stable_source_ids
        self._line_limit = (
            (
                min(max_jsonl_line_bytes, 4 * 1024 * 1024)
                if max_jsonl_line_bytes
                else 4 * 1024 * 1024
            )
            if source_field
            else max_jsonl_line_bytes
        )
        self._verify_lines = bool(source_field or verify_indexed_input)
        self._source_labels: list[str] = []
        self._line_digests = bytearray()
        unique_sources: dict[str, str] = {}
        before = self._signature(input_path.stat())
        self._payloads = (
            _load_json_array(input_path, max_json_array_bytes)
            if _is_json_array(input_path)
            else None
        )
        if self._payloads is not None:
            if max_indexed_records and len(self._payloads) > max_indexed_records:
                raise ValueError("JSON input exceeds max_indexed_records")
            if source_field:
                if len(self._payloads) > 1_000_000:
                    raise ValueError(
                        "Source-proportional input exceeds 1000000 records"
                    )
                for payload in self._payloads:
                    label = (
                        payload.get(source_field) if isinstance(payload, dict) else None
                    )
                    if not isinstance(label, str) or not label or len(label) > 1024:
                        raise ValueError(f"Invalid source label at {input_path}")
                    if label not in unique_sources and len(unique_sources) >= 256:
                        raise ValueError(
                            "Source-proportional input exceeds 256 sources"
                        )
                    self._source_labels.append(unique_sources.setdefault(label, label))
            self._source_signature = self._signature(input_path.stat())
            if before != self._source_signature:
                raise ValueError("JSON input changed during indexing")
            return
        with input_path.open("rb") as input_file:
            initial_stat = os.fstat(input_file.fileno())
            offset = 0
            line_number = 0
            while True:
                raw_line = _bounded_jsonl_line(input_file, self._line_limit)
                if not raw_line:
                    break
                line_number += 1
                if raw_line.strip():
                    if (
                        max_indexed_records
                        and len(self._offsets) >= max_indexed_records
                    ):
                        raise ValueError(
                            f"JSONL input exceeds max_indexed_records={max_indexed_records}"
                        )
                    if source_field:
                        if len(self._offsets) >= 1_000_000:
                            raise ValueError(
                                "Source-proportional input exceeds 1000000 records"
                            )
                        try:
                            payload = json.loads(raw_line)
                            label = payload[source_field]
                        except (
                            UnicodeDecodeError,
                            json.JSONDecodeError,
                            KeyError,
                            TypeError,
                        ) as exc:
                            raise ValueError(
                                f"Invalid source label at {input_path}:{line_number}"
                            ) from exc
                        if not isinstance(label, str) or not label or len(label) > 1024:
                            raise ValueError(
                                f"Invalid source label at {input_path}:{line_number}"
                            )
                        if label not in unique_sources and len(unique_sources) >= 256:
                            raise ValueError(
                                "Source-proportional input exceeds 256 sources"
                            )
                        label = unique_sources.setdefault(label, label)
                        self._source_labels.append(label)
                    if self._verify_lines:
                        self._line_digests.extend(hashlib.sha256(raw_line).digest())
                    self._offsets.append(offset)
                    self._line_numbers.append(line_number)
                offset += len(raw_line)
            final_stat = os.fstat(input_file.fileno())
        self._source_signature = self._signature(final_stat)
        if (
            self._signature(initial_stat) != self._source_signature
            or self._signature(input_path.stat()) != self._source_signature
        ):
            raise ValueError("JSONL input changed during indexing")

    @staticmethod
    def _signature(stat: os.stat_result) -> tuple[int, int, int, int]:
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _check_input(self, input_file) -> None:
        if (
            self._signature(os.fstat(input_file.fileno())) != self._source_signature
            or self._signature(self._input_path.stat()) != self._source_signature
        ):
            raise ValueError("JSONL input changed after indexing")

    def source_proportional_order(self, *, seed: int | None = None) -> Iterator[int]:
        """Visit every original row once, distributing source counts over the epoch."""
        if not self._source_field:
            raise ValueError("Source-proportional order requires a source field")
        groups: dict[str, deque[int]] = {
            label: deque() for label in sorted(set(self._source_labels))
        }
        if seed is None:
            indices: Iterable[int] = range(self.record_count)
        else:
            import numpy as np

            indices = np.random.default_rng(seed).permutation(self.record_count)
        for index in indices:
            groups[self._source_labels[int(index)]].append(int(index))
        counts = Counter(self._source_labels)
        used: Counter[str] = Counter()
        total = self.record_count
        for position in range(total):
            eligible = (label for label, group in groups.items() if group)
            label = max(
                eligible,
                key=lambda name: counts[name] * (position + 1) - used[name] * total,
            )
            used[label] += 1
            yield groups[label].popleft()

    @property
    def record_count(self) -> int:
        if self._payloads is not None:
            return len(self._payloads)
        return len(self._offsets)

    def iter_records(self, order: Iterable[int]) -> Iterator[InputRecord]:
        """Yield the record at ``self._offsets[i]`` for each ``i`` in ``order``."""
        state = {"consecutive": 0, "skipped": 0}

        def handle_error(location: str, error: Exception) -> None:
            if self._on_error == "raise":
                raise ValueError(
                    f"Producer input at {location} is invalid: {error}"
                ) from error
            state["consecutive"] += 1
            state["skipped"] += 1
            logger.warning(
                "Skipping invalid Producer input at %s (consecutive: %d/%d): %s",
                location,
                state["consecutive"],
                self._max_consecutive_errors,
                error,
            )
            if state["consecutive"] > self._max_consecutive_errors:
                raise RuntimeError(
                    f"Exceeded max_consecutive_errors="
                    f"{self._max_consecutive_errors} while reading "
                    f"{self._input_path} (last: {location}): {error}"
                ) from error

        sequence_no = 0
        with self._input_path.open("rb") as input_file:
            self._check_input(input_file)
            for index in order:
                if self._payloads is not None:
                    self._check_input(input_file)
                    payload = self._payloads[index]
                    location = f"{self._input_path}:item {index + 1}"
                else:
                    self._check_input(input_file)
                    input_file.seek(self._offsets[index])
                    raw_line = _bounded_jsonl_line(input_file, self._line_limit)
                    self._check_input(input_file)
                    if (
                        self._verify_lines
                        and hashlib.sha256(raw_line).digest()
                        != self._line_digests[32 * index : 32 * (index + 1)]
                    ):
                        raise ValueError("JSONL input changed after indexing")
                    line_number = self._line_numbers[index]
                    location = f"{self._input_path}:{line_number}"
                    try:
                        payload = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        handle_error(
                            location,
                            ValueError(f"Invalid JSON object at {location}: {error}"),
                        )
                        continue
                try:
                    record = _record_from_payload(
                        payload,
                        location,
                        int(index)
                        if self._source_field or self._stable_source_ids
                        else sequence_no,
                        self._parser_strict_roles,
                    )
                    if self._stable_source_ids or self._source_field:
                        record = replace(record, sequence_no=sequence_no)
                except Exception as error:  # noqa: BLE001 - policy decides skip vs raise
                    handle_error(location, error)
                    continue
                state["consecutive"] = 0
                yield record
                sequence_no += 1
            self._check_input(input_file)


def _record_from_payload(
    payload: Any,
    location: str,
    sequence_no: int,
    parser_strict_roles: bool,
) -> InputRecord:
    if not isinstance(payload, dict):
        raise ValueError("Producer input must be a JSON-style object")
    tools = payload.get("tools")
    if tools is not None and (
        not isinstance(tools, list) or any(not isinstance(tool, dict) for tool in tools)
    ):
        raise ValueError("field 'tools' must be a list of objects when present")
    prompt_value, response = _prompt_response_from_payload(
        payload, location, strict_roles=parser_strict_roles
    )
    prompt = _normalize_prompt(prompt_value, location)
    if tools is not None and isinstance(prompt, str):
        raise ValueError("Tools require a chat-message prompt, not a string prompt")
    if response is not None and (not isinstance(response, str) or not response):
        raise ValueError("field 'response' must be a non-empty string when present")
    sample_id = payload.get("sample_id") or _extra_info_index(payload)
    if sample_id is None:
        sample_id = f"train-{sequence_no:06d}"
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("has invalid sample_id")
    source_metadata = {
        key: value
        for key, value in payload.items()
        if key
        not in {"prompt", "response", "conversation", "conversations", "sample_id"}
    }
    return InputRecord(
        sequence_no=sequence_no,
        sample_id=sample_id,
        prompt=prompt,
        response=response,
        source_metadata=source_metadata,
        tools=tools,
    )


def _prompt_response_from_payload(
    payload: Mapping[str, Any],
    location: str,
    *,
    strict_roles: bool = False,
) -> tuple[Any, Any]:
    """Normalize supported row schemas to Producer ``prompt``/``response``."""

    if "prompt" in payload:
        return payload.get("prompt"), payload.get("response")

    for key, role_key, content_key in (
        ("conversation", "role", "content"),
        ("conversations", "from", "value"),
    ):
        value = payload.get(key)
        if value is None:
            continue
        messages = _normalize_conversation_messages(
            value,
            location,
            role_key=role_key,
            content_key=content_key,
        )
        cleaned, stats = clean_conversation_roles(
            [dict(message) for message in messages], strict=strict_roles
        )
        if stats["mapped_roles"] or stats["dropped_role_turns"]:
            logger.info("Producer role cleanup at %s: %s", location, stats)
        return _split_final_assistant(tuple(cleaned))

    return None, payload.get("response")


def _normalize_conversation_messages(
    value: Any,
    location: str,
    *,
    role_key: str,
    content_key: str,
) -> tuple[dict[str, str], ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"Producer input at {location} conversation must be non-empty")
    role_mapping = {"human": "user", "gpt": "assistant"}
    messages: list[dict[str, str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Producer input at {location} conversation item {index} must be an object"
            )
        role = item.get(role_key)
        content = item.get(content_key)
        if not isinstance(role, str) or not role:
            raise ValueError(
                f"Producer input at {location} conversation item {index} requires "
                f"string field {role_key!r}"
            )
        if not isinstance(content, str) or not content:
            raise ValueError(
                f"Producer input at {location} conversation item {index} requires "
                f"non-empty string field {content_key!r}"
            )
        messages.append(
            {"role": role_mapping.get(role.strip().lower(), role), "content": content}
        )
    return tuple(messages)


def _split_final_assistant(
    messages: tuple[dict[str, str], ...],
) -> tuple[tuple[dict[str, str], ...], str | None]:
    if messages[-1]["role"] != "assistant":
        return messages, None
    prompt = messages[:-1]
    if not prompt:
        raise ValueError("Conversation cannot contain only an assistant response")
    return prompt, messages[-1]["content"]


def _normalize_prompt(value: Any, location: str) -> str | tuple[dict[str, str], ...]:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)) and value:
        messages: list[dict[str, str]] = []
        for index, message in enumerate(value):
            if not isinstance(message, Mapping):
                raise ValueError(
                    f"Producer input at {location} prompt message {index} must be "
                    "an object"
                )
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not role:
                raise ValueError(
                    f"Producer input at {location} prompt message {index} requires "
                    "string field 'role'"
                )
            if not isinstance(content, str):
                raise ValueError(
                    f"Producer input at {location} prompt message {index} requires "
                    "string field 'content'"
                )
            messages.append({"role": role, "content": content})
        return tuple(messages)
    raise ValueError(
        f"Producer input at {location} requires 'prompt' as a string or "
        "chat-message list"
    )


def _extra_info_index(payload: Mapping[str, Any]) -> str | None:
    extra_info = payload.get("extra_info")
    if not isinstance(extra_info, Mapping):
        return None
    value = extra_info.get("index")
    return value if isinstance(value, str) and value else None


def _iter_payloads(
    input_path: Path,
    on_error: Any = None,
    max_jsonl_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
    max_json_array_bytes: int = DEFAULT_MAX_JSON_ARRAY_BYTES,
) -> Iterator[tuple[str, Any]]:
    input_format = detect_input_format(input_path)
    if input_format == "parquet":
        yield from _iter_parquet_payloads(input_path)
        return
    if input_format == "json_array":
        for index, payload in enumerate(
            _load_json_array(input_path, max_json_array_bytes)
        ):
            yield f"{input_path}:item {index + 1}", payload
        return
    yield from _iter_jsonl_payloads(input_path, on_error, max_jsonl_line_bytes)


def detect_input_format(input_path: Path) -> str:
    return (
        "parquet"
        if _is_parquet(input_path)
        else "json_array"
        if _is_json_array(input_path)
        else "jsonl"
    )


def _is_json_array(input_path: Path) -> bool:
    # Preserve legacy line-by-line parsing unless array format is opted into.
    if input_path.suffix.lower() != ".json":
        return False
    with input_path.open("rb") as input_file:
        if input_file.read(3) != b"\xef\xbb\xbf":
            input_file.seek(0)
        token = input_file.read(1)
        while token and token in b" \t\r\n":
            token = input_file.read(1)
        return token == b"["


def _load_json_array(
    input_path: Path, limit: int = DEFAULT_MAX_JSON_ARRAY_BYTES
) -> list[Any]:
    with input_path.open("rb") as input_file:
        if limit and os.fstat(input_file.fileno()).st_size > limit:
            raise ValueError(
                f"JSON array exceeds max_json_array_bytes={limit}; increase or disable the limit, or convert the dataset to JSONL"
            )
        encoded = input_file.read(limit + 1) if limit else input_file.read()
        if limit and len(encoded) > limit:
            raise ValueError(
                f"JSON array exceeds max_json_array_bytes={limit}; increase or disable the limit, or convert the dataset to JSONL"
            )
    payloads = json.loads(encoded.decode("utf-8-sig"))
    if not isinstance(payloads, list):
        raise ValueError(f"Producer input {input_path} must contain a JSON array")
    return payloads


def _is_parquet(input_path: Path) -> bool:
    if input_path.suffix.lower() in {".parquet", ".pq"}:
        return True
    with input_path.open("rb") as input_file:
        return input_file.read(4) == b"PAR1"


def _iter_jsonl_payloads(
    input_path: Path,
    on_error: Any = None,
    max_jsonl_line_bytes: int = DEFAULT_MAX_JSONL_LINE_BYTES,
) -> Iterator[tuple[str, Any]]:
    try:
        with input_path.open("rb") as input_file:
            line_number = 0
            while raw_line := _bounded_jsonl_line(input_file, max_jsonl_line_bytes):
                line_number += 1
                line = raw_line.decode("utf-8")
                if not line.strip():
                    continue
                location = f"{input_path}:{line_number}"
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    error = ValueError(f"Invalid JSON object at {location}: {exc.msg}")
                    if on_error is None:
                        raise error from exc
                    on_error(location, error)
                    continue
                yield location, payload
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Producer input {input_path} is not UTF-8 JSONL or a Parquet file"
        ) from exc


def _iter_parquet_payloads(input_path: Path) -> Iterator[tuple[str, Any]]:
    try:
        parquet = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        raise RuntimeError(
            "Reading a Parquet training file requires pyarrow; install the normal "
            "verl data dependencies in the training environment"
        ) from exc

    parquet_file = parquet.ParquetFile(input_path)
    row_number = 0
    for batch in parquet_file.iter_batches():
        for payload in batch.to_pylist():
            row_number += 1
            yield f"{input_path}:row {row_number}", payload


def build_render_fn(endpoint: str, *, timeout: float = 10.0) -> Any:
    """Build a ``render_fn(messages, add_generation_prompt=...)`` for vLLM /render."""
    from verl_speco.data.render_boundary import render_conversation

    def render_fn(
        messages: list[dict],
        *,
        add_generation_prompt: bool,
        tools: list[dict] | None = None,
        max_length: int | None = None,
    ) -> list[int]:
        return render_conversation(
            endpoint,
            messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            truncate_prompt_tokens=max_length,
            timeout=timeout,
        )

    return render_fn


def tokenize_record_with_render_boundary(
    record: InputRecord,
    tokenizer: Any,
    config: Mapping[str, Any] | Any,
    render_fn: Any,
) -> TokenizedRequest:
    """Tokenize a chat row with a server-side render-boundary loss mask.

    Uses differential rendering (speculators-style) instead of assuming the
    response starts immediately after the generation prompt. Falls back to the
    local tokenizer path for string prompts, which have no chat messages to
    render.
    """
    if record.response is None:
        raise ValueError(
            f"Producer sample {record.sample_id!r} has no response; prepare it for "
            "target-model generation instead"
        )
    if isinstance(record.prompt, str):
        return tokenize_record(record, tokenizer, config)

    from verl_speco.data.render_boundary import boundary_from_renders

    messages = list(record.prompt)
    tool_options = {"tools": record.tools} if record.tools is not None else {}
    max_length = int(_config_value(config, "max_sequence_length", 0) or 0) or None
    prompt_ids = render_fn(
        messages, add_generation_prompt=True, max_length=max_length, **tool_options
    )
    full_ids = render_fn(
        [*messages, {"role": "assistant", "content": record.response}],
        add_generation_prompt=False,
        max_length=max_length,
        **tool_options,
    )
    history_ids = None
    if full_ids[: len(prompt_ids)] != prompt_ids:
        # The history render only feeds the fallback path for templates whose
        # generation-prompt render is not a prefix of the full render; skip the
        # third round-trip when the prompt render already extends into the full
        # one.
        history_ids = render_fn(
            messages, add_generation_prompt=False, max_length=max_length, **tool_options
        )
    boundary = boundary_from_renders(prompt_ids, full_ids, history_ids)
    if len(full_ids) <= boundary:
        raise ValueError(
            f"Producer sample {record.sample_id!r} produced no response tokens"
        )
    return _build_tokenized_request(
        sequence_no=record.sequence_no,
        sample_id=record.sample_id,
        prompt_length=boundary,
        full_ids=full_ids,
        source_metadata=record.source_metadata,
        config=config,
    )


def build_loss_mask(input_ids: torch.Tensor, prompt_length: int) -> torch.Tensor:
    sequence_length = int(input_ids.numel())
    if prompt_length < 0 or prompt_length > sequence_length:
        raise ValueError(
            f"prompt_length must be within [0, {sequence_length}], got {prompt_length}"
        )
    mask = torch.ones(sequence_length, dtype=torch.float32)
    mask[:prompt_length] = 0
    return mask


def tokenize_record(
    record: InputRecord,
    tokenizer: Any,
    config: Mapping[str, Any] | Any,
) -> TokenizedRequest:
    """Tokenize one row that already contains a response."""

    if record.response is None:
        raise ValueError(
            f"Producer sample {record.sample_id!r} has no response; prepare it for "
            "target-model generation instead"
        )
    tool_options = {"tools": record.tools} if record.tools is not None else {}
    prompt_ids = _prompt_ids(record.prompt, tokenizer, **tool_options)
    if isinstance(record.prompt, str):
        full_ids = _token_ids(
            tokenizer(record.prompt + record.response, add_special_tokens=False)
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            # Some tokenizers merge text across the prompt/response boundary.
            # Keep that boundary explicit so the response-only loss mask and the
            # exact token IDs sent to vLLM remain aligned.
            response_ids = _token_ids(
                tokenizer(record.response, add_special_tokens=False)
            )
            full_ids = [*prompt_ids, *response_ids]
    else:
        full_ids = _token_ids(
            tokenizer.apply_chat_template(
                [*record.prompt, {"role": "assistant", "content": record.response}],
                tokenize=True,
                add_generation_prompt=False,
                **tool_options,
            )
        )
        if full_ids[: len(prompt_ids)] != prompt_ids:
            prompt_ids, full_ids = _tokenize_chat_response_with_explicit_boundary(
                record.prompt,
                record.response,
                tokenizer,
                **tool_options,
            )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            f"Producer sample {record.sample_id!r} has an unstable tokenizer boundary "
            "between prompt and response; prompt token IDs are not a prefix of full "
            "token IDs"
        )
    if len(full_ids) <= len(prompt_ids):
        raise ValueError(
            f"Producer sample {record.sample_id!r} produced no response tokens"
        )
    return _build_tokenized_request(
        sequence_no=record.sequence_no,
        sample_id=record.sample_id,
        prompt_length=len(prompt_ids),
        full_ids=full_ids,
        source_metadata=record.source_metadata,
        config=config,
    )


def prepare_generation_request(
    record: InputRecord,
    tokenizer: Any,
    config: Mapping[str, Any] | Any,
) -> GenerationRequest:
    """Tokenize a prompt-only row and bound target-model generation."""

    if record.response is not None:
        raise ValueError(
            f"Producer sample {record.sample_id!r} already contains a response"
        )
    tool_options = {"tools": record.tools} if record.tools is not None else {}
    prompt_ids = _prompt_ids(record.prompt, tokenizer, **tool_options)
    max_sequence_length = int(_config_value(config, "max_sequence_length", 0) or 0)
    max_tokens = int(_config_value(config, "generation_max_tokens", 0) or 0)
    if max_tokens <= 0:
        raise ValueError("generation_max_tokens must be positive")
    if max_sequence_length > 0:
        max_tokens = min(max_tokens, max_sequence_length - len(prompt_ids))
    if max_tokens <= 0:
        raise ValueError(
            f"Producer sample {record.sample_id!r} prompt has {len(prompt_ids)} tokens "
            "and leaves no generation capacity within "
            f"max_sequence_length={max_sequence_length}"
        )
    return GenerationRequest(
        sequence_no=record.sequence_no,
        sample_id=record.sample_id,
        prompt_token_ids=tuple(prompt_ids),
        max_tokens=max_tokens,
        source_metadata=dict(record.source_metadata),
    )


def finalize_generated_request(
    request: GenerationRequest,
    hidden_state_token_ids: Any,
    config: Mapping[str, Any] | Any,
    *,
    expected_response_token_ids: Any | None = None,
) -> TokenizedRequest:
    """Build a training request from vLLM generation and hidden-state tokens."""

    hidden_ids = _token_ids(hidden_state_token_ids)
    prompt_ids = list(request.prompt_token_ids)
    if hidden_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            f"vLLM hidden-state token sequence for sample {request.sample_id!r} "
            "does not "
            "start with the rendered prompt token IDs"
        )
    if expected_response_token_ids is not None:
        response_ids = _token_ids(expected_response_token_ids)
        full_ids = [*prompt_ids, *response_ids]
        # ExampleHiddenStatesConnector deliberately excludes the final sampled
        # token: that token was emitted by the model but was never fed through a
        # subsequent forward pass, so no hidden state exists for it.
        expected_hidden_ids = full_ids[:-1]
        if hidden_ids != expected_hidden_ids:
            raise ValueError(
                f"vLLM hidden-state token IDs for sample {request.sample_id!r} do not "
                "match the prompt plus generated completion excluding its final token "
                f"(hidden={len(hidden_ids)}, expected={len(expected_hidden_ids)}, "
                f"completion={len(response_ids)})"
            )
    else:
        # Prefilled records already contain their complete response, and their
        # caller supplies the full token sequence directly.
        full_ids = hidden_ids
    if len(full_ids) <= len(prompt_ids):
        raise ValueError(
            f"vLLM generated no response tokens for sample {request.sample_id!r}; "
            "the hidden-state server must enable include_output_tokens"
        )
    return _build_tokenized_request(
        sequence_no=request.sequence_no,
        sample_id=request.sample_id,
        prompt_length=len(prompt_ids),
        full_ids=full_ids,
        source_metadata=request.source_metadata,
        config=config,
        vllm_prompt_token_ids=hidden_ids,
        feature_end_limit=len(hidden_ids),
    )


def prepare_generated_prefill_request(
    request: GenerationRequest,
    response_token_ids: Any,
    config: Mapping[str, Any] | Any,
) -> TokenizedRequest:
    """Build the full-sequence prefill request after target generation.

    The final sampled token has not itself passed through a model forward, so
    target features are requested for ``prompt + completion[:-1]`` while the
    full completion remains in ``input_ids`` as the next-token label sequence.
    This matches the existing non-TQ vLLM replay path and does not require the
    connector to capture decode-step hidden states.
    """

    response_ids = _token_ids(response_token_ids)
    if not response_ids:
        raise ValueError(
            f"vLLM generated no response tokens for sample {request.sample_id!r}"
        )
    prompt_ids = list(request.prompt_token_ids)
    full_ids = [*prompt_ids, *response_ids]
    hidden_input_ids = full_ids[:-1]
    return _build_tokenized_request(
        sequence_no=request.sequence_no,
        sample_id=request.sample_id,
        prompt_length=len(prompt_ids),
        full_ids=full_ids,
        source_metadata=request.source_metadata,
        config=config,
        vllm_prompt_token_ids=hidden_input_ids,
        feature_end_limit=len(hidden_input_ids),
    )


def tokenize_prompt_ids(
    prompt: str | tuple[dict[str, str], ...],
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    """Tokenize a string or chat prompt identically across vLLM and SGLang paths."""
    if isinstance(prompt, str):
        if tools is not None:
            raise ValueError("Tools require a chat-message prompt, not a string prompt")
        return _token_ids(tokenizer(prompt, add_special_tokens=False))
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise RuntimeError(
            "Chat-message prompts require a tokenizer with apply_chat_template()"
        )
    return _token_ids(
        apply_chat_template(
            list(prompt),
            tokenize=True,
            add_generation_prompt=True,
            **({"tools": tools} if tools is not None else {}),
        )
    )


_prompt_ids = tokenize_prompt_ids


def _tokenize_chat_response_with_explicit_boundary(
    prompt: tuple[dict[str, str], ...],
    response: str,
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[int], list[int]]:
    """Render a chat response while keeping its loss boundary deterministic.

    Qwen-family templates may render a generation prompt differently from an
    existing assistant message (for example by inserting a thinking preamble).
    A marker lets us retain the template's assistant header and suffix while
    tokenizing the response as a separate loss-bearing region.
    """

    marker = "__VERL_SPECO_ASSISTANT_RESPONSE_BOUNDARY_8F7C2D91__"
    while marker in response or any(marker in message["content"] for message in prompt):
        marker += "_"
    rendered = tokenizer.apply_chat_template(
        [*prompt, {"role": "assistant", "content": marker}],
        tokenize=False,
        add_generation_prompt=False,
        **({"tools": tools} if tools is not None else {}),
    )
    if not isinstance(rendered, str) or rendered.count(marker) != 1:
        raise ValueError(
            "Tokenizer chat template did not preserve the assistant response marker"
        )
    prompt_text, suffix_text = rendered.split(marker, 1)
    explicit_prompt_ids = _token_ids(tokenizer(prompt_text, add_special_tokens=False))
    response_ids = _token_ids(tokenizer(response, add_special_tokens=False))
    suffix_ids = _token_ids(tokenizer(suffix_text, add_special_tokens=False))
    return explicit_prompt_ids, [*explicit_prompt_ids, *response_ids, *suffix_ids]


def _build_tokenized_request(
    *,
    sequence_no: int,
    sample_id: str,
    prompt_length: int,
    full_ids: list[int],
    source_metadata: Mapping[str, Any],
    config: Mapping[str, Any] | Any,
    vllm_prompt_token_ids: list[int] | None = None,
    feature_end_limit: int | None = None,
) -> TokenizedRequest:
    # Prepared epoch data uses a bounded right-truncated prefill. Legacy
    # Producer callers retain their existing overflow/filter behavior.
    if _config_value(config, "prepare_right_truncate", False):
        limit = int(_config_value(config, "max_sequence_length", 0) or 0)
        if limit > 0:
            full_ids = full_ids[:limit]
            prompt_length = min(prompt_length, len(full_ids))
            if vllm_prompt_token_ids is not None:
                vllm_prompt_token_ids = vllm_prompt_token_ids[:limit]
    input_ids = torch.tensor(full_ids, dtype=torch.int64)
    if int(input_ids.numel()) <= 0:
        raise ValueError(f"Producer sample {sample_id!r} produced no input tokens")

    loss_mask = build_loss_mask(input_ids, prompt_length)
    position_ids = torch.arange(int(input_ids.numel()), dtype=torch.int64)

    preserve_prompt_context = bool(
        _config_value(config, "preserve_prompt_context", False)
    )
    response_feature_budget = bool(
        _config_value(config, "response_feature_budget", preserve_prompt_context)
    )
    feature_start = 0 if preserve_prompt_context else max(prompt_length - 1, 0)
    feature_end = int(input_ids.numel())
    if feature_end_limit is not None:
        feature_end = min(feature_end, int(feature_end_limit))
    max_feature_length = int(_config_value(config, "max_feature_length", 0) or 0)
    if max_feature_length == 1 and not response_feature_budget:
        raise ValueError("max_feature_length must be 0 or at least 2")
    min_response_rows = int(_config_value(config, "min_response_feature_rows", 1))
    if response_feature_budget and 0 < max_feature_length < min_response_rows:
        raise ValueError(
            f"max_feature_length must be 0 or at least {min_response_rows}"
        )
    if response_feature_budget and max_feature_length > 0:
        # Prompt rows are context, not part of the response feature budget.
        feature_end = min(prompt_length + max_feature_length, feature_end)
    elif max_feature_length > 1:
        feature_end = min(feature_start + max_feature_length, feature_end)

    # A feature window that leaves too little supervision, or that cuts the
    # supervised response, is filtered instead of trained on.
    window_mask = loss_mask[feature_start:feature_end]
    min_feature_rows = int(_config_value(config, "min_feature_rows", 1))
    if window_mask.numel() < min_feature_rows:
        raise SampleFilteredError(
            f"Producer sample {sample_id!r} has {window_mask.numel()} feature rows, "
            f"below the algorithm minimum of {min_feature_rows}"
        )
    response_block_size = int(_config_value(config, "response_block_size", 0) or 0)
    if response_block_size and window_mask.numel() <= response_block_size:
        raise SampleFilteredError(
            "Feature window is too short for a DFlash training anchor"
        )
    supervised_tokens = int(window_mask.sum().item())
    min_supervised = int(_config_value(config, "min_supervised_tokens", 1) or 0)
    min_supervised = max(min_supervised, min_response_rows)
    if _config_value(config, "prepare_right_truncate", False):
        min_supervised = max(1, min_supervised)
    if supervised_tokens < min_supervised:
        raise SampleFilteredError(
            f"Producer sample {sample_id!r} has {supervised_tokens} supervised "
            f"tokens in its feature window, below min_supervised_tokens="
            f"{min_supervised}"
        )
    if feature_end < int(input_ids.numel()) and bool(loss_mask[feature_end - 1].item()):
        on_truncated = str(
            _config_value(config, "on_truncated_supervision", "keep") or "keep"
        )
        if on_truncated not in {"keep", "drop"}:
            raise ValueError(
                "on_truncated_supervision must be 'keep' or 'drop', got "
                f"{on_truncated!r}"
            )
        message = (
            f"Producer sample {sample_id!r} has its supervised response cut by the "
            f"feature window at {feature_end} "
            f"(full_sequence_length={int(input_ids.numel())})"
        )
        if on_truncated == "drop":
            raise SampleFilteredError(message)
        logger.warning("%s; keeping it (on_truncated_supervision=keep)", message)

    request_prompt_token_ids = (
        list(vllm_prompt_token_ids)
        if vllm_prompt_token_ids is not None
        else full_ids[:feature_end]
    )
    max_sequence_length = int(_config_value(config, "max_sequence_length", 0) or 0)
    if max_sequence_length > 0 and len(request_prompt_token_ids) > max_sequence_length:
        # A sample whose vLLM prefill would exceed the configured cap can never
        # be served; treat it as filtered data (skipped upstream) rather than a
        # fatal error that tears down the whole producer.
        raise SampleFilteredError(
            f"Producer sample {sample_id!r} requires a vLLM prefill of "
            f"{len(request_prompt_token_ids)} tokens after selecting its training "
            f"window, exceeding max_sequence_length={max_sequence_length} "
            f"(full_sequence_length={int(input_ids.numel())}, "
            f"prompt_length={prompt_length})"
        )
    feature_positions = torch.arange(feature_start, feature_end, dtype=torch.int64)
    if int(feature_positions.numel()) <= 0:
        raise ValueError(f"Producer sample {sample_id!r} has an empty feature window")
    draft_position_ids = position_ids[feature_start:feature_end] + 1
    return TokenizedRequest(
        sequence_no=sequence_no,
        sample_id=sample_id,
        input_ids=input_ids,
        loss_mask=loss_mask,
        position_ids=position_ids,
        feature_positions=feature_positions,
        draft_position_ids=draft_position_ids,
        source_metadata=dict(source_metadata),
        vllm_prompt_token_ids=tuple(request_prompt_token_ids),
    )


def _token_ids(encoding: Any) -> list[int]:
    value: Any
    if isinstance(encoding, (list, tuple)) or torch.is_tensor(encoding):
        value = encoding
    else:
        value = (
            encoding.get("input_ids")
            if isinstance(encoding, Mapping)
            else encoding.input_ids
        )
    if value is None:
        raise ValueError("Tokenizer result is missing input_ids")
    if torch.is_tensor(value):
        value = value.detach().cpu().reshape(-1).tolist()
    if not isinstance(value, (list, tuple)):
        raise TypeError("Tokenizer input_ids must be a tensor, list, or tuple")
    if value and isinstance(value[0], (list, tuple)):
        if len(value) != 1:
            raise ValueError("Tokenizer returned more than one sequence for one input")
        value = value[0]
    return [int(token_id) for token_id in value]


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


__all__ = [
    "GenerationRequest",
    "InputRecord",
    "TokenizedRequest",
    "build_loss_mask",
    "build_render_fn",
    "finalize_generated_request",
    "iter_input_records",
    "prepare_generation_request",
    "prepare_generated_prefill_request",
    "tokenize_record",
    "tokenize_record_with_render_boundary",
]
