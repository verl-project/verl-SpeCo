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
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping
from uuid import uuid4

from verl_speco.producer.metrics import ProducerDiagnostics

logger = logging.getLogger(__name__)

TRACE_ID_PARAM = "speco_dflash2_trace_id"
VALID_CAPTURE_MODES = ("trace_dir",)
VALID_TRACE_DELIVERIES = ("custom_params", "rid")
VALID_RS_FILTERS = ("off", "split_rows", "split_shadow")


@dataclass(frozen=True)
class SGLangDFlash2Contract:
    """Target/drafter layout verified against SGLang and captured trace rows."""

    target_layer_ids: tuple[int, ...]
    block_size: int
    target_hidden_size: int
    target_model_path: str
    draft_model_path: str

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


def _is_nonneg_int(value: Any) -> bool:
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
    target_text = target_raw.get("text_config") or target_raw
    hidden_size = target_text.get("hidden_size")
    if not _is_nonneg_int(hidden_size) or hidden_size <= 0:
        raise ValueError(
            f"Target config.json must declare a positive integer hidden_size: {target_config_path}"
        )

    draft_raw = json.loads(draft_config_path.read_text(encoding="utf-8"))
    architectures = draft_raw.get("architectures") or []
    if "DFlash2DraftModel" not in architectures:
        raise ValueError(
            f"Expected DFlash2DraftModel in draft config.json architectures: {draft_config_path}"
        )
    dflash_cfg = draft_raw.get("dflash_config") or {}
    layers = dflash_cfg.get("target_layer_ids", draft_raw.get("target_layer_ids"))
    if (
        not isinstance(layers, list)
        or not layers
        or any(not _is_nonneg_int(layer_id) for layer_id in layers)
    ):
        raise ValueError(
            f"DFlash2 capture requires explicit non-negative integer target_layer_ids in {draft_config_path}"
        )
    block_size = dflash_cfg.get("block_size", draft_raw.get("block_size"))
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
    normalized = {key: value for key, value in sampling.items() if value is not None}
    max_new_tokens = normalized.get("max_new_tokens")
    if (
        max_new_tokens is None
        or not _is_nonneg_int(max_new_tokens)
        or max_new_tokens <= 0
    ):
        raise ValueError("sglang.sampling.max_new_tokens must be a positive integer")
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
        top_k = normalized.get("top_k")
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
    algorithm = str(server.get("speculative_algorithm") or "").upper()
    if algorithm != "DFLASH":
        raise ValueError(
            f"SGLang server must run speculative_algorithm=DFLASH, got {algorithm!r}"
        )
    draft_tokens = server.get("speculative_num_draft_tokens")
    if draft_tokens != contract.block_size:
        raise ValueError(
            f"SGLang speculative_num_draft_tokens ({draft_tokens}) != drafter block_size ({contract.block_size})"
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
    ):
        if not endpoints:
            raise ValueError("Configure at least one SGLang endpoint")
        if max_inflight_requests <= 0 or per_endpoint_concurrency <= 0:
            raise ValueError(
                "sglang.concurrency and sglang.per_endpoint_concurrency must be positive"
            )
        if max_retries < 0 or endpoint_cooldown < 0:
            raise ValueError(
                "sglang.max_retries and sglang.endpoint_cooldown must be non-negative"
            )
        if capture_mode not in VALID_CAPTURE_MODES:
            raise ValueError(
                f"sglang.capture_mode must be one of {VALID_CAPTURE_MODES}, got {capture_mode!r}"
            )
        if trace_id_delivery not in VALID_TRACE_DELIVERIES:
            raise ValueError(
                f"sglang.trace_id_delivery must be one of {VALID_TRACE_DELIVERIES}, got {trace_id_delivery!r}"
            )
        if min_verify_rounds < 0:
            raise ValueError("sglang.min_verify_rounds must be non-negative")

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

        self.diagnostics = ProducerDiagnostics()
        self.clients: list[Any] = []
        self.slots: list[asyncio.Semaphore] = []
        self.inflight: list[int] = []
        self.global_semaphore = asyncio.Semaphore(self.max_inflight_requests)
        self.server_infos: list[dict[str, Any]] = []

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
            return info

        try:
            self.server_infos = list(
                await asyncio.gather(
                    *(
                        probe(client, endpoint)
                        for client, endpoint in zip(self.clients, self.endpoints)
                    )
                )
            )
        except Exception:
            await self.close()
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

        previous: int | None = None
        timings = {
            "global_wait": 0.0,
            "endpoint_wait": 0.0,
            "http": 0.0,
            "retry_backoff": 0.0,
        }
        for attempt in range(self.max_retries + 1):
            capture_id = f"speco-feature-{uuid4().hex}"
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
                    meta_info = body.get("meta_info") or {}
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
                    verify_rounds = int(meta_info.get("spec_verify_ct", 0) or 0)
                    if verify_rounds < self.min_verify_rounds:
                        raise ValueError(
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
                except Exception:
                    if attempt >= self.max_retries:
                        raise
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
):
    """Load, validate and align one request's prefill/verify trace into a DraftFeatureSample."""
    import torch

    from verl_speco.trainer.feature_store import DraftFeatureSample

    folder = trace_dir / response.capture_id
    succeeded = False
    try:
        load_started = perf_counter()
        segment_paths = sorted(folder.glob("*.pt"))
        if not segment_paths:
            raise RuntimeError(
                f"No trace files found in {folder}; verify SGLang DFLASH2_FEATURE_TRACE_DIR"
            )
        total_bytes = sum(path.stat().st_size for path in segment_paths)
        timings["file_bytes"] = total_bytes

        prompt_ids = list(response.prompt_ids)
        served = prompt_ids + list(response.output_ids)
        offset = 0
        tensors: list[torch.Tensor] = []
        observed_filters: set[str] = set()

        for path in segment_paths:
            part = torch.load(path, map_location="cpu", weights_only=True)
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
            if start != offset:
                raise ValueError(
                    f"Unexpected segment start {start} != expected {offset} at {path}"
                )
            if expected_rs_filter is not None and rs_filter != expected_rs_filter:
                raise ValueError(
                    f"Expected rs_filter={expected_rs_filter!r}, got {rs_filter!r} at {path}"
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
                or hidden.dtype != torch.bfloat16
            ):
                if hidden is not None and torch.is_tensor(hidden):
                    hidden_desc: Any = tuple(hidden.shape)
                else:
                    hidden_desc = type(hidden)
                raise ValueError(
                    f"Unexpected hidden_states shape/dtype at {path}: "
                    f"got {hidden_desc}, {getattr(hidden, 'dtype', None)}, "
                    f"expected ({ids.numel()}, {contract.width}), bfloat16"
                )

            end = offset + int(ids.numel())
            if offset < len(prompt_ids):
                if phase != "prefill" or end > len(prompt_ids):
                    raise ValueError(
                        f"Invalid prefill span [{offset}, {end}) at {path}"
                    )
            elif phase != "verify" or int(ids.numel()) > contract.block_size:
                raise ValueError(f"Invalid verify span [{offset}, {end}) at {path}")

            # Final verify block may overhang served tokens; clip overhang cleanly.
            keep = min(end, len(served)) - offset
            if keep <= 0 or ids[:keep].tolist() != served[offset : offset + keep]:
                raise ValueError(
                    f"Captured token_ids disagree with served sequence at {path}"
                )
            tensors.append(hidden[:keep])
            offset = end

        timings["trace_load"] = perf_counter() - load_started

        validate_started = perf_counter()
        if len(observed_filters) != 1:
            raise ValueError(
                f"Conflicting rs_filter modes in {folder}: {sorted(observed_filters)}"
            )
        if not tensors or offset < max(len(prompt_ids), len(served) - 1):
            raise ValueError(
                f"Incomplete DFlash2 trace for {response.capture_id}: "
                f"captured {offset} rows for {len(served)} served tokens"
            )
        rows = torch.cat(tensors, dim=0).contiguous()
        kept = int(rows.size(0))
        supervised_tokens = kept - len(prompt_ids)
        if supervised_tokens < min_supervised_tokens:
            raise ValueError(
                f"Trace for {response.capture_id} has only {supervised_tokens} supervised "
                f"response tokens (required >= {min_supervised_tokens})"
            )
        if validate_outputs and not bool(torch.isfinite(rows).all().item()):
            raise ValueError(
                f"Non-finite hidden_states values in trace for {response.capture_id}"
            )
        timings["trace_validate"] = perf_counter() - validate_started

        rs_filter_value = next(iter(observed_filters))
        input_ids = torch.tensor(served[:kept], dtype=torch.long)
        loss_mask = (torch.arange(kept) >= len(prompt_ids)).float()
        meta_info = response.meta_info
        sample = DraftFeatureSample(
            input_ids=input_ids,
            loss_mask=loss_mask,
            hidden_states=rows,
            algorithm="DFLASH2",
            metadata={
                "sample_id": sample_id,
                "sequence_no": int(sequence_no),
                "source": "standalone_sglang_dflash2_rollout",
                "hidden_states_layout": "dflash_aux",
                "target_layer_ids": list(contract.target_layer_ids),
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
                "spec_verify_ct": int(meta_info.get("spec_verify_ct", 0) or 0),
                "spec_num_correct_drafts": int(
                    meta_info.get("spec_num_correct_drafts", 0) or 0
                ),
                "spec_num_proposed_drafts": int(
                    meta_info.get("spec_num_proposed_drafts", 0) or 0
                ),
                "sampling_params": dict(sampling_params),
                "source_metadata": {
                    key: value
                    for key, value in source_metadata.items()
                    if key != "prompt_ids"
                },
            },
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
        # Buffer here so flush() always yields exact shard keys via public API.
        self.store = TorchShardFeatureStore(
            self.path,
            max_samples_per_shard=self.max_samples_per_shard + 1,
            metadata=metadata,
            strict_schema=True,
        )
        self._buffer: list[tuple[Any, str]] = []
        self._sidecar: Any = None
        self._closed = False

    def _sidecar_stream(self):
        if self._sidecar is None:
            self._sidecar = self.sidecar_path.open("a", encoding="utf-8")
        return self._sidecar

    def commit(self, sample: Any, sample_id: str) -> None:
        if self._closed:
            raise RuntimeError("TorchShardResumeWriter is closed")
        self._buffer.append((sample, sample_id))
        if len(self._buffer) >= self.max_samples_per_shard:
            self.flush()

    def flush(self) -> list[str]:
        if not self._buffer:
            return []
        samples = [sample for sample, _ in self._buffer]
        sample_ids = [sample_id for _, sample_id in self._buffer]
        self.store.write_many(samples)
        keys = self.store.flush()
        self._buffer.clear()
        if keys:
            shard_name = keys[0].split(":", 1)[0]
            stream = self._sidecar_stream()
            stream.write(
                json.dumps(
                    {"path": shard_name, "sample_ids": sample_ids},
                    ensure_ascii=False,
                )
                + "\n"
            )
            stream.flush()
        return keys

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush()
        finally:
            self._closed = True
            if self._sidecar is not None:
                self._sidecar.close()
                self._sidecar = None


def load_torch_shard_committed_ids(output: Path) -> set[str]:
    """Recover committed sample IDs from a TorchShardFeatureStore directory."""
    import torch

    from verl_speco.producer.hidden_states_store import repair_jsonl_tail

    manifest_path = output / "manifest.jsonl"
    sidecar_path = Path(str(output) + ".committed.jsonl")
    repair_jsonl_tail(manifest_path)
    repair_jsonl_tail(sidecar_path)

    if not manifest_path.exists():
        return set()

    committed_shards: list[str] = []
    with manifest_path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                committed_shards.append(str(json.loads(line)["path"]))
    if not committed_shards:
        return set()

    shard_set = set(committed_shards)
    sidecar_by_shard: dict[str, list[str]] = {}
    if sidecar_path.exists():
        with sidecar_path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                shard_name = str(row.get("path") or "")
                ids = row.get("sample_ids")
                if shard_name in shard_set and isinstance(ids, list):
                    sidecar_by_shard[shard_name] = [str(item) for item in ids]

    completed: set[str] = set()
    for shard_name in committed_shards:
        if shard_name in sidecar_by_shard:
            completed.update(sidecar_by_shard[shard_name])
            continue
        shard_path = output / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(
                f"Committed torch_shard file missing during resume: {shard_path}"
            )
        try:
            payload = torch.load(shard_path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(shard_path, map_location="cpu")
        for sample in payload.get("samples") or []:
            sample_id = (sample.get("metadata") or {}).get("sample_id")
            if sample_id:
                completed.add(str(sample_id))
    return completed
