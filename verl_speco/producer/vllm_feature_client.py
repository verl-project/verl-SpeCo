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
"""Bounded asynchronous vLLM hidden-state requests for the Producer."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence, cast

from verl_speco.producer.metrics import ProducerDiagnostics

from verl_speco.producer.hidden_states_store import (
    FILE_BACKEND,
    MOONCAKE_BACKEND,
    NATIVE_BACKEND,
    FileHiddenStatesStore,
    HiddenStatesStore,
    build_hidden_states_store,
)


logger = logging.getLogger(__name__)

_DEFAULT_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE_SECONDS = 2
# Requests with these statuses are configuration/permission errors, not
# transient endpoint failures. Retrying them burns the remaining attempts and
# hides the real cause behind a generic exhausted-retry error.
_PERMANENT_HTTP_STATUS_CODES = frozenset({400, 401, 403, 404, 405, 422})
# A missing route can be endpoint-specific (for example during a rolling
# upgrade), so try the other configured endpoints before failing the request.
_ENDPOINT_ROUTE_HTTP_STATUS_CODES = frozenset({404, 405})


def _is_permanent_http_error(exc: Exception) -> bool:
    status_code, _request_id, _body = _http_error_detail(exc)
    return status_code in _PERMANENT_HTTP_STATUS_CODES


@dataclass(frozen=True)
class VllmEndpoint:
    base_url: str
    max_concurrency: int

    def __post_init__(self) -> None:
        if not self.base_url:
            raise ValueError("VllmEndpoint.base_url must not be empty")
        if self.max_concurrency <= 0:
            raise ValueError("VllmEndpoint.max_concurrency must be positive")


@dataclass(frozen=True)
class VllmResponse:
    hidden_states_path: str | None
    endpoint_url: str
    generated_token_ids: tuple[int, ...] = ()
    handle: str | None = None
    timings: dict[str, float] = field(default_factory=dict, compare=False)
    transfer_params: dict[str, Any] = field(default_factory=dict)
    store: HiddenStatesStore | None = field(default=None, compare=False, repr=False)

    @property
    def reference(self) -> str:
        return self.handle or os.fspath(self.hidden_states_path or "")

    @property
    def is_handle(self) -> bool:
        return self.handle is not None


@dataclass(frozen=True)
class RawVllmFeature:
    payload: dict[str, Any]
    temporary_path: str
    endpoint_url: str
    byte_size: int
    generated_token_ids: tuple[int, ...] = ()
    store: HiddenStatesStore | None = field(default=None, compare=False, repr=False)
    is_handle: bool = False
    timings: dict[str, float] = field(default_factory=dict, compare=False)


@dataclass
class _EndpointState:
    endpoint: VllmEndpoint
    client: Any
    semaphore: asyncio.Semaphore
    inflight: int = 0
    requests: int = 0
    inflight_tokens: int = 0


def _parse_transfer_reference(
    params: Mapping[str, Any], *, operation: str
) -> tuple[str | None, str | None]:
    """Return ``(hidden_states_path, handle)`` from kv_transfer_params."""
    path = params.get("hidden_states_path")
    handle = params.get("handle")
    if not path and not handle:
        raise ValueError(f"vLLM {operation} response missing hidden_states_path/handle")
    if path and handle:
        raise ValueError(
            f"vLLM {operation} response has both hidden_states_path and handle"
        )
    return (os.fspath(path) if path else None, str(handle) if handle else None)


async def request_prefill(
    endpoint: VllmEndpoint,
    client: Any,
    prompt_token_ids: list[int],
    *,
    model: str,
    timeout: float,
) -> VllmResponse:
    result = await client.post(
        "completions",
        json={
            "model": model,
            "prompt": prompt_token_ids,
            "max_tokens": 1,
            "return_token_ids": True,
        },
        timeout=timeout,
    )
    result.raise_for_status()
    response = result.json()
    choices = response.get("choices") or []
    if choices:
        actual = choices[0].get("prompt_token_ids")
        if actual is not None and list(actual) != prompt_token_ids:
            raise ValueError("vLLM prompt_token_ids mismatch")
    params = response.get("kv_transfer_params")
    if not isinstance(params, Mapping):
        raise ValueError("vLLM response missing kv_transfer_params")
    path, handle = _parse_transfer_reference(params, operation="prefill")
    return VllmResponse(
        hidden_states_path=path,
        endpoint_url=endpoint.base_url,
        handle=handle,
        transfer_params=dict(params),
    )


async def request_generate(
    endpoint: VllmEndpoint,
    client: Any,
    prompt_token_ids: list[int],
    *,
    model: str,
    max_tokens: int,
    timeout: float,
) -> VllmResponse:
    """Generate response tokens; hidden states are collected by a later prefill."""

    result = await client.post(
        "completions",
        json={
            "model": model,
            "prompt": prompt_token_ids,
            "max_tokens": max_tokens,
            "return_token_ids": True,
        },
        timeout=timeout,
    )
    result.raise_for_status()
    response = result.json()
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("vLLM generation response has no choices")
    actual_prompt = choices[0].get("prompt_token_ids")
    if actual_prompt is not None and list(actual_prompt) != prompt_token_ids:
        raise ValueError("vLLM generation prompt_token_ids mismatch")
    generated = choices[0].get("token_ids")
    if not isinstance(generated, (list, tuple)) or not generated:
        raise ValueError(
            "vLLM generation response missing token_ids; enable return_token_ids support"
        )
    params = response.get("kv_transfer_params")
    if not isinstance(params, Mapping):
        raise ValueError("vLLM generation response missing kv_transfer_params")
    path, handle = _parse_transfer_reference(params, operation="generation")
    return VllmResponse(
        hidden_states_path=path,
        endpoint_url=endpoint.base_url,
        generated_token_ids=tuple(int(token_id) for token_id in generated),
        handle=handle,
        transfer_params=dict(params),
    )


def load_hidden_state_result(
    response: VllmResponse,
    store: HiddenStatesStore | None = None,
) -> RawVllmFeature:
    if response.is_handle:
        resolved = store or build_hidden_states_store({"backend": MOONCAKE_BACKEND})
    else:
        if response.hidden_states_path is None:
            raise ValueError("vLLM response missing hidden_states_path/handle")
        resolved = store or FileHiddenStatesStore()
    expected_backend = _response_backend(response, resolved)
    if resolved.backend != expected_backend:
        raise ValueError(
            f"vLLM returned a {expected_backend} reference but the consumer is "
            f"configured for the {resolved.backend} hidden-state store"
        )
    reference: str | Mapping[str, Any]
    cleanup_reference: str
    if response.is_handle and expected_backend == MOONCAKE_BACKEND:
        # The Mooncake store consumes the full transfer manifest; the bare
        # handle alone lacks the tensor layout get_sample decodes with.
        reference = response.transfer_params
        cleanup_reference = response.handle or ""
    else:
        reference = response.reference
        cleanup_reference = response.reference
    payload, byte_size = resolved.load(reference)
    return RawVllmFeature(
        payload=payload,
        temporary_path=cleanup_reference,
        endpoint_url=response.endpoint_url,
        byte_size=byte_size,
        generated_token_ids=response.generated_token_ids,
        store=resolved,
        is_handle=response.is_handle,
    )


def _response_backend(response: VllmResponse, store: HiddenStatesStore) -> str:
    if not response.is_handle:
        return FILE_BACKEND
    return NATIVE_BACKEND if store.backend == NATIVE_BACKEND else MOONCAKE_BACKEND


def delete_temporary_result(raw: RawVllmFeature | VllmResponse) -> None:
    if isinstance(raw, VllmResponse):
        if raw.store is not None:
            raw.store.release(raw.reference)
        elif raw.is_handle:
            raise ValueError("Handle cleanup requires its owning hidden-state store")
        else:
            FileHiddenStatesStore().release(raw.reference)
        return
    if raw.store is not None:
        raw.store.release(raw.temporary_path)
        return
    # Fallback for callers that construct RawVllmFeature without a store (e.g.
    # the test client pools); the client pool always sets one.
    path = Path(raw.temporary_path)
    path.unlink(missing_ok=True)
    Path(f"{path}.lock").unlink(missing_ok=True)


def choose_endpoint(
    states: Sequence[_EndpointState], *, token_balanced: bool = False
) -> _EndpointState:
    if not states:
        raise RuntimeError("No vLLM endpoints are configured")
    if token_balanced:
        return min(
            states,
            key=lambda state: (state.inflight_tokens, state.inflight, state.requests),
        )
    return min(states, key=lambda state: (state.inflight, state.requests))


class VllmFeatureClientPool:
    def __init__(
        self,
        endpoints: Sequence[VllmEndpoint],
        *,
        model: str,
        max_inflight_requests: int,
        request_timeout: float,
        success_log_interval: int = 100,
        hidden_states_store: HiddenStatesStore | None = None,
        token_balanced: bool = False,
        max_inflight_tokens: int = 0,
        max_inflight_tokens_per_endpoint: int = 0,
    ) -> None:
        if not endpoints:
            raise ValueError("At least one vLLM endpoint is required")
        if max_inflight_requests <= 0:
            raise ValueError("max_inflight_requests must be positive")
        if not model:
            raise ValueError("vllm_model must not be empty")
        self.endpoints = list(endpoints)
        self.model = model
        if type(token_balanced) is not bool:
            raise ValueError("token_balanced must be a boolean")
        self.token_balanced = token_balanced
        if type(max_inflight_tokens) is not int or max_inflight_tokens < 0:
            raise ValueError("max_inflight_tokens must be a non-negative integer")
        self.max_inflight_tokens = max_inflight_tokens
        if (
            type(max_inflight_tokens_per_endpoint) is not int
            or max_inflight_tokens_per_endpoint < 0
        ):
            raise ValueError(
                "max_inflight_tokens_per_endpoint must be a non-negative integer"
            )
        if max_inflight_tokens_per_endpoint:
            urls = [endpoint.base_url.rstrip("/") for endpoint in endpoints]
            if len(set(urls)) != len(urls):
                raise ValueError(
                    "Per-endpoint token limits require unique endpoint URLs"
                )
        self.max_inflight_tokens_per_endpoint = max_inflight_tokens_per_endpoint
        self._endpoint_token_condition = asyncio.Condition()
        self._inflight_tokens = 0
        self._token_condition = asyncio.Condition()
        self.request_timeout = float(request_timeout)
        self.success_log_interval = int(success_log_interval)
        if self.success_log_interval < 0:
            raise ValueError("success_log_interval must be non-negative")
        self.hidden_states_store = hidden_states_store or build_hidden_states_store(
            {"backend": FILE_BACKEND}
        )
        self.diagnostics = ProducerDiagnostics()
        self._global_semaphore = asyncio.Semaphore(max_inflight_requests)
        self._states: list[_EndpointState] = []

    async def start(self) -> None:
        if self._states:
            return
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("vLLM Producer requires the httpx package") from exc
        # Suppress the HTTP transport's one-line INFO message for every 2xx.
        # This pool emits endpoint-aware, rate-limited success logs below.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpx2").setLevel(logging.WARNING)
        self._states = [
            _EndpointState(
                endpoint=endpoint,
                client=httpx.AsyncClient(
                    base_url=endpoint.base_url.rstrip("/") + "/",
                    headers={"Authorization": "Bearer EMPTY"},
                    limits=httpx.Limits(
                        max_connections=endpoint.max_concurrency,
                        max_keepalive_connections=endpoint.max_concurrency,
                    ),
                ),
                semaphore=asyncio.Semaphore(endpoint.max_concurrency),
            )
            for endpoint in self.endpoints
        ]

    async def prefill(self, request: Any) -> RawVllmFeature:
        return cast(RawVllmFeature, await self._request(request, generate=False))

    async def generate(self, request: Any) -> RawVllmFeature:
        return cast(RawVllmFeature, await self._request(request, generate=True))

    async def prefill_reference(self, request: Any) -> VllmResponse:
        """Transfer ownership of a hidden reference without loading its tensors.

        The caller must retain the payload until consumption or explicitly release
        it if it cannot publish the reference. Existing eager APIs are unchanged.
        """
        return cast(
            VllmResponse,
            await self._request(request, generate=False, reference_only=True),
        )

    async def generate_reference(self, request: Any) -> VllmResponse:
        """Generate tokens without loading the unused connector output."""
        return cast(
            VllmResponse,
            await self._request(request, generate=True, reference_only=True),
        )

    async def _request(
        self, request: Any, *, generate: bool, reference_only: bool = False
    ) -> RawVllmFeature | VllmResponse:
        if not self._states:
            raise RuntimeError("VllmFeatureClientPool.start() must be called first")
        route = getattr(request, "source_route", None)
        plan = getattr(request, "source_plan_sha256", None)
        if route is not None:
            if (
                type(route) is not int
                or not 0 <= route < len(self._states)
                or not isinstance(plan, str)
                or len(plan) != 64
                or any(char not in "0123456789abcdef" for char in plan)
            ):
                raise ValueError("Invalid source route or plan fingerprint")
        elif plan is not None:
            raise ValueError("Source plan fingerprint requires a source route")
        cost = max(1, len(request.prompt_token_ids))
        if generate:
            cost += max(0, int(request.max_tokens))
        if self.max_inflight_tokens and cost > self.max_inflight_tokens:
            raise ValueError(
                f"Request token budget {cost} exceeds max_inflight_tokens={self.max_inflight_tokens}"
            )
        if (
            self.max_inflight_tokens_per_endpoint
            and cost > self.max_inflight_tokens_per_endpoint
        ):
            raise ValueError(
                f"Request token budget {cost} exceeds max_inflight_tokens_per_endpoint={self.max_inflight_tokens_per_endpoint}"
            )
        waiting = time.monotonic()
        async with self._global_semaphore:
            if self.max_inflight_tokens:
                async with self._token_condition:
                    await self._token_condition.wait_for(
                        lambda: self._inflight_tokens + cost <= self.max_inflight_tokens
                    )
                    self._inflight_tokens += cost
            try:
                global_wait = time.monotonic() - waiting
                raw = await self._request_with_retries(
                    request, generate=generate, reference_only=reference_only
                )
                raw.timings["global_wait"] = global_wait
                return raw
            finally:
                if self.max_inflight_tokens:
                    async with self._token_condition:
                        self._inflight_tokens -= cost
                        self._token_condition.notify_all()

    async def _request_with_retries(
        self,
        request: Any,
        *,
        generate: bool,
        reference_only: bool = False,
    ) -> RawVllmFeature | VllmResponse:
        total_attempts = _DEFAULT_MAX_RETRIES + 1
        failed_in_round: set[str] = set()
        route_missing: set[str] = set()
        timings = {"endpoint_wait": 0.0, "http": 0.0, "retry_backoff": 0.0}
        route = getattr(request, "source_route", None)
        routed_states = self._states if route is None else [self._states[route]]
        attempt = 1
        while attempt <= total_attempts:
            available = [
                state
                for state in routed_states
                if state.endpoint.base_url not in route_missing
            ]
            candidates = [
                state
                for state in available
                if state.endpoint.base_url not in failed_in_round
            ]
            if not candidates:
                failed_in_round.clear()
                candidates = available
            token_cost = max(1, len(request.prompt_token_ids))
            if generate:
                token_cost += max(0, int(request.max_tokens))
            request_started = time.monotonic()
            async with self._endpoint_token_condition:

                def endpoint_capacity_available(
                    token_cost: int = token_cost,
                    candidates: Sequence[_EndpointState] = candidates,
                ) -> bool:
                    return any(
                        not self.max_inflight_tokens_per_endpoint
                        or state.inflight_tokens + token_cost
                        <= self.max_inflight_tokens_per_endpoint
                        for state in candidates
                    )

                await self._endpoint_token_condition.wait_for(
                    endpoint_capacity_available
                )
                eligible = [
                    state
                    for state in candidates
                    if not self.max_inflight_tokens_per_endpoint
                    or state.inflight_tokens + token_cost
                    <= self.max_inflight_tokens_per_endpoint
                ]
                state = choose_endpoint(eligible, token_balanced=self.token_balanced)
                state.inflight += 1
                state.inflight_tokens += token_cost
            response: VllmResponse | None = None
            accepted = False
            try:
                async with state.semaphore:
                    timings["endpoint_wait"] += time.monotonic() - request_started
                    http_started = time.monotonic()
                    self.diagnostics.http_start()
                    try:
                        if generate:
                            response = await request_generate(
                                state.endpoint,
                                state.client,
                                list(request.prompt_token_ids),
                                model=self.model,
                                max_tokens=int(request.max_tokens),
                                timeout=self.request_timeout,
                            )
                        else:
                            response = await request_prefill(
                                state.endpoint,
                                state.client,
                                list(request.prompt_token_ids),
                                model=self.model,
                                timeout=self.request_timeout,
                            )
                    finally:
                        timings["http"] += time.monotonic() - http_started
                        self.diagnostics.http_finish()
                    if reference_only:
                        expected = _response_backend(response, self.hidden_states_store)
                        if self.hidden_states_store.backend != expected:
                            raise ValueError(
                                "vLLM reference backend does not match configured store"
                            )
                        validator = getattr(
                            self.hidden_states_store, "validate_reference", None
                        )
                        if expected == FILE_BACKEND and callable(validator):
                            validator(response.reference)
                        resolver = getattr(
                            self.hidden_states_store, "resolve_reference", None
                        )
                        if expected == NATIVE_BACKEND and callable(resolver):
                            handle = await asyncio.to_thread(
                                resolver, response.reference
                            )
                            response = replace(
                                response,
                                handle=handle,
                                transfer_params={
                                    **response.transfer_params,
                                    "handle": handle,
                                },
                            )
                        raw: RawVllmFeature | VllmResponse = replace(
                            response, store=self.hidden_states_store
                        )
                    else:
                        raw = await asyncio.to_thread(
                            load_hidden_state_result,
                            response,
                            self.hidden_states_store,
                        )
                raw = replace(raw, timings=timings)
                state.requests += 1
                if self._should_log_success(state.requests):
                    logger.info(
                        "vLLM endpoint request succeeded endpoint=%s "
                        "request_type=%s successful_requests=%s inflight=%s "
                        "elapsed=%.3fs",
                        state.endpoint.base_url,
                        "generate" if generate else "prefill",
                        state.requests,
                        state.inflight,
                        time.monotonic() - request_started,
                    )
                accepted = True
                return raw
            except ValueError:
                # Response validation failures are deterministic protocol/data
                # errors, equivalent to speculators' InvalidResponseError.
                raise
            except Exception as exc:
                status_code, request_id, response_body = _http_error_detail(exc)
                if status_code in _ENDPOINT_ROUTE_HTTP_STATUS_CODES:
                    route_missing.add(state.endpoint.base_url)
                    remaining = [
                        candidate
                        for candidate in routed_states
                        if candidate.endpoint.base_url not in route_missing
                    ]
                    if not remaining:
                        logger.error(
                            "vLLM feature route is unavailable on every endpoint "
                            "last_endpoint=%s request_type=%s sample_id=%s "
                            "status_code=%s request_id=%s response_body=%s "
                            "elapsed=%.3fs error=%s",
                            state.endpoint.base_url,
                            "generate" if generate else "prefill",
                            getattr(request, "sample_id", None),
                            status_code,
                            request_id,
                            response_body,
                            time.monotonic() - request_started,
                            exc,
                        )
                        raise
                    logger.warning(
                        "vLLM endpoint missing feature route endpoint=%s "
                        "request_type=%s sample_id=%s status_code=%s; trying next "
                        "endpoint",
                        state.endpoint.base_url,
                        "generate" if generate else "prefill",
                        getattr(request, "sample_id", None),
                        status_code,
                    )
                    failed_in_round.discard(state.endpoint.base_url)
                    continue
                failed_in_round.add(state.endpoint.base_url)
                if _is_permanent_http_error(exc):
                    logger.error(
                        "vLLM request hit a permanent HTTP error endpoint=%s "
                        "request_type=%s sample_id=%s status_code=%s request_id=%s "
                        "response_body=%s elapsed=%.3fs error=%s; not retrying",
                        state.endpoint.base_url,
                        "generate" if generate else "prefill",
                        getattr(request, "sample_id", None),
                        status_code,
                        request_id,
                        response_body,
                        time.monotonic() - request_started,
                        exc,
                    )
                    raise
                if attempt >= total_attempts:
                    logger.error(
                        "vLLM request failed after %s attempts last_endpoint=%s "
                        "request_type=%s sample_id=%s status_code=%s request_id=%s "
                        "response_body=%s elapsed=%.3fs error=%s",
                        total_attempts,
                        state.endpoint.base_url,
                        "generate" if generate else "prefill",
                        getattr(request, "sample_id", None),
                        status_code,
                        request_id,
                        response_body,
                        time.monotonic() - request_started,
                        exc,
                    )
                    raise
                backoff = _RETRY_BACKOFF_BASE_SECONDS**attempt
                logger.warning(
                    "vLLM request aborted attempt=%s/%s endpoint=%s "
                    "request_type=%s sample_id=%s status_code=%s request_id=%s "
                    "response_body=%s elapsed=%.3fs error=%s; failing over in %ss",
                    attempt,
                    total_attempts,
                    state.endpoint.base_url,
                    "generate" if generate else "prefill",
                    getattr(request, "sample_id", None),
                    *_http_error_detail(exc),
                    time.monotonic() - request_started,
                    exc,
                    backoff,
                )
                backoff_started = time.monotonic()
                await asyncio.sleep(backoff)
                timings["retry_backoff"] += time.monotonic() - backoff_started
                attempt += 1
            finally:
                # The server has already published the hidden states, so a
                # reference not handed to the caller must be released; otherwise
                # retries (and cancellation) leak a file or leave an object in
                # the bounded Mooncake store.
                try:
                    if response is not None and not accepted:
                        await self._release_unconsumed(response)
                finally:
                    async with self._endpoint_token_condition:
                        state.inflight -= 1
                        state.inflight_tokens -= token_cost
                        self._endpoint_token_condition.notify_all()
        raise RuntimeError(
            "unreachable: vLLM request retry loop exhausted without returning"
        )

    async def _release_unconsumed(self, response: VllmResponse) -> None:
        """Best-effort release of a response not handed to the caller.

        Only release when the response matches the configured store; a backend
        mismatch is a deterministic protocol error that must not trigger a
        delete against the wrong store.
        """
        expected = _response_backend(response, self.hidden_states_store)
        reference = response.reference
        if self.hidden_states_store.backend != expected or not reference:
            return
        try:
            await asyncio.to_thread(self.hidden_states_store.release, reference)
        except Exception as exc:  # noqa: BLE001 - retry cleanup is best effort
            logger.warning(
                "Failed to release unconsumed vLLM hidden-state reference %s: %r",
                reference,
                exc,
            )

    def _should_log_success(self, count: int) -> bool:
        interval = self.success_log_interval
        return interval > 0 and (count <= 3 or count % interval == 0)

    async def close(self) -> None:
        states, self._states = self._states, []
        for state in states:
            close = getattr(state.client, "aclose", None)
            if not callable(close):
                continue
            result = close()
            if inspect.isawaitable(result):
                await result
        self.hidden_states_store.close()


def _http_error_detail(exc: Exception) -> tuple[Any, Any, str]:
    """Extract bounded HTTP diagnostics without depending on one SDK version."""

    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    headers = getattr(response, "headers", {}) or {}
    request_id = headers.get("x-request-id") if hasattr(headers, "get") else None
    body = getattr(response, "text", "") if response is not None else ""
    if not isinstance(body, str):
        body = repr(body)
    return status_code, request_id, body[:2048]


__all__ = [
    "RawVllmFeature",
    "VllmEndpoint",
    "VllmFeatureClientPool",
    "VllmResponse",
    "choose_endpoint",
    "delete_temporary_result",
    "load_hidden_state_result",
    "request_prefill",
    "request_generate",
]
