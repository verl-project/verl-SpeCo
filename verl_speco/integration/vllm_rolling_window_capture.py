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
"""Capture bounded DSpark rollout windows on the Ascend MRV2 worker."""

import logging
import os
import threading
from collections import Counter
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from time import monotonic, perf_counter
from uuid import uuid4

import torch

from verl_speco.integration.vllm_rollout_capture_v2 import verification_rows
from verl_speco.trainer.v1.rollout_hidden_memory import write_window
from verl_speco.trainer.v1.rollout_hidden_sample import (
    BLOCK_ROWS,
    CAPTURE_DIR_ENV,
    MAX_WINDOW_ROWS,
    PREFIX_ROWS,
    REQUEST_KEY,
    RESPONSE_ROWS,
    ROLLOUT_HIDDEN_LAYERS,
    ROLLOUT_HIDDEN_WIDTH,
    SESSION_RE,
    WINDOWS_PER_SESSION,
    token_digest,
    window_supervision_start,
)

logger = logging.getLogger(__name__)
SLOT_COUNT = 4


class PrefixWindow:
    def __init__(self, start, rows, capacity, layers, token_ids, next_ids):
        self.start = start
        self.rows = rows
        self.capacity = capacity
        device = layers[0].device
        shape = (len(layers), rows + capacity, layers[0].shape[-1])
        self.hidden = torch.empty(shape, device=device, dtype=layers[0].dtype)
        self.token_ids = token_ids.new_empty(rows + capacity)
        self.next_ids = next_ids.new_empty(rows + capacity)
        self.present = torch.zeros(rows + capacity, dtype=torch.bool, device=device)
        self.offsets = torch.arange(capacity, device=device)

    def add(self, positions, sampled, rejected, tokens, next_ids, layers):
        # Each verify row predicts the output at the same offset in sampled IDs.
        # Padding and rejected rows write to distinct slots beyond the export.
        offsets = self.offsets[: positions.numel()]
        relative = positions - self.start
        valid = (
            (relative >= 0)
            & (relative < self.rows)
            & (offsets < positions.numel() - rejected)
            & (offsets < sampled)
            & (next_ids >= 0)
        )
        dst = torch.where(valid, relative, self.rows + offsets)
        self.token_ids.index_copy_(0, dst, tokens)
        self.next_ids.index_copy_(0, dst, next_ids)
        self.present.index_copy_(0, dst, valid)
        for dest, source in zip(self.hidden.unbind(0), layers, strict=True):
            dest.index_copy_(0, dst, source)

    def payload(self):
        return {
            "hidden_states": self.hidden[:, : self.rows],
            "input_ids": self.token_ids[: self.rows],
            "next_token_ids": self.next_ids[: self.rows],
            "present": self.present[: self.rows],
        }

    def add_prefill(self, start, tokens, layers):
        first = max(start, self.start)
        last = min(start + tokens.numel(), self.start + self.rows)
        if last <= first:
            return
        target = slice(first - self.start, last - self.start)
        source = slice(first - start, last - start)
        self.token_ids[target].copy_(tokens[source])
        self.next_ids[target].fill_(-1)
        self.present[target].fill_(True)
        for dest, values in zip(self.hidden.unbind(0), layers, strict=True):
            dest[target].copy_(values[source])


def _pinned_payload(payload):
    return {
        name: torch.empty(
            tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True
        )
        for name, tensor in payload.items()
    }


def _copy_payload(payload, host):
    for name, source in payload.items():
        if name == "hidden_states":
            for dst_layer, src_layer in zip(
                host[name].unbind(), source.unbind(), strict=True
            ):
                dst_layer.copy_(src_layer, non_blocking=True)
        else:
            host[name].copy_(source, non_blocking=True)


class WindowExporter:
    """One bounded, reusable device-to-host slot owned by the rollout worker."""

    def __init__(self, window, *, flush):
        self.flush = flush
        self.device = window.hidden.device
        self.device_module = torch.get_device_module(self.device)
        with self.device_module.device(self.device):
            self.copy_stream = self.device_module.Stream()
            self.source_ready = self.device_module.Event()
            self.copy_done = self.device_module.Event()
        self.host = _pinned_payload(window.payload())
        self.writer = None
        self.failed = False
        self._inflight_window = None

    @property
    def busy(self):
        return self.writer is not None and self.writer.is_alive()

    def publish(self, window, path, metadata):
        if self.failed or self.busy:
            return None
        payload = window.payload()
        if window.hidden.device != self.device or any(
            source.shape != self.host[name].shape
            or source.dtype != self.host[name].dtype
            for name, source in payload.items()
        ):
            raise ValueError("Rollout hidden window does not match the copy slot")

        # The owned staging tensors must stay alive until the copy completes.
        self._inflight_window = window
        try:
            with self.device_module.device(self.device):
                self.source_ready.record(self.device_module.current_stream())
                self.copy_stream.wait_event(self.source_ready)
                with self.device_module.stream(self.copy_stream):
                    _copy_payload(payload, self.host)
                    self.copy_done.record(self.copy_stream)
            self.writer = threading.Thread(
                target=self._finish,
                args=(path, metadata),
                daemon=True,
            )
            self.writer.start()
        except Exception:
            self.failed = True
            logger.exception(
                "Disabled rollout hidden export after D2H submission failed"
            )
            return None
        return self.writer

    def _finish(self, path, metadata):
        try:
            with self.device_module.device(self.device):
                self.copy_done.synchronize()
        except Exception:
            # Keep the source alive until the runtime can confirm it is safe.
            self.failed = True
            logger.exception("SPECO prefix window D2H synchronization failed")
            return
        self._inflight_window = None
        missing = (~self.host["present"]).nonzero().flatten()
        count = int(missing[0]) if missing.numel() else self.host["present"].numel()
        start = metadata["start_position"]
        earliest_anchor = window_supervision_start(start, metadata["prompt_length"])
        if count < earliest_anchor - start + BLOCK_ROWS:
            return
        payload = {
            name: value[:, :count].contiguous()
            if name == "hidden_states"
            else value[:count]
            for name, value in self.host.items()
        }
        try:
            started = perf_counter()
            write_window(path, metadata, payload, flush=self.flush)
            logger.info(
                "SPECO green spool write seconds=%.6f rows=%d bytes=%d",
                perf_counter() - started,
                count,
                path.stat().st_size,
            )
        except (OSError, RuntimeError, ValueError):
            logger.exception("SPECO prefix window write failed")


@dataclass(frozen=True)
class CaptureRequest:
    session: str
    revision: int
    prompt: int
    digest: str
    max_tokens: int | None


@dataclass
class Slot:
    request_id: str | None = None
    window: PrefixWindow | None = None
    exporter: WindowExporter | None = None
    pending: tuple | None = None
    draft_revision: int = 0

    def clear(self):
        self.request_id = self.window = None


class RolloutCollector:
    adaptive = False
    expected_layers = ROLLOUT_HIDDEN_LAYERS

    def __init__(self, runner, *, flush):
        from vllm.distributed import get_tensor_model_parallel_rank

        self.done = get_tensor_model_parallel_rank() != 0
        if self.done:
            return
        if runner.pcp_manager is not None or runner.pp_handler is not None:
            raise ValueError("Rolling hidden capture requires TP-only MRV2")
        self.adaptive = runner.adaptive_verification is not None
        self.directory = Path(os.environ[CAPTURE_DIR_ENV])
        self.capacity = runner.num_speculative_steps + 1
        self.hidden_size = runner.model_config.get_hidden_size()
        if self.hidden_size != ROLLOUT_HIDDEN_WIDTH:
            raise ValueError(
                f"Rolling hidden capture requires hidden width {ROLLOUT_HIDDEN_WIDTH}, "
                f"got {self.hidden_size}"
            )
        self.flush = flush
        self.interval = int(os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_INTERVAL", 1))
        self.max_windows = int(
            os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_MAX_SESSIONS", 20)
        )
        self.rows = int(
            os.environ.get("SPECO_ONLINE_ROLLOUT_HIDDEN_ROWS", MAX_WINDOW_ROWS)
        )
        if self.rows != MAX_WINDOW_ROWS or min(self.interval, self.max_windows) < 1:
            raise ValueError("Invalid SPECO prefix window capture settings")
        self.metadata = {}
        # The producer budgets files. Only the trainer sees committed trajectories.
        self.exported = Counter()
        self.stats = Counter()
        self.submitted_requests = set()
        self.revision = -1
        self.slots = [Slot() for _ in range(SLOT_COUNT)]
        self.last_observed = None

    def register(self, request):
        record = (getattr(request.sampling_params, "extra_args", None) or {}).get(
            REQUEST_KEY
        )
        tokens = request.prompt_token_ids
        if not record or not tokens or request.mm_features:
            return
        session, revision = record
        if (
            not isinstance(session, str)
            or not SESSION_RE.fullmatch(session)
            or type(revision) is not int
            or revision < self.revision
        ):
            return
        if revision > self.revision:
            for slot in self.slots:
                slot.clear()
            self.metadata.clear()
            self.exported.clear()
            self.stats.clear()
            self.submitted_requests.clear()
            self.revision = revision
        if self.exported[session] < WINDOWS_PER_SESSION:
            self.metadata[request.req_id] = CaptureRequest(
                session,
                revision,
                len(tokens),
                token_digest(tokens),
                getattr(request.sampling_params, "max_tokens", None),
            )

    def _poll(self):
        for slot in self.slots:
            if slot.pending is None or slot.exporter.busy:
                continue
            path, session, revision = slot.pending
            if revision == self.revision:
                if path.is_file():
                    self.exported[session] += 1
                    self.stats["exported"] += 1
                else:
                    self.stats["incomplete_or_write_failed"] += 1
            slot.pending = None

    def forget(self, req_id):
        for slot in self.slots:
            if slot.request_id == req_id:
                self._submit(slot)
                break
        self.metadata.pop(req_id, None)
        self.submitted_requests.discard(req_id)

    def _submit(self, slot):
        req_id, window = slot.request_id, slot.window
        request = self.metadata[req_id]
        session, revision = request.session, request.revision
        slot.clear()
        self.submitted_requests.add(req_id)
        path = self.directory / str(revision) / session / f"{uuid4().hex}.shm"
        metadata = {
            "request_id": req_id,
            "session": session,
            "target_revision": revision,
            "draft_revision": slot.draft_revision,
            "start_position": window.start,
            "prompt_length": request.prompt,
            "prompt_digest": request.digest,
        }
        if (
            slot.exporter is None
            or slot.exporter.host["present"].numel() != window.rows
        ):
            slot.exporter = WindowExporter(window, flush=self.flush)
        if slot.exporter.publish(window, path, metadata) is not None:
            slot.pending = path, session, revision
        else:
            self.stats["export_unavailable"] += 1

    def _staged_rows(self):
        total = 0
        for slot in self.slots:
            window = slot.window
            inflight = getattr(slot.exporter, "_inflight_window", None)
            for live in (window, inflight):
                if live is not None:
                    total += live.rows + live.capacity
        return total

    def run(
        self, batch, final, aux, sampled_ids, num_sampled, num_rejected, draft_revision
    ):
        if draft_revision and batch.num_draft_tokens:
            observed = next(
                (
                    (self.metadata[key].revision, draft_revision)
                    for key in batch.req_ids
                    if key in self.metadata
                ),
                None,
            )
            if observed is not None and observed != self.last_observed:
                logger.warning(
                    "Online rollout verify target_revision=%d draft_revision=%d",
                    *observed,
                )
                self.last_observed = observed
        if self.revision < 0 or (self.revision + 1) % self.interval:
            return
        self._poll()
        active = {
            slot.request_id: slot for slot in self.slots if slot.request_id is not None
        }
        occupied = self.exported.copy()
        for req_id in active:
            occupied[self.metadata[req_id].session] += 1
        for slot in self.slots:
            if slot.pending is not None and slot.pending[2] == self.revision:
                occupied[slot.pending[1]] += 1
        eligible = [i for i, req in enumerate(batch.req_ids) if req in self.metadata]
        eligible.sort(
            key=lambda i: (
                batch.req_ids[i] not in active,
                occupied[self.metadata[batch.req_ids[i]].session],
                not batch.is_prefilling_np[i],
                i,
            )
        )
        layers = (*aux, final) if aux is not None else (final,)
        if len(layers) != self.expected_layers:
            if eligible and not self.stats["hidden_layout_unavailable"]:
                logger.warning(
                    "SPECO rolling capture expected %d hidden layers, got %d",
                    self.expected_layers,
                    len(layers),
                )
            self.stats["hidden_layout_unavailable"] += len(eligible)
            return

        trimmed = self.adaptive and sum(batch.num_scheduled_tokens) > batch.num_tokens
        for i in eligible:
            req_id = batch.req_ids[i]
            request = self.metadata[req_id]
            session, prompt = request.session, request.prompt
            slot = active.get(req_id)
            count = (
                int(batch.num_scheduled_tokens[i])
                if trimmed
                else int(batch.query_start_loc_np[i + 1] - batch.query_start_loc_np[i])
            )
            if count <= 0:
                continue
            computed = int(batch.num_computed_tokens_np[i])
            prefilling = bool(batch.is_prefilling_np[i])
            if not prefilling and count > min(self.capacity, sampled_ids.shape[-1]):
                continue
            if slot is not None and slot.draft_revision != draft_revision:
                slot.clear()
                self.stats["revision_changed"] += 1
                continue
            if slot is not None and computed >= slot.window.start + slot.window.rows:
                self._submit(slot)
                continue
            if slot is None:
                if (
                    req_id in self.submitted_requests
                    or occupied[session] >= WINDOWS_PER_SESSION
                    or occupied.total() >= self.max_windows
                ):
                    continue
                start = max(0, prompt - PREFIX_ROWS, computed)
                if computed + count <= start:
                    continue
                earliest_anchor = window_supervision_start(start, prompt)
                # A block also needs the next token for the last row. A late
                # decode window must first rebuild its full context.
                if (
                    request.max_tokens is not None
                    and earliest_anchor + BLOCK_ROWS >= prompt + request.max_tokens
                ):
                    self.submitted_requests.add(req_id)
                    self.stats["insufficient_token_budget"] += 1
                    continue
                rows = earliest_anchor + RESPONSE_ROWS - start
                slot = next(
                    (
                        item
                        for item in self.slots
                        if item.window is None
                        and item.pending is None
                        and not getattr(item.exporter, "failed", False)
                    ),
                    None,
                )
                if (
                    slot is None
                    or self._staged_rows() + rows + self.capacity
                    > WINDOWS_PER_SESSION * (MAX_WINDOW_ROWS + self.capacity)
                ):
                    self.stats["slot_or_budget_busy"] += 1
                    continue
                self.check_layout(layers, batch.num_tokens)
                slot.window = PrefixWindow(
                    start, rows, self.capacity, layers, batch.input_ids, sampled_ids
                )
                slot.request_id = req_id
                slot.draft_revision = draft_revision
                active[req_id] = slot
                occupied[session] += 1
                self.stats["started"] += 1

            if trimmed:
                selection, padding = verification_rows(batch, i, count)
            else:
                lo = int(batch.query_start_loc_np[i])
                selection, padding = slice(lo, lo + count), 0
            tokens = batch.input_ids[selection]
            values = tuple(layer[selection] for layer in layers)
            if prefilling:
                slot.window.add_prefill(computed, tokens, values)
            else:
                slot.window.add(
                    batch.positions[selection],
                    num_sampled[i],
                    num_rejected[i] + padding if trimmed else num_rejected[i],
                    tokens,
                    sampled_ids[i, :count],
                    values,
                )

    def drain(self):
        if self.done:
            return
        for slot in self.slots:
            if slot.window is not None:
                self._submit(slot)
        deadline = monotonic() + 30
        for slot in self.slots:
            exporter = slot.exporter
            if exporter is None:
                continue
            if exporter.writer is not None:
                exporter.writer.join(timeout=max(0, deadline - monotonic()))
            if (
                exporter.failed
                and not exporter.busy
                and exporter._inflight_window is not None
            ):
                # Submission can fail after enqueueing part of a copy. Wait on
                # the copy stream before releasing its source or reusing a slot.
                with exporter.device_module.device(exporter.device):
                    exporter.copy_stream.synchronize()
                exporter._inflight_window = None
            if exporter.busy or exporter._inflight_window is not None:
                raise RuntimeError(
                    "SPECO prefix window export has not drained before rollout sleep"
                )
        self._poll()
        for slot in self.slots:
            if slot.exporter is not None and slot.exporter.failed:
                slot.exporter = None
        logger.warning(
            "SPECO prefix capture revision=%d counts=%s",
            self.revision,
            dict(self.stats),
        )

    def check_layout(self, layers, num_tokens):
        if len(layers) != self.expected_layers or any(
            layer.ndim != 2
            or layer.shape[0] < num_tokens
            or layer.shape[1] != self.hidden_size
            or layer.device != layers[0].device
            or layer.dtype != torch.bfloat16
            for layer in layers
        ):
            shapes = [tuple(layer.shape) for layer in layers]
            raise ValueError(
                f"expected {self.expected_layers - 1} full-width aux tensors plus final; got {shapes}"
            )


def _capture(runner, method, *args, flush):
    if getattr(runner, "_speco_rolling_capture_disabled", False):
        return
    state = getattr(runner, "_speco_online_rollout_collector", None)
    if state is False or (state is not None and state.done):
        return
    if state is None and method != "register":
        return
    try:
        if state is None:
            state = RolloutCollector(runner, flush=flush)
            runner._speco_online_rollout_collector = state
        if not state.done:
            getattr(state, method)(*args)
    except Exception:  # noqa: BLE001
        logger.exception("SPECO prefix capture method %s failed", method)
        # Keep outstanding D2H references alive until the worker sleep hook
        # can drain them before reclaiming the device.
        runner._speco_rolling_capture_disabled = True


def install_rolling_window_capture(*, node_local=False):
    """Attach capture to the existing MRV2 request and sampling lifecycle."""
    from vllm.v1.worker.gpu import model_runner

    runner_cls = model_runner.GPUModelRunner
    if getattr(runner_cls, "_speco_rolling_capture_installed", False):
        return

    def capture(runner, method, *args):
        if method == "register":
            params = getattr(args[0], "sampling_params", None)
            extra = getattr(params, "extra_args", None)
            if not isinstance(extra, dict) or not extra.get(REQUEST_KEY):
                if not getattr(runner, "_speco_missing_session_warned", False):
                    logger.warning(
                        "Skipping untagged rollout request. If this is a training "
                        "request, check the Uni-Agent session bridge and %s.",
                        CAPTURE_DIR_ENV,
                    )
                    runner._speco_missing_session_warned = True
                return
        _capture(runner, method, *args, flush=not node_local)

    if getattr(model_runner, "_speco_capture_online", False):
        # Existing launchers already call these hooks from an instrumented runner.
        # Route those call sites to the same collector without wrapping a second time.
        from vllm.v1.worker.gpu import speco_rollout_hidden_collect

        speco_rollout_hidden_collect.call = capture
        runner_cls._speco_rolling_capture_installed = True
        return

    required = ("add_requests", "_remove_request", "sample_tokens", "sample")
    missing = [
        name for name in required if not callable(getattr(runner_cls, name, None))
    ]
    if missing:
        raise RuntimeError(f"Incompatible vLLM MRV2 rolling window hooks: {missing}")
    add, remove = runner_cls.add_requests, runner_cls._remove_request
    sample_tokens, sample = runner_cls.sample_tokens, runner_cls.sample

    @wraps(add)
    def add_requests(self, scheduler_output, *args, **kwargs):
        result = add(self, scheduler_output, *args, **kwargs)
        for request in scheduler_output.scheduled_new_reqs:
            capture(self, "register", request)
        return result

    @wraps(remove)
    def remove_request(self, req_id, *args, **kwargs):
        capture(self, "forget", req_id)
        return remove(self, req_id, *args, **kwargs)

    @wraps(sample_tokens)
    def save_execution_state(self, *args, **kwargs):
        collector = getattr(self, "_speco_online_rollout_collector", None)
        if (
            getattr(self, "_speco_rolling_capture_disabled", False)
            or not collector
            or collector.done
            or not collector.metadata
        ):
            return sample_tokens(self, *args, **kwargs)
        self._speco_rolling_execution_state = self.execute_model_state
        try:
            return sample_tokens(self, *args, **kwargs)
        finally:
            self._speco_rolling_execution_state = None

    @wraps(sample)
    def capture_sample(self, *args, **kwargs):
        result = sample(self, *args, **kwargs)
        state = getattr(self, "_speco_rolling_execution_state", None)
        if state is not None:
            if (
                not isinstance(result, tuple)
                or len(result) != 3
                or not isinstance(
                    getattr(result[0], "sampled_token_ids", None), torch.Tensor
                )
            ):
                logger.error(
                    "Disabling SPECO rolling capture for unsupported MRV2 sample output"
                )
                self._speco_rolling_capture_disabled = True
                return result
            sampler, num_sampled, num_rejected = result
            capture(
                self,
                "run",
                state.input_batch,
                state.hidden_states,
                state.aux_hidden_states,
                sampler.sampled_token_ids,
                num_sampled,
                num_rejected,
                getattr(self, "_speco_online_draft_revision", 0),
            )
        return result

    runner_cls.add_requests = add_requests
    runner_cls._remove_request = remove_request
    runner_cls.sample_tokens = save_execution_state
    runner_cls.sample = capture_sample
    runner_cls._speco_rolling_capture_installed = True
    logger.warning("SPECO installed native MRV2 rolling window capture: %s", __file__)
