# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Incremental immutable window publication using the shared hidden-store API."""

from collections import Counter, OrderedDict

from _thread import LockType
import hashlib
import json
import logging
import os
import struct
import threading
import weakref
import time
from pathlib import Path

import numpy as np
import torch
from verl_speco.producer.feature_export import hidden_states_are_finite

_LOCK = threading.Lock()
_WINDOW_LOCKS: weakref.WeakValueDictionary[Path, LockType] = (
    weakref.WeakValueDictionary()
)
# Bounded process-local diagnostic totals, independent of sample lifetime.
_STEP_TOTALS: OrderedDict[tuple, Counter] = OrderedDict()
# Diagnostics only: latest completed contiguous fragment for active windows.
_LAST_FRAGMENT: OrderedDict[Path, tuple] = OrderedDict()
logger = logging.getLogger(__name__)


def _sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _reject_replay(
    directory, plan, source, positions, old_ids, new_ids, old_bits, new_bits, payload
):
    strict = os.getenv("SPECO_CAPTURE_VERIFY_TRANSPORT") == "1"
    if not strict:
        (directory / "skipped").write_text("replay_conflict")
    if not strict and plan.get("global_step") is not None:
        step_key = (plan.get("run_id"), plan["global_step"])
        with _LOCK:
            totals = _STEP_TOTALS.setdefault(step_key, Counter())
            _STEP_TOTALS.move_to_end(step_key)
            if len(_STEP_TOTALS) > 8:
                _STEP_TOTALS.popitem(last=False)
            totals["replay_conflicts"] += 1
            count = totals["replay_conflicts"]
        if count > 1:
            logger.debug("Skipped conflicting rollout sample %s", plan["sample_id"])
            return
    mismatch = (old_ids != new_ids) | np.any(old_bits != new_bits, axis=1)
    row = int(np.flatnonzero(mismatch)[0])
    previous = (
        torch.from_numpy(old_bits[row].copy())
        .view(payload["hidden_states"].dtype)
        .float()
    )
    incoming = (
        torch.from_numpy(new_bits[row].copy())
        .view(payload["hidden_states"].dtype)
        .float()
    )
    with _LOCK:
        previous_fragment = _LAST_FRAGMENT.pop(directory, None)
    # A later non-overlapping write may be the only entry left in the cache.
    # Report provenance only when the recorded write actually owned this row.
    if previous_fragment is not None:
        span, _ = previous_fragment
        if (
            source != "previous_fragment"
            or not span[3] <= positions[row] < span[3] + span[4]
        ):
            previous_fragment = None
    reason = (
        f"Conflicting window replay sample={plan['sample_id']} step={plan.get('global_step')} "
        f"source={source} position={int(positions[row])} "
        f"first_token={int(old_ids[row])} next_token={int(new_ids[row])} "
        f"max_abs_hidden_diff={(previous - incoming).abs().max().item()} "
        f"request={plan.get('request_id')} incoming_decode={payload.get('_decode_span')} "
        f"compared_position_bounds=[{int(positions.min())},{int(positions.max()) + 1}) "
        f"distinct_positions_compared={np.unique(positions).size} "
        f"previous_decode_and_submit={previous_fragment} incoming_submit={payload.get('_submitted_at')}"
    )
    if strict:
        raise RuntimeError(reason)
    logger.warning("[rollout window] event=skip reason=replay_conflict %s", reason)


def write_window(directory, payload, plan):
    """Persist each fragment before its export marker can be removed."""
    directory = Path(directory)
    with _LOCK:
        window_lock = _WINDOW_LOCKS.setdefault(directory, threading.Lock())
    lock_started = time.perf_counter()
    with window_lock:
        write_started = time.perf_counter()
        lock_wait = write_started - lock_started
        if (directory / "skipped").exists():
            return
        # vLLM input IDs can arrive as int32; the window wire format is I64.
        if payload["token_ids"].dtype == torch.int32:
            payload = {**payload, "token_ids": payload["token_ids"].long()}
        if (directory / "window.ready").exists():
            existing, _ = load_window(directory)
            metadata = existing["metadata"]
            positions = payload["positions"]
            prefix = f"Conflicting window replay after immutable publication: sample={plan['sample_id']}"
            expected = {
                **{
                    key: plan.get(key)
                    for key in (
                        "sample_id",
                        "target_version",
                        "request_id",
                        "run_id",
                        "start",
                        "end",
                    )
                },
                "layer_ids": payload["layer_ids"],
                "layout": payload["layout"],
                "norm": payload["last_hidden_norm"],
            }
            for field, value in expected.items():
                if metadata.get(field) != value:
                    raise RuntimeError(
                        f"{prefix} field={field} stored={metadata.get(field)!r} incoming={value!r}"
                    )
            if positions.ndim != 1 or positions.dtype != torch.int64:
                raise RuntimeError(
                    f"{prefix} invalid positions shape={tuple(positions.shape)} dtype={positions.dtype}"
                )
            offsets = positions - metadata["start"]
            outside = (offsets < 0) | (offsets >= metadata["rows"])
            if outside.any():
                raise RuntimeError(
                    f"{prefix} out-of-range position={int(positions[outside][0])}"
                )
            for field in ("token_ids", "hidden_states"):
                stored = existing[field][offsets]
                incoming = payload[field]
                if stored.shape != incoming.shape or stored.dtype != incoming.dtype:
                    raise RuntimeError(
                        f"{prefix} field={field} expected={tuple(stored.shape)}/{stored.dtype} incoming={tuple(incoming.shape)}/{incoming.dtype}"
                    )
                if field == "hidden_states":
                    stored = stored.view(torch.int16)
                    incoming = incoming.contiguous().view(torch.int16)
                if not torch.equal(stored, incoming):
                    row = int((stored != incoming).nonzero()[0, 0])
                    raise RuntimeError(
                        f"{prefix} field={field} position={int(positions[row])}"
                    )
            return
        rows = int(plan["end"]) - int(plan["start"])
        hidden = payload["hidden_states"].contiguous()
        if hidden.ndim != 2 or hidden.shape[1] <= 0 or rows <= 0:
            raise RuntimeError("Invalid window hidden shape or range")
        positions = payload["positions"]
        tokens = payload["token_ids"]
        if (
            positions.ndim != 1
            or tokens.ndim != 1
            or positions.numel() != hidden.shape[0]
            or tokens.numel() != hidden.shape[0]
            or positions.dtype != torch.int64
            or tokens.dtype != torch.int64
        ):
            raise RuntimeError(
                f"Invalid window token/position shape or dtype: "
                f"tokens={tuple(tokens.shape)} {tokens.dtype}, "
                f"positions={tuple(positions.shape)} {positions.dtype}, "
                f"hidden={tuple(hidden.shape)}"
            )
        if not hidden_states_are_finite(hidden):
            raise RuntimeError("Window contains non-finite hidden states")
        if bool(
            ((positions < int(plan["start"])) | (positions >= int(plan["end"]))).any()
        ):
            raise RuntimeError("Window position outside reservation")
        width = hidden.shape[-1]
        descriptor = directory / "window.meta"
        metadata = {
            "rows": rows,
            "width": width,
            "dtype": str(hidden.dtype),
            "start": plan["start"],
            "end": plan["end"],
            "sample_id": plan["sample_id"],
            "run_id": plan.get("run_id"),
            "target_version": plan.get("target_version"),
            "request_id": plan.get("request_id"),
            "layer_ids": payload["layer_ids"],
            "layout": payload["layout"],
            "norm": payload["last_hidden_norm"],
            "transport_snapshot_verified": bool(
                payload.get("transport_snapshot_verified", False)
            ),
        }
        if hidden.dtype not in (torch.bfloat16, torch.float16):
            raise RuntimeError("Window store requires BF16 or FP16 capture")
        if not descriptor.exists():
            from verl_speco.integration.rollout_reference import _reserve

            budget = plan.get("reference_budget") or _reserve(plan)
            if budget is None:
                (directory / "skipped").write_text("byte_capacity")
                logger.warning(
                    "[rollout window] event=skip reason=byte_capacity sample=%s",
                    plan["sample_id"],
                )
                return
            metadata["budget"] = budget
            if rows * width * 2 + rows * 9 + 4096 > budget["bytes"]:
                from verl_speco.integration.rollout_reference import _release

                _release({"budget": budget})
                raise RuntimeError("Window exceeds reserved byte budget")
            descriptor.write_text(json.dumps(metadata))
            sizes = [rows * width * 2, rows * 8, rows]
            header = {}
            offset = 0
            for name, dtype, shape, size in zip(
                ("hidden_states", "token_ids", "coverage"),
                ("BF16" if hidden.dtype == torch.bfloat16 else "F16", "I64", "U8"),
                ([rows, width], [rows], [rows]),
                sizes,
            ):
                header[name] = {
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + size],
                }
                offset += size
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * ((-len(encoded)) % 8)
            with (directory / "window.safetensors").open("wb") as stream:
                stream.write(struct.pack("<Q", len(encoded)))
                stream.write(encoded)
                stream.truncate(8 + len(encoded) + offset)
        else:
            existing = json.loads(descriptor.read_text())
            metadata["budget"] = existing.get("budget")
            if existing != metadata:
                raise RuntimeError("Window layer/layout changed during request")
        path = directory / "window.safetensors"
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
        base = 8 + header_size
        mapping = np.memmap(path, dtype=np.uint8, mode="r+", offset=base)
        hidden_bytes = rows * width * 2
        token_end = hidden_bytes + rows * 8
        values = mapping[:hidden_bytes].view(np.uint16).reshape(rows, width)
        token_values = mapping[hidden_bytes:token_end].view(np.int64)
        coverage = mapping[token_end:]
        bits = hidden.view(torch.uint16).numpy()
        indices = positions.numpy() - int(plan["start"])
        token_ids = tokens.numpy()
        # Ordinary decode fragments cover a contiguous range. Avoid indexed
        # copies and sorting on that hot path; sparse/replayed rows remain valid.
        contiguous = len(indices) and (
            len(indices) == 1 or np.all(np.diff(indices) == 1)
        )
        if contiguous:
            target = slice(indices[0], indices[-1] + 1)
        else:
            target = indices
            unique, first, inverse = np.unique(
                indices, return_index=True, return_inverse=True
            )
            if len(unique) != len(indices) and (
                not np.array_equal(token_ids, token_ids[first][inverse])
                or not np.array_equal(bits, bits[first][inverse])
            ):
                _reject_replay(
                    directory,
                    plan,
                    "within_fragment",
                    positions.numpy(),
                    token_ids[first][inverse],
                    token_ids,
                    bits[first][inverse],
                    bits,
                    payload,
                )
                return
        present = coverage[target].astype(bool)
        if present.any():
            # Recomputed prefixes commonly overlap all but the last row. A
            # slice compares those 16-bit values in place, avoiding two hidden-sized
            # indexed copies per comparison. Sparse coverage uses exact indices.
            matched = np.flatnonzero(present)
            if contiguous and matched[-1] - matched[0] + 1 == len(matched):
                incoming = slice(matched[0], matched[-1] + 1)
                stored = slice(indices[matched[0]], indices[matched[-1]] + 1)
            else:
                incoming = matched
                stored = indices[matched]
            old_tokens, new_tokens = token_values[stored], token_ids[incoming]
            old_bits, new_bits = values[stored], bits[incoming]
            if not np.array_equal(old_tokens, new_tokens) or not np.array_equal(
                old_bits, new_bits
            ):
                _reject_replay(
                    directory,
                    plan,
                    "previous_fragment",
                    positions.numpy()[incoming],
                    old_tokens,
                    new_tokens,
                    old_bits,
                    new_bits,
                    payload,
                )
                return
        values[target] = bits
        token_values[target] = token_ids
        coverage[target] = 1
        complete = bool(coverage[-1] and coverage[0] and np.all(coverage))
        write_elapsed = time.perf_counter() - write_started
        started = time.perf_counter()
        mapping.flush()
        if complete:
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
        flush_elapsed = time.perf_counter() - started
        del coverage, token_values, values, mapping
        step_key = (plan.get("run_id"), plan.get("global_step"))
        with _LOCK:
            span = payload.get("_decode_span")
            if not complete and contiguous and span is not None:
                _LAST_FRAGMENT[directory] = (span, payload.get("_submitted_at"))
                _LAST_FRAGMENT.move_to_end(directory)
                if len(_LAST_FRAGMENT) > 1024:
                    _LAST_FRAGMENT.popitem(last=False)
            else:
                _LAST_FRAGMENT.pop(directory, None)
            totals = _STEP_TOTALS.setdefault(step_key, Counter())
            _STEP_TOTALS.move_to_end(step_key)
            if len(_STEP_TOTALS) > 8:
                _STEP_TOTALS.popitem(last=False)
            timing = payload.get("capture_timing", {})
            totals.update(
                export_tasks_equivalent=1 / timing.get("group_size", 1),
                snapshot_host_s=timing.get("snapshot_host_s", 0.0),
                d2h_submit_host_s=timing.get("d2h_submit_host_s", 0.0),
                snapshot_copy_submit_host_s=timing.get(
                    "snapshot_copy_submit_host_s", 0.0
                ),
                pending_marker_host_s=timing.get("pending_marker_host_s", 0.0),
                gpu_samples=int("d2h_gpu_s" in timing),
                sampled_snapshot_gpu_s=timing.get("snapshot_gpu_s", 0.0),
                sampled_d2h_gpu_s=timing.get("d2h_gpu_s", 0.0),
                fragments=1,
                hidden_bytes=hidden.numel() * hidden.element_size(),
                writer_lock_s=lock_wait,
                writer_work_s=write_elapsed,
                flush_s=flush_elapsed,
                executor_queue_s=payload.get("capture_timing", {}).get("queue_s", 0.0),
            )
            snapshot = dict(totals) if complete else None
        if complete:
            digest_started = time.perf_counter()
            metadata["digests"] = {"window.safetensors": _sha(path)}
            logger.warning(
                "[rollout window] step=%s process_totals=%s window_digest_s=%.6f",
                step_key,
                snapshot,
                time.perf_counter() - digest_started,
            )
            temporary = directory / "window.tmp"
            temporary.write_text(json.dumps(metadata))
            logger.debug(
                "[rollout window] event=ready sample=%s rows=%s bytes=%s",
                plan["sample_id"],
                rows,
                rows * width * 2,
            )
            os.replace(temporary, directory / "window.ready")


def seal_short_window(directory, end):
    """Publish a terminal prefix after the request's export jobs have drained."""
    metadata = json.loads((directory / "window.meta").read_text())
    from uuid import uuid4

    from safetensors import safe_open

    if not metadata["start"] < end <= metadata["end"]:
        raise RuntimeError("Invalid clipped window range")
    path = directory / "window.safetensors"
    retained_rows = end - metadata["start"]
    with safe_open(str(path), framework="pt", device="cpu") as data:
        coverage = data.get_slice("coverage")
        if coverage.get_shape() != [metadata["end"] - metadata["start"]]:
            raise RuntimeError("Invalid window coverage shape")
        if not bool((coverage[:retained_rows] == 1).all()):
            return False
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())
    metadata["clipped_end"] = end
    metadata["digests"] = {"window.safetensors": _sha(path)}

    temporary = directory / f"window-{uuid4().hex}.tmp"
    temporary.write_text(json.dumps(metadata))
    os.replace(temporary, directory / "window.ready")
    return True


class WindowChecksumError(RuntimeError):
    """The published window bytes do not match their recorded digest."""


def load_window(reference, *, timeout=120):
    """Verify and decode the same immutable window bytes."""
    from safetensors.torch import load

    directory = Path(reference)
    metadata = json.loads((directory / "window.ready").read_text())
    if (
        any(
            type(metadata.get(key)) is not int
            for key in ("rows", "width", "start", "end")
        )
        or metadata["width"] <= 0
        or metadata["start"] < 0
        or metadata.get("dtype") not in (str(torch.bfloat16), str(torch.float16))
    ):
        raise RuntimeError("Invalid window tensor contract metadata")
    path = directory / "window.safetensors"
    data = path.read_bytes()
    if metadata["digests"] != {"window.safetensors": hashlib.sha256(data).hexdigest()}:
        raise WindowChecksumError("Window checksum mismatch")
    size = len(data)
    payload = load(data)
    del data
    rows = metadata["end"] - metadata["start"]
    if (
        rows <= 0
        or metadata["rows"] != rows
        or payload["hidden_states"].shape != (rows, metadata["width"])
        or str(payload["hidden_states"].dtype) != metadata["dtype"]
        or payload["token_ids"].shape != (rows,)
        or payload["token_ids"].dtype != torch.int64
        or payload["coverage"].shape != (rows,)
        or payload["coverage"].dtype != torch.uint8
    ):
        raise RuntimeError("Invalid window tensor contract")
    clipped_end = metadata.get("clipped_end", metadata["end"])
    if (
        type(clipped_end) is not int
        or not metadata["start"] < clipped_end <= metadata["end"]
    ):
        raise RuntimeError("Invalid clipped window range")
    retained_rows = clipped_end - metadata["start"]
    if not bool((payload.pop("coverage")[:retained_rows] == 1).all()):
        raise RuntimeError("Incomplete window coverage")
    # The training sample owns its memory before source ACK/removal.
    return {
        "hidden_states": payload["hidden_states"][:retained_rows].clone(),
        "token_ids": payload["token_ids"][:retained_rows].clone(),
        "positions": torch.arange(metadata["start"], clipped_end),
        "metadata": metadata,
    }, size
