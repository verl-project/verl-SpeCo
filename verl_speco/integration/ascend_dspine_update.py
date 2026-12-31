# Copyright 2026 The verl-SpeCo contributors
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
"""Commit DSpine revisions to colocated Ascend workers at a rollout barrier.

The draft model shares the target embedding and output head. The model loader
also derives packed bridge and serial lookup tables from them, so neither
generic per-bucket loading nor a target-only refresh is sufficient.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import suppress
from typing import Any

from verl_speco.dspine_config import SHM_TIMEOUT_S

logger = logging.getLogger(__name__)

# Separate from the optional, per-bucket SHM ACK timeout. The trainer's
# clock bounds all replicas together, including a blocked worker event loop.
PUBLICATION_TIMEOUT_S = 300


def ascend_dspine_types() -> tuple[type[Any], type[Any]]:
    """Resolve and validate the Ascend adapter inside the engine worker."""
    from vllm_ascend.models.dspine import DSpineQwen3ForCausalLM
    from vllm_ascend.spec_decode.dspine_proposer import AscendDSpineProposer

    for method in ("load_weights", "build_dspine_serial_tables"):
        if not callable(getattr(DSpineQwen3ForCausalLM, method, None)):
            raise TypeError(f"Missing DSpine adapter method {method}")
    return DSpineQwen3ForCausalLM, AscendDSpineProposer


def check_online_receiver(
    worker,
    config,
    *,
    require_training,
    expected_replica_rank,
    expected_draft_socket,
    publish_step,
) -> bool:
    """Check the mode, destination and model before accepting a transfer."""
    if str(
        config.get("speculative_algorithm", "")
    ).strip().upper() != "DSPINE" or not isinstance(
        config.get("enable_drafter_training"), bool
    ):
        raise RuntimeError(
            "Missing DSpine drafter training configuration on the engine worker."
        )
    if require_training and not config["enable_drafter_training"]:
        raise RuntimeError("Fixed DSpine does not accept draft-weight publication.")
    if expected_replica_rank is not None:
        rank = int(os.environ.get("VERL_REPLICA_RANK", "0"))
        if rank != expected_replica_rank:
            raise RuntimeError(
                f"Draft publisher for replica {expected_replica_rank} reached replica {rank}."
            )
    if (
        expected_draft_socket is not None
        and expected_draft_socket != worker._get_speco_draft_zmq_handle()
    ):
        raise RuntimeError(
            "Draft publisher and engine worker resolved different SHM control sockets."
        )
    validate_receiver(worker, publish_step)
    return True


def mark_failed(worker: Any) -> None:
    # Teardown can remove the proposer. Preserve the original refresh error.
    with suppress(Exception):
        _, proposer = worker._speco_resolve_draft_model()
        if proposer is not None:
            proposer._speco_publish_failed = True


def refresh_target_tables(worker: Any) -> None:
    """Refresh derived tables for both fixed and online drafts after actor sync."""
    import torch

    worker.speco_check_dspine_online_receiver()
    draft, _ = worker._speco_resolve_draft_model()
    draft.build_dspine_serial_tables()
    torch.npu.synchronize()
    refresh = getattr(worker, "_speco_actor_refresh_count", 0) + 1
    worker._speco_actor_refresh_count = refresh
    logger.warning(
        "DSPINE_ASCEND023_TARGET_REFRESH worker_pid=%d replica_rank=%s refresh=%d",
        os.getpid(),
        os.environ.get("VERL_REPLICA_RANK", "0"),
        refresh,
    )


def bound_shm_waits(transport: Any) -> None:
    """Bound blocking handshakes when one peer fails before the next bucket."""
    import zmq

    init_socket = transport._init_socket

    def init_with_timeouts():
        init_socket()
        socket = transport.socket
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, SHM_TIMEOUT_S * 1000)
        socket.setsockopt(zmq.SNDTIMEO, SHM_TIMEOUT_S * 1000)

    transport._init_socket = init_with_timeouts


def validate_receiver(worker: Any, publish_step: int | None = None) -> None:
    """Reject accidental routing through the independent DFlash proposer."""
    DSpineQwen3ForCausalLM, AscendDSpineProposer = ascend_dspine_types()

    draft, proposer = worker._speco_resolve_draft_model()
    if not isinstance(draft, DSpineQwen3ForCausalLM) or not isinstance(
        proposer, AscendDSpineProposer
    ):
        raise TypeError("Expected the Ascend DSpine proposer and draft model.")
    if draft._dspine_tg is None or draft._dspine_tsv is None:
        raise RuntimeError("The DSpine model did not initialize its serial tables.")
    target = worker._speco_resolve_target_model()
    if (
        target is None
        or draft.lm_head is not target.lm_head
        or draft.model.embed_tokens is not target.model.embed_tokens
    ):
        raise RuntimeError(
            "DSpine must share the live target head and input embeddings."
        )
    if getattr(proposer, "_speco_publish_failed", False):
        raise RuntimeError(
            "Restart the DSpine worker after an incomplete weight update."
        )

    if publish_step is not None:
        _check_step(draft, publish_step)


def _check_step(draft, publish_step):
    previous = getattr(draft, "_speco_dspine_publish_step", -1)
    if type(publish_step) is not int or publish_step <= previous:
        raise ValueError(
            f"Out-of-order DSpine publish step {publish_step}, worker already at {previous}."
        )


_SOURCE_VERSIONS = ("draft_block_causal_version", "last_write_refine_version")
_VERIFY_CHUNK_BYTES = 8 * 1024 * 1024


def _source_views(model):
    """Undo MRV1's TP=1 packing with views. Exclude shared and derived tensors."""
    views = {
        "fc.weight": model.fc.weight,
        "hidden_norm.weight": model.hidden_norm.weight,
        "norm.weight": model.norm.weight,
    }
    for key, tensor in model.selected_prefix_bridge.state_dict().items():
        views[f"selected_prefix_bridge.{key}"] = tensor
    for i, layer in enumerate(model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        q, k, v = attn.qkv_proj.weight.split(
            (attn.q_size, attn.kv_size, attn.kv_size), dim=0
        )
        gate, up = mlp.gate_up_proj.weight.split(mlp.gate_up_proj.output_sizes, dim=0)
        prefix = f"layers.{i}."
        views[prefix + "self_attn.q_proj.weight"] = q
        views[prefix + "self_attn.k_proj.weight"] = k
        views[prefix + "self_attn.v_proj.weight"] = v
        views[prefix + "self_attn.o_proj.weight"] = attn.o_proj.weight
        views[prefix + "self_attn.q_norm.weight"] = attn.q_norm.weight
        views[prefix + "self_attn.k_norm.weight"] = attn.k_norm.weight
        views[prefix + "mlp.gate_proj.weight"] = gate
        views[prefix + "mlp.up_proj.weight"] = up
        views[prefix + "mlp.down_proj.weight"] = mlp.down_proj.weight
        views[prefix + "input_layernorm.weight"] = layer.input_layernorm.weight
        views[prefix + "post_attention_layernorm.weight"] = (
            layer.post_attention_layernorm.weight
        )
    return views


def _check_snapshot(model, snapshot):
    import torch

    views = _source_views(model)
    expected = views.keys() | set(_SOURCE_VERSIONS)
    if snapshot.keys() != expected:
        raise ValueError(
            f"DSpine snapshot mismatch: missing={sorted(expected - snapshot.keys())}, "
            f"unexpected={sorted(snapshot.keys() - expected)}"
        )
    # These two markers are consumed by the loader, not stored on the model.
    for name in _SOURCE_VERSIONS:
        marker = snapshot[name]
        if marker.dtype != torch.int64 or marker.ndim != 0 or marker.item() != 1:
            raise ValueError(f"Unsupported DSpine version tensor: {name}")
    for name, dest in views.items():
        src = snapshot[name]
        if dest.dtype != src.dtype or dest.shape != src.shape:
            raise ValueError(f"DSpine source dtype or shape mismatch for {name}")
    return views


def _verify_snapshot(model, snapshot):
    # Resolve destinations again after loading in case parameters were replaced.
    views = _check_snapshot(model, snapshot)
    verified = len(_SOURCE_VERSIONS)
    for name, dest in views.items():
        source = snapshot[name]
        live = dest.detach()
        if source.ndim == 0:
            source, live = source.view(1), live.view(1)
        if source.numel():
            row_bytes = source[0].numel() * source.element_size()
            rows = max(1, _VERIFY_CHUNK_BYTES // row_bytes)
            for start in range(0, source.size(0), rows):
                block = slice(start, start + rows)
                if not live[block].cpu().equal(source[block]):
                    raise RuntimeError(
                        f"DSpine post-load verification failed for {name}"
                    )
        verified += 1
    return verified


def _read_probes(model):
    # Track changes for diagnostics only. Every destination is verified separately.
    bridge = model.selected_prefix_bridge
    probes = {
        "selected_prefix_bridge.gate.bias": bridge.gate.bias,
        "selected_prefix_bridge.gate.weight": bridge.gate.weight,
        "selected_prefix_bridge.prev.weight": bridge.prev.weight,
        "selected_prefix_bridge.predecessor_gate.weight": bridge.predecessor_gate.weight,
    }
    return {k: v.detach().to(device="cpu", copy=True) for k, v in probes.items()}


def install_online_weights(proposer, draft, receiver, publish_step, synchronize):
    """Stage all buckets, validate the logical checkpoint and verify its application."""
    _check_step(draft, publish_step)
    snapshot = {}

    def stage(weights, _is_last=False):
        # The receiver reuses its SHM storage as soon as the callback returns.
        for raw_name, tensor in weights:
            name = raw_name.removeprefix("model.")
            if name in snapshot:
                raise ValueError(f"Duplicate DSpine tensor: {name}")
            snapshot[name] = tensor.detach().to(device="cpu", copy=True)

    try:
        receiver.receive_weights(on_bucket_received=stage)
        _check_snapshot(draft.model, snapshot)
        before = _read_probes(draft.model)
    except BaseException:
        proposer._speco_publish_failed = True
        logger.exception(
            "DSpine publication step %s failed during receive/validation", publish_step
        )
        raise
    # Recheck immediately before the first write. A stale request alone does
    # not poison an untouched model, but never constitutes a successful retry.
    _check_step(draft, publish_step)
    phase = "load"
    try:
        # The pinned adapter validates dtypes, version markers and terminal
        # state, consumes the entire iterator and returns None on success.
        # An explicit source-name report must be complete, but even a full
        # report cannot replace the live readback below.
        weights = iter(snapshot.items())
        loaded = draft.load_weights(weights)
        if next(weights, None) is not None or (
            loaded is not None and loaded != snapshot.keys()
        ):
            raise RuntimeError("DSpine loader did not consume the complete snapshot.")
        phase = "verification"
        started = time.perf_counter()
        verified = _verify_snapshot(draft.model, snapshot)
        verify_s = time.perf_counter() - started
        phase = "rebuild"
        draft.build_dspine_serial_tables()
        synchronize()
    except BaseException:
        proposer._speco_publish_failed = True
        logger.exception(
            "DSpine publication step %s failed during %s", publish_step, phase
        )
        raise
    changed = sum(not tensor.equal(snapshot[name]) for name, tensor in before.items())
    revision = getattr(draft, "_speco_dspine_published_revision", 0) + 1
    draft._speco_dspine_publish_step = publish_step
    draft._speco_dspine_published_revision = revision
    logger.warning(
        "DSPINE_ASCEND023_DRAFT_COMMITTED revision=%d publish_step=%d worker_pid=%d tensors=%d "
        "bridge_probes_changed=%d/4 replica_rank=%s verified_source_tensors=%d verify_s=%.6f",
        revision,
        publish_step,
        os.getpid(),
        len(snapshot),
        changed,
        os.environ.get("VERL_REPLICA_RANK", "0"),
        verified,
        verify_s,
    )
    return {
        "revision": revision,
        "publish_step": publish_step,
        "received_tensors": len(snapshot),
        "verified_source_tensors": verified,
        "weights_verified": True,
    }


def receive_weights(worker: Any, publish_step: int) -> dict:
    import torch
    from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
        BucketedWeightReceiver,
    )

    receiver = BucketedWeightReceiver(
        zmq_handle=worker._get_speco_draft_zmq_handle(),
        device=torch.device("cpu"),
        use_shm=True,
    )
    bound_shm_waits(receiver)
    draft, proposer = worker._speco_resolve_draft_model()
    with torch.inference_mode():
        receipt = install_online_weights(
            proposer, draft, receiver, publish_step, torch.npu.synchronize
        )
    worker._speco_draft_weight_source = "online"
    worker._speco_draft_runtime_revision = receipt["revision"]
    return receipt


def validate_publication(drafter, weights, step):
    if drafter.get("enable_drafter_training") is not True:
        raise RuntimeError("Fixed DSpine does not accept draft-weight publication.")
    if not weights:
        raise ValueError("Empty DSpine weight publication.")
    if type(step) is not int or step < 0:
        raise ValueError("DSpine publication requires a nonnegative GRPO step.")


async def _check_receiver(adapter, channel, publish_step):
    """Check the TP=1 receiver before starting a blocking transfer."""
    rpc = adapter.server_handle.speco_dspine_update_rpc.remote
    ack = await rpc(
        "speco_check_dspine_online_receiver",
        {
            "require_training": True,
            "expected_replica_rank": adapter.replica_rank,
            "expected_draft_socket": channel,
            "publish_step": publish_step,
        },
    )
    if not isinstance(ack, (tuple, list)) or len(ack) != 1 or ack[0] is not True:
        raise RuntimeError(f"Missing TP=1 DSpine receiver acknowledgement: {ack!r}")


def _valid_commit(receipt, step):
    return (
        isinstance(receipt, dict)
        and type(receipt.get("publish_step")) is int
        and receipt["publish_step"] == step
        and receipt.get("weights_verified") is True
        and type(receipt.get("received_tensors")) is int
        and receipt["received_tensors"] > 0
        and type(receipt.get("verified_source_tensors")) is int
        and receipt["verified_source_tensors"] == receipt["received_tensors"]
        and type(receipt.get("revision")) is int
        and receipt["revision"] > 0
    )


def validate_receipt(ack, publish_step, tensor_count):
    """Require a single TP=1 commit for exactly the snapshot we sent."""
    receipt = ack[0] if isinstance(ack, (tuple, list)) and len(ack) == 1 else None
    if (
        not _valid_commit(receipt, publish_step)
        or type(tensor_count) is not int
        or receipt["verified_source_tensors"] != tensor_count
    ):
        raise RuntimeError(f"Missing DSpine draft commit acknowledgement: {ack!r}")
    return receipt


def require_server_methods(server):
    for name in (
        "abort_all_requests",
        "speco_dspine_reset_kv_cache",
        "speco_dspine_update_rpc",
        "set_global_steps",
        "resume_generation",
    ):
        method = getattr(server, name, None)
        if method is None or not callable(getattr(method, "remote", None)):
            raise RuntimeError(f"Missing required DSpine RPC: {name}")


async def confirm_control(server, method, *args):
    # Both methods are void RPCs in verl 0.8. A missing method must not look
    # like an awaited None, and explicit failure payloads are never success.
    ack = await getattr(server, method).remote(*args)
    if ack is not None and ack is not True:
        raise RuntimeError(f"Invalid DSpine {method} acknowledgement: {ack!r}")


async def publish_online(
    adapter,
    channel,
    step,
    weights,
    tensor_count,
    make_sender,
    *,
    use_shm,
    pause,
    flush_before,
    flush_after,
):
    """Pause and publish one TP=1 replica with a single local time budget."""
    if not (
        adapter.rollout_rank == 0 and use_shm and pause and flush_before and flush_after
    ):
        raise ValueError(
            "DSpine requires TP=1, SHM, generation pause and pre/post cache flush."
        )
    if tensor_count <= 0:
        raise ValueError("DSpine requires a complete, named tensor snapshot.")
    server = adapter.server_handle
    require_server_methods(server)
    rank = adapter.replica_rank
    deadline = time.monotonic() + PUBLICATION_TIMEOUT_S
    timings = {}

    async def wait(phase, call, *args, **kwargs):
        # Construct the RPC only after checking the budget. In particular, a
        # late receiver must never trigger a cache reset or resume request.
        started = time.monotonic()
        remaining = deadline - started
        try:
            if remaining <= 0:
                raise TimeoutError
            result = await asyncio.wait_for(call(*args, **kwargs), timeout=remaining)
            # A synchronous ZMQ/device operation may have blocked the event loop.
            finished = time.monotonic()
            if finished >= deadline:
                raise TimeoutError
            timings[phase] = finished - started
            return result
        except (TimeoutError, asyncio.TimeoutError) as exc:
            raise TimeoutError(
                f"DSpine publication timed out: step={step} replica={rank} phase={phase}"
            ) from exc

    async def reset(phase):
        if await wait(phase, server.speco_dspine_reset_kv_cache.remote) is not True:
            raise RuntimeError(f"Missing DSpine KV reset acknowledgement: {phase}")

    try:
        paused = await wait(
            "pause", server.abort_all_requests.remote, reset_prefix_cache=True
        )
        if (
            not isinstance(paused, dict)
            or "error" in paused
            or paused.get("request_ids")
            or type(paused.get("aborted_count")) is not int
            or paused.get("aborted_count") != 0
        ):
            raise RuntimeError(
                f"DSpine update requires an idle, paused rollout: {paused!r}"
            )
        await reset("reset_before")
        await wait("preflight", _check_receiver, adapter, channel, step)
        future = server.speco_dspine_update_rpc.remote(
            "update_dspine_weights_from_ipc", {"publish_step": step, "use_shm": True}
        )
        sender = make_sender(channel, future, publication_deadline=deadline)
        bound_shm_waits(sender)
        await wait("send", sender.async_send_weights, weights)
        # Last bucket ACK only confirms staging. Loading, serial table rebuild,
        # device synchronization and verification still run on the receiver.
        ack = await wait("commit", lambda: future)
        receipt = validate_receipt(ack, step, tensor_count)
        await reset("reset_after")
        await wait(
            "set_global_steps", confirm_control, server, "set_global_steps", step
        )
        await wait("resume_generation", confirm_control, server, "resume_generation")
    except BaseException:
        # Ray cancellation cannot undo device writes. Never resume on error or
        # retry in place, even if the timed-out operation later completes.
        logger.exception(
            "DSpine publication failed: step=%s replica=%s. Restart the worker group.",
            step,
            rank,
        )
        raise
    logger.info(
        "DSpine publication step=%s replica=%s phases_s=%s", step, rank, timings
    )
    return {
        **receipt,
        "replica_rank": rank,
        "cache_reset": True,
        "step_updated": True,
        "resumed": True,
    }


def publish_group(dispatch, payload, step, world_size):
    """Submit without an implicit ray.get, then fence all replicas synchronously."""
    import ray

    deadline = time.monotonic() + PUBLICATION_TIMEOUT_S
    refs = dispatch(payload, global_steps=step)
    remaining = deadline - time.monotonic()
    error = f"DSpine rollout group timed out: step={step}. Restart the worker group."
    if remaining <= 0:
        raise TimeoutError(error)
    try:
        acks = ray.get(refs, timeout=remaining)
    except ray.exceptions.GetTimeoutError as exc:
        raise TimeoutError(error) from exc
    validate_group(acks, step, world_size)
    if time.monotonic() >= deadline:
        raise TimeoutError(error)


def validate_group(acks, step, world_size):
    """The synchronous actor group must confirm every distinct TP=1 replica."""
    if type(world_size) is not int or world_size <= 0:
        raise RuntimeError("Unknown DSpine rollout group size.")
    if not isinstance(acks, (tuple, list)) or len(acks) != world_size:
        raise RuntimeError("Incomplete DSpine rollout acknowledgements.")
    ranks = set()
    revisions = set()
    for ack in acks:
        receipt = ack.get("dspine") if isinstance(ack, dict) else None
        if (
            not _valid_commit(receipt, step)
            or ack.get("published") is not True
            or type(ack.get("published_version")) is not int
            or ack.get("published_version") != step
            or type(receipt.get("replica_rank")) is not int
            or receipt.get("cache_reset") is not True
            or receipt.get("step_updated") is not True
            or receipt.get("resumed") is not True
        ):
            raise RuntimeError(f"Invalid DSpine rollout acknowledgement: {ack!r}")
        ranks.add(receipt["replica_rank"])
        revisions.add((receipt["revision"], receipt["verified_source_tensors"]))
    if ranks != set(range(world_size)) or len(revisions) != 1:
        raise RuntimeError(
            f"Inconsistent DSpine replicas: ranks={ranks}, revisions={revisions}"
        )
