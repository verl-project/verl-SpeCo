# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Two-phase MLA publication. A failed publication requires worker recreation."""

import asyncio
import math


def _receipts(rows, *, revision, phase, expected=None):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise RuntimeError(f"MLA {phase} requires nonempty worker receipts")
    ranks = set()
    bases = set()
    for row in rows:
        if not isinstance(row, dict):
            raise RuntimeError(f"Invalid MLA {phase} receipt")
        rank = row.get("rank")
        if type(rank) is not int or rank in ranks:
            raise RuntimeError("Missing or duplicate MLA worker rank")
        ranks.add(rank)
        if (
            row.get("phase") != phase
            or type(row.get("revision")) is not int
            or row.get("revision") != revision
        ):
            raise RuntimeError(f"MLA {phase} receipt revision/phase mismatch")
        bases.add(row.get("base_revision"))
    if len(bases) != 1 or any(
        type(base) is not int or base < 0 or base >= revision for base in bases
    ):
        raise RuntimeError("MLA workers have inconsistent base revisions")
    if expected is not None and ranks != expected:
        raise RuntimeError("Incomplete MLA worker receipts")
    return ranks, bases


async def publish_mla_weights(
    revision, *, rpc, send, pause, clear_cache, resume, timeout_s=300
):
    """One coordinator owns all worker channels and the paused scheduler.

    RPC must aggregate every worker. send consumes preflight channel receipts,
    and must propagate receiver errors. A finite deadline bounds the entire
    publication. This function never resumes after a failed or uncertain phase;
    recreation is required even if only some workers acknowledged commit.
    """
    if type(revision) is not int or revision <= 0:
        raise ValueError("MLA publication revision must be a positive integer")
    if (
        not isinstance(timeout_s, (float, int))
        or isinstance(timeout_s, bool)
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("MLA publication timeout must be finite and positive")

    pause_attempted = False

    async def run():
        nonlocal pause_attempted
        preflight = await rpc("mla_update_preflight", revision=revision)
        ranks, bases = _receipts(preflight, revision=revision, phase="ready")
        pause_attempted = True
        result = await pause()
        if (
            not isinstance(result, dict)
            or result.get("error")
            or result.get("paused") is not True
        ):
            raise RuntimeError("MLA publisher did not confirm scheduler pause")
        try:
            task = asyncio.create_task(
                rpc("prepare_mla_weights_from_ipc", revision=revision)
            )
            try:
                await send(preflight, task)
                prepared = await task
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            _, prepared_bases = _receipts(
                prepared, revision=revision, phase="prepared", expected=ranks
            )
            if prepared_bases != bases:
                raise RuntimeError("MLA base revision changed during transfer")
            # Cache invalidation is scheduler-owned, after all derived writes
            # complete and before any worker may commit the new cache epoch.
            if await clear_cache() is not True:
                raise RuntimeError("MLA scheduler cache invalidation was not confirmed")
            committed = await rpc(
                "commit_mla_weight_update", revision=revision, cache_invalidated=True
            )
            _, committed_bases = _receipts(
                committed, revision=revision, phase="committed", expected=ranks
            )
            if committed_bases != bases:
                raise RuntimeError("MLA commit base revision mismatch")
            await resume()
            return committed
        except BaseException:
            raise

    try:
        return await asyncio.wait_for(run(), timeout=float(timeout_s))
    except BaseException:
        if not pause_attempted:
            raise
        # Best effort poisoning; failure/timeout here does not permit resume.
        # The coordinator's owner must terminate/recreate unreachable workers.
        try:
            await asyncio.wait_for(
                rpc("abort_mla_weight_update", revision=revision),
                timeout=min(float(timeout_s), 5.0),
            )
        except BaseException:
            pass
        raise


class MLAWorkerUpdateSession:
    """Worker-local pending transaction spanning separate prepare/commit RPCs."""

    def __init__(self, model, rank, base_revision, synchronize):
        self.model, self.rank, self.base_revision = model, rank, base_revision
        self.synchronize = synchronize
        self.pending = None
        self.revision = None
        self.cache_epoch = None

    def receipt(self, phase):
        return dict(
            rank=self.rank,
            base_revision=self.base_revision,
            revision=self.revision,
            phase=phase,
        )

    def prepare(self, receiver, revision):
        if self.pending is not None:
            raise RuntimeError("An MLA publication is already pending")
        if getattr(self.model, "_mla_weight_revision", 0) != self.base_revision:
            raise RuntimeError("MLA model and worker base revisions differ")
        self.revision = revision

        def check_cache_epoch():
            if self.cache_epoch != revision:
                raise RuntimeError("MLA scheduler cache epoch was not acknowledged")

        try:
            self.pending = self.model.begin_weight_update(
                revision,
                synchronize=self.synchronize,
                invalidate_cache=check_cache_epoch,
            )

            def consume(weights, _is_last=False):
                self.pending.add_bucket(weights)

            receiver.receive_weights(on_bucket_received=consume)
            self.pending.prepare_weights()
            return self.receipt("prepared")
        except BaseException:
            self.abort()
            raise

    def commit(self, revision, cache_invalidated):
        try:
            if (
                self.pending is None
                or revision != self.revision
                or cache_invalidated is not True
            ):
                raise RuntimeError(
                    "Invalid MLA commit or missing cache acknowledgement"
                )
            self.cache_epoch = revision
            self.pending.commit()
            return self.receipt("committed")
        except BaseException:
            self.abort()
            raise

    def abort(self):
        if self.pending is not None:
            self.pending.abort()
        # A peer may fail after this worker committed; prohibit its inference.
        self.model._mla_weights_valid = False


async def publish_vllm_mla_weights(
    adapter, weights, revision, *, timeout_s=300, bucket_mb=64
):
    """Explicit single-coordinator API, owning every channel in one server.

    Existing multi-adapter co-train callers remain gated. No target global_steps
    mutation is performed. Engine capability preflight must pass before sending.
    """
    from . import vllm_runtime as runtime

    if not isinstance(weights, (dict, list, tuple)):
        raise ValueError(
            "MLA multi-worker publication requires reusable named weights, not a one-shot iterator"
        )

    if (
        getattr(adapter, "rollout_rank", None) != 0
        or getattr(adapter, "node_rank", 0) != 0
    ):
        raise RuntimeError(
            "MLA publication requires one coordinator owning the complete server"
        )
    if type(bucket_mb) is not int or bucket_mb <= 0:
        raise ValueError("MLA bucket_mb must be a positive integer")
    lock = getattr(adapter, "_speco_mla_publish_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        adapter._speco_mla_publish_lock = lock
    async with lock:
        if getattr(adapter, "_speco_mla_recreation_required", False):
            raise RuntimeError("MLA publisher requires worker recreation")
        runtime._ensure_vllm_server_handle(adapter)

        async def server(method):
            handle = getattr(adapter.server_handle, method, None)
            if not callable(getattr(handle, "remote", None)):
                raise RuntimeError(f"Required MLA server method missing: {method}")
            return await handle.remote()

        async def rpc(method, **kwargs):
            if method == "abort_mla_weight_update":
                adapter._speco_mla_recreation_required = True
            if method == "prepare_mla_weights_from_ipc":
                kwargs.update(use_shm=True, timeout_s=timeout_s)
            result = await adapter._execute_method(
                method, timeout=timeout_s, kwargs=kwargs
            )
            if method == "mla_update_preflight":
                import socket

                if not isinstance(result, (list, tuple)) or any(
                    not isinstance(row, dict) or row.get("host") != socket.gethostname()
                    for row in result
                ):
                    raise RuntimeError(
                        "MLA SHM publication currently requires workers on the coordinator host"
                    )
            return result

        async def send(rows, receiver_task):
            from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import (
                BucketedWeightSender,
            )
            import zmq

            channels = [row.get("channel") for row in rows]
            if any(not isinstance(c, str) or not c for c in channels) or len(
                set(channels)
            ) != len(channels):
                raise RuntimeError(
                    "MLA preflight returned missing/duplicate transfer channels"
                )
            runtime.patch_verl_bucketed_weight_transfer_shm_reuse()
            deadline = runtime.time.monotonic() + timeout_s
            # One sender at a time bounds host staging memory across TP ranks.
            for channel in channels:

                class Sender(BucketedWeightSender):
                    def _init_socket(self):
                        super()._init_socket()
                        self.socket.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
                        self.socket.setsockopt(zmq.LINGER, 0)
                        self.socket = runtime._DraftShmAckSocket(
                            self.socket,
                            receiver_task,
                            channel,
                            timeout_s,
                            send_deadline=deadline,
                        )

                sender = Sender(
                    zmq_handle=channel, bucket_size_mb=bucket_mb, use_shm=True
                )
                await sender.async_send_weights(runtime._named_weight_iter(weights))

        try:
            return await publish_mla_weights(
                revision,
                rpc=rpc,
                send=send,
                pause=lambda: server("speco_pause_mla_update"),
                clear_cache=lambda: server("speco_clear_mla_cache"),
                resume=lambda: server("speco_resume_mla_update"),
                timeout_s=timeout_s,
            )
        except BaseException:
            raise
