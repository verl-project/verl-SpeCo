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

import logging
import os
from typing import Any

from verl_speco.dspine_config import SHM_TIMEOUT_S, ascend_dspine_types

logger = logging.getLogger(__name__)


def record_target_refresh(worker: Any) -> None:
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


def _check_snapshot(model, snapshot):
    # Mirror the MRV1 loader's *source* keys. Its QKV and gate/up destinations
    # are fused. The shared target head and embedding must never be published.
    expected = {
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "draft_block_causal_version",
        "last_write_refine_version",
    }
    expected.update(
        f"selected_prefix_bridge.{key}"
        for key in model.selected_prefix_bridge.state_dict()
    )
    expected.update(
        f"layers.{i}.{name}.weight"
        for i in range(len(model.layers))
        for name in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "input_layernorm",
            "post_attention_layernorm",
        )
    )
    if snapshot.keys() != expected:
        raise ValueError(
            f"DSpine snapshot mismatch: missing={sorted(expected - snapshot.keys())}, "
            f"unexpected={sorted(snapshot.keys() - expected)}"
        )


def _read_probes(model):
    # Read small, unfused BF16 tensors directly from the live TP=1 model.
    bridge = model.selected_prefix_bridge
    probes = {
        "selected_prefix_bridge.gate.bias": bridge.gate.bias,
        "selected_prefix_bridge.gate.weight": bridge.gate.weight,
        "selected_prefix_bridge.prev.weight": bridge.prev.weight,
        "selected_prefix_bridge.predecessor_gate.weight": bridge.predecessor_gate.weight,
        "layers.0.input_layernorm.weight": model.layers[0].input_layernorm.weight,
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
        expected = {name: snapshot[name].clone() for name in before}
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
        weights = iter(snapshot.items())
        loaded = draft.load_weights(weights)
        if next(weights, None) is not None or (loaded is not None and not loaded):
            raise RuntimeError("DSpine loader did not consume the complete snapshot.")
        phase = "rebuild"
        draft.build_dspine_serial_tables()
        synchronize()
        phase = "verification"
        actual = _read_probes(draft.model)
        for name, tensor in actual.items():
            if tensor.dtype != expected[name].dtype or not tensor.equal(expected[name]):
                raise RuntimeError(f"DSpine post-load verification failed for {name}")
    except BaseException:
        proposer._speco_publish_failed = True
        logger.exception(
            "DSpine publication step %s failed during %s", publish_step, phase
        )
        raise
    changed = sum(
        not tensor.equal(before[name])
        for name, tensor in actual.items()
        if name.startswith("selected_prefix_bridge.")
    )
    revision = getattr(draft, "_speco_dspine_published_revision", 0) + 1
    draft._speco_dspine_publish_step = publish_step
    draft._speco_dspine_published_revision = revision
    logger.warning(
        "DSPINE_ASCEND023_DRAFT_COMMITTED revision=%d publish_step=%d worker_pid=%d tensors=%d "
        "bridge_probes_changed=%d/4 replica_rank=%s",
        revision,
        publish_step,
        os.getpid(),
        len(snapshot),
        changed,
        os.environ.get("VERL_REPLICA_RANK", "0"),
    )
    return {
        "revision": revision,
        "publish_step": publish_step,
        "received_tensors": len(snapshot),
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


async def start_publication(adapter, channel, publish_step):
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
    return rpc(
        "update_dspine_weights_from_ipc",
        {"publish_step": publish_step, "use_shm": True},
    )


def _valid_commit(receipt, step):
    return (
        isinstance(receipt, dict)
        and type(receipt.get("publish_step")) is int
        and receipt["publish_step"] == step
        and receipt.get("weights_verified") is True
        and type(receipt.get("received_tensors")) is int
        and receipt["received_tensors"] > 0
        and type(receipt.get("revision")) is int
        and receipt["revision"] > 0
    )


def validate_receipt(ack, publish_step, tensor_count):
    """Require a single TP=1 commit for exactly the snapshot we sent."""
    receipt = ack[0] if isinstance(ack, (tuple, list)) and len(ack) == 1 else None
    if (
        not _valid_commit(receipt, publish_step)
        or receipt["received_tensors"] != tensor_count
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
        revisions.add((receipt["revision"], receipt["received_tensors"]))
    if ranks != set(range(world_size)) or len(revisions) != 1:
        raise RuntimeError(
            f"Inconsistent DSpine replicas: ranks={ranks}, revisions={revisions}"
        )
