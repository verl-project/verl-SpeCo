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
        socket.setsockopt(zmq.RCVTIMEO, 300_000)
        socket.setsockopt(zmq.SNDTIMEO, 300_000)

    transport._init_socket = init_with_timeouts


def validate_receiver(worker: Any) -> None:
    """Reject accidental routing through the independent DFlash proposer."""
    from vllm_ascend.models.dspine import DSpineQwen3ForCausalLM
    from vllm_ascend.spec_decode.dspine_proposer import AscendDSpineProposer

    draft, proposer = worker._speco_resolve_draft_model()
    if not isinstance(draft, DSpineQwen3ForCausalLM) or not isinstance(
        proposer, AscendDSpineProposer
    ):
        raise RuntimeError("Expected the Ascend DSpine proposer and draft model.")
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


def install_online_weights(proposer, draft, receiver, publish_step, synchronize):
    """Load owned copies together so the engine can verify a complete bridge."""
    snapshot = []

    def stage(weights, _is_last=False):
        # The receiver reuses its SHM storage as soon as the callback returns.
        snapshot.extend(
            (name, tensor.detach().to(device="cpu", copy=True))
            for name, tensor in weights
        )

    try:
        receiver.receive_weights(on_bucket_received=stage)
        previous_step = getattr(draft, "_speco_dspine_publish_step", -1)
        if type(publish_step) is not int or publish_step <= previous_step:
            raise ValueError(
                f"Out-of-order DSpine publish step {publish_step}, worker already at {previous_step}."
            )
        if not snapshot:
            raise ValueError("Empty DSpine weight publication.")
        bridge = draft.model.selected_prefix_bridge
        probes = {
            "gate.bias": bridge.gate.bias,
            "gate.weight": bridge.gate.weight,
            "prev.weight": bridge.prev.weight,
            "predecessor_gate.weight": bridge.predecessor_gate.weight,
        }
        changed = 0
        for name, incoming in snapshot:
            key = name.removeprefix("model.").removeprefix("selected_prefix_bridge.")
            previous = probes.get(key)
            if previous is not None:
                changed += int(not incoming.equal(previous.detach().cpu()))
        draft.load_weights(iter(snapshot))
        draft.build_dspine_serial_tables()
        synchronize()
    except BaseException:
        proposer._speco_publish_failed = True
        raise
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
        "loaded_params": len(snapshot),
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
        },
    )
    if not isinstance(ack, (tuple, list)) or len(ack) != 1 or ack[0] is not True:
        raise RuntimeError(f"Missing TP=1 DSpine receiver acknowledgement: {ack!r}")
    return rpc(
        "update_dspine_weights_from_ipc",
        {"publish_step": publish_step, "use_shm": True},
    )


def validate_receipt(ack, publish_step, tensor_count):
    """Require a single TP=1 commit for exactly the snapshot we sent."""
    receipt = ack[0] if isinstance(ack, (tuple, list)) and len(ack) == 1 else None
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("publish_step")) is not int
        or receipt["publish_step"] != publish_step
        or type(receipt.get("loaded_params")) is not int
        or receipt["loaded_params"] != tensor_count
        or type(receipt.get("revision")) is not int
        or receipt["revision"] < 1
    ):
        raise RuntimeError(f"Missing DSpine draft commit acknowledgement: {ack!r}")
