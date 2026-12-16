# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Receiver coordination for MLA updates while the entire engine is paused.

The caller supplies real device synchronization and scheduler invalidation.
This does not enable the gated vLLM device IPC endpoint or pause graph replay.
"""


def receive_mla_weight_update(
    model,
    receiver,
    revision,
    *,
    synchronize,
    invalidate_cache,
    agree,
    expected_base_revision=None,
):
    """Drain a bucket receiver, prepare locally, then vote before publishing.

    Every participating rank must call this function with the same revision.
    ``agree`` must return True only if every rank prepared the same revision.
    A failed collective or lost process requires worker recreation. The external
    publisher must wait for all workers before resuming any engine execution.
    """
    if not callable(agree):
        raise ValueError("MLA updates require a rank agreement callback")
    update = None
    error = None
    count = 0
    base_revision = getattr(model, "_mla_weight_revision", 0)
    try:
        if (
            expected_base_revision is not None
            and base_revision != expected_base_revision
        ):
            raise RuntimeError("MLA worker and model base revisions differ")
        update = model.begin_weight_update(
            revision, synchronize=synchronize, invalidate_cache=invalidate_cache
        )

        def on_bucket_received(weights, _is_last=False):
            nonlocal count
            update.add_bucket(weights)
            count += 1

        receiver.receive_weights(on_bucket_received=on_bucket_received)
        update.prepare()
    except BaseException as exc:
        error = exc
    try:
        accepted = agree(revision, base_revision, error is None)
        if error is not None:
            raise error
        if accepted is not True:
            raise RuntimeError("MLA ranks did not prepare the same complete revision")
        update.commit()
        return {"revision": revision, "buckets": count}
    except BaseException:
        if update is not None:
            update.abort()
        model._mla_weights_valid = False
        raise


def gloo_revision_agreement(revision, base_revision, prepared, *, group=None):
    """CPU control-plane vote, separate from device/TP execution collectives.

    The group must have a finite timeout, and no rank may resume execution until
    the publisher has observed success from all ranks. This is not recovery from
    a crashed worker or a distributed atomic commit across process failures.
    """
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_backend(group) != "gloo":
        raise RuntimeError(
            "MLA CPU revision agreement requires an initialized Gloo group"
        )
    rows = [None] * dist.get_world_size(group)
    dist.all_gather_object(rows, (revision, base_revision, prepared), group=group)
    return (
        type(revision) is int
        and type(base_revision) is int
        and revision > base_revision
        and all(row == (revision, base_revision, True) for row in rows)
    )
