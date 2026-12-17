# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
"""Node-local acceptance counters for the TP-only Ray rollout spool."""

import logging
import mmap
import os
from pathlib import Path
import tempfile

logger = logging.getLogger(__name__)
_PREFIX = "drafter/spec_decode/"
_MASK = (1 << 32) - 1


def _open_counter(directory):
    import fcntl

    Path(directory).mkdir(mode=0o700, parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        dir=directory, prefix="acceptance-", delete=False
    )
    try:
        # The open file owns the lock. Even a killed worker releases it.
        fcntl.flock(stream, fcntl.LOCK_EX)
        os.ftruncate(stream.fileno(), 8)
        mapping = mmap.mmap(stream.fileno(), 8, access=mmap.ACCESS_WRITE)
        os.replace(stream.name, stream.name + ".live")
        return stream, memoryview(mapping).cast("Q")
    except Exception:
        stream.close()
        Path(stream.name).unlink(missing_ok=True)
        raise


def publish_counts(worker, directory: str) -> None:
    """Publish one aligned word per verify batch without filesystem I/O after setup."""
    state = getattr(worker, "_speco_acceptance_counter", None)
    if state is False:
        return
    if state is None:
        try:
            state = _open_counter(directory)
        except (OSError, ImportError, ValueError):
            logger.exception("Failed to initialize node-local acceptance counters")
            worker._speco_acceptance_counter = False
            return
        worker._speco_acceptance_counter = state
    rounds = worker._speco_spec_decode_total_drafts
    hits = worker._speco_spec_decode_total_accepted
    state[1][0] = ((rounds & _MASK) << 32) | (hits & _MASK)


def read_counts(directory):
    """Ignore files left by stopped workers, including after an unclean restart."""
    import fcntl

    result = {}
    for path in Path(directory).glob("acceptance-*.live"):
        with path.open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                with mmap.mmap(stream.fileno(), 8, access=mmap.ACCESS_READ) as mapping:
                    with memoryview(mapping).cast("Q") as counts:
                        packed = counts[0]
                result[path.name] = (packed >> 32, packed & _MASK)
            else:
                # Paths are unique and only published after the writer takes its lock.
                path.unlink(missing_ok=True)
    return result


def _snapshot(trainer, directory):
    import ray

    rollout = trainer.config.actor_rollout_ref.rollout
    tp = int(rollout.tensor_model_parallel_size)
    pp = int(getattr(rollout, "pipeline_model_parallel_size", 1))
    dp = int(getattr(rollout, "data_parallel_size", 1))
    devices = int(trainer.config.trainer.n_gpus_per_node)
    if pp != 1 or dp != 1 or tp <= 0 or devices <= 0 or devices % tp:
        raise ValueError(
            "Node-local acceptance counters require TP-only rollout with one "
            f"output worker per replica, got TP={tp} PP={pp} DP={dp} "
            f"n_gpus_per_node={devices}"
        )
    expected = devices // tp
    stores = trainer._speco_rollout_spool.stores
    refs = [store.acceptance_counts.remote(directory) for store in stores]
    nodes = dict(ray.get(refs, timeout=10))
    if (
        not stores
        or len(nodes) != len(stores)
        or any(len(data) != expected for data in nodes.values())
    ):
        observed = {node: len(data) for node, data in nodes.items()}
        raise ValueError(
            f"Expected {expected} output workers per node across {len(stores)} "
            f"stores (TP={tp}), observed {observed}"
        )
    return {
        (node, key): pair for node, data in nodes.items() for key, pair in data.items()
    }


def step_metrics(trainer, directory):
    """Read once per step. Never attribute a restart or missing interval to one step."""
    step = int(trainer.global_steps)
    previous = getattr(trainer, "_speco_shm_snapshot", None)
    if previous is not None and previous[0] == step:
        return previous[2]
    result: dict[str, float] = {_PREFIX + "shm_complete": 0}
    try:
        current = _snapshot(trainer, directory)
    except Exception:
        # Monitoring must not invalidate a completed training step.
        logger.exception("SPECO_SHM_ACCEPTANCE_INCOMPLETE step=%s", step)
        return result

    result[_PREFIX + "shm_workers"] = len(current)
    trainer._speco_shm_snapshot = (step, current, result)
    if previous is None:
        if step != 1:
            return result
        old = dict.fromkeys(current, (0, 0))
    else:
        last_step, old, _ = previous
        if last_step + 1 != step or current.keys() != old.keys():
            logger.warning("SPECO_SHM_ACCEPTANCE_REBASE step=%s", step)
            return result

    # Each half wraps independently. A worker must contribute <2**32 per step.
    drafts = sum((pair[0] - old[key][0]) & _MASK for key, pair in current.items())
    accepted = sum((pair[1] - old[key][1]) & _MASK for key, pair in current.items())
    if drafts:
        result[_PREFIX + "mean_acceptance_length"] = 1 + accepted / drafts
        result[_PREFIX + "num_verify_steps"] = drafts
        result[_PREFIX + "num_accepted_tokens"] = accepted
        result[_PREFIX + "shm_complete"] = 1
    return result
