# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Release idle NPU allocator blocks before an Actor's synchronous grad reduce."""

import logging
from functools import wraps

logger = logging.getLogger(__name__)


def _with_cache_trim(finalize, npu):
    @wraps(finalize)
    def finalize_after_trim(*args, **kwargs):
        npu.empty_cache()
        return finalize(*args, **kwargs)

    finalize_after_trim._speco_actor_presync_cache_trim = True
    return finalize_after_trim


def install_actor_presync_cache_trim(worker):
    """Wrap the callbacks installed by Megatron on this worker's Actor only."""
    actor = getattr(worker, "actor", None)
    if actor is None:
        return

    from verl_speco.integration.rollout_publish import actor_training_backend_name

    backend = actor_training_backend_name(getattr(worker, "config", None))
    engine = getattr(actor, "engine", None)
    chunks = getattr(engine, "module", None)
    if backend != "megatron" or not isinstance(chunks, (list, tuple)) or not chunks:
        raise RuntimeError(
            "SPECO Actor presync cache trim requires Megatron model chunks "
            f"with overlap_grad_reduce=False (backend={backend}, "
            f"module={type(chunks).__name__})"
        )

    import torch

    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        raise RuntimeError("SPECO Actor presync cache trim requires an NPU")

    from megatron.core.utils import get_model_config

    callbacks = {}
    for chunk in chunks:
        if (
            getattr(getattr(chunk, "ddp_config", None), "overlap_grad_reduce", None)
            is not False
        ):
            raise RuntimeError(
                "SPECO Actor presync cache trim requires overlap_grad_reduce=False"
            )
        config = get_model_config(chunk)
        finalize = getattr(config, "finalize_model_grads_func", None)
        if not callable(finalize):
            raise RuntimeError("Missing Megatron Actor finalize_model_grads_func")
        if not getattr(finalize, "_speco_actor_presync_cache_trim", False):
            callbacks[id(config)] = (config, finalize)

    for config, finalize in callbacks.values():
        config.finalize_model_grads_func = _with_cache_trim(finalize, npu)

    if callbacks:
        logger.info(
            "Enabled SPECO Actor presync cache trim (backend=%s, chunks=%d, "
            "overlap_grad_reduce=False)",
            backend,
            len(chunks),
        )
