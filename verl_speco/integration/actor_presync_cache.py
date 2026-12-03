# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Release idle NPU allocator blocks before an Actor's synchronous grad reduce."""

from functools import wraps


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

    import torch
    from megatron.core.utils import get_model_config

    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available():
        raise RuntimeError("SPECO Actor presync cache trim requires an NPU")

    chunks = getattr(actor.engine, "module", ())
    if not chunks:
        raise RuntimeError(
            "SPECO Actor presync cache trim requires Megatron model chunks"
        )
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
            config.finalize_model_grads_func = _with_cache_trim(finalize, npu)
