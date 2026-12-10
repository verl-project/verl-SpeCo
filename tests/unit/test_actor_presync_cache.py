# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl_speco.integration.actor_presync_cache import install_actor_presync_cache_trim
from verl_speco.main import configure_actor_presync_cache_runtime_env


@pytest.fixture
def npu_worker(monkeypatch):
    events = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_available=lambda: True, empty_cache=lambda: events.append("trim")
        ),
        raising=False,
    )

    megatron_utils = ModuleType("megatron.core.utils")
    megatron_utils.get_model_config = lambda chunk: chunk.config
    monkeypatch.setitem(sys.modules, megatron_utils.__name__, megatron_utils)
    result = object()

    def finalize(arg, *, flag):
        events.append((arg, flag))
        return result

    chunk = SimpleNamespace(
        config=SimpleNamespace(finalize_model_grads_func=finalize),
        ddp_config=SimpleNamespace(overlap_grad_reduce=False),
    )
    worker = SimpleNamespace(
        config={"actor": {"strategy": "megatron"}},
        actor=SimpleNamespace(engine=SimpleNamespace(module=[chunk])),
    )
    return worker, chunk, events, result


def test_trim_wraps_finalize_once_and_preserves_the_call(npu_worker):
    worker, chunk, events, result = npu_worker
    worker.actor.engine.module.append(chunk)

    install_actor_presync_cache_trim(worker)
    wrapped = chunk.config.finalize_model_grads_func
    install_actor_presync_cache_trim(worker)

    assert chunk.config.finalize_model_grads_func is wrapped
    assert wrapped("finalize", flag=True) is result
    assert events == ["trim", ("finalize", True)]


def test_without_actor_is_a_noop():
    install_actor_presync_cache_trim(SimpleNamespace(actor=None))


@pytest.mark.parametrize(("value", "expected_calls"), [("true", 1), ("false", 0)])
def test_worker_initialization_honors_trim_flag(monkeypatch, value, expected_calls):
    from verl_speco.integration import (
        actor_presync_cache,
        phase_timing,
        rollout_publish,
    )

    monkeypatch.setenv("SPECO_ACTOR_PRESYNC_CACHE_TRIM", value)
    monkeypatch.setattr(
        rollout_publish, "install_rollout_runtime_for_worker", lambda _: None
    )
    monkeypatch.setattr(
        rollout_publish, "install_oldlogprob_hidden_runtime_for_worker", lambda _: None
    )
    monkeypatch.setattr(
        rollout_publish, "validate_oldlogprob_hidden_runtime_for_worker", lambda _: None
    )
    monkeypatch.setattr(phase_timing, "phase_timing_enabled", lambda: False)
    calls = []
    monkeypatch.setattr(
        actor_presync_cache, "install_actor_presync_cache_trim", calls.append
    )

    class Worker:
        def init_model(self):
            return "initialized"

    class ActorWorker(rollout_publish.DraftWeightPublishMixin, Worker):
        config = {}

    worker = ActorWorker()
    assert worker.init_model() == "initialized"
    assert calls == [worker] * expected_calls


def test_fsdp_fails_with_an_actionable_error(npu_worker):
    worker, chunk, _, _ = npu_worker
    worker.config["actor"]["strategy"] = "fsdp2"
    worker.actor.engine.module = chunk

    with pytest.raises(RuntimeError, match="requires Megatron.*backend=fsdp2"):
        install_actor_presync_cache_trim(worker)


def test_without_npu_fails_before_loading_megatron(npu_worker, monkeypatch):
    worker, _, _, _ = npu_worker
    monkeypatch.setattr(torch.npu, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "megatron.core.utils", None)

    with pytest.raises(RuntimeError, match="requires an NPU"):
        install_actor_presync_cache_trim(worker)


@pytest.mark.parametrize("overlap", [True, None])
def test_invalid_overlap_leaves_every_callback_untouched(npu_worker, overlap):
    worker, chunk, _, _ = npu_worker
    finalize = chunk.config.finalize_model_grads_func
    worker.actor.engine.module.append(
        SimpleNamespace(ddp_config=SimpleNamespace(overlap_grad_reduce=overlap))
    )

    with pytest.raises(RuntimeError, match="overlap_grad_reduce=False"):
        install_actor_presync_cache_trim(worker)
    assert chunk.config.finalize_model_grads_func is finalize


@pytest.mark.parametrize(
    ("value", "expected"), [(1, "1"), (True, "1"), (0, "0"), (False, "0")]
)
def test_trim_config_normalization(monkeypatch, value, expected):
    key = "SPECO_ACTOR_PRESYNC_CACHE_TRIM"
    path = f"ray_kwargs.ray_init.runtime_env.env_vars.{key}"
    monkeypatch.setenv(key, "yes")
    config = OmegaConf.create({})
    OmegaConf.update(config, path, value, force_add=True)

    assert configure_actor_presync_cache_runtime_env(config) == {key: expected}
    assert OmegaConf.select(config, path) == expected


def test_trim_rejects_invalid_flag(monkeypatch):
    monkeypatch.setenv("SPECO_ACTOR_PRESYNC_CACHE_TRIM", "typo")
    with pytest.raises(ValueError, match="expects 1/0"):
        configure_actor_presync_cache_runtime_env(OmegaConf.create({}))
