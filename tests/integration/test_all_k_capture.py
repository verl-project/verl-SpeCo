# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace as NS

import pytest

from verl_speco.integration import vllm_graph_capture as capture


@pytest.fixture
def config(monkeypatch):
    from verl_speco.integration import vllm_runtime as runtime

    policy = {"enabled": True, "dynamic_k": True}
    monkeypatch.setattr(
        runtime,
        "_load_env_drafter_config",
        lambda: {"enable": True, "workload_aware": policy},
    )
    monkeypatch.setattr(runtime, "_use_vllm_v2_model_runner_hint", lambda: True)
    monkeypatch.setattr(runtime, "_is_vllm_ascend_runtime_hint", lambda: False)

    class Config:
        num_speculative_tokens = 7
        speculative_config = NS(
            method="dspark",
            num_speculative_tokens_per_batch_size=[[1, 16, 7], [17, 256, 3]],
        )
        scheduler_config = NS(max_num_seqs=256)

        def get_decode_cudagraph_query_lens(self, decode_query_len):
            if decode_query_len == 1:
                return {1: 256}
            return {8: 16, 4: 256}

    return Config(), policy


def test_all_widths_without_schedule_changes(config):
    cfg, policy = config
    for _ in range(2):
        capture._install_query_lens(type(cfg))
    assert cfg.get_decode_cudagraph_query_lens(8) == {n: 256 for n in range(2, 9)}
    assert cfg.get_decode_cudagraph_query_lens(1) == {1: 256}
    assert cfg.speculative_config.num_speculative_tokens_per_batch_size == [
        [1, 16, 7],
        [17, 256, 3],
    ]
    policy["capture_all_k"] = False
    assert cfg.get_decode_cudagraph_query_lens(8) == {8: 16, 4: 256}


@pytest.mark.parametrize("mode", ["disabled", "fixed", "other", "ascend", "mrv1"])
def test_preserve_native_capture(config, monkeypatch, mode):
    from verl_speco.integration import vllm_runtime as runtime

    cfg, policy = config
    if mode == "disabled":
        policy["enabled"] = False
    elif mode == "fixed":
        cfg.speculative_config.num_speculative_tokens_per_batch_size = None
    elif mode == "other":
        cfg.speculative_config.method = "eagle3"
    elif mode == "ascend":
        monkeypatch.setattr(runtime, "_is_vllm_ascend_runtime_hint", lambda: True)
    else:
        monkeypatch.setattr(runtime, "_use_vllm_v2_model_runner_hint", lambda: False)
    capture._install_query_lens(type(cfg))
    assert cfg.get_decode_cudagraph_query_lens(8) == {8: 16, 4: 256}


def test_legacy_capture_lookup_is_scoped(config):
    cfg, _ = config

    def lookup():
        return [0, 7, 3]

    graphs = NS(build_dynamic_sd_schedule_lookup=lookup)

    class Manager:
        vllm_config = cfg
        decode_query_len = 8
        varlen_decode = False

        def _init_candidates(self, fail=False):
            if fail:
                raise RuntimeError("capture failure")
            return set(graphs.build_dynamic_sd_schedule_lookup()[1:])

    graphs.CudaGraphManager = Manager
    for _ in range(2):
        capture._install_legacy(graphs)
    manager = Manager()
    assert manager._init_candidates() == set(range(1, 8))
    assert lookup() == graphs.build_dynamic_sd_schedule_lookup() == [0, 7, 3]
    with pytest.raises(RuntimeError):
        manager._init_candidates(fail=True)
    assert graphs.build_dynamic_sd_schedule_lookup() == [0, 7, 3]
    manager.varlen_decode = True
    assert manager._init_candidates() == {3, 7}
