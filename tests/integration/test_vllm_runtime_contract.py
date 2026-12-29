# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
from __future__ import annotations

import ast
import asyncio
import json
import re
import sys
import types
from contextlib import nullcontext
from inspect import getsource
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
import verl_speco.integration.vllm_runtime as vllm_runtime


from verl_speco.integration.vllm_runtime import (
    SPECO_VLLM_REQUEST_STATS_TRACE_HEADER,
    SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX,
    SPECO_VLLM_WEIGHT_SYNC_WORKER_EXTENSION_CLS,
    SPECO_VLLM_WORKER_EXTENSION_CLS,
    SpecoVLLMColocateWorkerExtension,
    SpecoVLLMWeightSyncCompatExtension,
    _SpecoVLLMHttpServerMixin,
    _attach_vllm_request_stats_to_trace_headers,
    _decode_vllm_request_stats_trace_header,
    _describe_vllm_draft_logits,
    _dspark_confidence_head_enabled,
    _ensure_vllm_drafter_speculative_config_from_env,
    _ensure_vllm_server_drafter_env,
    _invoke_bucket_received_callback,
    _new_vllm_spec_decode_stats,
    _normalize_dflash_target_layer_aliases,
    _pop_vllm_request_stats_for_ids,
    _pop_vllm_request_stats_for_rollout_output,
    _record_vllm_request_acceptance_stats,
    _record_vllm_spec_decode_scheduler_stats,
    _rollout_idle_event_bus_name,
    _rollout_idle_worker_id_for_replica,
    _record_vllm_worker_spec_decode_output,
    _speco_can_use_npu_target_staging,
    _speco_npu_target_staging,
    _speco_npu_target_staging_decision,
    _speco_persistent_weight_shm_name,
    _set_vllm_request_stats_on_output,
    _stage_vllm_request_stats_for_rollout_output,
    _vllm_generate_request_id,
    _vllm_request_accept_stats_to_extra_fields,
    _vllm_request_accept_stats_to_scalar_extra_fields,
    _validate_vllm_dflash_drafter_config,
    _vllm_ascend_has_dspark_pr11153_k_query_runtime,
    _vllm_spec_decode_stats_to_metrics,
    attach_update_draft_weights_to_rollout,
    build_vllm_speculative_config_from_drafter,
    configure_vllm_runtime_from_config,
    patch_transformers_attention_layer_type_constants,
    patch_verl_bucketed_weight_transfer_npu_staging,
    patch_verl_bucketed_weight_transfer_shm_reuse,
    patch_vllm_dspark_draft_load_config,
    patch_vllm_dspark_registry_aliases,
    patch_vllm_dspark_runtime,
    speco_vllm_update_draft_weights,
)


@pytest.fixture(autouse=True)
def _isolate_drafter_config_environment(monkeypatch):
    # Bubble's generate wrapper now reads this config before upstream generate.
    # Track both names even when initially absent: legacy tests can write them
    # through os.environ rather than monkeypatch and leave non-JSON sentinels.
    monkeypatch.setenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, "")
    monkeypatch.setenv("VERL_SPECO_SGLANG_DRAFTER_CONFIG", "")
    from verl_speco.integration.phase_timing import logger

    saved = list(logger.handlers), logger.level, logger.disabled, logger.propagate
    yield
    for handler in list(logger.handlers):
        if handler not in saved[0]:
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(saved[1])
    logger.disabled, logger.propagate = saved[2:]


def _drafter(**overrides):
    config = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": "EAGLE3",
        "model_path": "/models/drafter",
        "rollout": {"spec_steps": 3},
        "training": {},
        "vllm": {},
    }
    config.update(overrides)
    return config


def _lilicorr_drafter(tmp_path: Path, **overrides):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LiLiCorrDraftModel"],
                "block_size": 16,
                "vocab_size": 128,
                "dflash_config": {
                    "block_size": 16,
                    "lilicorr_candidate_topk": 8,
                },
            }
        ),
        encoding="utf-8",
    )
    config = _drafter(
        speculative_algorithm="LILICORR",
        model_path=str(tmp_path),
        rollout={"spec_verify_tokens": 15},
        training={},
        vllm={},
    )
    config.update(overrides)
    return config


def test_vllm_lilicorr_final_config_is_eager_greedy_and_block_aligned(
    tmp_path: Path,
) -> None:
    config = build_vllm_speculative_config_from_drafter(
        _lilicorr_drafter(tmp_path)
    )

    assert config["num_speculative_tokens"] == 15
    assert config["draft_sample_method"] == "greedy"
    assert config["enforce_eager"] is True


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"speculative_config_overrides": {"num_speculative_tokens": 8}},
            "num_speculative_tokens",
        ),
        (
            {"speculative_config_overrides": {"draft_sample_method": "probabilistic"}},
            "draft_sample_method",
        ),
        (
            {"force_eager": False},
            "enforce_eager",
        ),
        (
            {"speculative_config_overrides": {"model": "other-checkpoint"}},
            "replace model",
        ),
        (
            {"speculative_config_overrides": {"method": "dspark"}},
            "final speculative method",
        ),
    ],
)
def test_vllm_lilicorr_rejects_invalid_drafter_overrides(
    tmp_path: Path, overrides: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_vllm_speculative_config_from_drafter(
            _lilicorr_drafter(tmp_path, vllm=overrides)
        )


@pytest.mark.parametrize(
    ("engine_kwargs", "message"),
    [
        (
            {"vllm": {"enforce_eager": False}},
            "enforce_eager=false",
        ),
        (
            {"vllm": {"speculative_config": {"num_speculative_tokens": 8}}},
            "num_speculative_tokens",
        ),
        (
            {"vllm": {"speculative_config": {"draft_sample_method": "probabilistic"}}},
            "draft_sample_method",
        ),
        (
            {"vllm": {"speculative_config": {"model": "other-checkpoint"}}},
            "replace model",
        ),
        (
            {"vllm": {"speculative_config": {"method": "dspark"}}},
            "final speculative method",
        ),
    ],
)
def test_vllm_lilicorr_rejects_invalid_final_merge(
    tmp_path: Path, monkeypatch, engine_kwargs: dict, message: str
) -> None:
    config = _lilicorr_drafter(tmp_path)
    monkeypatch.setattr(
        vllm_runtime, "_load_env_drafter_config", lambda: config
    )
    rollout = {"engine_kwargs": engine_kwargs}

    with pytest.raises(ValueError, match=message):
        _ensure_vllm_drafter_speculative_config_from_env(rollout)


@pytest.mark.parametrize("entry", ["initial", "server"])
@pytest.mark.parametrize("source", ["drafter", "engine"])
@pytest.mark.parametrize("field", ["norm_before_fc", "norm_output", "fc_norm"])
@pytest.mark.parametrize("enabled", [False, True])
def test_online_eagle3_checks_final_norm_config(
    tmp_path, monkeypatch, entry, source, field, enabled
):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.22.0")
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    original, other = tmp_path / "original", tmp_path / "other"
    original.mkdir()
    other.mkdir()
    (original / "config.json").write_text(json.dumps({field: enabled}), encoding="utf-8")
    # The nested input flag takes precedence over the flat flag.
    alternate = (
        {"eagle_config": {field: not enabled}, field: enabled}
        if field == "norm_before_fc"
        else {field: not enabled}
    )
    (other / "config.json").write_text(json.dumps(alternate), encoding="utf-8")
    drafter = _drafter(model_path=str(original))
    override = {"model": str(other)}
    if source == "drafter":
        drafter["vllm"]["speculative_config_overrides"] = override
    monkeypatch.setattr(vllm_runtime, "install_upstream_vllm_runtime_bridge", lambda: True)
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: drafter)

    def configure(engine_override=None):
        engine = {"speculative_config": engine_override or (override if source == "engine" else {})}
        rollout = {"name": "vllm", "drafter": drafter, "engine_kwargs": {"vllm": engine}}
        if entry == "initial":
            configure_vllm_runtime_from_config({"actor_rollout_ref": {"rollout": rollout}})
        else:
            _ensure_vllm_drafter_speculative_config_from_env(rollout)
        return rollout["engine_kwargs"]["vllm"]["speculative_config"]["model"]

    with pytest.raises(ValueError, match=field):
        configure()
    if source == "drafter":
        # Higher-priority engine kwargs can restore a compatible final model.
        assert configure({"model": str(original)}) == str(original)
    drafter["enable_drafter_training"] = False
    assert configure() == str(other)
    drafter["enable_drafter_training"] = True
    for mode in (" OFFLINE ", " Collect_Only "):
        drafter["training"]["mode"] = mode
        assert configure() == str(other)
    drafter["training"]["mode"] = "online"
    with pytest.raises(ValueError, match="method"):
        configure({"model": str(original), "method": "draft_model"})
    (other / "config.json").write_text(json.dumps({field: enabled}), encoding="utf-8")
    assert configure() == str(other)
    if field == "norm_output" and enabled:
        # Exercise the config-only entry points even in the lightweight CI job.
        eps = 1e-6
        for value in (eps, eps * 10):
            (other / "config.json").write_text(json.dumps({field: enabled, "rms_norm_eps": value}), encoding="utf-8")
            if value == eps:
                assert configure() == str(other)
            else:
                with pytest.raises(ValueError, match="rms_norm_eps"):
                    configure()
        def checkpoint(path, ids):
            nested = {"eagle_aux_hidden_state_layer_ids": ids}
            (path / "config.json").write_text(json.dumps({field: enabled, "eagle_config": nested}), encoding="utf-8")

        (other / "config.json").write_text(json.dumps({field: enabled}), encoding="utf-8")
        for path in (original, other):
            checkpoint(path, [1, 4, 7])
            with pytest.raises(ValueError, match="layer IDs"):
                configure()
            (path / "config.json").write_text(json.dumps({field: enabled}), encoding="utf-8")
        checkpoint(original, [2, 6, 9])
        for layers in ([9, 6, 2], [1, 4, 7]):
            checkpoint(other, layers)
            with pytest.raises(ValueError, match="layer IDs"):
                configure()
        checkpoint(other, [2, 6, 9])
        assert configure() == str(other)
    (other / "config.json").unlink()
    with pytest.raises(ValueError, match="config.json"):
        configure()


@pytest.mark.parametrize(
    "config,version,unsupported",
    [
        ({}, None, None),
        ({"norm_output": True}, "0.18.0", "norm_output"),
        ({"norm_output": True, "norm_before_fc": True}, "0.18.0", "norm_output"),
        ({"norm_output": True}, "0.22.0rc1", "norm_output"),
        ({"norm_output": True}, "0.22.0+local", None),
        ({"norm_output": True}, None, "norm_output"),
        ({"norm_output": True}, "unknown", "norm_output"),
        ({"norm_before_fc": True}, "0.18.0", None),
        ({"norm_before_fc": True, "num_aux_hidden_states": 3}, "0.18.0", None),
        ({"num_aux_hidden_states": 2, "norm_before_fc": False, "fc_norm": False, "norm_output": False,
          "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.18.0", "num_aux_hidden_states"),
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.21.0", "num_aux_hidden_states"),
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.22.0", None),
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, None, "num_aux_hidden_states"),
        ({"norm_before_fc": True, "num_aux_hidden_states": 1}, "0.18.0", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "num_aux_hidden_states": 5,
          "eagle_aux_hidden_state_layer_ids": [1, 2, 3, 4, 5]}, "0.21.0", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "num_aux_hidden_states": 5,
          "eagle_aux_hidden_state_layer_ids": [1, 2, 3, 4, 5]}, "0.22.0", None),
        ({"norm_before_fc": True, "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1]}},
         "0.21.0", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "eagle_config": {"use_aux_hidden_state": False}},
         "0.22.0", "use_aux_hidden_state"),
        ({"norm_before_fc": True, "target_layer_ids": [2]}, "0.22.0", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "num_aux_hidden_states": 0}, "0.22.0", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "num_aux_hidden_states": True}, "0.22.0", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "eagle_config": ["bad"]}, "0.22.0", "eagle_config"),
        ({"norm_before_fc": True, "eagle_config": {"use_aux_hidden_state": "false"}},
         "0.22.0", "use_aux_hidden_state"),
        ({"fc_norm": True}, "0.21.0", "fc_norm"),
        ({"fc_norm": True}, "0.22.0", None),
        ({"fc_norm": False}, "0.18.0", None),
        ({"eagle_config": {"norm_before_fc": True}}, "0.21.0", "norm_before_fc"),
        ({"eagle_config": {"norm_before_fc": True}}, "0.22.0", None),
        ({"norm_before_fc": True, "eagle_config": {"norm_before_fc": False}}, "0.21.0", "norm_before_fc"),
        ({"norm_before_fc": True, "eagle_config": {"norm_before_fc": True}}, "0.18.0", None),
    ],
)
def test_online_eagle3_vllm_norm_support(tmp_path, monkeypatch, config, version, unsupported):
    from importlib import metadata

    def installed(name):
        assert name == "vllm"
        if version is None:
            raise metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(metadata, "version", installed)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    drafter = _drafter(model_path=str(tmp_path))
    spec = {"model": str(tmp_path)}
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    for enabled, mode in [(True, "online"), (True, "offline"), (False, "online")]:
        drafter["enable_drafter_training"] = enabled
        drafter["training"]["mode"] = mode
        with pytest.raises(ValueError, match=unsupported) if unsupported else nullcontext():
            vllm_runtime._validate_final_eagle3_norm(drafter, spec)


def test_vllm_rollout_without_aux_projection(tmp_path, monkeypatch):
    config = {"num_aux_hidden_states": 2, "eagle_config": {"use_aux_hidden_state": False}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    drafter = _drafter(model_path=str(tmp_path), enable_drafter_training=False)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.18.0")
    vllm_runtime._validate_final_eagle3_norm(drafter, {"model": str(tmp_path)})


@pytest.mark.parametrize(
    "config,minimum",
    [
        ({"norm_before_fc": True}, "0.18.0"),
        ({"norm_output": True}, "0.22.1rc1"),
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.22.1rc1"),
    ],
)
def test_online_eagle3_ascend_pair(tmp_path, monkeypatch, config, minimum):
    from importlib import metadata

    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    spec = {"model": str(tmp_path)}
    drafter = _drafter(model_path=str(tmp_path), enable_drafter_training=False)
    versions = {"vllm": "0.22.1"}

    def installed(name):
        if name not in versions:
            raise metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(metadata, "version", installed)
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    vllm_runtime._validate_final_eagle3_norm(drafter, spec)
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: True)
    for version in (None, "unknown", "0.17.0" if minimum == "0.18.0" else "0.22.0"):
        if version:
            versions["vllm-ascend"] = version
        with pytest.raises(ValueError, match="vllm-ascend"):
            vllm_runtime._validate_final_eagle3_norm(drafter, spec)
    versions["vllm-ascend"] = minimum
    vllm_runtime._validate_final_eagle3_norm(drafter, spec)


@pytest.mark.parametrize("flags", [{}, {"fc_norm": True}, {"norm_output": True}])
def test_online_eagle3_override_checks_normalized_projection_layout(tmp_path, monkeypatch, flags):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.22.0")
    initial, final = tmp_path / "initial", tmp_path / "final"
    initial.mkdir()
    final.mkdir()
    config = dict(flags, hidden_size=8, target_hidden_size=4, num_aux_hidden_states=3)
    (initial / "config.json").write_text(json.dumps(config), encoding="utf-8")
    drafter = _drafter(model_path=str(initial))
    for count, width, hidden in [(2, 4, 8), (2, 6, 8), (3, 4, 16), (3, 4, 8)]:
        other = dict(config, num_aux_hidden_states=count, target_hidden_size=width, hidden_size=hidden)
        (final / "config.json").write_text(json.dumps(other), encoding="utf-8")
        if config == other:
            vllm_runtime._validate_final_eagle3_norm(drafter, {"model": str(final)})
        else:
            with pytest.raises(ValueError, match="target_hidden_size"):
                vllm_runtime._validate_final_eagle3_norm(drafter, {"model": str(final)})


def test_online_eagle3_new_draft_and_missing_config(tmp_path, monkeypatch):
    path = tmp_path / "draft"
    drafter = _drafter(model_path=str(path))
    spec = {"model": str(path)}
    vllm_runtime._validate_final_eagle3_norm(drafter, spec)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.18.0")
    drafter["training"].update(eagle3_norm_before_fc=True, eagle3_target_layer_ids="1,2")
    with pytest.raises(ValueError, match="num_aux_hidden_states"):
        vllm_runtime._validate_final_eagle3_norm(drafter, spec)
    path.mkdir()
    with pytest.raises(ValueError, match="config.json"):
        vllm_runtime._validate_final_eagle3_norm(drafter, spec)


@pytest.mark.parametrize("ids", [True, [True, 4], [1.7, 4], "[1.7,4]", [7, 4, 1], [1, 1, 7], [1, -3]])
def test_online_eagle3_vllm_checks_capture_order(tmp_path, ids, monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.22.1")
    path = str(tmp_path / "new")
    drafter = _drafter(model_path=path, training={"eagle3_target_layer_ids": ids})
    with pytest.raises(ValueError, match="target_layer_ids|layer IDs"):
        vllm_runtime._validate_final_eagle3_norm(drafter, {"model": path})
    drafter["training"]["eagle3_target_layer_ids"] = "1,4"
    vllm_runtime._validate_final_eagle3_norm(drafter, {"model": path})


def test_online_eagle3_vllm_checks_flat_capture_ids(tmp_path):
    config = {"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4, 7]},
              "eagle_aux_hidden_state_layer_ids": [1, 5, 7]}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    path = str(tmp_path)
    with pytest.raises(ValueError, match="layer IDs"):
        vllm_runtime._validate_final_eagle3_norm(_drafter(model_path=path), {"model": path})


def test_online_eagle3_vllm_checks_representation_of_final_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.18.0")
    original, final = tmp_path / "original", tmp_path / "final"
    original.mkdir()
    final.mkdir()
    (original / "config.json").write_text('{"norm_before_fc": true}', encoding="utf-8")
    (final / "config.json").write_text('{"eagle_config": {"norm_before_fc": true}}', encoding="utf-8")
    with pytest.raises(ValueError, match="norm_before_fc"):
        vllm_runtime._validate_final_eagle3_norm(_drafter(model_path=str(original)), {"model": str(final)})


def test_vllm_speculative_config_maps_eagle3_contract() -> None:
    config = build_vllm_speculative_config_from_drafter(_drafter())

    assert config == {
        "draft_sample_method": "greedy",
        "method": "eagle3",
        "model": "/models/drafter",
        "num_speculative_tokens": 3,
    }


def test_vllm_rollout_idle_event_config_maps_replica_to_worker() -> None:
    drafter_cfg = _drafter(
        training={
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {
                    "event_bus_name": "bubble-bus",
                    "training_groups": [["worker-0", "worker-1"]],
                },
            }
        }
    )

    assert _rollout_idle_event_bus_name(drafter_cfg) == "bubble-bus"
    assert _rollout_idle_worker_id_for_replica(drafter_cfg, 1) == "worker-1"


def test_vllm_server_restores_idle_event_config_from_server_config(monkeypatch) -> None:
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    drafter_cfg = _drafter(
        training={
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {"event_bus_name": "bubble-bus"},
            }
        }
    )

    resolved, source = _ensure_vllm_server_drafter_env(
        {"rollout": {"drafter": drafter_cfg}}
    )

    assert source == "server_config"
    assert _rollout_idle_event_bus_name(resolved) == "bubble-bus"


@pytest.mark.parametrize("has_server_config", [False, True])
def test_vllm_server_restores_sync_opd_config_without_idle_bus(
    monkeypatch, has_server_config
):
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    monkeypatch.delenv("VERL_SPECO_SGLANG_DRAFTER_CONFIG", raising=False)
    runtime_config = _drafter(
        training={
            "scheduler": {"execution": {"strategy": "sync"}},
            "drafter_opd": {"enable": True, "capture_verify_trace": True},
        }
    )
    server_config = (
        _drafter(
            training={
                "scheduler": {"execution": {"strategy": "sync"}},
            }
        )
        if has_server_config
        else {}
    )
    resolved, source = _ensure_vllm_server_drafter_env(
        {"rollout": {"drafter": server_config}}, json.dumps(runtime_config)
    )
    assert source == ("server_config" if has_server_config else "server_class")
    assert resolved == runtime_config
    assert vllm_runtime._load_env_drafter_config() == runtime_config


def test_vllm_server_uses_embedded_runtime_config_when_server_config_is_stale(
    monkeypatch,
) -> None:
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    stale_config = _drafter(training={"scheduler": {}})
    runtime_config = _drafter(
        training={
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {"event_bus_name": "runtime-bubble-bus"},
            }
        }
    )

    resolved, source = _ensure_vllm_server_drafter_env(
        {"rollout": {"drafter": stale_config}},
        json.dumps(runtime_config),
    )

    assert source == "server_class"
    assert _rollout_idle_event_bus_name(resolved) == "runtime-bubble-bus"


@pytest.mark.parametrize("pre_remote_patch", [False, True])
def test_merged_server_launch_restores_bubble_config_before_initial_draft(
    monkeypatch, pre_remote_patch
):
    drafter = _drafter(
        speculative_algorithm="DSPARK",
        training={
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {"event_bus_name": "merge-bubble-bus"},
            }
        },
    )
    monkeypatch.setenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, json.dumps(drafter))
    monkeypatch.setattr(
        vllm_runtime, "install_vllm_runtime_observability", lambda: None
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_ensure_vllm_drafter_speculative_config_from_env",
        lambda cfg: None,
    )

    class Upstream:
        async def launch_server(self):
            return "launched"

        async def run_server(self, args):
            pass

        async def generate(self, request_id):
            return SimpleNamespace(extra_fields={})

    original_methods = {name: getattr(Upstream, name) for name in ("launch_server", "run_server", "generate")}
    if pre_remote_patch:
        assert vllm_runtime._patch_upstream_vllm_http_server_methods(Upstream)
    cls = vllm_runtime._build_speco_vllm_http_server_class(
        SimpleNamespace(vLLMHttpServer=Upstream)
    )
    # A Ray worker imports the upstream base afresh: driver-side mutations
    # are absent there. The serialized subclass must own its bridge methods.
    if pre_remote_patch:
        for name, method in original_methods.items():
            setattr(Upstream, name, method)
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV)
    server = cls()
    server.config = {"name": "vllm"}
    assert asyncio.run(server.launch_server()) == "launched"
    assert (
        _rollout_idle_event_bus_name(vllm_runtime._load_env_drafter_config())
        == "merge-bubble-bus"
    )
    assert server._speco_initial_draft_weights_required
    assert not server._speco_initial_draft_weights_ready


@pytest.mark.parametrize("prepatched", [False, True])
def test_server_class_refreshes_capture_budget_snapshot(monkeypatch, prepatched):
    class Upstream:
        pass

    if prepatched:
        Upstream._speco_vllm_http_methods_patched = True
    module = SimpleNamespace(vLLMHttpServer=Upstream)
    for limit in (16, 32):
        payload = {
            "training": {
                "collect_hidden_states_from_vllm": True,
                "max_collect_samples_per_step_per_replica": limit,
            }
        }
        monkeypatch.setenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, json.dumps(payload))
        module.vLLMHttpServer = vllm_runtime._build_speco_vllm_http_server_class(module)
        snapshot = json.loads(module.vLLMHttpServer._speco_drafter_config_env)
        assert snapshot["training"]["max_collect_samples_per_step_per_replica"] == limit


@pytest.mark.parametrize("serving_revision", [None, 0])
def test_specopd_request_rejects_unacknowledged_revision_before_generation(monkeypatch, serving_revision):
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: {
        "training": {"specopd": {"enable": True}},
    })
    server = SimpleNamespace(_speco_serving_drafter_revision=serving_revision)
    async def generate(**kwargs):
        pytest.fail("an unacknowledged proposal revision must not reach generation")
    with pytest.raises(RuntimeError, match="acknowledged serving drafter revision"):
        asyncio.run(vllm_runtime._speco_generate_with_request_stats_unblocked(
            server, generate, (), {"sampling_params": {"_specopd_drafter_revision": 1}},
        ))


def test_specopd_vllm_uses_the_server_temperature_and_existing_verify_width(monkeypatch):
    from verl_speco.integration import specopd_window

    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: {
        "speculative_algorithm": "DSPARK",
        "rollout": {"spec_verify_tokens": 5},
        "training": {
            "dspark_num_anchors": 32,
            "specopd": {"enable": True, "anchor_count": None},
        },
    })
    server = SimpleNamespace(
        config=SimpleNamespace(temperature=0.6, response_length=32),
        global_steps=1,
        _speco_serving_drafter_revision=2,
        _speco_request_id_from_generate_call=lambda *_: "request",
    )

    class WindowReady(Exception):
        pass

    def inspect_window(spec, *args):
        assert (spec.temperature, spec.proposal_width) == (0.6, 5)
        assert spec.max_proposal_tokens_per_request == 24 * 5
        raise WindowReady

    monkeypatch.setattr(specopd_window, "make_window", inspect_window)
    for temperature, failure in ((0.6, WindowReady), (1.0, ValueError)):
        with pytest.raises(failure):
            asyncio.run(vllm_runtime._speco_generate_with_request_stats_unblocked(
                server, None, (), {
                    "prompt_ids": [10],
                    "sampling_params": {
                        "temperature": temperature, "_specopd_drafter_revision": 2,
                    },
                },
            ))


def test_reinstall_bridge_refreshes_config_after_early_install(monkeypatch):
    class Server:
        async def launch_server(self):
            pass

        async def run_server(self, args):
            pass

        async def generate(self):
            pass

    upstream = types.ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    upstream.vLLMHttpServer = Server
    upstream.vLLMReplica = type("Replica", (), {})
    modules = {
        "ray": types.ModuleType("ray"),
        "verl": types.ModuleType("verl"),
        "verl.workers": types.ModuleType("verl.workers"),
        "verl.workers.rollout": types.ModuleType("verl.workers.rollout"),
        "verl.workers.rollout.replica": types.ModuleType("verl.workers.rollout.replica"),
        "verl.workers.rollout.vllm_rollout": types.ModuleType("verl.workers.rollout.vllm_rollout"),
        upstream.__name__: upstream,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name and name.rsplit(".", 1)[0] in modules:
            setattr(modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], module)
    monkeypatch.setattr(vllm_runtime, "install_vllm_runtime_observability", lambda: None)
    monkeypatch.setattr(vllm_runtime, "patch_vllm_server_adapter_update", lambda: None)
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    assert vllm_runtime.install_upstream_vllm_runtime_bridge()
    server = upstream.vLLMHttpServer
    assert server._speco_drafter_config_env is None
    payload = json.dumps(_drafter(training={"drafter_opd": {"enable": True, "method": "draft_opd"}}))
    monkeypatch.setenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, payload)
    assert vllm_runtime.install_upstream_vllm_runtime_bridge()
    assert upstream.vLLMHttpServer is server
    assert server._speco_drafter_config_env == payload


def test_http_bridge_survives_cloudpickle_fresh_import(tmp_path, monkeypatch):
    import importlib.util
    import os
    import subprocess
    cloudpickle = pytest.importorskip("cloudpickle")
    module_name = "speco_fresh_http_probe"
    source = tmp_path / (module_name + ".py")
    source.write_text('class Upstream:\n    async def generate(self): return "native"\n    async def launch_server(self): return "native-launch"\n    async def run_server(self, args): return None\n', encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    native = module.Upstream.generate

    async def patched(self):
        return "bridge:" + await native(self)

    module.Upstream.generate = patched
    module.Upstream._speco_vllm_http_methods_patched = True
    cls = vllm_runtime._build_speco_vllm_http_server_class(SimpleNamespace(vLLMHttpServer=module.Upstream))
    payload = tmp_path / "server.pickle"
    payload.write_bytes(cloudpickle.dumps(cls))
    code = ('import asyncio,cloudpickle,sys; import speco_fresh_http_probe as m; '
            'c=cloudpickle.loads(open(sys.argv[1],"rb").read()); '
            'print(asyncio.run(m.Upstream().generate())); print(asyncio.run(c().generate()))')
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")])}
    result = subprocess.run([sys.executable, "-c", code, str(payload)], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-2:] == ["native", "bridge:native"]


def test_sync_generation_does_not_enter_bubble_lease(monkeypatch):
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: _drafter())
    monkeypatch.setattr(
        vllm_runtime,
        "_speco_generate_with_idle_lease",
        lambda *args: pytest.fail("Sync must not acquire a Bubble lease"),
    )

    class Upstream:
        async def generate(self, request_id):
            return SimpleNamespace(extra_fields={})

    class Server(_SpecoVLLMHttpServerMixin, Upstream):
        pass

    assert asyncio.run(Server().generate("sync-request")).extra_fields is not None


@pytest.mark.parametrize("pre_remote_patch", [False, True])
def test_vllm_idle_event_waits_for_all_replica_requests(
    monkeypatch, pre_remote_patch
) -> None:
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}

    class _BaseServer:
        async def generate(self, request_id):
            await gates[request_id].wait()
            return SimpleNamespace(extra_fields={})

    class _Server(_SpecoVLLMHttpServerMixin, _BaseServer):
        replica_rank = 0

    events = []
    monkeypatch.setattr(
        vllm_runtime,
        "_load_env_drafter_config",
        lambda: _drafter(
            training={
                "scheduler": {
                    "execution": {"strategy": "rollout_idle_worker"},
                    "idle_worker": {"enabled": True},
                }
            }
        ),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_emit_rollout_idle_worker_event",
        lambda **kwargs: events.append(kwargs["event_type"]) or True,
    )
    if pre_remote_patch:
        _BaseServer.launch_server = _SpecoVLLMHttpServerMixin.launch_server
        _BaseServer.run_server = _SpecoVLLMHttpServerMixin.run_server
        assert vllm_runtime._patch_upstream_vllm_http_server_methods(_BaseServer)
        server = _BaseServer()
    else:
        server = _Server()

    async def scenario():
        first = asyncio.create_task(server.generate("a"))
        second = asyncio.create_task(server.generate("b"))
        await asyncio.sleep(0)
        assert events == ["GENERATION_STARTED"]
        gates["a"].set()
        await first
        assert events == ["GENERATION_STARTED"]
        gates["b"].set()
        await second

    asyncio.run(scenario())
    assert events == ["GENERATION_STARTED", "WORKER_IDLE"]


def test_vllm_failed_request_does_not_claim_memory_release(monkeypatch) -> None:
    class _BaseServer:
        async def generate(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("generation failed")

    class _Server(_SpecoVLLMHttpServerMixin, _BaseServer):
        replica_rank = 0

    events = []
    monkeypatch.setattr(
        vllm_runtime,
        "_load_env_drafter_config",
        lambda: _drafter(
            training={
                "scheduler": {
                    "execution": {"strategy": "rollout_idle_worker"},
                    "idle_worker": {"enabled": True},
                }
            }
        ),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_emit_rollout_idle_worker_event",
        lambda **kwargs: events.append(kwargs) or True,
    )

    with pytest.raises(RuntimeError, match="generation failed"):
        asyncio.run(_Server().generate("request-0"))

    assert events[-1]["event_type"] == "WORKER_IDLE"
    assert events[-1]["memory_released"] is False
    assert events[-1]["release_source"] == "runtime_request_failed"


def test_vllm_runtime_idle_event_does_not_predict_deadline(monkeypatch) -> None:
    payloads = []
    monkeypatch.setattr(
        vllm_runtime,
        "emit_rollout_idle_event",
        lambda _bus, payload: payloads.append(payload) or True,
    )

    emitted = vllm_runtime._emit_rollout_idle_worker_event(
        drafter_cfg=_drafter(
            training={
                "scheduler": {
                    "execution": {"strategy": "rollout_idle_worker"},
                    "idle_worker": {
                        "event_bus_name": "bubble-bus",
                        "initial_batch_estimate_sec": 9.0,
                    },
                }
            }
        ),
        replica_rank=0,
        event_type="WORKER_IDLE",
        memory_released=True,
        release_source="runtime_request_complete",
    )

    assert emitted is True
    assert payloads[-1]["must_be_ready_at"] is None


def test_vllm_fresh_training_does_not_load_checkpoint_output_root() -> None:
    config = build_vllm_speculative_config_from_drafter(
        _drafter(checkpoint_path="/checkpoints/run/drafter")
    )

    assert config["model"] == "/models/drafter"


def test_vllm_checkpoint_path_remains_a_fallback_without_model_path() -> None:
    config = build_vllm_speculative_config_from_drafter(
        _drafter(model_path=None, checkpoint_path="/checkpoints/draft_step_10")
    )

    assert config["model"] == "/checkpoints/draft_step_10"


def test_vllm_worker_extension_constructs_without_wake_up_fallback() -> None:
    extension = SpecoVLLMColocateWorkerExtension()

    assert isinstance(extension, SpecoVLLMColocateWorkerExtension)


def test_vllm_worker_extension_installs_dspark_loader_before_construction(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        vllm_runtime,
        "patch_vllm_dspark_draft_load_config",
        lambda: calls.append("draft_load") or True,
    )

    SpecoVLLMColocateWorkerExtension()

    assert calls == ["draft_load"]


def test_vllm_initial_drafter_initialization_is_serialized() -> None:
    class Server(_SpecoVLLMHttpServerMixin):
        def __init__(self) -> None:
            self.calls: list[str] = []
            self._speco_initial_draft_weights_required = True
            self._speco_initial_draft_weights_ready = False
            self._speco_initial_draft_weights_lock = None

        async def collective_rpc(self, method: str) -> None:
            self.calls.append(method)

    server = Server()

    async def ensure_twice() -> None:
        await asyncio.gather(
            server._speco_ensure_initial_draft_weights(),
            server._speco_ensure_initial_draft_weights(),
        )

    asyncio.run(ensure_twice())

    assert server.calls == ["speco_ensure_draft_initialized"]
    assert server._speco_initial_draft_weights_ready is True


@pytest.mark.parametrize("keyword_request_id", [False, True])
def test_vllm_generate_initializes_once_and_preserves_request_stats(
    keyword_request_id,
) -> None:
    events = []

    class UpstreamServer:
        async def generate(self, *args, **kwargs):
            assert self._speco_initial_draft_weights_ready
            request_id = _vllm_generate_request_id(args, kwargs)
            events.append(request_id)
            _stage_vllm_request_stats_for_rollout_output(
                request_id,
                {
                    request_id: {
                        "verify_rounds": 4,
                        "draft_tokens": 28,
                        "accepted_tokens": 12,
                    }
                },
                [request_id],
            )
            return SimpleNamespace(extra_fields={})

    class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
        async def collective_rpc(self, method):
            events.append(method)

    server = Server()
    server._speco_initial_draft_weights_required = True
    server._speco_initial_draft_weights_ready = False
    server._speco_initial_draft_weights_lock = None

    async def generate_twice():
        for request_id in ("merge-request-1", "merge-request-2"):
            if keyword_request_id:
                output = await server.generate(request_id=request_id)
            else:
                output = await server.generate([], {}, request_id)
            assert output.extra_fields["_speco_vllm_request_id"] == request_id
            assert output.extra_fields["_verl_request_mean_accept_len"] == 4.0
            assert _pop_vllm_request_stats_for_rollout_output(request_id) == ({}, [])

    asyncio.run(generate_twice())
    assert events == [
        "speco_ensure_draft_initialized",
        "merge-request-1",
        "merge-request-2",
    ]


@pytest.mark.parametrize("pre_remote_patch", [False, True])
def test_probe_rpc_bypasses_closed_admission_but_request_id_cannot(pre_remote_patch):
    events = []

    class UpstreamServer:
        async def launch_server(self, *args, **kwargs):
            pass

        async def run_server(self, *args, **kwargs):
            pass

        async def generate(self, *args, **kwargs):
            events.append(kwargs["request_id"])
            return SimpleNamespace(extra_fields={})

    if pre_remote_patch:
        assert vllm_runtime._patch_upstream_vllm_http_server_methods(UpstreamServer)
        server = UpstreamServer()
    else:

        class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
            pass

        server = Server()

    async def scenario():
        await server.speco_close_rollout_admission()
        production = asyncio.create_task(
            server.generate(request_id="speco-freeze-probe-spoofed")
        )
        await asyncio.sleep(0)
        assert events == []
        await asyncio.wait_for(server.speco_wait_rollout_idle(), 1)
        output = await asyncio.wait_for(
            server.speco_generate_probe(request_id="paired-arm"), 1
        )
        assert output.extra_fields["_speco_vllm_request_id"] == "paired-arm"
        assert events == ["paired-arm"]
        assert not production.done()
        await server.speco_resume_rollout_admission()
        await asyncio.wait_for(production, 1)
        assert events == ["paired-arm", "speco-freeze-probe-spoofed"]

    asyncio.run(scenario())


@pytest.mark.parametrize("pre_remote_patch", [False, True])
@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("probe", [False, True])
def test_vllm_sampling_removes_agent_metadata_preserves_serving_step(
    pre_remote_patch, positional, probe
):
    params = {
        "temperature": 0.7,
        "max_tokens": 64,
        "_verl_global_steps": 2,
        "_verl_skip_drafter_collection": True,
    }

    class Upstream:
        async def launch_server(self):
            pass

        async def run_server(self, args):
            pass

        async def generate(self, prompt_ids, sampling_params, request_id):
            assert prompt_ids == [1, 2]
            assert sampling_params == {"temperature": 0.7, "max_tokens": 64}
            assert request_id == "metadata-request"
            # Native async serving revision, not prompt submission version.
            return SimpleNamespace(extra_fields={"global_steps": 5})

    if pre_remote_patch:
        assert vllm_runtime._patch_upstream_vllm_http_server_methods(Upstream)
        server = Upstream()
    else:

        class Server(_SpecoVLLMHttpServerMixin, Upstream):
            pass

        server = Server()
    method = server.speco_generate_probe if probe else server.generate
    if positional:
        output = asyncio.run(method([1, 2], params, "metadata-request"))
    else:
        output = asyncio.run(
            method(
                prompt_ids=[1, 2], sampling_params=params, request_id="metadata-request"
            )
        )
    assert output.extra_fields["global_steps"] == 5
    assert params["_verl_global_steps"] == 2
    assert params["_verl_skip_drafter_collection"] is True


@pytest.mark.parametrize(
    "failure_mode",
    ["upstream_error", "metadata_error", "no_extra_fields", "invalid_extra_fields"],
)
def test_vllm_generate_cleans_only_current_request_stats(failure_mode) -> None:
    request_id = f"cleanup-{failure_mode}"
    other_request_id = f"other-{failure_mode}"
    summaries = {
        request_id: {"verify_rounds": 4, "draft_tokens": 28, "accepted_tokens": 12}
    }
    other_summaries = {other_request_id: {"verify_rounds": 2, "accepted_tokens": 6}}
    output = SimpleNamespace(
        extra_fields=[] if failure_mode == "invalid_extra_fields" else {}
    )
    if failure_mode == "no_extra_fields":
        output = SimpleNamespace()

    class UpstreamServer:
        async def generate(self, *args, **kwargs):
            _stage_vllm_request_stats_for_rollout_output(
                request_id, summaries, [request_id]
            )
            if failure_mode == "upstream_error":
                raise RuntimeError("upstream generation failed")
            return output

    class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
        def _speco_add_vllm_spec_decode_extra_fields(self, extra_fields, *, request_id):
            if failure_mode == "metadata_error":
                raise RuntimeError("metadata conversion failed")

    _stage_vllm_request_stats_for_rollout_output(
        other_request_id, other_summaries, [other_request_id]
    )
    try:
        if failure_mode in ("upstream_error", "metadata_error"):
            expected_error = (
                "upstream generation failed"
                if failure_mode == "upstream_error"
                else "metadata conversion failed"
            )
            with pytest.raises(RuntimeError, match=expected_error):
                asyncio.run(Server().generate(request_id=request_id))
        else:
            assert asyncio.run(Server().generate(request_id=request_id)) is output
        assert _pop_vllm_request_stats_for_rollout_output(request_id) == ({}, [])
        assert _pop_vllm_request_stats_for_rollout_output(other_request_id) == (
            other_summaries,
            [other_request_id],
        )
    finally:
        _pop_vllm_request_stats_for_rollout_output(request_id)
        _pop_vllm_request_stats_for_rollout_output(other_request_id)


async def _wait_for_generate_staging(staged, tasks):
    ready = asyncio.gather(*(event.wait() for event in staged.values()))
    try:
        done, _ = await asyncio.wait(
            [ready, *tasks], timeout=5, return_when=asyncio.FIRST_COMPLETED
        )
        for task in tasks:
            if task in done:
                task.result()  # Surface generation errors before waiting forever.
        assert ready in done, "Generation did not stage request statistics in time"
        await ready
    finally:
        ready.cancel()
        await asyncio.gather(ready, return_exceptions=True)


def test_generate_staging_wait_surfaces_failure_before_event():
    async def run():
        async def fail():
            raise RuntimeError("generation failed before staging")

        task = asyncio.create_task(fail())
        with pytest.raises(RuntimeError, match="before staging"):
            await asyncio.wait_for(
                _wait_for_generate_staging({"request": asyncio.Event()}, [task]),
                timeout=1,
            )

    asyncio.run(run())


@pytest.mark.parametrize("enabled", [False, True])
def test_generation_diagnostics_preserve_sync_calls_and_output(monkeypatch, enabled):
    from verl_speco.integration import generation_diagnostics as diagnostics

    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", str(enabled).lower())
    records = []
    monkeypatch.setattr(
        diagnostics,
        "emit_summary",
        lambda kind, **fields: records.append((kind, fields)),
    )
    output = SimpleNamespace(extra_fields={}, token_ids=[1, 2, 3])
    calls = []

    class UpstreamServer:
        async def generate(self, *args, **kwargs):
            calls.append((args, kwargs))
            return output

    class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
        pass

    server = Server()
    result = asyncio.run(server.generate([1], {"_verl_global_steps": 2}, "request"))
    assert result is output and len(calls) == 1
    assert calls[0] == (([1], {}, "request"), {})
    if enabled:
        assert [kind for kind, _ in records] == ["runtime_identity", "replica_episode"]
        summary = records[1][1]
        assert summary["requests"] == 1 and summary["failed"] == 0
        assert summary["source_step_min"] == 2
        assert summary["slowest"]["response_tokens"] == 3
        assert summary["lease_acquire_sum_s"] == 0
        assert "generate_s" in summary["slowest"]
    else:
        assert not records and not hasattr(server, "_speco_generation_request_summary")


def test_generation_diagnostics_separate_lease_from_raw_generate(monkeypatch):
    from verl_speco.integration import generation_diagnostics as diagnostics

    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", "true")
    clock = [0.0]
    monkeypatch.setattr(vllm_runtime.time, "perf_counter", lambda: clock[0])
    records, calls = [], []
    monkeypatch.setattr(
        diagnostics,
        "emit_summary",
        lambda kind, **fields: (
            records.append(fields) if kind == "replica_episode" else None
        ),
    )
    config = _drafter(
        training={
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {"event_bus_name": "test-bus"},
            }
        }
    )
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: config)

    async def acquire(*args, **kwargs):
        calls.append("acquire")
        clock[0] += 3.0
        return True, 3.0

    async def release(*args, **kwargs):
        calls.append("release")
        clock[0] += 2.0
        return True

    monkeypatch.setattr(vllm_runtime, "acquire_rollout_resource_lease", acquire)
    monkeypatch.setattr(vllm_runtime, "release_rollout_resource_lease", release)

    class UpstreamServer:
        async def generate(self, *args, **kwargs):
            calls.append("generate")
            clock[0] += 7.0
            return SimpleNamespace(extra_fields={}, token_ids=[1, 2])

    class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
        replica_rank = 1

        async def _speco_ensure_initial_draft_weights(self):
            clock[0] += 1.0

    asyncio.run(Server().generate([1], {"_verl_global_steps": 3}, "id"))
    assert calls == ["acquire", "generate", "release"]
    assert len(records) == 1
    trace = records[0]["slowest"]
    assert trace["initialize_s"] == 2.0
    assert trace["lease_acquire_s"] == 3.0
    assert trace["lease_acquire_called"] and trace["lease_acquired"]
    assert records[0]["lease_acquire_calls"] == 1
    assert trace["generate_s"] == 7.0
    assert trace["release_s"] == 2.0
    assert trace["total_s"] == 14.0 and trace["wrapper_s"] == 0.0


@pytest.mark.parametrize("diagnostic_enabled", [False, True])
def test_vllm_generate_cancellation_preserves_concurrent_request_stats(
    monkeypatch, diagnostic_enabled
) -> None:
    from verl_speco.integration import generation_diagnostics as diagnostics

    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", str(diagnostic_enabled).lower())
    records = []
    monkeypatch.setattr(
        diagnostics,
        "emit_summary",
        lambda kind, **fields: (
            records.append(fields) if kind == "replica_episode" else None
        ),
    )

    async def run_requests():
        staged = {
            request_id: asyncio.Event()
            for request_id in ("cancelled-request", "active-request")
        }
        release = asyncio.Event()

        class UpstreamServer:
            async def generate(self, *args, **kwargs):
                request_id = _vllm_generate_request_id(args, kwargs)
                _stage_vllm_request_stats_for_rollout_output(
                    request_id,
                    {
                        request_id: {
                            "verify_rounds": 4,
                            "draft_tokens": 28,
                            "accepted_tokens": 12,
                        }
                    },
                    [request_id],
                )
                staged[request_id].set()
                await release.wait()
                return SimpleNamespace(extra_fields={})

        class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
            pass

        server = Server()
        cancelled_task = asyncio.create_task(
            server.generate(request_id="cancelled-request")
        )
        active_task = asyncio.create_task(server.generate(request_id="active-request"))
        try:
            await _wait_for_generate_staging(staged, [cancelled_task, active_task])
            cancelled_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled_task
            assert _pop_vllm_request_stats_for_rollout_output("cancelled-request") == (
                {},
                [],
            )
            release.set()
            output = await active_task
            assert output.extra_fields["_speco_vllm_request_id"] == "active-request"
            assert output.extra_fields["_verl_request_mean_accept_len"] == 4.0
            assert _pop_vllm_request_stats_for_rollout_output("active-request") == (
                {},
                [],
            )
        finally:
            release.set()
            cancelled_task.cancel()
            active_task.cancel()
            await asyncio.gather(cancelled_task, active_task, return_exceptions=True)
            _pop_vllm_request_stats_for_rollout_output("cancelled-request")
            _pop_vllm_request_stats_for_rollout_output("active-request")

    asyncio.run(run_requests())
    if diagnostic_enabled:
        assert len(records) == 1
        assert records[0]["requests"] == 2 and records[0]["failed"] == 1
    else:
        assert not records


@pytest.mark.parametrize("stats_transport", ["staged", "output"])
@pytest.mark.parametrize("unscored_first", [False, True])
def test_vllm_generate_preserves_unscored_request_ids_and_transport_keys(
    stats_transport, unscored_first
) -> None:
    class UpstreamServer:
        async def generate(self, *args, **kwargs):
            request_id = _vllm_generate_request_id(args, kwargs)
            output = SimpleNamespace(extra_fields={})
            if request_id == "scored-request":
                summaries = {
                    request_id: {
                        "verify_rounds": 4,
                        "draft_tokens": 28,
                        "accepted_tokens": 12,
                    }
                }
                if stats_transport == "staged":
                    _stage_vllm_request_stats_for_rollout_output(
                        request_id, summaries, [request_id]
                    )
                else:
                    output.request_id = request_id
                    _set_vllm_request_stats_on_output(output, summaries, [request_id])
            return output

    class Server(_SpecoVLLMHttpServerMixin, UpstreamServer):
        pass

    async def generate_pair():
        request_ids = ["scored-request", "unscored-request"]
        if unscored_first:
            request_ids.reverse()
        server = Server()
        return {
            request_id: await server.generate([], {}, request_id)
            for request_id in request_ids
        }

    outputs = asyncio.run(generate_pair())
    scored = outputs["scored-request"].extra_fields
    unscored = outputs["unscored-request"].extra_fields
    assert scored.keys() == unscored.keys()
    assert scored["_speco_acceptance_engine_fallback"] is False
    assert unscored["_speco_acceptance_engine_fallback"] is False
    assert scored["_speco_vllm_request_id"] == "scored-request"
    assert scored["_verl_request_mean_accept_len"] == 4.0
    assert unscored["_speco_vllm_request_id"] == "unscored-request"
    assert unscored["_verl_request_mean_accept_len"] is None
    assert unscored["_speco_vllm_request_verify_rounds"] is None


def test_vllm_worker_initializes_dflash_drafter_once(monkeypatch) -> None:
    extension = SpecoVLLMColocateWorkerExtension()
    reload_calls: list[bool] = []

    def reload_from_checkpoint() -> int:
        reload_calls.append(True)
        extension._speco_draft_weight_source = "checkpoint"
        return 23

    monkeypatch.setattr(extension, "_speco_is_dflash_draft", lambda: True)
    monkeypatch.setattr(
        extension,
        "_speco_reload_draft_from_checkpoint",
        reload_from_checkpoint,
    )

    assert extension.speco_ensure_draft_initialized() == {
        "initialized": True,
        "source": "checkpoint",
        "loaded_params": 23,
    }
    assert extension.speco_ensure_draft_initialized() == {
        "initialized": True,
        "source": "checkpoint",
        "loaded_params": 0,
    }
    assert reload_calls == [True]


def _revision_runtime_extension():
    torch = pytest.importorskip("torch")
    draft = torch.nn.Module()
    draft.model = torch.nn.Module()
    draft.model.online = torch.nn.Parameter(torch.tensor([3.0]))
    proposer = SimpleNamespace(
        model=draft,
        speculative_config=SimpleNamespace(method="dspark"),
    )
    extension = SpecoVLLMColocateWorkerExtension()
    extension.model_runner = SimpleNamespace(speculator=proposer)
    return extension, draft, torch


def test_vllm_npu_memory_snapshot_reports_allocator_and_device_values() -> None:
    extension = SpecoVLLMColocateWorkerExtension()
    fake_torch = SimpleNamespace(
        npu=SimpleNamespace(
            memory_allocated=lambda: 2 << 20,
            memory_reserved=lambda: 3 << 20,
            mem_get_info=lambda: (4 << 20, 64 << 20),
        )
    )

    snapshot = extension._speco_npu_memory_snapshot(fake_torch)

    assert snapshot == {
        "allocated": 2 << 20,
        "reserved": 3 << 20,
        "free": 4 << 20,
        "total": 64 << 20,
    }
    assert extension._speco_format_npu_memory_snapshot(snapshot) == (
        "allocated=2.0,reserved=3.0,free=4.0,total=64.0"
    )


def test_vllm_npu_memory_snapshot_tolerates_missing_apis() -> None:
    extension = SpecoVLLMColocateWorkerExtension()

    assert extension._speco_npu_memory_snapshot(SimpleNamespace()) == {}
    assert extension._speco_format_npu_memory_snapshot({}) == "unavailable"


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (None, ["wake", "refresh", "restore"]),
        (["kv_cache"], ["wake", "refresh"]),
        (["weights"], ["wake", "restore"]),
    ],
)
def test_vllm_wake_refreshes_block_tables_only_for_kv_cache(tags, expected):
    events = []

    class Worker(SpecoVLLMColocateWorkerExtension):
        def wake_up(self, tags=None):
            events.append("wake")
            return "ready"

        def _speco_restore_draft_for_wake(self, tags=None):
            events.append("restore")
            return None, 0

    worker = Worker()
    worker.model_runner = SimpleNamespace(
        block_tables=SimpleNamespace(
            init_block_table_layout_tensors=lambda: events.append("refresh")
        )
    )

    assert worker.wake_up(tags=tags) == "ready"
    assert events == expected


def test_vllm_wake_rejects_incompatible_block_table_api():
    class Worker(SpecoVLLMColocateWorkerExtension):
        def wake_up(self, tags=None):
            return "ready"

    worker = Worker()
    worker.model_runner = SimpleNamespace(
        block_tables=SimpleNamespace(init_block_table_layout_tensors=lambda device: None)
    )
    with pytest.raises(RuntimeError, match="Incompatible vLLM KV-cache wake hook"):
        worker.wake_up(tags=["kv_cache"])


def test_vllm_level1_wake_keeps_online_draft_revision(monkeypatch) -> None:
    extension, _, _ = _revision_runtime_extension()
    extension._speco_draft_runtime_revision = 3
    reload_calls = []
    monkeypatch.setattr(
        extension,
        "_speco_reload_draft_from_checkpoint",
        lambda: reload_calls.append(True) or 1,
    )

    assert extension._speco_prepare_draft_for_sleep(1) == 0
    assert extension._speco_restore_draft_for_wake(["weights"]) == (None, 0)
    assert extension._speco_draft_runtime_revision == 3
    assert reload_calls == []


def test_vllm_level2_wake_restores_matching_online_revision() -> None:
    extension, draft, torch = _revision_runtime_extension()
    extension._speco_draft_runtime_revision = 4
    expected = {
        name: tensor.detach().clone()
        for name, tensor in (
            list(draft.named_parameters()) + list(draft.named_buffers())
        )
    }

    assert extension._speco_prepare_draft_for_sleep(2) == len(expected)
    with torch.no_grad():
        for tensor in draft.parameters():
            tensor.zero_()

    assert extension._speco_restore_draft_for_wake(["weights"]) == (
        "snapshot",
        len(expected),
    )
    assert extension._speco_draft_runtime_revision == 4
    for name, tensor in draft.named_parameters():
        torch.testing.assert_close(tensor, expected[name])


def test_vllm_level2_missing_online_snapshot_refuses_checkpoint_rollback(
    monkeypatch,
) -> None:
    extension, _, _ = _revision_runtime_extension()
    extension._speco_draft_runtime_revision = 2
    extension._speco_draft_level2_restore_pending = True
    extension._speco_draft_level2_snapshot = None
    monkeypatch.setattr(extension, "_speco_reload_draft_from_checkpoint", lambda: 64)

    with pytest.raises(RuntimeError, match="Refusing to roll back"):
        extension._speco_restore_draft_for_wake(["weights"])


def test_vllm_weight_sync_extension_has_stable_runtime_path() -> None:
    assert SPECO_VLLM_WEIGHT_SYNC_WORKER_EXTENSION_CLS.endswith(
        ".SpecoVLLMWeightSyncCompatExtension"
    )
    source = getsource(SpecoVLLMWeightSyncCompatExtension.update_weights_from_ipc)
    assert source.index(
        "patch_verl_bucketed_weight_transfer_rebuild_ipc()"
    ) < source.index("super().update_weights_from_ipc(")
    assert source.index(
        "patch_verl_bucketed_weight_transfer_shm_reuse()"
    ) < source.index("super().update_weights_from_ipc(")
    assert source.index(
        "patch_verl_bucketed_weight_transfer_npu_staging()"
    ) < source.index("super().update_weights_from_ipc(")
    tree = ast.parse(dedent(source))
    assert any(
        isinstance(item.context_expr, ast.Call)
        and isinstance(item.context_expr.func, ast.Name)
        and item.context_expr.func.id == "_speco_npu_target_staging"
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        for item in node.items
    )


def test_vllm_npu_staging_is_guarded_and_preserves_upstream_fallback() -> None:
    guard_source = getsource(_speco_npu_target_staging_decision)
    context_source = getsource(_speco_npu_target_staging)
    patch_source = getsource(patch_verl_bucketed_weight_transfer_npu_staging)

    assert "not use_shm" in guard_source
    assert "peft_config is not None" in guard_source
    assert "not _speco_is_npu_vllm_worker(worker)" in guard_source
    assert 'getattr(vllm_config, "quant_config", None)' in guard_source
    assert "quant_config is not None" in guard_source
    assert "return original_receive(self, on_bucket_received)" in patch_source
    assert "_invoke_bucket_received_callback(" in patch_source
    assert "SPECO_VLLM_NPU_STAGING_COPY_CHUNK_BYTES" in patch_source
    assert "staging_buffer[start:end].copy_(" in patch_source
    assert "self.buffer[start:end], non_blocking=False" in patch_source
    assert "get_torch_device().synchronize()" in patch_source
    assert "NPU staging decision" in context_source
    assert "flush=True" in context_source
    assert "return enabled" in getsource(_speco_can_use_npu_target_staging)


def test_bucket_callback_adapter_supports_verl080_and_verl090_signatures() -> None:
    calls = []

    def callback_v080(weights):
        calls.append(("0.8", weights))

    def callback_v090(weights, is_last):
        calls.append(("0.9", weights, is_last))

    weights = [("weight", object())]
    _invoke_bucket_received_callback(callback_v080, weights, False)
    _invoke_bucket_received_callback(callback_v090, weights, True)

    assert calls == [("0.8", weights), ("0.9", weights, True)]


def test_vllm_weight_shm_name_is_stable_and_channel_scoped() -> None:
    handle = "ipc:///tmp/rl-colocate-zmq-job-replica-0-rank-0.sock"

    assert _speco_persistent_weight_shm_name(
        handle, 2048 << 20
    ) == _speco_persistent_weight_shm_name(handle, 2048 << 20)
    assert _speco_persistent_weight_shm_name(
        handle, 2048 << 20
    ) != _speco_persistent_weight_shm_name(handle, 512 << 20)
    assert _speco_persistent_weight_shm_name(
        handle, 2048 << 20
    ) != _speco_persistent_weight_shm_name(
        handle.replace("rank-0", "rank-1"), 2048 << 20
    )


def test_vllm_weight_shm_patch_reuses_mapping_and_preserves_ipc_path() -> None:
    created = []

    class FakeShm:
        def __init__(self, size: int):
            self.size = size
            self.buf = bytearray(size)
            self.close_count = 0
            self.unlink_count = 0

        def close(self):
            self.close_count += 1

        def unlink(self):
            self.unlink_count += 1

    class FakeTorch:
        uint8 = "uint8"

        @staticmethod
        def frombuffer(buffer, dtype):
            assert dtype == FakeTorch.uint8
            return buffer

    class FakeSocket:
        def __init__(self, incoming=None):
            self.metadata = []
            self.incoming = incoming

        def send_pyobj(self, value):
            self.metadata.append(value)

        def recv(self):
            return b""

        def recv_pyobj(self):
            return self.incoming

        def send(self, value):
            self.metadata.append(value)

    class FakeSender:
        def __init__(self, *, use_shm: bool):
            self.use_shm = use_shm
            self.zmq_handle = "ipc:///tmp/rl-colocate-zmq-job-replica-0-rank-0.sock"
            self.bucket_size = 64
            self.socket = FakeSocket()
            self.buffer = None
            self.shm = None
            self.upstream_init_called = False
            self.upstream_cleanup_called = False

        def _init_buffer(self):
            self.upstream_init_called = True

        def _cleanup(self):
            self.upstream_cleanup_called = True
            self.buffer = None
            self.shm = None

    class FakeReceiver:
        def __init__(self, *, use_shm: bool, metadata):
            self.use_shm = use_shm
            self.socket = FakeSocket(metadata)
            self.buffer = None
            self.shm = None
            self.upstream_init_called = False
            self.upstream_cleanup_called = False

        def _init_buffer(self):
            self.upstream_init_called = True

        def _cleanup(self):
            self.upstream_cleanup_called = True
            self.buffer = None
            self.shm = None

    def create_shared_memory(size, name):
        shm = FakeShm(size)
        created.append((name, shm))
        return shm

    module = SimpleNamespace(
        BucketedWeightSender=FakeSender,
        BucketedWeightReceiver=FakeReceiver,
        create_shared_memory=create_shared_memory,
        rebuild_shared_memory=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("unexpected attach")
        ),
        torch=FakeTorch,
    )

    assert patch_verl_bucketed_weight_transfer_shm_reuse(module) is True
    assert patch_verl_bucketed_weight_transfer_shm_reuse(module) is False
    first = FakeSender(use_shm=True)
    first._init_buffer()
    first_buffer = first.buffer
    first._cleanup()
    second = FakeSender(use_shm=True)
    second._init_buffer()

    assert len(created) == 1
    assert second.buffer is first_buffer
    assert created[0][1].close_count == 0
    assert created[0][1].unlink_count == 0
    assert first.upstream_cleanup_called is True

    receiver = FakeReceiver(use_shm=True, metadata=second.socket.metadata[0])
    receiver._init_buffer()
    assert receiver.buffer is first_buffer
    receiver._cleanup()
    assert receiver.upstream_cleanup_called is True

    ipc_sender = FakeSender(use_shm=False)
    ipc_sender._init_buffer()
    assert ipc_sender.upstream_init_called is True

    second._cleanup()
    module._speco_cleanup_persistent_weight_shm()
    assert created[0][1].close_count == 1
    assert created[0][1].unlink_count == 1


def test_vllm_draft_logits_diagnostic_handles_missing_and_non_tensor_values() -> None:
    assert _describe_vllm_draft_logits(None, missing=True) == "missing"
    assert _describe_vllm_draft_logits(None) == "None(greedy)"
    assert _describe_vllm_draft_logits("MISSING") == "str"


def test_vllm_speculative_config_maps_dflash_contract() -> None:
    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DFLASH",
            rollout={"spec_steps": 3, "spec_verify_tokens": 16},
        )
    )

    assert config == {
        "draft_sample_method": "greedy",
        "method": "dflash",
        "model": "/models/drafter",
        "num_speculative_tokens": 16,
    }


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize(
    "algorithm,block_size,verify_tokens,valid",
    [
        ("DFLASH", 16, 16, False),
        ("DFLASH", 16, 15, True),
        ("DSPARK", 7, 6, False),
        ("DSPARK", 7, 7, True),
    ],
)
def test_opd_capacity_is_checked_before_rollout_start(
    monkeypatch, algorithm, block_size, verify_tokens, valid, device
):
    bridge_calls = []
    monkeypatch.setattr(
        vllm_runtime,
        "install_upstream_vllm_runtime_bridge",
        lambda: bridge_calls.append(True) or True,
    )
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    drafter = _drafter(
        speculative_algorithm=algorithm,
        rollout={"spec_verify_tokens": verify_tokens},
        training={
            "drafter_opd": {"enable": True, "capture_verify_trace": True},
            f"{algorithm.lower()}_block_size": block_size,
        },
    )
    config = {"trainer": {"device": device}, "actor_rollout_ref": {"rollout": {"name": "vllm", "drafter": drafter}}}
    if valid:
        result = configure_vllm_runtime_from_config(config)
        assert result["num_speculative_tokens"] == verify_tokens
        assert bridge_calls == [True]
    else:
        with pytest.raises(ValueError, match="Draft-OPD.*spec_verify_tokens"):
            configure_vllm_runtime_from_config(config)
        assert bridge_calls == []


def test_vllm_speculative_config_maps_dspark_to_native_gpu_contract(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint",
        lambda: False,
    )

    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        """
        {
          "architectures": ["Qwen3DSparkModel"],
          "markov_head_type": "vanilla",
          "target_layer_ids": [1, 9, 17, 25, 33]
        }
        """,
        encoding="utf-8",
    )

    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(model_path),
            rollout={"spec_steps": 3, "spec_verify_tokens": 16},
        )
    )

    assert config == {
        "draft_sample_method": "greedy",
        "draft_load_config": {"load_format": "auto"},
        "method": "dspark",
        "model": str(model_path),
        "num_speculative_tokens": 16,
    }


def test_vllm_speculative_config_maps_dspark_to_dflash_on_npu_contract(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        """
        {
          "architectures": ["Qwen3DSparkModel"],
          "markov_head_type": "vanilla",
          "target_layer_ids": [1, 9, 17, 25, 33]
        }
        """,
        encoding="utf-8",
    )

    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(model_path),
            rollout={"spec_steps": 3, "spec_verify_tokens": 16},
        )
    )

    assert config == {
        "draft_sample_method": "greedy",
        "method": "dflash",
        "model": str(model_path),
        "num_speculative_tokens": 16,
    }


def test_vllm_speculative_config_keeps_native_dspark_on_npu_mrv2(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )

    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(model_path),
            rollout={"spec_steps": 1, "spec_verify_tokens": 5},
        )
    )

    assert config == {
        "draft_sample_method": "greedy",
        "draft_load_config": {"load_format": "auto"},
        "method": "dspark",
        "model": str(model_path),
        "num_speculative_tokens": 5,
    }


@pytest.mark.parametrize(
    ("hf_config", "expected"),
    [
        ({"enable_confidence_head": True}, True),
        ({"enable_confidence_head": False}, False),
        ({"confidence_head_alpha": 1.0}, True),
        ({"confidence_head_alpha": 0.0}, False),
        ({}, False),
        (None, False),
    ],
)
def test_dspark_confidence_head_enabled_from_checkpoint_config(
    hf_config, expected
) -> None:
    assert _dspark_confidence_head_enabled(hf_config) is expected


def test_vllm_dynamic_dspark_uses_native_method_on_npu_contract(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        """
        {
          "architectures": ["Qwen3DSparkModel"],
          "markov_head_type": "vanilla",
          "enable_confidence_head": true,
          "target_layer_ids": [1, 9, 17, 25, 33]
        }
        """,
        encoding="utf-8",
    )
    rollout_cfg = {
        "engine_kwargs": {
            "vllm": {
                "additional_config": {
                    "dynamic_spec_config": {
                        "method": "dspark",
                        "method_params": {
                            "initial_verify_budget_per_req": 5,
                            "budget_update_interval": 50,
                            "budget_threshold": 0.7,
                        },
                    }
                }
            }
        }
    }

    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(model_path),
            rollout={"spec_steps": 1, "spec_verify_tokens": 7},
        ),
        rollout_cfg=rollout_cfg,
    )

    assert config["method"] == "dspark"
    assert config["num_speculative_tokens"] == 7


def test_vllm_dynamic_dspark_rejects_checkpoint_without_confidence_head(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla", '
        '"target_layer_ids": [1, 9, 17, 25, 33]}',
        encoding="utf-8",
    )
    rollout_cfg = {
        "engine_kwargs": {
            "vllm": {"additional_config": {"dynamic_spec_config": {"method": "dspark"}}}
        }
    }

    with pytest.raises(ValueError, match="confidence head"):
        build_vllm_speculative_config_from_drafter(
            _drafter(
                speculative_algorithm="DSPARK",
                model_path=str(model_path),
                rollout={"spec_steps": 1, "spec_verify_tokens": 7},
            ),
            rollout_cfg=rollout_cfg,
        )


def test_vllm_dynamic_dspark_rejects_static_dflash_override(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla", '
        '"enable_confidence_head": true}',
        encoding="utf-8",
    )
    rollout_cfg = {
        "engine_kwargs": {
            "vllm": {"additional_config": {"dynamic_spec_config": {"method": "dspark"}}}
        }
    }

    with pytest.raises(ValueError, match="requires speculative_config.method=dspark"):
        build_vllm_speculative_config_from_drafter(
            _drafter(
                speculative_algorithm="DSPARK",
                model_path=str(model_path),
                rollout={"spec_steps": 1, "spec_verify_tokens": 7},
                vllm={"speculative_config_overrides": {"method": "dflash"}},
            ),
            rollout_cfg=rollout_cfg,
        )


def test_vllm_mrv2_dspark_rejects_legacy_k_plus_one_alignment(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        """
        {
          "architectures": ["Qwen3DSparkModel"],
          "model_type": "qwen3",
          "markov_head_type": "vanilla",
          "sample_from_anchor": false,
          "block_size": 7
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sample_from_anchor=true"):
        build_vllm_speculative_config_from_drafter(
            _drafter(
                speculative_algorithm="DSPARK",
                model_path=str(model_path),
                rollout={"spec_steps": 1, "spec_verify_tokens": 5},
            )
        )


def test_vllm_mrv2_dspark_rejects_k_beyond_training_block(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        """
        {
          "architectures": ["Qwen3DSparkModel"],
          "model_type": "qwen3",
          "markov_head_type": "vanilla",
          "block_size": 7
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exceeds the positions"):
        build_vllm_speculative_config_from_drafter(
            _drafter(
                speculative_algorithm="DSPARK",
                model_path=str(model_path),
                rollout={"spec_steps": 1, "spec_verify_tokens": 8},
            )
        )


@pytest.mark.parametrize(
    ("override", "field_name"),
    [
        ({"method": "dflash"}, "method"),
        ({"model": "/models/other-drafter"}, "model"),
        ({"num_speculative_tokens": 7}, "num_speculative_tokens"),
        ({"draft_sample_method": "probabilistic"}, "draft_sample_method"),
    ],
)
def test_vllm_mrv2_native_dspark_rejects_canonical_overrides(
    tmp_path, monkeypatch, override, field_name
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=rf"does not allow.*canonical {field_name}="):
        build_vllm_speculative_config_from_drafter(
            _drafter(
                speculative_algorithm="DSPARK",
                model_path=str(model_path),
                rollout={"spec_steps": 1, "spec_verify_tokens": 5},
                vllm={"speculative_config_overrides": override},
            )
        )


def test_vllm_mrv2_skips_legacy_dspark_runtime_and_registry_alias(
    monkeypatch,
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._VLLM_DSPARK_REGISTRY_ALIAS_PATCHED",
        False,
    )
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._vllm_ascend_has_dspark_pr11153_k_query_runtime",
        lambda: (_ for _ in ()).throw(AssertionError("MRV1 probe must not run")),
    )

    assert patch_vllm_dspark_runtime() is False
    assert patch_vllm_dspark_registry_aliases() is False


def test_vllm_dspark_loads_draft_checkpoint_without_changing_target_policy() -> None:
    target_load_config = SimpleNamespace(load_format="dummy")
    draft_load_config = SimpleNamespace(load_format="auto")
    observed_load_configs = []

    def upstream_load_dspark_model(target_model, vllm_config):
        observed_load_configs.append(vllm_config.load_config)
        return target_model

    utils_module = SimpleNamespace(load_dspark_model=upstream_load_dspark_model)
    speculator_module = SimpleNamespace(load_dspark_model=upstream_load_dspark_model)
    vllm_config = SimpleNamespace(
        load_config=target_load_config,
        speculative_config=SimpleNamespace(
            draft_load_config=draft_load_config,
        ),
    )
    target_model = object()

    assert patch_vllm_dspark_draft_load_config(utils_module, speculator_module) is True
    assert (
        speculator_module.load_dspark_model(target_model, vllm_config) is target_model
    )
    assert observed_load_configs == [draft_load_config]
    assert vllm_config.load_config is target_load_config
    assert utils_module.load_dspark_model is speculator_module.load_dspark_model


def test_vllm_dspark_restores_target_load_policy_when_draft_load_fails() -> None:
    target_load_config = SimpleNamespace(load_format="dummy")
    draft_load_config = SimpleNamespace(load_format="auto")

    def upstream_load_dspark_model(_target_model, vllm_config):
        assert vllm_config.load_config is draft_load_config
        raise RuntimeError("draft checkpoint failed")

    utils_module = SimpleNamespace(load_dspark_model=upstream_load_dspark_model)
    speculator_module = SimpleNamespace(load_dspark_model=upstream_load_dspark_model)
    vllm_config = SimpleNamespace(
        load_config=target_load_config,
        speculative_config=SimpleNamespace(
            draft_load_config=draft_load_config,
        ),
    )

    patch_vllm_dspark_draft_load_config(utils_module, speculator_module)
    with pytest.raises(RuntimeError, match="draft checkpoint failed"):
        speculator_module.load_dspark_model(object(), vllm_config)

    assert vllm_config.load_config is target_load_config


def test_vllm_dspark_gpu_probabilistic_sampling_requires_override(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint",
        lambda: False,
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )

    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(model_path),
            rollout={"spec_steps": 3, "spec_verify_tokens": 16},
            vllm={
                "speculative_config_overrides": {"draft_sample_method": "probabilistic"}
            },
        )
    )

    assert config["method"] == "dspark"
    assert config["draft_sample_method"] == "probabilistic"


def test_vllm_stable_config_can_select_probabilistic_draft_sampling(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint",
        lambda: False,
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )

    config = build_vllm_speculative_config_from_drafter(
        _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(model_path),
            rollout={"spec_steps": 3, "spec_verify_tokens": 16},
            vllm={"draft_sample_method": "probabilistic"},
        )
    )

    assert config["method"] == "dspark"
    assert config["draft_sample_method"] == "probabilistic"


def test_vllm_rejects_unknown_draft_sample_method() -> None:
    with pytest.raises(ValueError, match="draft_sample_method"):
        build_vllm_speculative_config_from_drafter(
            _drafter(vllm={"draft_sample_method": "beam"})
        )


def test_vllm_dflash_validator_rejects_dspark_when_algorithm_is_dflash(
    tmp_path,
) -> None:
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="vLLM DFlash requires"):
        _validate_vllm_dflash_drafter_config(model_path, algorithm="DFLASH")


def test_vllm_dflash_validator_accepts_a_dflash2_checkpoint(tmp_path) -> None:
    """DFLASH2 is rejected as an engine method and served as a DFlash checkpoint.

    That advice is only followable if the DFlash path accepts the DFlash2
    architecture.
    """
    model_path = tmp_path / "dflash2-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["DFlash2DraftModel"]}', encoding="utf-8"
    )

    _validate_vllm_dflash_drafter_config(model_path, algorithm="DFLASH")


def test_vllm_dspark_validator_accepts_markov_head_config(tmp_path) -> None:
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )

    _validate_vllm_dflash_drafter_config(model_path, algorithm="DSPARK")


def test_vllm_dspark_config_aliases_are_dflash_compatible() -> None:
    config = {
        "architectures": ["DFlashDSparkDraftModel"],
        "markov_head_type": "vanilla",
        "mask_token_id": 151669,
        "target_layer_ids": [1, 9, 17, 25, 33],
    }

    assert _normalize_dflash_target_layer_aliases(config) is True

    assert config["dflash_config"] == {
        "target_layer_ids": [1, 9, 17, 25, 33],
        "mask_token_id": 151669,
    }
    assert config["eagle_aux_hidden_state_layer_ids"] == [2, 10, 18, 26, 34]


def _install_fake_vllm_ascend_modules(monkeypatch, dflash_cls, proposer_cls) -> None:
    root_module = types.ModuleType("vllm_ascend")
    spec_decode_module = types.ModuleType("vllm_ascend.spec_decode")
    dflash_module = types.ModuleType("vllm_ascend.spec_decode.dflash_proposer")
    proposer_module = types.ModuleType("vllm_ascend.spec_decode.llm_base_proposer")

    dflash_module.AscendDflashProposer = dflash_cls
    proposer_module.AscendSpecDecodeBaseProposer = proposer_cls
    spec_decode_module.dflash_proposer = dflash_module
    spec_decode_module.llm_base_proposer = proposer_module
    root_module.spec_decode = spec_decode_module

    monkeypatch.setitem(sys.modules, "vllm_ascend", root_module)
    monkeypatch.setitem(sys.modules, "vllm_ascend.spec_decode", spec_decode_module)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.spec_decode.dflash_proposer", dflash_module
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.spec_decode.llm_base_proposer", proposer_module
    )


class _FakePR11153DflashProposer:
    def _num_query_per_req(self):
        return (
            self.num_speculative_tokens
            if self._is_dspark
            else 1 + self.num_speculative_tokens
        )

    def set_inputs_first_pass(self):
        return self._num_query_per_req(), "IS_DSPARK"


class _FakePR11153SpecDecodeBaseProposer:
    def _run_merged_draft(self):
        if hasattr(
            self.speculative_config.draft_model_config.hf_config, "markov_head_type"
        ):
            blk = self.num_speculative_tokens
            draft_token_ids = self.model.model.markov_head
            return draft_token_ids[:, 1:] if blk else None
        return None


class _FakeOldDSparkDflashProposer:
    def set_inputs_first_pass(self):
        return 1 + self.num_speculative_tokens


class _FakeOldDSparkSpecDecodeBaseProposer:
    def _run_merged_draft(self):
        if hasattr(
            self.speculative_config.draft_model_config.hf_config, "markov_head_type"
        ):
            blk = self.num_speculative_tokens + 1
            draft_token_ids = self.model.model.markov_head
            return draft_token_ids[:, 1:] if blk else None
        return None


def test_vllm_ascend_dspark_runtime_detector_accepts_pr11153_k_query(
    monkeypatch,
) -> None:
    _install_fake_vllm_ascend_modules(
        monkeypatch,
        _FakePR11153DflashProposer,
        _FakePR11153SpecDecodeBaseProposer,
    )

    assert _vllm_ascend_has_dspark_pr11153_k_query_runtime() is True


def test_vllm_ascend_dspark_runtime_detector_rejects_old_full_block_layout(
    monkeypatch,
) -> None:
    _install_fake_vllm_ascend_modules(
        monkeypatch,
        _FakeOldDSparkDflashProposer,
        _FakeOldDSparkSpecDecodeBaseProposer,
    )

    assert _vllm_ascend_has_dspark_pr11153_k_query_runtime() is False


@pytest.mark.parametrize(
    "requests,capacity,k,expected",
    [
        (160, 256, 7, [[1, 256, 7]]),
        (160, 32, 4, [[1, 32, 4]]),
        (1, 8, 2, [[1, 8, 2]]),
        (1, 1, 4, [[1, 1, 4]]),
        (160, 256, 1, [[1, 256, 1]]),
    ],
)
def test_dynamic_k_ranges(requests, capacity, k, expected):
    assert vllm_runtime._dynamic_k_schedule(requests, capacity, k) == expected


@pytest.mark.parametrize(
    "case",
    [
        "auto", "disabled", "manual", "async", "separate_async", "async_dp", "dp", "replicas", "old", "missing",
        "av", "both", "legacy", "override", "engine_override",
        "newer", "invalid", "prerelease", "uninstalled",
    ],
)
def test_dynamic_k_driver_config(monkeypatch, tmp_path, case):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    monkeypatch.setattr(
        vllm_runtime, "install_upstream_vllm_runtime_bridge", lambda: True
    )

    def vllm_version(name):
        if case == "uninstalled":
            from importlib.metadata import PackageNotFoundError

            raise PackageNotFoundError(name)
        return {
            "old": "0.29.0",
            "prerelease": "0.30.0rc1",
            "newer": "0.31.0",
            "both": "0.35.0+cu130",
            "invalid": "unknown",
        }.get(case, "0.30.0+cu130")

    monkeypatch.setattr("importlib.metadata.version", vllm_version)
    (tmp_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )
    key = "num_speculative_tokens_per_batch_size"
    manual = [[1, 8, 4], [9, 256, 2]]
    engine = {"speculative_config": {key: manual}} if case == "manual" else {}
    av_key = "enable_adaptive_verification"
    if case == "engine_override":
        engine["speculative_config"] = {av_key: False}
    overrides = {av_key: case == "legacy"} if case in ("legacy", "override") else {}
    rollout = {
        "name": "vllm",
        "n": 5,
        "max_num_seqs": 256,
        "tensor_model_parallel_size": 2,
        "data_parallel_size": 2 if case in ("dp", "async_dp") else 1,
        "engine_kwargs": {"vllm": engine},
        "drafter": _drafter(
            speculative_algorithm="DSPARK",
            model_path=str(tmp_path),
            rollout={"spec_verify_tokens": 4},
            workload_aware={
                "enabled": case not in ("disabled", "legacy"),
                "dynamic_k": case not in ("av", "override", "engine_override"),
                "adaptive_verification": case in ("disabled", "av", "both", "override", "engine_override"),
            },
            vllm={"speculative_config_overrides": overrides},
        ),
    }
    if case == "separate_async":
        rollout.update(nnodes=1, n_gpus_per_node=4)
    config = {
        "actor_rollout_ref": {"rollout": rollout},
        "data": {} if case in ("missing", "separate_async") else {"train_batch_size": 32},
        "trainer": {
            "default_local_dir": str(tmp_path),
            "n_gpus_per_node": 4 if case == "replicas" else 2,
            "v1": {"trainer_mode": "colocate_async" if case in ("async", "async_dp") else
                   "separate_async" if case == "separate_async" else "sync"},
        },
    }
    configure_vllm_runtime_from_config(config)
    vllm_runtime._ensure_vllm_drafter_speculative_config_from_env(rollout)
    spec = engine["speculative_config"]
    assert spec["num_speculative_tokens"] == 4
    if case in ("av", "both", "legacy"):
        assert spec[av_key] is True
    elif case in ("override", "engine_override"):
        assert spec[av_key] is False
    else:
        assert av_key not in spec
    if case in ("auto", "both", "newer", "async", "separate_async"):
        assert spec[key] == [[1, 256, 4]]
    elif case == "manual":
        assert spec[key] == manual
    else:
        assert key not in spec


def test_vllm_runtime_injects_native_config_and_worker_extension(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime.install_upstream_vllm_runtime_bridge",
        lambda: True,
    )
    config = {
        "trainer": {"default_local_dir": str(tmp_path)},
        "actor_rollout_ref": {
            "rollout": {
                "name": "vllm",
                "drafter": _drafter(),
                "engine_kwargs": {
                    "vllm": {"additional_config": {"existing_option": 1}}
                },
            }
        },
    }

    configure_vllm_runtime_from_config(config)

    engine_kwargs = config["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
    assert engine_kwargs["speculative_config"]["method"] == "eagle3"
    assert engine_kwargs["worker_extension_cls"] == SPECO_VLLM_WORKER_EXTENSION_CLS
    assert engine_kwargs["additional_config"]["existing_option"] == 1
    assert (
        vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY
        not in engine_kwargs["additional_config"]
    )
    sidecar_dir = config["actor_rollout_ref"]["rollout"]["drafter"][
        vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY
    ]
    assert sidecar_dir.startswith(str(tmp_path / ".spec_decode_stats"))
    assert "/run-" in sidecar_dir.replace("\\", "/")

    # Reconfiguration in the same driver process must reuse its run-scoped
    # directory rather than splitting counters between two locations.
    configure_vllm_runtime_from_config(config)
    assert (
        config["actor_rollout_ref"]["rollout"]["drafter"][
            vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY
        ]
        == sidecar_dir
    )


def test_vllm_runtime_installs_replica_bridge_without_drafter(monkeypatch) -> None:
    bridge_calls: list[bool] = []
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime.install_upstream_vllm_runtime_bridge",
        lambda: bridge_calls.append(True) or True,
    )
    config = {
        "actor_rollout_ref": {"rollout": {"name": "vllm", "drafter": {"enable": False}}}
    }

    assert configure_vllm_runtime_from_config(config) == {}
    assert bridge_calls == [True]


@pytest.mark.parametrize("config_source", [None, "class", "environment"])
def test_vllm_http_actor_installs_import_guard_before_deserialization(monkeypatch, config_source) -> None:
    captured = {}

    class FakeRemoteActorClass:
        def options(self, **options):
            captured["options"] = options
            return "configured"

    class FakeRay:
        @staticmethod
        def remote(actor_cls):
            captured["actor_cls"] = actor_cls
            return FakeRemoteActorClass()

    class Server:
        pass

    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    payload = json.dumps({"training": {"drafter_opd": {"enable": True}}})
    if config_source == "class":
        Server._speco_drafter_config_env = payload
    elif config_source == "environment":
        monkeypatch.setenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, payload)
    actor_class = vllm_runtime._remote_speco_vllm_http_server(FakeRay, Server)
    assert (
        actor_class.options(
            name="server",
            runtime_env={"env_vars": {"EXISTING": "1"}},
        )
        == "configured"
    )
    assert captured["actor_cls"] is Server
    assert captured["options"]["name"] == "server"
    runtime_env = captured["options"]["runtime_env"]
    setup_hook_path = (
        "verl_speco.integration.verl_npu_vllm_compat."
        "install_verl_npu_vllm_worker_process_compat"
    )
    expected_env = {
        "EXISTING": "1",
        "__RAY_WORKER_PROCESS_SETUP_HOOK_ENV_VAR": setup_hook_path,
    }
    if config_source:
        expected_env[vllm_runtime.SPECO_DRAFTER_CONFIG_ENV] = payload
    assert runtime_env["env_vars"] == expected_env
    assert runtime_env["worker_process_setup_hook"] == setup_hook_path
    assert json.loads(json.dumps(runtime_env)) == runtime_env


@pytest.mark.parametrize("actor_override", [None, "false"])
def test_vllm_server_forwards_generation_diagnostics_without_overriding_actor_env(
    monkeypatch, actor_override
):
    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", "true")

    class Actor:
        def options(self, **options):
            return options

    env = {} if actor_override is None else {"VERL_SPECO_PHASE_TIMING": actor_override}
    options = vllm_runtime._SpecoVLLMHttpServerActorClass(Actor()).options(
        runtime_env={"env_vars": env}
    )
    assert options["runtime_env"]["env_vars"]["VERL_SPECO_PHASE_TIMING"] == (
        actor_override or "true"
    )
    assert env == (
        {} if actor_override is None else {"VERL_SPECO_PHASE_TIMING": actor_override}
    )


def test_vllm_runtime_injects_dspark_as_dflash_on_npu_and_worker_extension(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime.install_upstream_vllm_runtime_bridge",
        lambda: True,
    )
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )
    config = {
        "actor_rollout_ref": {
            "rollout": {
                "name": "vllm",
                "drafter": _drafter(
                    speculative_algorithm="DSPARK",
                    model_path=str(model_path),
                    rollout={"spec_steps": 3, "spec_verify_tokens": 16},
                ),
                "engine_kwargs": {"vllm": {}},
            }
        }
    }

    configure_vllm_runtime_from_config(config)

    engine_kwargs = config["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
    assert engine_kwargs["speculative_config"]["method"] == "dflash"
    assert engine_kwargs["speculative_config"]["num_speculative_tokens"] == 16
    assert engine_kwargs["worker_extension_cls"] == SPECO_VLLM_WORKER_EXTENSION_CLS


def test_vllm_runtime_injects_native_dspark_on_npu_mrv2(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime.install_upstream_vllm_runtime_bridge",
        lambda: True,
    )
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )
    config = {
        "actor_rollout_ref": {
            "rollout": {
                "name": "vllm",
                "drafter": _drafter(
                    speculative_algorithm="DSPARK",
                    model_path=str(model_path),
                    rollout={"spec_steps": 1, "spec_verify_tokens": 5},
                ),
                "engine_kwargs": {"vllm": {}},
            }
        }
    }

    configure_vllm_runtime_from_config(config)

    engine_kwargs = config["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
    assert engine_kwargs["speculative_config"] == {
        "draft_sample_method": "greedy",
        "draft_load_config": {"load_format": "auto"},
        "method": "dspark",
        "model": str(model_path),
        "num_speculative_tokens": 5,
    }
    assert engine_kwargs["worker_extension_cls"] == SPECO_VLLM_WORKER_EXTENSION_CLS


def test_vllm_mrv2_rejects_final_engine_speculative_override(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime.install_upstream_vllm_runtime_bridge",
        lambda: True,
    )
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._is_vllm_ascend_runtime_hint", lambda: True
    )
    model_path = tmp_path / "dspark-drafter"
    model_path.mkdir()
    (model_path / "config.json").write_text(
        '{"architectures": ["Qwen3DSparkModel"], "markov_head_type": "vanilla"}',
        encoding="utf-8",
    )
    config = {
        "actor_rollout_ref": {
            "rollout": {
                "name": "vllm",
                "drafter": _drafter(
                    speculative_algorithm="DSPARK",
                    model_path=str(model_path),
                    rollout={"spec_steps": 1, "spec_verify_tokens": 5},
                ),
                "engine_kwargs": {"vllm": {"speculative_config": {"method": "dflash"}}},
            }
        }
    }

    with pytest.raises(ValueError, match="final speculative config"):
        configure_vllm_runtime_from_config(config)


@pytest.mark.parametrize("entry", ["driver", "server"])
@pytest.mark.parametrize("enabled,width", [(True, 3), (True, 7), (False, 3)])
def test_specopd_checks_final_proposal_width_on_all_runtime_paths(monkeypatch, tmp_path, entry, enabled, width):
    monkeypatch.setattr(vllm_runtime, "_is_vllm_ascend_runtime_hint", lambda: False)
    monkeypatch.setattr(vllm_runtime, "install_upstream_vllm_runtime_bridge", lambda: True)
    model = tmp_path / "drafter"
    model.mkdir()
    (model / "config.json").write_text(
        '{"architectures":["Qwen3DSparkModel"],"markov_head_type":"vanilla"}', encoding="utf-8")
    drafter = _drafter(speculative_algorithm="DSPARK", model_path=str(model),
        rollout={"spec_verify_tokens": 7}, training={"specopd": {"enable": enabled}})
    rollout = dict(name="vllm", drafter=drafter,
        engine_kwargs={"vllm": {"speculative_config": {"num_speculative_tokens": width}}})
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: drafter)

    def configure():
        if entry == "driver":
            configure_vllm_runtime_from_config({"actor_rollout_ref": {"rollout": rollout}})
        else:
            vllm_runtime._ensure_vllm_drafter_speculative_config_from_env(rollout)

    if enabled and width != 7:
        with pytest.raises(ValueError, match="SpecOPD.*num_speculative_tokens.*7.*3"):
            configure()
    else:
        configure()
        assert rollout["engine_kwargs"]["vllm"]["speculative_config"]["num_speculative_tokens"] == width


def test_transformers_attention_layer_type_constants_compat(monkeypatch) -> None:
    transformers_module = types.ModuleType("transformers")
    configuration_utils_module = types.ModuleType("transformers.configuration_utils")
    transformers_module.configuration_utils = configuration_utils_module
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    monkeypatch.setitem(
        sys.modules, "transformers.configuration_utils", configuration_utils_module
    )

    assert patch_transformers_attention_layer_type_constants() is True
    assert configuration_utils_module.ALLOWED_LAYER_TYPES
    assert (
        configuration_utils_module.ALLOWED_LAYER_TYPES
        == configuration_utils_module.ALLOWED_ATTENTION_LAYER_TYPES
    )
    assert patch_transformers_attention_layer_type_constants() is False


def test_import_compat_runs_before_vllm_worker_extension_import() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "verl_speco"
        / "integration"
        / "vllm_runtime.py"
    ).read_text(encoding="utf-8")

    extension_import_match = re.search(
        r"from\s+verl\.workers\.rollout\.vllm_rollout\.utils\s+import\s+"
        r"\(?\s*vLLMColocateWorkerExtension",
        source,
    )
    assert extension_import_match is not None
    extension_import = extension_import_match.start()
    assert (
        source.index("\npatch_transformers_attention_layer_type_constants()\n")
        < extension_import
    )
    assert source.index("\ninstall_verl_npu_vllm_import_compat()\n") < extension_import


def test_vllm_acceptance_stats_keep_stable_transport_keys() -> None:
    stats = _new_vllm_spec_decode_stats()
    scheduler_stats = SimpleNamespace(
        spec_decoding_stats=SimpleNamespace(
            num_drafts=4, num_draft_tokens=24, num_accepted_tokens=7
        )
    )

    _record_vllm_spec_decode_scheduler_stats(stats, scheduler_stats)

    assert _vllm_spec_decode_stats_to_metrics(stats) == {
        "spec_num_draft_tokens": 24.0,
        "spec_num_accepted_tokens": 7.0,
        "spec_num_verify_steps": 4.0,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_drafts": 4.0,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_accepted_tokens": 7.0,
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_request_engine_timing_is_opt_in_and_drained(monkeypatch, enabled):
    from verl_speco.integration import generation_diagnostics

    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", str(enabled).lower())
    traces = []
    monkeypatch.setattr(
        generation_diagnostics,
        "record_request",
        lambda owner, trace, **kwargs: traces.append(dict(trace)),
    )
    monkeypatch.setattr(generation_diagnostics, "flush_requests", lambda owner: None)

    class Engine:
        def generate(self, *args, **kwargs):
            async def outputs():
                yield SimpleNamespace(
                    finished=True,
                    metrics=SimpleNamespace(
                        arrival_time=1.0,
                        first_scheduled_time=2.0,
                        first_token_time=3.0,
                        last_token_time=4.0,
                        finished_time=5.0,
                    ),
                )

            return outputs()

    class Upstream:
        async def generate(self, *args, **kwargs):
            async for _ in self.engine.generate(request_id=kwargs["request_id"]):
                pass
            return SimpleNamespace(extra_fields={"global_steps": 1})

    class Server(_SpecoVLLMHttpServerMixin, Upstream):
        pass

    server = Server()
    server.engine = Engine()
    output = asyncio.run(server.generate(request_id="timing-request"))
    assert output.extra_fields["global_steps"] == 1
    assert not getattr(server, "_speco_vllm_request_engine_timings", {})
    if enabled:
        assert traces[0]["engine_timing"] == {
            "queue_s": 1.0,
            "time_to_first_token_s": 2.0,
            "decode_span_s": 1.0,
            "request_span_s": 4.0,
        }
    else:
        assert not traces


@pytest.mark.parametrize("mode", ["recent", "metrics_missing", "no_final", "failure"])
def test_engine_diagnostic_status_and_cleanup_preserve_serving(monkeypatch, mode):
    from verl_speco.integration import generation_diagnostics

    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", "true")
    traces = []
    monkeypatch.setattr(
        generation_diagnostics,
        "record_request",
        lambda owner, trace, **kwargs: traces.append((dict(trace), kwargs["failed"])),
    )
    monkeypatch.setattr(generation_diagnostics, "flush_requests", lambda owner: None)
    monkeypatch.setattr(
        generation_diagnostics, "emit_runtime_identity", lambda *args: None
    )

    class Engine:
        def generate(self, *args, **kwargs):
            async def outputs():
                yield SimpleNamespace(
                    finished=mode != "no_final",
                    metrics=None
                    if mode == "metrics_missing"
                    else SimpleNamespace(
                        arrival_time=1792495000.0,
                        queued_ts=100.0,
                        scheduled_ts=102.0,
                        first_token_ts=103.0,
                        last_token_ts=110.0,
                        first_token_latency=3.5,
                    ),
                )

            return outputs()

    class Upstream:
        async def generate(self, *args, **kwargs):
            async for _ in self.engine.generate(request_id=kwargs["request_id"]):
                pass
            if mode == "failure":
                raise RuntimeError("original serving failure")
            return SimpleNamespace(extra_fields={"global_steps": 1})

    class Server(_SpecoVLLMHttpServerMixin, Upstream):
        pass

    server = Server()
    server.engine = Engine()
    if mode == "failure":
        with pytest.raises(RuntimeError, match="original serving failure"):
            asyncio.run(server.generate(request_id="diagnostic"))
    else:
        asyncio.run(server.generate(request_id="diagnostic"))
    trace, failed = traces[0]
    assert failed == (mode == "failure")
    expected = {
        "recent": "available",
        "failure": "available",
        "metrics_missing": "metrics_missing",
        "no_final": "final_output_not_seen",
    }
    assert trace["engine_timing_status"]["state"] == expected[mode]
    if mode in {"recent", "failure"}:
        assert trace["engine_timing"]["queue_s"] == 2.0
        assert trace["engine_timing"]["decode_span_s"] == 7.0
    else:
        assert "engine_timing" not in trace
    assert not server._speco_vllm_request_engine_timings


def test_vllm_http_server_transports_final_request_acceptance_stats() -> None:
    class Engine:
        def generate(self, *args, **kwargs):
            del args, kwargs

            async def outputs():
                yield SimpleNamespace(
                    metrics=SimpleNamespace(
                        request_spec_decode_stats=SimpleNamespace(
                            num_verify_steps=4,
                            num_draft_tokens=28,
                            num_accepted_tokens=9,
                        )
                    )
                )

            return outputs()

    class Upstream:
        async def generate(self, *args, **kwargs):
            async for _ in self.engine.generate(
                request_id=kwargs["request_id"], prompt="prompt", sampling_params={}
            ):
                pass
            return SimpleNamespace(extra_fields={"global_steps": 1})

    class Server(_SpecoVLLMHttpServerMixin, Upstream):
        pass

    server = Server()
    server.engine = Engine()
    output = asyncio.run(Server.generate(server, request_id="request-1"))

    elapsed = output.extra_fields.pop("_speco_vllm_request_elapsed_sec")
    assert elapsed >= 0
    assert output.extra_fields == {
        "_speco_acceptance_engine_fallback": False,
        "global_steps": 1,
        "spec_num_draft_tokens": 28.0,
        "spec_num_accepted_tokens": 9.0,
        "spec_num_verify_steps": 4.0,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_drafts": 4.0,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_accepted_tokens": 9.0,
        "_speco_vllm_request_id": "request-1",
        "_speco_vllm_request_verify_rounds": 4.0,
        "_speco_drafter_revision_min": 0,
        "_speco_drafter_revision_max": 0,
        "_speco_vllm_request_draft_tokens": 28.0,
        "_speco_vllm_request_accepted_tokens": 9.0,
        "_speco_vllm_request_invalid_spec_tokens": None,
        "_speco_vllm_request_completion_index": None,
        "_verl_request_mean_accept_len": 3.25,
    }
    assert server._speco_vllm_request_spec_decode_stats == {}


def test_vllm_worker_output_records_acceptance_once_per_tp_group(monkeypatch) -> None:
    recorded = []
    monkeypatch.setattr(
        "verl_speco.integration.vllm_runtime._record_vllm_spec_decode_acceptance",
        lambda worker, **values: recorded.append((worker.local_rank, values)),
    )
    scheduler_output = SimpleNamespace(
        scheduled_spec_decode_tokens={"a": [1, 2, 3], "b": [4, 5]},
        num_invalid_spec_tokens={"b": 1},
    )
    runner_output = SimpleNamespace(
        sampled_token_ids=[[8, 9, 10], [11]],
        req_id_to_index={"a": 0, "b": 1},
    )

    _record_vllm_worker_spec_decode_output(
        SimpleNamespace(local_rank=1), scheduler_output, runner_output
    )
    assert recorded == []
    _record_vllm_worker_spec_decode_output(
        SimpleNamespace(local_rank=0), scheduler_output, runner_output
    )
    assert [item[1]["num_accepted_tokens"] for item in recorded] == [2, 0]
    assert [item[1]["num_draft_tokens"] for item in recorded] == [3, 2]


@pytest.mark.parametrize("enabled", [False, True])
def test_sidecar_io_diagnostics_do_not_change_counter_payload(
    monkeypatch, tmp_path, enabled
):
    from verl_speco.integration import generation_diagnostics

    monkeypatch.setenv("VERL_SPECO_PHASE_TIMING", str(enabled).lower())
    calls = []
    monkeypatch.setattr(
        generation_diagnostics,
        "record_sidecar_io",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    runtime = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={
                vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY: str(tmp_path)
            }
        ),
        _speco_spec_decode_total_drafts=4,
        _speco_spec_decode_total_accepted=8,
        _speco_spec_decode_total_draft_tokens=28,
    )
    assert vllm_runtime._write_vllm_spec_decode_sidecar(runtime)
    assert vllm_runtime.read_vllm_spec_decode_sidecar_totals(str(tmp_path)) == {
        "drafts": 4.0,
        "accepted_tokens": 8.0,
        "draft_tokens": 28.0,
    }
    assert bool(calls) == enabled
    if enabled:
        assert calls[0][1]["succeeded"]
        assert calls[0][0][2] >= 0


def test_vllm_acceptance_sidecar_is_independent_of_log_stats(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(
        vllm_runtime.SPECO_DRAFTER_CONFIG_ENV,
        json.dumps(
            {
                vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY: str(tmp_path),
            }
        ),
    )
    runtime = SimpleNamespace(log_stats=False)

    vllm_runtime._record_vllm_worker_spec_decode_output(
        runtime,
        SimpleNamespace(scheduled_spec_decode_tokens={"request-0": [1, 2, 3, 4]}),
        SimpleNamespace(
            req_id_to_index={"request-0": 0}, sampled_token_ids=[[1, 2, 3, 4]]
        ),
    )

    assert vllm_runtime.read_vllm_spec_decode_sidecar_totals(str(tmp_path)) == {
        "drafts": 1.0,
        "accepted_tokens": 3.0,
        "draft_tokens": 4.0,
    }


@pytest.mark.parametrize("split_sampling", [False, True])
@pytest.mark.parametrize("async_output", [False, True])
def test_vllm_worker_execution_boundary_to_trainer_metric(
    monkeypatch, tmp_path, split_sampling, async_output
):
    """Exercise extension MRO, split sampling, deferred D2H and real sidecar IO."""
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin

    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    monkeypatch.delenv("VERL_SPECO_SGLANG_DRAFTER_CONFIG", raising=False)
    stats_dir = tmp_path / ".spec_decode_stats"
    resolved = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1, "prefill": 2},
        sampled_token_ids=[[7, 8, 9], [10], []],
    )

    class Deferred:
        calls = 0

        def get_output(self):
            self.calls += 1
            assert self.calls == 1
            return resolved

    # Mirror WorkerWrapperBase: append the extension to the worker's bases.
    class Base:
        pass

    class Worker(Base):
        def execute_model(self, scheduler_output):
            return None if split_sampling else self.output

        def sample_tokens(self, grammar_output):
            return self.output

    Worker.__bases__ += (SpecoVLLMColocateWorkerExtension,)
    worker = Worker()
    worker.rank = 0
    worker.log_stats = False
    worker.vllm_config = SimpleNamespace(
        additional_config={
            vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY: str(stats_dir)
        },
        parallel_config=SimpleNamespace(world_size=2, tensor_parallel_size=2),
    )
    worker.output = Deferred() if async_output else resolved
    scheduled = SimpleNamespace(
        scheduled_spec_decode_tokens={"a": [1, 2, 3], "b": [4, 5], "prefill": [6, 7]},
        num_invalid_spec_tokens={"b": 1},
    )
    output = worker.execute_model(scheduled)
    if split_sampling:
        assert output is None
        assert not stats_dir.exists()
        output = worker.sample_tokens(None)
    assert output is worker.output
    if async_output:
        assert output.calls == 0  # No eager synchronization by the observer.
        assert not stats_dir.exists()
        # A following forward may mutate/reuse state before D2H completes.
        scheduled.scheduled_spec_decode_tokens.clear()
        assert output.get_output() is resolved

    assert vllm_runtime.read_vllm_spec_decode_sidecar_totals(str(stats_dir)) == {
        "drafts": 2.0,
        "accepted_tokens": 2.0,
        "draft_tokens": 4.0,
    }
    # Verify all rows (not just the first/every 32nd) were flushed. Never add
    # legacy Scheduler counters on top of the worker source.
    (stats_dir / "engine-legacy.counters").write_text("100 100 100\n", encoding="ascii")
    trainer = SpecoV1Mixin.__new__(SpecoV1Mixin)
    trainer.config = SimpleNamespace(
        trainer=SimpleNamespace(default_local_dir=str(tmp_path))
    )
    assert trainer._speco_v1_spec_decode_sidecar_metrics() == {
        "drafter/spec_decode/mean_acceptance_length": 2.0,
    }
    assert trainer._speco_v1_spec_decode_sidecar_metrics() == {}


def test_vllm_worker_acceptance_uses_executor_output_rank(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        vllm_runtime,
        "_record_vllm_spec_decode_acceptance",
        lambda *a, **kw: recorded.append(kw),
    )
    output = SimpleNamespace(req_id_to_index={"a": 0}, sampled_token_ids=[[1, 2]])
    scheduled = SimpleNamespace(scheduled_spec_decode_tokens={"a": [3, 4]})
    parallel = SimpleNamespace(world_size=4, tensor_parallel_size=2)
    for rank in range(4):
        worker = SimpleNamespace(
            rank=rank,
            local_rank=rank,
            vllm_config=SimpleNamespace(parallel_config=parallel),
        )
        vllm_runtime._record_vllm_worker_spec_decode_output(worker, scheduled, output)
    assert len(recorded) == 1


def test_vllm_http_server_transports_stats_with_positional_request_id() -> None:
    """verl 0.9 calls server.generate with request_id in positional slot 3."""

    class Engine:
        def generate(self, *args, **kwargs):
            del args, kwargs

            async def outputs():
                yield SimpleNamespace(
                    metrics=SimpleNamespace(
                        request_spec_decode_stats=SimpleNamespace(
                            num_verify_steps=3,
                            num_draft_tokens=21,
                            num_accepted_tokens=5,
                        )
                    )
                )

            return outputs()

    class Upstream:
        async def generate(self, prompt_ids, sampling_params, request_id, **kwargs):
            del prompt_ids, sampling_params, kwargs
            async for _ in self.engine.generate(
                request_id=request_id, prompt="prompt", sampling_params={}
            ):
                pass
            return SimpleNamespace(extra_fields={"global_steps": 1})

    class Server(_SpecoVLLMHttpServerMixin, Upstream):
        pass

    server = Server()
    server.engine = Engine()
    output = asyncio.run(Server.generate(server, [1], {}, "request-1"))

    elapsed = output.extra_fields.pop("_speco_vllm_request_elapsed_sec")
    assert elapsed >= 0
    assert output.extra_fields == {
        "_speco_acceptance_engine_fallback": False,
        "global_steps": 1,
        "spec_num_draft_tokens": 21.0,
        "spec_num_accepted_tokens": 5.0,
        "spec_num_verify_steps": 3.0,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_drafts": 3.0,
        f"{SPECO_VLLM_SPEC_DECODE_EXTRA_PREFIX}_accepted_tokens": 5.0,
        "_speco_vllm_request_id": "request-1",
        "_speco_vllm_request_verify_rounds": 3.0,
        "_speco_drafter_revision_min": 0,
        "_speco_drafter_revision_max": 0,
        "_speco_vllm_request_draft_tokens": 21.0,
        "_speco_vllm_request_accepted_tokens": 5.0,
        "_speco_vllm_request_invalid_spec_tokens": None,
        "_speco_vllm_request_completion_index": None,
        "_verl_request_mean_accept_len": 1.0 + 5.0 / 3.0,
    }
    assert server._speco_vllm_request_spec_decode_stats == {}


def test_pre_remote_method_patch_preserves_request_metadata_for_hard_sampling():
    from verl_speco.integration.vllm_runtime import (
        _patch_upstream_vllm_http_server_methods,
    )

    class Engine:
        def generate(self, **kwargs):
            async def outputs():
                yield SimpleNamespace(
                    metrics=SimpleNamespace(
                        request_spec_decode_stats=SimpleNamespace(
                            num_verify_steps=2,
                            num_draft_tokens=14,
                            num_accepted_tokens=6,
                        )
                    )
                )

            return outputs()

    class Upstream:
        async def launch_server(self):
            pass

        async def run_server(self, args):
            pass

        async def generate(self, prompt_ids, sampling_params, request_id):
            async for _ in self.engine.generate(request_id=request_id):
                pass
            return SimpleNamespace(extra_fields={})

    assert _patch_upstream_vllm_http_server_methods(Upstream)
    server = Upstream()
    server.engine = Engine()
    output = asyncio.run(server.generate([1, 2], {}, "hard-request"))
    assert output.extra_fields["_speco_vllm_request_id"] == "hard-request"
    assert output.extra_fields["_verl_request_mean_accept_len"] == 4.0
    assert output.extra_fields["_speco_vllm_request_elapsed_sec"] >= 0
    assert server._speco_vllm_request_spec_decode_stats == {}


def test_vllm_request_acceptance_stats_keep_stable_transport_keys() -> None:
    scheduler = SimpleNamespace()
    _record_vllm_request_acceptance_stats(
        scheduler,
        request_id="req-1",
        num_draft_tokens=7,
        num_accepted_tokens=3,
        num_invalid_spec_tokens=1,
    )
    _record_vllm_request_acceptance_stats(
        scheduler,
        request_id="req-1",
        num_draft_tokens=7,
        num_accepted_tokens=4,
        num_invalid_spec_tokens=0,
    )
    output = SimpleNamespace(
        request_id="req-1",
        _speco_vllm_request_accept_stats=scheduler._speco_vllm_request_accept_stats,
    )

    assert _vllm_request_accept_stats_to_extra_fields(output) == {
        "_speco_vllm_request_id": ["req-1"],
        "_speco_vllm_request_verify_rounds": [2],
        "_speco_vllm_request_draft_tokens": [13],
        "_speco_vllm_request_accepted_tokens": [7],
        "_speco_vllm_request_invalid_spec_tokens": [1],
        "_speco_vllm_request_completion_index": [0],
        "_speco_vllm_request_elapsed_sec": [None],
        "_verl_request_mean_accept_len": [4.5],
    }


@pytest.mark.parametrize(
    "invalid_tokens, expected_invalid",
    [({"req-1": 2, "req-2": 5}, 2), ({"req-2": 5}, 0), (2, 2), (None, 0)],
)
def test_vllm_request_acceptance_stats_resolve_invalid_tokens_by_request(
    invalid_tokens, expected_invalid
) -> None:
    scheduler = SimpleNamespace()
    _record_vllm_request_acceptance_stats(
        scheduler,
        request_id="req-1",
        num_draft_tokens=7,
        num_accepted_tokens=3,
        num_invalid_spec_tokens=invalid_tokens,
    )
    stats = scheduler._speco_vllm_request_accept_stats["req-1"]
    assert stats["invalid_spec_tokens"] == expected_invalid
    assert stats["draft_tokens"] == 7 - expected_invalid
    assert stats["accepted_tokens"] == 3
    assert stats["verify_rounds"] == 1


def test_vllm_request_acceptance_stats_can_cross_engine_core_trace_headers() -> None:
    scheduler = SimpleNamespace()
    _record_vllm_request_acceptance_stats(
        scheduler,
        request_id="internal-req-1",
        num_draft_tokens=7,
        num_accepted_tokens=6,
        num_invalid_spec_tokens=0,
    )
    summaries, completion_order = _pop_vllm_request_stats_for_ids(
        scheduler, ["internal-req-1"]
    )

    assert completion_order == ["internal-req-1"]
    assert scheduler._speco_vllm_request_accept_stats == {}

    engine_core_output = SimpleNamespace(
        request_id="internal-req-1", trace_headers={"trace": "keep"}
    )
    _attach_vllm_request_stats_to_trace_headers(
        engine_core_output, summaries["internal-req-1"]
    )

    assert engine_core_output.trace_headers["trace"] == "keep"
    decoded = _decode_vllm_request_stats_trace_header(
        engine_core_output.trace_headers[SPECO_VLLM_REQUEST_STATS_TRACE_HEADER]
    )
    assert decoded is not None
    assert decoded["verify_rounds"] == 1
    assert decoded["accepted_tokens"] == 6


def test_vllm_request_acceptance_stats_extra_fields_use_request_output_id() -> None:
    output = SimpleNamespace(request_id="external-req-1")
    summary = {
        "verify_rounds": 2,
        "draft_tokens": 14,
        "accepted_tokens": 8,
        "invalid_spec_tokens": 1,
        "completion_index": 3,
        "elapsed_sec": 0.5,
    }

    assert _set_vllm_request_stats_on_output(
        output, {"external-req-1": summary}, ["external-req-1"]
    )
    assert _vllm_request_accept_stats_to_extra_fields(output) == {
        "_speco_vllm_request_id": ["external-req-1"],
        "_speco_vllm_request_verify_rounds": [2],
        "_speco_vllm_request_draft_tokens": [14],
        "_speco_vllm_request_accepted_tokens": [8],
        "_speco_vllm_request_invalid_spec_tokens": [1],
        "_speco_vllm_request_completion_index": [3],
        "_speco_vllm_request_elapsed_sec": [0.5],
        "_verl_request_mean_accept_len": [5.0],
    }


def test_vllm_request_acceptance_stats_can_stage_for_token_output() -> None:
    summary = {
        "verify_rounds": 4,
        "draft_tokens": 28,
        "accepted_tokens": 12,
        "invalid_spec_tokens": 0,
        "completion_index": 5,
    }
    _stage_vllm_request_stats_for_rollout_output(
        "server-req-1", {"server-req-1": summary}, ["server-req-1"]
    )

    summaries, completion_order = _pop_vllm_request_stats_for_rollout_output(
        _vllm_generate_request_id(([], {}, "server-req-1"), {})
    )
    output = SimpleNamespace(
        request_id="server-req-1",
        _speco_vllm_request_accept_stats=summaries,
        _speco_vllm_request_completion_order=completion_order,
    )

    scalar_fields = _vllm_request_accept_stats_to_scalar_extra_fields(output)

    assert scalar_fields["_verl_request_mean_accept_len"] == 4.0
    assert scalar_fields["_speco_vllm_request_id"] == "server-req-1"
    assert scalar_fields["_speco_vllm_request_verify_rounds"] == 4


def test_trainer_keeps_public_acceptance_metric_name() -> None:
    trainer_source = (
        Path(__file__).resolve().parents[2]
        / "verl_speco"
        / "trainer"
        / "speco_ray_trainer.py"
    ).read_text(encoding="utf-8")

    assert '"drafter/spec_decode/mean_acceptance_length"' in trainer_source


def test_vllm_length_stats_accumulate_rounds_and_accepted_tokens():
    stats = _new_vllm_spec_decode_stats()
    for rounds, accepted in ((1, 1), (99, 199)):
        _record_vllm_spec_decode_scheduler_stats(
            stats,
            SimpleNamespace(
                spec_decoding_stats=SimpleNamespace(
                    num_drafts=rounds,
                    num_accepted_tokens=accepted,
                )
            ),
        )
    assert stats == {"drafts": 100, "draft_tokens": 0, "accepted_tokens": 200}


def test_trainer_drains_async_publish_before_checkpoint_and_validation() -> None:
    trainer_source = (
        Path(__file__).resolve().parents[2]
        / "verl_speco"
        / "trainer"
        / "speco_ray_trainer.py"
    ).read_text(encoding="utf-8")
    save_source = trainer_source.split("    def _save_checkpoint(self):", 1)[1].split(
        "    def _validate(", 1
    )[0]
    validate_source = trainer_source.split("    def _validate(", 1)[1]

    assert save_source.index(
        "_speco_wait_pending_drafter_publish()"
    ) < save_source.index("_speco_save_drafter_checkpoint(wait=True)")
    assert validate_source.index(
        "_speco_wait_pending_drafter_publish()"
    ) < validate_source.index("super()._validate(")


def test_vllm_draft_update_attachment_is_idempotent() -> None:
    rollout = SimpleNamespace()

    assert attach_update_draft_weights_to_rollout(rollout) is rollout
    first = rollout.update_draft_weights
    assert first.__func__ is speco_vllm_update_draft_weights
    assert attach_update_draft_weights_to_rollout(rollout).update_draft_weights == first


def test_vllm_failed_draft_update_does_not_resume_generation(monkeypatch) -> None:
    import verl_speco.integration.vllm_runtime as runtime

    calls = []

    async def call_server(_adapter, method_name, *args, **kwargs):
        del args, kwargs
        calls.append(method_name)

    async def fail_update(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("worker update failed")

    sender_module = types.ModuleType(
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    )
    sender_module.BucketedWeightSender = object
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer",
        sender_module,
    )
    monkeypatch.setattr(runtime, "_maybe_call_vllm_server_method", call_server)
    monkeypatch.setattr(
        runtime,
        "_load_env_drafter_config",
        lambda: {
            "training": {
                "draft_update_pause_generation": True,
                "draft_update_flush_before": False,
                "draft_update_flush_after": False,
            }
        },
    )
    monkeypatch.setattr(
        runtime, "_resolve_vllm_draft_update_use_shm", lambda *args: False
    )
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: False
    )
    adapter = SimpleNamespace(
        rollout_rank=0,
        replica_rank=0,
        config=SimpleNamespace(
            checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1)
        ),
        _execute_method=fail_update,
    )

    with pytest.raises(RuntimeError, match="worker update failed"):
        asyncio.run(speco_vllm_update_draft_weights(adapter, {"weight": object()}))

    assert calls == ["abort_all_requests"]


@pytest.mark.parametrize("method", [None, "draft_opd", "spec_opd"])
def test_vllm_draft_update_pauses_flushes_and_resumes_after_commit(monkeypatch, method) -> None:
    from contextlib import nullcontext

    import verl_speco.integration.vllm_runtime as runtime

    calls = []

    async def call_server(_adapter, method_name, *args, **kwargs):
        calls.append((method_name, args, kwargs))

    async def finish_update():
        calls.append(("finish_update", (), {}))

    async def execute_method(method_name, **kwargs):
        calls.append((method_name, (), kwargs))
        return finish_update()

    class Sender:
        def __init__(self, **kwargs):
            del kwargs

        async def async_send_weights(self, weights):
            del weights
            calls.append(("send_weights", (), {}))

    sender_module = types.ModuleType(
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    )
    sender_module.BucketedWeightSender = Sender
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer",
        sender_module,
    )
    monkeypatch.setattr(runtime, "_maybe_call_vllm_server_method", call_server)
    monkeypatch.setattr(
        runtime,
        "_load_env_drafter_config",
        lambda: {
            "training": {
                "drafter_opd": {"enable": method == "draft_opd"},
                "specopd": {"enable": method == "spec_opd"},
                "draft_update_pause_generation": True,
                "draft_update_flush_before": True,
                "draft_update_flush_after": True,
            }
        },
    )
    monkeypatch.setattr(
        runtime, "_resolve_vllm_draft_update_use_shm", lambda *args: False
    )
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: False
    )
    monkeypatch.setattr(runtime, "_ipc_safe_allocator", lambda enabled: nullcontext())
    adapter = SimpleNamespace(
        rollout_rank=0,
        replica_rank=0,
        zmq_handle="ipc:///tmp/weights",
        config=SimpleNamespace(
            checkpoint_engine=SimpleNamespace(update_weights_bucket_megabytes=1)
        ),
        _execute_method=execute_method,
    )

    asyncio.run(
        speco_vllm_update_draft_weights(adapter, {"weight": object()}, global_steps=9)
    )

    expected = [
        "abort_all_requests",
        "update_draft_weights_from_ipc",
        "send_weights",
        "finish_update",
        "clear_kv_cache",
        "resume_generation",
    ]
    if method != "spec_opd":
        expected.insert(-1, "set_global_steps")
    assert [name for name, *_ in calls] == expected
    assert calls[0][2] == {"reset_prefix_cache": True}
    if method != "spec_opd":
        assert calls[-2][1] == (9,)


def test_draft_shm_ack_surfaces_receiver_failure_and_times_out(monkeypatch) -> None:
    from concurrent.futures import Future

    zmq = pytest.importorskip("zmq")
    from verl_speco.integration.vllm_runtime import _DraftShmAckSocket

    class Socket:
        attempts = 0

        def poll(self, timeout, events):
            assert 0 < timeout <= 1000 and events == zmq.POLLIN
            return True

        def recv(self, flags):
            assert flags & zmq.NOBLOCK
            self.attempts += 1
            if self.attempts == 1:
                raise zmq.Again()
            return b"ack"

    current_time = [0]
    monkeypatch.setattr(vllm_runtime.time, "monotonic", lambda: current_time[0])
    socket = _DraftShmAckSocket(Socket(), None, "draft", 180)
    current_time[0] = 500
    assert socket.recv() == b"ack"
    receiver = Future()
    receiver.set_exception(RuntimeError("receiver failed"))
    with pytest.raises(RuntimeError, match="receiver failed"):
        _DraftShmAckSocket(Socket(), receiver, "draft", 180).recv()

    bounded = _DraftShmAckSocket(Socket(), None, "draft", 180, send_deadline=600)
    assert bounded.recv() == b"ack"
    current_time[0] = 601
    with pytest.raises(TimeoutError, match="SHM ACK timed out for draft"):
        bounded.recv()

    waiting = _DraftShmAckSocket(Socket(), Future(), "draft", 180)
    timestamps = iter((500, 680))
    monkeypatch.setattr(vllm_runtime.time, "monotonic", lambda: next(timestamps))
    with pytest.raises(TimeoutError, match="SHM ACK timed out for draft"):
        waiting.recv()


@pytest.mark.parametrize("registers_confidence_head", [True, False])
def test_vllm_draft_ipc_streams_buckets_without_cloning(
    monkeypatch, caplog, registers_confidence_head
) -> None:
    import verl_speco.integration.vllm_runtime as runtime

    cache_events = []

    class FakeTensor:
        def __init__(self, value):
            self.value = value

        def numel(self):
            return 1

        def element_size(self):
            return 4

        def detach(self):
            raise AssertionError(
                "streamed draft updates must not detach bucket tensors"
            )

        def clone(self):
            raise AssertionError("streamed draft updates must not clone bucket tensors")

    class InnerModel:
        def __init__(self):
            self.loaded = []
            self.rebuilds = 0
            self.param_names = ["fc.weight", "layers.0.norm.weight"]
            if registers_confidence_head:
                self.param_names.append("confidence_head.proj.weight")

        def named_parameters(self):
            return [(name, None) for name in self.param_names]

        def named_buffers(self):
            return []

        def load_weights(self, weights):
            materialized = list(weights)
            for name, _ in materialized:
                if name not in self.param_names:
                    raise KeyError(name)
            self.loaded.append([(name, tensor.value) for name, tensor in materialized])
            return {name for name, _ in materialized}

        def _build_fused_kv_buffers(self):
            cache_events.append("rebuild")
            self.rebuilds += 1

    first_tensor = FakeTensor("first")
    second_tensor = FakeTensor("second")
    confidence_tensor = FakeTensor("confidence")

    class FakeReceiver:
        def __init__(self, *, zmq_handle, device, use_shm):
            assert zmq_handle == "ipc://draft"
            assert device == "npu:0"
            assert use_shm is True

        def receive_weights(self, on_bucket_received):
            on_bucket_received([("model.fc.weight", first_tensor)], False)
            first_tensor.value = "overwritten"
            on_bucket_received(
                [
                    ("_orig_mod.model.midlayer.norm.weight", second_tensor),
                    ("model.confidence_head.proj.weight", confidence_tensor),
                ],
                True,
            )

    receiver_module = types.ModuleType(
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    )
    receiver_module.BucketedWeightReceiver = FakeReceiver
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer",
        receiver_module,
    )
    platform_module = types.ModuleType("vllm.platforms")
    platform_module.current_platform = SimpleNamespace(device_type="npu")
    monkeypatch.setitem(sys.modules, "vllm.platforms", platform_module)
    fake_torch = types.ModuleType("torch")
    fake_torch.npu = SimpleNamespace(
        synchronize=lambda: cache_events.append("synchronize"),
        empty_cache=lambda: cache_events.append("empty_cache"),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_rebuild_ipc", lambda: False
    )
    monkeypatch.setattr(
        runtime, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: False
    )
    monkeypatch.setattr(runtime, "trim_process_host_memory", lambda: None)

    inner_model = InnerModel()
    draft_model = SimpleNamespace(
        model=inner_model,
        named_parameters=lambda: [],
    )
    extension = SpecoVLLMColocateWorkerExtension()
    extension.device = "npu:0"
    extension._get_speco_draft_zmq_handle = lambda: "ipc://draft"
    extension._speco_resolve_draft_model = lambda: (draft_model, None)
    extension._speco_draft_method = lambda: "dspark"
    extension._speco_diag_draft_state = lambda *_args, **_kwargs: None
    extension._speco_resolve_draft_proposer = lambda: None

    monkeypatch.delenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR", raising=False)
    extension.model_runner = SimpleNamespace()
    result = extension.update_draft_weights_from_ipc(use_shm=True)
    assert extension.model_runner._speco_online_draft_revision == 1

    second_bucket = [("layers.0.norm.weight", "second")]
    if registers_confidence_head:
        second_bucket.append(("confidence_head.proj.weight", "confidence"))
    assert result == {"loaded_params": len(second_bucket) + 1, "has_draft_model": True}
    assert inner_model.loaded == [[("fc.weight", "first")], second_bucket]
    skip_logged = "does not register 1 inference-only drafter param" in caplog.text
    assert skip_logged is not registers_confidence_head
    assert f"payload_bytes={(len(second_bucket) + 1) * 4}" in caplog.text
    assert "receive_s=" in caplog.text and "callback_submit_s=" in caplog.text
    assert inner_model.rebuilds == 1
    assert extension._speco_draft_runtime_revision == 1
    assert cache_events == ["rebuild", "synchronize", "empty_cache"]


def test_vllm_fullgraph_storage_guard_allows_in_place_weight_update() -> None:
    class Parameter:
        shape = (3, 4)
        dtype = "bf16"
        device = "npu:0"

        def data_ptr(self):
            return 1234

        def stride(self):
            return (4, 1)

    parameter = Parameter()
    model = SimpleNamespace(named_parameters=lambda: [("weight", parameter)])
    before = SpecoVLLMColocateWorkerExtension._speco_parameter_storage_signatures(model)

    SpecoVLLMColocateWorkerExtension._speco_assert_parameter_storage_unchanged(
        model, before
    )


def test_vllm_fullgraph_storage_guard_rejects_parameter_replacement() -> None:
    class Parameter:
        shape = (3, 4)
        dtype = "bf16"
        device = "npu:0"

        def __init__(self, pointer):
            self.pointer = pointer

        def data_ptr(self):
            return self.pointer

        def stride(self):
            return (4, 1)

    holder = {"parameter": Parameter(1234)}
    model = SimpleNamespace(named_parameters=lambda: [("weight", holder["parameter"])])
    before = SpecoVLLMColocateWorkerExtension._speco_parameter_storage_signatures(model)
    holder["parameter"] = Parameter(5678)

    with pytest.raises(RuntimeError, match="replaced Parameter storage"):
        SpecoVLLMColocateWorkerExtension._speco_assert_parameter_storage_unchanged(
            model, before
        )


def test_vllm_fullgraph_metadata_refresh_preserves_captured_storage() -> None:
    class Buffer:
        shape = (2, 3)
        dtype = "bf16"
        device = "npu:0"

        def __init__(self, pointer, value):
            self.pointer = pointer
            self.value = value

        def copy_(self, other, non_blocking):
            assert non_blocking is False
            self.value = other.value
            return self

    old_kv = Buffer(100, 1.0)
    old_norm_0 = Buffer(200, 2.0)
    old_norm_1 = Buffer(201, 2.5)
    old_norm = [old_norm_0, old_norm_1]
    inner = SimpleNamespace(
        _fused_kv_weight=old_kv,
        _fused_kv_bias=None,
        _k_norm_weights=old_norm,
    )

    def rebuild():
        inner._fused_kv_weight = Buffer(300, 3.0)
        inner._fused_kv_bias = None
        inner._k_norm_weights = [Buffer(400, 4.0), Buffer(401, 4.5)]

    inner._build_fused_kv_buffers = rebuild

    SpecoVLLMColocateWorkerExtension._speco_rebuild_draft_metadata_buffers(
        SimpleNamespace(model=inner)
    )

    assert inner._fused_kv_weight is old_kv
    assert inner._fused_kv_weight.value == 3.0
    assert inner._k_norm_weights is old_norm
    assert inner._k_norm_weights[0] is old_norm_0
    assert inner._k_norm_weights[1] is old_norm_1
    assert inner._k_norm_weights[0].value == 4.0
    assert inner._k_norm_weights[1].value == 4.5


def test_vllm_fullgraph_metadata_refresh_supports_inference_buffers() -> None:
    torch = pytest.importorskip("torch")

    with torch.inference_mode():
        old_kv = torch.zeros((2, 3))
        old_norm = [torch.zeros((2, 3))]
    inner = SimpleNamespace(
        _fused_kv_weight=old_kv,
        _fused_kv_bias=None,
        _k_norm_weights=old_norm,
    )

    def rebuild() -> None:
        with torch.inference_mode():
            inner._fused_kv_weight = torch.full((2, 3), 3.0)
            inner._fused_kv_bias = None
            inner._k_norm_weights = [torch.full((2, 3), 4.0)]

    inner._build_fused_kv_buffers = rebuild

    SpecoVLLMColocateWorkerExtension._speco_rebuild_draft_metadata_buffers(
        SimpleNamespace(model=inner)
    )

    assert inner._fused_kv_weight is old_kv
    assert inner._k_norm_weights is old_norm
    assert torch.allclose(old_kv, torch.full((2, 3), 3.0))
    assert torch.allclose(old_norm[0], torch.full((2, 3), 4.0))


def test_vllm_fullgraph_metadata_refresh_rejects_sequence_length_change() -> None:
    class Buffer:
        shape = (2, 3)
        dtype = "bf16"
        device = "npu:0"

        def copy_(self, other, non_blocking):
            del other
            assert non_blocking is False
            return self

    inner = SimpleNamespace(
        _fused_kv_weight=Buffer(),
        _fused_kv_bias=None,
        _k_norm_weights=[Buffer()],
    )

    def rebuild():
        inner._fused_kv_weight = Buffer()
        inner._fused_kv_bias = None
        inner._k_norm_weights = [Buffer(), Buffer()]

    inner._build_fused_kv_buffers = rebuild

    with pytest.raises(
        RuntimeError,
        match=r"sequence length for _k_norm_weights: old=1, new=2",
    ):
        SpecoVLLMColocateWorkerExtension._speco_rebuild_draft_metadata_buffers(
            SimpleNamespace(model=inner)
        )


def test_vllm_dspark_target_sync_updates_only_outer_lm_head() -> None:
    class Weight:
        shape = (4, 3)
        device = "npu:0"
        dtype = "bf16"

        def __init__(self, value):
            self.value = value

        def to(self, *, device, dtype):
            assert device == self.device
            assert dtype == self.dtype
            return self

        def copy_(self, other, non_blocking):
            assert non_blocking is False
            self.value = other.value
            return self

    draft = SimpleNamespace(
        model=SimpleNamespace(online=Weight(7.0)),
        lm_head=SimpleNamespace(weight=Weight(0.0)),
    )
    target = SimpleNamespace(lm_head=SimpleNamespace(weight=Weight(5.0)))
    proposer = SimpleNamespace(
        model=draft,
        speculative_config=SimpleNamespace(method="dspark"),
    )
    extension = SpecoVLLMColocateWorkerExtension()
    extension.model_runner = SimpleNamespace(
        speculator=proposer,
        get_model=lambda: target,
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    online_before = draft.model.online.value

    try:
        assert extension._speco_sync_dspark_lm_head_from_target() == 1
    finally:
        monkeypatch.undo()
    assert draft.lm_head.weight.value == target.lm_head.weight.value
    assert draft.model.online.value == online_before


@pytest.mark.parametrize(
    ("offsets", "valid", "error"),
    [
        ([2, -1], True, None),
        ([-1, 2], False, "outside the target vocabulary"),
        ([2, 3], False, "outside the target vocabulary"),
        ([1, 0], False, "multiple draft tokens"),
    ],
)
def test_vllm_fixed_dspark_head_checks_target_vocabulary(
    monkeypatch, offsets, valid, error
):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        vllm_runtime, "_load_env_drafter_config", lambda: {"enable_drafter_training": False}
    )
    weight = torch.ones(2, 3)
    draft = SimpleNamespace(
        lm_head=SimpleNamespace(weight=weight),
        config=SimpleNamespace(draft_vocab_size=2),
        target_vocab_size=4,
        has_own_lm_head=True,
        draft_id_to_target_id=torch.tensor(offsets),
    )
    target = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.zeros(4, 3)))
    extension = SpecoVLLMColocateWorkerExtension()
    extension._speco_is_dspark_algorithm = lambda: True
    extension._speco_resolve_target_model = lambda: target
    extension._speco_resolve_draft_model = lambda: (draft, None)

    if valid:
        assert extension._speco_sync_dspark_lm_head_from_target() == 0
    else:
        with pytest.raises(RuntimeError, match=error):
            extension._speco_sync_dspark_lm_head_from_target()
    torch.testing.assert_close(weight, torch.ones_like(weight))


def test_vllm_target_sync_source_never_reloads_draft_checkpoint() -> None:
    source = getsource(SpecoVLLMColocateWorkerExtension.update_weights_from_ipc)

    assert "_speco_reload_draft_from_checkpoint" not in source
    assert "_speco_sync_dspark_lm_head_from_target" in source


def test_vllm_draft_loader_rejects_partial_online_update() -> None:
    requested = ["layers.0.self_attn.q_proj.weight", "norm.weight"]

    with pytest.raises(RuntimeError, match="complete online update"):
        SpecoVLLMColocateWorkerExtension._speco_validate_loaded_draft_weights(
            requested,
            {"layers.0.self_attn.qkv_proj.weight"},
            draft_method="dspark",
        )


@pytest.mark.parametrize("serialized", [False, True])
def test_ipc_cpu_handle_does_not_remap_cuda_device_slot(serialized):
    torch = pytest.importorskip("torch")
    from torch.multiprocessing.reductions import reduce_tensor

    source = torch.arange(12).reshape(3, 4)
    func, args = reduce_tensor(source)
    assert len(args) == 3
    rebuilt = vllm_runtime._speco_rebuild_ipc_compat(
        ("rebuild_tensor" if serialized else func, args), 2
    )
    assert rebuilt.device.type == "cpu"
    torch.testing.assert_close(rebuilt, source, rtol=0, atol=0)


def test_ipc_cuda_handle_only_remaps_storage_device(monkeypatch):
    pytest.importorskip("torch")
    from torch.multiprocessing import reductions

    def rebuild(*args):
        return args

    monkeypatch.setattr(reductions, "rebuild_cuda_tensor", rebuild)
    args = tuple(range(15))
    result = vllm_runtime._speco_rebuild_ipc_compat(("rebuild_cuda_tensor", args), 2)
    assert result == args[:6] + (2,) + args[7:]
    assert args == tuple(range(15))
    with pytest.raises(ValueError, match="CUDA IPC"):
        vllm_runtime._speco_rebuild_ipc_compat((rebuild, (1, 2, 3)), 2)


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("device_id", [None, 0, 2])
def test_ipc_npu_handle_remaps_only_receiver_device(monkeypatch, serialized, device_id):
    import sys
    from types import ModuleType

    pytest.importorskip("torch")

    def rebuild_npu_tensor(*args):
        return args

    rebuild_npu_tensor.__module__ = "torch_npu.multiprocessing.reductions"
    module = ModuleType("torch_npu.multiprocessing.reductions")
    module.rebuild_npu_tensor = rebuild_npu_tensor
    package = ModuleType("torch_npu.multiprocessing")
    package.reductions = module
    monkeypatch.setitem(sys.modules, "torch_npu.multiprocessing", package)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    func = module.__name__ + ".rebuild_npu_tensor" if serialized else rebuild_npu_tensor
    args = tuple(range(15))
    result = vllm_runtime._speco_rebuild_ipc_compat((func, args), device_id)
    expected = args if device_id is None else args[:6] + (device_id,) + args[7:]
    assert result == expected
    assert args == tuple(range(15))
    if device_id is not None:
        with pytest.raises(ValueError, match="NPU IPC"):
            vllm_runtime._speco_rebuild_ipc_compat((func, (1, 2, 3)), device_id)


def test_reinstall_bridge_refreshes_config_after_early_install(monkeypatch):
    class Server:
        async def launch_server(self):
            pass

        async def run_server(self, args):
            pass

        async def generate(self):
            pass

    upstream = types.ModuleType("verl.workers.rollout.vllm_rollout.vllm_async_server")
    upstream.vLLMHttpServer = Server
    upstream.vLLMReplica = type("Replica", (), {})
    modules = {
        "ray": types.ModuleType("ray"),
        "verl": types.ModuleType("verl"),
        "verl.workers": types.ModuleType("verl.workers"),
        "verl.workers.rollout": types.ModuleType("verl.workers.rollout"),
        "verl.workers.rollout.replica": types.ModuleType("verl.workers.rollout.replica"),
        "verl.workers.rollout.vllm_rollout": types.ModuleType("verl.workers.rollout.vllm_rollout"),
        upstream.__name__: upstream,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name and name.rsplit(".", 1)[0] in modules:
            setattr(modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], module)
    monkeypatch.setattr(vllm_runtime, "install_vllm_runtime_observability", lambda: None)
    monkeypatch.setattr(vllm_runtime, "patch_vllm_server_adapter_update", lambda: None)
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    assert vllm_runtime.install_upstream_vllm_runtime_bridge()
    server = upstream.vLLMHttpServer
    assert server._speco_drafter_config_env is None
    payload = json.dumps(_drafter(training={"drafter_opd": {"enable": True, "method": "draft_opd"}}))
    monkeypatch.setenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, payload)
    assert vllm_runtime.install_upstream_vllm_runtime_bridge()
    assert upstream.vLLMHttpServer is server
    assert server._speco_drafter_config_env == payload



def test_http_bridge_survives_cloudpickle_fresh_import(tmp_path, monkeypatch):
    import importlib.util
    import os
    import subprocess
    cloudpickle = pytest.importorskip("cloudpickle")
    module_name = "speco_fresh_http_probe"
    source = tmp_path / (module_name + ".py")
    source.write_text('class Upstream:\n    async def generate(self): return "native"\n    async def launch_server(self): return "native-launch"\n    async def run_server(self, args): return None\n', encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_name, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    native = module.Upstream.generate

    async def patched(self):
        return "bridge:" + await native(self)

    module.Upstream.generate = patched
    module.Upstream._speco_vllm_http_methods_patched = True
    cls = vllm_runtime._build_speco_vllm_http_server_class(SimpleNamespace(vLLMHttpServer=module.Upstream))
    payload = tmp_path / "server.pickle"
    payload.write_bytes(cloudpickle.dumps(cls))
    code = ('import asyncio,cloudpickle,sys; import speco_fresh_http_probe as m; '
            'c=cloudpickle.loads(open(sys.argv[1],"rb").read()); '
            'print(asyncio.run(m.Upstream().generate())); print(asyncio.run(c().generate()))')
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")])}
    result = subprocess.run([sys.executable, "-c", code, str(payload)], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-2:] == ["native", "bridge:native"]


@pytest.mark.parametrize("snapshot_fails", [False, True])
def test_performance_snapshot_runs_once_and_cannot_fail_generation(
    monkeypatch, snapshot_fails
):
    from verl_speco.integration import rollout_performance as perf
    from verl_speco.integration import generation_diagnostics as diagnostics

    monkeypatch.setenv("VERL_SPECO_DIAGNOSTIC_ROLLOUT_PERF", "true")
    monkeypatch.setattr(vllm_runtime, "_load_env_drafter_config", lambda: _drafter())
    monkeypatch.setattr(perf, "safe_runtime_snapshot", lambda *args: {})
    monkeypatch.setattr(diagnostics, "emit_summary", lambda *args, **kwargs: None)
    calls = []

    class Upstream:
        async def generate(self, request_id):
            return SimpleNamespace(extra_fields={}, request_id=request_id)

    class Server(_SpecoVLLMHttpServerMixin, Upstream):
        async def collective_rpc(self, method):
            calls.append(method)
            await asyncio.sleep(0)
            if snapshot_fails:
                raise RuntimeError("diagnostic unavailable")
            return [{"kv_cache_config": {"num_blocks": 10}}]

    async def run():
        server = Server()
        outputs = await asyncio.gather(server.generate("a"), server.generate("b"))
        assert [result.request_id for result in outputs] == ["a", "b"]
        await server.generate("c")

    asyncio.run(run())
    assert calls == ["speco_performance_snapshot"]


def test_capture_config_survives_filtered_server_without_idle_bus(monkeypatch):
    monkeypatch.delenv(vllm_runtime.SPECO_DRAFTER_CONFIG_ENV, raising=False)
    full = _drafter(
        training={
            "collect_hidden_states_from_vllm": True,
            "hidden_state_window_tokens_per_sample": 32,
        }
    )
    resolved, _ = _ensure_vllm_server_drafter_env(
        {"rollout": {"drafter": _drafter(training={})}}, json.dumps(full)
    )
    assert resolved["training"]["collect_hidden_states_from_vllm"] is True
    assert resolved["training"]["hidden_state_window_tokens_per_sample"] == 32
    assert (
        vllm_runtime._load_env_drafter_config()["training"][
            "collect_hidden_states_from_vllm"
        ]
        is True
    )


def test_capture_freeze_control_does_not_mutate_serving_versions():
    import asyncio
    from types import SimpleNamespace

    server = SimpleNamespace(global_steps=7, _speco_serving_drafter_revision=3)

    async def run():
        control = (
            vllm_runtime._SpecoVLLMHttpServerMixin.speco_set_rollout_capture_allowed
        )
        assert await control(server, False) == {"capture_allowed": False}
        assert server._speco_rollout_capture_allowed is False
        assert await control(server, True) == {"capture_allowed": True}
        assert server._speco_rollout_capture_allowed is True

    asyncio.run(run())
    assert server.global_steps == 7
    assert server._speco_serving_drafter_revision == 3
