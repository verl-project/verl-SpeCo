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

import asyncio
import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import verl_speco.integration.sglang_runtime as sglang_runtime

from verl_speco.integration.sglang_adapter import (
    DFLASH_RETURN_AUX_HIDDEN_PARAM,
    DRAFTER_RAW_TOP_LOGPROBS_PARAM,
    DRAFTER_RETURN_LAST_HIDDEN_PARAM,
    SGLangSpecoPatchConfig,
    bucket_drafter_samples_by_replica,
    build_hidden_state_request_params,
    install_sglang_speco_patches,
    speco_step_matches_interval,
)
from verl_speco.integration.sglang_runtime import (
    _SpecoSGLangHttpServerMixin,
    _rollout_idle_event_bus_name,
    _rollout_idle_worker_id_for_replica,
    attach_update_draft_weights_to_rollout,
    speco_update_draft_weights,
)


@pytest.mark.parametrize(
    ("step", "interval", "expected"),
    [
        (None, 5, False),
        (0, 5, False),
        (4, 5, False),
        (5, 5, True),
        (10, 5, True),
        (5, 0, False),
    ],
)
def test_interval_gate(step, interval, expected) -> None:
    assert speco_step_matches_interval(step, interval) is expected


@pytest.mark.parametrize(
    "config,version,unsupported",
    [
        ({}, "0.5.10", None),
        ({"num_aux_hidden_states": 2, "norm_before_fc": False, "fc_norm": False, "norm_output": False,
          "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.5.10", "num_aux_hidden_states"),
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.5.11", "num_aux_hidden_states"),
        ({"eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}}, "0.5.12", None),
        ({"num_aux_hidden_states": 2, "eagle_config": {"use_aux_hidden_state": False}},
         "0.5.11", "num_aux_hidden_states"),
        ({"norm_before_fc": True, "eagle_config": {"eagle_aux_hidden_state_layer_ids": [1, 4]}},
         "0.5.12", "norm_before_fc"),
        ({"norm_output": True}, "0.5.10", "norm_output"),
        ({"norm_output": True}, "0.5.11", "norm_output"),
        ({"use_aux_norm": True}, "0.5.11", None),
        ({"use_aux_norm": True}, "0.5.12", "use_aux_norm"),
        ({"use_aux_norm": True, "fc_norm": False, "norm_output": True}, "0.5.17", "use_aux_norm"),
        ({"use_aux_norm": True, "fc_norm": True}, "0.5.17", None),
        ({"fc_norm": True}, "0.5.11", "fc_norm"),
        ({"fc_norm": True}, "0.5.12", None),
        ({"norm_before_fc": True, "hidden_size": 8, "num_aux_hidden_states": 1}, "0.5.17", "equal"),
        ({"fc_norm": True, "hidden_size": 8, "target_hidden_size": 4, "num_aux_hidden_states": 2},
         "0.5.17", "equal"),
        ({"norm_before_fc": True, "hidden_size": 8, "target_hidden_size": 4, "num_aux_hidden_states": 3},
         "0.5.17", None),
        ({"norm_output": True, "hidden_size": 8, "num_aux_hidden_states": 1}, "0.5.17", "equal"),
        ({"hidden_size": 8, "num_aux_hidden_states": 1}, "0.5.17", "equal"),
        ({"hidden_size": 8, "num_aux_hidden_states": 1, "eagle_config": {"use_aux_hidden_state": False}},
         "0.5.17", None),
        ({"norm_output": True, "hidden_size": 8, "num_aux_hidden_states": 3}, "0.5.12", None),
        ({"norm_output": True}, "0.5.12", None),
        ({"norm_before_fc": True}, "0.5.10", "norm_before_fc"),
        ({"eagle_config": {"norm_before_fc": True}}, "0.5.16", "norm_before_fc"),
        ({"norm_before_fc": True, "norm_output": True}, "0.5.12", "norm_before_fc"),
        ({"norm_before_fc": True, "eagle_config": {"norm_before_fc": False}}, "0.5.10", None),
        ({"norm_before_fc": True, "norm_output": True}, "0.5.17", None),
    ],
)
def test_online_eagle3_sglang_norm_support(tmp_path, monkeypatch, config, version, unsupported):
    monkeypatch.setattr("importlib.metadata.version", lambda name: {"sglang": version}[name])
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    drafter = {
        "enable": True,
        "enable_drafter_training": True,
        "model_path": str(tmp_path),
        "speculative_algorithm": "EAGLE3",
    }
    fields = {"speculative_draft_model_path"}
    for enabled, mode in [(True, "online"), (False, "online"), (True, " OFFLINE "), (True, " Collect_Only ")]:
        drafter["enable_drafter_training"] = enabled
        drafter["training"] = {"mode": mode}
        error = unsupported
        if enabled and mode == "online" and config.get("eagle_config", {}).get("use_aux_hidden_state") is False:
            # Rollout alone can omit the projection. The trainer always publishes it.
            error = "use_aux_hidden_state"
        if config.get("use_aux_norm") and not config.get("fc_norm") and (not enabled or mode != "online"):
            # Without co-training, only the engine needs to understand the alias.
            error = "use_aux_norm" if version == "0.5.11" else None
        with pytest.raises(ValueError, match=error) if error else nullcontext():
            sglang_runtime._server_args_overrides_from_drafter(drafter, fields)


def test_sglang_single_layer_scratch_matches_export(tmp_path, monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.5.12")
    path = tmp_path / "draft"
    training = {"eagle3_target_layer_ids": [1]}
    drafter = dict(enable=True, enable_drafter_training=True, training=training,
                   model_path=str(path), speculative_algorithm="EAGLE3")
    fields = {"speculative_draft_model_path"}
    with pytest.raises(ValueError, match="skips the input projection"):
        sglang_runtime._server_args_overrides_from_drafter(drafter, fields)
    training["eagle3_target_layer_ids"] = [1, 2, 3]
    sglang_runtime._server_args_overrides_from_drafter(drafter, fields)
    path.mkdir()
    for width in (8, 4):
        config = dict(hidden_size=8, target_hidden_size=width, num_aux_hidden_states=1,
                      eagle_config={"eagle_aux_hidden_state_layer_ids": [1]})
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="skips the input projection") if width == 8 else nullcontext():
            sglang_runtime._server_args_overrides_from_drafter(drafter, fields)


def test_online_eagle3_sglang_checks_capture_ids(tmp_path, monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.5.12")
    path = tmp_path / "draft"
    training = {"eagle3_target_layer_ids": [1, 4], "collect_hidden_states_from_old_logprob": True}
    drafter = dict(enable=True, enable_drafter_training=True, training=training,
                   model_path=str(path), speculative_algorithm="EAGLE3")
    fields = {"speculative_draft_model_path"}

    def configure():
        sglang_runtime._server_args_overrides_from_drafter(drafter, fields)

    with pytest.raises(ValueError, match="old-logprob"):
        configure()
    training["eagle3_target_layer_ids"] = None
    configure()
    path.mkdir()
    for ids in ([-8, -3, -1], [1, 1, 7], [7, 4, 1], [1, 4]):
        config = {"eagle_config": {"eagle_aux_hidden_state_layer_ids": ids}}
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="layer IDs"):
            configure()
    training["collect_hidden_states_from_old_logprob"] = False
    configure()


def test_online_eagle3_sglang_checks_decoder_boundary():
    from verl_speco.integration.oldlogprob_layer_ids import (
        assert_sglang_aux_last_layer_norm_safe, resolve_oldlogprob_aux_layer_ids,
    )

    def check(ids, allow=False):
        drafter = dict(speculative_algorithm="EAGLE3", training={"eagle3_target_layer_ids": ids})
        selected = resolve_oldlogprob_aux_layer_ids(
            drafter, target_num_hidden_layers=12, capture_impl="sglang"
        )
        assert selected == ids
        assert_sglang_aux_last_layer_norm_safe(
            selected, 12, collect_from_sgl=True, allow_prenorm_last=allow, eagle3=True
        )

    check([0, 10])
    for allow in (True, False):
        for last in (11, 12):
            with pytest.raises(ValueError, match="last decoder"):
                check([1, last], allow)


def test_hidden_state_request_flags_are_independent() -> None:
    assert build_hidden_state_request_params(return_last_hidden=True) == {
        DRAFTER_RETURN_LAST_HIDDEN_PARAM: True
    }
    assert build_hidden_state_request_params(
        return_dflash_aux_hidden=True, raw_top_logprobs=True
    ) == {
        DFLASH_RETURN_AUX_HIDDEN_PARAM: True,
        DRAFTER_RAW_TOP_LOGPROBS_PARAM: True,
    }


def test_samples_are_routed_to_replica_owner() -> None:
    assert bucket_drafter_samples_by_replica(
        [{"replica_rank": 1, "id": "b"}, {"replica_rank": 0, "id": "a"}], 2
    ) == [[{"replica_rank": 0, "id": "a"}], [{"replica_rank": 1, "id": "b"}]]

    with pytest.raises(ValueError, match="out of range"):
        bucket_drafter_samples_by_replica([{"replica_rank": 2}], 2)


def test_sglang_draft_update_attachment_is_idempotent() -> None:
    rollout = SimpleNamespace()

    assert attach_update_draft_weights_to_rollout(rollout) is rollout
    first = rollout.update_draft_weights
    assert first.__func__ is speco_update_draft_weights
    assert attach_update_draft_weights_to_rollout(rollout).update_draft_weights == first


def test_sglang_patch_install_forwards_config_and_is_repeatable(monkeypatch) -> None:
    calls = []

    fake_patch_module = SimpleNamespace(
        enable_sglang_original_logprob_return=lambda: calls.append(
            ("enable_original", None)
        ),
        install_sglang_verl_patches=lambda **kwargs: calls.append(("install", kwargs)),
    )
    monkeypatch.setitem(
        sys.modules, "verl_speco.integration.sglang_patch", fake_patch_module
    )

    config = SGLangSpecoPatchConfig(
        set_envs_and_config=lambda: None,
        target_weight_loader="target.loader",
        draft_weight_loader="draft.loader",
        patches={"hidden_states_tensor_output"},
    )

    install_sglang_speco_patches(config)
    install_sglang_speco_patches(config)

    install_calls = [payload for name, payload in calls if name == "install"]
    assert len(install_calls) == 2
    assert install_calls[0]["target_weight_loader"] == "target.loader"
    assert install_calls[0]["draft_weight_loader"] == "draft.loader"
    assert install_calls[0]["patches"] == {"hidden_states_tensor_output"}


def test_sglang_rollout_idle_event_config_maps_replica_to_worker() -> None:
    drafter_cfg = {
        "training": {
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {
                    "event_bus_name": "bubble-bus",
                    "training_groups": [["worker-0", "worker-1"]],
                },
            }
        }
    }

    assert _rollout_idle_event_bus_name(drafter_cfg) == "bubble-bus"
    assert _rollout_idle_worker_id_for_replica(drafter_cfg, 1) == "worker-1"


def test_sglang_rollout_idle_event_config_ignores_sync_strategy() -> None:
    drafter_cfg = {
        "training": {
            "scheduler": {
                "execution": {"strategy": "sync"},
                "idle_worker": {"event_bus_name": "bubble-bus"},
            }
        }
    }

    assert _rollout_idle_event_bus_name(drafter_cfg) == ""


def test_sglang_idle_event_waits_for_all_replica_requests(monkeypatch) -> None:
    server = _SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._speco_drafter_config = {
        "training": {
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {"event_bus_name": "bubble-bus"},
            }
        }
    }
    events = []
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}

    async def generate_request(*args, **kwargs):
        del args, kwargs
        request_id = current_request.pop(0)
        await gates[request_id].wait()
        return request_id

    current_request = ["a", "b"]
    server._speco_generate_request = generate_request
    monkeypatch.setattr(
        sglang_runtime,
        "_emit_rollout_idle_worker_event",
        lambda **kwargs: events.append(kwargs["event_type"]) or True,
    )

    async def scenario():
        first = asyncio.create_task(server.generate(None, {}, "a"))
        second = asyncio.create_task(server.generate(None, {}, "b"))
        await asyncio.sleep(0)
        assert events == ["GENERATION_STARTED"]
        gates["a"].set()
        await first
        assert events == ["GENERATION_STARTED"]
        gates["b"].set()
        await second

    asyncio.run(scenario())
    assert events == ["GENERATION_STARTED", "WORKER_IDLE"]


def test_sglang_failed_request_does_not_claim_memory_release(monkeypatch) -> None:
    server = _SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._speco_drafter_config = {
        "training": {
            "scheduler": {
                "execution": {"strategy": "rollout_idle_worker"},
                "idle_worker": {"event_bus_name": "bubble-bus"},
            }
        }
    }
    events = []

    async def fail_request(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("generation failed")

    server._speco_generate_request = fail_request
    monkeypatch.setattr(
        sglang_runtime,
        "_emit_rollout_idle_worker_event",
        lambda **kwargs: events.append(kwargs) or True,
    )

    with pytest.raises(RuntimeError, match="generation failed"):
        asyncio.run(server.generate(None, {}, "request-0"))

    assert events[-1]["event_type"] == "WORKER_IDLE"
    assert events[-1]["memory_released"] is False
    assert events[-1]["release_source"] == "runtime_request_failed"


def test_sglang_runtime_idle_event_does_not_predict_deadline(monkeypatch) -> None:
    payloads = []
    monkeypatch.setattr(
        sglang_runtime,
        "emit_rollout_idle_event",
        lambda _bus, payload: payloads.append(payload) or True,
    )

    emitted = sglang_runtime._emit_rollout_idle_worker_event(
        drafter_cfg={
            "training": {
                "scheduler": {
                    "execution": {"strategy": "rollout_idle_worker"},
                    "idle_worker": {
                        "event_bus_name": "bubble-bus",
                        "initial_batch_estimate_sec": 9.0,
                    },
                }
            }
        },
        replica_rank=0,
        event_type="WORKER_IDLE",
        memory_released=True,
        release_source="runtime_request_complete",
    )

    assert emitted is True
    assert payloads[-1]["must_be_ready_at"] is None


def test_dflash_hidden_collection_requests_aux_hidden_without_raw_topk(
    monkeypatch,
) -> None:
    monkeypatch.setenv("VERL_DRAFTER_RAW_TOP_LOGPROBS", "1")
    server = _SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._drafter_collection_step = None
    server._drafter_collection_samples = 0
    server._drafter_collection_tokens = 0
    server._speco_drafter_config = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": "DFLASH",
        "training": {
            "collect_hidden_states_from_sgl": True,
            "collect_interval_steps": 5,
            "use_logits": False,
            "dflash_max_window": 64,
            "hidden_state_window_mode": "front",
        },
    }

    sampling_params: dict = {}
    should_collect, _, custom_params = server._speco_request_hidden_state_params(
        sampling_params,
        prompt_len=8,
        request_id="req-dflash",
        collection_global_steps=5,
        max_new_tokens=16,
    )

    assert should_collect is True
    assert custom_params[DFLASH_RETURN_AUX_HIDDEN_PARAM] is True
    assert DRAFTER_RETURN_LAST_HIDDEN_PARAM not in custom_params
    assert DRAFTER_RAW_TOP_LOGPROBS_PARAM not in custom_params
    assert sampling_params["custom_params"] == custom_params


def test_eagle3_last_hidden_collection_does_not_request_raw_topk_without_logits(
    monkeypatch,
) -> None:
    monkeypatch.setenv("VERL_DRAFTER_RAW_TOP_LOGPROBS", "1")
    server = _SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._drafter_collection_step = None
    server._drafter_collection_samples = 0
    server._drafter_collection_tokens = 0
    server._speco_drafter_config = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": "EAGLE3",
        "training": {
            "collect_hidden_states_from_sgl": True,
            "collect_interval_steps": 5,
            "use_logits": False,
            "hidden_state_window_mode": "front",
        },
    }

    sampling_params: dict = {}
    should_collect, _, custom_params = server._speco_request_hidden_state_params(
        sampling_params,
        prompt_len=8,
        request_id="req-eagle3",
        collection_global_steps=5,
        max_new_tokens=16,
    )

    assert should_collect is True
    assert custom_params[DRAFTER_RETURN_LAST_HIDDEN_PARAM] is True
    assert DFLASH_RETURN_AUX_HIDDEN_PARAM not in custom_params
    assert DRAFTER_RAW_TOP_LOGPROBS_PARAM not in custom_params
    assert sampling_params["custom_params"] == custom_params


@pytest.mark.parametrize(
    ("algorithm", "expected_param", "other_param"),
    [
        ("EAGLE1", DRAFTER_RETURN_LAST_HIDDEN_PARAM, DFLASH_RETURN_AUX_HIDDEN_PARAM),
        ("EAGLE2", DRAFTER_RETURN_LAST_HIDDEN_PARAM, DFLASH_RETURN_AUX_HIDDEN_PARAM),
        ("EAGLE3", DRAFTER_RETURN_LAST_HIDDEN_PARAM, DFLASH_RETURN_AUX_HIDDEN_PARAM),
        ("PEAGLE", DRAFTER_RETURN_LAST_HIDDEN_PARAM, DFLASH_RETURN_AUX_HIDDEN_PARAM),
        ("DFLASH", DFLASH_RETURN_AUX_HIDDEN_PARAM, DRAFTER_RETURN_LAST_HIDDEN_PARAM),
        ("DFLASH2", DFLASH_RETURN_AUX_HIDDEN_PARAM, DRAFTER_RETURN_LAST_HIDDEN_PARAM),
        ("DSPARK", DFLASH_RETURN_AUX_HIDDEN_PARAM, DRAFTER_RETURN_LAST_HIDDEN_PARAM),
        ("DOMINO", DFLASH_RETURN_AUX_HIDDEN_PARAM, DRAFTER_RETURN_LAST_HIDDEN_PARAM),
    ],
)
def test_every_trainable_drafter_requests_its_hidden_state_layout(
    algorithm, expected_param, other_param
) -> None:
    """Every algorithm speco_worker can train must get its hidden states.

    EAGLE-1/2 and P-EAGLE hard-raise in compute_loss without last_hidden_states,
    and Domino consumes the same aux context layers as DFlash, so none of them
    can be left out of the request gate.
    """
    server = _SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._drafter_collection_step = None
    server._drafter_collection_samples = 0
    server._drafter_collection_tokens = 0
    server._speco_drafter_config = {
        "enable": True,
        "enable_drafter_training": True,
        "speculative_algorithm": algorithm,
        "training": {
            "collect_hidden_states_from_sgl": True,
            "collect_interval_steps": 5,
            "use_logits": False,
            "hidden_state_window_mode": "front",
        },
    }

    sampling_params: dict = {}
    should_collect, _, custom_params = server._speco_request_hidden_state_params(
        sampling_params,
        prompt_len=8,
        request_id=f"req-{algorithm.lower()}",
        collection_global_steps=5,
        max_new_tokens=16,
    )

    assert should_collect is True
    assert custom_params[expected_param] is True
    assert other_param not in custom_params


@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        ("EAGLE1", "1"),
        ("EAGLE2", "1"),
        ("EAGLE3", "1"),
        ("PEAGLE", "1"),
        ("DFLASH", "0"),
        ("DFLASH2", "0"),
        ("DSPARK", "0"),
        ("DOMINO", "0"),
    ],
)
def test_last_hidden_env_follows_the_shared_layout_resolver(
    monkeypatch, algorithm, expected
) -> None:
    from verl_speco.integration.sglang_runtime import _set_sglang_patch_envs

    monkeypatch.delenv("VERL_SGLANG_DRAFTER_RETURN_LAST_HIDDEN", raising=False)
    _set_sglang_patch_envs(
        {
            "enable": True,
            "enable_drafter_training": True,
            "speculative_algorithm": algorithm,
            "training": {
                "collect_hidden_states_from_sgl": True,
                "use_logits": False,
            },
        }
    )

    assert os.environ["VERL_SGLANG_DRAFTER_RETURN_LAST_HIDDEN"] == expected


def test_hidden_state_gates_stay_off_without_drafter_collection() -> None:
    from verl_speco.integration.sglang_runtime import (
        _drafter_uses_dflash_aux_hidden,
        _drafter_uses_eagle_last_hidden,
    )

    for drafter_cfg in (
        {"enable": False, "speculative_algorithm": "EAGLE3", "training": {}},
        {
            "enable": True,
            "enable_drafter_training": False,
            "speculative_algorithm": "DFLASH",
            "training": {"collect_hidden_states_from_sgl": True},
        },
        {
            "enable": True,
            "enable_drafter_training": True,
            "speculative_algorithm": "EAGLE3",
            "training": {"collect_hidden_states_from_sgl": True, "use_logits": True},
        },
    ):
        assert _drafter_uses_eagle_last_hidden(drafter_cfg) is False
        assert _drafter_uses_dflash_aux_hidden(drafter_cfg) is False
