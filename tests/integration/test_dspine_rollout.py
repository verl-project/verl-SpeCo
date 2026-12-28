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
"""CPU contracts for the fixed and online Ascend DSpine rollout paths."""

import asyncio
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from verl_speco.integration import ascend_dspine_update as update
from verl_speco.integration import vllm_runtime as rt


@pytest.fixture
def rollout(tmp_path, monkeypatch):
    checkpoint = {
        "architectures": ["DSpineDraftModel"],
        "block_size": 16,
        "dflash_config": {"selected_prefix_code_bridge": {"enabled": True}},
    }
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    (tmp_path / "model.safetensors").write_bytes(b"mock weights")
    monkeypatch.setattr(rt, "install_upstream_vllm_runtime_bridge", lambda: True)
    monkeypatch.setenv(rt.SPECO_DRAFTER_CONFIG_ENV, "")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    return {
        "name": "vllm",
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "data_parallel_size": 1,
        "dtype": "bfloat16",
        "load_format": "auto",
        "enforce_eager": True,
        "free_cache_engine": False,
        "enable_sleep_mode": False,
        "enable_prefix_caching": False,
        "drafter": {
            "enable": True,
            "speculative_algorithm": "DSPINE",
            "model_path": str(tmp_path),
            "enable_drafter_training": True,
            "rollout": {"spec_verify_tokens": 15},
            "training": {
                "collect_hidden_states_from_old_logprob": True,
                "publish_trainable_only_export": False,
            },
        },
    }


@pytest.mark.parametrize("online", [True, False])
def test_replica_uses_its_own_drafter_mode(rollout, online):
    drafter = rollout["drafter"]
    drafter["enable_drafter_training"] = online
    spec = rt.configure_vllm_runtime_from_config(
        {"actor_rollout_ref": {"rollout": rollout}}
    )
    assert spec == {
        "method": "dflash",
        "model": drafter["model_path"],
        "num_speculative_tokens": 15,
        "draft_sample_method": "greedy",
    }
    key = rt._DSPINE_ROLLOUT_CONFIG_KEY
    snapshot = rollout["engine_kwargs"][key]
    upstream = rt._rollout_config_without_drafter(rollout)
    assert key not in upstream["engine_kwargs"]
    assert "drafter" not in upstream

    class Server:
        _speco_drafter_config_env = "stale"

    ray = NS(remote=lambda cls: NS(options=lambda **kwargs: (cls, kwargs)))
    remote = rt._remote_speco_vllm_http_server(ray, Server, drafter_config_env=snapshot)
    cls, options = remote.options(
        runtime_env={
            "env_vars": {rt.SPECO_DRAFTER_CONFIG_ENV: "stale", "VERL_REPLICA_RANK": "2"}
        }
    )
    env = options["runtime_env"]["env_vars"]
    assert env["VERL_REPLICA_RANK"] == "2"
    assert env[rt.SPECO_DRAFTER_CONFIG_ENV] == cls._speco_drafter_config_env == snapshot
    assert json.loads(snapshot)["enable_drafter_training"] is online
    assert Server._speco_drafter_config_env == "stale"
    stale = {
        "enable_drafter_training": not online,
        "training": {"scheduler": {"idle_worker": {"event_bus_name": "stale"}}},
    }
    rt.set_drafter_config_env(json.dumps(stale))
    restored, source = rt._ensure_vllm_server_drafter_env(upstream, snapshot)
    assert source == "server_class"
    assert restored["enable_drafter_training"] is online


def test_disabling_drafter_clears_reused_server_snapshot(rollout):
    module = NS(vLLMHttpServer=type("Server", (), {}))
    rt.configure_vllm_runtime_from_config({"rollout": rollout})
    module.vLLMHttpServer = rt._build_speco_vllm_http_server_class(module)
    snapshot = module.vLLMHttpServer._speco_drafter_config_env
    assert json.loads(snapshot)["speculative_algorithm"] == "DSPINE"

    disabled = {"name": "vllm", "drafter": {"enable": False}}
    rt.configure_vllm_runtime_from_config({"rollout": disabled})
    server = rt._build_speco_vllm_http_server_class(module)
    restored, _ = rt._ensure_vllm_server_drafter_env(
        {"name": "vllm"}, server._speco_drafter_config_env
    )
    assert not restored.get("enable")
    assert not rt.get_drafter_config_env()


@pytest.mark.parametrize("engine_override", [False, True])
@pytest.mark.parametrize("online", [True, False])
def test_dspine_rejects_quantized_rollout(rollout, engine_override, online):
    drafter = rollout["drafter"]
    drafter["enable_drafter_training"] = online
    if engine_override:
        rollout["engine_kwargs"] = {"vllm": {"quantization": "fp8"}}
    else:
        rollout["quantization"] = "fp8"
    with pytest.raises(ValueError, match="quantization"):
        rt.build_vllm_speculative_config_from_drafter(drafter, rollout)


def test_rejects_unsupported_width_publication_and_engine_overrides(rollout):
    drafter = rollout["drafter"]
    drafter["rollout"]["spec_verify_tokens"] = 16
    with pytest.raises(ValueError, match="spec_verify_tokens=15"):
        rt.build_vllm_speculative_config_from_drafter(drafter, rollout)
    drafter["rollout"]["spec_verify_tokens"] = 15
    drafter["training"]["publish_trainable_only_export"] = True
    with pytest.raises(ValueError, match="full-checkpoint"):
        rt.build_vllm_speculative_config_from_drafter(drafter, rollout)
    drafter["training"]["publish_trainable_only_export"] = False
    rollout["engine_kwargs"] = {"vllm": {"tensor_parallel_size": 2}}
    with pytest.raises(ValueError, match="tensor_model_parallel_size"):
        rt.build_vllm_speculative_config_from_drafter(drafter, rollout)
    rollout["engine_kwargs"] = {
        "vllm": {"speculative_config": {"num_speculative_tokens": 3}}
    }
    with pytest.raises(ValueError, match="override"):
        rt.configure_vllm_runtime_from_config(
            {"actor_rollout_ref": {"rollout": rollout}}
        )


@pytest.mark.parametrize("online", [True, False])
def test_invalid_checkpoint_or_loosely_typed_settings(rollout, tmp_path, online):
    draft = rollout["drafter"]
    draft["enable_drafter_training"] = online
    for obj, key, value in (
        (draft["rollout"], "spec_verify_tokens", 15.0),
        (rollout, "enforce_eager", 1),
        (rollout, "tensor_model_parallel_size", True),
        (rollout, "enable_prefix_caching", 0),
        (draft, "vllm", {"draft_tensor_parallel_size": True}),
        (draft, "vllm", {"enforce_eager": 0}),
    ):
        before = dict(obj)
        obj[key] = value
        with pytest.raises(ValueError, match="DSpine"):
            rt.build_vllm_speculative_config_from_drafter(draft, rollout)
        obj.clear()
        obj.update(before)
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"")
    with pytest.raises(ValueError, match="nonempty"):
        rt.build_vllm_speculative_config_from_drafter(draft, rollout)
    weights.write_bytes(b"mock weights")
    config_file = tmp_path / "config.json"
    bad = json.loads(config_file.read_text())
    bad["dflash_config"]["selected_prefix_code_bridge"] = True
    config_file.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="bridge"):
        rt.build_vllm_speculative_config_from_drafter(draft, rollout)


def test_worker_requires_dspine_publication_protocol(rollout):
    from verl_speco.integration.rollout_publish import DraftWeightPublishMixin

    worker = NS(config={"rollout": rollout}, rollout=NS())
    attach = DraftWeightPublishMixin._attach_update_draft_weights_to_rollout
    attach(worker)
    attach(worker)
    assert (
        worker.rollout.update_draft_weights.__func__
        is rt.speco_vllm_update_draft_weights
    )
    worker.rollout.update_draft_weights = AsyncMock()
    with pytest.raises(RuntimeError, match="compatibility updater"):
        attach(worker)


def test_kv_receipt_survives_upstream_bridge(rollout):
    class Server:
        async def generate(self):
            pass

        launch_server = run_server = generate

        async def clear_kv_cache(self, *, result="upstream"):
            return result

    rt._patch_upstream_vllm_http_server_methods(Server)
    server = Server()
    assert asyncio.run(server.clear_kv_cache()) == "upstream"
    server.rollout_mode = NS(value="hybrid")
    rt._configure_initial_weights(server, rollout["drafter"])
    assert not server._speco_initial_draft_weights_required
    server.engine = NS(reset_prefix_cache=AsyncMock(return_value=None))
    with pytest.raises(RuntimeError, match="KV cache reset failed"):
        asyncio.run(server.clear_kv_cache())
    server.engine.reset_prefix_cache.return_value = True
    assert asyncio.run(server.speco_dspine_reset_kv_cache()) is True
    server.engine.reset_prefix_cache.assert_called_with(reset_connector=True)
    rt._configure_initial_weights(server, {"enable": False})
    assert asyncio.run(server.clear_kv_cache(result="target")) == "target"


def test_check_receiver_fails_closed(monkeypatch, rollout):
    drafter = rollout["drafter"]
    worker = NS(_get_speco_draft_zmq_handle=lambda: "worker.sock")
    check = rt.SpecoVLLMColocateWorkerExtension.speco_check_dspine_online_receiver
    monkeypatch.setattr(rt, "_load_env_drafter_config", lambda: drafter)
    monkeypatch.setenv("VERL_REPLICA_RANK", "1")
    with pytest.raises(RuntimeError, match="reached replica 1"):
        check(worker, expected_replica_rank=0)
    with pytest.raises(RuntimeError, match="different SHM"):
        check(worker, expected_draft_socket="other.sock")
    drafter["enable_drafter_training"] = False
    with pytest.raises(RuntimeError, match="Fixed DSpine"):
        check(worker, require_training=True)
    del drafter["enable_drafter_training"]
    with pytest.raises(RuntimeError, match="Missing DSpine"):
        check(worker)


def test_publication_copies_reused_shm_and_commits_only_after_rebuild():
    torch = pytest.importorskip("torch")
    weights = {}
    proposer = NS()
    proj = NS(weight=torch.zeros(1), bias=torch.zeros(1))
    draft = NS(
        model=NS(
            selected_prefix_bridge=NS(gate=proj, prev=proj, predecessor_gate=proj)
        ),
        load_weights=Mock(side_effect=weights.update),
        build_dspine_serial_tables=Mock(),
    )

    def receive(on_bucket_received):
        shared = torch.ones(1)
        on_bucket_received([("selected_prefix_bridge.gate.bias", shared)])
        on_bucket_received([("other", shared.fill_(2))], True)
        shared.zero_()

    def install(step):
        return update.install_online_weights(
            proposer, draft, NS(receive_weights=receive), step, lambda: None
        )

    assert install(3) == {"revision": 1, "publish_step": 3, "loaded_params": 2}
    assert [t.item() for t in weights.values()] == [1, 2]
    draft.load_weights.assert_called_once()
    draft.build_dspine_serial_tables.assert_called_once()
    draft.build_dspine_serial_tables.side_effect = ValueError("bad table")
    with pytest.raises(ValueError, match="bad table"):
        install(4)
    assert proposer._speco_publish_failed
    assert draft._speco_dspine_published_revision == 1
    assert draft._speco_dspine_publish_step == 3


def test_no_empty_or_fixed_publication(rollout, monkeypatch):
    torch = pytest.importorskip("torch")
    drafter = rollout["drafter"]
    monkeypatch.setattr(rt, "_load_env_drafter_config", lambda: drafter)
    with pytest.raises(ValueError, match="Empty DSpine"):
        asyncio.run(rt.speco_vllm_update_draft_weights(NS(), {}, global_steps=1))
    drafter["enable_drafter_training"] = False
    with pytest.raises(RuntimeError, match="Fixed DSpine"):
        asyncio.run(
            rt.speco_vllm_update_draft_weights(
                NS(), {"tensor": torch.ones(1)}, global_steps=1
            )
        )


@pytest.mark.parametrize(
    "bad_field",
    [{"publish_step": True}, {"revision": -1}, {"loaded_params": True}],
)
def test_commit_rejects_invalid_counters(bad_field):
    receipt = {"publish_step": 1, "revision": 1, "loaded_params": 1, **bad_field}
    with pytest.raises(RuntimeError, match="acknowledgement"):
        update.validate_receipt([receipt], publish_step=1, tensor_count=1)


@pytest.mark.parametrize("failure", ["before", "after", "commit", "send", None])
@pytest.mark.parametrize("ack_timeout", [None, 17])
def test_publisher_resumes_only_after_commit(
    rollout, monkeypatch, failure, ack_timeout
):
    torch = pytest.importorskip("torch")
    zmq = pytest.importorskip("zmq")
    control_calls = []
    drafter = rollout["drafter"]
    drafter["training"].update(
        draft_update_use_shm=True, draft_update_weights_bucket_megabytes=2
    )
    if ack_timeout is not None:
        drafter["training"]["draft_update_shm_ack_timeout_s"] = ack_timeout

    async def control(adapter, method, *args, **kwargs):
        control_calls.append(method)
        if method == "abort_all_requests":
            return {"aborted_count": 0}
        if method == "speco_dspine_reset_kv_cache":
            stage = "before" if control_calls.count(method) == 1 else "after"
            return failure != stage

    def execute(method, kwargs):
        result = asyncio.get_running_loop().create_future()
        if method == "speco_check_dspine_online_receiver":
            assert kwargs["expected_draft_socket"] == "worker-draft.sock"
            result.set_result([True])
        else:
            assert method == "update_dspine_weights_from_ipc"
            count = 2 if failure == "commit" else 1
            result.set_result(
                [{"publish_step": 2, "loaded_params": count, "revision": 1}]
            )
        return result

    class Sender:
        def __init__(self, **kwargs):
            assert kwargs["use_shm"]

        def _init_socket(self):
            self.socket = zmq.Context.instance().socket(zmq.REQ)

        async def async_send_weights(self, weights):
            self._init_socket()
            try:
                assert self.socket.getsockopt(zmq.SNDTIMEO) == 300_000
                assert self.socket.getsockopt(zmq.RCVTIMEO) == 300_000
                assert self.socket.getsockopt(zmq.LINGER) == 0
                if ack_timeout is not None:
                    assert self.socket.timeout_s == ack_timeout
                control_calls.append("send")
                if failure == "send":
                    raise zmq.Again()
            finally:
                self.socket.close(linger=0)

    adapter = NS(
        zmq_handle="worker.sock",
        rollout_rank=0,
        replica_rank=0,
        server_handle=NS(speco_dspine_update_rpc=NS(remote=execute)),
    )
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer",
        NS(BucketedWeightSender=Sender),
    )
    monkeypatch.setattr(rt, "_load_env_drafter_config", lambda: drafter)
    monkeypatch.setattr(rt, "_maybe_call_vllm_server_method", control)
    monkeypatch.setattr(
        rt, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: None
    )
    if failure == "send":
        expected = pytest.raises(zmq.Again)
    elif failure:
        expected = pytest.raises(RuntimeError, match="acknowledgement")
    else:
        expected = nullcontext()
    with expected:
        asyncio.run(
            rt.speco_vllm_update_draft_weights(
                adapter, {"tensor": torch.ones(1)}, global_steps=2
            )
        )
    assert ("resume_generation" in control_calls) is (failure is None)
    assert control_calls.count("send") == int(failure != "before")


def test_target_refresh_rebuilds_draft_tables_and_marks_failed_worker(monkeypatch):
    torch = pytest.importorskip("torch")

    # When verl isn't available, the extension in the host tests inherits
    # object. Provide the upstream method in both MRO layouts.
    class Upstream:
        def update_weights_from_ipc(self, **kwargs):
            return "updated"

    class Worker(rt.SpecoVLLMColocateWorkerExtension, Upstream):
        pass

    if rt._VLLMWorkerExtensionBase is not object:
        monkeypatch.setattr(
            rt._VLLMWorkerExtensionBase,
            "update_weights_from_ipc",
            Upstream.update_weights_from_ipc,
        )
    worker = object.__new__(Worker)
    worker.speco_check_dspine_online_receiver = Mock()
    worker._speco_diag_draft_state = Mock()
    draft, proposer = NS(build_dspine_serial_tables=Mock()), NS()
    worker._speco_resolve_draft_model = lambda: (draft, proposer)
    npu = NS(synchronize=Mock())
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(rt, "_is_dspine_worker", lambda _: True)
    monkeypatch.setattr(rt, "_speco_is_npu_vllm_worker", lambda _: False)
    for name in ("rebuild_ipc", "shm_reuse", "npu_staging"):
        monkeypatch.setattr(rt, f"patch_verl_bucketed_weight_transfer_{name}", Mock())
    for name in (
        "_speco_npu_target_staging",
        "_speco_canonicalize_target_tied_weights",
    ):
        monkeypatch.setattr(rt, name, lambda *args, **kwargs: nullcontext())

    assert worker.update_weights_from_ipc() == "updated"
    assert worker._speco_actor_refresh_count == 1
    draft.build_dspine_serial_tables.assert_called_once()
    npu.synchronize.assert_called_once()
    assert not hasattr(draft, "_speco_dspine_published_revision")
    draft.build_dspine_serial_tables.side_effect = ValueError("refresh failed")
    with pytest.raises(ValueError, match="refresh failed"):
        worker.update_weights_from_ipc()
    assert proposer._speco_publish_failed
    assert worker._speco_actor_refresh_count == 1


def test_ray_worker_class_retains_dspine_methods_and_mode(rollout):
    ray = pytest.importorskip("ray")

    class Server:
        async def generate(self):
            pass

        launch_server = run_server = generate

    rt._patch_upstream_vllm_http_server_methods(Server)
    server_cls = rt._build_speco_vllm_http_server_class(NS(vLLMHttpServer=Server))
    snapshot = json.dumps(rollout["drafter"])
    actor = rt._remote_speco_vllm_http_server(
        ray, server_cls, drafter_config_env=snapshot
    )
    cls = actor.__ray_metadata__.modified_class
    loaded = ray.cloudpickle.loads(ray.cloudpickle.dumps(cls))
    assert loaded._speco_drafter_config_env == snapshot
    assert callable(loaded.speco_dspine_reset_kv_cache)
    assert callable(loaded.speco_dspine_update_rpc)
