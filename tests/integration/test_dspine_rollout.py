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
from functools import partial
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


@pytest.mark.parametrize("serialized", [True, False])
def test_stripped_actor_keeps_dspine_updater_and_receipt(
    rollout, monkeypatch, serialized
):
    from verl_speco.integration.rollout_publish import (
        DraftWeightPublishMixin,
        _worker_uses_dspine,
    )

    drafter = rollout.pop("drafter")
    raw = json.dumps(drafter)
    monkeypatch.setenv(rt.SPECO_DRAFTER_CONFIG_ENV, raw)
    receipt = {"revision": 1, "publish_step": 5}

    async def updater(self, weights, global_steps):
        assert global_steps == 5
        return receipt

    monkeypatch.setattr(rt, "speco_vllm_update_draft_weights", updater)

    class Worker(DraftWeightPublishMixin):
        _speco_drafter_config_env = raw if serialized else ""

    worker = Worker()
    worker.config = {"rollout": rollout}
    worker.rollout = NS()
    ack = asyncio.run(worker.update_draft_weights({"payload": 1}, global_steps=5))
    assert worker.rollout.update_draft_weights.__func__ is updater
    assert ack["dspine"] == receipt
    # An explicit config must win over a serialized payload or stale env.
    rollout["drafter"] = {**drafter, "enable": False}
    assert not _worker_uses_dspine(worker)
    rollout["drafter"] = {**drafter, "speculative_algorithm": "DFLASH"}
    assert not _worker_uses_dspine(worker)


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


def test_live_receiver_requires_shared_actor_tensors_and_clean_state(monkeypatch):
    monkeypatch.setattr(update, "ascend_dspine_types", lambda: (NS, NS))
    target = NS(lm_head=object(), model=NS(embed_tokens=object()))
    draft = NS(
        lm_head=target.lm_head,
        model=NS(embed_tokens=target.model.embed_tokens),
        _dspine_tg=object(),
        _dspine_tsv=object(),
        _speco_dspine_publish_step=3,
    )
    proposer = NS()
    worker = NS(
        _speco_resolve_draft_model=lambda: (draft, proposer),
        _speco_resolve_target_model=lambda: target,
    )
    update.validate_receiver(worker, 4)
    for owner, key in (
        (draft, "lm_head"),
        (draft.model, "embed_tokens"),
        (draft, "_dspine_tg"),
    ):
        with monkeypatch.context() as m:
            m.setattr(owner, key, None)
            with pytest.raises(RuntimeError):
                update.validate_receiver(worker, 4)
    with pytest.raises(ValueError, match="Out-of-order"):
        update.validate_receiver(worker, 3)
    proposer._speco_publish_failed = True
    with pytest.raises(RuntimeError, match="Restart"):
        update.validate_receiver(worker, 4)


@pytest.fixture
def publication():
    torch = pytest.importorskip("torch")
    # MRV1 consumes unfused decoder keys, with the bridge's packed weights
    # and the actor's shared embedding deliberately absent from the source.
    bridge = torch.nn.Module()
    for name in ("gate", "prev", "predecessor_gate", "out"):
        setattr(
            bridge,
            name,
            torch.nn.Linear(1, 1, bias=name == "gate", dtype=torch.bfloat16),
        )
    for name in (
        "codebook",
        "read_weight",
        "early_read_weights",
        "feature_write_weights",
    ):
        bridge.register_buffer(name, torch.zeros(1, dtype=torch.bfloat16))
    for name in ("independent_write_version", "terminal_disabled_version"):
        bridge.register_buffer(name, torch.zeros((), dtype=torch.int64))
    bridge.register_buffer("packed_weight", torch.zeros(1), persistent=False)
    decoder = torch.zeros(1, dtype=torch.bfloat16)
    layer = NS(input_layernorm=NS(weight=decoder))
    draft = NS(
        model=NS(selected_prefix_bridge=bridge, layers=[layer]),
        build_dspine_serial_tables=Mock(),
    )
    proposer = NS()
    names = [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "draft_block_causal_version",
        "last_write_refine_version",
    ]
    names.extend(
        "layers.0." + key + ".weight"
        for key in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "self_attn.q_norm",
            "self_attn.k_norm",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "input_layernorm",
            "post_attention_layernorm",
        )
    )
    prefix = "selected_prefix_bridge."
    names.extend(prefix + key for key in bridge.state_dict() if key != "gate.bias")

    def receive(on_bucket_received):
        shared = torch.ones(1, dtype=torch.bfloat16)
        on_bucket_received([("model." + prefix + "gate.bias", shared)])
        shared.fill_(2)
        tensors = {key: shared for key in names}
        for key, dest in bridge.state_dict().items():
            if prefix + key in tensors:
                tensors[prefix + key] = shared.view_as(dest)
        for key in names:
            if key.endswith("_version"):
                tensors[key] = torch.tensor(1)
        tensors[prefix + "out.weight"] = torch.zeros_like(bridge.out.weight)
        on_bucket_received(tensors.items(), True)
        shared.zero_()

    def load(weights):
        state = dict(weights)
        for name, tensor in bridge.state_dict().items():
            tensor.copy_(state[prefix + name])
        decoder.copy_(state["layers.0.input_layernorm.weight"])

    draft.load_weights = Mock(side_effect=load)
    receiver = NS(receive_weights=receive)

    def install(step):
        return update.install_online_weights(
            proposer, draft, receiver, step, lambda: None
        )

    return NS(
        install=install,
        draft=draft,
        proposer=proposer,
        names=names,
        receiver=receiver,
        decoder=decoder,
    )


def test_publication_copies_reused_shm_and_commits_only_after_rebuild(publication):
    p = publication
    assert p.install(3) == {
        "revision": 1,
        "publish_step": 3,
        "received_tensors": len(p.names) + 1,
        "weights_verified": True,
    }
    assert p.draft.model.selected_prefix_bridge.gate.bias.item() == 1
    assert p.decoder.item() == 2
    p.draft.load_weights.assert_called_once()
    p.draft.build_dspine_serial_tables.assert_called_once()
    p.draft.build_dspine_serial_tables.side_effect = ValueError("bad table")
    with pytest.raises(ValueError, match="bad table"):
        p.install(4)
    assert p.proposer._speco_publish_failed
    assert p.draft._speco_dspine_published_revision == 1
    assert p.draft._speco_dspine_publish_step == 3


def test_old_or_racing_publication_never_writes_or_marks_model_failed(publication):
    p = publication
    p.draft._speco_dspine_publish_step = 3
    receive = p.receiver.receive_weights

    def race(on_bucket_received):
        receive(on_bucket_received)
        p.draft._speco_dspine_publish_step = 4

    p.receiver.receive_weights = Mock(side_effect=race)
    for step in (2, 3, 4):
        with pytest.raises(ValueError, match="Out-of-order"):
            p.install(step)
    p.receiver.receive_weights.assert_called_once()
    p.draft.load_weights.assert_not_called()
    assert not hasattr(p.proposer, "_speco_publish_failed")


@pytest.mark.parametrize(
    "key",
    [
        "selected_prefix_bridge.gate.bias",
        "embed_tokens.weight",
        "layers.0.self_attn.k_proj.weight",
        "selected_prefix_bridge.codebook",
        "last_write_refine_version",
    ],
)
def test_reject_duplicate_extra_or_missing_source_weights(publication, key):
    p = publication
    if key in p.names:
        p.names.remove(key)
    else:
        p.names.append(key)
    with pytest.raises(ValueError, match=key):
        p.install(5)
    p.draft.load_weights.assert_not_called()


@pytest.mark.parametrize("failure", ["empty", "partial", "noop", "decoder"])
def test_no_commit_if_loader_skips_or_fails_to_apply_weights(publication, failure):
    p = publication
    load = p.draft.load_weights.side_effect

    def broken(weights):
        if failure == "partial":
            next(weights)
        elif failure == "noop":
            list(weights)
        else:
            load(weights)
            if failure == "empty":
                return set()
            p.decoder.zero_()

    p.draft.load_weights.side_effect = broken
    with pytest.raises(RuntimeError, match="complete snapshot|verification failed"):
        p.install(5)
    assert p.proposer._speco_publish_failed
    assert not hasattr(p.draft, "_speco_dspine_published_revision")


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
    [
        {"publish_step": True},
        {"publish_step": 2},
        {"revision": -1},
        {"received_tensors": True},
        {"weights_verified": False},
    ],
)
def test_commit_rejects_invalid_counters(bad_field):
    receipt = {
        "publish_step": 1,
        "revision": 1,
        "received_tensors": 1,
        "weights_verified": True,
        **bad_field,
    }
    with pytest.raises(RuntimeError, match="acknowledgement"):
        update.validate_receipt([receipt], publish_step=1, tensor_count=1)


def test_publish_group_checks_every_replica_before_recording_success(rollout):
    from verl_speco.integration.rollout_publish import DraftWeightPublishMixin

    def publish(rank, **changes):
        receipt = {
            "replica_rank": rank,
            "publish_step": 5,
            "revision": 1,
            "received_tensors": 27,
            "weights_verified": True,
            "cache_reset": True,
            "step_updated": True,
            "resumed": True,
        }
        receipt.update(changes)
        worker = NS(
            config={"rollout": rollout},
            rank=rank,
            rollout=NS(update_draft_weights=AsyncMock(return_value=receipt)),
            _attach_update_draft_weights_to_rollout=Mock(),
        )
        return asyncio.run(
            DraftWeightPublishMixin._update_draft_weights_from_payload(
                worker, {"payload": 1}, global_steps=5, publish_async=False
            )
        )

    a, b = publish(0), publish(1)
    update.validate_group([b, a], 5, 2)
    for acks in (
        [a],
        [a, a],
        [a, None],
        [a, publish(1, revision=2)],
        [a, publish(1, received_tensors=28)],
    ):
        with pytest.raises(RuntimeError, match="DSpine"):
            update.validate_group(acks, 5, 2)
    for field in ("weights_verified", "cache_reset", "step_updated", "resumed"):
        with pytest.raises(RuntimeError, match="DSpine"):
            update.validate_group([a, publish(1, **{field: False})], 5, 2)


@pytest.mark.parametrize(
    "failure",
    [
        "before",
        "after",
        "commit",
        "send",
        "busy",
        "missing_step",
        "missing_resume",
        "set_global_steps",
        "resume_generation",
        None,
    ],
)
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

    async def control(method, *args, **kwargs):
        control_calls.append(method)
        if method == "abort_all_requests":
            return {"aborted_count": int(failure == "busy")}
        if method == "speco_dspine_reset_kv_cache":
            stage = "before" if control_calls.count(method) == 1 else "after"
            return failure != stage
        if method == "set_global_steps":
            assert args == (2,)
        if method == failure:
            return False if method == "set_global_steps" else {"error": "failed"}

    def execute(method, kwargs):
        result = asyncio.get_running_loop().create_future()
        if method == "speco_check_dspine_online_receiver":
            assert kwargs["publish_step"] == 2
            assert kwargs["expected_draft_socket"] == "worker-draft.sock"
            result.set_result([True])
        else:
            assert method == "update_dspine_weights_from_ipc"
            count = 2 if failure == "commit" else 1
            result.set_result(
                [
                    {
                        "publish_step": 2,
                        "received_tensors": count,
                        "revision": 1,
                        "weights_verified": True,
                    }
                ]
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
    for method in (
        "abort_all_requests",
        "speco_dspine_reset_kv_cache",
        "set_global_steps",
        "resume_generation",
    ):
        setattr(adapter.server_handle, method, NS(remote=partial(control, method)))
    if failure == "missing_step":
        del adapter.server_handle.set_global_steps
    if failure == "missing_resume":
        adapter.server_handle.resume_generation.remote = None
    monkeypatch.setattr(
        rt, "patch_verl_bucketed_weight_transfer_shm_reuse", lambda: None
    )
    if failure == "send":
        expected = pytest.raises(zmq.Again)
    elif failure == "busy":
        expected = pytest.raises(RuntimeError, match="idle, paused")
    elif failure in {"missing_step", "missing_resume"}:
        expected = pytest.raises(RuntimeError, match="Missing required DSpine RPC")
    elif failure:
        expected = pytest.raises(RuntimeError, match="acknowledgement")
    else:
        expected = nullcontext()
    with expected:
        result = asyncio.run(
            rt.speco_vllm_update_draft_weights(
                adapter, {"tensor": torch.ones(1)}, global_steps=2
            )
        )
    if failure is None:
        assert control_calls[-2:] == ["set_global_steps", "resume_generation"]
        assert result["cache_reset"] and result["step_updated"] and result["resumed"]
        assert result["replica_rank"] == 0
    if failure in {"missing_step", "missing_resume"}:
        assert not control_calls
    assert ("resume_generation" in control_calls) is (
        failure in {None, "resume_generation"}
    )
    assert control_calls.count("send") == int(
        failure not in {"before", "missing_step", "missing_resume", "busy"}
    )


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
    worker._speco_resolve_draft_model = lambda: (draft, None)
    with pytest.raises(ValueError, match="refresh failed"):
        worker.update_weights_from_ipc()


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
