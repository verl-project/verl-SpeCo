# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import asyncio
import sys
from types import SimpleNamespace as NS

import pytest

from verl_speco.integration.vllm_publication import update_core, worker_schedule
from verl_speco.integration.rollout_admission import RolloutAdmission
from verl_speco.speculation.optimizer.matrix import expand
from verl_speco.speculation.publication import PublicationError
from verl_speco.speculation.config import WorkloadConfig
from verl_speco.speculation.controller import SpeculationController


OLD = [[1, 8, 7]]
NEW = [[1, 3, 7], [4, 4, 3], [5, 8, 7]]


@pytest.fixture
def core(monkeypatch):
    def native(table, vllm_max_batch_size, vllm_num_speculative_tokens):
        return [0, *expand(vllm_max_batch_size, vllm_num_speculative_tokens, table)]

    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.spec_decode.dynamic.utils",
        NS(build_dynamic_sd_schedule_lookup=native),
    )
    runners = [
        NS(
            cudagraph_manager=NS(
                _graphs_captured=True,
                graphs={"graph": 1},
                dispatch=lambda **kw: "graph",
            )
        )
        for _ in range(2)
    ]

    def rpc(method, args):
        assert method == "speco_k_worker"
        return [worker_schedule(r, *args[:-1]) for r in runners]

    return NS(
        scheduler=NS(
            dynamic_sd_lookup=[0] + [7] * 8,
            has_requests=lambda: False,
            max_num_running_reqs=8,
            num_spec_tokens=7,
        ),
        collective_rpc=rpc,
        runners=runners,
        vllm_config=NS(
            parallel_config=NS(
                data_parallel_size=1, pipeline_parallel_size=1, tensor_parallel_size=2
            ),
            speculative_config=NS(method="dspark"),
        ),
    )


def request():
    return dict(worker="a", version=0, current=OLD, target=NEW)


def test_transaction(core):
    assert update_core(core, request()) == dict(
        status="applied", version=1, schedule=NEW
    )
    assert core.scheduler.dynamic_sd_lookup[4] == 3
    assert update_core(core, request())["status"] == "stale"
    assert (
        update_core(
            core, dict(worker="a", version=1, current=NEW, target=OLD, rollback=True)
        )["version"]
        == 2
    )
    assert core.scheduler.dynamic_sd_lookup == [0] + [7] * 8
    assert all(
        r._speco_policy_version == 2 and r._speco_active_schedule == OLD
        for r in core.runners
    )


def test_busy_graph_and_shape_guards(core):
    core.batch_queue = [object()]
    assert update_core(core, request())["status"] == "busy"
    core.batch_queue = []
    assert update_core(core, dict(request(), target=[[2, 8, 1]]))["status"] == "invalid"
    core.runners[1].cudagraph_manager.graphs = {}
    assert update_core(core, request())["status"] == "unavailable"
    assert core.scheduler.dynamic_sd_lookup == [0] + [7] * 8


def test_partial_tp_restore(core):
    orig = core.collective_rpc

    def partial(method, args):
        result = orig(method, args)
        if args[:2] == ("verify", 1):
            result[-1] = False
        return result

    core.collective_rpc = partial
    assert update_core(core, request())["status"] == "restored"
    assert core.scheduler.dynamic_sd_lookup == [0] + [7] * 8
    assert all(r._speco_policy_version == 0 for r in core.runners)


def test_independent_admission():
    async def exercise():
        gate = RolloutAdmission()
        async with gate.request():
            async with gate.policy_boundary() as ok:
                assert not ok
        gate.close()
        async with gate.policy_boundary() as ok:
            assert ok
            gate.resume()
            t = asyncio.create_task(gate._policy_idle.wait())
            await asyncio.sleep(0)
            assert not t.done()
        await t

    asyncio.run(exercise())


def controller(**settings):
    return SpeculationController(
        WorkloadConfig.from_drafter(
            {
                "workload_aware": {
                    "enabled": True,
                    "optimizer": {
                        "enabled": True,
                        "publication": "online",
                        "trial_steps": 2,
                        "min_samples": 4,
                        "min_timed_rounds": 1,
                        **settings,
                    },
                }
            }
        )
    )


def observe(c, seq, k=7, cost=1, version=0, actor=0):
    counts = dict(
        steps=1,
        active=4,
        draft_requests=4,
        verified_tokens=12,
        accepted_tokens=8,
        draft_tokens=4 * k,
        cap_samples=4,
        cap_hits=4 if k == 3 else 0,
        timed_rounds=1,
        timed_ms=cost * 12,
        effective_output_tokens=12,
        timed_output_tokens=12,
    )
    row = dict(
        batch_size=4,
        cap=k,
        mixed=False,
        counts=counts,
        accepted_k={"2": 4},
        verify_k={"3": 4},
        scheduled_k={str(k): 4},
    )
    w = dict(
        worker="a",
        sequence=seq,
        versions=[actor, 0, version],
        rows=[row],
        runtime=dict(av=True, capacity=8, maximum=7, schedule=OLD if k == 7 else NEW),
    )
    c.observe([w])
    return w


@pytest.mark.parametrize(
    "cost,actor,status",
    [
        (0.8, 0, "confirmed"),
        (1.2, 0, "rolled_back"),
        (0.99, 0, "rolled_back"),
        (0.7, 1, "rolled_back"),
    ],
)
def test_trial_decisions(core, cost, actor, status):
    c = controller()

    def apply(req):
        return update_core(core, req)

    observe(c, 1)
    c.publisher.advance(1, c.optimizer, apply)
    assert core.scheduler.dynamic_sd_lookup[4] == 3
    for i in (2, 3):
        observe(c, i, 3, cost, 1, actor)
        report = c.publisher.advance(i, c.optimizer, apply)
        if not c.publisher.trial:
            break
    assert report["speculation_optimizer/" + status] == 1
    assert core.scheduler.dynamic_sd_lookup[4] == (3 if status == "confirmed" else 7)
    assert not c.publisher.advance(4, c.optimizer, apply)


def test_expiry_and_unknown_commit(core):
    c = controller()
    observe(c, 1)
    with pytest.raises(PublicationError):
        c.publisher.advance(
            1,
            c.optimizer,
            lambda req: {"status": "applied", "version": 9, "schedule": NEW},
        )

    def apply(req):
        return update_core(core, req)

    c.publisher.advance(2, c.optimizer, apply)
    c.publisher.advance(4, c.optimizer, apply, fresh=False)
    assert core.scheduler.dynamic_sd_lookup[4] == 7


def test_memory_transport_no_json(core, monkeypatch, tmp_path):
    from verl_speco.integration.speculation_feedback import collect_feedback

    c = controller()
    w = observe(controller(), 1)
    server = NS(
        speco_verification_snapshots=NS(remote=lambda cursors: [[w]]),
        speco_publish_schedule=NS(remote=lambda req: update_core(core, req)),
    )
    trainer = NS(
        config={"trainer": {"default_local_dir": str(tmp_path)}},
        _speco_speculation_controller=c,
        llm_server_manager=NS(server_handles=[server]),
    )
    monkeypatch.setitem(sys.modules, "ray", NS(get=lambda refs, **kw: refs))
    assert collect_feedback(trainer, 1)["speculation_optimizer/trial_started"] == 1
    assert core.scheduler.dynamic_sd_lookup[4] == 3
    assert not list(tmp_path.iterdir())


def test_no_probes_and_busy_rollback(core):
    c = controller(allow_probes=False)
    observe(c, 1)
    c.publisher.advance(1, c.optimizer, lambda _: pytest.fail("probe disabled"))
    assert not c.publisher.trial
    c = controller()
    observe(c, 1)

    def apply(req):
        return update_core(core, req)

    c.publisher.advance(1, c.optimizer, apply)
    core.batch_queue = [object()]
    c.publisher.advance(3, c.optimizer, apply, fresh=False)
    assert c.publisher.trial.rollback
    core.batch_queue = []
    c.publisher.advance(4, c.optimizer, apply, fresh=False)
    assert c.publisher.trial is None and core.scheduler.dynamic_sd_lookup[4] == 7


def test_server_to_utility_hook(core, monkeypatch):
    from verl_speco.integration import vllm_runtime as runtime
    from verl_speco.integration.vllm_publication import install_core_method

    class Engine:
        pass

    install_core_method(Engine)
    engine = Engine()
    engine.__dict__.update(vars(core))

    async def utility(method, payload):
        return getattr(engine, method)(payload)

    client = NS(call_utility_async=utility, core_engines=[0])
    server = runtime._SpecoVLLMHttpServerMixin()
    server.engine = NS(engine_core=client)
    monkeypatch.setattr(
        runtime,
        "_load_env_drafter_config",
        lambda: {
            "workload_aware": {
                "enabled": True,
                "optimizer": {"enabled": True, "publication": "online"},
            }
        },
    )
    monkeypatch.setattr(runtime, "_use_vllm_v2_model_runner_hint", lambda: True)
    monkeypatch.setattr(runtime, "_is_vllm_ascend_runtime_hint", lambda: False)

    async def exercise():
        async with server._speco_rollout_admission().request():
            assert (await server.speco_publish_schedule(request()))["status"] == "busy"
        assert (await server.speco_publish_schedule(request()))["status"] == "applied"

    asyncio.run(exercise())
    assert core.scheduler.dynamic_sd_lookup[4] == 3
