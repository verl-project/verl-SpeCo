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
"""Regression for the Uni-Agent Ascend rollout window ingestion protocol."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from verl_speco.trainer.scheduler import DrafterScheduler
from verl_speco.trainer.scheduler.schedule_types import DrafterCollectionSource
from verl_speco.trainer.v1 import online_rollout_ingest as ingest
from verl_speco.trainer.v1 import rollout_window_spool as spool
from verl_speco.trainer.v1.rollout_hidden_sample import token_digest, verified_sample


@pytest.mark.parametrize("packing", [True, False])
def test_rolling_windows_reject_incompatible_storage(monkeypatch, packing):
    from omegaconf import OmegaConf
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    monkeypatch.setenv("SPECO_VLLM_ACCEPTANCE_SHM_DIR", "/dev/shm/test")
    config = OmegaConf.from_dotlist([
        "actor_rollout_ref.rollout.name=vllm",
        "actor_rollout_ref.rollout.drafter.enable=true",
        "actor_rollout_ref.rollout.drafter.enable_drafter_training=true",
        "actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_rollout=true",
        f"actor_rollout_ref.rollout.drafter.training.packing.enable={packing}",
        "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla",
        "algorithm.rollout_correction.bypass_mode=false",
        "trainer.v1.trainer_mode=colocate_async",
    ])
    message = "packing.enable=false" if packing else "rollout_hidden_node_local=true"
    with pytest.raises(ValueError, match=message):
        validate_v1_training_config(config)


def test_late_rollout_window_keeps_its_source_step_and_teacher_head():
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.trainer.data_buffer import DataBuffer, dspark_history_window

    drafter = {
        "speculative_algorithm": "DSPARK",
        "training": {
            "use_data_buffer": True,
            "collect_hidden_states_from_rollout": True,
            "sample_last_n_steps": 1,
        },
    }
    trainer = SimpleNamespace(
        data_buffer=DataBuffer(),
        current_rl_step=3,
        dspark_history_window=dspark_history_window(drafter),
        _ascend_rollout_windows=True,
        _target_lm_head_snapshots={1: {}, 2: {}, 3: {}},
        _target_lm_head_weight_step=3,
    )
    # A window may still be in flight when the next step prunes its heads.
    DrafterBaseTrainer._prune_dspark_history_heads(trainer)
    assert set(trainer._target_lm_head_snapshots) == {2, 3}
    trainer.data_buffer.update_rl_step(3)
    assert trainer.data_buffer.add_batch({"target_version": 2}, source_step=2)
    assert trainer.data_buffer.get_all_data() == [{"target_version": 2, "step": 2}]


@pytest.mark.parametrize(
    ("step", "other_source", "other_collection", "expected"),
    [
        (2, 1, 1, "training_ready"),
        (4, 3, 4, "training_ready"),
        (4, 4, 4, "training_ready"),
        (4, 3, 2, "inconsistent_data_version"),
    ],
)
def test_rollout_schedule_compares_collection_cycles_across_replicas(
    step, other_source, other_collection, expected
):
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.trainer.data_buffer import DataBuffer
    from verl_speco.trainer.scheduler.data_status_policy import (
        ConservativeTrainingDataStatusPolicy,
    )
    from verl_speco.trainer.scheduler.schedule_types import TrainingDataStatus
    from verl_speco.trainer.scheduler.training_trigger import IntervalAndBufferTrigger

    def status(rank, source, collection):
        trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        trainer.config = SimpleNamespace(
            rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
        )
        trainer.backend = SimpleNamespace(model_type="dspark")
        trainer._ascend_rollout_windows = True
        trainer.current_rl_step = step
        trainer.dspark_history_window = 1
        trainer._target_lm_head_snapshots = {step - 1: {}, step: {}}
        trainer._target_lm_head_weight_step = step
        trainer.collected_data = []
        trainer.batch_size = 8
        trainer.buffer_version = 1
        trainer.use_data_buffer = True
        trainer.data_buffer = DataBuffer()
        trainer.data_buffer.update_rl_step(step - 1)
        for _ in range(9):
            trainer.data_buffer.add_batch(
                {"target_version": step - 1, "global_step": min(step - 1, collection)}
            )
        trainer.data_buffer.update_rl_step(step)
        trainer.data_buffer.add_batch(
            {"target_version": source, "global_step": collection}, source_step=source
        )
        result = trainer.get_training_data_status(
            sample_last_n_steps=1, require_full_batch=True
        )
        assert result["newest_sample_step"] == source
        assert result["trainable_batches"] == 1
        return TrainingDataStatus.from_mapping(dict(result, worker_id=str(rank)))

    aggregate = ConservativeTrainingDataStatusPolicy().aggregate(
        [status(i, other_source, other_collection) for i in range(7)]
        + [status(7, step, step)],
        global_step=step,
    )
    decision = IntervalAndBufferTrigger().should_train(
        SimpleNamespace(
            training_mode="sync",
            pending_training_count=0,
            collected_samples_this_step=2,
            data_status=aggregate,
        ),
        SimpleNamespace(use_logits=False, min_trainable_batches=1),
        interval_matched=True,
    )
    assert decision.reason == expected
    if expected == "training_ready":
        assert aggregate.data_version == step
        assert all(s["data_version"] == step for s in aggregate.worker_snapshots.values())


def test_rolling_windows_preserve_late_positions_and_admit_one_per_session_first(
    monkeypatch, tmp_path
):
    ids = torch.arange(10001)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:4] = False
    mask[4200:4210] = False
    sessions = [f"session-sample-{i}-rollout-0-" + "a" * 32 for i in range(3)]
    payloads = {}
    for i, starts in enumerate(((0, 100, 2100, 5300), (0,), (0, 100))):
        for order, start in enumerate(starts):
            rows = 2144 if start else 100
            path = tmp_path / "1" / sessions[i] / f"{order:032x}.shm"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            payloads[path] = {
                "session": sessions[i],
                "target_revision": 1,
                "start_position": start,
                "prompt_length": 4,
                "prompt_digest": token_digest(ids[:4]) if i < 2 else "invalid",
                "input_ids": ids[start : start + rows].to(torch.int32),
                "next_token_ids": ids[start + 1 : start + rows + 1],
                "present": torch.ones(rows, dtype=torch.bool),
                "hidden_states": torch.arange(rows)
                .expand(6, -1)
                .unsqueeze(-1)
                .to(torch.bfloat16),
            }

    # Add a duplicate first window to exercise overlap rejection.
    duplicate = tmp_path / "1" / sessions[0] / f"{1:032x}.shm"
    payloads[duplicate] = payloads[tmp_path / "1" / sessions[0] / f"{0:032x}.shm"]
    monkeypatch.setenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR", str(tmp_path))
    monkeypatch.setattr(spool, "read_window", payloads.__getitem__)
    monkeypatch.setattr(
        spool,
        "verified_sample",
        lambda *args, **kwargs: verified_sample(*args, **{**kwargs, "width": 1}),
    )
    monkeypatch.setattr(spool.ray, "put", lambda value: value)
    batch = SimpleNamespace(
        non_tensor_batch={"_speco_rollout_hidden_session": sessions},
        batch={
            "prompts": ids[:4].repeat(len(sessions), 1),
            "input_ids": ids.repeat(len(sessions), 1),
            "attention_mask": torch.ones((len(sessions), ids.numel()), dtype=torch.bool),
            "response_mask": mask[4:].repeat(len(sessions), 1),
        },
    )
    admitted = []

    def execute(plan, payload):
        admitted.extend(payload.buckets[0])
        return SimpleNamespace(collected_samples=len(admitted), metrics=lambda: {})

    def plan(source):
        assert source is DrafterCollectionSource.ROLLOUT
        return SimpleNamespace(
            collect=True,
            max_samples_per_replica=20,
            max_tokens_per_replica=51220,
            collection_id="test",
            metrics=lambda: {},
        )

    trainer = SimpleNamespace(
        global_steps=2,
        _speco_plan_drafter_collection=plan,
        _speco_drafter_training_config=lambda: {
            "sample_last_n_steps": 1,
            "training_interval_steps": 2,
            "use_data_buffer": True,
            "batch_size_per_gpu": 8,
            "dspark_collect_samples_per_step": 80,
        },
        _speco_owner_bucket_count=lambda: 1,
        _require_speco_worker_group=lambda: SimpleNamespace(
            set_global_step=lambda step, **kwargs: [(0, 0)],
        ),
        _ray_get_if_needed=lambda result: result,
        _speco_v1_batch_data=lambda _: (None, batch),
        _speco_oldlogprob_window_train_rows=lambda _: 2144,
        _speco_get_drafter_scheduler=DrafterScheduler,
        _speco_dispatch_bucket_count=lambda: 1,
        _speco_execute_collection=execute,
    )
    metrics = {}
    ingest.collect_rollout_hidden(trainer, batch, metrics)
    identities = [item["_speco_global_sample_id"].split(":")[1] for item in admitted]
    assert identities == [sessions[0], sessions[1], sessions[0]]
    assert metrics["drafter/rollout_hidden_rejected_sessions"] == 1
    assert metrics["drafter/rollout_hidden_overlap_rejected"] == 1
    assert metrics["drafter/rollout_hidden_two_window_admitted"] == 1
    assert all(item["target_version"] == 2 for item in admitted)
    later = admitted[-1]
    assert later["input_ids"][0, 0] == 2100
    assert later["hidden_states_ref"].shape == (1, 2144, 6)
    assert later["speco_window_loss_mask"][0, 2048:2100].all()
    assert not later["speco_window_loss_mask"][0, 2100:2110].any()


@pytest.mark.parametrize("revision", [0, 3])
def test_rolling_window_rejects_versions_outside_last_n(revision):
    item, reason = verified_sample(
        {"session": "row", "target_revision": revision},
        torch.arange(3),
        torch.ones(3, dtype=torch.bool),
        session="row",
        step=3,
        rows=2144,
        width=1,
        min_version=2,
    )
    assert item is None and reason == "revision"


@pytest.mark.parametrize("actor_error", [False, True])
def test_node_local_window_validation_overlaps_oldlogprob(monkeypatch, actor_error):
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin, specopd_adapter

    events = []
    monkeypatch.setattr(specopd_adapter, "enabled", lambda _: False)

    def prefetch(trainer, batch, metrics):
        events.append("start_validation")
        yield
        events.append("commit")

    monkeypatch.setattr(ingest, "prefetch_rollout_hidden", prefetch)

    class Upstream:
        def _compute_old_log_prob(self, batch, metrics):
            events.append("actor")
            if actor_error:
                raise RuntimeError("Actor failed")
            return batch

    class Trainer(SpecoV1Mixin, Upstream):
        pass

    trainer = Trainer()
    trainer.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout={
                "drafter": {
                    "training": {
                        "collect_hidden_states_from_rollout": True,
                        "rollout_hidden_node_local": True,
                    }
                },
            }
        )
    )
    batch = object()
    metrics = {}
    if actor_error:
        with pytest.raises(RuntimeError, match="Actor failed"):
            trainer._compute_old_log_prob(batch, metrics)
        assert events == ["start_validation", "actor"]
    else:
        assert trainer._compute_old_log_prob(batch, metrics) is batch
        assert events == ["start_validation", "actor", "commit"]
        assert "timing_s/green_oldlogprob_actor" in metrics


@pytest.mark.parametrize("legacy_runner", [False, True])
def test_rolling_window_worker_hooks_capture_once(monkeypatch, legacy_runner, caplog):
    import sys
    from types import ModuleType

    from verl_speco.integration import vllm_rolling_window_capture as capture
    from verl_speco.trainer.v1.rollout_hidden_sample import REQUEST_KEY

    sampled = torch.tensor([[1]])

    class Runner:
        def add_requests(self, scheduler_output):
            return scheduler_output

        def _remove_request(self, request_id):
            return request_id

        def sample_tokens(self):
            self.execute_model_state = None
            return self.sample()

        def sample(self):
            if getattr(self, "unsupported_sample", False):
                return [[1]]
            return SimpleNamespace(sampled_token_ids=sampled), [1], [0]

    gpu = ModuleType("vllm.v1.worker.gpu")
    gpu.model_runner = SimpleNamespace(GPUModelRunner=Runner)
    gpu.speco_rollout_hidden_collect = SimpleNamespace(call=None)
    gpu.model_runner._speco_capture_online = legacy_runner
    monkeypatch.setitem(sys.modules, gpu.__name__, gpu)
    events = []

    def record(runner, method, *inputs, flush):
        events.append((method, inputs, flush))
        if method == "register":
            runner._speco_online_rollout_collector = SimpleNamespace(
                done=False, metadata={"request": inputs[0]}
            )

    monkeypatch.setattr(capture, "_capture", record)
    capture.install_rolling_window_capture(node_local=True)
    capture.install_rolling_window_capture(node_local=True)

    runner = Runner()
    untagged = SimpleNamespace(sampling_params=SimpleNamespace(extra_args={}))
    for _ in range(2):
        if legacy_runner:
            gpu.speco_rollout_hidden_collect.call(runner, "register", untagged)
        else:
            runner.add_requests(SimpleNamespace(scheduled_new_reqs=[untagged]))
    assert not events
    assert caplog.text.count("Skipping untagged rollout request") == 1
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(
            extra_args={
                REQUEST_KEY: ("session", 0),
            }
        )
    )
    scheduler = SimpleNamespace(scheduled_new_reqs=[request])
    if legacy_runner:
        # The existing source hook will look up this function on every call.
        assert runner.add_requests(scheduler) is scheduler
        assert not events
        gpu.speco_rollout_hidden_collect.call(runner, "register", request)
        assert events == [("register", (request,), False)]
    else:
        original_state = SimpleNamespace(
            input_batch="batch", hidden_states="hidden", aux_hidden_states="aux"
        )
        runner.execute_model_state = original_state
        assert runner.add_requests(scheduler) is scheduler
        runner._speco_online_draft_revision = 2
        assert runner.sample_tokens()[0].sampled_token_ids is sampled
        assert runner._remove_request("request") == "request"
        assert events == [
            ("register", (request,), False),
            ("run", ("batch", "hidden", "aux", sampled, [1], [0], 2), False),
            ("forget", ("request",), False),
        ]
        assert runner._speco_rolling_execution_state is None

        runner.execute_model_state = original_state
        runner.unsupported_sample = True
        assert runner.sample_tokens() == [[1]]
        assert runner._speco_rolling_capture_disabled
        assert len(events) == 3
        assert runner._speco_rolling_execution_state is None


def test_exported_rolling_window_preserves_prefill_and_drops_rejected_rows(tmp_path):
    from contextlib import nullcontext

    from verl_speco.integration import vllm_rolling_window_capture as capture
    from verl_speco.trainer.v1.rollout_hidden_memory import read_window

    ids = torch.arange(21, dtype=torch.int32)
    values = torch.arange(20, dtype=torch.bfloat16).unsqueeze(-1)
    window = capture.PrefixWindow(0, 20, 4, (values,), ids, ids)
    window.add_prefill(0, ids[:2], (values[:2],))
    for start in range(2, 20, 4):
        end = min(start + 4, 20)
        rejected = int(end == 20)
        window.add(
            torch.arange(start, end),
            end - start - rejected,
            rejected,
            ids[start:end],
            ids[start + 1 : end + 1],
            (values[start:end],),
        )
    exporter = object.__new__(capture.WindowExporter)
    exporter.device = torch.device("cpu")
    exporter.device_module = SimpleNamespace(device=lambda _: nullcontext())
    exporter.copy_done = SimpleNamespace(synchronize=lambda: None)
    exporter.host = window.payload()
    exporter.flush = False
    output = tmp_path / "window.shm"
    exporter._finish(output, {"start_position": 0, "prompt_length": 2})
    data = read_window(output)
    assert data["input_ids"].tolist() == list(range(19))
    assert data["next_token_ids"].tolist() == [-1, -1] + list(range(3, 20))
    assert torch.equal(data["hidden_states"][0], values[:19])
    assert data["present"].all()


def test_session_bridge_stages_only_metadata_and_uses_served_revision(
    monkeypatch, tmp_path
):
    from verl_speco.integration import uni_agent_rollout_bridge as bridge

    gateway = tmp_path / "uni_agent"
    verl = tmp_path / "verl"
    session = gateway / "gateway/session/session.py"
    server = verl / "workers/rollout/vllm_rollout/vllm_async_server.py"
    session.parent.mkdir(parents=True)
    server.parent.mkdir(parents=True)
    session.write_text(
        "from typing import Any\n"
        "class GatewaySession:\n"
        "    async def run(self, backend, encoded):\n"
        "        if True:\n"
        "            if True:\n" + bridge._GENERATE_REQUEST + "                )\n"
        "    def trajectory(self):\n"
        + bridge._TRAJECTORY_FIELDS
        + "        return trajectory_extra_fields\n",
        encoding="utf-8",
    )
    server_source = (
        "class Server:\n"
        "    async def generate(self, sampling_params, request_id):\n"
        + bridge._ADMITTED_REQUEST
        + "        return sampling_params\n"
    )
    server.write_text("# Unsupported source\n", encoding="utf-8")
    unchanged = session.read_bytes()
    with pytest.raises(
        ValueError, match="sha256=.*anchor=admitted_request, original=0"
    ):
        bridge.stage_session_bridge(gateway, verl)
    assert session.read_bytes() == unchanged

    server.write_text(server_source, encoding="utf-8")
    bridge.stage_session_bridge(gateway, verl)
    first = session.read_bytes(), server.read_bytes()
    bridge.stage_session_bridge(gateway, verl)
    assert (session.read_bytes(), server.read_bytes()) == first
    server.write_text(
        server.read_text(encoding="utf-8") + server_source, encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match="anchor=admitted_request, original=1, patched=1"
    ):
        bridge.stage_session_bridge(gateway, verl)
    server.write_bytes(first[1])
    assert server.read_text(encoding="utf-8").index(
        "bind_rolling_capture_target(sampling_params"
    ) > server_source.index("return rejected")

    params = {"extra_args": {"existing": True}}
    monkeypatch.delenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR", raising=False)
    assert bridge.rollout_session_sampling_params(params, "session") is params
    assert bridge.rollout_session_trajectory_fields("session") == {}
    monkeypatch.setenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR", str(tmp_path))
    request = bridge.rollout_session_sampling_params(params, "session")
    sampling = SimpleNamespace(extra_args=request["extra_args"])
    bridge.bind_rolling_capture_target(sampling, target_revision=7)
    assert sampling.extra_args == {
        "existing": True,
        "speco_online_rollout_hidden": ("session", 7),
    }
    assert params == {"extra_args": {"existing": True}}
    assert bridge.rollout_session_trajectory_fields("session") == {
        "_speco_rollout_hidden_session": "session"
    }


def test_rolling_npu_weight_wire_compacts_strided_bf16():
    from verl_speco.integration.tensor_wire import (
        decode_cpu_tensors,
        encode_cpu_tensors,
    )

    weight = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
    assert encode_cpu_tensors({"x": weight}) is None
    wire = encode_cpu_tensors({"x": weight}, compact_strided=True)
    decoded = decode_cpu_tensors(wire)["x"]
    assert decoded.is_contiguous()
    assert decoded.dtype == weight.dtype
    torch.testing.assert_close(decoded, weight, rtol=0, atol=0)


@pytest.mark.parametrize(("dp", "pp"), [(1, 2), (2, 1)])
def test_fsdp2_hccl_park_rejects_partial_world_before_group_creation(monkeypatch, dp, pp):
    from omegaconf import OmegaConf
    from verl_speco.workers import speco_worker

    worker = SimpleNamespace(
        _training_group_initialized=False,
        _ensure_process_group_initialized=lambda: None,
        rollout_tp=2,
        rollout_dp=dp,
        device_name="npu",
        config=OmegaConf.create(
            {
                "rollout": {
                    "pipeline_model_parallel_size": pp,
                    "drafter": {
                        "speculative_algorithm": "DSPARK",
                        "training": {
                            "strategy": "fsdp2",
                            "park_hccl_after_drafter_training": True,
                        },
                    },
                },
            }
        ),
    )
    monkeypatch.setattr(speco_worker.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(speco_worker.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(
        speco_worker,
        "build_drafter_training_device_mesh",
        lambda *_: pytest.fail(
            "created a training mesh before rejecting partial world"
        ),
    )
    with pytest.raises(
        ValueError, match="FSDP2 drafter HCCL parking requires all global ranks"
    ):
        speco_worker.SpecoWorker._ensure_training_group_initialized(worker)


def _cpu_collector(tmp_path):
    from collections import Counter

    from verl_speco.integration import vllm_rolling_window_capture as capture

    collector = object.__new__(capture.RolloutCollector)
    collector.metadata = {}
    collector.revision = 1
    collector.interval = 1
    collector.capacity = 8
    collector.hidden_size = 1
    collector.directory = tmp_path
    collector.flush = False
    collector.stats = Counter()
    collector.exported = Counter()
    collector.slots = [capture.Slot()]
    collector.submitted_requests = set()
    collector.max_windows = 2
    return collector


@pytest.mark.parametrize(
    "remaining,admit", [(256, False), (2064, False), (2065, True), (None, True)]
)
def test_late_capture_needs_context_block_and_next_token(tmp_path, remaining, admit):
    from verl_speco.integration import vllm_rolling_window_capture as capture

    collector = _cpu_collector(tmp_path)
    session = "session-sample-0-rollout-0-" + "0" * 32
    prompt, computed = 32, 48
    params = SimpleNamespace(
        extra_args={capture.REQUEST_KEY: (session, 1)},
        max_tokens=None if remaining is None else computed - prompt + remaining,
    )
    collector.register(
        SimpleNamespace(
            req_id="request",
            sampling_params=params,
            prompt_token_ids=list(range(prompt)),
            mm_features=None,
        )
    )
    batch = SimpleNamespace(
        req_ids=["request"],
        num_draft_tokens=0,
        query_start_loc_np=[0, 1],
        num_computed_tokens_np=[computed],
        is_prefilling_np=[False],
        input_ids=torch.tensor([1]),
        positions=torch.tensor([computed]),
        num_tokens=1,
    )
    values = torch.ones((1, 1), dtype=torch.bfloat16)
    collector.run(batch, values, [values] * 5, torch.tensor([[2]]), [1], [0], 0)
    assert (collector.slots[0].window is not None) == admit
    assert collector.stats["insufficient_token_budget"] == int(not admit)


def test_prefill_takes_last_free_slot_before_late_decode(tmp_path):
    from verl_speco.integration import vllm_rolling_window_capture as capture

    collector = _cpu_collector(tmp_path)
    collector.metadata = {
        key: capture.CaptureRequest(key, 1, 32, "digest", 4096)
        for key in ("decode", "prefill")
    }
    batch = SimpleNamespace(
        req_ids=["decode", "prefill"],
        num_draft_tokens=0,
        query_start_loc_np=[0, 1, 2],
        num_computed_tokens_np=[48, 31],
        is_prefilling_np=[False, True],
        input_ids=torch.tensor([1, 2]),
        positions=torch.tensor([48, 31]),
        num_tokens=2,
    )
    values = torch.ones((2, 1), dtype=torch.bfloat16)
    collector.run(
        batch, values, [values] * 5, torch.tensor([[2], [3]]), [1, 1], [0, 0], 0
    )
    assert collector.slots[0].request_id == "prefill"


def test_prefix_cache_hit_exports_and_verifies_short_response(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from verl_speco.integration import vllm_rolling_window_capture as capture
    from verl_speco.trainer.v1.rollout_hidden_memory import read_window

    window_exporter = capture.WindowExporter

    class CPUExporter:
        busy = False

        def __init__(self, window, *, flush):
            self.host = window.payload()
            self.flush = flush

        def publish(self, window, path, metadata):
            exporter = object.__new__(window_exporter)
            exporter.device = torch.device("cpu")
            exporter.device_module = SimpleNamespace(device=lambda _: nullcontext())
            exporter.copy_done = SimpleNamespace(synchronize=lambda: None)
            exporter.host = self.host
            exporter.flush = self.flush
            exporter._finish(path, metadata)
            return True

    monkeypatch.setattr(capture, "WindowExporter", CPUExporter)
    prompt, cache_hit, response = 4096, 3968, 256
    ids = torch.arange(prompt + response, dtype=torch.int32)
    session = "session-sample-0-rollout-0-" + "0" * 32
    collector = _cpu_collector(tmp_path)
    collector.metadata = {
        "request": capture.CaptureRequest(
            session, 1, prompt, token_digest(ids[:prompt]), response
        )
    }

    def capture_rows(start, end, prefilling):
        positions = torch.arange(start, end)
        values = torch.ones((end - start, 1), dtype=torch.bfloat16)
        batch = SimpleNamespace(
            req_ids=["request"],
            num_draft_tokens=0,
            query_start_loc_np=[0, end - start],
            num_computed_tokens_np=[start],
            is_prefilling_np=[prefilling],
            input_ids=ids[start:end],
            positions=positions,
            num_tokens=end - start,
        )
        collector.run(
            batch,
            values,
            [values] * 5,
            ids[start + 1 : end + 1][None],
            [end - start],
            [0],
            0,
        )

    capture_rows(cache_hit, prompt, True)
    for start in range(prompt, prompt + 96, 8):
        capture_rows(start, start + 8, False)
    collector.forget("request")
    payload = read_window(next(tmp_path.rglob("*.shm")))
    assert payload["start_position"] == cache_hit
    assert payload["input_ids"].numel() == 128 + 96
    sample, reason = verified_sample(
        payload,
        ids,
        torch.arange(ids.numel()) >= prompt,
        session=session,
        step=2,
        rows=2144,
        width=1,
        min_version=1,
    )
    assert reason is None
    assert sample["hidden_states"].shape == (6, 224, 1)
    assert sample["speco_window_loss_mask"][0, :128].sum() == 0


def test_shared_prefix_disjoint_windows_keep_distinct_buffer_ids():
    from verl_speco.trainer.data_buffer import DataBuffer

    ids = torch.arange(281)
    buffer = DataBuffer()
    buffer.update_rl_step(2)

    def window(prompt, start=0):
        end = prompt + 96
        rows = end - start
        payload = {
            "session": "same_session",
            "target_revision": 1,
            "start_position": start,
            "prompt_length": prompt,
            "prompt_digest": token_digest(ids[:prompt]),
            "input_ids": ids[start:end],
            "next_token_ids": ids[start + 1 : end + 1],
            "hidden_states": torch.zeros((6, rows, 1), dtype=torch.bfloat16),
            "present": torch.ones(rows, dtype=torch.bool),
        }
        sample, reason = verified_sample(
            payload,
            ids,
            ids >= prompt,
            session="same_session",
            step=2,
            rows=2144,
            width=1,
            min_version=1,
        )
        assert reason is None
        return sample

    first, second = window(64), window(172)
    assert (
        first["_speco_rollout_context_start"]
        == second["_speco_rollout_context_start"]
        == 0
    )
    assert first["_speco_global_sample_id"] != second["_speco_global_sample_id"]
    assert buffer.add_batch(first, source_step=2)
    assert buffer.add_batch(second, source_step=2)
    retry = window(172, start=128)
    assert retry["_speco_rollout_context_start"] == 128
    assert retry["_speco_global_sample_id"] == second["_speco_global_sample_id"]
    assert not buffer.add_batch(retry, source_step=2)
    assert len(buffer.get_all_data()) == 2


@pytest.mark.parametrize("rows", [0, 1])
def test_rollout_collection_checks_session_bridge_before_starting_spool(
    monkeypatch, rows
):
    monkeypatch.setattr(ingest, "get_spool", lambda *_: pytest.fail("spool started"))
    batch = SimpleNamespace(
        batch={"prompts": torch.empty((rows, 16), dtype=torch.long)},
        non_tensor_batch={},
    )
    metrics = {}
    trainer = SimpleNamespace(
        _speco_v1_batch_data=lambda batch: (None, batch),
        _speco_plan_drafter_collection=lambda _: SimpleNamespace(
            collect=True, metrics=lambda: {}
        ),
    )
    if rows:
        with pytest.raises(
            RuntimeError,
            match="_speco_rollout_hidden_session.*uni_agent_rollout_bridge",
        ):
            ingest.collect_rollout_hidden(trainer, batch, metrics)
    else:
        ingest.collect_rollout_hidden(trainer, batch, metrics)
        assert metrics["drafter/rollout_hidden_collected"] == 0


@pytest.mark.parametrize("batch_size", [10, 11])
def test_rollout_window_quota_is_validated_before_launch(monkeypatch, batch_size):
    from omegaconf import OmegaConf
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    monkeypatch.setenv("SPECO_ONLINE_ROLLOUT_HIDDEN_DIR", "/tmp/speco")
    monkeypatch.delenv("SPECO_VLLM_ACCEPTANCE_SHM_DIR", raising=False)
    prefix = "actor_rollout_ref.rollout.drafter.training."
    config = OmegaConf.from_dotlist(
        [
            "actor_rollout_ref.rollout.name=vllm",
            "actor_rollout_ref.rollout.calculate_log_probs=true",
            "actor_rollout_ref.rollout.drafter.enable=true",
            "actor_rollout_ref.rollout.drafter.enable_drafter_training=true",
            "actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK",
            prefix + "collect_hidden_states_from_rollout=true",
            prefix + "use_data_buffer=true",
            prefix + "sample_last_n_steps=1",
            prefix + "collect_interval_steps=1",
            prefix + "training_interval_steps=2",
            prefix + "hidden_state_window_tokens_per_sample=2144",
            prefix + "dspark_block_size=16",
            prefix + f"batch_size_per_gpu={batch_size}",
            "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla",
            "algorithm.rollout_correction.bypass_mode=false",
            "trainer.v1.trainer_mode=colocate_async",
        ]
    )
    if batch_size == 10:
        validate_v1_training_config(config)
    else:
        with pytest.raises(ValueError, match="batch_size_per_gpu=11.*quota of 10"):
            validate_v1_training_config(config)


def test_capture_error_disables_hooks_and_keeps_inflight_state(monkeypatch):
    from verl_speco.integration.vllm_rolling_window_capture import _capture

    events = []

    def fail():
        events.append("run")
        raise RuntimeError("capture failed")

    def drain():
        pytest.fail("hot-path capture must not drain")

    collector = SimpleNamespace(done=False, run=fail, drain=drain)
    runner = SimpleNamespace(_speco_online_rollout_collector=collector)
    _capture(runner, "run", flush=False)
    _capture(runner, "run", flush=False)
    assert events == ["run"]
    assert runner._speco_rolling_capture_disabled
    assert runner._speco_online_rollout_collector is collector


@pytest.mark.parametrize(
    "fault", ["short", "metadata", "missing", "overlap", "extent", "revision"]
)
def test_window_store_rejects_bad_files_without_losing_valid_windows(tmp_path, fault):
    import json
    import struct

    from verl_speco.trainer.v1.rollout_hidden_memory import write_window
    from verl_speco.trainer.v1.rollout_window_spool import WindowStore

    session = "same"
    good = tmp_path / "1" / session / "good.shm"
    bad = tmp_path / "1" / session / "bad.shm"
    ids = torch.arange(40)
    metadata = {
        "session": session,
        "target_revision": 1,
        "start_position": 0,
        "prompt_length": 4,
        "prompt_digest": token_digest(ids[:4]),
    }
    payload = {
        "input_ids": ids[:39].clone(),
        "next_token_ids": ids[1:].clone(),
        "hidden_states": torch.zeros((6, 39, 1), dtype=torch.bfloat16),
        "present": torch.ones(39, dtype=torch.bool),
    }
    write_window(good, metadata, payload, flush=False)
    write_window(bad, metadata, payload, flush=False)
    data = bytearray(bad.read_bytes())
    (size,) = struct.unpack_from("<I", data)
    header = json.loads(data[4 : 4 + size])
    if fault == "short":
        bad.write_bytes(data[:3])
    else:
        if fault == "metadata":
            header["metadata"] = []
        elif fault == "missing":
            del header["fields"]["present"]
        elif fault == "overlap":
            header["fields"]["present"][2] = header["fields"]["input_ids"][2]
        elif fault == "extent":
            header["fields"]["hidden_states"][1][1] *= 1000
        elif fault == "revision":
            header["metadata"]["target_revision"] = 0
        encoded = json.dumps(header).encode()
        struct.pack_into("<I", data, 0, len(encoded))
        data[4 : 4 + len(encoded)] = encoded
        bad.write_bytes(data)
    good_entry, bad_entry = (0, "good.shm", 1, session), (0, "bad.shm", 1, session)
    store = WindowStore(tmp_path)
    result = store.verify(
        [(entry, ids, ids >= 4) for entry in (bad_entry, good_entry)],
        step=2,
        rows=2144,
        width=1,
        min_version=1,
    )
    assert result[bad_entry] == (
        None,
        "revision" if fault == "revision" else "read_error",
        None,
    )
    assert result[good_entry][0] is not None


@pytest.mark.parametrize("safe_to_release", [False, True])
def test_failed_export_slot_released_only_after_copy_stream_sync(safe_to_release):
    from collections import Counter
    from contextlib import nullcontext

    from verl_speco.integration.vllm_rolling_window_capture import RolloutCollector, Slot

    inflight = object()

    def synchronize():
        assert exporter._inflight_window is inflight
        if not safe_to_release:
            raise RuntimeError("copy stream still unsafe")

    exporter = SimpleNamespace(
        writer=None,
        busy=False,
        failed=True,
        _inflight_window=inflight,
        device="npu",
        device_module=SimpleNamespace(device=lambda _: nullcontext()),
        copy_stream=SimpleNamespace(synchronize=synchronize),
    )
    collector = object.__new__(RolloutCollector)
    slot = Slot(exporter=exporter)
    collector.done = False
    collector.slots = [slot]
    collector.revision = 0
    collector.stats = Counter()
    if safe_to_release:
        collector.drain()
        assert exporter._inflight_window is None
        assert slot.exporter is None
    else:
        with pytest.raises(RuntimeError, match="copy stream still unsafe"):
            collector.drain()
        assert exporter._inflight_window is inflight
        assert slot.exporter is exporter
