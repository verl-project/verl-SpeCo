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
"""Unit regressions for target-to-drafter embedding sync."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import Shard, distribute_tensor

from verl_speco.integration import rollout_publish
from verl_speco.trainer import target_embedding_sync as sync_mod


class _DummyDrafter(torch.nn.Module):
    def __init__(
        self,
        vocab: int = 8,
        hidden: int = 4,
        dtype: torch.dtype = torch.float32,
        *,
        freeze_embed: bool = True,
    ):
        super().__init__()
        self.draft_model = torch.nn.Module()
        self.draft_model.embed_tokens = torch.nn.Embedding(vocab, hidden).to(dtype)
        self.draft_model.embed_tokens.weight.requires_grad_(not freeze_embed)
        self.draft_model.fc = torch.nn.Linear(hidden, hidden, bias=False).to(dtype)
        self.draft_model.head = torch.nn.Linear(hidden, hidden, bias=False).to(dtype)
        self.draft_model.mlp = torch.nn.Linear(hidden, hidden, bias=False).to(dtype)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self.draft_model.embed_tokens

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.draft_model.embed_tokens(input_ids)
        return self.draft_model.fc(emb)


class _DummyActor(torch.nn.Module):
    def __init__(self, vocab: int = 8, hidden: int = 4, fill: float = 1.0):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
        with torch.no_grad():
            self.model.embed_tokens.weight.fill_(fill)


def _make_trainer_stub(*, bubble: bool = True, interval: int = 1, enabled: bool = True):
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    stub = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    stub.rank = 0
    stub.buffer_version = 1
    stub.optimizer_steps_total = 1
    stub._training_device_resident = True
    stub._training_active = True
    stub.device_module = SimpleNamespace(synchronize=lambda: None)
    stub.model = _DummyDrafter(vocab=8, hidden=4, dtype=torch.float32)
    with torch.no_grad():
        stub.model.draft_model.embed_tokens.weight.zero_()
    stub._bubble_time_enabled = bubble
    stub.backend = SimpleNamespace(
        model_type="dflash",
        trains_draft_lm_head=False,
        trains_draft_embeddings=False,
    )
    stub._frozen_param_names = set() if enabled else {"model.embed_tokens.weight"}
    stub._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=enabled, interval=interval
    )
    stub._pending_target_embedding_weight = None
    stub._pending_target_embedding_weight_step = None
    stub._pending_target_embedding_row_indices = None
    stub._pending_target_embedding_source_vocab_size = None
    stub._target_embedding_weight_step = None
    stub._selected_target_embedding_weight_step = None
    stub._selected_target_embedding_required_version = None
    stub._applied_target_embedding_weight_step = None
    stub._target_embedding_snapshots = {}
    stub._target_embedding_snapshot_limit = 2
    stub._target_embedding_snapshot_host_bytes = 0
    stub._protected_target_embedding_versions = set()
    stub._protected_target_lm_head_versions = set()
    stub._target_lm_head_snapshots = {}
    stub._pending_target_lm_head_weight = None
    stub._pending_target_lm_head_row_indices = None
    stub._pending_target_lm_head_source_vocab_size = None
    stub._pending_target_lm_head_chunked_apply = False
    stub._applied_target_lm_head_weight_step = None
    stub._target_lm_head_weight_step = None
    stub._dropped_target_embedding_snapshots = 0
    stub._embed_sync_stale_versions = 0
    stub._last_target_embedding_sync_metrics = {}
    stub._last_target_embedding_sync_metrics_step = None
    stub.training_device_mesh = None
    stub._is_ddp_wrapped = lambda: False
    head_mod = SimpleNamespace(
        weight=SimpleNamespace(device=SimpleNamespace(type="accelerator"))
    )
    stub._target_lm_head_module = lambda: head_mod
    return stub


def _bind_driver_embedding_methods(driver):
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    for name in (
        "_speco_target_embedding_sync_config",
        "_speco_target_embedding_sync_enabled",
        "_speco_collect_target_embedding_row_indices",
        "_speco_protected_target_embedding_versions",
        "_speco_dispatch_target_embedding_payload",
        "_speco_start_target_embedding_weight_sync",
        "_speco_poll_target_embedding_prefetch",
        "_speco_finish_target_embedding_weight_sync",
        "_speco_wait_target_embedding_prefetch",
        "_speco_sync_target_embeddings_weight",
    ):
        setattr(driver, name, getattr(SpecoRayPPOTrainer, name).__get__(driver))
    return driver


def test_p1_cache_miss_clears_pending_and_preflight_rejects():
    from verl_speco.workers.speco_worker import SpecoWorker

    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    for ver in (1, 2):
        trainer._target_lm_head_snapshots[ver] = {
            "weight": torch.full((8, 4), float(ver)),
            "row_indices": None,
            "source_vocab_size": 8,
            "chunked_apply": False,
        }

    # Stage snapshot v2 with pending row_indices/source_vocab; v1 embedding is absent.
    trainer.sync_target_embeddings_weight(
        torch.full((2, 4), 2.0),
        global_step=2,
        defer_device_apply=True,
        row_indices=torch.tensor([0, 1], dtype=torch.long),
        source_vocab_size=8,
    )
    assert trainer._pending_target_embedding_weight is not None
    assert trainer._pending_target_embedding_weight_step == 2
    assert trainer._pending_target_embedding_row_indices is not None
    assert trainer._pending_target_embedding_source_vocab_size == 8

    # 1) Cache miss on v1 clears ALL pending fields and never applies v2.
    assert trainer.select_target_embedding_version(1) is False
    assert trainer._pending_target_embedding_weight is None
    assert trainer._pending_target_embedding_weight_step is None
    assert trainer._pending_target_embedding_row_indices is None
    assert trainer._pending_target_embedding_source_vocab_size is None
    assert trainer._target_embedding_weight_step is None
    assert trainer._selected_target_embedding_weight_step is None
    assert trainer._apply_pending_target_embedding_weight() is None
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.zeros((8, 4)),
        rtol=0,
        atol=0,
    )

    # 2) Re-stage pending v2: select_target_lm_head_version(1) MUST return False.
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0), global_step=2, defer_device_apply=True
    )
    assert trainer.select_target_lm_head_version(1) is False
    assert trainer._pending_target_embedding_weight is None
    assert trainer._apply_pending_target_embedding_weight() is None
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.zeros((8, 4)),
        rtol=0,
        atol=0,
    )

    # 3) Real SpecoWorker.preflight_drafter_training rejects mismatched v1 cleanly.
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0), global_step=2, defer_device_apply=True
    )
    worker = SimpleNamespace(
        rank=0,
        worker_incarnation="inc-0",
        enable_drafter=True,
        in_drafter_train_group=True,
        last_global_step=2,
        trainer=trainer,
    )
    plan = {
        "plan_id": "plan-v1",
        "launch": True,
        "execution_strategy": "rollout_idle_worker",
        "target_worker_ids": ("0",),
        "source_global_step": 2,
        "required_target_version": 1,
        "worker_snapshots": {
            "0": {"worker_incarnation": "inc-0", "buffer_version": 1}
        },
    }
    preflight = asyncio.run(SpecoWorker.preflight_drafter_training(worker, plan))
    assert preflight["ready"] is False
    assert preflight["reason"] == "target_version_unavailable"
    assert trainer._pending_target_embedding_weight is None
    assert trainer._apply_pending_target_embedding_weight() is None
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.zeros((8, 4)),
        rtol=0,
        atol=0,
    )


def test_p1_driver_protected_target_versions_includes_scheduled_and_pending_plans():
    dispatched: list[dict] = []

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=10,
            _speco_rollout_idle_worker_enabled=lambda: True,
            _speco_get_drafter_scheduler=lambda: SimpleNamespace(
                protected_target_lm_head_versions=lambda: (4,)
            ),
            _speco_get_drafter_runtime_state=lambda: SimpleNamespace(
                active_plan=SimpleNamespace(required_target_version=5)
            ),
            _speco_idle_continuation_plan=SimpleNamespace(required_target_version=6),
            _speco_bubble_lifecycle=SimpleNamespace(
                pending=[(SimpleNamespace(required_target_version=8), None)]
            ),
            _pending_target_lm_head_sync={"target_version": 9},
            speco_sync_target_embeddings_weight=lambda payload, global_step=None: (
                dispatched.append(dict(payload)) or []
            ),
        )
    )
    driver._speco_dispatch_target_embedding_payload(
        {"weight": torch.ones(4, 2)},
        global_step=10,
        sync_started=0.0,
        required_target_version=7,
    )
    assert dispatched[0]["protected_target_versions"] == (4, 5, 6, 7, 8, 9)

    # Worker eviction keeps protected version and interval-aligned snapshot.
    trainer = _make_trainer_stub(bubble=True, interval=2, enabled=True)
    trainer._target_embedding_snapshot_limit = 2
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0), global_step=2, defer_device_apply=True
    )
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 4.0), global_step=4, defer_device_apply=True
    )
    # Protecting required_target_version=3 with interval=2 must keep snapshot 2 alive.
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 6.0),
        global_step=6,
        defer_device_apply=True,
        protected_target_versions=(3,),
    )
    assert 2 in trainer._target_embedding_snapshots
    assert 6 in trainer._target_embedding_snapshots


def test_freeze_gate_blocks_embedding_export_stage_apply_and_v1_cache():
    from verl_speco.trainer.v1.bubble_mixin import V1BubbleMixin

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Frozen drafter must never export, stage, or publish")

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=3,
            _speco_drafter_frozen=True,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            ),
            _pending_target_embedding_sync=None,
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight=forbidden,
                get_actor_embedding_weight_async=forbidden,
            ),
            _speco_actor_rollout_method=forbidden,
            speco_sync_target_embeddings_weight=forbidden,
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    metrics, pending = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert pending is None
    assert metrics["drafter/embed_skipped"] == 1
    assert metrics["drafter/embed_staged"] == 0
    assert metrics["drafter/embed_applied"] == 0
    assert metrics["drafter/embed_synced"] == 0
    assert metrics["drafter/embed_sync_blocked_by_freeze"] == 1.0

    sync_metrics = driver._speco_sync_target_embeddings_weight()
    assert sync_metrics["drafter/embed_sync_blocked_by_freeze"] == 1.0
    assert sync_metrics["drafter/embed_skipped"] == 1

    # V1BubbleMixin._speco_v1_cache_old_policy_head respects freeze gate too.
    recorded: list[dict] = []
    v1_stub = SimpleNamespace(
        global_steps=3,
        _speco_drafter_frozen=True,
        _speco_rollout_idle_worker_enabled=lambda: True,
        _speco_bubble_clock=lambda: SimpleNamespace(now=lambda: 0.0),
        _speco_start_target_lm_head_weight_sync=lambda _plan: ({}, None),
        _speco_target_embedding_sync_enabled=lambda: True,
        _speco_start_target_embedding_weight_sync=forbidden,
        _speco_record_rollout_idle_metrics=lambda m: recorded.append(dict(m)),
    )
    V1BubbleMixin._speco_v1_cache_old_policy_head(v1_stub)
    assert len(recorded) == 1
    assert recorded[0]["drafter/embed_sync_blocked_by_freeze"] == 1.0
    assert recorded[0]["drafter/embed_skipped"] == 1


def test_async_nonblocking_sync_target_embeddings_dispatch_polling():
    # 1) Verify SpecoWorker.sync_target_embeddings_weight uses blocking=False.
    worker_src = (
        Path(__file__).resolve().parents[2]
        / "verl_speco"
        / "workers"
        / "speco_worker.py"
    )
    tree = ast.parse(worker_src.read_text(encoding="utf-8"))
    speco_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "SpecoWorker"
    )
    sync_fn = next(
        n
        for n in speco_cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "sync_target_embeddings_weight"
    )
    reg_dec = next(
        d
        for d in sync_fn.decorator_list
        if isinstance(d, ast.Call)
        and isinstance(d.func, ast.Name)
        and d.func.id == "register"
    )
    blocking_kw = next(kw for kw in reg_dec.keywords if kw.arg == "blocking")
    assert isinstance(blocking_kw.value, ast.Constant)
    assert blocking_kw.value.value is False

    # 2) Verify stage="fetch" -> pending stage="dispatch" ObjectRef polling.
    fetch_ref = object()
    dispatch_ref = object()
    ready_refs: set[object] = set()
    resolved_payload = {
        "name": "model.embed_tokens.weight",
        "weight": torch.full((8, 4), 1.5),
    }
    resolved_acks = [
        {"worker_id": "0", "accepted": True, "applied": False, "pending": True}
    ]

    def fake_ray_get(ref):
        if ref is fetch_ref:
            return [resolved_payload]
        if ref is dispatch_ref:
            return resolved_acks
        return ref

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=4,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            ),
            _pending_target_embedding_sync=None,
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight_async=lambda: fetch_ref
            ),
            _speco_actor_rollout_method=lambda _name: (lambda: fetch_ref),
            _speco_ray_refs_ready=lambda ref: ref in ready_refs,
            _ray_get_if_needed=fake_ray_get,
            _first_non_null=lambda vals: vals[0] if vals else None,
            _speco_rollout_idle_worker_enabled=lambda: True,
            speco_sync_target_embeddings_weight=lambda _p, global_step=None: (
                dispatch_ref
            ),
        )
    )
    _, pending = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert pending is not None and pending["stage"] == "fetch"
    driver._pending_target_embedding_sync = pending

    # Fetch not ready -> non-blocking poll returns {} without advancing.
    assert driver._speco_poll_target_embedding_prefetch() == {}
    assert driver._pending_target_embedding_sync["stage"] == "fetch"

    # Fence fetch -> dispatches non-blocking worker RPC, stays in stage="dispatch".
    assert driver._speco_poll_target_embedding_prefetch(block_fetch=True) == {}
    assert driver._pending_target_embedding_sync is not None
    assert driver._pending_target_embedding_sync["stage"] == "dispatch"
    assert driver._pending_target_embedding_sync["refs"] is dispatch_ref
    assert driver._speco_last_embedding_sync_step is None

    # Still pending dispatch ref -> poll returns {}.
    assert driver._speco_poll_target_embedding_prefetch() == {}
    assert driver._pending_target_embedding_sync["stage"] == "dispatch"

    # Mark dispatch ref ready -> poll resolves ACK and records synced step.
    ready_refs.add(dispatch_ref)
    done = driver._speco_poll_target_embedding_prefetch()
    assert done["drafter/embed_staged"] == 1
    assert done["drafter/embed_sync_n_acked"] == 1
    assert done["drafter/embed_sync_n_failed"] == 0
    assert driver._pending_target_embedding_sync is None
    assert driver._speco_last_embedding_sync_step == 4


def test_fsdp1_export_actor_embedding_candidate_selection(monkeypatch):
    summon_targets: list[object] = []

    class _FakeFSDP1(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module):
            super().__init__()
            self._fsdp_wrapped_module = inner

    @contextmanager
    def fake_summon(mod, *, writeback=False, recurse=True):
        del writeback, recurse
        summon_targets.append(mod)
        yield

    monkeypatch.setattr(
        sync_mod, "is_fsdp1_module", lambda m: isinstance(m, _FakeFSDP1)
    )
    monkeypatch.setattr(FSDP, "summon_full_params", staticmethod(fake_summon))

    bare_shard = _DummyActor(vocab=4, hidden=4, fill=-99.0)
    full_actor = _DummyActor(vocab=8, hidden=4, fill=3.5)
    fsdp1_wrapper = _FakeFSDP1(full_actor)

    # Case 1: actor_module (bare shard) appears BEFORE actor_module_fsdp (FSDP1).
    worker_fsdp1 = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config={"actor": {"strategy": "fsdp"}, "model": {"lora_rank": 0}},
        actor=SimpleNamespace(
            actor_module=bare_shard,
            actor_module_fsdp=fsdp1_wrapper,
            engine=None,
        ),
    )
    payload = rollout_publish.export_actor_embedding_weight(worker_fsdp1)
    assert payload is not None
    assert payload["export_strategy"] == "direct_fsdp1"
    assert summon_targets == [fsdp1_wrapper]
    torch.testing.assert_close(
        payload["weight"], torch.full((8, 4), 3.5), rtol=0, atol=0
    )

    # Case 2: FSDP1 worker with only bare actor_module falls back to engine exporter.
    engine_full = torch.full((8, 4), 7.0)
    worker_engine_fallback = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config={"actor": {"strategy": "fsdp"}, "model": {"lora_rank": 0}},
        actor=SimpleNamespace(
            actor_module=bare_shard,
            engine=SimpleNamespace(
                get_per_tensor_param=lambda **_kw: (
                    [("model.embed_tokens.weight", engine_full)],
                    None,
                )
            ),
        ),
    )
    payload_eng = rollout_publish.export_actor_embedding_weight(
        worker_engine_fallback
    )
    assert payload_eng is not None
    assert payload_eng["export_strategy"] == "engine_full_param"
    torch.testing.assert_close(payload_eng["weight"], engine_full, rtol=0, atol=0)


def _distributed_publish_patterns_worker(rank: int, rendezvous: str):
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer
    from verl_speco.trainer.publish_state import export_fsdp2_publish_state

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (2,))
        model = torch.nn.Module()
        for name, rows, req_grad in (
            ("embed_tokens", 8, False),
            ("fc", 4, True),
            ("head", 4, True),
            ("mlp", 4, True),
        ):
            layer = torch.nn.Linear(4, rows, bias=False)
            w = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4) / 8.0
            layer.weight = torch.nn.Parameter(
                distribute_tensor(w, mesh, [Shard(0)]), requires_grad=req_grad
            )
            setattr(model, name, layer)

        trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
        trainer.rank = rank
        trainer._frozen_param_names = set()
        trainer.backend = SimpleNamespace(
            model_type="dflash",
            trains_draft_lm_head=False,
            trains_draft_embeddings=False,
        )
        trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
            enabled=True
        )
        pub_enabled = export_fsdp2_publish_state(
            model,
            is_frozen=trainer._is_frozen_publish_param,
            trains_lm_head=False,
            patterns=["*fc*", "*head*"],
            dtype=None,
            include_synced_embeddings=True,
        )
        trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
            enabled=False
        )
        pub_disabled = export_fsdp2_publish_state(
            model,
            is_frozen=trainer._is_frozen_publish_param,
            trains_lm_head=False,
            patterns=["*fc*", "*head*"],
            dtype=None,
            include_synced_embeddings=False,
        )
        if rank == 0:
            assert pub_enabled is not None
            assert set(pub_enabled) == {
                "embed_tokens.weight",
                "fc.weight",
                "head.weight",
            }
            assert pub_disabled is not None
            assert set(pub_disabled) == {"fc.weight", "head.weight"}
    finally:
        dist.destroy_process_group()


def test_publish_param_name_patterns_preserves_synced_embedding(tmp_path: Path):
    # 1) Unsharded _get_trainable_state_dict and get_model_state_dict pattern filter.
    trainer = _make_trainer_stub(bubble=False, enabled=True)
    trainer.config = SimpleNamespace(
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(
                training={
                    "publish_param_name_patterns": ["*fc*", "*head*"],
                    "publish_dtype": None,
                }
            )
        )
    )
    trainable = trainer._get_trainable_state_dict()
    assert "draft_model.embed_tokens.weight" in trainable
    filtered = trainer.get_model_state_dict()
    assert filtered is not None
    assert "draft_model.embed_tokens.weight" in filtered
    assert "draft_model.fc.weight" in filtered
    assert "draft_model.head.weight" in filtered
    assert "draft_model.mlp.weight" not in filtered

    # 2) FSDP2 selective export_fsdp2_publish_state across 2 Gloo ranks.
    rendezvous = (tmp_path / "gloo_pub_patterns").as_uri()
    mp.spawn(
        _distributed_publish_patterns_worker,
        args=(rendezvous,),
        nprocs=2,
        join=True,
    )


def test_row_restricted_metrics_and_snapshot_host_bytes_accounting():
    trainer = _make_trainer_stub(bubble=True, enabled=True)
    full_w = torch.full((12, 4), 1.0, dtype=torch.float32)
    sparse_rows = torch.tensor([1, 5, 9], dtype=torch.long)
    sparse_w = torch.full((3, 4), 2.0, dtype=torch.float32)

    # Full snapshot bytes: 12 * 4 * 4 = 192 bytes.
    ack_full = trainer.sync_target_embeddings_weight(
        full_w, global_step=1, defer_device_apply=True
    )
    assert ack_full["row_restricted"] is False
    assert ack_full["publish_stale_rows"] == 0
    assert ack_full["snapshot_host_bytes"] == 12 * 4 * 4

    # Compact row-restricted snapshot stores only selected rows + indices.
    ack_sparse = trainer.sync_target_embeddings_weight(
        sparse_w,
        global_step=2,
        defer_device_apply=True,
        row_indices=sparse_rows,
        source_vocab_size=12,
    )
    expected_sparse_bytes = 3 * 4 * 4 + 3 * 8
    assert ack_sparse["row_restricted"] is True
    assert ack_sparse["publish_stale_rows"] == 9
    assert ack_sparse["snapshot_host_bytes"] == 12 * 4 * 4 + expected_sparse_bytes

    # Aggregated metrics expose row_restricted, publish_stale_rows, and host bytes.
    agg = sync_mod.aggregate_embedding_sync_metrics(
        [{**ack_sparse, "worker_id": "0"}], expected_workers=("0",)
    )
    assert agg["drafter/embed_sync_row_restricted"] == 1.0
    assert agg["drafter/embed_sync_publish_stale_rows"] == 9
    assert agg["drafter/embed_snapshot_host_bytes"] == ack_sparse["snapshot_host_bytes"]

    # Evicting v1 drops host bytes down to v2 + v3 only (distinct storage).
    sparse_rows_v3 = torch.tensor([2, 6, 10], dtype=torch.long)
    sparse_w_v3 = torch.full((3, 4), 3.0, dtype=torch.float32)
    ack_v3 = trainer.sync_target_embeddings_weight(
        sparse_w_v3,
        global_step=3,
        defer_device_apply=True,
        row_indices=sparse_rows_v3,
        source_vocab_size=12,
    )
    assert set(trainer._target_embedding_snapshots) == {2, 3}
    assert ack_v3["snapshot_host_bytes"] == 2 * expected_sparse_bytes


def test_d2t_permutation_ordering_and_t2d_only_fail_fast():
    from verl_speco.data.preprocessing import process_token_dict_to_mappings

    src = torch.arange(40, dtype=torch.float32).reshape(10, 4)

    # Non-prefix permutation target IDs [5, 1, 3] -> EAGLE-3 offsets [5, 0, 1].
    target_ids = torch.tensor([5, 1, 3], dtype=torch.long)
    d2t_offsets = target_ids - torch.arange(3, dtype=torch.long)
    t2d = torch.zeros(10, dtype=torch.bool)
    t2d[target_ids] = True

    drafter = _DummyDrafter(vocab=3, hidden=4)
    drafter.draft_model.d2t = d2t_offsets
    drafter.draft_model.t2d = t2d
    res = sync_mod.apply_target_embedding_weight(drafter, src)
    assert res["applied"] is True
    torch.testing.assert_close(
        drafter.draft_model.embed_tokens.weight, src[target_ids], rtol=0, atol=0
    )

    # Repo mapping generator round-trip.
    gen_d2t, gen_t2d = process_token_dict_to_mappings(
        Counter({7: 10, 2: 8, 9: 5, 4: 2}), draft_vocab_size=4, target_vocab_size=10
    )
    drafter_gen = _DummyDrafter(vocab=4, hidden=4)
    drafter_gen.draft_model.d2t = gen_d2t
    drafter_gen.draft_model.t2d = gen_t2d
    sync_mod.apply_target_embedding_weight(drafter_gen, src)
    torch.testing.assert_close(
        drafter_gen.draft_model.embed_tokens.weight,
        src[torch.arange(4) + gen_d2t],
        rtol=0,
        atol=0,
    )

    # t2d without d2t fails fast.
    t2d_only = _DummyDrafter(vocab=3, hidden=4)
    t2d_only.draft_model.t2d = t2d
    with pytest.raises(ValueError, match="without d2t"):
        sync_mod.apply_target_embedding_weight(t2d_only, src)

    # Out-of-range d2t fails fast.
    bad_range = _DummyDrafter(vocab=3, hidden=4)
    bad_range.draft_model.d2t = torch.tensor([10, 0, 0], dtype=torch.long)
    with pytest.raises(ValueError, match="out-of-range"):
        sync_mod.apply_target_embedding_weight(bad_range, src)


def test_interval_gt_1_metrics_report_once_without_drop_or_leak():
    trainer = _make_trainer_stub(bubble=True, interval=2, enabled=True)
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.5), global_step=2, defer_device_apply=True
    )
    assert trainer.select_target_embedding_version(3) is True
    assert trainer._selected_target_embedding_weight_step == 2
    assert trainer._selected_target_embedding_required_version == 3

    applied = trainer._apply_pending_target_embedding_weight(
        record_for_training_rpc=True
    )
    assert applied is not None and applied["applied"] is True
    reported = trainer.pop_target_embedding_sync_metrics(plan_step=3)
    assert reported["drafter/embed_applied"] == 1
    assert reported["drafter/embed_sync_required_version"] == 3
    assert reported["drafter/embed_sync_applied_version"] == 2
    # Second pop returns empty dict (no leak to subsequent training RPC).
    assert trainer.pop_target_embedding_sync_metrics(plan_step=4) == {}


def test_aggregate_embedding_sync_metrics_deduplicates_worker_id():
    ack0 = {"worker_id": "0", "accepted": True, "applied": True, "global_step": 5}
    ack1 = {"worker_id": "1", "accepted": True, "applied": True, "global_step": 5}

    dedup = sync_mod.aggregate_embedding_sync_metrics(
        [ack0, dict(ack0), ack1], expected_workers=("0", "1")
    )
    assert dedup["drafter/embed_staged"] == 1
    assert dedup["drafter/embed_applied"] == 1
    assert dedup["drafter/embed_sync_n_acked"] == 2
    assert dedup["drafter/embed_sync_n_expected"] == 2
    assert dedup["drafter/embed_sync_n_failed"] == 0

    missing_w1 = sync_mod.aggregate_embedding_sync_metrics(
        [ack0, dict(ack0)], expected_workers=("0", "1")
    )
    assert missing_w1["drafter/embed_staged"] == 0
    assert missing_w1["drafter/embed_sync_n_acked"] == 1
    assert missing_w1["drafter/embed_sync_n_failed"] == 1


def _distributed_ddp_inplace_resize_worker(rank: int, rendezvous: str):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=1,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
    )
    try:
        model = _DummyDrafter(vocab=6, hidden=4, freeze_embed=True)
        ddp_model = torch.nn.parallel.DistributedDataParallel(model)
        emb_ref = model.get_input_embeddings()

        src = torch.arange(40, dtype=torch.float32).reshape(10, 4) / 10.0
        res = sync_mod.apply_target_embedding_weight(ddp_model, src, global_step=1)
        assert res["applied"] is True
        assert res["resized_from_rows"] == 6
        # In-place resize preserves nn.Embedding identity & cached reference.
        assert model.get_input_embeddings() is emb_ref
        assert emb_ref.num_embeddings == 10
        assert tuple(emb_ref.weight.shape) == (10, 4)
        assert emb_ref.weight.requires_grad is False
        torch.testing.assert_close(emb_ref.weight, src, rtol=0, atol=0)

        # Forward + backward with newly expanded token IDs succeeds under DDP.
        out = ddp_model(torch.tensor([[0, 7, 9]], dtype=torch.long))
        out.square().sum().backward()
        assert model.draft_model.fc.weight.grad is not None
        assert bool(torch.isfinite(model.draft_model.fc.weight.grad).all().item())
        assert emb_ref.weight.grad is None

        # Trainable embedding wrapped in DDP fails fast on resize.
        trainable_model = _DummyDrafter(vocab=6, hidden=4, freeze_embed=False)
        ddp_trainable = torch.nn.parallel.DistributedDataParallel(trainable_model)
        with pytest.raises(RuntimeError, match="DistributedDataParallel"):
            sync_mod._resize_embedding_module(
                ddp_trainable,
                trainable_model.draft_model.embed_tokens.weight,
                10,
            )
    finally:
        dist.destroy_process_group()


def test_inplace_embedding_resize_ddp_forward_backward_and_trainable_guard(
    tmp_path: Path,
):
    rendezvous = (tmp_path / "gloo_ddp_resize").as_uri()
    mp.spawn(
        _distributed_ddp_inplace_resize_worker,
        args=(rendezvous,),
        nprocs=1,
        join=True,
    )


def test_actor_uses_lora_string_rank_and_embedding_keys_dependency():
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": "8"}}) is True
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": " 16 "}}) is True
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": "0"}}) is False
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": "  "}}) is False
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": "none"}}) is False
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": True}}) is False
    assert sync_mod.actor_uses_lora({"model": {"lora_rank": 8}}) is True

    # utils.embedding_keys never pulls in verl_speco.trainer or transformers.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import verl_speco.utils.embedding_keys as ek; "
                "assert 'verl_speco.trainer' not in sys.modules; "
                "assert 'verl_speco.models' not in sys.modules; "
                "assert ek.is_embedding_param_name('model.embed_tokens.weight')"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr

    from verl_speco.utils.embedding_keys import CANONICAL_EMBEDDING_PARAM_NAMES

    assert CANONICAL_EMBEDDING_PARAM_NAMES is sync_mod.CANONICAL_EMBEDDING_PARAM_NAMES


def test_prepare_hot_drafter_target_head_alignment_and_subset_dtensor_deferral(
    monkeypatch,
):
    from verl_speco.workers.speco_worker import SpecoWorker

    # Sub-case A: Full unsharded worker prepares head + embedding cleanly.
    trainer = _make_trainer_stub(bubble=True, interval=2, enabled=True)
    for ver in (2, 3):
        trainer._target_lm_head_snapshots[ver] = {
            "weight": torch.full((8, 4), float(ver)),
            "row_indices": None,
            "source_vocab_size": 8,
            "chunked_apply": False,
        }
    trainer._apply_pending_target_lm_head_weight = lambda: (
        setattr(
            trainer,
            "_applied_target_lm_head_weight_step",
            trainer._target_lm_head_weight_step,
        )
        or True
    )
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0), global_step=2, defer_device_apply=True
    )
    worker = SimpleNamespace(rank=0, enable_drafter=True, trainer=trainer)
    # interval=2: target_version=3 legitimately selects cached embedding v2.
    res_aligned = SpecoWorker.prepare_hot_drafter_target_head(worker, ("0",), 3)
    assert res_aligned["prepared"] is True
    assert res_aligned["embed_apply_deferred"] is False
    assert res_aligned["embed_applied_version"] == 2
    assert trainer._applied_target_embedding_weight_step == 2
    assert trainer._pending_target_embedding_weight is None

    # Sub-case B: Embedding cache miss while head exists returns prepared=False.
    trainer_miss = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer_miss._target_lm_head_snapshots[1] = {
        "weight": torch.full((8, 4), 1.0),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    trainer_miss._apply_pending_target_lm_head_weight = lambda: (
        setattr(
            trainer_miss,
            "_applied_target_lm_head_weight_step",
            trainer_miss._target_lm_head_weight_step,
        )
        or True
    )
    trainer_miss.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0), global_step=2, defer_device_apply=True
    )
    worker_miss = SimpleNamespace(rank=0, enable_drafter=True, trainer=trainer_miss)
    res_miss = SpecoWorker.prepare_hot_drafter_target_head(worker_miss, ("0",), 1)
    assert res_miss["prepared"] is False
    assert trainer_miss._pending_target_embedding_weight is None
    torch.testing.assert_close(
        trainer_miss.model.draft_model.embed_tokens.weight,
        torch.zeros((8, 4)),
        rtol=0,
        atol=0,
    )

    # Sub-case C: Subset worker_ids on a 2-rank DTensor mesh MUST defer (no all_reduce).
    class _FakeMesh:
        def __init__(self, ranks: list[int]):
            self.mesh = torch.tensor(ranks, dtype=torch.long)
            self.device_type = "cpu"

        def size(self, dim: int | None = None) -> int:
            return int(self.mesh.numel())

    dtensor_mesh = _FakeMesh([0, 1])
    dtensor_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    dtensor_param.device_mesh = dtensor_mesh
    dtensor_param.placements = (Shard(0),)
    dtensor_param.to_local = lambda: dtensor_param.data
    dtensor_model = torch.nn.Module()
    dtensor_model.embed_tokens = torch.nn.Module()
    dtensor_model.embed_tokens.weight = dtensor_param
    assert sync_mod.worker_ids_cover_embedding_mesh(dtensor_model, ("0",)) is False
    assert (
        sync_mod.worker_ids_cover_embedding_mesh(dtensor_model, ("0", "1")) is True
    )

    trainer_sub = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer_sub.model = dtensor_model
    trainer_sub._target_lm_head_snapshots[2] = {
        "weight": torch.full((8, 4), 2.0),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    trainer_sub._apply_pending_target_lm_head_weight = lambda: (
        setattr(
            trainer_sub,
            "_applied_target_lm_head_weight_step",
            trainer_sub._target_lm_head_weight_step,
        )
        or True
    )
    trainer_sub.sync_target_embeddings_weight(
        torch.full((8, 4), 5.0), global_step=2, defer_device_apply=True
    )

    def forbid_all_reduce(*_args, **_kwargs):
        raise AssertionError("Subset prepare_hot_drafter_target_head must not deadlock")

    monkeypatch.setattr(dist, "all_reduce", forbid_all_reduce)
    worker_sub = SimpleNamespace(rank=0, enable_drafter=True, trainer=trainer_sub)
    res_sub = SpecoWorker.prepare_hot_drafter_target_head(worker_sub, ("0",), 2)
    assert res_sub["embed_apply_deferred"] is True
    assert res_sub["prepared"] is False
    assert trainer_sub._pending_target_embedding_weight is not None
    assert trainer_sub._applied_target_embedding_weight_step is None

    # Full-mesh activate_training_model later applies the deferred pending weight.
    applied_steps: list[int | None] = []
    trainer_sub._apply_pending_target_embedding_weight = (
        lambda *, record_for_training_rpc=True: (
            applied_steps.append(trainer_sub._pending_target_embedding_weight_step),
            setattr(trainer_sub, "_pending_target_embedding_weight", None),
            setattr(trainer_sub, "_applied_target_embedding_weight_step", 2),
        )
    )
    assert asyncio.run(trainer_sub.activate_training_model()) is True
    assert applied_steps == [2]
    assert trainer_sub._applied_target_embedding_weight_step == 2
