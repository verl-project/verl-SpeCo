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
    stub._has_ever_applied_target_embedding = False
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
    stub._target_embedding_seed_fallback_version = None
    stub._last_target_version_miss_reason = None
    stub._activation_participating_worker_ids = None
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
        "_speco_reap_deferred_embedding_syncs",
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
        pub_frozen_sync = export_fsdp2_publish_state(
            model,
            is_frozen=trainer._is_frozen_publish_param,
            trains_lm_head=False,
            patterns=["*fc*", "*head*"],
            dtype=None,
        )
        trainer.backend = SimpleNamespace(
            model_type="peagle",
            trains_draft_lm_head=False,
            trains_draft_embeddings=True,
        )
        trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
            enabled=False
        )
        pub_trainable_embed = export_fsdp2_publish_state(
            model,
            is_frozen=trainer._is_frozen_publish_param,
            trains_lm_head=False,
            patterns=["*embed_tokens*", "*fc*", "*head*"],
            dtype=None,
        )
        if rank == 0:
            # Frozen-embedding drafters NEVER hot-publish Actor-owned embed_tokens,
            # even when sync_target_embeddings=True (prevents rollout rollback).
            assert pub_frozen_sync is not None
            assert set(pub_frozen_sync) == {"fc.weight", "head.weight"}
            # Trainable-embedding drafters (P-EAGLE) own and publish embed_tokens.
            assert pub_trainable_embed is not None
            assert set(pub_trainable_embed) == {
                "embed_tokens.weight",
                "fc.weight",
                "head.weight",
            }
    finally:
        dist.destroy_process_group()


def test_publish_param_name_patterns_preserves_synced_embedding(tmp_path: Path):
    # 1) Unsharded _get_trainable_state_dict and get_model_state_dict:
    #    frozen-embedding drafter excludes embed_tokens from hot publish even when
    #    sync_target_embeddings=True, while offline full state dict keeps it.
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
    assert "draft_model.embed_tokens.weight" not in trainable
    filtered = trainer.get_model_state_dict()
    assert filtered is not None
    assert "draft_model.embed_tokens.weight" not in filtered
    assert "draft_model.fc.weight" in filtered
    assert "draft_model.head.weight" in filtered
    assert "draft_model.mlp.weight" not in filtered
    full_ckpt_state = trainer._get_full_model_state_dict()
    assert "draft_model.embed_tokens.weight" in full_ckpt_state

    # Trainable-embedding drafter (P-EAGLE) keeps embed_tokens in hot publish.
    trainer.backend = SimpleNamespace(
        model_type="peagle",
        trains_draft_lm_head=False,
        trains_draft_embeddings=True,
    )
    trainer._frozen_param_names = set()
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=False
    )
    assert "draft_model.embed_tokens.weight" in trainer._get_trainable_state_dict()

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
    assert res_sub["embed_prepared"] is False
    assert res_sub["prepared"] is True
    assert trainer_sub._pending_target_embedding_weight is not None
    assert trainer_sub._applied_target_embedding_weight_step is None

    # Full-mesh activate_training_model later applies the deferred pending weight.
    applied_steps: list[int | None] = []
    trainer_sub._apply_pending_target_embedding_weight = (
        lambda *, record_for_training_rpc=True, participating_worker_ids=None: (
            applied_steps.append(trainer_sub._pending_target_embedding_weight_step),
            setattr(trainer_sub, "_pending_target_embedding_weight", None),
            setattr(trainer_sub, "_applied_target_embedding_weight_step", 2),
        )
    )
    assert asyncio.run(trainer_sub.activate_training_model()) is True
    assert applied_steps == [2]
    assert trainer_sub._applied_target_embedding_weight_step == 2


def test_r3_interval_gt_1_startup_first_sync_and_seed_fallback():
    from verl_speco.workers.speco_worker import SpecoWorker

    cfg = sync_mod.TargetEmbeddingSyncConfig(enabled=True, interval=5)

    # 1) plan_embedding_sync runs immediately on first eligible step (interval=5).
    p1 = sync_mod.plan_embedding_sync(cfg, global_step=1, last_synced_step=None)
    assert p1.should_run is True
    assert p1.reason == "first_sync"

    # Step 0 still stays gated even before first_sync.
    p0 = sync_mod.plan_embedding_sync(cfg, global_step=0, last_synced_step=None)
    assert p0.should_run is False
    assert p0.reason == "interval_gated"

    # Duplicate while first_sync is pending is still suppressed.
    p1_dup = sync_mod.plan_embedding_sync(
        cfg, global_step=1, last_synced_step=None, pending_step=1
    )
    assert p1_dup.should_run is False
    assert p1_dup.reason == "duplicate_step"

    # After first_sync completes at step 1, intermediate steps follow interval=5.
    p2 = sync_mod.plan_embedding_sync(cfg, global_step=2, last_synced_step=1)
    assert p2.should_run is False
    assert p2.reason == "interval_gated"
    p5 = sync_mod.plan_embedding_sync(cfg, global_step=5, last_synced_step=1)
    assert p5.should_run is True
    assert p5.reason == "ready"

    # 2) Seed fallback when interval=5 and no embedding snapshot has landed yet.
    trainer = _make_trainer_stub(bubble=True, interval=5, enabled=True)
    with torch.no_grad():
        trainer.model.draft_model.embed_tokens.weight.fill_(1.25)
    trainer._target_lm_head_snapshots[1] = {
        "weight": torch.full((8, 4), 1.0),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    assert trainer.select_target_lm_head_version(1) is True
    assert trainer._pending_target_embedding_weight is None
    assert trainer._applied_target_embedding_weight_step is None
    seed_metrics = trainer.pop_target_embedding_sync_metrics(plan_step=1)
    assert seed_metrics["drafter/embed_sync_seed_fallback"] == 1
    assert seed_metrics["drafter/embed_sync_required_version"] == 1
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.full((8, 4), 1.25),
        rtol=0,
        atol=0,
    )

    # Worker preflight does NOT reject version=1 with target_version_unavailable.
    trainer.get_training_data_status = lambda **_kw: {
        "data_version": 1,
        "trainable_batches": 1,
    }
    trainer.reserve_training_data = lambda **_kw: {"reserved_samples": 4}
    trainer._apply_pending_target_lm_head_weight = lambda: (
        setattr(trainer, "_applied_target_lm_head_weight_step", 1) or True
    )
    worker = SimpleNamespace(
        rank=0,
        worker_incarnation="inc-0",
        enable_drafter=True,
        in_drafter_train_group=True,
        last_global_step=1,
        device_name="cpu",
        training_group_ranks=[0],
        _reclaim_control_lock=lambda: _null_ctx(),
        _bubble_cost_clock=SimpleNamespace(now=lambda: 0.0),
        trainer=trainer,
    )
    plan = {
        "plan_id": "plan-interval5-v1",
        "launch": True,
        "execution_strategy": "rollout_idle_worker",
        "target_worker_ids": ("0",),
        "source_global_step": 1,
        "data_version": 1,
        "required_target_version": 1,
        "max_batches": 1,
        "min_batches": 1,
        "worker_snapshots": {
            "0": {
                "worker_incarnation": "inc-0",
                "buffer_version": 1,
                "data_version": 1,
            }
        },
    }
    preflight = asyncio.run(SpecoWorker.preflight_drafter_training(worker, plan))
    assert preflight["ready"] is True
    assert preflight["reason"] == "ready"


@contextmanager
def _null_ctx():
    yield


def test_r3_cross_step_pending_dispatch_reap_and_error_surfacing():
    # Sub-case A: Previous step's ready stage="dispatch" is reaped non-blockingly
    # before starting the next step, preserving namespaced ACK metrics without
    # clobbering current-step metrics, and advancing last_synced_step.
    prev_dispatch_ref = object()
    next_fetch_ref = object()
    reaped_refs: list[object] = []

    def fake_ray_get(ref):
        reaped_refs.append(ref)
        if ref is prev_dispatch_ref:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": False,
                    "pending": True,
                    "global_step": 1,
                }
            ]
        return ref

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=2,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1, row_restricted=True
            ),
            _pending_target_embedding_sync={
                "stage": "dispatch",
                "refs": prev_dispatch_ref,
                "sync_started": 0.0,
                "global_step": 1,
                "target_worker_ids": ("0",),
                "required_target_version": 1,
            },
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight_async=lambda *_args: next_fetch_ref
            ),
            _speco_actor_rollout_method=lambda _name: (lambda *_args: next_fetch_ref),
            speco_get_drafter_target_embedding_row_indices=lambda: [
                {"row_indices": torch.tensor([0, 2], dtype=torch.long)}
            ],
            _ray_get_if_needed=fake_ray_get,
            _speco_ray_refs_ready=lambda ref: ref is prev_dispatch_ref,
            _first_non_null=lambda vals: vals[0] if vals else None,
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    metrics, next_pending = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert reaped_refs[0] is prev_dispatch_ref
    assert driver._speco_last_embedding_sync_step == 1
    # Current step's start metrics stay intact (not overwritten by reaped prev step).
    assert metrics["drafter/embed_staged"] == 0
    assert metrics["drafter/embed_applied"] == 0
    assert metrics["drafter/embed_skipped"] == 0
    assert metrics["drafter/embed_sync_reaped_staged"] == 1
    assert metrics["drafter/embed_sync_reaped_n_acked"] == 1
    assert metrics["drafter/embed_sync_reaped_prev_step"] == 1
    assert metrics["timing_s/drafter_embed_sync_reap_prev"] >= 0.0
    assert metrics["timing_s/drafter_sync_target_embeddings_row_indices"] >= 0.0
    assert next_pending is not None
    assert next_pending["global_step"] == 2
    assert next_pending["fetch_refs"] is next_fetch_ref
    assert next_pending["row_indices_elapsed"] >= 0.0

    # Under interval=5, reaping ready step 1 advances last_synced_step=1 so step 2
    # becomes interval_gated instead of re-running first_sync, keeping embed_skipped=1.
    driver_int5 = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=2,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=5
            ),
            _pending_target_embedding_sync={
                "stage": "dispatch",
                "refs": prev_dispatch_ref,
                "sync_started": 0.0,
                "global_step": 1,
                "target_worker_ids": ("0",),
                "required_target_version": 1,
            },
            _speco_last_embedding_sync_step=None,
            _ray_get_if_needed=fake_ray_get,
            _speco_ray_refs_ready=lambda ref: ref is prev_dispatch_ref,
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    int5_metrics, int5_pending = driver_int5._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert int5_pending is None
    assert driver_int5._speco_last_embedding_sync_step == 1
    assert int5_metrics["drafter/embed_skipped"] == 1
    assert int5_metrics["drafter/embed_staged"] == 0
    assert int5_metrics["drafter/embed_sync_reaped_staged"] == 1
    assert int5_metrics["drafter/embed_sync_reaped_prev_step"] == 1

    # Sub-case B: Worker exception on previous ready pending dispatch surfaces
    # instead of being silently lost on overwrite, and does not stay stuck.
    failing_ref = object()

    def failing_ray_get(ref):
        if ref is failing_ref:
            raise RuntimeError("worker embedding apply boom")
        return ref

    driver_err = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=3,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            ),
            _pending_target_embedding_sync={
                "stage": "dispatch",
                "refs": failing_ref,
                "sync_started": 0.0,
                "global_step": 2,
                "target_worker_ids": ("0",),
                "required_target_version": 2,
            },
            _speco_last_embedding_sync_step=1,
            _ray_get_if_needed=failing_ray_get,
            _speco_ray_refs_ready=lambda ref: ref is failing_ref,
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    with pytest.raises(RuntimeError, match="worker embedding apply boom"):
        driver_err._speco_start_target_embedding_weight_sync(None, async_prefetch=True)
    assert driver_err._pending_target_embedding_sync is None
    assert driver_err._deferred_embedding_reaps == []


def test_r3_applied_version_with_evicted_snapshot_and_driver_protection():
    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer._target_embedding_snapshot_limit = 2
    for ver in (2, 3, 4):
        trainer._target_lm_head_snapshots[ver] = {
            "weight": torch.full((8, 4), float(ver)),
            "row_indices": None,
            "source_vocab_size": 8,
            "chunked_apply": False,
        }

    # Sync and apply version 2 into the drafter model.
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0), global_step=2, defer_device_apply=True
    )
    assert trainer.select_target_lm_head_version(2) is True
    applied = trainer._apply_pending_target_embedding_weight(
        record_for_training_rpc=True
    )
    assert applied is not None and applied["applied"] is True
    assert trainer._applied_target_embedding_weight_step == 2

    # Subsequent deferred syncs (v3, v4) evict v2 from _target_embedding_snapshots,
    # while model still holds v2 (neither v3 nor v4 has been applied).
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 3.0), global_step=3, defer_device_apply=True
    )
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 4.0), global_step=4, defer_device_apply=True
    )
    assert 2 not in trainer._target_embedding_snapshots
    assert trainer._applied_target_embedding_weight_step == 2
    assert trainer._pending_target_embedding_weight_step == 4

    # Re-selecting already-applied version 2 succeeds without a snapshot and
    # clears pending v4 so v4 is never mistakenly applied.
    assert trainer.select_target_embedding_version(2) is True
    assert trainer._pending_target_embedding_weight is None
    assert trainer.select_target_lm_head_version(2) is True
    assert trainer._apply_pending_target_embedding_weight() is None
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.full((8, 4), 2.0),
        rtol=0,
        atol=0,
    )

    # Driver _speco_protected_target_embedding_versions tracks scheduler/pending
    # versions (worker applied shortcut handles already-applied versions).
    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            _pending_target_lm_head_sync={"target_version": 3},
            _speco_get_drafter_scheduler=lambda: SimpleNamespace(
                protected_target_lm_head_versions=lambda: (4,)
            ),
        )
    )
    assert driver._speco_protected_target_embedding_versions() == (3, 4)


def test_r3_subset_deferral_single_warning_and_safe_point_no_retry_spam(
    monkeypatch, caplog
):
    import logging

    from verl_speco.trainer.scheduler import DrafterScheduler
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from verl_speco.workers.speco_worker import SpecoWorker

    class _FakeMesh:
        def __init__(self, ranks: list[int]):
            self.mesh = torch.tensor(ranks, dtype=torch.long)
            self.device_type = "cpu"

    dtensor_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    dtensor_param.device_mesh = _FakeMesh([0, 1])
    dtensor_param.placements = (Shard(0),)
    dtensor_param.to_local = lambda: dtensor_param.data
    dtensor_model = torch.nn.Module()
    dtensor_model.embed_tokens = torch.nn.Module()
    dtensor_model.embed_tokens.weight = dtensor_param

    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer.model = dtensor_model
    for ver in (2, 3):
        trainer._target_lm_head_snapshots[ver] = {
            "weight": torch.full((8, 4), float(ver)),
            "row_indices": None,
            "source_vocab_size": 8,
            "chunked_apply": False,
        }
        trainer.sync_target_embeddings_weight(
            torch.full((8, 4), float(ver)), global_step=ver, defer_device_apply=True
        )
    trainer._apply_pending_target_lm_head_weight = lambda: (
        setattr(
            trainer,
            "_applied_target_lm_head_weight_step",
            trainer._target_lm_head_weight_step,
        )
        or True
    )
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda *_a, **_kw: pytest.fail("Subset deferral must not call all_reduce"),
    )
    worker = SimpleNamespace(
        rank=0,
        enable_drafter=True,
        trainer=trainer,
        _logged_subset_embed_deferral=False,
    )

    with caplog.at_level(logging.WARNING, logger="verl_speco.workers.speco_worker"):
        r1 = SpecoWorker.prepare_hot_drafter_target_head(worker, ("0",), 2)
        r2 = SpecoWorker.prepare_hot_drafter_target_head(worker, ("0",), 3)
    assert r1["prepared"] is True
    assert r1["embed_apply_deferred"] is True
    assert r1["embed_prepared"] is False
    assert r2["prepared"] is True
    assert r2["embed_apply_deferred"] is True
    defer_warnings = [
        rec
        for rec in caplog.records
        if rec.levelno == logging.WARNING
        and "deferred hot embedding apply on subset workers" in rec.getMessage()
    ]
    assert len(defer_warnings) == 1

    # Driver safe-point records hot head for version 2 and skips repeated retries.
    scheduler = DrafterScheduler()
    group = ("0",)
    scheduler._idle_worker_writer_group = group
    scheduler._idle_worker_hot_prewarmed_groups.add(group)
    scheduler._training_quota_data_version = 2
    scheduler._training_quota_debt_steps = 4
    prep_calls: list[tuple[tuple[str, ...], int]] = []

    def fake_prepare(workers, target):
        prep_calls.append((workers, target))
        return [SpecoWorker.prepare_hot_drafter_target_head(worker, workers, target)]

    driver = SimpleNamespace(
        global_steps=2,
        _pending_target_lm_head_sync=None,
        _pending_drafter_publish_refs=None,
        _speco_rollout_idle_worker_enabled=lambda: True,
        _speco_drafter_schedule_config=lambda: SimpleNamespace(
            idle_worker_keep_hot_between_plans=True
        ),
        _speco_get_drafter_scheduler=lambda: scheduler,
        _speco_get_drafter_runtime_state=lambda: SimpleNamespace(active_plan=None),
        _speco_target_lm_head_ready_for_workers=lambda _t, _w: True,
        _require_speco_worker_group=lambda: SimpleNamespace(
            prepare_hot_drafter_target_head=fake_prepare
        ),
        _ray_get_if_needed=lambda refs: refs,
    )
    safe_point = SpecoRayPPOTrainer._speco_prepare_hot_writer_head_at_safe_point.__get__(
        driver
    )
    first_res = safe_point()
    assert first_res["bubble/hot_writer_head_prepared"] == 1
    assert first_res["bubble/hot_writer_embed_deferred"] == 1
    assert scheduler._idle_worker_last_target_version[group] == 2
    assert safe_point() == {}
    assert prep_calls == [(group, 2)]


def test_r3_preflight_distinguishes_embedding_vs_head_miss_and_metrics(caplog):
    import logging

    from verl_speco.trainer.scheduler.drafter_runtime_state import DrafterRuntimeState
    from verl_speco.trainer.scheduler.execution_strategy import ExecutionOutcome
    from verl_speco.trainer.scheduler.schedule_types import (
        DrafterExecutionStrategy,
        TrainingPlan,
    )
    from verl_speco.trainer.scheduler.training_outcome import TrainingOutcome
    from verl_speco.workers.speco_worker import SpecoWorker

    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer._target_lm_head_snapshots[1] = {
        "weight": torch.full((8, 4), 1.0),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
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
    plan_embed_miss = {
        "plan_id": "plan-embed-miss",
        "launch": True,
        "execution_strategy": "rollout_idle_worker",
        "target_worker_ids": ("0",),
        "source_global_step": 2,
        "required_target_version": 1,
        "worker_snapshots": {
            "0": {"worker_incarnation": "inc-0", "buffer_version": 1}
        },
    }
    with caplog.at_level(logging.WARNING, logger="verl_speco.workers.speco_worker"):
        r1 = asyncio.run(SpecoWorker.preflight_drafter_training(worker, plan_embed_miss))
        r2 = asyncio.run(SpecoWorker.preflight_drafter_training(worker, plan_embed_miss))
    assert r1["ready"] is False
    assert r1["reason"] == "target_version_unavailable"
    assert r1["missing"] == "embedding"
    assert r1["drafter/embed_sync_preflight_rejections"] == 1
    assert r2["drafter/embed_sync_preflight_rejections"] == 2
    assert "missing=embedding" in caplog.text
    assert "cached_embeddings=[2]" in caplog.text
    assert "applied_embedding=None" in caplog.text

    # Head miss reports missing="head" and does NOT increment embedding rejections.
    plan_head_miss = dict(plan_embed_miss, plan_id="plan-head-miss", required_target_version=9)
    r_head = asyncio.run(SpecoWorker.preflight_drafter_training(worker, plan_head_miss))
    assert r_head["reason"] == "target_version_unavailable"
    assert r_head["missing"] == "head"
    assert "drafter/embed_sync_preflight_rejections" not in r_head

    # TrainingOutcome forwards drafter/embed_sync_preflight_rejections into metrics.
    t_plan = TrainingPlan(
        launch=True,
        reason="training_ready",
        execution_strategy=DrafterExecutionStrategy.ROLLOUT_IDLE_WORKER,
        interval_matched=True,
        max_batches=1,
        publish_after_success=False,
        source_global_step=2,
        required_target_version=1,
        target_worker_ids=("0",),
        worker_snapshots={"0": {"worker_incarnation": "inc-0", "buffer_version": 1}},
    )
    state = DrafterRuntimeState()
    state.submit(t_plan, started_at=0.0)
    outcome = TrainingOutcome.from_execution(
        ExecutionOutcome(
            raw_results=[r2],
            elapsed_sec=0.01,
            launched=False,
            reason="worker_preflight_failed",
        ),
        runtime_state=state,
        plan=t_plan,
    )
    assert outcome.metrics["drafter/embed_sync_preflight_rejections"] == 2


def test_r3_aggregate_metrics_priority_mesh_fallback_and_tied_resize_guard():
    # 1) aggregate_embedding_sync_metrics dedup: applied > staged > failed.
    failed = {"worker_id": "0", "accepted": False, "applied": False}
    staged = {"worker_id": "0", "accepted": True, "applied": False, "pending": True}
    applied = {
        "worker_id": "0",
        "accepted": True,
        "applied": True,
        "global_step": 5,
        "l2_diff": 0.5,
        "max_abs_diff": 0.25,
    }
    for ordered in ([staged, applied], [applied, staged], [failed, staged, applied]):
        agg = sync_mod.aggregate_embedding_sync_metrics(
            ordered, expected_workers=("0",)
        )
        assert agg["drafter/embed_staged"] == 1
        assert agg["drafter/embed_applied"] == 1
        assert agg["drafter/embed_synced"] == 1
        assert agg["drafter/embed_sync_l2_diff"] == pytest.approx(0.5)

    # 2) worker_ids_cover_embedding_mesh conservative fallback when mesh.mesh is not a tensor.
    class _OpaqueMesh:
        mesh = [0]  # non-tensor: exact rank membership cannot be verified
        device_type = "cpu"

        def size(self, dim: int | None = None) -> int:
            return 1

    opaque_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    opaque_param.device_mesh = _OpaqueMesh()
    opaque_param.placements = (Shard(0),)
    opaque_param.to_local = lambda: opaque_param.data
    opaque_model = torch.nn.Module()
    opaque_model.embed_tokens = torch.nn.Module()
    opaque_model.embed_tokens.weight = opaque_param
    assert sync_mod.worker_ids_cover_embedding_mesh(opaque_model, ("0",)) is False

    # 3) _resize_embedding_module fails fast on tied embeddings without breaking tie.
    tied_model = torch.nn.Module()
    tied_model.embed_tokens = torch.nn.Embedding(6, 4)
    tied_model.embed_tokens.weight.requires_grad_(False)
    tied_model.lm_head = torch.nn.Linear(4, 6, bias=False)
    tied_model.lm_head.weight = tied_model.embed_tokens.weight
    orig_param = tied_model.embed_tokens.weight
    with pytest.raises(RuntimeError, match="tied embedding"):
        sync_mod.apply_target_embedding_weight(tied_model, torch.ones((10, 4)))
    assert tied_model.embed_tokens.weight is orig_param
    assert tied_model.lm_head.weight is orig_param
    assert tied_model.embed_tokens.num_embeddings == 6


def test_r3_activation_fails_fast_when_group_is_strict_subset_of_dtensor_mesh(
    monkeypatch,
):
    class _FakeMesh:
        def __init__(self, ranks: list[int]):
            self.mesh = torch.tensor(ranks, dtype=torch.long)
            self.device_type = "cpu"

        def size(self, dim: int | None = None) -> int:
            return int(self.mesh.numel())

    dtensor_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    dtensor_param.device_mesh = _FakeMesh([0, 1])
    dtensor_param.placements = (Shard(0),)
    dtensor_param.to_local = lambda: dtensor_param.data
    dtensor_model = torch.nn.Module()
    dtensor_model.embed_tokens = torch.nn.Module()
    dtensor_model.embed_tokens.weight = dtensor_param

    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda *_a, **_kw: pytest.fail(
            "Strict subset activation must fail fast before dist.all_reduce"
        ),
    )

    # 1) Direct apply_target_embedding_weight with strict subset participating_worker_ids.
    with pytest.raises(RuntimeError, match="strict subset"):
        sync_mod.apply_target_embedding_weight(
            dtensor_model,
            torch.ones((8, 4)),
            participating_worker_ids=("0",),
        )

    # 2) DrafterBaseTrainer.activate_training_model with training_device_mesh=[0]
    #    against a 2-rank flattened DTensor embedding mesh=[0, 1].
    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer.model = dtensor_model
    trainer.training_device_mesh = _FakeMesh([0])
    trainer._apply_pending_target_lm_head_weight = lambda: False
    trainer.sync_target_embeddings_weight(
        torch.ones((8, 4)), global_step=2, defer_device_apply=True
    )
    assert asyncio.run(trainer.activate_training_model()) is False
    assert trainer.last_activation_error is not None
    assert trainer.last_activation_error["type"] == "RuntimeError"
    assert "strict subset" in trainer.last_activation_error["message"]


def test_r4_non_blocking_deferred_reap_and_sync_path_namespacing():
    # 1) Unready previous dispatch (e.g. long drafter training still running)
    #    must NOT block _speco_start_target_embedding_weight_sync with ray.get.
    prev_dispatch_ref = object()
    next_fetch_ref = object()
    ready_set: set[object] = set()
    get_calls: list[object] = []

    def fake_ray_get(ref):
        get_calls.append(ref)
        if ref is prev_dispatch_ref:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 1,
                    "l2_diff": 0.75,
                    "max_abs_diff": 0.25,
                }
            ]
        return ref

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=2,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            ),
            _pending_target_embedding_sync={
                "stage": "dispatch",
                "refs": prev_dispatch_ref,
                "sync_started": 0.0,
                "global_step": 1,
                "target_worker_ids": ("0",),
                "required_target_version": 1,
            },
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight_async=lambda *_a: next_fetch_ref
            ),
            _speco_actor_rollout_method=lambda _name: (lambda *_a: next_fetch_ref),
            _ray_get_if_needed=fake_ray_get,
            _speco_ray_refs_ready=lambda ref: ref in ready_set,
            _first_non_null=lambda vals: vals[0] if vals else None,
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    start_metrics, next_pending = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert get_calls == []  # ZERO blocking ray.get on PPO hot path!
    assert len(driver._deferred_embedding_reaps) == 1
    assert start_metrics["drafter/embed_staged"] == 0
    assert start_metrics["drafter/embed_sync_pending_deferred"] == 1
    assert start_metrics["drafter/embed_sync_pending_overwritten"] == 1
    assert next_pending is not None and next_pending["global_step"] == 2

    # Once previous dispatch completes, poll reaps it non-blockingly with namespaced keys.
    driver._pending_target_embedding_sync = next_pending
    ready_set.add(prev_dispatch_ref)
    poll_metrics = driver._speco_poll_target_embedding_prefetch()
    assert get_calls == [prev_dispatch_ref]
    assert driver._deferred_embedding_reaps == []
    assert poll_metrics["drafter/embed_sync_reaped_prev_step"] == 1
    assert poll_metrics["drafter/embed_sync_reaped_applied"] == 1
    assert poll_metrics["drafter/embed_sync_reaped_l2_diff"] == pytest.approx(0.75)
    assert poll_metrics["timing_s/drafter_embed_sync_reap_prev"] >= 0.0
    assert "drafter/embed_staged" not in poll_metrics

    # 2) Unready failing deferred entry surfaces on _speco_wait_target_embedding_prefetch.
    failing_ref = object()
    driver_wait = _bind_driver_embedding_methods(
        SimpleNamespace(
            _pending_target_embedding_sync=None,
            _deferred_embedding_reaps=[
                {
                    "stage": "dispatch",
                    "refs": failing_ref,
                    "sync_started": 0.0,
                    "global_step": 4,
                    "target_worker_ids": ("0",),
                }
            ],
            _ray_get_if_needed=lambda ref: (_ for _ in ()).throw(
                RuntimeError("deferred worker boom")
            )
            if ref is failing_ref
            else ref,
            _speco_ray_refs_ready=lambda _ref: False,
        )
    )
    with pytest.raises(RuntimeError, match="deferred worker boom"):
        driver_wait._speco_wait_target_embedding_prefetch()
    assert driver_wait._deferred_embedding_reaps == []

    # 3) Sync path (async_prefetch=False) merges namespaced reaped values without
    #    discarding them or overwriting current step's metrics.
    cur_dispatch_ref = object()

    def sync_ray_get(ref):
        if ref is prev_dispatch_ref:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 1,
                    "l2_diff": 0.9,
                    "max_abs_diff": 0.4,
                }
            ]
        if ref is cur_dispatch_ref:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 2,
                    "l2_diff": 0.1,
                    "max_abs_diff": 0.05,
                }
            ]
        return ref

    driver_sync = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=2,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            ),
            _pending_target_embedding_sync={
                "stage": "dispatch",
                "refs": prev_dispatch_ref,
                "sync_started": 0.0,
                "global_step": 1,
                "target_worker_ids": ("0",),
            },
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(),
            _speco_actor_rollout_method=lambda _name: (
                lambda *_a: [{"weight": torch.ones((4, 2))}]
            ),
            speco_sync_target_embeddings_weight=lambda _p, **_kw: cur_dispatch_ref,
            _ray_get_if_needed=sync_ray_get,
            _speco_ray_refs_ready=lambda _ref: True,
            _first_non_null=lambda vals: vals[0] if vals else None,
            _speco_rollout_idle_worker_enabled=lambda: False,
        )
    )
    sync_metrics, sync_pending = driver_sync._speco_start_target_embedding_weight_sync(
        None, async_prefetch=False
    )
    assert sync_pending is None
    assert sync_metrics["drafter/embed_applied"] == 1
    assert sync_metrics["drafter/embed_sync_l2_diff"] == pytest.approx(0.1)
    assert sync_metrics["drafter/embed_sync_reaped_prev_step"] == 1
    assert sync_metrics["drafter/embed_sync_reaped_applied"] == 1
    assert sync_metrics["drafter/embed_sync_reaped_l2_diff"] == pytest.approx(0.9)
    assert sync_metrics["drafter/embed_sync_reaped_n_acked"] == 1


def test_r4_first_sync_empty_payload_suppresses_same_step_retry(caplog):
    import logging

    export_calls = 0

    def fake_export(*_args):
        nonlocal export_calls
        export_calls += 1
        return [None]

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=1,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=5
            ),
            _pending_target_embedding_sync=None,
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight_async=fake_export
            ),
            _speco_actor_rollout_method=lambda _name: fake_export,
            _ray_get_if_needed=lambda refs: refs,
            _speco_ray_refs_ready=lambda _refs: True,
            _first_non_null=lambda vals: next((v for v in vals if v is not None), None),
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    with caplog.at_level(logging.WARNING, logger="verl_speco.trainer.speco_ray_trainer"):
        _, pending1 = driver._speco_start_target_embedding_weight_sync(
            None, async_prefetch=True
        )
        assert pending1 is not None and pending1["plan_reason"] == "first_sync"
        driver._pending_target_embedding_sync = pending1
        poll1 = driver._speco_poll_target_embedding_prefetch(block_fetch=True)
    assert export_calls == 1
    assert poll1["drafter/embed_skipped"] == 1
    assert poll1["drafter/embed_sync_first_sync_failures"] == 1
    assert "first_sync export returned empty payload" in caplog.text

    # Second local step at the same global_step=1 must NOT re-export from actor
    # and must distinguish first_sync_already_attempted from normal duplicate skips.
    metrics2, pending2 = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert export_calls == 1
    assert pending2 is None
    assert metrics2["drafter/embed_skipped"] == 1
    assert metrics2["drafter/embed_sync_skipped_duplicate"] == 1
    assert metrics2["drafter/embed_sync_first_sync_already_attempted"] == 1.0

    # Advancing to global_step=2 permits a fresh first_sync attempt.
    driver.global_steps = 2
    _, pending3 = driver._speco_start_target_embedding_weight_sync(
        None, async_prefetch=True
    )
    assert export_calls == 2
    assert pending3 is not None and pending3["plan_reason"] == "first_sync"


def test_r4_activation_mesh_flattened_hsdp_and_fsdp1_derivation_or_fail_fast(
    monkeypatch,
):
    class _FakeMesh:
        def __init__(self, ranks):
            self.mesh = torch.tensor(ranks, dtype=torch.long)
            self.device_type = "cpu"

        def size(self, dim: int | None = None) -> int:
            return int(self.mesh.shape[dim]) if dim is not None else int(self.mesh.numel())

    # 1) Flattened 1D FSDP mesh ([0, 1]) & 2D HSDP mesh ([[0, 1], [2, 3]]):
    #    _resolve_embedding_participating_worker_ids matches mesh without false fail-fast.
    for mesh_ranks in ([0, 1], [[0, 1], [2, 3]]):
        trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
        mesh = _FakeMesh(mesh_ranks)
        trainer.training_device_mesh = mesh
        dtensor_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
        dtensor_param.device_mesh = mesh
        dtensor_param.placements = (Shard(0),)
        dtensor_param.to_local = lambda p=dtensor_param: p.data
        dtensor_model = torch.nn.Module()
        dtensor_model.embed_tokens = torch.nn.Module()
        dtensor_model.embed_tokens.weight = dtensor_param
        resolved = trainer._resolve_embedding_participating_worker_ids()
        assert resolved is not None
        assert sync_mod.worker_ids_cover_embedding_mesh(dtensor_model, resolved) is True

    # 2) Distributed DTensor model with NO derivable participating_worker_ids
    #    must fail fast rather than silently bypassing the collective coverage guard.
    trainer_no_ids = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    dt_mesh = _FakeMesh([0, 1])
    dt_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    dt_param.device_mesh = dt_mesh
    dt_param.placements = (Shard(0),)
    dt_param.to_local = lambda: dt_param.data
    dt_model = torch.nn.Module()
    dt_model.embed_tokens = torch.nn.Module()
    dt_model.embed_tokens.weight = dt_param
    trainer_no_ids.model = dt_model
    trainer_no_ids.training_device_mesh = None
    trainer_no_ids._activation_participating_worker_ids = None
    monkeypatch.setattr(
        sync_mod,
        "_copy_into_dtensor_embedding",
        lambda *_a, **_kw: pytest.fail(
            "DTensor apply without known participating_worker_ids must fail fast"
        ),
    )
    trainer_no_ids.sync_target_embeddings_weight(
        torch.ones((8, 4)), global_step=2, defer_device_apply=True
    )
    with pytest.raises(RuntimeError, match="without known participating_worker_ids"):
        trainer_no_ids._apply_pending_target_embedding_weight(
            record_for_training_rpc=True
        )
    trainer_no_ids._apply_pending_target_lm_head_weight = lambda: False
    assert asyncio.run(trainer_no_ids.activate_training_model()) is False
    assert trainer_no_ids.last_activation_error is not None
    assert trainer_no_ids.last_activation_error["type"] == "RuntimeError"
    assert (
        "without known participating_worker_ids"
        in trainer_no_ids.last_activation_error["message"]
    )

    # 3) Healthy FSDP1 path: dist.get_process_group_ranks returns [0, 1] -> True
    #    when covered and False on strict subset (no false deferral/fail).
    fake_pg = object()
    fake_fsdp1 = SimpleNamespace(process_group=fake_pg)
    monkeypatch.setattr(sync_mod, "is_fsdp1_module", lambda m: m is fake_fsdp1)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        dist,
        "get_process_group_ranks",
        lambda pg: [0, 1] if pg is fake_pg else [],
    )
    assert sync_mod.worker_ids_cover_embedding_mesh(fake_fsdp1, ("0", "1")) is True
    assert sync_mod.worker_ids_cover_embedding_mesh(fake_fsdp1, ("0",)) is False


def test_r4_last_applied_fallback_distinct_from_initial_seed(caplog):
    import logging

    trainer = _make_trainer_stub(bubble=True, interval=5, enabled=True)
    # Before any apply: fallback reports initial seed_fallback.
    with caplog.at_level(logging.INFO, logger="verl_speco.trainer.base_trainer"):
        assert trainer.select_target_embedding_version(1) is True
    seed_metrics = trainer.pop_target_embedding_sync_metrics()
    assert seed_metrics["drafter/embed_sync_seed_fallback"] == 1
    assert "drafter/embed_sync_last_applied_fallback" not in seed_metrics

    # Apply version 1, then simulate same-version re-sync clearing
    # _applied_target_embedding_weight_step while snapshots are unavailable.
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 1.0), global_step=1, defer_device_apply=True
    )
    assert trainer._apply_pending_target_embedding_weight(record_for_training_rpc=False) is not None
    assert trainer._has_ever_applied_target_embedding is True
    trainer._applied_target_embedding_weight_step = None
    trainer._target_embedding_snapshots.clear()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="verl_speco.trainer.base_trainer"):
        assert trainer.select_target_embedding_version(2) is True
    reapplied_metrics = trainer.pop_target_embedding_sync_metrics()
    assert reapplied_metrics["drafter/embed_sync_last_applied_fallback"] == 1
    assert "drafter/embed_sync_seed_fallback" not in reapplied_metrics
    assert "last-applied fallback (marker reset)" in caplog.text


def test_r5_deferred_reap_queue_cap_drop_and_age_metric(monkeypatch, caplog):
    import logging
    import time

    from verl_speco.trainer import speco_ray_trainer as srt_mod

    now_mono = time.monotonic()
    ref1, ref2, ref3, ref4 = object(), object(), object(), object()
    monkeypatch.setattr(srt_mod, "_SPECO_DEFERRED_EMBEDDING_REAP_CAP", 2)
    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            global_steps=4,
            _speco_drafter_frozen=False,
            _target_embedding_sync_config=sync_mod.TargetEmbeddingSyncConfig(
                enabled=True, interval=1
            ),
            _deferred_embedding_reaps=[
                {
                    "stage": "dispatch",
                    "refs": ref1,
                    "sync_started": 0.0,
                    "enqueued_at": now_mono - 30.0,
                    "global_step": 1,
                    "target_worker_ids": ("0",),
                },
                {
                    "stage": "dispatch",
                    "refs": ref2,
                    "sync_started": 0.0,
                    "enqueued_at": now_mono - 12.0,
                    "global_step": 2,
                    "target_worker_ids": ("0",),
                },
            ],
            _pending_target_embedding_sync={
                "stage": "dispatch",
                "refs": ref3,
                "sync_started": 0.0,
                "enqueued_at": now_mono - 3.0,
                "global_step": 3,
                "target_worker_ids": ("0",),
            },
            _speco_last_embedding_sync_step=None,
            actor_rollout_wg=SimpleNamespace(
                get_actor_embedding_weight_async=lambda *_a: ref4
            ),
            _speco_actor_rollout_method=lambda _name: (lambda *_a: ref4),
            _ray_get_if_needed=lambda ref: ref,
            _speco_ray_refs_ready=lambda _ref: False,
            _first_non_null=lambda vals: vals[0] if vals else None,
            _speco_rollout_idle_worker_enabled=lambda: True,
        )
    )
    with caplog.at_level(logging.WARNING, logger="verl_speco.trainer.speco_ray_trainer"):
        start_metrics, next_pending = driver._speco_start_target_embedding_weight_sync(
            None, async_prefetch=True
        )
    assert next_pending is not None and next_pending["global_step"] == 4
    assert "enqueued_at" in next_pending
    assert [entry["global_step"] for entry in driver._deferred_embedding_reaps] == [2, 3]
    assert start_metrics["drafter/embed_sync_pending_deferred"] == 2
    assert start_metrics["drafter/embed_sync_pending_dropped"] == 1
    assert start_metrics["drafter/embed_sync_reap_queue_age_s"] >= 11.5
    assert "deferred reap queue exceeded cap=2" in caplog.text

    # Default cap=4 on constant _SPECO_DEFERRED_EMBEDDING_REAP_CAP.
    monkeypatch.setattr(srt_mod, "_SPECO_DEFERRED_EMBEDDING_REAP_CAP", 4)
    driver_default = _bind_driver_embedding_methods(
        SimpleNamespace(
            _deferred_embedding_reaps=[
                {
                    "stage": "dispatch",
                    "refs": object(),
                    "sync_started": 0.0,
                    "enqueued_at": now_mono - float(20 - step),
                    "global_step": step,
                    "target_worker_ids": ("0",),
                }
                for step in range(1, 6)
            ],
            _ray_get_if_needed=lambda ref: ref,
            _speco_ray_refs_ready=lambda _ref: False,
        )
    )
    reap_out = driver_default._speco_reap_deferred_embedding_syncs(blocking=False)
    assert [e["global_step"] for e in driver_default._deferred_embedding_reaps] == [
        2,
        3,
        4,
        5,
    ]
    assert reap_out["drafter/embed_sync_pending_dropped"] == 1
    assert reap_out["drafter/embed_sync_reap_queue_age_s"] >= 17.5


def test_r5_deferred_reap_exception_preserves_prior_metrics_and_marks_failed(caplog):
    import logging

    ref_ok, ref_boom, ref_later = object(), object(), object()

    def fake_ray_get(ref):
        if ref is ref_ok:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 1,
                    "l2_diff": 0.6,
                    "max_abs_diff": 0.2,
                    "row_restricted": True,
                    "publish_stale_rows": 5,
                    "snapshot_host_bytes": 4096,
                }
            ]
        if ref is ref_boom:
            raise RuntimeError("reap boom on step 2")
        return ref

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            _deferred_embedding_reaps=[
                {
                    "stage": "dispatch",
                    "refs": ref_ok,
                    "sync_started": 0.0,
                    "global_step": 1,
                    "target_worker_ids": ("0",),
                    "required_target_version": 1,
                },
                {
                    "stage": "dispatch",
                    "refs": ref_boom,
                    "sync_started": 0.0,
                    "global_step": 2,
                    "target_worker_ids": ("0",),
                    "required_target_version": 2,
                },
                {
                    "stage": "dispatch",
                    "refs": ref_later,
                    "sync_started": 0.0,
                    "global_step": 3,
                    "target_worker_ids": ("0",),
                    "required_target_version": 3,
                },
            ],
            _ray_get_if_needed=fake_ray_get,
            _speco_ray_refs_ready=lambda ref: ref in (ref_ok, ref_boom),
        )
    )
    with (
        caplog.at_level(logging.WARNING, logger="verl_speco.trainer.speco_ray_trainer"),
        pytest.raises(RuntimeError, match="reap boom on step 2"),
    ):
        driver._speco_reap_deferred_embedding_syncs(blocking=False)

    # Failing entry 2 was dropped while untouched entry 3 remained queued.
    assert [e["global_step"] for e in driver._deferred_embedding_reaps] == [3]
    partial = driver._last_deferred_reap_partial_metrics
    assert partial["drafter/embed_sync_reap_failed"] == 1.0
    assert partial["drafter/embed_sync_reaped_prev_step"] == 1
    assert partial["drafter/embed_sync_reaped_applied"] == 1
    assert partial["drafter/embed_sync_reaped_n_acked"] == 1
    assert partial["drafter/embed_sync_reaped_l2_diff"] == pytest.approx(0.6)
    assert partial["drafter/embed_sync_reaped_row_restricted"] == 1.0
    assert partial["drafter/embed_sync_reaped_publish_stale_rows"] == 5
    assert partial["drafter/embed_sync_reaped_snapshot_host_bytes"] == 4096
    assert partial["drafter/embed_sync_reaped_applied_version"] == 1
    assert partial["drafter/embed_sync_reaped_required_version"] == 1
    assert "deferred reap failed and dropped entry" in caplog.text


def test_r5_reaped_metrics_full_namespaced_coverage():
    ref_a, ref_b = object(), object()

    def fake_ray_get(ref):
        if ref is ref_a:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 2,
                    "l2_diff": 0.25,
                    "max_abs_diff": 0.1,
                    "row_restricted": False,
                    "publish_stale_rows": 0,
                    "snapshot_host_bytes": 1024,
                }
            ]
        if ref is ref_b:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 4,
                    "l2_diff": 0.85,
                    "max_abs_diff": 0.4,
                    "row_restricted": True,
                    "publish_stale_rows": 11,
                    "snapshot_host_bytes": 8192,
                }
            ]
        return ref

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            _deferred_embedding_reaps=[
                {
                    "stage": "dispatch",
                    "refs": ref_a,
                    "sync_started": 0.0,
                    "global_step": 2,
                    "target_worker_ids": ("0",),
                    "required_target_version": 2,
                },
                {
                    "stage": "dispatch",
                    "refs": ref_b,
                    "sync_started": 0.0,
                    "global_step": 4,
                    "target_worker_ids": ("0",),
                    "required_target_version": 5,
                },
            ],
            _ray_get_if_needed=fake_ray_get,
            _speco_ray_refs_ready=lambda _ref: True,
        )
    )
    reaped = driver._speco_reap_deferred_embedding_syncs(blocking=False)
    assert reaped["drafter/embed_sync_reaped_prev_step"] == 1
    assert reaped["drafter/embed_sync_reaped_applied"] == 1
    assert reaped["drafter/embed_sync_reaped_n_acked"] == 2
    assert reaped["drafter/embed_sync_reaped_l2_diff"] == pytest.approx(0.85)
    assert reaped["drafter/embed_sync_reaped_row_restricted"] == 1.0
    assert reaped["drafter/embed_sync_reaped_publish_stale_rows"] == 11
    assert reaped["drafter/embed_sync_reaped_snapshot_host_bytes"] == 8192
    assert reaped["drafter/embed_sync_reaped_applied_version"] == 4
    assert reaped["drafter/embed_sync_reaped_required_version"] == 5


def test_r5_ddp_plain_multiprocess_does_not_set_guard_skipped(monkeypatch, caplog):
    import logging

    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer.training_device_mesh = None
    trainer.training_process_group = None
    trainer._activation_participating_worker_ids = None
    # Simulate multi-process DDP / plain unsharded embedding with dist world_size > 1.
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *_a, **_kw: 4)

    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 2.5), global_step=3, defer_device_apply=True
    )
    with caplog.at_level(logging.WARNING, logger="verl_speco.trainer.base_trainer"):
        applied = trainer._apply_pending_target_embedding_weight(
            record_for_training_rpc=True
        )
    assert applied is not None and applied["applied"] is True
    assert "guard_skipped" not in applied
    popped = trainer.pop_target_embedding_sync_metrics()
    assert "drafter/embed_sync_guard_skipped" not in popped
    assert caplog.text == ""
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.full((8, 4), 2.5),
        rtol=0,
        atol=0,
    )


def test_r5_model_rebuild_and_checkpoint_restore_sync_has_ever_applied(tmp_path: Path):
    import json

    from omegaconf import OmegaConf

    def _make_rebuildable_trainer(
        model_path: str,
        *,
        resume_enabled: bool,
        embed_preserved: bool = True,
    ):
        trainer = _make_trainer_stub(bubble=True, interval=5, enabled=True)
        trainer.rollout_dp_rank = 0
        trainer.runtime_device = torch.device("cpu")
        trainer.fsdp_device_mesh = None
        trainer.training_process_group = None
        trainer.training_group_world_size = 1
        trainer.use_native_dp_sp = False
        trainer.use_data_buffer = False
        trainer.pad_token_id = 0
        trainer.config = OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "dflash",
                        "model_path": model_path,
                        "training": {
                            "resume_trainer_state_from_checkpoint": resume_enabled,
                        },
                    }
                }
            }
        )
        trainer._is_ep_active = lambda: False
        trainer._is_ep_enabled = lambda: False
        trainer._drafter_strategy = lambda: "fsdp2"
        trainer._apply_pending_target_lm_head_weight = lambda: False
        trainer.backend = SimpleNamespace(
            model_type="dflash",
            trains_draft_lm_head=False,
            trains_draft_embeddings=False,
            _embedding_loaded_from_checkpoint_preserved=embed_preserved,
            build_model=lambda: (
                _DummyDrafter(vocab=8, hidden=4, dtype=torch.float32),
                SimpleNamespace(pad_token_id=0),
            ),
            setup_optimizer=lambda model, _cfg: torch.optim.SGD(
                [p for p in model.parameters() if p.requires_grad], lr=1e-3
            ),
            setup_scheduler=lambda _opt, _cfg: None,
        )
        return trainer

    # 1) Fresh model rebuild resets stale _has_ever_applied_target_embedding -> seed_fallback.
    fresh_trainer = _make_rebuildable_trainer(str(tmp_path / "fresh"), resume_enabled=False)
    fresh_trainer._has_ever_applied_target_embedding = True
    fresh_trainer._applied_target_embedding_weight_step = 3
    fresh_trainer._build_draft_model()
    assert fresh_trainer._has_ever_applied_target_embedding is False
    assert fresh_trainer._applied_target_embedding_weight_step is None
    assert fresh_trainer.select_target_embedding_version(2) is True
    seed_metrics = fresh_trainer.pop_target_embedding_sync_metrics()
    assert seed_metrics["drafter/embed_sync_seed_fallback"] == 1
    assert "drafter/embed_sync_last_applied_fallback" not in seed_metrics

    # 2) Checkpoint restore with recorded has_ever_applied_target_embedding=True
    #    restores last_applied_fallback semantics (not initial seed_fallback).
    ckpt_applied = tmp_path / "draft_step_5"
    ckpt_applied.mkdir()
    (ckpt_applied / "metadata.json").write_text(
        json.dumps(
            {
                "step": 5,
                "complete": True,
                "trainer_state": {
                    "version": 2,
                    "optimizer_steps_total": 3,
                    "training_steps": 3,
                    "has_ever_applied_target_embedding": True,
                },
            }
        ),
        encoding="utf-8",
    )
    resumed_trainer = _make_rebuildable_trainer(str(ckpt_applied), resume_enabled=True)
    resumed_trainer._build_draft_model()
    assert resumed_trainer._has_ever_applied_target_embedding is True
    assert resumed_trainer._applied_target_embedding_weight_step is None
    assert resumed_trainer.select_target_embedding_version(6) is True
    fallback_metrics = resumed_trainer.pop_target_embedding_sync_metrics()
    assert fallback_metrics["drafter/embed_sync_last_applied_fallback"] == 1
    assert "drafter/embed_sync_seed_fallback" not in fallback_metrics

    # 3) Checkpoint restore with explicit applied_target_embedding_weight_step restores both.
    ckpt_with_step = tmp_path / "draft_step_10"
    ckpt_with_step.mkdir()
    (ckpt_with_step / "metadata.json").write_text(
        json.dumps(
            {
                "step": 10,
                "complete": True,
                "trainer_state": {
                    "version": 2,
                    "optimizer_steps_total": 6,
                    "training_steps": 6,
                    "has_ever_applied_target_embedding": True,
                    "applied_target_embedding_weight_step": 10,
                },
            }
        ),
        encoding="utf-8",
    )
    step_trainer = _make_rebuildable_trainer(str(ckpt_with_step), resume_enabled=True)
    step_trainer._build_draft_model()
    assert step_trainer._has_ever_applied_target_embedding is True
    assert step_trainer._applied_target_embedding_weight_step == 10

    # 4) Legacy checkpoint without embedding sync metadata resets to False -> seed_fallback.
    ckpt_legacy = tmp_path / "draft_step_2"
    ckpt_legacy.mkdir()
    (ckpt_legacy / "metadata.json").write_text(
        json.dumps(
            {
                "step": 2,
                "complete": True,
                "trainer_state": {
                    "version": 2,
                    "optimizer_steps_total": 1,
                    "training_steps": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    legacy_trainer = _make_rebuildable_trainer(str(ckpt_legacy), resume_enabled=True)
    legacy_trainer._has_ever_applied_target_embedding = True
    legacy_trainer._build_draft_model()
    assert legacy_trainer._has_ever_applied_target_embedding is False
    assert legacy_trainer._applied_target_embedding_weight_step is None
    assert legacy_trainer.select_target_embedding_version(3) is True
    legacy_metrics = legacy_trainer.pop_target_embedding_sync_metrics()
    assert legacy_metrics["drafter/embed_sync_seed_fallback"] == 1
    assert "drafter/embed_sync_last_applied_fallback" not in legacy_metrics

    # 5) Fail-closed gate: checkpoint metadata records applied_step=10, but
    #    backend re-seeded embed_tokens from target (_embedding_loaded_from_checkpoint_preserved=False)
    #    -> markers MUST stay reset and version 10 MUST NOT false-green.
    reseeded_trainer = _make_rebuildable_trainer(
        str(ckpt_with_step), resume_enabled=True, embed_preserved=False
    )
    reseeded_trainer._build_draft_model()
    assert reseeded_trainer._has_ever_applied_target_embedding is False
    assert reseeded_trainer._applied_target_embedding_weight_step is None
    assert reseeded_trainer.select_target_embedding_version(10) is False


def test_r5_fsdp1_derives_training_process_group_or_fails_fast_and_first_sync_metric(
    monkeypatch,
):
    # 1) FSDP1 activation with missing _activation_participating_worker_ids:
    #    derives ranks from training_process_group when available, fails fast on
    #    strict subset or when group cannot be determined.
    class _FakeFSDP1(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module, pg: object):
            super().__init__()
            self._fsdp_wrapped_module = inner
            self._is_root = True
            self.process_group = pg

    full_pg = object()
    subset_pg = object()
    summoned: list[bool] = []

    @contextmanager
    def fake_summon(_mod, **_kwargs):
        summoned.append(True)
        yield

    monkeypatch.setattr(sync_mod, "is_fsdp1_module", lambda m: isinstance(m, _FakeFSDP1))
    monkeypatch.setattr(FSDP, "summon_full_params", staticmethod(fake_summon))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *_a, **_kw: 2)
    monkeypatch.setattr(
        dist,
        "get_process_group_ranks",
        lambda pg: [0, 1] if pg is full_pg else ([0] if pg is subset_pg else []),
    )

    inner_ok = _DummyDrafter(vocab=8, hidden=4, dtype=torch.float32)
    with torch.no_grad():
        inner_ok.draft_model.embed_tokens.weight.zero_()
    fsdp1_ok = _FakeFSDP1(inner_ok, full_pg)

    trainer_ok = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer_ok.model = fsdp1_ok
    trainer_ok.training_device_mesh = None
    trainer_ok._activation_participating_worker_ids = None
    trainer_ok.training_process_group = full_pg
    trainer_ok.sync_target_embeddings_weight(
        torch.full((8, 4), 1.5), global_step=2, defer_device_apply=True
    )
    applied = trainer_ok._apply_pending_target_embedding_weight(
        record_for_training_rpc=True
    )
    assert applied is not None and applied["applied"] is True
    assert len(summoned) == 1
    torch.testing.assert_close(
        inner_ok.draft_model.embed_tokens.weight,
        torch.full((8, 4), 1.5),
        rtol=0,
        atol=0,
    )

    # Strict subset derived from training_process_group fails fast before summon_full_params.
    trainer_sub = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer_sub.model = _FakeFSDP1(_DummyDrafter(vocab=8, hidden=4), full_pg)
    trainer_sub.training_device_mesh = None
    trainer_sub._activation_participating_worker_ids = None
    trainer_sub.training_process_group = subset_pg
    trainer_sub.sync_target_embeddings_weight(
        torch.ones((8, 4)), global_step=2, defer_device_apply=True
    )
    with pytest.raises(RuntimeError, match="strict subset"):
        trainer_sub._apply_pending_target_embedding_weight(record_for_training_rpc=True)
    assert len(summoned) == 1

    # Missing training_process_group, mesh, and activation IDs fails fast before summon_full_params.
    trainer_none = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer_none.model = _FakeFSDP1(_DummyDrafter(vocab=8, hidden=4), full_pg)
    trainer_none.training_device_mesh = None
    trainer_none._activation_participating_worker_ids = None
    trainer_none.training_process_group = None
    trainer_none.sync_target_embeddings_weight(
        torch.ones((8, 4)), global_step=2, defer_device_apply=True
    )
    with pytest.raises(RuntimeError, match="without known participating_worker_ids"):
        trainer_none._apply_pending_target_embedding_weight(
            record_for_training_rpc=True
        )
    assert len(summoned) == 1

    # 2) Distinct metric for first_sync_already_attempted vs normal duplicate_step.
    cfg = sync_mod.TargetEmbeddingSyncConfig(enabled=True, interval=5)
    plan_first_attempted = sync_mod.plan_embedding_sync(
        cfg,
        global_step=1,
        last_synced_step=None,
        last_attempted_step=1,
    )
    assert plan_first_attempted.should_run is False
    assert plan_first_attempted.reason == "first_sync_already_attempted"
    assert (
        plan_first_attempted.metrics["drafter/embed_sync_first_sync_already_attempted"]
        == 1.0
    )
    assert plan_first_attempted.metrics["drafter/embed_skipped"] == 1

    plan_normal_dup = sync_mod.plan_embedding_sync(
        cfg,
        global_step=1,
        last_synced_step=1,
    )
    assert plan_normal_dup.should_run is False
    assert plan_normal_dup.reason == "duplicate_step"
    assert plan_normal_dup.metrics["drafter/embed_sync_skipped_duplicate"] == 1
    assert (
        "drafter/embed_sync_first_sync_already_attempted"
        not in plan_normal_dup.metrics
    )


def test_r6_real_trainer_reap_cap_padded_rows_and_multi_step_counts():
    import time

    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    # 1) Real SpecoRayPPOTrainer instance (no stub-injected cap attribute) enforces
    #    the constant cap=4 and drops the oldest entry.
    real_trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    now_mono = time.monotonic()
    real_trainer._deferred_embedding_reaps = [
        {
            "stage": "dispatch",
            "refs": object(),
            "sync_started": 0.0,
            "enqueued_at": now_mono - float(10 - step),
            "global_step": step,
            "target_worker_ids": ("0",),
        }
        for step in range(1, 6)
    ]
    real_trainer._pending_deferred_reap_metrics = {}
    real_trainer._ray_get_if_needed = lambda ref: ref
    real_trainer._speco_ray_refs_ready = lambda _ref: False
    cap_out = real_trainer._speco_reap_deferred_embedding_syncs(blocking=False)
    assert [e["global_step"] for e in real_trainer._deferred_embedding_reaps] == [
        2,
        3,
        4,
        5,
    ]
    assert cap_out["drafter/embed_sync_pending_dropped"] == 1
    assert cap_out["drafter/embed_sync_reap_queue_age_s"] >= 7.5

    # 2) Multi-step reap surfaces reaped_padded_rows, reaped_steps, and
    #    reaped_n_expected alongside reaped_n_acked / reaped_n_failed.
    ref_a, ref_b = object(), object()

    def fake_ray_get(ref):
        if ref is ref_a:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 2,
                    "l2_diff": 0.2,
                    "max_abs_diff": 0.1,
                    "padded_rows": 32,
                }
            ]
        if ref is ref_b:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 4,
                    "l2_diff": 0.5,
                    "max_abs_diff": 0.25,
                    "padded_rows": 64,
                }
            ]
        return ref

    real_trainer._deferred_embedding_reaps = [
        {
            "stage": "dispatch",
            "refs": ref_a,
            "sync_started": 0.0,
            "global_step": 2,
            "target_worker_ids": ("0",),
        },
        {
            "stage": "dispatch",
            "refs": ref_b,
            "sync_started": 0.0,
            "global_step": 4,
            "target_worker_ids": ("0",),
        },
    ]
    real_trainer._ray_get_if_needed = fake_ray_get
    real_trainer._speco_ray_refs_ready = lambda _ref: True
    multi_out = real_trainer._speco_reap_deferred_embedding_syncs(blocking=False)
    assert multi_out["drafter/embed_sync_reaped_steps"] == 2
    assert multi_out["drafter/embed_sync_reaped_n_acked"] == 2
    assert multi_out["drafter/embed_sync_reaped_n_expected"] == 2
    assert multi_out["drafter/embed_sync_reaped_n_failed"] == 0
    assert multi_out["drafter/embed_sync_reaped_padded_rows"] == 64


def test_r6_reap_exception_partial_metrics_enter_formal_channels():
    ref_ok, ref_boom = object(), object()

    def fake_ray_get(ref):
        if ref is ref_ok:
            return [
                {
                    "worker_id": "0",
                    "accepted": True,
                    "applied": True,
                    "pending": False,
                    "global_step": 1,
                    "l2_diff": 0.4,
                    "max_abs_diff": 0.2,
                    "padded_rows": 16,
                }
            ]
        if ref is ref_boom:
            raise RuntimeError("reap formal channel boom")
        return ref

    driver = _bind_driver_embedding_methods(
        SimpleNamespace(
            _pending_target_embedding_sync=None,
            _pending_sync_metrics={},
            _deferred_embedding_reaps=[
                {
                    "stage": "dispatch",
                    "refs": ref_ok,
                    "sync_started": 0.0,
                    "global_step": 1,
                    "target_worker_ids": ("0",),
                },
                {
                    "stage": "dispatch",
                    "refs": ref_boom,
                    "sync_started": 0.0,
                    "global_step": 2,
                    "target_worker_ids": ("0",),
                },
            ],
            _ray_get_if_needed=fake_ray_get,
            _speco_ray_refs_ready=lambda _ref: True,
        )
    )
    with pytest.raises(RuntimeError, match="reap formal channel boom") as exc_info:
        driver._speco_reap_deferred_embedding_syncs(blocking=False)

    # 1) Attached on the raised exception for immediate caller logging.
    exc_metrics = getattr(exc_info.value, "reaped_embedding_metrics", {})
    assert exc_metrics["drafter/embed_sync_reap_failed"] == 1.0
    assert exc_metrics["drafter/embed_sync_reaped_applied"] == 1
    assert exc_metrics["drafter/embed_sync_reaped_padded_rows"] == 16

    # 2) Forwarded into v1 _pending_sync_metrics side-channel.
    assert driver._pending_sync_metrics["drafter/embed_sync_reap_failed"] == 1.0
    assert driver._pending_sync_metrics["drafter/embed_sync_reaped_applied"] == 1

    # 3) Flushed once into formal poll/start metrics on recovery (no double report).
    flushed = driver._speco_poll_target_embedding_prefetch()
    assert flushed["drafter/embed_sync_reap_failed"] == 1.0
    assert flushed["drafter/embed_sync_reaped_applied"] == 1
    assert flushed["drafter/embed_sync_reaped_steps"] == 1
    assert driver._speco_poll_target_embedding_prefetch() == {}


def test_r6_stage_pending_then_model_rebuild_clears_pending_before_activate(
    tmp_path: Path,
):
    from omegaconf import OmegaConf

    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer.rollout_dp_rank = 0
    trainer.runtime_device = torch.device("cpu")
    trainer.fsdp_device_mesh = None
    trainer.training_process_group = None
    trainer.training_group_world_size = 1
    trainer.use_native_dp_sp = False
    trainer.use_data_buffer = False
    trainer.pad_token_id = 0
    trainer.is_offload_param = False
    trainer.is_offload_optimizer = False
    trainer._training_active = False
    trainer._training_device_resident = False
    trainer.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "dflash",
                    "model_path": str(tmp_path / "fresh_rebuild"),
                    "training": {"resume_trainer_state_from_checkpoint": False},
                }
            }
        }
    )
    trainer._is_ep_active = lambda: False
    trainer._is_ep_enabled = lambda: False
    trainer._drafter_strategy = lambda: "fsdp2"
    trainer._apply_pending_target_lm_head_weight = lambda: False

    def _build_fresh_model():
        m = _DummyDrafter(vocab=8, hidden=4, dtype=torch.float32)
        with torch.no_grad():
            m.draft_model.embed_tokens.weight.fill_(0.25)
        return m, SimpleNamespace(pad_token_id=0)

    trainer.backend = SimpleNamespace(
        model_type="dflash",
        trains_draft_lm_head=False,
        trains_draft_embeddings=False,
        build_model=_build_fresh_model,
        setup_optimizer=lambda model, _cfg: torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        ),
        setup_scheduler=lambda _opt, _cfg: None,
    )

    # Stage a pending payload before model rebuild.
    trainer.sync_target_embeddings_weight(
        torch.full((8, 4), 9.0), global_step=7, defer_device_apply=True
    )
    assert trainer._pending_target_embedding_weight is not None

    # Rebuild model must clear stale pending payload so activation does NOT apply 9.0.
    trainer._build_draft_model()
    assert trainer._pending_target_embedding_weight is None
    assert trainer._pending_target_embedding_weight_step is None
    assert asyncio.run(trainer.activate_training_model()) is True
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        torch.full((8, 4), 0.25),
        rtol=0,
        atol=0,
    )


def test_r6_bubble_missing_participating_ids_metric_and_fsdp1_pg_none(
    monkeypatch, caplog
):
    import logging

    # 1) Bubble mode with distributed DTensor model and no mesh/PG/activation IDs:
    #    records drafter/embed_sync_participating_ids_missing=1.0 and fails fast.
    class _FakeMesh:
        def __init__(self, ranks):
            self.mesh = torch.tensor(ranks, dtype=torch.long)
            self.device_type = "cpu"

    dt_param = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    dt_param.device_mesh = _FakeMesh([0, 1])
    dt_param.placements = (Shard(0),)
    dt_param.to_local = lambda: dt_param.data
    dt_model = torch.nn.Module()
    dt_model.embed_tokens = torch.nn.Module()
    dt_model.embed_tokens.weight = dt_param

    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer.model = dt_model
    trainer.training_device_mesh = None
    trainer.fsdp_device_mesh = None
    trainer.training_process_group = None
    trainer._activation_participating_worker_ids = None
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *_a, **_kw: 2)
    trainer.sync_target_embeddings_weight(
        torch.ones((8, 4)), global_step=3, defer_device_apply=True
    )
    with (
        caplog.at_level(logging.WARNING, logger="verl_speco.trainer.base_trainer"),
        pytest.raises(RuntimeError, match="without known participating_worker_ids"),
    ):
        trainer._apply_pending_target_embedding_weight(record_for_training_rpc=True)
    missing_metrics = trainer.pop_target_embedding_sync_metrics()
    assert missing_metrics["drafter/embed_sync_participating_ids_missing"] == 1.0
    assert "participating_worker_ids unavailable" in caplog.text

    # 2) FSDP1 with process_group=None falls back to default group when dist is initialized.
    fake_world_pg = object()
    fake_fsdp1_pg_none = SimpleNamespace(process_group=None)
    monkeypatch.setattr(
        sync_mod, "is_fsdp1_module", lambda m: m is fake_fsdp1_pg_none
    )
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=fake_world_pg))
    monkeypatch.setattr(
        dist,
        "get_process_group_ranks",
        lambda pg: [0, 1] if pg is fake_world_pg else [],
    )
    assert (
        sync_mod.worker_ids_cover_embedding_mesh(fake_fsdp1_pg_none, ("0", "1")) is True
    )
    assert (
        sync_mod.worker_ids_cover_embedding_mesh(fake_fsdp1_pg_none, ("0",)) is False
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert (
        sync_mod.worker_ids_cover_embedding_mesh(fake_fsdp1_pg_none, ("0", "1"))
        is False
    )


def test_r7_cold_start_model_none_preserves_pending_through_activate(tmp_path: Path):
    """P2-1: initial lazy init (model=None) preserves pending embedding into first step."""
    from omegaconf import OmegaConf

    trainer = _make_trainer_stub(bubble=False, interval=4, enabled=True)
    trainer.model = None
    trainer.rollout_dp_rank = 0
    trainer.runtime_device = torch.device("cpu")
    trainer.fsdp_device_mesh = None
    trainer.training_process_group = None
    trainer.training_group_world_size = 1
    trainer.use_native_dp_sp = False
    trainer.use_data_buffer = False
    trainer.pad_token_id = 0
    trainer.is_offload_param = False
    trainer.is_offload_optimizer = False
    trainer._training_active = False
    trainer._training_device_resident = False
    trainer.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "dflash",
                    "model_path": str(tmp_path / "cold_start"),
                    "training": {"resume_trainer_state_from_checkpoint": False},
                }
            }
        }
    )
    trainer._is_ep_active = lambda: False
    trainer._is_ep_enabled = lambda: False
    trainer._drafter_strategy = lambda: "fsdp2"
    trainer._apply_pending_target_lm_head_weight = lambda: False

    def _build_fresh_model():
        m = _DummyDrafter(vocab=8, hidden=4, dtype=torch.float32)
        with torch.no_grad():
            m.draft_model.embed_tokens.weight.fill_(0.25)
        return m, SimpleNamespace(pad_token_id=0)

    trainer.backend = SimpleNamespace(
        model_type="dflash",
        trains_draft_lm_head=False,
        trains_draft_embeddings=False,
        build_model=_build_fresh_model,
        setup_optimizer=lambda model, _cfg: torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        ),
        setup_scheduler=lambda _opt, _cfg: None,
    )

    # First sync while self.model is still None stages pending embedding.
    step1_embed = torch.full((8, 4), 7.5, dtype=torch.float32)
    ack = trainer.sync_target_embeddings_weight(
        step1_embed, global_step=1, defer_device_apply=True
    )
    assert ack["accepted"] is True
    assert ack["pending"] is True
    assert trainer._pending_target_embedding_weight is not None

    # Real activate_training_model() calls _build_draft_model() (is_rebuild=False)
    # and MUST keep and apply step1_embed instead of falling back to initial 0.25.
    assert asyncio.run(trainer.activate_training_model()) is True
    assert trainer.model is not None
    assert trainer._applied_target_embedding_weight_step == 1
    assert trainer._pending_target_embedding_weight is None
    torch.testing.assert_close(
        trainer.model.draft_model.embed_tokens.weight,
        step1_embed,
        rtol=0,
        atol=0,
    )


def test_r7_vllm_and_sglang_rollout_shared_embedding_firewall_and_unshared_sync(
    monkeypatch,
):
    """P1: rollout draft updates NEVER overwrite shared target embeddings or tied lm_head."""
    import sys
    import types

    from verl_speco.integration import native_draft_update, vllm_runtime

    # 1) Build target model with tied embed_tokens <-> lm_head at step N+1 (11.0).
    class _TargetModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(6, 4)
            with torch.no_grad():
                self.model.embed_tokens.weight.fill_(11.0)
            self.lm_head = torch.nn.Linear(4, 6, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight

    class _SharedDraftInner(torch.nn.Module):
        def __init__(self, shared_embed_param: torch.nn.Parameter):
            super().__init__()
            self.embed_tokens = torch.nn.Module()
            self.embed_tokens.weight = shared_embed_param
            self.fc = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.fc.weight.fill_(1.0)
            self.loaded_keys: list[str] = []

        def load_weights(self, weights):
            loaded = set()
            params = dict(self.named_parameters())
            with torch.no_grad():
                for name, tensor in weights:
                    if name in params:
                        params[name].copy_(tensor)
                        loaded.add(name)
                        self.loaded_keys.append(name)
            return loaded

    class _SharedDraftModel(torch.nn.Module):
        def __init__(self, shared_embed_param: torch.nn.Parameter):
            super().__init__()
            self.model = _SharedDraftInner(shared_embed_param)

        @property
        def loaded_keys(self) -> list[str]:
            return self.model.loaded_keys

    target = _TargetModel()
    orig_target_ptr = target.model.embed_tokens.weight.data_ptr()
    shared_draft = _SharedDraftModel(target.model.embed_tokens.weight)

    ext = vllm_runtime.SpecoVLLMColocateWorkerExtension.__new__(
        vllm_runtime.SpecoVLLMColocateWorkerExtension
    )
    ext._speco_resolve_target_model = lambda: target
    ext._speco_resolve_draft_model = lambda: (shared_draft, SimpleNamespace())

    # 1a) EAGLE3 _speco_update_draft_weights skips shared embed_tokens (step N=10.0)
    #     while updating trainable fc (step N=3.0).
    step_n_embed = torch.full((6, 4), 10.0)
    step_n_fc = torch.full((4, 4), 3.0)
    updated = ext._speco_update_draft_weights(
        [
            ("model.embed_tokens.weight", step_n_embed),
            ("model.fc.weight", step_n_fc),
        ]
    )
    assert updated == 1
    assert target.model.embed_tokens.weight.data_ptr() == orig_target_ptr
    torch.testing.assert_close(
        target.model.embed_tokens.weight, torch.full((6, 4), 11.0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        target.lm_head.weight, torch.full((6, 4), 11.0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        shared_draft.model.fc.weight, step_n_fc, rtol=0, atol=0
    )

    # 1b) update_draft_weights_from_ipc (DFlash/DSpark bucket path): shared
    #     embed_tokens skipped BEFORE requested_names so validation passes and
    #     even an embed-only bucket does not trigger zero-tensors error.
    ext.device = torch.device("cpu")
    ext.model_runner = SimpleNamespace(
        model=target,
        drafter=SimpleNamespace(model=shared_draft),
    )
    ext._speco_draft_method = lambda: "dspark"
    ext._get_speco_draft_zmq_handle = lambda: "inproc://fake"
    ext._speco_rebuild_draft_metadata_buffers = lambda _m: None
    ext._speco_diag_draft_state = lambda *_a, **_kw: None
    monkeypatch.setattr(
        vllm_runtime,
        "patch_verl_bucketed_weight_transfer_rebuild_ipc",
        lambda: None,
    )
    monkeypatch.setattr(
        vllm_runtime,
        "patch_verl_bucketed_weight_transfer_shm_reuse",
        lambda: None,
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_load_env_drafter_config",
        lambda: {"speculative_algorithm": "dspark"},
    )
    fake_vllm_platforms = types.ModuleType("vllm.platforms")
    fake_vllm_platforms.current_platform = SimpleNamespace(
        empty_cache=lambda: None,
        synchronize=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "vllm.platforms", fake_vllm_platforms)

    queued_buckets: list[list[tuple[str, torch.Tensor]]] = []

    class _FakeReceiver:
        def __init__(self, **_kw):
            pass

        def receive_weights(self, *, on_bucket_received):
            for idx, b in enumerate(queued_buckets):
                on_bucket_received(b, idx == len(queued_buckets) - 1)

    fake_bwt = types.ModuleType(
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer"
    )
    fake_bwt.BucketedWeightReceiver = _FakeReceiver
    monkeypatch.setitem(
        sys.modules,
        "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer",
        fake_bwt,
    )

    step_n_fc_2 = torch.full((4, 4), 4.0)
    queued_buckets[:] = [
        [
            ("model.embed_tokens.weight", step_n_embed),
            ("model.fc.weight", step_n_fc_2),
        ]
    ]
    ext.update_draft_weights_from_ipc(use_shm=False)
    torch.testing.assert_close(
        target.model.embed_tokens.weight, torch.full((6, 4), 11.0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        shared_draft.model.fc.weight, step_n_fc_2, rtol=0, atol=0
    )
    assert "embed_tokens.weight" not in shared_draft.loaded_keys
    assert "model.embed_tokens.weight" not in shared_draft.loaded_keys

    # Shared-only bucket must NOT raise "received zero tensors".
    queued_buckets[:] = [[("model.embed_tokens.weight", step_n_embed)]]
    ext.update_draft_weights_from_ipc(use_shm=False)
    torch.testing.assert_close(
        target.model.embed_tokens.weight, torch.full((6, 4), 11.0), rtol=0, atol=0
    )

    # 1c) Unshared draft embed_tokens refreshes in-place after target update (preserving data_ptr),
    #     while PEagle leaves its trainable embedding untouched.
    unshared_draft = torch.nn.Module()
    unshared_draft.model = torch.nn.Module()
    unshared_draft.model.embed_tokens = torch.nn.Embedding(6, 4)
    with torch.no_grad():
        unshared_draft.model.embed_tokens.weight.fill_(9.0)
    unshared_ptr = unshared_draft.model.embed_tokens.weight.data_ptr()
    ext._speco_resolve_draft_model = lambda: (unshared_draft, SimpleNamespace())
    assert ext._speco_sync_target_embed_from_target() == 1
    assert unshared_draft.model.embed_tokens.weight.data_ptr() == unshared_ptr
    torch.testing.assert_close(
        unshared_draft.model.embed_tokens.weight,
        torch.full((6, 4), 11.0),
        rtol=0,
        atol=0,
    )

    with torch.no_grad():
        unshared_draft.model.embed_tokens.weight.fill_(5.0)
    monkeypatch.setattr(
        vllm_runtime,
        "_load_env_drafter_config",
        lambda: {"speculative_algorithm": "peagle"},
    )
    assert ext._speco_sync_target_embed_from_target() == 0
    torch.testing.assert_close(
        unshared_draft.model.embed_tokens.weight,
        torch.full((6, 4), 5.0),
        rtol=0,
        atol=0,
    )

    # 2) NativeVLLMDraftWeightSyncClient strips Actor-owned embed_tokens for non-PEagle
    #    (dict, list, and streaming generator), preserves it for PEagle.
    sent_payloads: list[dict] = []

    async def _noop_async(*_a, **_kw):
        return None

    async def _capture_update_weights(w, **_kw):
        sent_payloads.append(dict(w) if isinstance(w, dict) else dict(list(w)))

    client = native_draft_update.NativeVLLMDraftWeightSyncClient.__new__(
        native_draft_update.NativeVLLMDraftWeightSyncClient
    )
    client.decision = None
    client.rollout = SimpleNamespace(
        replica_rank=-1,
        rollout_rank=-1,
        start_draft_weight_update=_noop_async,
        update_weights=_capture_update_weights,
        finish_weight_update=_noop_async,
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_load_env_drafter_config",
        lambda: {"speculative_algorithm": "dspark", "training": {}},
    )
    monkeypatch.setattr(
        vllm_runtime, "_maybe_call_vllm_server_method", _noop_async
    )
    asyncio.run(
        client.update(
            {
                "model.embed_tokens.weight": torch.ones((6, 4)),
                "model.fc.weight": torch.ones((4, 4)),
            }
        )
    )
    assert len(sent_payloads) == 1
    assert set(sent_payloads[0].keys()) == {"model.fc.weight"}

    # Streaming generator payload is also filtered.
    sent_payloads.clear()
    asyncio.run(
        client.update(
            iter(
                [
                    ("model.embed_tokens.weight", torch.ones((6, 4))),
                    ("model.fc.weight", torch.ones((4, 4))),
                ]
            )
        )
    )
    assert len(sent_payloads) == 1
    assert set(sent_payloads[0].keys()) == {"model.fc.weight"}

    sent_payloads.clear()
    monkeypatch.setattr(
        vllm_runtime,
        "_load_env_drafter_config",
        lambda: {"speculative_algorithm": "peagle", "training": {}},
    )
    asyncio.run(
        client.update(
            {
                "model.embed_tokens.weight": torch.ones((6, 4)),
                "model.fc.weight": torch.ones((4, 4)),
            }
        )
    )
    assert len(sent_payloads) == 1
    assert set(sent_payloads[0].keys()) == {
        "model.embed_tokens.weight",
        "model.fc.weight",
    }

    # 3) SGLang draft_only patch filters aliased target parameters before runner load.
    received_sglang: list[list[tuple[str, torch.Tensor]]] = []
    fake_sglang_payload = [
        ("model.embed_tokens.weight", torch.full((6, 4), 10.0)),
        ("model.fc.weight", torch.full((4, 4), 6.0)),
    ]

    fake_sglang = types.ModuleType("sglang")
    fake_srt = types.ModuleType("sglang.srt")
    fake_serializer = types.ModuleType("sglang.srt.utils")
    fake_serializer.MultiprocessingSerializer = SimpleNamespace(
        deserialize=lambda x: x
    )
    fake_patch_torch = types.ModuleType("sglang.srt.utils.patch_torch")
    fake_patch_torch.monkey_patch_torch_reductions = lambda: None
    fake_entrypoints = types.ModuleType("sglang.srt.entrypoints")
    fake_engine = types.ModuleType("sglang.srt.entrypoints.engine")
    fake_engine.run_scheduler_process = lambda *_a, **_kw: None
    fake_sglang.srt = fake_srt
    fake_srt.entrypoints = fake_entrypoints
    fake_srt.utils = fake_serializer
    fake_entrypoints.engine = fake_engine
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", fake_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints", fake_entrypoints)
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.engine", fake_engine)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", fake_serializer)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.patch_torch", fake_patch_torch)
    from verl_speco.integration import sglang_patch
    monkeypatch.setattr(
        sglang_patch,
        "_get_sglang_draft_runner",
        lambda _self: SimpleNamespace(model=shared_draft),
    )
    monkeypatch.setattr(
        sglang_patch,
        "_get_sglang_target_runner",
        lambda _self: SimpleNamespace(model=target),
    )
    monkeypatch.setattr(
        sglang_patch,
        "_runner_update_weights_from_tensor",
        lambda _runner, tensors, _fmt: (
            received_sglang.append(list(tensors)) or (True, "ok")
        ),
    )
    patched_fn = sglang_patch._make_verl_eagle_update_weights_patch(
        lambda *_a, **_kw: (True, "orig")
    )
    worker_stub = SimpleNamespace(tp_rank=0)
    ok, _msg = patched_fn(
        worker_stub,
        SimpleNamespace(
            serialized_named_tensors=[fake_sglang_payload],
            disable_target_model=True,
            disable_draft_model=False,
            load_format=None,
        ),
    )
    assert ok is True
    assert len(received_sglang) == 1
    assert [k for k, _ in received_sglang[0]] == ["model.fc.weight"]
    torch.testing.assert_close(
        target.model.embed_tokens.weight, torch.full((6, 4), 11.0), rtol=0, atol=0
    )


def test_r7_real_backend_checkpoint_embedding_preservation_and_reseeding(
    tmp_path: Path,
):
    """P2-2: real checkpoint loading preserves synced embeddings on SpeCo checkpoints."""
    import json

    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.utils.embedding_keys import should_preserve_checkpoint_embedding

    # 1) Policy helper contract.
    speco_ckpt = tmp_path / "speco_ckpt"
    speco_ckpt.mkdir()
    (speco_ckpt / "metadata.json").write_text(
        json.dumps({"step": 4, "complete": True}), encoding="utf-8"
    )
    ext_ckpt = tmp_path / "external_hf_ckpt"
    ext_ckpt.mkdir()

    assert (
        should_preserve_checkpoint_embedding(
            str(speco_ckpt), loaded_from_checkpoint=True
        )
        is True
    )
    assert (
        should_preserve_checkpoint_embedding(
            str(speco_ckpt), loaded_from_checkpoint=False
        )
        is False
    )
    assert (
        should_preserve_checkpoint_embedding(
            str(ext_ckpt), loaded_from_checkpoint=True
        )
        is False
    )
    assert (
        should_preserve_checkpoint_embedding(
            str(ext_ckpt), loaded_from_checkpoint=True, trains_draft_embeddings=True
        )
        is True
    )
    assert (
        should_preserve_checkpoint_embedding(
            str(ext_ckpt), loaded_from_checkpoint=True, used_released_weights=True
        )
        is True
    )

    # 2) Real DFlashTrainerBackend._load_draft_checkpoint returns True iff
    #    embed_tokens.weight was actually loaded from checkpoint weights.
    class _ToyDFlashModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 4)
            self.fc = torch.nn.Linear(4, 4, bias=False)
            self.hidden_norm = torch.nn.LayerNorm(4, bias=False)
            self.norm = torch.nn.LayerNorm(4, bias=False)
            self.load_embedding_calls: list[str] = []

        def load_embedding(self, path: str, **_kw):
            self.load_embedding_calls.append(path)
            with torch.no_grad():
                self.embed_tokens.weight.fill_(1.0)

    synced_embed = torch.full((8, 4), 6.25)
    backbone_weights = {
        "fc.weight": torch.full((4, 4), 2.0),
        "hidden_norm.weight": torch.ones(4),
        "norm.weight": torch.ones(4),
    }
    # 2a) Checkpoint WITH embed_tokens.weight + metadata.json -> returns True,
    #     preserves 6.25, does NOT call load_embedding().
    torch.save(
        {
            "embed_tokens.weight": synced_embed,
            **backbone_weights,
        },
        speco_ckpt / "pytorch_model.bin",
    )
    dflash_backend = DFlashTrainerBackend.__new__(DFlashTrainerBackend)
    model_with = _ToyDFlashModel()
    with torch.no_grad():
        model_with.embed_tokens.weight.zero_()
    loaded_embed = dflash_backend._load_draft_checkpoint(model_with, str(speco_ckpt))
    assert loaded_embed is True
    torch.testing.assert_close(
        model_with.embed_tokens.weight, synced_embed, rtol=0, atol=0
    )
    assert (
        should_preserve_checkpoint_embedding(
            str(speco_ckpt), loaded_from_checkpoint=loaded_embed
        )
        is True
    )

    # 2b) Checkpoint WITHOUT embed_tokens.weight -> returns False, caller must re-seed.
    speco_no_embed = tmp_path / "speco_ckpt_no_embed"
    speco_no_embed.mkdir()
    (speco_no_embed / "metadata.json").write_text(
        json.dumps({"step": 4, "complete": True}), encoding="utf-8"
    )
    torch.save(
        backbone_weights,
        speco_no_embed / "pytorch_model.bin",
    )
    model_without = _ToyDFlashModel()
    loaded_embed_missing = dflash_backend._load_draft_checkpoint(
        model_without, str(speco_no_embed)
    )
    assert loaded_embed_missing is False
    assert (
        should_preserve_checkpoint_embedding(
            str(speco_no_embed), loaded_from_checkpoint=loaded_embed_missing
        )
        is False
    )


def test_r7_versioned_rollout_157_writer_migration_and_v1_separate_async(
    monkeypatch,
):
    """Verify #157 versioned rollout, Bubble writer migration, V1 separate_async, and drains."""
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin
    from verl_speco.workers.speco_worker import SpecoWorker

    # 1) #157: _rollout_versioned_heads=True with _bubble_time_enabled=False retains
    #    multi-version snapshots, protects live sample owners, and rejects source conflicts.
    trainer = _make_trainer_stub(bubble=False, interval=1, enabled=True)
    trainer._rollout_versioned_heads = True
    trainer._target_embedding_snapshot_limit = 1
    trainer.collected_data = [{"target_version": 1}]
    trainer.use_data_buffer = False

    w1 = torch.full((8, 4), 1.5)
    w2 = torch.full((8, 4), 2.5)
    trainer.sync_target_embeddings_weight(
        w1, global_step=1, defer_device_apply=True, source_target_version=10
    )
    trainer.sync_target_embeddings_weight(
        w2, global_step=2, defer_device_apply=True, source_target_version=20
    )
    assert set(trainer._target_embedding_snapshots) == {1, 2}
    assert trainer._target_embedding_snapshots[1]["source_target_version"] == 10
    with pytest.raises(RuntimeError, match="Conflicting target source version"):
        trainer.sync_target_embeddings_weight(
            w1, global_step=1, defer_device_apply=True, source_target_version=99
        )

    # SpecoWorker forwards source_target_version.
    captured_src_ver: list[int | None] = []
    worker = SpecoWorker.__new__(SpecoWorker)
    worker.enable_drafter = True
    worker.in_drafter_train_group = True
    worker.is_drafter_group_leader = False
    worker._rank = 0
    worker.replica_rank = 0
    worker.trainer = SimpleNamespace(
        sync_target_embeddings_weight=lambda _w, **kw: (
            captured_src_ver.append(kw.get("source_target_version"))
            or {"accepted": True, "applied": False}
        )
    )
    worker.sync_target_embeddings_weight(
        {"weight": w1, "source_target_version": 42}, global_step=3
    )
    assert captured_src_ver == [42]

    # 2) Bubble Idle Writer migration: local_writer_state <-> load_writer_state
    #    preserves snapshots, markers, applied_row_indices, and pending payload.
    from verl_speco.trainer.data_buffer import DataBuffer

    src_writer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    dst_writer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    for w in (src_writer, dst_writer):
        w.optimizer = torch.optim.SGD(
            [p for p in w.model.parameters() if p.requires_grad], lr=1e-3
        )
        w.lr_scheduler = None
        w._training_active = False
        w._training_device_resident = False
        w._active_training_reservation_id = None
        w.optimizer_steps_total = 4
        w.training_steps = 4
        w._last_ckpt_step = 2
        w.data_buffer = DataBuffer(max_size=16)
        w.collected_data = []
        w._training_replay_sessions = {}
        w.buffer_version = 7
        w._mark_buffer_changed = lambda: None
    src_writer.sync_target_embeddings_weight(w1, global_step=1, defer_device_apply=False)
    src_writer.sync_target_embeddings_weight(
        torch.full((2, 4), 3.5),
        global_step=2,
        defer_device_apply=True,
        row_indices=[1, 4],
        source_vocab_size=8,
    )
    meta_only = src_writer.local_writer_state(export=False)
    exported = src_writer.local_writer_state(export=True)
    assert meta_only is not None and exported is not None
    assert exported["bytes"] == meta_only["bytes"]
    assert "embeddings" in exported
    assert set(exported["embeddings"]["snapshots"]) == {1, 2}

    dst_writer.load_writer_state(exported)
    assert set(dst_writer._target_embedding_snapshots) == {1, 2}
    assert dst_writer._applied_target_embedding_weight_step == 1
    assert dst_writer._has_ever_applied_target_embedding is True
    assert dst_writer._pending_target_embedding_weight_step == 2
    assert dst_writer.select_target_embedding_version(1) is True
    assert dst_writer.select_target_embedding_version(2) is True
    torch.testing.assert_close(
        dst_writer.model.draft_model.embed_tokens.weight, w1, rtol=0, atol=0
    )

    # 3) Per-worker embedding readiness blocks premature idle writer migration &
    #    monotonic _speco_last_embedding_sync_step never regresses on out-of-order reap.
    ray_trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    ray_trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    ray_trainer._speco_ready_target_embedding_versions = set()
    ray_trainer._speco_ready_target_embedding_workers = {}
    assert ray_trainer._speco_target_embedding_ready_for_workers(5, ("0", "1")) is False
    ray_trainer._speco_record_target_embedding_sync_success(5, target_worker_ids=("0",))
    assert ray_trainer._speco_last_embedding_sync_step == 5
    assert ray_trainer._speco_target_embedding_ready_for_workers(5, ("0", "1")) is False
    ray_trainer._speco_record_target_embedding_sync_success(5, target_worker_ids=("1",))
    assert ray_trainer._speco_target_embedding_ready_for_workers(5, ("0", "1")) is True
    # Out-of-order completion of step 3 MUST NOT regress _speco_last_embedding_sync_step.
    ray_trainer._speco_record_target_embedding_sync_success(3, target_worker_ids=("0", "1"))
    assert ray_trainer._speco_last_embedding_sync_step == 5

    # 4) V1 separate_async (parameter_sync_step=2) captures pre-update actor embedding
    #    at local_trigger_step=0 BEFORE super()._update_actor mutates actor weights.
    events: list[str] = []

    class _BaseActor:
        def _update_actor(self, batch, metrics):
            events.append(f"actor_update:{self.local_trigger_step}")
            return {"ok": True}

    class _DummyV1Trainer(SpecoV1Mixin, _BaseActor):
        pass

    v1 = _DummyV1Trainer.__new__(_DummyV1Trainer)
    v1.config = SimpleNamespace()
    v1.parameter_sync_step = 2
    v1.local_trigger_step = 0
    v1.global_steps = 9
    v1._speco_online_enabled_from_config = lambda _cfg: True
    v1._speco_rollout_idle_worker_enabled = lambda: False
    v1._speco_v1_collect_acceptance_feedback = lambda _batch: None
    v1._speco_target_embedding_sync_enabled = lambda: True
    v1._speco_sync_target_embeddings_weight = lambda **kw: (
        events.append(f"embed_sync:full={kw.get('force_full_vocab')}")
        or {"drafter/embed_synced": 1}
    )
    m0: dict = {}
    v1._update_actor(SimpleNamespace(), m0)
    assert events == ["embed_sync:full=True", "actor_update:0"]
    assert m0["drafter/embed_synced"] == 1

    # 5) V0 _validate() drains pending target embedding prefetch (both non-bubble and bubble).
    drain_calls: list[str] = []
    base_cls = SpecoRayPPOTrainer.__mro__[1]
    monkeypatch.setattr(
        base_cls,
        "_validate",
        lambda _self, *_a, **_kw: drain_calls.append("super_validate") or {"val": 1.0},
    )
    val_trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    val_trainer._speco_rollout_idle_worker_enabled = lambda: False
    val_trainer._speco_target_embedding_sync_enabled = lambda: True
    val_trainer._speco_wait_target_embedding_prefetch = lambda: (
        drain_calls.append("wait_embed") or {}
    )
    val_trainer._speco_wait_pending_drafter_publish = lambda: (
        drain_calls.append("wait_publish") or {}
    )
    assert val_trainer._validate() == {"val": 1.0}
    assert drain_calls == ["wait_embed", "wait_publish", "super_validate"]


def test_r7_row_restricted_safety_interval_fail_closed_offload_and_pp_drain(
    monkeypatch,
):
    """Verify row_restricted union/non-shortcut, interval fail-closed, FSDP offload, PP drain."""
    from verl_speco.integration import rollout_publish

    # 1) Same-step sparse pending merge preserves earlier rows & newer wins on overlap.
    trainer = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    trainer.sync_target_embeddings_weight(
        torch.tensor([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]),
        global_step=3,
        defer_device_apply=True,
        row_indices=[1, 3],
        source_vocab_size=8,
    )
    trainer.sync_target_embeddings_weight(
        torch.tensor([[9.0, 9.0, 9.0, 9.0], [5.0, 5.0, 5.0, 5.0]]),
        global_step=3,
        defer_device_apply=True,
        row_indices=[3, 5],
        source_vocab_size=8,
    )
    assert trainer._pending_target_embedding_row_indices.tolist() == [1, 3, 5]
    torch.testing.assert_close(
        trainer._pending_target_embedding_weight[0], torch.full((4,), 1.0)
    )
    torch.testing.assert_close(
        trainer._pending_target_embedding_weight[1], torch.full((4,), 9.0)
    )
    torch.testing.assert_close(
        trainer._pending_target_embedding_weight[2], torch.full((4,), 5.0)
    )
    trainer._apply_pending_target_embedding_weight(record_for_training_rpc=False)
    assert trainer._applied_target_embedding_row_indices.tolist() == [1, 3, 5]

    # Row-restricted applied state MUST NOT short-circuit when uncovered rows or full vocab needed.
    assert (
        trainer.select_target_embedding_version(3, required_row_indices=[1, 3]) is True
    )
    assert (
        trainer.select_target_embedding_version(3, required_row_indices=[1, 6]) is False
    )

    # 2) Cache-hit on v1 MUST stash v2 pending into snapshots instead of losing v2,
    #    while clearing pending so v1 training cannot accidentally apply v2.
    t_cache = _make_trainer_stub(bubble=False, interval=1, enabled=True)
    w_v1 = torch.full((8, 4), 1.0)
    w_v2 = torch.full((8, 4), 2.0)
    t_cache.sync_target_embeddings_weight(w_v1, global_step=1, defer_device_apply=False)
    t_cache.sync_target_embeddings_weight(w_v2, global_step=2, defer_device_apply=True)
    assert t_cache.select_target_embedding_version(1) is True
    assert t_cache._pending_target_embedding_weight is None
    assert 2 in t_cache._target_embedding_snapshots
    assert t_cache.select_target_embedding_version(2) is True
    assert t_cache._pending_target_embedding_weight_step == 2
    t_cache._apply_pending_target_embedding_weight(record_for_training_rpc=False)
    torch.testing.assert_close(
        t_cache.model.draft_model.embed_tokens.weight, w_v2, rtol=0, atol=0
    )

    # 3) interval > 1 failed due slot MUST fail closed (never seed_fallback or stale older).
    t_int = _make_trainer_stub(bubble=True, interval=4, enabled=True)
    assert t_int.select_target_embedding_version(4) is False  # due slot 4 missed
    assert t_int.select_target_embedding_version(5) is False  # latest_due=4 missed
    t_int.sync_target_embeddings_weight(w_v1, global_step=1, defer_device_apply=True)
    assert t_int.select_target_embedding_version(2) is True  # latest_due=0, v1 valid
    assert t_int.select_target_embedding_version(5) is False  # v1 < latest_due=4!

    # 4) FSDP2 DTensor CPU-offload defers eager apply even when defer_device_apply=False.
    dt_off = torch.nn.Parameter(torch.zeros((8, 4)), requires_grad=False)
    dt_off.device_mesh = SimpleNamespace(device_type="cuda")
    dt_off.to_local = lambda: dt_off.data  # CPU tensor while mesh is cuda!
    dt_mod = torch.nn.Module()
    dt_mod.embed_tokens = torch.nn.Module()
    dt_mod.embed_tokens.weight = dt_off
    t_off = _make_trainer_stub(bubble=False, interval=1, enabled=True)
    t_off.model = dt_mod
    ack_off = t_off.sync_target_embeddings_weight(
        w_v1, global_step=1, defer_device_apply=False
    )
    assert ack_off["accepted"] is True
    assert ack_off["applied"] is False
    assert ack_off["pending"] is True
    assert ack_off["deferred"] is True

    # 5) export_actor_embedding_weight: rank != 0 drains Megatron PP generator
    #    without raising ValueError when embed_tokens is absent on that stage.
    drained = {"count": 0}

    def _pp_stage1_gen():
        for name in ("layers.20.self_attn.q_proj.weight", "lm_head.weight"):
            drained["count"] += 1
            yield name, torch.ones((4, 4))

    worker_pp1 = SimpleNamespace(
        _is_actor=True,
        rank=1,
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(strategy="megatron"))),
        actor=SimpleNamespace(
            engine=SimpleNamespace(
                get_per_tensor_param=lambda **_kw: (_pp_stage1_gen(), None)
            )
        ),
    )
    assert rollout_publish.export_actor_embedding_weight(worker_pp1) is None
    assert drained["count"] == 2

    # 6) export_actor_embedding_weight: FSDP1 CPU-offload loads to GPU and offloads in finally.
    offload_events: list[str] = []

    class _FakeOffloadedFSDP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(6, 4)

    fsdp_mod = _FakeOffloadedFSDP()
    monkeypatch.setattr(
        sync_mod, "is_fsdp1_module", lambda m: isinstance(m, _FakeOffloadedFSDP)
    )
    monkeypatch.setattr(
        sync_mod,
        "extract_actor_embedding_snapshot",
        lambda m, **_kw: {
            "name": "embed_tokens.weight",
            "weight": m.embed_tokens.weight.detach().clone(),
            "row_indices": None,
            "source_vocab_size": 6,
            "selected_rows": 0,
        },
    )
    import verl.utils.fsdp_utils as _verl_fsdp_utils

    monkeypatch.setattr(
        _verl_fsdp_utils,
        "load_fsdp_model_to_gpu",
        lambda _m: offload_events.append("load_gpu"),
    )
    monkeypatch.setattr(
        _verl_fsdp_utils,
        "offload_fsdp_model_to_cpu",
        lambda _m: offload_events.append("offload_cpu"),
    )
    worker_fsdp1 = SimpleNamespace(
        _is_actor=True,
        _is_offload_param=True,
        rank=0,
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(strategy="fsdp"))),
        actor=SimpleNamespace(actor_module_fsdp=fsdp_mod, engine=None),
    )
    payload_fsdp1 = rollout_publish.export_actor_embedding_weight(worker_fsdp1)
    assert payload_fsdp1 is not None
    assert payload_fsdp1["export_strategy"] == "direct_fsdp1"
    assert offload_events == ["load_gpu", "offload_cpu"]

    # 7) _all_reduce_diff_scalars uses CPU tensor when backend is gloo even if mesh says cuda.
    seen_devs: list[str] = []
    fake_group = object()
    fake_mesh = SimpleNamespace(
        device_type="cuda",
        size=lambda _d: 2,
        get_group=lambda _d: fake_group,
    )
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda _g: "gloo")
    monkeypatch.setattr(
        dist,
        "all_reduce",
        lambda tensor, **_kw: seen_devs.append(tensor.device.type),
    )
    l2, max_abs = sync_mod._all_reduce_diff_scalars(
        torch.tensor(4.0, dtype=torch.float64),
        torch.tensor(2.0, dtype=torch.float64),
        mesh=fake_mesh,
        sharded_dims=[0],
        local_device=torch.device("cpu"),
    )
    assert seen_devs == ["cpu", "cpu"]
    assert l2 == pytest.approx(2.0)
    assert max_abs == pytest.approx(2.0)


def test_r8_p1_157_async_embedding_snapshots_replay_step0_and_source_version_crosscheck(
    tmp_path, monkeypatch
):
    """[P1-1] Verify V1 #157 async embedding snapshots, step-0 warmup, replay, and source_target_version."""
    from pathlib import Path

    from omegaconf import OmegaConf

    from verl_speco.integration.tensor_wire import load_versioned_head
    from verl_speco.trainer.scheduler import DrafterExecutionStrategy, TrainingPlan
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin
    from verl_speco.workers.speco_worker import SpecoWorker

    # 1) TargetEmbeddingSyncConfig.should_sync(0) remains False, while explicit
    #    allow_step_zero=True enables step-0 warmup/replay in plan_embedding_sync.
    cfg_int1 = sync_mod.TargetEmbeddingSyncConfig(enabled=True, interval=1)
    assert cfg_int1.should_sync(0) is False
    assert (
        sync_mod.plan_embedding_sync(cfg_int1, global_step=0).should_run is False
    )
    p0 = sync_mod.plan_embedding_sync(
        cfg_int1, global_step=0, allow_step_zero=True
    )
    assert p0.should_run is True and p0.reason == "first_sync"

    # 2) _speco_install_async_head_snapshots captures symmetric immutable
    #    _speco_async_embedding_paths alongside _speco_async_head_paths, captures
    #    target_version=0 during pre-fit warmup, prunes expired versions, and cleans up.
    monkeypatch.setenv("SPECO_ASYNC_HEAD_STORAGE", "disk")
    monkeypatch.setenv("SPECO_ASYNC_HEAD_WRITE_MAX_BYTES", "0")

    head_w = torch.full((8, 4), 1.0)
    emb_w = torch.full((8, 4), 10.0)
    fetch_counts = {"head": 0, "embed": 0}

    class _AsyncHarness(SpecoV1Mixin, SpecoRayPPOTrainer):
        pass

    h = _AsyncHarness.__new__(_AsyncHarness)
    h.global_steps = 0
    h.config = OmegaConf.create(
        {
            "trainer": {
                "v1": {
                    "trainer_mode": "separate_async",
                    "pre_fit_rollout_warmup": True,
                    "separate_async": {"num_warmup_batches": 0},
                }
            },
            "data": {"train_batch_size": 4},
            "skip": {"rollout_tq": {"enable": True}},
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "training": {
                            "collect_hidden_states_from_vllm": True,
                            "sample_last_n_steps": 1,
                            "sync_target_embeddings": True,
                            "sync_target_embeddings_interval": 1,
                        },
                    }
                }
            },
        }
    )
    h._ray_get_if_needed = lambda x: x
    h._first_non_null = lambda seq: next((item for item in seq if item is not None), None)
    h._speco_rollout_idle_worker_enabled = lambda: False

    def fetch_head(*_a, **_kw):
        fetch_counts["head"] += 1
        return [{"weight": head_w.clone()}]

    def fetch_emb(*_a, **_kw):
        fetch_counts["embed"] += 1
        return [{"name": "embed_tokens.weight", "weight": emb_w.clone()}]

    def publish_weights(version):
        head_w.add_(1.0)
        emb_w.add_(10.0)
        return f"published:{version}"

    h.actor_rollout_wg = SimpleNamespace(
        get_actor_lm_head_weight=fetch_head,
        get_actor_embedding_weight=fetch_emb,
    )
    h.checkpoint_manager = SimpleNamespace(update_weights=publish_weights)
    h._speco_install_async_head_snapshots()
    try:
        # Pre-fit warmup snapshot captures target_version=0 before any update_weights.
        h._speco_ensure_async_prefit_embedding_snapshot()
        assert 0 in h._speco_async_embedding_paths
        assert fetch_counts["embed"] == 1
        snap0 = load_versioned_head(h._speco_async_embedding_paths[0], 0)
        assert snap0["source_target_version"] == 0
        torch.testing.assert_close(snap0["weight"], torch.full((8, 4), 10.0))

        # update_weights(0) is idempotent for embedding (reuses 0) and captures head 0.
        h.checkpoint_manager.update_weights(0)
        assert fetch_counts["head"] == 1
        assert fetch_counts["embed"] == 1
        # Live actor weights are now mutated to 20.0; update_weights(1) snapshots 20.0.
        h.checkpoint_manager.update_weights(1)
        assert fetch_counts["embed"] == 2
        snap1 = load_versioned_head(h._speco_async_embedding_paths[1], 1)
        assert snap1["source_target_version"] == 1
        torch.testing.assert_close(snap1["weight"], torch.full((8, 4), 20.0))
        # Snapshot 0 remains immutable at 10.0 even after actor mutated to 30.0.
        torch.testing.assert_close(
            load_versioned_head(h._speco_async_embedding_paths[0], 0)["weight"],
            torch.full((8, 4), 10.0),
        )

        # 3) _speco_start_target_embedding_weight_sync end-to-end with SpecoWorker -> DrafterBaseTrainer:
        #    Step 1 collected samples from serving version 0 -> loads immutable snap 0
        #    (10.0, NEVER live mutated 30.0) and propagates source_target_version=0!
        worker_trainer = _make_trainer_stub(bubble=False, interval=1, enabled=True)
        worker_trainer._rollout_versioned_heads = True
        worker = SpecoWorker.__new__(SpecoWorker)
        worker.enable_drafter = True
        worker.in_drafter_train_group = True
        worker.is_drafter_group_leader = False
        worker._rank = 0
        worker.replica_rank = 0
        worker.trainer = worker_trainer

        h.speco_sync_target_embeddings_weight = lambda payload, global_step=None: [
            worker.sync_target_embeddings_weight(payload, global_step=global_step)
        ]
        h._speco_actor_rollout_method = lambda _name: (_ for _ in ()).throw(
            AssertionError("Must NEVER fetch live actor weights when async snapshot exists!")
        )
        h.global_steps = 1
        h._speco_rollout_collected_target = (1, 0)
        m_step1, pending1 = h._speco_start_target_embedding_weight_sync(None)
        assert pending1 is None
        assert m_step1["drafter/embed_synced"] == 1
        assert worker_trainer._target_embedding_snapshots[1]["source_target_version"] == 0
        torch.testing.assert_close(
            worker_trainer._target_embedding_snapshots[1]["weight"],
            torch.full((8, 4), 10.0),
        )

        # Explicit target_version=0 warmup sync loads snap 0 with allow_step_zero=True.
        m_v0, pending0 = h._speco_start_target_embedding_weight_sync(
            None, target_version=0
        )
        assert pending0 is None
        assert m_v0["drafter/embed_synced"] == 1
        assert worker_trainer._target_embedding_snapshots[0]["source_target_version"] == 0

        # 4) Replay plan (required_target_version=1 < global_steps=3):
        #    Case A: workers already ready for version 1 -> reuses without live fetch.
        h.global_steps = 3
        replay_plan_ready = TrainingPlan(
            launch=True,
            reason="replay",
            interval_matched=True,
            execution_strategy=DrafterExecutionStrategy.SYNC,
            source_global_step=3,
            max_batches=1,
            publish_after_success=False,
            plan_id="replay-1",
            required_target_version=1,
            target_worker_ids=("0",),
        )
        m_rep_ready, p_rep_ready = h._speco_start_target_embedding_weight_sync(
            replay_plan_ready
        )
        assert p_rep_ready is None
        assert m_rep_ready["drafter/embed_snapshot_reused"] == 1
        assert m_rep_ready["drafter/embed_synced"] == 1

        #    Case B: worker NOT yet marked ready for PPO step 1, whose recorded serving
        #    version is step_to_source_target_version[1] == 0 -> loads immutable v0 (10.0),
        #    NOT future v1 (20.0) and NEVER live mutated (30.0)!
        h._speco_ready_target_embedding_versions.discard(1)
        h._speco_ready_target_embedding_workers.pop(1, None)
        worker_trainer._target_embedding_snapshots.pop(1, None)
        m_rep_snap, p_rep_snap = h._speco_start_target_embedding_weight_sync(
            replay_plan_ready
        )
        assert p_rep_snap is None
        assert m_rep_snap["drafter/embed_synced"] == 1
        assert worker_trainer._target_embedding_snapshots[1]["source_target_version"] == 0
        torch.testing.assert_close(
            worker_trainer._target_embedding_snapshots[1]["weight"],
            torch.full((8, 4), 10.0),
        )

        # 5) Base trainer select_target_lm_head_version cross-checks source_target_version
        #    between head snapshot and embedding snapshot when _rollout_versioned_heads=True.
        worker_trainer._target_lm_head_snapshots[1] = {
            "source_target_version": 0,
            "weight": torch.ones((8, 4)),
            "row_indices": None,
            "source_vocab_size": 8,
            "chunked_apply": False,
        }
        assert worker_trainer.select_target_lm_head_version(1) is True
        assert worker_trainer._last_target_version_miss_reason is None

        # Mismatch (head says source_target_version=1, embed has source_target_version=0):
        worker_trainer._target_lm_head_snapshots[1]["source_target_version"] = 1
        assert worker_trainer.select_target_lm_head_version(1) is False
        assert worker_trainer._last_target_version_miss_reason == "embedding"
        assert worker_trainer._pending_target_embedding_weight is None

        # One side None vs int ALSO fails closed:
        worker_trainer._target_lm_head_snapshots[1]["source_target_version"] = None
        assert worker_trainer.select_target_lm_head_version(1) is False
        assert worker_trainer._last_target_version_miss_reason == "embedding"

        # 6) Pruning removes expired embedding snapshots symmetrically with heads.
        h.global_steps = 10
        h.checkpoint_manager.update_weights(5)
        assert 0 not in h._speco_async_head_paths
        assert 0 not in h._speco_async_embedding_paths
        assert not (Path(h._speco_async_head_directory) / "embed-0.pt").exists()
    finally:
        h._speco_close_async_head_snapshots()
        assert not h._speco_async_embedding_paths
        assert not Path(h._speco_async_head_directory).exists()


def test_r8_p1_bubble_idle_launch_topup_per_worker_coverage_and_migration():
    """[P1-2] Verify Bubble idle launch gate, topup gate, partial-worker re-sync, first_sync block, and migration."""
    from contextlib import nullcontext

    from verl_speco.trainer.scheduler import (
        DrafterExecutionStrategy,
        DrafterRuntimeStatus,
        TrainingPlan,
    )
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    # 1) _speco_try_launch_rollout_idle_training polls embedding prefetch and gates on
    #    per-worker embedding readiness (reason="target_embedding_not_ready").
    idle_trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    idle_trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    idle_trainer._speco_rollout_idle_worker_enabled = lambda: True
    idle_trainer._speco_bubble_training_lock = nullcontext
    idle_trainer._speco_rollout_idle_generation_open = True
    idle_trainer._speco_validation_in_progress = False
    idle_trainer._pending_drafter_publish_refs = None
    idle_trainer._speco_get_drafter_runtime_state = lambda: SimpleNamespace(
        status=DrafterRuntimeStatus.IDLE, active_plan=None
    )
    idle_trainer._speco_get_drafter_scheduler = lambda: SimpleNamespace(
        rollout_generation_tail_complete=lambda: False
    )
    idle_trainer._speco_drafter_schedule_config = lambda: SimpleNamespace(
        idle_worker_writer_migration_enable=False,
        idle_worker_max_pending_publish=2,
    )
    idle_trainer._speco_poll_target_lm_head_prefetch = lambda: {}
    poll_emb_calls: list[int] = []
    idle_trainer._speco_poll_target_embedding_prefetch = lambda: (
        poll_emb_calls.append(1) or {"drafter/embed_polled": 1}
    )
    idle_trainer._speco_migrate_idle_writer_if_useful = lambda _cfg: {}
    idle_trainer._speco_ready_target_lm_head_versions = {4}
    idle_trainer._speco_ready_target_lm_head_workers = {4: ("0", "1")}
    idle_trainer._speco_ready_target_embedding_versions = {4}
    idle_trainer._speco_ready_target_embedding_workers = {4: ("0",)}  # worker 1 missing!
    launch_plan = TrainingPlan(
        launch=True,
        reason="idle_window_ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.ROLLOUT_IDLE_WORKER,
        source_global_step=4,
        max_batches=2,
        publish_after_success=False,
        plan_id="idle-p4",
        required_target_version=4,
        target_worker_ids=("0", "1"),
    )
    idle_trainer._speco_on_before_actor_update = lambda **_kw: SimpleNamespace(
        training_plan=launch_plan, metrics={}
    )
    logged_plans: list[TrainingPlan] = []
    idle_trainer._speco_log_drafter_training_plan = lambda plan, _m=None: logged_plans.append(
        plan
    )
    res_blocked = idle_trainer._speco_try_launch_rollout_idle_training()
    assert poll_emb_calls == [1]
    assert res_blocked["bubble/target_embedding_not_ready"] == 1
    assert res_blocked["scheduler/train_requested"] == 0
    assert logged_plans[-1].launch is False
    assert logged_plans[-1].reason == "target_embedding_not_ready"

    # 2) _speco_gate_bubble_quota_topup defers when embedding prefetch pending OR workers not ready.
    topup_plan = TrainingPlan(
        launch=True,
        reason="quota_topup_training_ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.ROLLOUT_IDLE_WORKER,
        source_global_step=4,
        max_batches=2,
        publish_after_success=False,
        plan_id="topup-p4",
        required_target_version=4,
        target_worker_ids=("0", "1"),
    )
    idle_trainer._pending_target_lm_head_sync = None
    idle_trainer._pending_target_embedding_sync = None
    deferred_nr, m_nr = idle_trainer._speco_gate_bubble_quota_topup(topup_plan)
    assert deferred_nr.launch is False
    assert deferred_nr.reason == "quota_topup_embedding_not_ready"
    assert m_nr["bubble/target_embedding_not_ready"] == 1

    # Cover worker 1, but leave _pending_target_embedding_sync in flight -> still deferred!
    idle_trainer._speco_ready_target_embedding_workers[4] = ("0", "1")
    idle_trainer._pending_target_embedding_sync = {"global_step": 4, "stage": "dispatch"}
    deferred_pend, m_pend = idle_trainer._speco_gate_bubble_quota_topup(topup_plan)
    assert deferred_pend.launch is False
    assert deferred_pend.reason == "quota_topup_embedding_prefetch_pending"
    assert m_pend["bubble/training_quota_topup_deferred"] == 1

    # Clear pending -> allowed!
    idle_trainer._pending_target_embedding_sync = None
    accepted_plan, m_ok = idle_trainer._speco_gate_bubble_quota_topup(topup_plan)
    assert accepted_plan is topup_plan and m_ok == {}

    # 3) Partial-worker sync at step k does NOT skip uncovered worker as duplicate_step
    #    (even when interval > 1 and k % interval != 0!).
    sync_trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    sync_trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=4
    )
    sync_trainer.global_steps = 1
    sync_trainer._speco_rollout_idle_worker_enabled = lambda: False
    sync_trainer._speco_drafter_training_config = lambda: {}
    sync_trainer._ray_get_if_needed = lambda x: x
    sync_trainer._first_non_null = lambda seq: next((x for x in seq if x is not None), None)
    export_calls: list[int] = []
    dispatched_workers: list[tuple[str, ...] | None] = []
    sync_trainer.actor_rollout_wg = SimpleNamespace(
        get_actor_embedding_weight=lambda: (
            export_calls.append(1) or [{"weight": torch.ones((8, 4))}]
        )
    )
    sync_trainer._speco_actor_rollout_method = lambda _name: (
        sync_trainer.actor_rollout_wg.get_actor_embedding_weight
    )

    def fake_dispatch_rpc(payload, global_step=None):
        tids = payload.get("target_worker_ids")
        dispatched_workers.append(tids)
        return [
            {
                "worker_id": str(w),
                "accepted": True,
                "applied": True,
                "l2_diff": 0.0,
                "max_abs_diff": 0.0,
            }
            for w in (tids or ("0", "1"))
        ]

    sync_trainer.speco_sync_target_embeddings_weight = fake_dispatch_rpc

    plan_w0 = TrainingPlan(
        launch=True,
        reason="ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.SYNC,
        source_global_step=1,
        max_batches=1,
        publish_after_success=False,
        plan_id="w0",
        target_worker_ids=("0",),
    )
    m_w0, _ = sync_trainer._speco_start_target_embedding_weight_sync(plan_w0)
    assert m_w0["drafter/embed_synced"] == 1
    assert export_calls == [1]

    # Re-syncing worker 0 skips as duplicate_step.
    m_w0_dup, _ = sync_trainer._speco_start_target_embedding_weight_sync(plan_w0)
    assert m_w0_dup["drafter/embed_sync_skipped_duplicate"] == 1
    assert export_calls == [1]

    # Syncing uncovered worker 1 at SAME step 1 MUST run (not duplicate_step / not interval_gated)!
    plan_w1 = TrainingPlan(
        launch=True,
        reason="ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.SYNC,
        source_global_step=1,
        max_batches=1,
        publish_after_success=False,
        plan_id="w1",
        target_worker_ids=("1",),
    )
    m_w1, _ = sync_trainer._speco_start_target_embedding_weight_sync(plan_w1)
    assert m_w1["drafter/embed_synced"] == 1
    assert export_calls == [1, 1]
    assert dispatched_workers == [("0",), ("1",)]
    assert sync_trainer._speco_target_embedding_ready_for_workers(1, ("0", "1")) is True

    # 4) _speco_target_embedding_ready_for_workers blocks interval > 1 pre-due fallback
    #    when first_sync_failures > 0, pending sync in flight, or deferred reaps non-empty.
    t_pre = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    t_pre._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=4
    )
    t_pre._speco_ready_target_embedding_versions = set()
    t_pre._speco_ready_target_embedding_workers = {}
    assert t_pre._speco_target_embedding_ready_for_workers(2, ("0",)) is True
    t_pre._speco_first_sync_failures = 1
    assert t_pre._speco_target_embedding_ready_for_workers(2, ("0",)) is False
    t_pre._speco_first_sync_failures = 0
    t_pre._pending_target_embedding_sync = {"global_step": 1}
    assert t_pre._speco_target_embedding_ready_for_workers(2, ("0",)) is False
    t_pre._pending_target_embedding_sync = None
    t_pre._deferred_embedding_reaps = [{"global_step": 1}]
    assert t_pre._speco_target_embedding_ready_for_workers(2, ("0",)) is False

    # 5) _speco_execute_writer_state_transfer preserves global readiness (None) instead
    #    of narrowing it to only `target`, and _speco_migrate_idle_writer_if_useful blocks
    #    between_rollout_quotas migration while embedding sync is pending/deferred.
    mig_trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    mig_trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    mig_trainer._speco_ready_target_lm_head_workers = {4: ("0",)}
    mig_trainer._speco_ready_target_embedding_versions = {4}
    mig_trainer._speco_ready_target_embedding_workers = {}  # None -> ALL workers ready!
    sched = SimpleNamespace(
        idle_writer_group=lambda: ("0",),
        _idle_worker_writer_state_version=4,
        _writer_boundary_migration_allowed=True,
        _training_quota_data_version=None,
        _training_quota_debt_steps=0,
        _training_quota_collection_step=None,
        _latest_published_drafter_version=4,
        _idle_worker_writer_group=("0",),
        _idle_worker_hot_prewarmed_groups=set(),
        _idle_optimizer_initialized_groups={("0",)},
        record_memory_park_elapsed=lambda _v: None,
        writer_switch_decision=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Migration must be blocked while embedding sync is in flight")
        ),
    )
    mig_trainer._speco_get_drafter_scheduler = lambda: sched
    mig_trainer._ray_get_if_needed = lambda x: x
    mig_cfg = SimpleNamespace(
        idle_worker_writer_migration_enable=True,
        rollout_versioned_heads=True,
        training_quota_enable=True,
        use_logits=False,
    )
    mig_trainer._pending_target_embedding_sync = {"global_step": 4}
    assert mig_trainer._speco_migrate_idle_writer_if_useful(mig_cfg) == {}
    mig_trainer._pending_target_embedding_sync = None
    mig_trainer._deferred_embedding_reaps = [{"global_step": 4}]
    assert mig_trainer._speco_migrate_idle_writer_if_useful(mig_cfg) == {}

    # Execute transfer when version 4 is globally ready (not in ready_emb_workers):
    # must KEEP global readiness (None), NOT narrow to target ("1",)!
    fake_state = {
        "bytes": 16,
        "optimizer_steps": 5,
        "worker_progress": {"last_trained_step": 4},
        "heads": {4: {}},
        "embeddings": {"snapshots": {4: {}}, "applied_step": 4},
    }
    fake_group = SimpleNamespace(
        park_drafter_training_model=lambda _w: [{"parked": True, "elapsed_sec": 0.0}],
        export_drafter_writer_state=lambda workers, _exp=False: [
            {"rank": int(w), "available": True, "state": fake_state} for w in workers
        ],
        import_drafter_writer_state=lambda workers, _refs, _val=False: [
            {"rank": int(w), "validated": True, "optimizer_steps": 5} for w in workers
        ],
    )
    import verl_speco.trainer.speco_ray_trainer as srt_mod

    orig_ray = srt_mod.ray
    try:
        srt_mod.ray = SimpleNamespace(put=lambda v: v)
        mig_trainer._speco_execute_writer_state_transfer(
            fake_group, ("0",), ("1",), {}
        )
    finally:
        srt_mod.ray = orig_ray
    assert 4 in mig_trainer._speco_ready_target_embedding_versions
    assert 4 not in mig_trainer._speco_ready_target_embedding_workers
    assert mig_trainer._speco_target_embedding_ready_for_workers(4, ("2", "3")) is True


def test_r8_p2_v1_separate_async_2step_dedup_row_restricted_validate_and_sglang(
    monkeypatch,
):
    """[P2-2] Verify 2-step V1 separate_async dedup, row_restricted auto-wiring, eager union, V1 validate, SGLang refresh."""
    import sys
    import types

    from verl_speco.trainer.scheduler import (
        DrafterExecutionStrategy,
        TrainingPlan,
    )
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from verl_speco.trainer.v1.bubble_mixin import V1BubbleMixin
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin

    # 1) Real 2-step V1 separate_async dedup: local_trigger_step=0 captures pi_old
    #    BEFORE local actor update 0 mutates it; local_trigger_step=1 dedups as
    #    duplicate_step without re-exporting the mutated actor weight!
    actor_embed = torch.full((8, 4), 1.0)
    export_history: list[float] = []
    worker_received: list[torch.Tensor] = []

    class _BaseActorMutator:
        def _update_actor(self, batch, metrics):
            actor_embed.add_(10.0)
            return {"actor_step": self.local_trigger_step}

    class _RealV1SeparateAsync(SpecoV1Mixin, _BaseActorMutator, SpecoRayPPOTrainer):
        pass

    v1 = _RealV1SeparateAsync.__new__(_RealV1SeparateAsync)
    v1.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout={"drafter": {"training": {"sync_target_embeddings": True}}}
        )
    )
    v1._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    v1.parameter_sync_step = 2
    v1.global_steps = 5
    v1._speco_online_enabled_from_config = lambda _cfg: True
    v1._speco_rollout_idle_worker_enabled = lambda: False
    v1._speco_v1_collect_acceptance_feedback = lambda _batch: None
    v1._speco_v1_opd_config = lambda: None
    v1._speco_drafter_training_config = lambda: {"sync_target_embeddings": True}
    v1._speco_set_drafter_global_step = lambda: None
    v1._speco_start_target_lm_head_weight_sync = lambda _plan: (
        {"drafter/target_lm_head_synced": 0},
        None,
    )
    v1._ray_get_if_needed = lambda x: x
    v1._first_non_null = lambda seq: next((x for x in seq if x is not None), None)
    v1.actor_rollout_wg = SimpleNamespace(
        get_actor_embedding_weight=lambda: (
            export_history.append(float(actor_embed[0, 0].item()))
            or [{"name": "embed_tokens.weight", "weight": actor_embed.clone()}]
        )
    )
    v1._speco_actor_rollout_method = lambda _n: (
        v1.actor_rollout_wg.get_actor_embedding_weight
    )
    v1.speco_sync_target_embeddings_weight = lambda payload, global_step=None: (
        worker_received.append(payload["weight"].clone())
        or [
            {
                "worker_id": "0",
                "accepted": True,
                "applied": True,
                "l2_diff": 0.0,
                "max_abs_diff": 0.0,
            }
        ]
    )
    plan_s5 = TrainingPlan(
        launch=True,
        reason="ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.SYNC,
        source_global_step=5,
        max_batches=1,
        publish_after_success=False,
        plan_id="sep-5",
    )
    v1._speco_on_before_actor_update = lambda: SimpleNamespace(
        training_plan=plan_s5,
        metrics=v1._speco_prepare_drafter_training_rpc(plan_s5),
    )
    v1._speco_train_drafter = lambda _plan: (True, {"drafter/trained": 1})

    # Local step 0: exports pi_old (1.0), THEN mutates actor to 11.0.
    v1.local_trigger_step = 0
    m0: dict = {}
    v1._update_actor(SimpleNamespace(), m0)
    assert m0["drafter/embed_synced"] == 1
    assert export_history == [1.0]
    assert len(worker_received) == 1
    torch.testing.assert_close(worker_received[0], torch.full((8, 4), 1.0))

    # Local step 1: calls _speco_prepare_drafter_training_rpc -> dedups as duplicate_step!
    v1.local_trigger_step = 1
    m1: dict = {}
    v1._update_actor(SimpleNamespace(), m1)
    assert m1["drafter/embed_sync_skipped_duplicate"] == 1
    assert export_history == [1.0]  # NEVER re-exported mutated 11.0!
    assert len(worker_received) == 1

    # 2) select_target_lm_head_version auto-passes required_row_indices when row_restricted=True
    #    AND eager same-step sparse union preserves earlier rows!
    t_rr = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    t_rr._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1, row_restricted=True
    )
    t_rr.collected_data = []
    t_rr.use_data_buffer = False
    t_rr.current_rl_step = 3
    t_rr._target_lm_head_snapshots[3] = {
        "source_target_version": None,
        "weight": torch.ones((8, 4)),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    # Eager same-step sparse updates: [1, 3] then [3, 5] -> applied rows MUST union to [1, 3, 5]!
    t_rr.sync_target_embeddings_weight(
        torch.tensor([[1.0] * 4, [2.0] * 4]),
        global_step=3,
        defer_device_apply=False,
        row_indices=[1, 3],
        source_vocab_size=8,
    )
    assert t_rr._applied_target_embedding_row_indices.tolist() == [1, 3]
    t_rr.sync_target_embeddings_weight(
        torch.tensor([[9.0] * 4, [5.0] * 4]),
        global_step=3,
        defer_device_apply=False,
        row_indices=[3, 5],
        source_vocab_size=8,
    )
    assert t_rr._applied_target_embedding_row_indices.tolist() == [1, 3, 5]
    # Existing Bubble case with empty collected_data (no input_ids) still passes cleanly:
    assert t_rr.select_target_lm_head_version(3) is True
    # Covered input_ids [1, 5] passes:
    t_rr.collected_data = [{"target_version": 3, "input_ids": torch.tensor([1, 5])}]
    assert t_rr.select_target_lm_head_version(3) is True
    # Uncovered input_ids [1, 6] MUST fail closed with miss_reason="embedding"!
    t_rr.collected_data = [{"target_version": 3, "input_ids": torch.tensor([1, 6])}]
    assert t_rr.select_target_lm_head_version(3) is False
    assert t_rr._last_target_version_miss_reason == "embedding"

    # 3) V1BubbleMixin.on_validate_begin drains _speco_wait_target_embedding_prefetch().
    val_events: list[str] = []

    class _BaseVal:
        def on_validate_begin(self):
            val_events.append("super_validate_begin")
            return "val_ok"

    class _V1ValHarness(V1BubbleMixin, _BaseVal):
        pass

    for is_bubble in (True, False):
        val_events.clear()
        vh = _V1ValHarness.__new__(_V1ValHarness)
        vh._speco_rollout_idle_worker_enabled = lambda _b=is_bubble: _b
        vh._speco_bubble_session = lambda: SimpleNamespace(
            close=lambda reason: val_events.append(f"close:{reason}")
        )
        vh._speco_target_embedding_sync_enabled = lambda: True
        vh._speco_wait_target_embedding_prefetch = lambda: (
            val_events.append("wait_embed") or {}
        )
        assert vh.on_validate_begin() == "val_ok"
        expected = (
            ["close:v1_validation", "wait_embed", "super_validate_begin"]
            if is_bubble
            else ["wait_embed", "super_validate_begin"]
        )
        assert val_events == expected

    # 4) SGLang unshared draft embed_tokens in-place refresh after target update
    #    (preserves data_ptr(), skips shared storage, skips peagle).
    fake_sglang = types.ModuleType("sglang")
    fake_srt = types.ModuleType("sglang.srt")
    fake_serializer = types.ModuleType("sglang.srt.utils")
    fake_serializer.MultiprocessingSerializer = SimpleNamespace(
        deserialize=lambda x: x
    )
    fake_patch_torch = types.ModuleType("sglang.srt.utils.patch_torch")
    fake_patch_torch.monkey_patch_torch_reductions = lambda: None
    fake_entrypoints = types.ModuleType("sglang.srt.entrypoints")
    fake_engine = types.ModuleType("sglang.srt.entrypoints.engine")
    fake_engine.run_scheduler_process = lambda *_a, **_kw: None
    fake_sglang.srt = fake_srt
    fake_srt.entrypoints = fake_entrypoints
    fake_srt.utils = fake_serializer
    fake_entrypoints.engine = fake_engine
    monkeypatch.setitem(sys.modules, "sglang", fake_sglang)
    monkeypatch.setitem(sys.modules, "sglang.srt", fake_srt)
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints", fake_entrypoints)
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.engine", fake_engine)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", fake_serializer)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils.patch_torch", fake_patch_torch)
    from verl_speco.integration import sglang_patch

    monkeypatch.setattr(sglang_patch, "get_drafter_config_env", lambda: "")
    target_emb = torch.nn.Parameter(torch.full((6, 4), 7.5), requires_grad=False)
    draft_emb = torch.nn.Parameter(torch.full((6, 4), 1.0), requires_grad=False)
    orig_ptr = draft_emb.data_ptr()
    target_runner = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=target_emb)))
    )
    draft_runner = SimpleNamespace(
        model=SimpleNamespace(
            trains_draft_embeddings=False,
            embed_tokens=SimpleNamespace(weight=draft_emb),
        )
    )
    worker_sg = SimpleNamespace(
        draft_model_runner=draft_runner,
        target_worker=SimpleNamespace(model_runner=target_runner),
        speculative_algorithm="eagle3",
    )
    updated = sglang_patch._sync_sglang_unshared_draft_embed_from_target(
        worker_sg, target_runner
    )
    assert updated == 1
    assert draft_emb.data_ptr() == orig_ptr
    torch.testing.assert_close(draft_emb, target_emb, rtol=0, atol=0)

    # Shared storage skips copy (returns 0).
    draft_runner_shared = SimpleNamespace(
        model=SimpleNamespace(
            trains_draft_embeddings=False,
            embed_tokens=SimpleNamespace(weight=target_emb),
        )
    )
    worker_shared = SimpleNamespace(
        draft_model_runner=draft_runner_shared,
        target_worker=SimpleNamespace(model_runner=target_runner),
        speculative_algorithm="eagle3",
    )
    assert (
        sglang_patch._sync_sglang_unshared_draft_embed_from_target(
            worker_shared, target_runner
        )
        == 0
    )

    # peagle skips refresh even when unshared!
    draft_emb_peagle = torch.nn.Parameter(torch.full((6, 4), 2.25), requires_grad=False)
    worker_peagle = SimpleNamespace(
        draft_model_runner=SimpleNamespace(
            model=SimpleNamespace(
                trains_draft_embeddings=False,
                embed_tokens=SimpleNamespace(weight=draft_emb_peagle),
            )
        ),
        target_worker=SimpleNamespace(model_runner=target_runner),
        speculative_algorithm="peagle",
    )
    assert (
        sglang_patch._sync_sglang_unshared_draft_embed_from_target(
            worker_peagle, target_runner
        )
        == 0
    )
    torch.testing.assert_close(draft_emb_peagle, torch.full((6, 4), 2.25))

    # End-to-end through patched_update_weights_from_tensor(disable_draft_model=True):
    monkeypatch.setattr(
        sglang_patch,
        "MultiprocessingSerializer",
        SimpleNamespace(deserialize=lambda blob: blob),
    )
    e2e_target_emb = torch.nn.Parameter(torch.full((6, 4), 1.0), requires_grad=False)
    e2e_draft_emb = torch.nn.Parameter(torch.full((6, 4), 0.5), requires_grad=False)
    e2e_ptr = e2e_draft_emb.data_ptr()
    e2e_target_runner = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=e2e_target_emb))
        )
    )
    e2e_draft_runner = SimpleNamespace(
        model=SimpleNamespace(
            trains_draft_embeddings=False,
            embed_tokens=SimpleNamespace(weight=e2e_draft_emb),
        )
    )

    def _apply_target_update(runner, tensors, _fmt):
        assert runner is e2e_target_runner
        with torch.no_grad():
            e2e_target_emb.copy_(tensors[0][1])
        return True, "ok"

    monkeypatch.setattr(
        sglang_patch, "_runner_update_weights_from_tensor", _apply_target_update
    )
    patched_fn = sglang_patch._make_verl_eagle_update_weights_patch(
        lambda *_a, **_kw: (True, "orig")
    )
    e2e_worker = SimpleNamespace(
        tp_rank=0,
        speculative_algorithm="eagle3",
        draft_model_runner=e2e_draft_runner,
        target_worker=SimpleNamespace(model_runner=e2e_target_runner),
    )
    ok_sg, _ = patched_fn(
        e2e_worker,
        SimpleNamespace(
            serialized_named_tensors=[[("model.embed_tokens.weight", torch.full((6, 4), 9.0))]],
            disable_draft_model=True,
            disable_target_model=False,
            load_format=None,
        ),
    )
    assert ok_sg is True
    assert e2e_draft_emb.data_ptr() == e2e_ptr
    torch.testing.assert_close(e2e_draft_emb, torch.full((6, 4), 9.0), rtol=0, atol=0)


def test_r9_versioned_head_interval_reuse_seed_fallback_evicted_and_future_guard():
    """[R9-P1] select_target_lm_head_version permits interval reuse/seed/evicted applied and blocks future/same-step mismatch."""
    # (a) interval > 1 intermediate step reuse (emb_src_ver <= head_src_ver -> PASS)
    t = _make_trainer_stub(bubble=True, interval=4, enabled=True)
    t._rollout_versioned_heads = True
    t.sync_target_embeddings_weight(
        torch.full((8, 4), 1.0),
        global_step=1,
        defer_device_apply=True,
        source_target_version=0,
    )
    t._target_lm_head_snapshots[2] = {
        "source_target_version": 1,
        "weight": torch.ones((8, 4)),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    assert t.select_target_lm_head_version(2) is True
    assert t._selected_target_embedding_weight_step == 1
    assert t._last_target_version_miss_reason is None

    # Future embedding source_target_version (emb_src_ver=5 > head_src_ver=1 -> FAIL closed!)
    t._target_embedding_snapshots[1]["source_target_version"] = 5
    assert t.select_target_lm_head_version(2) is False
    assert t._last_target_version_miss_reason == "embedding"
    assert t._pending_target_embedding_weight is None

    # Same-step exact mismatch (selected_emb_step == version == 1, emb_src_ver=5 != head_src_ver=0 -> FAIL closed!)
    t._target_lm_head_snapshots[1] = {
        "source_target_version": 0,
        "weight": torch.ones((8, 4)),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    assert t.select_target_lm_head_version(1) is False
    assert t._last_target_version_miss_reason == "embedding"

    # (b) pre-due seed_fallback under interval > 1 -> PASS!
    t_seed = _make_trainer_stub(bubble=True, interval=4, enabled=True)
    t_seed._rollout_versioned_heads = True
    t_seed._target_lm_head_snapshots[2] = {
        "source_target_version": 1,
        "weight": torch.ones((8, 4)),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    assert t_seed.select_target_lm_head_version(2) is True
    assert t_seed._target_embedding_seed_fallback_version == 2
    assert t_seed._last_target_version_miss_reason is None

    # (c) evicted-snapshot reuse of already-applied state -> PASS!
    t_evict = _make_trainer_stub(bubble=False, interval=1, enabled=True)
    t_evict._rollout_versioned_heads = True
    t_evict.sync_target_embeddings_weight(
        torch.full((8, 4), 2.0),
        global_step=1,
        defer_device_apply=False,
        source_target_version=0,
    )
    assert t_evict._applied_target_embedding_weight_step == 1
    t_evict._target_embedding_snapshots.pop(1, None)  # simulate eviction after apply
    t_evict._target_lm_head_snapshots[1] = {
        "source_target_version": 0,
        "weight": torch.ones((8, 4)),
        "row_indices": None,
        "source_vocab_size": 8,
        "chunked_apply": False,
    }
    assert t_evict.select_target_lm_head_version(1) is True
    assert t_evict._last_target_version_miss_reason is None


def test_r9_replay_uses_step_to_source_mapping_and_never_guesses_ppo_step():
    """[R9-P1] Replay of PPO step 1 at global_steps=2 uses serving v0 (not v1) and refuses unknown mapping."""
    from verl_speco.trainer.scheduler import DrafterExecutionStrategy, TrainingPlan
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    dispatched_payloads: list[tuple[int | None, dict]] = []
    trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    trainer._speco_rollout_idle_worker_enabled = lambda: False
    trainer._speco_drafter_training_config = lambda: {
        "collect_hidden_states_from_vllm": True
    }
    trainer._ray_get_if_needed = lambda x: x
    trainer._first_non_null = lambda seq: next((x for x in seq if x is not None), None)
    trainer._speco_actor_rollout_method = lambda _n: (_ for _ in ()).throw(
        AssertionError("Replay must never fetch live actor weights")
    )
    trainer.speco_sync_target_embeddings_weight = lambda payload, global_step=None: (
        dispatched_payloads.append((global_step, dict(payload)))
        or [
            {
                "worker_id": "0",
                "accepted": True,
                "applied": True,
                "l2_diff": 0.0,
                "max_abs_diff": 0.0,
            }
        ]
    )
    # Serving policy snapshots: v0 = 10.0 (warmup), v1 = 20.0 (after step 1 update).
    trainer._speco_async_embedding_paths = {
        0: {"source_target_version": 0, "weight": torch.full((8, 4), 10.0)},
        1: {"source_target_version": 1, "weight": torch.full((8, 4), 20.0)},
        2: {"source_target_version": 2, "weight": torch.full((8, 4), 30.0)},
    }
    # Step 1 collected samples generated by serving policy v0.
    trainer._speco_step_to_source_target_version = {1: 0}
    trainer.global_steps = 2

    plan_req1 = TrainingPlan(
        launch=True,
        reason="replay",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.SYNC,
        source_global_step=2,
        max_batches=1,
        publish_after_success=False,
        plan_id="replay-step1",
        required_target_version=1,
        target_worker_ids=("0",),
    )
    m1, p1 = trainer._speco_start_target_embedding_weight_sync(plan_req1)
    assert p1 is None and m1["drafter/embed_synced"] == 1
    assert len(dispatched_payloads) == 1
    sent_step, sent_payload = dispatched_payloads[0]
    assert sent_step == 1
    assert sent_payload["source_target_version"] == 0
    torch.testing.assert_close(sent_payload["weight"], torch.full((8, 4), 10.0))

    # Unknown PPO step mapping (step 2 NOT in _speco_step_to_source_target_version):
    # MUST NOT guess async_emb_paths[2]!
    trainer.global_steps = 3
    plan_req2_unmapped = TrainingPlan(
        launch=True,
        reason="replay",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.SYNC,
        source_global_step=3,
        max_batches=1,
        publish_after_success=False,
        plan_id="replay-step2-unmapped",
        required_target_version=2,
        target_worker_ids=("0",),
    )
    m2, p2 = trainer._speco_start_target_embedding_weight_sync(plan_req2_unmapped)
    assert p2 is None
    assert m2["drafter/embed_snapshot_reused"] == 1
    assert len(dispatched_payloads) == 1  # did NOT dispatch async_emb_paths[2]!


def test_r9_cycle_embed_step1_parameter_sync_step_gt1_no_deadlock():
    """[R9-P1] Step-1 _speco_rollout_cycle_embed pre-capture followed by dispatch is NOT blocked by first_sync_already_attempted."""
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    actor_w = torch.full((8, 4), 4.0)
    export_calls: list[float] = []
    dispatched: list[tuple[int | None, dict]] = []

    trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    trainer.global_steps = 1
    trainer.parameter_sync_step = 2
    trainer.local_trigger_step = 0
    trainer._speco_rollout_idle_worker_enabled = lambda: False
    trainer._speco_drafter_training_config = lambda: {
        "collect_hidden_states_from_vllm": True
    }
    trainer._ray_get_if_needed = lambda x: x
    trainer._first_non_null = lambda seq: next((x for x in seq if x is not None), None)
    trainer.actor_rollout_wg = SimpleNamespace(
        get_actor_embedding_weight=lambda: (
            export_calls.append(float(actor_w[0, 0].item()))
            or [{"name": "embed_tokens.weight", "weight": actor_w.clone()}]
        )
    )
    trainer._speco_actor_rollout_method = lambda _n: (
        trainer.actor_rollout_wg.get_actor_embedding_weight
    )
    trainer.speco_sync_target_embeddings_weight = lambda payload, global_step=None: (
        dispatched.append((global_step, dict(payload)))
        or [
            {
                "worker_id": "0",
                "accepted": True,
                "applied": True,
                "l2_diff": 0.0,
                "max_abs_diff": 0.0,
            }
        ]
    )

    # 1) _update_actor at local_trigger_step=0 before rollout samples arrive (source=None):
    #    caches pre-update pi_old (4.0) WITHOUT marking attempt step.
    m_cache = trainer._speco_sync_target_embeddings_weight(force_full_vocab=True)
    assert m_cache["drafter/embed_snapshot_cached"] == 1
    assert export_calls == [4.0]
    assert dispatched == []
    assert trainer.__dict__.get("_speco_last_embedding_sync_attempt_step") is None

    # Actor mutates on local update 0 (now 99.0).
    actor_w.fill_(99.0)

    # 2) _compute_old_log_prob at local_trigger_step=1 once rollout samples arrive with source=(1, 0):
    #    dispatches cached pre-update snapshot (4.0) with source_target_version=0!
    trainer.local_trigger_step = 1
    trainer._speco_rollout_collected_target = (1, 0)
    m_disp = trainer._speco_sync_target_embeddings_weight(None, force_full_vocab=True)
    assert m_disp.get("drafter/embed_sync_first_sync_already_attempted", 0) == 0
    assert m_disp["drafter/embed_synced"] == 1
    assert export_calls == [4.0]  # NEVER re-fetched mutated 99.0!
    assert len(dispatched) == 1
    assert dispatched[0][0] == 1
    assert dispatched[0][1]["source_target_version"] == 0
    torch.testing.assert_close(dispatched[0][1]["weight"], torch.full((8, 4), 4.0))


def test_r9_first_sync_worker_ack_failure_blocks_fallback_and_success_resets():
    """[R9-P2] Worker ACK failure on first_sync increments _speco_first_sync_failures and success resets it to 0."""
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    trainer = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    trainer._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=4
    )
    trainer._speco_ready_target_embedding_versions = set()
    trainer._speco_ready_target_embedding_workers = {}
    trainer._ray_get_if_needed = lambda x: x
    trainer._speco_ray_refs_ready = lambda _r: True

    # 1) Sync finish path: worker rejects ACK on first_sync -> increments counter.
    fail_ack = [{"worker_id": "0", "accepted": False, "applied": False, "reason": "err"}]
    m_fin = trainer._speco_finish_target_embedding_weight_sync(
        {
            "stage": "dispatch",
            "refs": fail_ack,
            "sync_started": 0.0,
            "global_step": 1,
            "target_worker_ids": ("0",),
            "plan_reason": "first_sync",
        }
    )
    assert m_fin["drafter/embed_sync_n_failed"] == 1
    assert m_fin["drafter/embed_sync_first_sync_failures"] == 1
    assert trainer._speco_first_sync_failures == 1
    # Blocks interval > 1 latest_due == 0 fallback!
    assert trainer._speco_target_embedding_ready_for_workers(2, ("0",)) is False

    # 2) Async poll path: worker rejects ACK on first_sync -> increments counter to 2.
    trainer._pending_target_embedding_sync = {
        "stage": "dispatch",
        "refs": fail_ack,
        "sync_started": 0.0,
        "global_step": 2,
        "target_worker_ids": ("0",),
        "plan_reason": "first_sync",
    }
    m_poll = trainer._speco_poll_target_embedding_prefetch()
    assert m_poll["drafter/embed_sync_first_sync_failures"] == 2
    assert trainer._speco_first_sync_failures == 2

    # 3) Subsequent sync success resets _speco_first_sync_failures back to 0!
    ok_ack = [
        {
            "worker_id": "0",
            "accepted": True,
            "applied": True,
            "l2_diff": 0.0,
            "max_abs_diff": 0.0,
        }
    ]
    m_ok = trainer._speco_finish_target_embedding_weight_sync(
        {
            "stage": "dispatch",
            "refs": ok_ack,
            "sync_started": 0.0,
            "global_step": 4,
            "target_worker_ids": ("0",),
            "plan_reason": "ready",
        }
    )
    assert m_ok["drafter/embed_synced"] == 1
    assert trainer._speco_first_sync_failures == 0
    assert trainer._speco_target_embedding_ready_for_workers(4, ("0",)) is True


def test_r9_final_quota_step_drains_prefetches_when_launch_already_true():
    """[R9-P2] final_quota_step=True with training_plan.launch=True drains head & embedding prefetch before top-up gate."""
    from contextlib import contextmanager

    from omegaconf import OmegaConf

    from verl_speco.trainer.scheduler import (
        DrafterExecutionStrategy,
        DrafterRuntimeStatus,
        TrainingPlan,
    )
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    calls: list[str] = []
    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.global_steps = 4
    driver.total_training_steps = 4
    driver.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "training": {
                            "sync_target_embeddings": True,
                            "sync_target_embeddings_interval": 1,
                        },
                    }
                }
            }
        }
    )
    driver._target_embedding_sync_config = sync_mod.TargetEmbeddingSyncConfig(
        enabled=True, interval=1
    )
    driver._pending_target_lm_head_sync = {"stage": "dispatch", "target_version": 4}
    driver._pending_target_embedding_sync = {"stage": "dispatch", "global_step": 4}
    driver._deferred_embedding_reaps = []
    driver._pending_drafter_publish_refs = None
    driver._speco_ready_target_lm_head_versions = set()
    driver._speco_ready_target_lm_head_workers = {}
    driver._speco_ready_target_embedding_versions = set()
    driver._speco_ready_target_embedding_workers = {}
    driver._speco_last_known_trainable_batches = None
    driver._speco_online_enabled = lambda: True
    driver._speco_rollout_idle_worker_enabled = lambda: True
    driver._speco_rollout_admission_closed = False
    driver.actor_rollout_wg = SimpleNamespace(generate_sequences=lambda *_a, **_kw: None)
    driver.checkpoint_manager = SimpleNamespace(update_weights=lambda *_a, **_kw: None)
    driver._speco_pop_rollout_idle_metrics = lambda: {}
    driver._speco_poll_pending_drafter_training = lambda: (None, None)
    driver._speco_bubble_training_lock = contextmanager(lambda: (yield))
    driver._speco_drain_rollout_idle_events = lambda: {}
    driver._speco_flush_idle_completed_publications = lambda *_a, **_kw: {}
    driver._speco_reclaim_rollout_idle_workers_before_actor_update = lambda: {}
    driver._speco_wait_pending_drafter_publish = lambda: {}
    driver._speco_wait_pending_drafter_publish_rpc = lambda: {}
    driver._speco_poll_target_lm_head_prefetch = lambda: {}
    driver._speco_poll_target_embedding_prefetch = lambda **_kw: {}
    driver._speco_should_prefetch_target_lm_head = lambda: False
    driver._speco_start_target_embedding_weight_sync = lambda *_a, **_kw: ({}, None)
    driver._speco_park_drafter_training_memory = lambda *_a, **_kw: {}
    driver._speco_log_drafter_training_plan = lambda *_a, **_kw: None
    driver._speco_prepare_hot_writer_head_at_safe_point = lambda: {}
    driver._speco_record_rollout_idle_metrics = lambda *_a, **_kw: None
    driver._speco_maybe_save_freeze_branch_checkpoint = lambda: None
    driver._speco_flush_request_accept_len_payloads = lambda: None
    driver._speco_publish_drafter_weights = lambda *_a, **_kw: {}
    driver._speco_publish_boundary = lambda *_a, **_kw: {}
    driver._speco_finalize_quota_publication = lambda *_a, **_kw: {
        "bubble/final_quota_completed": 1
    }
    driver._speco_update_output_metrics = (
        lambda output, metrics: output.meta_info["metrics"].update(metrics) or output
    )
    driver._speco_get_drafter_runtime_state = lambda: SimpleNamespace(
        status=DrafterRuntimeStatus.IDLE, active_plan=None
    )
    scheduler = SimpleNamespace(
        _training_quota_debt_steps=4,
        needs_idle_optimizer_bootstrap=lambda _cfg: False,
        training_work_metrics=lambda: {},
        plan_publish=lambda **_kw: SimpleNamespace(publish=True, reason="ready"),
    )
    driver._speco_get_drafter_scheduler = lambda: scheduler
    driver._speco_drafter_schedule_config = lambda: SimpleNamespace(
        training_quota_enable=True,
        training_quota_allow_critical_path_fallback=False,
        idle_worker_keep_hot_between_plans=False,
    )

    topup_plan = TrainingPlan(
        launch=True,
        reason="quota_forced_completion_ready",
        interval_matched=True,
        execution_strategy=DrafterExecutionStrategy.ROLLOUT_IDLE_WORKER,
        source_global_step=4,
        max_batches=4,
        publish_after_success=True,
        plan_id="final-4",
        required_target_version=4,
        target_worker_ids=("0",),
    )
    driver._speco_on_before_actor_update = lambda **_kw: SimpleNamespace(
        training_plan=topup_plan, metrics={}
    )

    def wait_head():
        calls.append("wait_head")
        driver._pending_target_lm_head_sync = None
        driver._speco_ready_target_lm_head_versions.add(4)
        driver._speco_ready_target_lm_head_workers[4] = ("0",)
        return {}

    def wait_emb():
        calls.append("wait_emb")
        driver._pending_target_embedding_sync = None
        driver._speco_ready_target_embedding_versions.add(4)
        driver._speco_ready_target_embedding_workers[4] = ("0",)
        return {}

    driver._speco_wait_target_lm_head_prefetch = wait_head
    driver._speco_wait_target_embedding_prefetch = wait_emb
    driver._speco_train_drafter = lambda plan: (
        calls.append(f"train:{plan.plan_id}")
        or (True, {"drafter/trained": 1, "drafter/train_successful_steps_max": 4})
    )
    driver._update_actor = lambda *_a, **_kw: (
        calls.append("actor") or SimpleNamespace(meta_info={"metrics": {}})
    )
    driver._compute_old_log_prob = lambda *_a, **_kw: None

    with driver._speco_online_fit_hooks():
        out = driver._update_actor(object())
        calls_during_step = list(calls)

    # Prefetches MUST drain BEFORE _speco_gate_bubble_quota_topup so final training runs!
    assert calls_during_step == ["actor", "wait_head", "wait_emb", "train:final-4"]
    assert out.meta_info["metrics"]["bubble/final_quota_completed"] == 1
    assert out.meta_info["metrics"].get("bubble/training_quota_topup_deferred", 0) == 0


def test_r9_writer_state_preserves_applied_target_embedding_rows_step():
    """[R9-MYPY] _applied_target_embedding_rows_step survives local_writer_state -> load_writer_state."""
    from verl_speco.trainer.data_buffer import DataBuffer

    src = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    dst = _make_trainer_stub(bubble=True, interval=1, enabled=True)
    for w in (src, dst):
        w.optimizer = torch.optim.SGD(
            [p for p in w.model.parameters() if p.requires_grad], lr=1e-3
        )
        w.lr_scheduler = None
        w._training_active = False
        w._training_device_resident = False
        w._active_training_reservation_id = None
        w.optimizer_steps_total = 2
        w.training_steps = 2
        w._last_ckpt_step = 1
        w.data_buffer = DataBuffer(max_size=16)
        w.collected_data = []
        w._training_replay_sessions = {}
        w.buffer_version = 3
        w._mark_buffer_changed = lambda: None

    # Apply sparse rows [1, 3] at step 3, then stage deferred [3, 5] at step 3:
    # _applied_target_embedding_weight_step becomes None while _applied_target_embedding_rows_step stays 3!
    src.sync_target_embeddings_weight(
        torch.tensor([[1.0] * 4, [2.0] * 4]),
        global_step=3,
        defer_device_apply=False,
        row_indices=[1, 3],
        source_vocab_size=8,
    )
    src.sync_target_embeddings_weight(
        torch.tensor([[9.0] * 4, [5.0] * 4]),
        global_step=3,
        defer_device_apply=True,
        row_indices=[3, 5],
        source_vocab_size=8,
    )
    assert src._applied_target_embedding_weight_step is None
    assert src._applied_target_embedding_rows_step == 3

    exported = src.local_writer_state(export=True)
    assert exported["embeddings"]["applied_rows_step"] == 3
    dst.load_writer_state(exported)
    assert dst._applied_target_embedding_weight_step is None
    assert dst._applied_target_embedding_rows_step == 3
    assert dst._applied_target_embedding_row_indices.tolist() == [1, 3]

    # Applying pending [3, 5] on destination writer unions [1, 3] | [3, 5] = [1, 3, 5]!
    dst._apply_pending_target_embedding_weight(record_for_training_rpc=False)
    assert dst._applied_target_embedding_weight_step == 3
    assert dst._applied_target_embedding_rows_step == 3
    assert dst._applied_target_embedding_row_indices.tolist() == [1, 3, 5]
