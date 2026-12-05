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
"""Unit and 2-rank Gloo distributed tests for optional target embedding sync."""

from __future__ import annotations

import ast
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import Replicate, Shard, distribute_tensor

from verl_speco.integration import rollout_publish
from verl_speco.trainer import target_embedding_sync as sync_mod


class _DummyActor(torch.nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8, *, tied: bool = False):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.model.embed_tokens.weight


class _DummyDrafterWrapper(torch.nn.Module):
    def __init__(self, vocab: int = 16, hidden: int = 8, dtype=torch.bfloat16):
        super().__init__()
        self.draft_model = torch.nn.Module()
        self.draft_model.embed_tokens = torch.nn.Embedding(vocab, hidden).to(dtype)
        self.draft_model.embed_tokens.weight.requires_grad_(False)


def _make_worker(module, *, rank=0, strategy="fsdp2", lora_rank=0, engine_fn=None):
    engine = SimpleNamespace(module=module)
    if engine_fn is not None:
        engine.get_per_tensor_param = engine_fn
    return SimpleNamespace(
        _is_actor=True,
        rank=rank,
        config={
            "actor": {"strategy": strategy},
            "model": {"lora_rank": lora_rank},
        },
        actor=SimpleNamespace(engine=engine),
    )


def _load_driver_sync_method():
    path = (
        Path(rollout_publish.__file__).parents[1] / "trainer" / "speco_ray_trainer.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_speco_sync_target_embeddings_weight"
    )
    module = ast.parse("from __future__ import annotations")
    module.body.append(method)
    namespace = {"time": time}
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102
    return namespace[method.name]


def test_config_parsing_and_interval_gating():
    default_cfg = sync_mod.parse_target_embedding_sync_config({})
    assert default_cfg.enabled is False
    assert default_cfg.interval == 1
    assert default_cfg.should_sync(1) is False

    cfg = sync_mod.parse_target_embedding_sync_config(
        {"sync_target_embeddings": True, "sync_target_embeddings_interval": 2}
    )
    assert cfg.should_sync(0) is False
    assert cfg.should_sync(1) is False
    assert cfg.should_sync(2) is True
    assert cfg.should_sync(3) is False
    assert cfg.should_sync(4) is True
    assert cfg.should_sync(None) is True

    with pytest.raises(ValueError, match="sync_target_embeddings must be bool"):
        sync_mod.parse_target_embedding_sync_config({"sync_target_embeddings": "yes"})
    for bad_interval in (0, -2, True, "2"):
        with pytest.raises(ValueError, match="sync_target_embeddings_interval"):
            sync_mod.parse_target_embedding_sync_config(
                {
                    "sync_target_embeddings": True,
                    "sync_target_embeddings_interval": bad_interval,
                }
            )


def test_disabled_default_is_strict_noop():
    sync_fn = _load_driver_sync_method()
    actor = _DummyActor()
    drafter = _DummyDrafterWrapper(dtype=torch.float32)
    before = drafter.draft_model.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        actor.model.embed_tokens.weight.add_(5.0)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("RPC must not run when sync_target_embeddings=False")

    driver = SimpleNamespace(
        global_steps=1,
        _speco_drafter_training_config=lambda: {"sync_target_embeddings": False},
        _speco_actor_rollout_method=forbidden,
        speco_sync_target_embeddings_weight=forbidden,
        _speco_rollout_idle_worker_enabled=lambda: False,
    )
    metrics = sync_fn(driver)
    assert metrics == {}
    assert torch.equal(drafter.draft_model.embed_tokens.weight, before)


def test_enabled_sync_casts_preserves_frozen_and_actor_grad_and_metrics():
    sync_fn = _load_driver_sync_method()
    actor = _DummyActor(vocab=12, hidden=6, tied=False)
    with torch.no_grad():
        actor.model.embed_tokens.weight.fill_(1.5)
        actor.lm_head.weight.fill_(-9.0)
    actor.model.embed_tokens.weight.requires_grad_(True)
    actor.model.embed_tokens.weight.grad = torch.full((12, 6), 0.25)
    grad_before = actor.model.embed_tokens.weight.grad.clone()

    drafter = _DummyDrafterWrapper(vocab=12, hidden=6, dtype=torch.bfloat16)
    with torch.no_grad():
        drafter.draft_model.embed_tokens.weight.fill_(0.5)

    worker = _make_worker(actor, strategy="fsdp2")
    rpc_calls = []

    def get_emb():
        rpc_calls.append("get")
        return [rollout_publish.export_actor_embedding_weight(worker)]

    def apply_emb(payload, global_step=None):
        rpc_calls.append("apply")
        return [
            sync_mod.apply_target_embedding_weight(
                drafter, payload["weight"], global_step=global_step
            )
        ]

    driver = SimpleNamespace(
        global_steps=1,
        _speco_drafter_training_config=lambda: {
            "sync_target_embeddings": True,
            "sync_target_embeddings_interval": 2,
        },
        _speco_actor_rollout_method=lambda _name: get_emb,
        _ray_get_if_needed=lambda v: v,
        _first_non_null=lambda vals: vals[0],
        _speco_rollout_idle_worker_enabled=lambda: False,
        speco_sync_target_embeddings_weight=apply_emb,
    )
    # Step 1 skipped by interval=2
    assert sync_fn(driver) == {"drafter/embed_synced": 0}
    assert rpc_calls == []

    # Step 2 executes sync (bf16 cast, untied embed_tokens != lm_head)
    driver.global_steps = 2
    metrics = sync_fn(driver)
    assert rpc_calls == ["get", "apply"]
    assert metrics["drafter/embed_synced"] == 1
    expected_l2 = (12 * 6) ** 0.5  # |1.5 - 0.5| = 1.0 on every element
    assert metrics["drafter/embed_sync_l2_diff"] == pytest.approx(expected_l2, rel=1e-4)
    assert metrics["drafter/embed_sync_max_abs_diff"] == pytest.approx(1.0, rel=1e-4)
    assert drafter.draft_model.embed_tokens.weight.dtype == torch.bfloat16
    assert drafter.draft_model.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(
        drafter.draft_model.embed_tokens.weight,
        torch.full((12, 6), 1.5, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )
    # Actor grad and requires_grad untouched
    assert actor.model.embed_tokens.weight.requires_grad is True
    assert torch.equal(actor.model.embed_tokens.weight.grad, grad_before)

    # Repeat sync with unchanged actor weights reports 0 diff
    driver.global_steps = 4
    metrics_repeat = sync_fn(driver)
    assert metrics_repeat["drafter/embed_sync_l2_diff"] == pytest.approx(0.0, abs=1e-6)
    assert metrics_repeat["drafter/embed_sync_max_abs_diff"] == 0.0


def test_tied_weights_and_fail_fast_guards():
    tied_actor = _DummyActor(vocab=10, hidden=4, tied=True)
    payload = rollout_publish.export_actor_embedding_weight(_make_worker(tied_actor))
    assert payload is not None and payload["name"] == "model.embed_tokens.weight"
    torch.testing.assert_close(
        payload["weight"], tied_actor.model.embed_tokens.weight.detach(), rtol=0, atol=0
    )

    drafter = _DummyDrafterWrapper(vocab=8, hidden=4, dtype=torch.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        sync_mod.apply_target_embedding_weight(drafter, payload["weight"])

    with pytest.raises(ValueError, match="trains_draft_embeddings"):
        sync_mod.apply_target_embedding_weight(
            drafter, torch.zeros(8, 4), trains_draft_embeddings=True
        )

    no_embed_module = torch.nn.Module()
    no_embed_module.lm_head = torch.nn.Linear(4, 8, bias=False)
    with pytest.raises(ValueError, match="embed_tokens"):
        rollout_publish.export_actor_embedding_weight(_make_worker(no_embed_module))
    with pytest.raises(ValueError, match="embed_tokens"):
        sync_mod.apply_target_embedding_weight(no_embed_module, torch.zeros(8, 4))

    megatron_worker = _make_worker(tied_actor, strategy="megatron")
    with pytest.raises(NotImplementedError, match="Megatron"):
        rollout_publish.export_actor_embedding_weight(megatron_worker)

    lora_weight = torch.full((10, 4), 2.25)
    lora_worker = _make_worker(
        tied_actor,
        lora_rank=8,
        engine_fn=lambda **_kw: (
            iter([("model.embed_tokens.weight", lora_weight)]),
            None,
        ),
    )
    lora_payload = rollout_publish.export_actor_embedding_weight(lora_worker)
    assert lora_payload is not None
    assert lora_payload["export_strategy"] == "engine_full_param"
    torch.testing.assert_close(lora_payload["weight"], lora_weight, rtol=0, atol=0)


def test_base_trainer_deferred_staging_and_apply():
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    stub = SimpleNamespace(
        model=None,
        backend=SimpleNamespace(trains_draft_embeddings=False),
        _pending_target_embedding_weight=None,
        _target_embedding_weight_step=None,
        _applied_target_embedding_weight_step=None,
        _last_target_embedding_sync_metrics={},
    )
    stub._apply_pending_target_embedding_weight = (
        DrafterBaseTrainer._apply_pending_target_embedding_weight.__get__(stub)
    )
    src = torch.full((10, 4), 3.0, dtype=torch.float32)
    staged = DrafterBaseTrainer.sync_target_embeddings_weight(
        stub, src, global_step=5
    )
    assert staged["accepted"] is True and staged["pending"] is True
    assert staged["applied"] is False

    stub.model = _DummyDrafterWrapper(vocab=10, hidden=4, dtype=torch.bfloat16)
    with torch.no_grad():
        stub.model.draft_model.embed_tokens.weight.zero_()
    applied = stub._apply_pending_target_embedding_weight()
    assert applied is not None and applied["applied"] is True
    assert stub._applied_target_embedding_weight_step == 5
    assert stub._last_target_embedding_sync_metrics["drafter/embed_synced"] == 1
    assert stub.model.draft_model.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(
        stub.model.draft_model.embed_tokens.weight,
        torch.full((10, 4), 3.0, dtype=torch.bfloat16),
        rtol=0,
        atol=0,
    )


def _distributed_gloo_worker(rank: int, rendezvous: str):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=rendezvous,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (2,))
        actor_full = torch.arange(64, dtype=torch.float32).reshape(16, 4) / 10.0
        actor = torch.nn.Module()
        actor.model = torch.nn.Module()
        actor.model.embed_tokens = torch.nn.Module()
        sharded_actor_param = torch.nn.Parameter(
            distribute_tensor(actor_full, mesh, [Shard(0)]), requires_grad=True
        )
        sharded_actor_param.grad = distribute_tensor(
            torch.ones_like(actor_full) * 0.5, mesh, [Shard(0)]
        )
        actor.model.embed_tokens.weight = sharded_actor_param

        worker = _make_worker(actor, rank=rank, strategy="fsdp2")
        payload = rollout_publish.export_actor_embedding_weight(worker)
        if rank == 0:
            assert payload is not None
            assert payload["export_strategy"] == "direct_dtensor"
            torch.testing.assert_close(payload["weight"], actor_full, rtol=0, atol=0)
            shared_weight = payload["weight"]
        else:
            assert payload is None
            shared_weight = torch.empty_like(actor_full)
        dist.broadcast(shared_weight, src=0)
        assert sharded_actor_param.requires_grad is True
        torch.testing.assert_close(
            sharded_actor_param.grad.full_tensor(),
            torch.ones_like(actor_full) * 0.5,
            rtol=0,
            atol=0,
        )

        # Verify applying gathered full embedding into sharded DTensor drafters
        for placement in (Shard(0), Shard(1), Replicate()):
            drafter = torch.nn.Module()
            drafter.draft_model = torch.nn.Module()
            drafter.draft_model.embed_tokens = torch.nn.Module()
            drafter.draft_model.embed_tokens.weight = torch.nn.Parameter(
                distribute_tensor(torch.zeros_like(actor_full), mesh, [placement]),
                requires_grad=False,
            )
            res = sync_mod.apply_target_embedding_weight(
                drafter, shared_weight, global_step=3
            )
            assert res["applied"] is True
            assert res["l2_diff"] == pytest.approx(
                float(torch.linalg.vector_norm(actor_full).item()), rel=1e-5
            )
            assert drafter.draft_model.embed_tokens.weight.requires_grad is False
            gathered_drafter = drafter.draft_model.embed_tokens.weight.full_tensor()
            torch.testing.assert_close(gathered_drafter, actor_full, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_dtensor_embedding_sync(tmp_path: Path):
    rendezvous = (tmp_path / "gloo_emb_sync").as_uri()
    mp.spawn(_distributed_gloo_worker, args=(rendezvous,), nprocs=2, join=True)
