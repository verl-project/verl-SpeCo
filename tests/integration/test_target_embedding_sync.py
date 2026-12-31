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
"""Integration tests for synchronous Target-to-Drafter embedding sync (E2E, 2-rank gloo DTensor, FSDP1 contract)."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from omegaconf import OmegaConf

from verl_speco.integration.rollout_publish import export_actor_embedding_weight
from verl_speco.trainer.base_trainer import DrafterBaseTrainer
from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
from verl_speco.trainer.target_embedding_sync import (
    _find_embedding_fsdp1_wrapper,
    apply_target_embedding_weight,
    extract_actor_embedding_weight,
)
from verl_speco.utils.embedding_keys import initialize_draft_embeddings
from verl_speco.workers.speco_worker import SpecoWorker


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ToyActor(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.embed_tokens


class _ToyDrafter(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.embed_tokens.weight.requires_grad_(False)
        self.fc = nn.Linear(dim, dim, bias=False)
        self.loaded_from_target = False

    def load_embedding(self, _target_model_path: str):
        self.loaded_from_target = True
        with torch.no_grad():
            self.embed_tokens.weight.fill_(-1.0)

    def freeze_embedding(self):
        self.embed_tokens.weight.requires_grad_(False)


def test_end_to_end_sync_checkpoint_reload_and_hot_publish_exclusion(tmp_path: Path):
    """End-to-end driver -> actor export -> worker -> trainer -> checkpoint reload."""
    actor = _ToyActor(vocab=10, dim=4)
    with torch.no_grad():
        actor.model.embed_tokens.weight.copy_(
            torch.arange(40, dtype=torch.float32).view(10, 4) + 1.0
        )
        actor.lm_head.weight.fill_(-99.0)  # untied head must never be chosen

    actor_worker = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=OmegaConf.create({"actor": {"strategy": "ddp"}}),
        actor=SimpleNamespace(actor_module=actor, engine=None),
    )

    drafter = _ToyDrafter(vocab=10, dim=4)
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.backend = SimpleNamespace(
        trains_draft_embeddings=False, model_type="dflash"
    )
    trainer._frozen_param_names = {"model.embed_tokens.weight"}
    trainer.model = drafter
    trainer._pending_target_embedding_weight = None
    trainer._pending_target_embedding_weight_step = None
    trainer._applied_target_embedding_weight_step = None
    trainer._has_ever_applied_target_embedding = False
    trainer._last_target_embedding_sync_metrics = {}

    worker = SpecoWorker.__new__(SpecoWorker)
    worker._rank = 0
    worker.replica_rank = 0
    worker.enable_drafter = True
    worker.in_drafter_train_group = True
    worker.is_drafter_group_leader = True
    worker.trainer = trainer

    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "sync_target_embeddings_interval": 1,
                        }
                    }
                }
            }
        }
    )
    driver.global_steps = 1
    driver._speco_drafter_training_config = (
        lambda: driver.config.actor_rollout_ref.rollout.drafter.training
    )
    driver._ray_get_if_needed = lambda x: x
    driver._first_non_null = lambda seq: next((i for i in seq if i is not None), None)
    driver._speco_actor_rollout_method = lambda _name: lambda: [
        export_actor_embedding_weight(actor_worker)
    ]
    driver.speco_sync_target_embeddings_weight = lambda payload, global_step=None: [
        worker.sync_target_embeddings_weight(payload, global_step=global_step)
    ]

    metrics = driver._speco_sync_target_embeddings_weight()
    assert metrics["drafter/embed_synced"] == 1
    assert metrics["drafter/embed_sync_applied_version"] == 1
    assert drafter.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(
        drafter.embed_tokens.weight, actor.model.embed_tokens.weight
    )

    # Hot-publish excludes frozen embed_tokens.weight while offline checkpoints save it.
    publish_state = {
        k: v
        for k, v in drafter.state_dict().items()
        if not trainer._is_frozen_publish_param(k)
    }
    assert "embed_tokens.weight" not in publish_state
    assert "fc.weight" in publish_state

    ckpt_dir = tmp_path / "ckpt_step_1"
    ckpt_dir.mkdir()
    (ckpt_dir / "metadata.json").write_text(
        json.dumps(
            {
                "step": 1,
                "format": "pretrained_drafter_checkpoint",
                "complete": True,
                "trainer_state": {
                    "has_ever_applied_target_embedding": True,
                    "applied_target_embedding_weight_step": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    torch.save(drafter.state_dict(), ckpt_dir / "weights.pt")

    # Reload into fresh drafter with sync+resume enabled: preserves synced embeddings
    reloaded = _ToyDrafter(vocab=10, dim=4)
    reloaded.load_state_dict(torch.load(ckpt_dir / "weights.pt", weights_only=True))
    backend_stub = SimpleNamespace(
        trains_draft_embeddings=False,
        config=OmegaConf.create(
            {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "resume_trainer_state_from_checkpoint": True,
                        }
                    }
                }
            }
        ),
    )
    preserved = initialize_draft_embeddings(
        backend_stub,
        reloaded,
        target_model_path=str(tmp_path / "base_target"),
        spec_model_path=str(ckpt_dir),
        loaded_from_checkpoint=True,
    )
    assert preserved is True
    assert reloaded.loaded_from_target is False
    assert reloaded.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(
        reloaded.embed_tokens.weight, actor.model.embed_tokens.weight
    )

    # Reloading the same synced checkpoint with sync=False or resume=False re-seeds from target
    for sync_flag, resume_flag in ((False, True), (True, False), (False, False)):
        reloaded_reseed = _ToyDrafter(vocab=10, dim=4)
        reloaded_reseed.load_state_dict(
            torch.load(ckpt_dir / "weights.pt", weights_only=True)
        )
        stub_reseed = SimpleNamespace(
            trains_draft_embeddings=False,
            config=OmegaConf.create(
                {
                    "rollout": {
                        "drafter": {
                            "training": {
                                "sync_target_embeddings": sync_flag,
                                "resume_trainer_state_from_checkpoint": resume_flag,
                            }
                        }
                    }
                }
            ),
        )
        preserved_reseed = initialize_draft_embeddings(
            stub_reseed,
            reloaded_reseed,
            target_model_path=str(tmp_path / "new_target"),
            spec_model_path=str(ckpt_dir),
            loaded_from_checkpoint=True,
        )
        assert preserved_reseed is False
        assert reloaded_reseed.loaded_from_target is True
        assert reloaded_reseed.embed_tokens.weight.requires_grad is False


def _dtensor_worker(rank: int, world_size: int, port: int) -> None:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        # Full-vocab Shard(0) + Shard(1) sync with global all_reduce diff check
        src_full = torch.arange(32, dtype=torch.float32).view(8, 4) + 2.0
        for shard_dim in (0, 1):
            init_full = torch.ones((8, 4), dtype=torch.float32)
            sharded_param = nn.Parameter(
                distribute_tensor(init_full.clone(), mesh, [Shard(shard_dim)]),
                requires_grad=False,
            )

            class _DTensorDrafter(nn.Module):
                def __init__(self, p: nn.Parameter):
                    super().__init__()
                    self.embed_tokens = nn.Module()
                    self.embed_tokens.weight = p

            mod = _DTensorDrafter(sharded_param)
            res = apply_target_embedding_weight(mod, src_full, global_step=1)
            assert res["applied"] is True
            assert mod.embed_tokens.weight.requires_grad is False
            gathered = mod.embed_tokens.weight.full_tensor()
            torch.testing.assert_close(gathered, src_full)
            expected_diff = src_full - init_full
            assert res["l2_diff"] == pytest.approx(
                float(expected_diff.pow(2).sum().sqrt().item()), rel=1e-5
            )
            assert res["max_abs_diff"] == pytest.approx(
                float(expected_diff.abs().max().item()), rel=1e-5
            )

        # Reduced-vocab d2t mapping on Shard(0) DTensor drafter
        target_ids = torch.tensor([6, 1, 4, 2], dtype=torch.long)
        d2t = target_ids - torch.arange(4, dtype=torch.long)
        t2d = torch.zeros(8, dtype=torch.bool)
        t2d[target_ids] = True
        red_param = nn.Parameter(
            distribute_tensor(torch.zeros((4, 4)), mesh, [Shard(0)]),
            requires_grad=False,
        )

        class _DTensorReducedDrafter(nn.Module):
            def __init__(self, p: nn.Parameter):
                super().__init__()
                self.embed_tokens = nn.Module()
                self.embed_tokens.weight = p
                self.register_buffer("d2t", d2t)
                self.register_buffer("t2d", t2d)

        red_mod = _DTensorReducedDrafter(red_param)
        apply_target_embedding_weight(red_mod, src_full, global_step=2)
        assert isinstance(red_mod.embed_tokens.weight, DTensor)
        torch.testing.assert_close(
            red_mod.embed_tokens.weight.full_tensor(), src_full[target_ids]
        )

        # R2-P1-02 live 2-rank collective proof: Shard(0) spanning rollout_dp_rank=0 and
        # rollout_dp_rank=1 (cross-replica fsdp_shard_size=2) calling save_checkpoint
        # with pending embeddings completes collective all_reduce on BOTH ranks before
        # rank 1 returns not_checkpoint_replica (would hang if applied after filtering).
        import verl_speco.trainer.base_trainer as base_trainer_mod

        orig_dev_name = base_trainer_mod.device_name
        base_trainer_mod.device_name = "cpu"
        try:
            ckpt_param = nn.Parameter(
                distribute_tensor(
                    torch.ones((8, 4), dtype=torch.float32), mesh, [Shard(0)]
                ),
                requires_grad=False,
            )
            ckpt_mod = _DTensorDrafter(ckpt_param)
            tr = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
            tr.backend = SimpleNamespace(trains_draft_embeddings=False)
            tr.model = ckpt_mod
            tr.checkpoint_dir = "/tmp/unused_ckpt_dir"
            tr.rollout_dp_rank = rank
            tr.training_device_mesh = mesh
            tr.fsdp_device_mesh = mesh
            tr._pending_target_embedding_weight = src_full.clone()
            tr._pending_target_embedding_weight_step = 3
            tr._applied_target_embedding_weight_step = None
            tr._has_ever_applied_target_embedding = False
            tr._pending_full_checkpoint_future = None
            tr._dump_ep_expert_slices_or_fail = lambda _p: None
            tr._use_flattened_drafter_fsdp_mesh = lambda: False
            tr._use_replica_local_bubble_group = lambda: False
            tr._is_checkpoint_leader = lambda: False
            tr._sync_checkpoint_phase_error = lambda _err, _phase: None
            tr._save_optimizer_checkpoint = lambda _p: {}
            tr._save_checkpoint_async = lambda _step, _opt, defer_completion=False: None

            ckpt_res = tr.save_checkpoint(step=3, wait=True)
            if rank == 1:
                assert ckpt_res["reason"] == "not_checkpoint_replica"
            else:
                assert ckpt_res["saved"] is True
            assert tr._pending_target_embedding_weight is None
            assert tr._applied_target_embedding_weight_step == 3
            torch.testing.assert_close(
                ckpt_mod.embed_tokens.weight.full_tensor(), src_full
            )
        finally:
            base_trainer_mod.device_name = orig_dev_name
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_dtensor_embedding_sync_full_and_d2t():
    pytest.importorskip("torch.distributed.tensor")
    mp.spawn(_dtensor_worker, args=(2, _free_port()), nprocs=2, join=True)


def test_fsdp1_multimodal_scoped_summon_d2t_and_non_leaf_view(monkeypatch):
    """Verify FSDP1 multimodal extraction, scoped child summon with root d2t, and non-leaf views."""
    from contextlib import contextmanager

    summon_calls: list[tuple[object, bool, bool]] = []

    class _FakeFSDP(nn.Module):
        def __init__(self, inner: nn.Module, *, is_root: bool):
            super().__init__()
            self._fsdp_wrapped_module = inner
            self._is_root = is_root

        @classmethod
        @contextmanager
        def summon_full_params(cls, module, writeback=False, recurse=True):
            summon_calls.append((module, writeback, recurse))
            yield

    monkeypatch.setattr(torch.distributed.fsdp, "FullyShardedDataParallel", _FakeFSDP)

    # 1) Multimodal Actor with front-loaded vision_pos_embed + text model.embed_tokens
    class _VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(6, 4), is_root=False)
            with torch.no_grad():
                self.vision_pos_embed._fsdp_wrapped_module.weight.fill_(77.0)
            self.model = nn.Module()
            text_emb = nn.Embedding(8, 4)
            with torch.no_grad():
                text_emb.weight.copy_(
                    torch.arange(32, dtype=torch.float32).view(8, 4) + 5.0
                )
            self.model.embed_tokens = _FakeFSDP(text_emb, is_root=False)
            self.head = nn.Linear(4, 8, bias=False)

        def get_input_embeddings(self):
            return self.model.embed_tokens

    vlm = _VLM()
    actor_fsdp = _FakeFSDP(vlm, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(actor_fsdp)
    assert unit is vlm.model.embed_tokens and unit is not vlm.vision_pos_embed
    assert recurse is False

    _, extracted = extract_actor_embedding_weight(actor_fsdp, rank=0)
    expected_actor = torch.arange(32, dtype=torch.float32).view(8, 4) + 5.0
    assert extracted is not None
    torch.testing.assert_close(extracted, expected_actor)
    assert summon_calls == [(vlm.model.embed_tokens, False, False)]

    # 2) Reduced-vocab (d2t) FSDP1 drafter with scoped child FSDP(embed_tokens):
    #    must summon only child embed_tokens while still resolving d2t/t2d from root drafter.
    target_ids = torch.tensor([7, 3, 5, 0], dtype=torch.long)
    d2t = target_ids - torch.arange(4, dtype=torch.long)
    t2d = torch.zeros(8, dtype=torch.bool)
    t2d[target_ids] = True

    class _ReducedDrafter(nn.Module):
        def __init__(self):
            super().__init__()
            emb = nn.Embedding(4, 4)
            emb.weight.requires_grad_(False)
            self.embed_tokens = _FakeFSDP(emb, is_root=False)
            self.fc = nn.Linear(4, 4, bias=False)
            self.register_buffer("d2t", d2t)
            self.register_buffer("t2d", t2d)

    raw_draft = _ReducedDrafter()
    draft_fsdp = _FakeFSDP(raw_draft, is_root=True)
    summon_calls.clear()
    res = apply_target_embedding_weight(draft_fsdp, extracted, global_step=1)
    assert res["applied"] is True
    assert summon_calls == [(raw_draft.embed_tokens, True, False)]
    torch.testing.assert_close(
        raw_draft.embed_tokens._fsdp_wrapped_module.weight,
        expected_actor[target_ids],
    )
    assert raw_draft.embed_tokens._fsdp_wrapped_module.weight.requires_grad is False

    # 3) Non-leaf flat-param view (FSDP1 use_orig_params=False) copies cleanly
    flat_backing = torch.zeros(32, dtype=torch.float32, requires_grad=True)
    view_weight = flat_backing.view(8, 4)
    assert view_weight.is_leaf is False
    view_mod = SimpleNamespace(
        named_parameters=lambda **_kw: [("embed_tokens.weight", view_weight)]
    )
    res_view = apply_target_embedding_weight(view_mod, expected_actor, global_step=2)
    assert res_view["applied"] is True
    torch.testing.assert_close(view_weight.detach(), expected_actor)
