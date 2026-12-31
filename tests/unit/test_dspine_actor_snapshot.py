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
"""DSpine uses input and output tables from the same pre-update actor."""

import asyncio
from types import SimpleNamespace

import pytest

from verl_speco.integration.oldlogprob_layer_ids import (
    resolve_drafter_hidden_states_layout,
    resolve_oldlogprob_aux_layer_ids,
)
from verl_speco.integration.rollout_publish import DraftWeightPublishMixin

torch = pytest.importorskip("torch")


@pytest.fixture
def actor():
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Replicate

    # Use actual replicated DTensors; a one-rank fake group needs no sockets
    # and performs no communication on this placement.
    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    if dist.is_initialized():
        pytest.skip("requires a private process group")
    dist.init_process_group("fake", store=dist.HashStore(), world_size=1, rank=0)
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (1,))
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(8, 4)
        model.lm_head = torch.nn.Linear(4, 8, bias=False)
        for module, sign in ((model.embed_tokens, 1), (model.lm_head, -1)):
            local = torch.arange(32, dtype=torch.bfloat16).view(8, 4) * sign
            module.weight = torch.nn.Parameter(
                DTensor.from_local(local, mesh, [Replicate()])
            )
        yield SimpleNamespace(
            _is_actor=True,
            rank=0,
            actor=SimpleNamespace(engine=SimpleNamespace(module=model)),
            config={
                "actor": {"strategy": "fsdp2"},
                "rollout": {
                    "drafter": {"speculative_algorithm": "DSPINE", "training": {}}
                },
            },
        )
    finally:
        dist.destroy_process_group()


def _export(worker, **kwargs):
    return DraftWeightPublishMixin.get_actor_lm_head_weight(
        worker, include_input_embedding=True, **kwargs
    )


@pytest.mark.parametrize("wire", [False, True])
def test_actor_snapshot_is_immutable_and_refreshed(actor, monkeypatch, wire):
    from verl_speco.integration.tensor_wire import decode_cpu_tensors

    monkeypatch.setattr(torch.cuda, "is_available", lambda: wire)
    before = _export(actor)
    with torch.no_grad():
        for table in actor.actor.engine.module.parameters():
            table.to_local().add_(1)
    after = _export(actor)

    original = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
    for offset, payload in enumerate((before, after)):
        assert payload["export_diagnostics"]["payload_bytes"] == original.nbytes * 2
        assert ("head_wire" in payload) is wire
        if wire:
            assert (
                payload["weight"] is None and payload["dspine_input_embedding"] is None
            )
            payload = decode_cpu_tensors(payload["head_wire"])
        torch.testing.assert_close(payload["weight"], -original + offset)
        torch.testing.assert_close(payload["dspine_input_embedding"], original + offset)


def test_non_leader_participates_in_both_gathers(actor, monkeypatch):
    from torch.distributed.tensor import DTensor

    actor.rank = 1
    gathered = []
    full_tensor = DTensor.full_tensor

    def record(tensor):
        gathered.append(tensor.to_local()[0, 1].item())
        return full_tensor(tensor)

    monkeypatch.setattr(DTensor, "full_tensor", record)
    assert _export(actor) is None
    assert gathered == [-1, 1]


@pytest.mark.parametrize("missing", ["lm_head", "embed_tokens"])
def test_missing_actor_table_cannot_use_a_fallback(actor, missing):
    delattr(actor.actor.engine.module, missing)
    with pytest.raises(RuntimeError, match="exposed FSDP2"):
        _export(actor)


def test_sparse_export_and_incompatible_shapes_are_rejected(actor):
    with pytest.raises(ValueError, match="full synchronous"):
        _export(actor, row_indices=[1, 3])
    embedding = actor.actor.engine.module.embed_tokens
    embedding.weight = torch.nn.Parameter(embedding.weight.detach()[:4])
    with pytest.raises(RuntimeError, match="shapes disagree"):
        _export(actor)


def test_oldlogprob_uses_checkpoint_decoder_ids_plus_final_norm():
    cfg = {"speculative_algorithm": "DSPINE"}
    ids = [1, 9, 17, 25, 33]
    assert resolve_drafter_hidden_states_layout("DSPINE", {}) == "dflash_aux_plus_last"
    assert (
        resolve_oldlogprob_aux_layer_ids(
            cfg,
            target_num_hidden_layers=36,
            model_configs=[{"dflash_config": {"target_layer_ids": ids}}],
        )
        == ids
    )
    with pytest.raises(ValueError, match="target_layer_ids"):
        resolve_oldlogprob_aux_layer_ids(cfg, target_num_hidden_layers=36)


@pytest.fixture
def four_rank_trainer(monkeypatch):
    """Model TP1 placement with real DeviceMesh/DTensor and a fake CPU group."""
    import torch.distributed as dist
    from omegaconf import OmegaConf

    pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    pytest.importorskip("verl")
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend
    from verl_speco.trainer import base_trainer

    if dist.is_initialized():
        pytest.skip("requires a private process group")
    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    monkeypatch.setattr(base_trainer, "get_device_id", lambda: 0)
    dist.init_process_group("fake", store=dist.HashStore(), world_size=4, rank=0)
    try:
        mesh = dist.device_mesh.init_device_mesh(
            "cpu", (4, 1), mesh_dim_names=("dp", "sp")
        )
        training = {
            "mode": "online",
            "strategy": "fsdp2",
            "step": 1,
            "fsdp_shard_size": -1,
        }
        config = OmegaConf.create(
            {
                "actor": {"strategy": "fsdp2"},
                "rollout": {
                    "tensor_model_parallel_size": 1,
                    "drafter": {
                        "speculative_algorithm": "DSPINE",
                        "training": training,
                    },
                },
            }
        )
        yield base_trainer.DrafterBaseTrainer(
            config, 4, 0, mesh, DSpineTrainerBackend(config, None)
        )
    finally:
        dist.destroy_process_group()


def test_online_shards_and_checkpoints_across_tp1_replicas(four_rank_trainer):
    from torch.distributed.tensor import DTensor, Replicate, Shard

    trainer = four_rank_trainer
    mesh = trainer.fsdp_device_mesh
    assert mesh.size() == 4 and mesh.mesh_dim_names == ("dp",)
    assert trainer.training_device_mesh.shape == (4, 1)
    assert trainer._checkpoint_process_group() is mesh.get_group()
    model = torch.nn.Linear(4, 16, bias=False)
    model.weight = torch.nn.Parameter(
        DTensor.from_local(torch.ones(4, 4), mesh, [Shard(0)])
    )
    trainer.backend.check_shards(model, mesh)
    model.weight = torch.nn.Parameter(
        DTensor.from_local(torch.ones(16, 4), mesh, [Replicate()])
    )
    with pytest.raises(RuntimeError, match="sharding"):
        trainer.backend.check_shards(model, mesh)

    trainer.training_device_mesh = torch.distributed.device_mesh.init_device_mesh(
        "cpu", (2, 2), mesh_dim_names=("dp", "sp")
    )
    with pytest.raises(ValueError, match="TP1"):
        trainer._resolve_drafter_fsdp_device_mesh()


def test_frozen_decoder_and_trainable_embedding_are_rejected():
    from verl_speco.backends.dspine_trainer_backend import DSpineTrainerBackend
    from test_dspine_model import make_tiny_draft

    draft = make_tiny_draft()
    draft.freeze_embedding()
    DSpineTrainerBackend.check_full_draft(draft)
    draft.layers[0].requires_grad_(False)
    with pytest.raises(RuntimeError, match="Unexpected frozen"):
        DSpineTrainerBackend.check_full_draft(draft)
    draft.layers[0].requires_grad_(True)
    draft.embed_tokens.requires_grad_(True)
    with pytest.raises(RuntimeError, match="embedding"):
        DSpineTrainerBackend.check_full_draft(draft)


@pytest.mark.parametrize("peer_version", [-1, 4])
def test_valid_local_snapshot_rejects_stale_or_missing_peer(
    four_rank_trainer, monkeypatch, peer_version
):
    trainer = four_rank_trainer
    trainer._applied_target_lm_head_weight_step = 3
    trainer.backend.actor_input_embedding = torch.zeros(4, 4)

    def reduce_peer(bounds, op, group):
        assert group is trainer.fsdp_device_mesh.get_group()
        assert op == torch.distributed.ReduceOp.MIN
        other = bounds.new_tensor([peer_version, -peer_version])
        bounds.copy_(torch.minimum(bounds, other))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_peer)
    with pytest.raises(RuntimeError, match="snapshot mismatch"):
        trainer._validate_dspine_snapshot({"_speco_dspine_capture_steps": (3,)}, step=3)


def test_snapshot_and_capture_cannot_both_be_stale(four_rank_trainer):
    trainer = four_rank_trainer
    trainer._applied_target_lm_head_weight_step = 3
    trainer.backend.actor_input_embedding = torch.zeros(4, 4)
    with pytest.raises(RuntimeError, match="snapshot mismatch"):
        trainer._validate_dspine_snapshot({"_speco_dspine_capture_steps": (3,)}, step=4)


def test_invalid_capture_still_votes_on_batch_readiness(four_rank_trainer, monkeypatch):
    trainer = four_rank_trainer
    trainer.config.rollout.drafter.training.collect_hidden_states_from_old_logprob = (
        True
    )
    trainer.model = torch.nn.Linear(4, 4)
    votes = []

    def reject_capture(**kwargs):
        raise ValueError("missing target layer IDs")

    monkeypatch.setattr(trainer, "prepare_training_batch", reject_capture)
    monkeypatch.setattr(trainer, "_sync_batch_readiness", votes.append)
    with pytest.raises(ValueError, match="missing target layer IDs"):
        asyncio.run(trainer._training_step_impl(3))
    assert votes == [False]
