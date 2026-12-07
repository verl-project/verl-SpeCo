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
"""FSDP2 full-state loading when rollout DP/PP keeps ranks out of training."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from omegaconf import OmegaConf

from verl_speco.trainer.base_trainer import DrafterBaseTrainer


def _trainer(training=None, actor_strategy="fsdp2") -> DrafterBaseTrainer:
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.config = SimpleNamespace(
        actor=OmegaConf.create({"fsdp_config": {}, "strategy": actor_strategy}),
        rollout=SimpleNamespace(drafter=OmegaConf.create({"training": training or {}})),
    )
    return trainer


def _mesh(rank_rows) -> SimpleNamespace:
    return SimpleNamespace(
        mesh=torch.tensor(rank_rows, dtype=torch.int64),
        size=lambda: torch.tensor(rank_rows).numel(),
    )


def _patch_dist(monkeypatch, *, world_size: int, rank: int = 0):
    from verl_speco.trainer import base_trainer

    def _get_world_size(group=None):
        return (
            int(getattr(group, "size", world_size)) if group is not None else world_size
        )

    monkeypatch.setattr(base_trainer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(base_trainer.dist, "get_world_size", _get_world_size)
    monkeypatch.setattr(base_trainer.dist, "get_rank", lambda: rank)


def _build_trainer(
    trainer: DrafterBaseTrainer,
    model: torch.nn.Module,
    *,
    mesh_rows,
    training_group_world_size: int,
    dp_group_world_size: int,
    build_model=None,
) -> DrafterBaseTrainer:
    trainer.rollout_dp_rank = 0
    trainer._pending_target_lm_head_weight = None
    trainer.runtime_device = torch.device("cpu")
    trainer.pad_token_id = 0
    trainer.rank = 0
    trainer.dp_rank = 0
    trainer.fsdp_device_mesh = _mesh(mesh_rows)
    trainer.training_device_mesh = _mesh(mesh_rows)
    trainer.training_group_world_size = training_group_world_size
    trainer.dp_group_world_size = dp_group_world_size

    backend = SimpleNamespace(
        model_type="dspark",
        setup_optimizer=lambda *args: SimpleNamespace(param_groups=[]),
        setup_scheduler=lambda *args: None,
    )
    if build_model is None:

        def build_model(*args, **kwargs):
            return model, SimpleNamespace(pad_token_id=0)

    backend.build_model = build_model
    trainer.backend = backend

    trainer._prepare_training_config = lambda config: OmegaConf.create(
        {"resume_trainer_state_from_checkpoint": False}
    )
    trainer._apply_pending_target_lm_head_weight = lambda: None
    return trainer


def _patch_fsdp2(monkeypatch):
    import torch.distributed.checkpoint.state_dict as torch_state_dict

    from verl_speco.trainer import base_trainer

    calls = {"apply": 0, "broadcast": 0, "local": []}

    def _apply(model, fsdp_kwargs, fsdp_config):
        calls["apply"] += 1

    def _broadcast(model, full_state, mesh, cpu_offload):
        calls["broadcast"] += 1

    def _set_model_state_dict(model, full_state, options=None):
        calls["local"].append((full_state, options))

    monkeypatch.setattr(base_trainer, "apply_fsdp2", _apply)
    monkeypatch.setattr(base_trainer, "fsdp2_load_full_state_dict", _broadcast)
    monkeypatch.setattr(torch_state_dict, "set_model_state_dict", _set_model_state_dict)
    return calls


def test_group_spans_world_detects_full_coverage(monkeypatch) -> None:
    _patch_dist(monkeypatch, world_size=4)
    trainer = _trainer()
    trainer.training_process_group = None

    trainer.training_device_mesh = _mesh([[0, 1], [2, 3]])
    assert trainer._drafter_group_spans_default_world()

    trainer.training_device_mesh = _mesh([[0], [2]])
    assert not trainer._drafter_group_spans_default_world()


def test_group_spans_world_handles_subset_and_single_replica(monkeypatch) -> None:
    _patch_dist(monkeypatch, world_size=2)
    trainer = _trainer()
    trainer.training_process_group = None

    trainer.training_device_mesh = _mesh([[0]])
    assert not trainer._drafter_group_spans_default_world()

    _patch_dist(monkeypatch, world_size=2)
    trainer.training_device_mesh = None
    trainer.training_process_group = SimpleNamespace(size=2)
    assert trainer._drafter_group_spans_default_world()

    trainer.training_process_group = SimpleNamespace(size=1)
    assert not trainer._drafter_group_spans_default_world()


def test_group_spans_world_requires_initialized_dist(monkeypatch) -> None:
    from verl_speco.trainer import base_trainer

    monkeypatch.setattr(base_trainer.dist, "is_initialized", lambda: False)
    trainer = _trainer()
    trainer.training_device_mesh = _mesh([[0, 1]])
    trainer.training_process_group = None
    assert not trainer._drafter_group_spans_default_world()


def test_single_rank_world_counts_as_covered(monkeypatch) -> None:
    _patch_dist(monkeypatch, world_size=1)
    trainer = _trainer()
    trainer.training_device_mesh = _mesh([[0]])
    trainer.training_process_group = None
    assert trainer._drafter_group_spans_default_world()


def test_fsdp2_load_distributes_locally_when_group_is_subset(monkeypatch) -> None:
    model = torch.nn.Linear(4, 4)
    trainer = _build_trainer(
        _trainer(training={"strategy": "fsdp2"}),
        model,
        mesh_rows=[[0], [2]],
        training_group_world_size=1,
        dp_group_world_size=2,
    )
    _patch_dist(monkeypatch, world_size=4)
    calls = _patch_fsdp2(monkeypatch)

    moves = []
    monkeypatch.setattr(model, "to", lambda device: moves.append(device) or model)

    trainer._build_draft_model()

    assert moves == [trainer.runtime_device]
    assert calls["apply"] == 1
    assert calls["broadcast"] == 0
    assert len(calls["local"]) == 1
    full_state, options = calls["local"][0]
    assert set(full_state) == set(model.state_dict())
    assert options.full_state_dict is True
    assert options.broadcast_from_rank0 is False
    assert options.cpu_offload is False


def test_fsdp2_load_keeps_world_broadcast_when_group_covers_world(monkeypatch) -> None:
    model = torch.nn.Linear(4, 4)
    trainer = _build_trainer(
        _trainer(training={"strategy": "fsdp2"}),
        model,
        mesh_rows=[[0, 1], [2, 3]],
        training_group_world_size=2,
        dp_group_world_size=2,
    )
    _patch_dist(monkeypatch, world_size=4)
    calls = _patch_fsdp2(monkeypatch)

    moves = []
    monkeypatch.setattr(model, "to", lambda device: moves.append(device) or model)

    trainer._build_draft_model()

    assert moves == []
    assert calls["apply"] == 1
    assert calls["broadcast"] == 1
    assert calls["local"] == []


def test_init_on_meta_skip_loading_is_disabled_for_subset_group(monkeypatch) -> None:
    model = torch.nn.Linear(4, 4)
    seen = {}

    def build_model(*args, **kwargs):
        seen["skip"] = getattr(trainer.backend, "_skip_weight_loading", False)
        return model, SimpleNamespace(pad_token_id=0)

    trainer = _build_trainer(
        _trainer(training={"strategy": "fsdp2", "init_on_meta": True}),
        model,
        mesh_rows=[[0], [2]],
        training_group_world_size=1,
        dp_group_world_size=2,
        build_model=build_model,
    )
    _patch_dist(monkeypatch, world_size=4, rank=2)
    _patch_fsdp2(monkeypatch)
    monkeypatch.setattr(model, "to", lambda device: model)

    trainer._build_draft_model()

    assert seen["skip"] is False


def test_init_on_meta_skip_loading_kept_when_group_covers_world(monkeypatch) -> None:
    model = torch.nn.Linear(4, 4)
    seen = {}

    def build_model(*args, **kwargs):
        seen["skip"] = getattr(trainer.backend, "_skip_weight_loading", False)
        return model, SimpleNamespace(pad_token_id=0)

    trainer = _build_trainer(
        _trainer(training={"strategy": "fsdp2", "init_on_meta": True}),
        model,
        mesh_rows=[[0, 1]],
        training_group_world_size=2,
        dp_group_world_size=1,
        build_model=build_model,
    )
    _patch_dist(monkeypatch, world_size=2, rank=1)
    _patch_fsdp2(monkeypatch)

    trainer._build_draft_model()

    assert seen["skip"] is True


def test_random_init_with_subset_group_fails_closed(monkeypatch) -> None:
    trainer = _build_trainer(
        _trainer(training={"strategy": "fsdp2", "dsv4_dspark_random_init": True}),
        torch.nn.Linear(4, 4),
        mesh_rows=[[0], [2]],
        training_group_world_size=1,
        dp_group_world_size=2,
    )
    _patch_dist(monkeypatch, world_size=4)

    with pytest.raises(ValueError, match="random_init requires"):
        trainer._build_draft_model()
