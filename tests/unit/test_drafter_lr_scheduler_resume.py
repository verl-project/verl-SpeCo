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
"""Standalone drafter LR-scheduler resume keeps the current run's settings."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl_speco.backends.lr_scheduler import build_drafter_lr_scheduler
from verl_speco.trainer.base_trainer import DrafterBaseTrainer

BASE_LR = 1.0
PARAMS = {
    "lr_decay_steps": "decay_steps",
    "lr_warmup_steps": "warmup_steps",
    "min_lr_ratio": "min_lr_ratio",
}


def _linear_ratio(step, decay, warmup, min_ratio):
    if warmup > 0 and step < warmup:
        return float(step) / float(warmup)
    progress = min(max(step - warmup, 0) / (decay - warmup), 1.0)
    return min_ratio + (1.0 - min_ratio) * (1.0 - progress)


def _cosine_ratio(step, decay, warmup, min_ratio):
    if warmup > 0 and step < warmup:
        return float(step) / float(warmup)
    progress = min(max(step - warmup, 0) / (decay - warmup), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def _build_trainer(
    monkeypatch,
    current_cfg,
    resume_steps,
    scheduler_state,
    *,
    standalone=True,
    load_optimizer=None,
    setup_optimizer=None,
    restored_steps=None,
    has_recipe=False,
    scheduler_enabled=True,
    resume_enabled=True,
    trainer_state_extra=None,
):
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer._standalone_training_plan = {"world_size": 1}
    if standalone:
        trainer._rebuild_lr_scheduler_on_resume = True
        trainer._legacy_standalone_optimizer_resume = not has_recipe
    trainer.rollout_dp_rank = 0
    trainer._is_checkpoint_leader = lambda: True
    trainer.pad_token_id = 0
    trainer.runtime_device = torch.device("cpu")
    trainer._pending_target_lm_head_weight = None
    trainer._applied_target_lm_head_weight_step = None
    trainer._block_lattice_loss = None
    trainer.use_native_dp_sp = False
    trainer.fsdp_device_mesh = None
    trainer.training_process_group = None
    trainer.training_group_world_size = 1
    trainer.config = OmegaConf.create(
        {
            "rollout": {
                "drafter": {
                    "model_path": "fake-checkpoint",
                    "training": {
                        "init_on_meta": False,
                        "dsv4_dspark_random_init": False,
                    },
                }
            }
        }
    )

    backend = SimpleNamespace()
    backend.model_type = "dflash"
    backend.build_model = lambda: (
        torch.nn.Linear(2, 2),
        SimpleNamespace(pad_token_id=0),
    )
    backend.setup_optimizer = setup_optimizer or (
        lambda model, cfg: torch.optim.SGD(
            model.parameters(), lr=float(cfg["lr"]), foreach=False, fused=False
        )
    )

    def setup_scheduler(optimizer, cfg):
        assert restored_steps is None, (
            "Scheduler initialized before validating restored steps"
        )
        if scheduler_enabled:
            return build_drafter_lr_scheduler(optimizer, cfg)
        return None

    backend.setup_scheduler = setup_scheduler
    trainer.backend = backend

    trainer._is_ep_active = lambda: False
    trainer._is_ep_enabled = lambda: False
    trainer._drafter_strategy = lambda: "ddp"
    trainer._full_training_group = lambda: None
    trainer._full_training_world_size = lambda: 1
    trainer._prepare_training_config = lambda rollout: OmegaConf.create(
        {
            **current_cfg,
            "lr": BASE_LR,
            "resume_trainer_state_from_checkpoint": resume_enabled,
        }
    )
    trainer._apply_pending_target_lm_head_weight = lambda: None
    restored = {
        "optimizer_steps_total": resume_steps,
        "training_steps": resume_steps,
        "lr_scheduler": scheduler_state,
        **(restored_steps or {}),
    }

    def restore_optimizer(path, metadata):
        if load_optimizer is not None:
            load_optimizer(trainer)
        return restored

    trainer._load_optimizer_checkpoint = restore_optimizer

    monkeypatch.setattr("torch.distributed.is_initialized", lambda: False)
    monkeypatch.setattr(
        "verl_speco.trainer.checkpoint.get_drafter_checkpoint_metadata",
        lambda path: {"optimizer": True},
    )
    monkeypatch.setattr(
        "verl_speco.trainer.checkpoint.get_drafter_trainer_state",
        lambda path: {
            "optimizer_steps_total": resume_steps,
            "training_steps": resume_steps,
            **(trainer_state_extra or {}),
        },
    )
    monkeypatch.setattr(
        "verl_speco.trainer.checkpoint.get_drafter_checkpoint_step",
        lambda path: resume_steps,
    )

    trainer._build_draft_model()
    if scheduler_enabled:
        from verl_speco.trainer.standalone_resume import resolve_resume_trainer_state

        expected_resume = resolve_resume_trainer_state(
            {"resume_trainer_state_from_checkpoint": resume_enabled}
        )
        assert trainer.lr_scheduler.last_epoch == (resume_steps if expected_resume else 0)
    return trainer


def _assert_current_hyperparameters(trainer, current_cfg):
    scheduler = trainer.lr_scheduler
    for cfg_name, attr_name in PARAMS.items():
        assert getattr(scheduler, attr_name) == current_cfg[cfg_name]
    assert scheduler.base_lrs == [BASE_LR]
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(
        scheduler.get_lr()[0], rel=1e-12
    )


def _assert_schedule(trainer, expected_ratios):
    scheduler = trainer.lr_scheduler
    for step, ratio in expected_ratios.items():
        assert scheduler.last_epoch == step
        assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(
            BASE_LR * ratio, rel=1e-9
        )
        trainer.optimizer.step()
        scheduler.step()


def test_non_standalone_resume_still_restores_checkpoint_schedule(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 100,
        "lr_warmup_steps": 0,
        "min_lr_ratio": 0.0,
    }
    checkpoint = {
        "last_epoch": 20,
        "decay_steps": 50,
        "warmup_steps": 5,
        "min_lr_ratio": 0.5,
        "base_lrs": [0.2],
        "_last_lr": [0.14],
    }
    trainer = _build_trainer(monkeypatch, current, 20, checkpoint, standalone=False)
    assert trainer.lr_scheduler.decay_steps == 50
    assert trainer.lr_scheduler.warmup_steps == 5
    assert trainer.lr_scheduler.min_lr_ratio == 0.5
    assert trainer.lr_scheduler.base_lrs == [0.2]
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.14)


def test_non_standalone_resume_without_scheduler_state_keeps_optimizer_lr(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 100,
        "lr_warmup_steps": 0,
        "min_lr_ratio": 0.0,
    }

    def restore(trainer):
        trainer.optimizer.param_groups[0]["lr"] = 0.08

    trainer = _build_trainer(
        monkeypatch, current, 20, None, standalone=False, load_optimizer=restore
    )
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.08)


@pytest.mark.parametrize("scheduler_state", [{"last_epoch": 20}, None])
def test_dcp_optimizer_lr_does_not_override_current_base_lr(
    monkeypatch, tmp_path, scheduler_state
):
    import torch.distributed.checkpoint as dcp

    from verl_speco.trainer.base_trainer import (
        _DrafterOptimizerState,
        _optimizer_load_planner,
    )

    monkeypatch.setattr(_DrafterOptimizerState, "_is_ddp", lambda self: True)
    old_model = torch.nn.Linear(2, 2)
    old_optimizer = torch.optim.SGD(
        old_model.parameters(), lr=0.08, foreach=False, fused=False
    )
    old_optimizer.param_groups[0]["initial_lr"] = 0.2
    checkpoint = tmp_path / "optimizer"
    dcp.save(
        {"optimizer": _DrafterOptimizerState(old_model, old_optimizer)},
        checkpoint_id=checkpoint,
    )

    def restore(trainer):
        dcp.load(
            {
                "optimizer": _DrafterOptimizerState(
                    trainer.model, trainer.optimizer, validate_groups=True
                )
            },
            checkpoint_id=checkpoint,
            planner=_optimizer_load_planner(load_ddp_state=True, validate_groups=True),
        )
        assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.08)

    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 100,
        "lr_warmup_steps": 0,
        "min_lr_ratio": 0.0,
    }
    trainer = _build_trainer(
        monkeypatch, current, 20, scheduler_state, load_optimizer=restore
    )
    _assert_current_hyperparameters(trainer, current)
    assert trainer.lr_scheduler.get_last_lr() == pytest.approx([0.8])
    parameter = next(trainer.model.parameters())
    before = parameter.detach().clone()
    parameter.grad = torch.ones_like(parameter)
    trainer.optimizer.step()
    torch.testing.assert_close(parameter, before - 0.8)


def test_weights_only_run_can_save_and_resume_optimizer_and_data(monkeypatch, tmp_path):
    import torch.distributed.checkpoint as dcp

    from verl_speco.trainer.base_trainer import _DrafterOptimizerState
    from verl_speco.trainer.draft_training_loop import (
        _load_resume_across_ranks,
        _standalone_recipe,
        _validate_resume_optimizer_step,
    )
    from verl_speco.trainer.standalone_resume import save_standalone_resume

    current = {
        "lr": BASE_LR,
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 10,
        "lr_warmup_steps": 0,
        "min_lr_ratio": 0.0,
    }

    def setup_optimizer(model, cfg):
        return torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], foreach=False, fused=False
        )

    def unexpected_restore(trainer):
        pytest.fail("Weights-only initialization must skip optimizer restore")

    initial = _build_trainer(monkeypatch, current, 7, {"last_epoch": 7},
                             resume_enabled=False, setup_optimizer=setup_optimizer,
                             load_optimizer=unexpected_restore)
    assert initial.optimizer_steps_total == 0
    for _ in range(3):
        for parameter in initial.model.parameters():
            parameter.grad = torch.ones_like(parameter)
        initial.optimizer.step()
        initial.lr_scheduler.step()

    checkpoint = tmp_path / "checkpoint"
    dcp.save({"optimizer": _DrafterOptimizerState(initial.model, initial.optimizer)},
             checkpoint_id=checkpoint / "optimizer")
    source = tmp_path / "input.jsonl"
    source.write_text("{}\n", encoding="utf-8")
    saved_plan = {"world_size": 1, "recipe": _standalone_recipe(
        {**current, "resume_trainer_state_from_checkpoint": False}, None)}
    save_standalone_resume(checkpoint, [0, 1, 2], optimizer_step=3, input_path=source,
                           training_plan=saved_plan, data_progress={"epoch": 0, "batch_index": 3})
    plan = {"world_size": 1, "recipe": _standalone_recipe(
        {**current, "resume_trainer_state_from_checkpoint": True}, None)}
    consumed, metadata = _load_resume_across_ranks(checkpoint, source, plan, 1)

    def restore(trainer):
        dcp.load({"optimizer": _DrafterOptimizerState(trainer.model, trainer.optimizer)},
                 checkpoint_id=checkpoint / "optimizer")

    resumed = _build_trainer(monkeypatch, current, 3, initial.lr_scheduler.state_dict(),
                             setup_optimizer=setup_optimizer, load_optimizer=restore, has_recipe=True)
    _validate_resume_optimizer_step(metadata, resumed.optimizer_steps_total, require_sidecar=True)
    assert resumed.optimizer_steps_total == resumed.training_steps == 3
    assert resumed.lr_scheduler.get_last_lr() == pytest.approx([0.7])
    assert consumed == {0, 1, 2}
    assert metadata["data_progress"] == {"epoch": 0, "batch_index": 3}
    for old, new in zip(initial.optimizer.state.values(), resumed.optimizer.state.values(), strict=True):
        for key in ("step", "exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(old[key], new[key])


@pytest.mark.parametrize("setting", ["", "null", "none"])
def test_null_strings_disable_optimizer_restore(monkeypatch, setting):
    def unexpected_restore(trainer):
        pytest.fail("Resume is disabled by the configured string")

    trainer = _build_trainer(
        monkeypatch, {"lr_scheduler_type": "linear", "lr_decay_steps": 10},
        3, {"last_epoch": 3}, resume_enabled=setting, load_optimizer=unexpected_restore,
    )
    assert trainer.optimizer_steps_total == trainer.training_steps == 0
    assert trainer.lr_scheduler.last_epoch == 0


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("partially_initialized", [False, True])
@pytest.mark.parametrize("optimizer_name", ["adamw", "muon"])
def test_ddp_checkpoint_restores_lazy_optimizer_state(
    monkeypatch, tmp_path, legacy, partially_initialized, optimizer_name
):
    from verl_speco.backends.optimizers import _muon_kernel_available
    from verl_speco.trainer.base_trainer import _DrafterOptimizerState

    if optimizer_name == "muon" and not _muon_kernel_available():
        pytest.skip("Muon optimizer requires the torch Muon kernel")
    # Exercise the DDP adapter path without requiring a live process group.
    monkeypatch.setattr(_DrafterOptimizerState, "_is_ddp", lambda self: True)
    _check_ddp_checkpoint_restore(tmp_path, legacy, partially_initialized, optimizer_name)


def _check_ddp_checkpoint_restore(tmp_path, legacy, partially_initialized, optimizer_name,
                                  *, process_group=None, rank=0):
    import json
    import torch.distributed.checkpoint as dcp

    from verl_speco.backends.optimizers import MuonAdamW
    from verl_speco.trainer.base_trainer import _DrafterOptimizerState

    def make_optimizer(model):
        if optimizer_name == "muon":
            return MuonAdamW([model.weight], [model.bias], lr=0.01)
        return torch.optim.AdamW(
            model.parameters(), lr=0.01, foreach=False, fused=False
        )

    source = torch.nn.Linear(2, 2)
    source_wrapped = (torch.nn.parallel.DistributedDataParallel(source, process_group=process_group)
                      if process_group is not None else source)
    initial = make_optimizer(source)
    for _ in range(3):
        source.weight.grad = torch.ones_like(source.weight)
        if not partially_initialized:
            source.bias.grad = torch.ones_like(source.bias)
        initial.step()

    checkpoint = tmp_path / "optimizer"
    dcp.save({"optimizer": _DrafterOptimizerState(source_wrapped, initial)},
             checkpoint_id=checkpoint, process_group=process_group)
    metadata = {"optimizer": {"format": "torch_distributed_checkpoint", "path": "optimizer",
                              "trainer_state_file": "trainer_state.pt"}}
    if rank == 0:
        torch.save({"version": 1, "optimizer_steps_total": 3, "training_steps": 3},
                   checkpoint / "trainer_state.pt")
        (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    if process_group is not None:
        torch.distributed.barrier(group=process_group)

    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    resumed_model = torch.nn.Linear(2, 2)
    resumed_model.load_state_dict(source.state_dict())
    trainer.model = (torch.nn.parallel.DistributedDataParallel(resumed_model, process_group=process_group)
                     if process_group is not None else resumed_model)
    trainer.optimizer = make_optimizer(resumed_model)
    trainer._legacy_standalone_optimizer_resume = legacy
    trainer._checkpoint_process_group = lambda: process_group
    trainer._use_replica_local_bubble_group = lambda: False
    assert not trainer.optimizer.state

    restored = trainer._load_optimizer_checkpoint(str(tmp_path), metadata)
    assert restored["optimizer_steps_total"] == 3
    for old, new in zip(source.parameters(), trainer.model.parameters(), strict=True):
        assert (old in initial.state) == (new in trainer.optimizer.state)
        if old in initial.state:
            old_state, new_state = initial.state[old], trainer.optimizer.state[new]
            assert old_state.keys() == new_state.keys()
            for key, value in old_state.items():
                torch.testing.assert_close(value, new_state[key])
        old.grad = torch.full_like(old, 0.5)
        new.grad = torch.full_like(new, 0.5)
    # A post-resume update must agree with uninterrupted training, including
    # parameters whose lazy state was absent at checkpoint time.
    initial.step()
    trainer.optimizer.step()
    for old, new in zip(source.parameters(), trainer.model.parameters(), strict=True):
        torch.testing.assert_close(old, new)


def _ddp_optimizer_restore_gloo_worker(rank, port, checkpoint, results):
    import torch.distributed as dist
    from standalone_test_utils import gloo_process_group

    try:
        with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=15):
            _check_ddp_checkpoint_restore(
                checkpoint, False, True, "adamw", process_group=dist.group.WORLD, rank=rank
            )
        results.put((rank, True))
    except BaseException as exc:
        results.put((rank, f"{type(exc).__name__}: {exc}"))


def test_ddp_optimizer_restore_real_two_rank(tmp_path):
    from standalone_test_utils import collect_gloo_workers

    rows = collect_gloo_workers(
        _ddp_optimizer_restore_gloo_worker,
        lambda rank, port, results: (rank, port, tmp_path, results),
    )
    assert all(result is True for _, result in rows), rows


@pytest.mark.parametrize("load_ddp_state", [False, True])
def test_legacy_dcp_rejects_different_optimizer_group_schema(tmp_path, load_ddp_state):
    import torch.distributed.checkpoint as dcp

    from verl_speco.trainer.base_trainer import _optimizer_load_planner

    parameter = torch.nn.Parameter(torch.ones(2))
    adamw = torch.optim.AdamW([parameter], foreach=False, fused=False)
    sgd = torch.optim.SGD([parameter], lr=0.1, foreach=False, fused=False)
    checkpoint = tmp_path / "optimizer"
    dcp.save({"optimizer": adamw.state_dict()}, checkpoint_id=checkpoint)
    with pytest.raises(
        dcp.CheckpointException, match="algorithm or parameter-group schema"
    ):
        dcp.load(
            {"optimizer": sgd.state_dict()},
            checkpoint_id=checkpoint,
            planner=_optimizer_load_planner(load_ddp_state=load_ddp_state, validate_groups=True),
        )


@pytest.mark.parametrize("load_ddp_state,validate_groups", [(False, True), (True, False), (True, True)])
def test_legacy_dcp_reports_missing_planner_data(tmp_path, monkeypatch, load_ddp_state, validate_groups):
    import torch.distributed.checkpoint as dcp

    from verl_speco.trainer.base_trainer import _optimizer_load_planner

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], foreach=False, fused=False)
    checkpoint = tmp_path / "optimizer"
    dcp.save({"optimizer": optimizer.state_dict()}, checkpoint_id=checkpoint)
    reader = dcp.FileSystemReader(checkpoint)
    metadata = reader.read_metadata()
    metadata.planner_data = None
    monkeypatch.setattr(reader, "read_metadata", lambda: metadata)

    with pytest.raises(dcp.CheckpointException, match="missing DCP planner_data"):
        dcp.load(
            {"optimizer": optimizer.state_dict()},
            storage_reader=reader,
            planner=_optimizer_load_planner(load_ddp_state=load_ddp_state, validate_groups=validate_groups),
        )


def test_standalone_resume_without_scheduler_keeps_configured_base_lr(monkeypatch):
    def restore(trainer):
        trainer.optimizer.param_groups[0]["lr"] = 0.08

    trainer = _build_trainer(
        monkeypatch, {}, 2, None, load_optimizer=restore, scheduler_enabled=False
    )
    assert trainer.lr_scheduler is None
    assert trainer.optimizer.param_groups[0]["lr"] == BASE_LR


@pytest.mark.parametrize("has_recipe", [False, True])
def test_adamw_resume_uses_current_options_only_without_recipe(
    monkeypatch, caplog, has_recipe
):
    caplog.set_level("WARNING", logger="verl_speco.trainer.base_trainer")
    old_parameter = torch.nn.Parameter(torch.ones(2, 2))
    old_optimizer = torch.optim.AdamW(
        [old_parameter],
        lr=0.1,
        weight_decay=0.1,
        betas=(0.8, 0.9),
        eps=1e-6,
        foreach=False,
        fused=False,
    )
    old_parameter.grad = torch.ones_like(old_parameter)
    old_optimizer.step()

    def restore(trainer):
        trainer.optimizer.load_state_dict(old_optimizer.state_dict())

    def setup_optimizer(model, cfg):
        return torch.optim.AdamW(
            [model.weight],
            lr=float(cfg["lr"]),
            weight_decay=0.5,
            betas=(0.9, 0.999),
            eps=1e-8,
            foreach=False,
            fused=False,
        )

    trainer = _build_trainer(
        monkeypatch,
        {"lr_scheduler_type": "linear", "lr_decay_steps": 100, "lr_warmup_steps": 0},
        1,
        {"last_epoch": 1},
        load_optimizer=restore,
        setup_optimizer=setup_optimizer,
        has_recipe=has_recipe,
    )
    state = trainer.optimizer.state[trainer.model.weight]
    for key in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(state[key], old_optimizer.state[old_parameter][key])

    observed = []
    with trainer.optimizer.register_step_pre_hook(
        lambda optimizer, args, kwargs: observed.append(dict(optimizer.param_groups[0]))
    ):
        trainer.model.weight.grad = torch.ones_like(trainer.model.weight)
        trainer.optimizer.step()
    if has_recipe:
        for key in ("weight_decay", "betas", "eps"):
            assert observed[0][key] == old_optimizer.param_groups[0][key]
        assert "legacy checkpoint optimizer settings differ" not in caplog.text
        return

    assert observed[0]["weight_decay"] == 0.5
    assert observed[0]["betas"] == (0.9, 0.999)
    assert observed[0]["eps"] == 1e-8
    assert "group 0 weight_decay: checkpoint=0.1, current=0.5" in caplog.text
    assert "group 0 betas: checkpoint=(0.8, 0.9), current=(0.9, 0.999)" in caplog.text
    assert "group 0 eps: checkpoint=1e-06, current=1e-08" in caplog.text


def test_decay_steps_change_uses_current_schedule(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 10,
        "min_lr_ratio": 0.0,
    }
    checkpoint = {
        "last_epoch": 60,
        "decay_steps": 100,
        "warmup_steps": 10,
        "min_lr_ratio": 0.1,
        "base_lrs": [BASE_LR],
    }
    trainer = _build_trainer(monkeypatch, current, 60, checkpoint)
    _assert_current_hyperparameters(trainer, current)
    _assert_schedule(
        trainer,
        {
            60: _linear_ratio(60, 1000, 10, 0.0),
            61: _linear_ratio(61, 1000, 10, 0.0),
        },
    )


def test_min_lr_ratio_change_uses_current_schedule(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 0,
        "min_lr_ratio": 0.0,
    }
    checkpoint = {
        "last_epoch": 900,
        "decay_steps": 1000,
        "warmup_steps": 0,
        "min_lr_ratio": 0.5,
        "base_lrs": [BASE_LR],
    }
    trainer = _build_trainer(monkeypatch, current, 900, checkpoint)
    _assert_current_hyperparameters(trainer, current)
    _assert_schedule(trainer, {900: _linear_ratio(900, 1000, 0, 0.0)})


def test_warmup_resume_syncs_param_group_lr(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 100,
        "min_lr_ratio": 0.0,
    }
    checkpoint = {
        "last_epoch": 30,
        "decay_steps": 1000,
        "warmup_steps": 20,
        "min_lr_ratio": 0.0,
        "base_lrs": [BASE_LR],
    }
    trainer = _build_trainer(monkeypatch, current, 30, checkpoint)
    _assert_current_hyperparameters(trainer, current)
    _assert_schedule(trainer, {30: _linear_ratio(30, 1000, 100, 0.0)})


def test_global_cosine_change_uses_current_schedule(monkeypatch):
    current = {
        "lr_scheduler_type": "global_cosine",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 0,
        "min_lr_ratio": 0.1,
    }
    checkpoint = {
        "last_epoch": 60,
        "decay_steps": 100,
        "warmup_steps": 0,
        "min_lr_ratio": 0.1,
        "base_lrs": [BASE_LR],
    }
    trainer = _build_trainer(monkeypatch, current, 60, checkpoint)
    _assert_current_hyperparameters(trainer, current)
    _assert_schedule(trainer, {60: _cosine_ratio(60, 1000, 0, 0.1)})


def test_consistent_config_matches_fresh_schedule(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 10,
        "min_lr_ratio": 0.1,
    }
    checkpoint = {
        "last_epoch": 60,
        "decay_steps": 1000,
        "warmup_steps": 10,
        "min_lr_ratio": 0.1,
        "base_lrs": [BASE_LR],
    }
    trainer = _build_trainer(monkeypatch, current, 60, checkpoint)

    fresh_param = torch.nn.Parameter(torch.zeros(1))
    fresh_optimizer = torch.optim.SGD(
        [fresh_param], lr=BASE_LR, foreach=False, fused=False
    )
    fresh = build_drafter_lr_scheduler(
        fresh_optimizer, OmegaConf.create({**current, "lr": BASE_LR})
    )
    for _ in range(60):
        fresh_optimizer.step()
        fresh.step()
    assert fresh.last_epoch == trainer.lr_scheduler.last_epoch
    assert fresh.get_lr() == pytest.approx(trainer.lr_scheduler.get_lr())


def test_legacy_checkpoint_without_epoch_is_skipped(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 10,
        "min_lr_ratio": 0.0,
    }
    trainer = _build_trainer(monkeypatch, current, 60, {})
    _assert_current_hyperparameters(trainer, current)


def test_epoch_mismatch_fails_loud(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 10,
        "min_lr_ratio": 0.0,
    }
    checkpoint = {"last_epoch": 50}
    with pytest.raises(RuntimeError, match="does not match"):
        _build_trainer(monkeypatch, current, 100, checkpoint)


@pytest.mark.parametrize("key", ["optimizer_steps_total", "training_steps"])
def test_trainer_step_conflict_takes_precedence_over_scheduler_epoch(monkeypatch, key):
    current = {"lr_scheduler_type": "linear", "lr_decay_steps": 100}
    with pytest.raises(
        RuntimeError,
        match=rf"trainer state mismatch for {key}: metadata=20 optimizer_checkpoint=21",
    ):
        _build_trainer(
            monkeypatch, current, 20, {"last_epoch": 21}, restored_steps={key: 21}
        )


@pytest.mark.parametrize("step,epoch", [(100, "abc"), (20, 20.9), (1, True)])
def test_non_integer_epoch_fails_loud(monkeypatch, step, epoch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 10,
        "min_lr_ratio": 0.0,
    }
    with pytest.raises(RuntimeError, match="not an integer"):
        _build_trainer(monkeypatch, current, step, {"last_epoch": epoch})


def test_scheduler_epoch_negative_boundaries():
    assert DrafterBaseTrainer._restore_lr_scheduler_epoch({"last_epoch": -1}) == -1
    with pytest.raises(RuntimeError, match="out of range"):
        DrafterBaseTrainer._restore_lr_scheduler_epoch({"last_epoch": -2})


def test_non_dict_scheduler_state_is_skipped(monkeypatch):
    current = {
        "lr_scheduler_type": "linear",
        "lr_decay_steps": 1000,
        "lr_warmup_steps": 10,
        "min_lr_ratio": 0.0,
    }
    trainer = _build_trainer(monkeypatch, current, 60, None)
    assert trainer.lr_scheduler.last_epoch == 60
    assert trainer.lr_scheduler.decay_steps == current["lr_decay_steps"]


@pytest.mark.parametrize("override", [None, 0])
def test_dspine_refinement_uses_resumed_cosine_warmup(monkeypatch, override):
    trainer = _build_trainer(
        monkeypatch,
        {
            "speculative_algorithm": "DSPINE",
            "_standalone_max_steps": 200,
            "lr_scheduler_type": "cosine",
            "lr_warmup_steps": override,
        },
        3,
        {"last_epoch": 3, "decay_steps": 100, "warmup_steps": 10, "min_lr_ratio": 0.1},
    )
    assert (
        trainer.model.warmup_steps
        == trainer.lr_scheduler.warmup_steps
        == (10 if override is None else override)
    )


def test_standalone_cosine_resume_handles_non_dict_state_and_rejects_bool_epoch(
    monkeypatch,
):
    cfg = {
        "_standalone_max_steps": 200,
        "lr_scheduler_type": "cosine",
        "lr_decay_steps": 100,
        "lr_warmup_steps": 5,
        "min_lr_ratio": 0.1,
        "num_cycles": 0.5,
    }
    trainer = _build_trainer(monkeypatch, cfg, 10, "not-a-dict")
    assert trainer.lr_scheduler.last_epoch == 10
    assert trainer.lr_scheduler.decay_steps == 100
    with pytest.raises(ValueError, match="lr_scheduler_last_epoch|last_epoch"):
        _build_trainer(
            monkeypatch,
            cfg,
            1,
            {"last_epoch": 1, "decay_steps": 100, "warmup_steps": 5, "min_lr_ratio": 0.1},
            trainer_state_extra={"lr_scheduler_last_epoch": True},
        )
