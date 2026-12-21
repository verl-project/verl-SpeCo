# SPDX-License-Identifier: Apache-2.0
"""Inherited AdamW groups must survive schedules and pretrained reloads."""

from copy import deepcopy

import pytest
import torch

from test_target_initialization import build, make_config
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.backends.lr_scheduler import build_drafter_lr_scheduler
from verl_speco.backends.optimizers import (
    build_drafter_optimizer,
    drafter_learning_rate_metrics,
)


@pytest.fixture(autouse=True)
def cpu_probe(monkeypatch):
    monkeypatch.setattr(
        DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
    )


@pytest.mark.parametrize("algorithm", ["DFLASH", "DSPARK"])
@pytest.mark.parametrize("scale", [0.1, 0.5, 2.0, 1.0])
def test_groups_and_reload(tmp_path, algorithm, scale):
    cfg, _ = make_config(tmp_path, algorithm)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init.lr_scale = scale
    backend, model = build(cfg)
    optimizer = backend.setup_optimizer(model, training)
    assert len(optimizer.param_groups) == (1 if scale == 1 else 2)
    copied = {
        row["destination"] for row in model.config.target_init_manifest["tensors"]
    }
    expected = {
        id(p) for n, p in model.named_parameters() if n in copied and p.requires_grad
    }
    all_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(all_ids) == len(set(all_ids))
    assert set(all_ids) == {id(p) for p in model.parameters() if p.requires_grad}
    if scale != 1:
        assert {id(p) for p in optimizer.param_groups[1]["params"]} == expected
        assert optimizer.param_groups[1]["lr"] == pytest.approx(training.lr * scale)
        metrics = drafter_learning_rate_metrics(optimizer)
        assert metrics["drafter/lr_inherited"] == pytest.approx(
            metrics["drafter/lr_default"] * scale
        )
    output = tmp_path / "draft"
    model.save_pretrained(output)
    cfg.actor_rollout_ref.rollout.drafter.model_path = str(output)
    # Resume from saved ownership and ratio even with initialization disabled.
    training.target_init.enabled = False
    training.target_init.lr_scale = 1.0
    backend, reloaded = build(cfg)
    resumed_optimizer = backend.setup_optimizer(reloaded, training)
    assert [g["lr"] for g in resumed_optimizer.param_groups] == [
        g["lr"] for g in optimizer.param_groups
    ]


@pytest.mark.parametrize("kind", ["constant", "linear", "cosine", "global_cosine"])
def test_schedule_and_state_restore(tmp_path, kind):
    cfg, _ = make_config(tmp_path)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init.lr_scale = 0.1
    training.lr_scheduler_type = kind
    training.lr_warmup_steps = 2
    training.lr_decay_steps = 8
    training.step = 8
    training.min_lr_ratio = 0.1
    _, model = build(cfg)
    optimizer = build_drafter_optimizer(model, training)
    scheduler = build_drafter_lr_scheduler(optimizer, training)
    for _ in range(5):
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        scheduler.step()
        assert optimizer.param_groups[1]["lr"] == pytest.approx(
            optimizer.param_groups[0]["lr"] * 0.1
        )
    clone = deepcopy(model)
    resumed = build_drafter_optimizer(clone, training)
    restored_scheduler = build_drafter_lr_scheduler(resumed, training)
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))
    restored_scheduler.load_state_dict(deepcopy(scheduler.state_dict()))
    for parameter in clone.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    scheduler.step()
    resumed.step()
    restored_scheduler.step()
    for actual, expected in zip(clone.parameters(), model.parameters(), strict=True):
        assert torch.equal(actual, expected)
    assert scheduler.get_last_lr() == restored_scheduler.get_last_lr()


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf")])
def test_invalid_scale(tmp_path, scale):
    cfg, _ = make_config(tmp_path)
    cfg.actor_rollout_ref.rollout.drafter.training.target_init.lr_scale = scale
    with pytest.raises(ValueError, match="lr_scale"):
        build(cfg)


def test_unknown_ownership_and_unsupported_optimizer(tmp_path):
    cfg, _ = make_config(tmp_path)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init.enabled = False
    _, model = build(cfg)
    training.target_init.lr_scale = 0.1
    with pytest.raises(ValueError, match="manifest"):
        build_drafter_optimizer(model, training)
    training.target_init.enabled = True
    _, model = build(cfg)
    training.optimizer = "muon"
    with pytest.raises(ValueError, match="adamw"):
        build_drafter_optimizer(model, training)


@pytest.mark.parametrize("algorithm", ["DFLASH", "DSPARK"])
def test_training_wrapper_shared_config(tmp_path, algorithm):
    cfg, _ = make_config(tmp_path, algorithm)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init.lr_scale = 0.1
    backend, _ = build(cfg)
    model = backend.build_model()[0]
    optimizer = backend.setup_optimizer(model, training)
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[1]["lr"] == pytest.approx(training.lr * 0.1)


def test_production_dcp_group_restore(tmp_path):
    import json
    import socket

    import torch.distributed as dist

    from standalone_test_utils import gloo_process_group
    from test_cotrain_gloo_lifecycle import _optimizer_trainer
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    cfg, _ = make_config(tmp_path)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.target_init.lr_scale = 0.1
    backend, _ = build(cfg)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with gloo_process_group(0, f"tcp://127.0.0.1:{port}", timeout=60, world_size=1):
        model = torch.nn.parallel.DistributedDataParallel(backend.build_model()[0])
        optimizer = backend.setup_optimizer(model, training)
        scheduler = backend.setup_scheduler(optimizer, training)
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        optimizer.step()
        scheduler.step()
        harness = _optimizer_trainer(model, optimizer, dist.group.WORLD, 0)
        harness._get_sp_world_size = lambda: 1
        harness.lr_scheduler = scheduler
        path = tmp_path / "dcp"
        manifest = DrafterBaseTrainer._save_optimizer_checkpoint(harness, str(path))
        (path / "metadata.json").write_text(
            json.dumps({"step": 2, "complete": True, "optimizer": manifest})
        )
        restored_model = torch.nn.parallel.DistributedDataParallel(
            deepcopy(model.module)
        )
        restored_optimizer = backend.setup_optimizer(restored_model, training)
        restored_harness = _optimizer_trainer(
            restored_model, restored_optimizer, dist.group.WORLD, 0
        )
        restored_harness._get_sp_world_size = lambda: 1
        state = DrafterBaseTrainer._load_optimizer_checkpoint(
            restored_harness, str(path), {"optimizer": manifest}
        )
        restored_scheduler = backend.setup_scheduler(restored_optimizer, training)
        restored_scheduler.load_state_dict(state["lr_scheduler"])
        for group, lr in zip(
            restored_optimizer.param_groups,
            restored_scheduler.get_last_lr(),
            strict=True,
        ):
            group["lr"] = lr
        assert (
            optimizer.state_dict()["param_groups"]
            == restored_optimizer.state_dict()["param_groups"]
        )
        torch.testing.assert_close(
            optimizer.state_dict()["state"],
            restored_optimizer.state_dict()["state"],
            atol=0,
            rtol=0,
        )
        for p in restored_model.parameters():
            if p.requires_grad:
                p.grad = torch.ones_like(p)
        optimizer.step()
        restored_optimizer.step()
        scheduler.step()
        restored_scheduler.step()
        torch.testing.assert_close(
            model.state_dict(), restored_model.state_dict(), atol=0, rtol=0
        )
        assert scheduler.get_last_lr() == restored_scheduler.get_last_lr()
