# SPDX-License-Identifier: Apache-2.0
"""Compare formal optimizer save/resume for all three draft architectures."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from standalone_test_utils import collect_gloo_workers, gloo_process_group
from test_mamba_packed_memory import packed_data, training_model
from verl_speco.backends.optimizers import build_drafter_optimizer
from verl_speco.trainer.base_trainer import DrafterBaseTrainer


def _checkpoint_worker(rank, port, results, directory, retention, kind):
    torch.set_num_threads(1)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=90):
        torch.manual_seed(524)
        model = torch.nn.parallel.DistributedDataParallel(
            training_model(kind, loss_chunk_size=3), broadcast_buffers=False
        )
        optimizer_config = OmegaConf.create({"optimizer": "adamw", "lr": 1e-3})
        optimizer = build_drafter_optimizer(model, optimizer_config)
        for step in range(2):
            torch.manual_seed(81 + rank + step)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model(**packed_data())[0]
            loss.backward()
            optimizer.step()

        trainer = SimpleNamespace(
            model=model,
            optimizer=optimizer,
            optimizer_steps_total=2,
            training_steps=2,
            lr_scheduler=None,
            fsdp_device_mesh=None,
            runtime_device=torch.device("cpu"),
            _standalone_retention_keep_last=retention,
            _is_checkpoint_leader=lambda: rank == 0,
            _checkpoint_process_group=lambda: dist.group.WORLD,
            _use_replica_local_bubble_group=lambda: False,
            _get_sp_world_size=lambda: 2,
            _get_dp_world_size=lambda: 1,
            _atomic_torch_save=DrafterBaseTrainer._atomic_torch_save,
        )
        trainer._sync_checkpoint_phase_error = (
            lambda error, phase: DrafterBaseTrainer._sync_checkpoint_phase_error(
                trainer, error, phase
            )
        )
        expected = deepcopy(optimizer.state_dict())
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer_params = [p for g in optimizer.param_groups for p in g["params"]]
        assert len(optimizer_params) == len({id(p) for p in optimizer_params})
        assert {id(p) for p in optimizer_params} == {id(p) for p in trainable}
        assert len(optimizer.state) == len(trainable)
        assert sum(s["exp_avg"].numel() for s in optimizer.state.values()) == sum(
            p.numel() for p in trainable
        )
        assert sum(s["exp_avg_sq"].numel() for s in optimizer.state.values()) == sum(
            p.numel() for p in trainable
        )
        manifest = DrafterBaseTrainer._save_optimizer_checkpoint(trainer, directory)
        assert manifest["path"] == "optimizer"
        assert not (Path(directory) / "optimizer.incomplete").exists()
        # Optimizer metadata is normally published by the full-weight writer.
        if rank == 0:
            DrafterBaseTrainer._atomic_json_dump(
                {"step": 2, "complete": True, "optimizer": manifest},
                str(Path(directory) / "metadata.json"),
            )
        dist.barrier()
        for state in optimizer.state.values():
            for value in state.values():
                if torch.is_tensor(value):
                    value.zero_()
        restored = DrafterBaseTrainer._load_optimizer_checkpoint(
            trainer, directory, {"optimizer": manifest}
        )
        assert restored["optimizer_steps_total"] == 2
        torch.testing.assert_close(optimizer.state_dict(), expected, atol=0, rtol=0)

        # A resumed optimizer must also produce the same next update.
        reference = deepcopy(model.module)
        reference_optimizer = build_drafter_optimizer(reference, optimizer_config)
        reference_optimizer.load_state_dict(deepcopy(expected))
        losses = []
        for current, opt in ((model, optimizer), (reference, reference_optimizer)):
            torch.manual_seed(176)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = current(**packed_data())[0]
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        torch.testing.assert_close(losses[0], losses[1], atol=0, rtol=0)
        torch.testing.assert_close(
            model.module.state_dict(), reference.state_dict(), atol=0, rtol=0
        )
        torch.testing.assert_close(
            optimizer.state_dict(), reference_optimizer.state_dict(), atol=0, rtol=0
        )
        results.put((rank, 2))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("retention", [0, 2])
@pytest.mark.parametrize("kind", ["gqa", "mla", "mamba2_block"])
def test_packed_draft_adam_checkpoint_roundtrip(tmp_path, retention, kind):
    assert collect_gloo_workers(
        _checkpoint_worker,
        lambda r, p, q: (r, p, q, str(tmp_path / "draft_step_2"), retention, kind),
        timeout=160,
    ) == [(0, 2), (1, 2)]
