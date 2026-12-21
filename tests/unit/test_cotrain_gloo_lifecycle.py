# SPDX-License-Identifier: Apache-2.0
"""Two CPU training ranks and one native-model rollout receiver over Gloo."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from transformers import LlamaConfig, LlamaForCausalLM

from standalone_test_utils import collect_gloo_workers, gloo_process_group
from test_cotrain_drafter_initialization import configuration
from tools.validate_draft_attention_training import fixed_logits, weight_digest
from verl_speco.backends.factory import build_trainer_backend
from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
from verl_speco.trainer.base_trainer import DrafterBaseTrainer
from verl_speco.trainer.drafter_initialization import prepare_initial_drafter


def _features(actor, ids):
    with torch.no_grad():
        output = actor(ids, output_hidden_states=True, use_cache=False)
    return dict(
        input_ids=ids,
        hidden_states_list=[output.hidden_states[i + 1].detach() for i in (1, 6)],
        target_last_hidden_states=output.hidden_states[-1].detach(),
        loss_mask=torch.ones_like(ids, dtype=torch.float32),
        lm_head_weight=actor.lm_head.weight.detach(),
    )


def _update(model, optimizer, inputs, seed, bf16):
    torch.manual_seed(seed)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        loss = model(**inputs)[0]
    assert torch.isfinite(loss)
    loss.backward()
    for parameter in model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    optimizer.step()
    return float(loss.detach())


def _equal_across_trainers(module, group):
    digests = [None, None]
    dist.all_gather_object(digests, weight_digest(module.state_dict()), group=group)
    assert digests[0] == digests[1]


def _publish(donor, receiver, rank, version, actor, group):
    """CPU receiver stands in for the engine. Transport uses real collectives."""
    before = weight_digest(receiver.state_dict()) if rank == 2 else None
    for name, value in receiver.state_dict().items():
        tensor = (
            donor.state_dict()[name].detach().clone()
            if rank == 0
            else torch.empty_like(value)
        )
        dist.broadcast(tensor, src=0)
        if rank == 2:
            value.copy_(tensor)
        tensor.zero_()  # A consumed bucket must not retain the transfer buffer.
    probe = [None]
    if rank == 0:
        inputs = _features(actor, torch.arange(1, 13)[None])
        probe[0] = (inputs, fixed_logits(SimpleNamespace(draft_model=donor), inputs))
    dist.broadcast_object_list(probe, src=0)
    inputs, expected = probe[0]
    if rank == 2:
        actual = fixed_logits(SimpleNamespace(draft_model=receiver), inputs)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        if version:
            assert weight_digest(receiver.state_dict()) != before
    receipts = [None] * 3
    dist.all_gather_object(receipts, version)
    assert receipts == [version] * 3
    dist.barrier()


def _optimizer_trainer(model, optimizer, group, rank):
    harness = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        optimizer_steps_total=2,
        training_steps=2,
        lr_scheduler=None,
        fsdp_device_mesh=None,
        runtime_device=torch.device("cpu"),
        _standalone_retention_keep_last=0,
        _is_checkpoint_leader=lambda: rank == 0,
        _checkpoint_process_group=lambda: group,
        _use_replica_local_bubble_group=lambda: True,
        _get_sp_world_size=lambda: 2,
        _get_dp_world_size=lambda: 1,
        _atomic_torch_save=DrafterBaseTrainer._atomic_torch_save,
    )
    harness._sync_checkpoint_phase_error = lambda error, phase: (
        DrafterBaseTrainer._sync_checkpoint_phase_error(harness, error, phase)
    )
    return harness


def _worker(rank, port, results, raw_config, bf16):
    torch.set_num_threads(1)
    cfg = OmegaConf.create(raw_config)
    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=120, world_size=3):
        group = dist.new_group([0, 1], backend="gloo")
        # Capability probes require a device engine. Every tensor operation is real.
        with patch.object(
            DFlashTrainerBackend, "_check_draft_runtime", lambda *args: None
        ):
            path = [prepare_initial_drafter(cfg) if rank == 0 else None]
            dist.broadcast_object_list(path, src=0)
            cfg.actor_rollout_ref.rollout.drafter.model_path = path[0]
            actor_config = cfg.actor_rollout_ref
            backend = build_trainer_backend(
                actor_config, LlamaConfig.from_pretrained(actor_config.model.path)
            )
            receiver = backend.build_draft_model().eval()
            initial = weight_digest(receiver.state_dict())
            donors = [None] * 3
            dist.all_gather_object(donors, initial)
            assert len(set(donors)) == 1
            actor = LlamaForCausalLM.from_pretrained(actor_config.model.path)
            if rank < 2:
                teacher = torch.nn.parallel.DistributedDataParallel(
                    actor, process_group=group
                )
                actor_optimizer = torch.optim.AdamW(teacher.parameters(), lr=1e-3)
                training_model = backend.build_model()[0]
                model = torch.nn.parallel.DistributedDataParallel(
                    training_model, process_group=group
                )
                training = actor_config.rollout.drafter.training
                optimizer = backend.setup_optimizer(model, training)
                frozen = model.module.draft_model.embed_tokens.weight.detach().clone()
                losses = []
            donor = model.module.draft_model if rank < 2 else None
            _publish(donor, receiver, rank, 0, actor, group)
            for version in (1, 2):
                if rank < 2:
                    ids = (torch.arange(12)[None] + 1 + rank * 7 + version) % 63
                    actor_optimizer.zero_grad(set_to_none=True)
                    teacher(ids, labels=ids, use_cache=False).loss.backward()
                    actor_optimizer.step()
                    _equal_across_trainers(actor, group)
                    inputs = _features(actor, ids)
                    if version == 1:
                        reference = deepcopy(model.module)
                        reference_optimizer = backend.setup_optimizer(
                            reference, training
                        )
                        batches = [None, None]
                        dist.all_gather_object(batches, inputs, group=group)
                        reference_optimizer.zero_grad(set_to_none=True)
                        for source_rank, batch in enumerate(batches):
                            torch.manual_seed(501 + source_rank)
                            with torch.autocast(
                                "cpu", dtype=torch.bfloat16, enabled=bf16
                            ):
                                (reference(**batch)[0] / 2).backward()
                        reference_optimizer.step()
                    losses.append(
                        _update(model, optimizer, inputs, 500 + rank + version, bf16)
                    )
                    _equal_across_trainers(model.module, group)
                    if version == 1:
                        torch.testing.assert_close(
                            model.module.state_dict(),
                            reference.state_dict(),
                            atol=1e-6,
                            rtol=1e-5,
                        )
                    torch.testing.assert_close(
                        frozen, donor.embed_tokens.weight, atol=0, rtol=0
                    )
                _publish(donor, receiver, rank, version, actor, group)

            checkpoint = str(Path(path[0]).parent.parent / "draft_step_2")
            if rank < 2:
                if rank == 0:
                    donor.save_pretrained(checkpoint)
                dist.barrier(group=group)
                harness = _optimizer_trainer(model, optimizer, group, rank)
                manifest = DrafterBaseTrainer._save_optimizer_checkpoint(
                    harness, checkpoint
                )
                if rank == 0:
                    DrafterBaseTrainer._atomic_json_dump(
                        {"step": 2, "complete": True, "optimizer": manifest},
                        str(Path(checkpoint) / "metadata.json"),
                    )
                dist.barrier(group=group)
                training[f"{backend.model_type}_draft_attn"] = "invalid"
                actor_config.rollout.drafter.model_path = checkpoint
                restored = torch.nn.parallel.DistributedDataParallel(
                    backend.build_model()[0], process_group=group
                )
                restored_optimizer = backend.setup_optimizer(restored, training)
                restored_harness = _optimizer_trainer(
                    restored, restored_optimizer, group, rank
                )
                DrafterBaseTrainer._load_optimizer_checkpoint(
                    restored_harness, checkpoint, {"optimizer": manifest}
                )
                torch.testing.assert_close(
                    optimizer.state_dict(),
                    restored_optimizer.state_dict(),
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    model.module.state_dict(),
                    restored.module.state_dict(),
                    atol=0,
                    rtol=0,
                )
                for current, opt in (
                    (model, optimizer),
                    (restored, restored_optimizer),
                ):
                    _update(current, opt, inputs, 900 + rank, bf16)
                torch.testing.assert_close(
                    model.module.state_dict(),
                    restored.module.state_dict(),
                    atol=0,
                    rtol=0,
                )
                torch.testing.assert_close(
                    optimizer.state_dict(),
                    restored_optimizer.state_dict(),
                    atol=0,
                    rtol=0,
                )
                donor = restored.module.draft_model
            _publish(donor, receiver, rank, 3, actor, group)
            # Only the coordinator created an initialization directory.
            assert len(list(Path(path[0]).parent.iterdir())) == 1
            results.put(
                (
                    rank,
                    {
                        "initial_sha256": initial,
                        "revision": 3,
                        "losses": losses if rank < 2 else [],
                    },
                )
            )
        if rank < 2:
            dist.destroy_process_group(group)


@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH"])
@pytest.mark.parametrize("bf16", [False, True])
def test_cotrain_three_process_gloo_lifecycle(tmp_path, algorithm, bf16):
    torch.manual_seed(91)
    cfg = configuration(tmp_path, algorithm)
    teacher = LlamaForCausalLM(
        LlamaConfig.from_pretrained(cfg.actor_rollout_ref.model.path)
    )
    teacher.save_pretrained(cfg.actor_rollout_ref.model.path)
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.update(
        {
            "lr": 1e-3,
            "optimizer": "adamw",
            "lr_scheduler_type": "constant",
            f"{algorithm.lower()}_block_size": 2,
            f"{algorithm.lower()}_num_anchors": 2,
            "dspark_markov_rank": 4,
            "dspark_distribution_loss_impl": "eager",
        }
    )
    rows = collect_gloo_workers(
        _worker,
        lambda r, p, q: (r, p, q, OmegaConf.to_container(cfg, resolve=True), bf16),
        count=3,
        timeout=180,
        join_timeout=20,
    )
    assert len({row[1]["initial_sha256"] for row in rows}) == 1
    assert all(row[1]["revision"] == 3 for row in rows)
    (tmp_path / "gloo_result.json").write_text(
        json.dumps(
            {
                "algorithm": algorithm,
                "dtype": "bf16_autocast" if bf16 else "fp32",
                "world_size": 3,
                "training_ranks": 2,
                "rollout_ranks": 1,
                "rows": rows,
                "engine": "native_cpu_model",
                "device_engine_verified": False,
            },
            indent=2,
        )
    )
