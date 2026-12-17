# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the real history optimizer loop with a small deterministic loss."""

import __future__
import ast
import asyncio
import enum
import logging
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402

from verl_speco.trainer.data_buffer import DataBuffer, dspark_history_window  # noqa: E402


@pytest.mark.parametrize("make_config", [dict, SimpleNamespace])
@pytest.mark.parametrize(
    ("legacy_strategy", "scheduler_strategy", "expected"),
    [
        ("sync", None, 4),
        ("standalone_async", None, 0),
        ("sync", "standalone_async", 0),
        ("sync", "rollout_idle_worker", 0),
        ("standalone_async", "sync", 4),
    ],
)
def test_history_window_accepts_mapping_and_attribute_configs(
    make_config, legacy_strategy, scheduler_strategy, expected
):
    scheduler = (
        make_config(execution=make_config(strategy=scheduler_strategy))
        if scheduler_strategy is not None
        else None
    )
    drafter = make_config(
        speculative_algorithm="DSPARK",
        training=make_config(
            use_data_buffer=True,
            collect_hidden_states_from_old_logprob=True,
            sample_last_n_steps=4,
            execution_strategy=legacy_strategy,
            scheduler=scheduler,
        ),
    )

    assert dspark_history_window(drafter) == expected


def test_history_window_is_exclusive_with_vllm_rollout_capture():
    training = {
        "use_data_buffer": True,
        "collect_hidden_states_from_old_logprob": True,
        "collect_hidden_states_from_vllm": True,
        "sample_last_n_steps": 4,
        "execution_strategy": "sync",
    }
    drafter = {"speculative_algorithm": "DSPARK", "training": training}

    assert dspark_history_window(drafter) == 0
    training["collect_hidden_states_from_vllm"] = False
    assert dspark_history_window(drafter) == 4


def test_history_window_accepts_sync_enum_without_treating_none_as_sync():
    class Strategy(enum.Enum):
        SYNC = "sync"
        ASYNC = "standalone_async"

    def make(strategy):
        return SimpleNamespace(
            speculative_algorithm="DSPARK",
            training=SimpleNamespace(
                use_data_buffer=True,
                collect_hidden_states_from_old_logprob=True,
                sample_last_n_steps=3,
                scheduler=SimpleNamespace(
                    execution=SimpleNamespace(strategy=strategy)
                ),
            ),
        )

    assert dspark_history_window(make(Strategy.SYNC)) == 3
    assert dspark_history_window(make(Strategy.ASYNC)) == 0
    assert dspark_history_window(make(None)) == 0


def trainer_class(device_name):
    path = Path(__file__).resolve().parents[2] / "verl_speco/trainer/base_trainer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    trainer = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DrafterBaseTrainer"
    )
    names = {
        "_apply_pending_target_lm_head_weight",
        "_copy_full_target_lm_head",
        "_park_target_lm_head",
        "_restore_parked_target_lm_head",
        "_dspark_history_collective",
        "_filter_dspark_history_samples",
        "_filter_opd_training_data",
        "_filter_training_data_by_step",
        "get_training_data_status",
        "get_training_data_stats",
        "_prune_dspark_history_heads",
        "_require_dspark_history_ready",
        "_summarize_step_metrics",
        "_train_dspark_history_step",
        "_training_step_on_batch",
        "training_step",
    }
    trainer.body = [node for node in trainer.body if getattr(node, "name", "") in names]
    tree.body = [
        node for node in tree.body
        if getattr(node, "name", "") in {"DrafterBaseTrainer", "DSparkHistoryVersionError"}
    ]
    namespace = dict(
        Any=object,
        Optional=object,
        device_name=device_name,
        dist=dist,
        logger=logging.getLogger(__name__),
        random=random,
        time=time,
        torch=torch,
    )
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace["DrafterBaseTrainer"]



@pytest.mark.parametrize("versions", [(), (1,)])
@pytest.mark.parametrize("draft_opd", [False, True])
def test_history_status_only_counts_samples_with_their_head(versions, draft_opd):
    trainer = trainer_class("cpu")()
    trainer.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    trainer.backend = SimpleNamespace(model_type="dspark")
    trainer.current_rl_step = 2
    trainer.dspark_history_window = 2
    trainer.use_data_buffer = True
    trainer.data_buffer = DataBuffer()
    trainer.collected_data = []
    trainer.buffer_version = 1
    trainer.batch_size = 1
    trainer._sync_sgl_uses_single_head = lambda: False
    trainer._target_lm_head_snapshots = dict.fromkeys(versions)
    for step in (1, 2):
        trainer.data_buffer.update_rl_step(step)
        trainer.data_buffer.add_batch({"target_version": step, "loss_tokens": step})

    if draft_opd:
        # These legacy samples lack the verify trace required by Draft-OPD.
        trainer.opd_drafter_revision = 0
    expected = () if draft_opd else versions
    status = trainer.get_training_data_status(sample_last_n_steps=2)

    assert status["buffer_samples"] == 2
    assert status["trainable_samples"] == status["trainable_batches"] == len(expected)
    assert status["trainable_valid_tokens"] == sum(expected)
    assert status["newest_sample_step"] == (1 if expected else None)
    if draft_opd:
        trainer._dspark_history_samples_without_head = 0
        trainer._dspark_history_selected_samples = 0
        trainer.training_steps = 0
        assert not asyncio.run(trainer._train_dspark_history_step(2, None, None))
        assert trainer._dspark_history_selected_samples == 0
        assert trainer._opd_replay_filter_counts.get("replay_skipped_legacy", 0) == len(versions)


def test_parked_head_retains_its_exact_snapshot_through_pruning(monkeypatch):
    trainer = trainer_class("cpu")()
    trainer.runtime_device = torch.device("cpu")
    trainer.dspark_history_window = 1
    trainer.backend = SimpleNamespace()
    head = torch.nn.Linear(2, 2, bias=False).requires_grad_(False)
    trainer._target_lm_head_module = lambda: head
    trainer._applied_target_lm_head_weight_step = 1
    source = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    snapshot = {"weight": source, "row_indices": torch.tensor([0, 1])}
    trainer._target_lm_head_snapshots = {1: snapshot}

    assert not trainer._park_target_lm_head()
    assert not head.weight.is_meta
    snapshot["row_indices"] = None
    trainer.data_buffer = DataBuffer()
    trainer._target_lm_head_weight_step = 1
    trainer._prune_dspark_history_heads()
    assert trainer._target_lm_head_snapshots[1] is snapshot
    assert trainer._park_target_lm_head()
    assert head.weight.is_meta
    assert trainer._parked_target_lm_head_source is source
    trainer._target_lm_head_snapshots.clear()

    def fail_copy(*args):
        raise RuntimeError("copy failed")

    with monkeypatch.context() as ctx:
        ctx.setattr(trainer, "_copy_full_target_lm_head", fail_copy)
        with pytest.raises(RuntimeError, match="copy failed"):
            trainer._restore_parked_target_lm_head("cpu")
    assert head.weight.is_meta
    assert trainer._parked_target_lm_head_source is source

    trainer._restore_parked_target_lm_head("cpu")
    assert head.weight.dtype == torch.float32
    assert not head.weight.requires_grad
    torch.testing.assert_close(head.weight, source.float())
    assert trainer._parked_target_lm_head_source is None


def exercise_history(device, mesh=None, *, use_ddp=False):
    trainer = trainer_class(device.type)()
    distributed = mesh is not None or use_ddp
    rank = dist.get_rank() if distributed else 0
    trainer.rank = rank
    model = torch.nn.Linear(2, 2, bias=False, device=device)
    with torch.no_grad():
        model.weight.fill_(0.5)
    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(model)
    elif distributed:
        from torch.distributed.fsdp import fully_shard

        fully_shard(model, mesh=mesh)
    trainer.model = model
    trainer.optimizer = torch.optim.SGD(model.parameters(), lr=0.05, foreach=False)
    trainer.lr_scheduler = torch.optim.lr_scheduler.StepLR(trainer.optimizer, 10)
    trainer.runtime_device = device
    trainer._full_training_world_size = lambda: dist.get_world_size() if distributed else 1
    trainer._full_training_group = lambda: dist.group.WORLD
    trainer._ulysses_group_context = nullcontext
    trainer._is_checkpoint_leader = lambda: True
    trainer._is_ep_active = lambda: False
    trainer._clip_training_grad_norm = lambda: torch.tensor(1.0, device=device)
    trainer.record_training_timing = lambda *_: None
    trainer.batch_size = 20
    trainer.dspark_history_window = 4
    trainer._dspark_history_micro_batches = 0
    trainer._dspark_history_selected_samples = 0
    trainer._dspark_history_prepared_samples = 0
    trainer._dspark_history_samples_without_head = 0
    trainer._training_metric_sums = {}
    trainer._block_drafter_metric_prefix = lambda: "dspark"
    trainer.training_steps = 0
    trainer.optimizer_steps_total = 0
    trainer.data_buffer = DataBuffer(max_size=20)
    trainer._target_lm_head_snapshots = {}
    trainer._target_lm_head_weight_step = None

    def stage_head(version):
        trainer._target_lm_head_weight_step = version

    def apply_head():
        trainer._applied_target_lm_head_weight_step = trainer._target_lm_head_weight_step

    def prepare_batch(selected_items):
        assert all(
            item["target_version"] == trainer._applied_target_lm_head_weight_step
            for item in selected_items
        )
        if trainer.fail_version == trainer._applied_target_lm_head_weight_step:
            raise ValueError("injected preprocessing failure")
        return {"_speco_sample_ids": tuple(item["uid"] for item in selected_items), "hidden_states": torch.zeros(1, device=device)}

    def compute_loss(model, batch, _):
        version = trainer._applied_target_lm_head_weight_step
        value = model(torch.tensor([[1.0, 0.0]], device=device)).float().mean()
        weight = torch.tensor(version / 2, device=device)
        loss_sum = (value - version / 8).square() * weight
        return {
            "total_local_vloss": torch.zeros_like(loss_sum),
            "total_local_ploss": loss_sum,
            "local_num_tokens": weight,
            "v_weight": 0.0,
            "p_weight": 1.0,
            "active_sample_indices": (
                torch.tensor([4], device=device)
                if version == trainer.invalid_coverage_version
                else torch.arange(4, device=device)
            ),
            "diagnostics": {
                "eval_token_count": torch.tensor(4, device=device),
                "correct_count": torch.tensor(version - 1, device=device),
            },
        }

    def reduce_metrics(*values):
        metrics = torch.stack([value.detach() for value in values])
        world_size = dist.get_world_size() if distributed else 1
        if distributed:
            dist.all_reduce(metrics)
        return (*metrics.unbind(), world_size)

    trainer.select_target_lm_head_version = stage_head
    trainer._apply_pending_target_lm_head_weight = apply_head
    trainer._prepare_training_batch = prepare_batch
    trainer._reduce_loss_metrics = reduce_metrics
    trainer._sample_training_items = lambda items, size, _: items[:size]
    trainer.backend = SimpleNamespace(model_type="dspark", compute_loss=compute_loss)
    trainer.fail_version = None
    trainer.invalid_coverage_version = None
    metric_counts = []
    optimizer_accuracy = []
    summarize = trainer._summarize_step_metrics

    def record_metrics(result):
        diagnostics = result["diagnostics"]
        metric_counts.append(diagnostics["eval_token_count"].item())
        for key in ("eval_token_count", "correct_count"):
            metric_key = f"dspark/{key}"
            trainer._training_metric_sums[metric_key] = (
                trainer._training_metric_sums.get(metric_key, 0)
                + diagnostics[key].item()
            )
        return {}

    def summarize_metrics(keys, values):
        summary = summarize(keys, values)
        optimizer_accuracy.append(summary["accuracy"])
        return summary

    trainer._record_dflash_training_metrics = record_metrics
    trainer._summarize_step_metrics = summarize_metrics

    versions = list(range(1, 6))
    local_versions = versions[:-1] if rank % 2 else versions
    for version in local_versions:
        trainer.data_buffer.update_rl_step(version)
        trainer._target_lm_head_snapshots[version] = object()
        for index in range(4):
            trainer.data_buffer.add_batch(
                {"target_version": version, "uid": f"{version}-{index}"}
            )

    expected = 0.5
    all_versions = versions if not distributed else [
        version
        for worker in range(dist.get_world_size())
        for version in (versions[:-1] if worker % 2 else versions)
    ]
    for _ in range(5):
        assert asyncio.run(trainer.training_step(5))
        mean_target = sum(v * v / 8 for v in all_versions) / sum(all_versions)
        expected -= 0.05 * (expected - mean_target)
    assert trainer.optimizer_steps_total == trainer.lr_scheduler.last_epoch == 5
    assert trainer._dspark_history_micro_batches == 5 * len(local_versions)
    assert trainer._training_sample_draws == 5 * 4 * len(local_versions)
    assert len(trainer._training_unique_sample_ids) == 4 * len(local_versions)
    actual_weight = model.module.weight if use_ddp else model.weight
    if mesh is not None:
        actual_weight = actual_weight.full_tensor()
    torch.testing.assert_close(actual_weight[:, 0].mean().item(), expected, rtol=0, atol=0.003)

    assert metric_counts.count(4) == 5 * len(local_versions)
    assert metric_counts.count(0) == 5 * (len(versions) - len(local_versions))
    expected_accuracy = sum(v - 1 for v in local_versions) / (4 * len(local_versions))
    assert optimizer_accuracy == [expected_accuracy] * 5

    sample = trainer._sample_training_items
    if rank == 0:
        trainer._sample_training_items = lambda *_: []
    assert not asyncio.run(trainer.training_step(5))
    assert trainer.optimizer_steps_total == trainer.lr_scheduler.last_epoch == 5
    trainer._sample_training_items = sample

    if rank == 0:
        trainer.invalid_coverage_version = 2
    assert not asyncio.run(trainer.training_step(5))
    assert trainer.optimizer_steps_total == trainer.lr_scheduler.last_epoch == 5
    if rank == 0:
        assert trainer.last_training_error["type"] == "IndexError"
    assert all(parameter.grad is None for parameter in model.parameters())
    trainer.invalid_coverage_version = None

    if rank == 0:
        trainer.fail_version = 2
    assert not asyncio.run(trainer.training_step(5))
    assert trainer.optimizer_steps_total == trainer.lr_scheduler.last_epoch == 5
    assert all(parameter.grad is None for parameter in model.parameters())
    trainer.fail_version = None

    if rank == 0:
        trainer._target_lm_head_snapshots.pop(2)
    assert asyncio.run(trainer.training_step(5))
    assert trainer.optimizer_steps_total == trainer.lr_scheduler.last_epoch == 6
    assert trainer._dspark_history_samples_without_head == (4 if rank == 0 else 0)
    assert trainer._training_sample_draws == 6 * 4 * len(local_versions) - (
        4 if rank == 0 else 0
    )

    if rank == 0:
        trainer._target_lm_head_snapshots.clear()
    assert not asyncio.run(trainer.training_step(5))
    assert trainer.optimizer_steps_total == trainer.lr_scheduler.last_epoch == 6
    assert trainer.last_training_error is None

    assert trainer.data_buffer.discard_before_step(2) == 4
    trainer._prune_dspark_history_heads()
    assert 1 not in trainer._target_lm_head_snapshots
    print(f"PASS rank={rank} steps=6 versions={local_versions} samples={trainer._training_sample_draws}")


def test_history_objective_and_atomic_commit():
    exercise_history(torch.device("cpu"))


def _history_gloo_worker(rank, port, output):
    from standalone_test_utils import gloo_process_group

    with gloo_process_group(rank, f"tcp://127.0.0.1:{port}", timeout=30):
        exercise_history(torch.device("cpu"), use_ddp=True)
        output.put((rank, "ok"))


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_one_rank_invalid_coverage_stops_both_history_workers():
    from standalone_test_utils import collect_gloo_workers

    assert sorted(
        collect_gloo_workers(
            _history_gloo_worker, lambda rank, port, output: (rank, port, output),
            count=2, timeout=60, join_timeout=10,
        )
    ) == [(0, "ok"), (1, "ok")]


if __name__ == "__main__":
    import torch_npu  # noqa: F401
    from torch.distributed.device_mesh import init_device_mesh

    device_index = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{device_index}")
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        world_size = dist.get_world_size()
        mesh = init_device_mesh("npu", (world_size // 2, 2), mesh_dim_names=("dp", "shard"))
        exercise_history(device, mesh)
    finally:
        dist.destroy_process_group()



def test_reusing_applied_head_restores_parked_weights_without_pending_copy():
    trainer = trainer_class("cpu")()
    trainer.runtime_device = torch.device("cpu")
    trainer._pending_target_lm_head_weight = None
    trainer._parked_target_lm_head_source = torch.tensor(
        [[1, 2], [3, 4]], dtype=torch.bfloat16
    )
    trainer._applied_target_lm_head_weight_step = 7
    head = torch.nn.Linear(2, 2, bias=False, device="meta").requires_grad_(False)
    trainer._target_lm_head_module = lambda: head

    assert not trainer._apply_pending_target_lm_head_weight()
    torch.testing.assert_close(head.weight, torch.tensor([[1., 2.], [3., 4.]]))
    assert trainer._parked_target_lm_head_source is None
    assert trainer._applied_target_lm_head_weight_step == 7


@pytest.mark.parametrize("versions", [(), (1,)])
def test_history_stats_only_counts_samples_with_their_head(versions):
    trainer = trainer_class("cpu")()
    trainer.config = SimpleNamespace(
        rollout=SimpleNamespace(drafter=SimpleNamespace(training={}))
    )
    trainer.current_rl_step = 2
    trainer.dspark_history_window = 2
    trainer.use_data_buffer = True
    trainer.data_buffer = DataBuffer()
    trainer.collected_data = []
    trainer.batch_size = 1
    trainer._target_lm_head_snapshots = dict.fromkeys(versions)
    for step in (1, 2):
        trainer.data_buffer.update_rl_step(step)
        trainer.data_buffer.add_batch({"target_version": step, "loss_tokens": step})

    stats = trainer.get_training_data_stats()

    assert stats["buffer_total"] == 2
    assert stats["eligible_samples"] == len(versions)
    assert stats["eligible_step_counts"] == ({1: 1} if 1 in versions else {})


def test_prune_drops_applied_sparse_snapshot_that_cannot_park():
    trainer = trainer_class("cpu")()
    trainer.dspark_history_window = 1
    trainer.backend = SimpleNamespace()
    trainer.data_buffer = DataBuffer()
    trainer._applied_target_lm_head_weight_step = 1
    trainer._target_lm_head_snapshots = {
        1: {
            "weight": torch.zeros(2, 2, dtype=torch.bfloat16),
            "row_indices": torch.tensor([0]),
        },
    }
    trainer._target_lm_head_weight_step = 1
    trainer._pending_target_lm_head_weight = object()
    trainer._pending_target_lm_head_row_indices = None
    trainer._pending_target_lm_head_source_vocab_size = None
    trainer._pending_target_lm_head_chunked_apply = False

    trainer._prune_dspark_history_heads()

    assert 1 not in trainer._target_lm_head_snapshots
    assert trainer._pending_target_lm_head_weight is None
