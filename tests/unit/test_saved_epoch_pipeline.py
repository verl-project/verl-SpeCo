# ruff: noqa: F811
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import asyncio
import json

import pytest
from omegaconf import OmegaConf
from test_saved_hidden_training import collect, dataset, pipeline  # noqa: F401

from verl_speco.standalone_ray_runtime import (
    _accept_reference_entries,
    _release_reference_entries,
)
from verl_speco.trainer.scheduler.epoch_pipeline import (
    EpochReferencePipeline,
    configure_epoch_pipeline,
)


def configure(dataset, tmp_path, replicas=2, budget=8, cp_size=1):
    _, producer, _ = pipeline(dataset)
    draft = tmp_path / "drafter"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 2}))
    consumer = OmegaConf.create(
        {
            "speco": {
                "draft_training": {
                    "data_source": "saved_hidden",
                    "nproc_per_node": replicas,
                    "nnodes": 1,
                }
            },
            "actor_rollout_ref": {
                "model": {"path": str(dataset[1])},
                "rollout": {
                    "drafter": {
                        "model_path": str(draft),
                        "training": {
                            "num_epochs": 3,
                            "max_packed_tokens": budget,
                            "context_parallel_size": cp_size,
                            "seed": 42,
                            "feature_store": {"type": "ray_reference"},
                            "packing": {"enable": True},
                        },
                    }
                },
            },
        }
    )
    return producer, consumer, configure_epoch_pipeline(producer, consumer, [])


@pytest.mark.parametrize("in_order", [True, False])
def test_cp_dispatch_order(dataset, tmp_path, in_order):
    from verl_speco.trainer.standalone_data import ReadyEntry

    _, _, schedule = configure(dataset, tmp_path, replicas=2, cp_size=2)
    schedule = EpochReferencePipeline({**schedule.recipe, "in_order": in_order})
    first, second = [
        [ReadyEntry(str(i), {"sequence_no": i}) for i in schedule.local_batches[key]]
        for key in schedule.local_order[:2]
    ]
    schedule.note_ready(second)
    assert schedule.select_ready(0, second) == ([] if in_order else second)
    schedule.note_ready(first)
    assert schedule.select_ready(0, second + first) == (first if in_order else second)


def test_cp_epoch_groups_and_resume_identity(dataset, tmp_path):
    producer, _, schedule = configure(dataset, tmp_path, replicas=4, cp_size=2)
    assert schedule.rank_groups == ((0, 1), (2, 3))
    assert all(len(batch.assignments) == 2 for batch in schedule.batches)
    _, wire = asyncio.run(collect(producer, batch_size=1))
    assert len(wire) == 9
    recipe = schedule.recipe.copy()
    cp = recipe.pop("context_parallel")
    legacy = EpochReferencePipeline(recipe)
    assert legacy.batches == schedule.batches
    assert legacy.identity != schedule.identity
    recipe["context_parallel"] = dict(cp, method="split_kv")
    assert EpochReferencePipeline(recipe).identity != schedule.identity


def test_saved_epoch_producer_shared_ready_path_and_resume(dataset, tmp_path):
    from verl_speco.trainer.standalone_resume import save_standalone_resume

    producer, consumer, schedule = configure(dataset, tmp_path)
    assert "context_parallel" not in schedule.recipe
    assert len(schedule.batches) == 3
    stats, wire = asyncio.run(collect(producer, batch_size=1))
    assert stats.published_count == schedule.offsets[-1] == 9
    assert len({entry["key"] for entry in wire}) == 9
    seen, references = {}, {}
    all_paths = set()
    for step, batch in enumerate(schedule.batches):
        group = wire[schedule.offsets[step] : schedule.offsets[step + 1]]
        incoming = _accept_reference_entries(
            group,
            run_id=group[0]["tag"]["run_id"],
            seen_keys=seen,
            seen_references=references,
        )
        ranks = schedule.assignments(step, incoming)
        assert [len(r) for r in ranks] == [len(r) for r in batch.assignments]
        for entries in ranks:
            assert sum(len(e.tag["request"]["feature_positions"]) for e in entries) <= 8
        all_paths.update(e.tag["hidden_states_path"] for e in incoming)
        _release_reference_entries(incoming, references)
    assert not references and len(all_paths) == 3
    assert all(__import__("pathlib").Path(p).exists() for p in all_paths)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    consumed = set(range(schedule.offsets[1]))
    save_standalone_resume(
        checkpoint,
        consumed_sequence_nos=consumed,
        optimizer_step=1,
        input_path=dataset[0],
        training_plan={"epoch_pipeline_identity": schedule.identity},
    )
    producer.speco.standalone_tq_producer.resume_checkpoint_path = str(checkpoint)
    _, resumed = asyncio.run(collect(producer, batch_size=1))
    assert resumed == wire[schedule.offsets[1] :]
    assert consumer.actor_rollout_ref.rollout.drafter.training.max_steps == 3


def test_early_v2_truncated_samples_use_manifest_for_plan_and_producer(dataset, tmp_path):
    import hashlib

    from verl_speco.data.prepare import _digest, _SampleWriter
    from verl_speco.data.prepared_dataset import PreparedDataset
    from verl_speco.trainer.scheduler.epoch_pipeline import EpochReferencePipeline

    root, _ = dataset
    manifest = root / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[0]["request"]["loss_mask"] = [0, 0, 1, 1]
    rows[1]["request"]["loss_mask"] = [1, 1, 1, 1]
    rows[2]["request"]["loss_mask"] = [1, 1, 1, 1]
    for row in rows:
        row["num_tokens"] = sum(row["request"]["loss_mask"])
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))

    producer, consumer, initial = configure(dataset, tmp_path, budget=8)
    directory = initial.dataset.root
    records = [initial.dataset[i] for i in range(len(initial.dataset))]
    writer = _SampleWriter(directory)
    for record in records:
        record["request_sha256"] = _digest(record["request"])
        record.pop("request")
        writer.append(record)
    writer.close()
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    for name in ("samples.jsonl", "index.jsonl"):
        content = (directory / name).read_bytes()
        metadata["files"][name] = {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    metadata_path.write_text(json.dumps(metadata))
    assert "request" not in PreparedDataset(directory)[0]

    consumer.actor_rollout_ref.rollout.drafter.training.max_packed_tokens = 2
    with pytest.warns(UserWarning, match="Right-truncating"):
        schedule = configure_epoch_pipeline(producer, consumer, [])
    assert schedule.planner.valid_indices == (1, 2)
    with pytest.warns(UserWarning, match="Right-truncating"):
        _, wire = asyncio.run(collect(producer, batch_size=1))
    assert {entry["tag"]["sample_id"] for entry in wire} == {"row-1", "row-2"}
    assert all(entry["tag"]["request"]["loss_mask"][:2] == [1, 1] for entry in wire)
    completed = set(range(schedule.offsets[1]))
    checkpoint = {"training_plan": {"epoch_pipeline_identity": schedule.identity}, "optimizer_step": 1}
    restarted = EpochReferencePipeline(schedule.recipe)
    assert restarted.identity == schedule.identity
    assert {sample["sample_id"] for _, sample in restarted.publications(completed, checkpoint)} == {"row-1", "row-2"}

    rows[1]["request"]["input_ids"][0] = 99
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Saved manifest changed"):
        EpochReferencePipeline(schedule.recipe)


def test_saved_epoch_identity_and_duplicate_path_protection_unchanged(
    dataset, tmp_path
):
    producer, _, schedule = configure(dataset, tmp_path)
    _, wire = asyncio.run(collect(producer, batch_size=1))
    first = wire[0]
    alias = next(
        e
        for e in wire[3:]
        if e["tag"]["hidden_states_path"] == first["tag"]["hidden_states_path"]
    )
    with pytest.raises(ValueError, match="multiple samples"):
        _accept_reference_entries(
            [first, alias],
            run_id=first["tag"]["run_id"],
            seen_keys={},
            seen_references={},
        )
    seen, references = {}, {}
    shared = _accept_reference_entries(
        [first, alias],
        run_id=first["tag"]["run_id"],
        seen_keys=seen,
        seen_references=references,
        allow_shared_files=True,
    )
    assert len(shared) == 2
    assert not references
    _release_reference_entries(shared, references)
    assert not _accept_reference_entries(
        [first, alias],
        run_id=first["tag"]["run_id"],
        seen_keys=seen,
        seen_references=references,
        allow_shared_files=True,
    )
    bad = {"optimizer_step": 1, "training_plan": {"epoch_pipeline_identity": "changed"}}
    with pytest.raises(ValueError, match="different dataset"):
        list(schedule.publications(set(range(schedule.offsets[1])), bad))
    with pytest.raises(ValueError, match="consumed occurrences"):
        list(
            schedule.publications(
                set(),
                {
                    **bad,
                    "training_plan": {"epoch_pipeline_identity": schedule.identity},
                },
            )
        )


@pytest.mark.parametrize("initial_step", [0, 1])
@pytest.mark.parametrize("replicas", [1, 2])
@pytest.mark.parametrize("prefetch_across_epochs", [False, True])
def test_ray_driver_dispatches_epoch_assignments_through_existing_commands(
    dataset, tmp_path, monkeypatch, initial_step, replicas, prefetch_across_epochs
):
    from types import SimpleNamespace

    from test_standalone_ray_runtime import (
        _commands,
        _FakeRay,
        _ProducerHandle,
        _RecordingQueue,
        _runtime_config,
        _WorkerGroup,
    )

    from verl_speco.standalone_ray_runtime import StandaloneRayTrainer
    from verl_speco.trainer.reference_feature_store import ReferenceFeatureStore

    producer, _, schedule = configure(dataset, tmp_path, replicas=replicas)
    _, wire = asyncio.run(collect(producer, batch_size=1))
    config = _runtime_config()
    config.speco.draft_training.nproc_per_node = replicas
    config.speco.draft_training.data_source = schedule.recipe["source_mode"]
    t = config.actor_rollout_ref.rollout.drafter.training
    t.feature_store = SimpleNamespace(type="ray_reference")
    t.max_steps = len(schedule.batches)
    t.transfer_queue = {
        "run_id": wire[0]["tag"]["run_id"],
        "consumer_prefetch_batches": 1,
    }
    t.target_feature_replay = {"hidden_states_store": {"backend": "file"}}
    config.actor_rollout_ref.rollout.drafter.speculative_algorithm = "DSPARK"
    commands = _RecordingQueue()
    items = [{"kind": "consumer_ready", "initial_optimizer_step": initial_step}]
    for step in range(initial_step, len(schedule.batches)):
        group = wire[schedule.offsets[step] : schedule.offsets[step + 1]]
        items.extend(
            [
                {
                    "kind": "samples_ready",
                    "batch_id": step - initial_step,
                    "entries": group,
                },
                {"kind": "training_materialized", "plan_id": step - initial_step},
                {"kind": "training_applied", "plan_id": step - initial_step},
                {
                    "kind": "training_completed",
                    "plan_id": step - initial_step,
                    "keys": [e["key"] for e in group],
                    "successful": True,
                },
            ]
        )
    items.append({"kind": "producer_done"})
    if prefetch_across_epochs:
        # Publish later epochs while prior consumers still own the same files.
        ready = [e for e in items if e["kind"] == "samples_ready"]
        applied = [e for e in items if e["kind"].startswith("training_")]
        items = [items[0], *ready, *applied, {"kind": "producer_done"}]

    def receive(event):
        if event["kind"] in {
            "training_materialized",
            "training_applied",
            "training_completed",
        }:
            command = next(
                c for c in commands.items if c.get("plan_id") == event["plan_id"]
            )
            event["receipt_token"] = command["receipt_token"]

    events = _RecordingQueue(events=items, on_event=receive)

    class Ray(_FakeRay):
        def wait(self, refs, **kwargs):
            if refs[0].name == "stop":
                return refs[:1], refs[1:]
            if events.items:
                return [], refs
            consumers = [r for r in refs if r.name.startswith("consumer")]
            return consumers[:1], [r for r in refs if r not in consumers[:1]]

    monkeypatch.setattr(
        "verl_speco.standalone_ray_runtime.compose_runtime_config", lambda _: config
    )
    driver = StandaloneRayTrainer(
        _commands(),
        ray_module=Ray(_ProducerHandle()),
        feature_store_factory=ReferenceFeatureStore.from_config,
    )
    driver.epoch_pipeline = schedule
    driver.producer = driver.ray.producer
    driver.consumer_wg = _WorkerGroup()
    driver.commands_queue, driver.events_queue = commands, events
    assert driver.run() == 0
    batches = [c for c in commands.items if c["kind"] == "batch"]
    assert len(batches) == len(schedule.batches) - initial_step
    for command, batch in zip(batches, schedule.batches[initial_step:]):
        assert command["epoch_progress"] == {
            "epoch": batch.epoch + 1,
            "num_epochs": 3 if schedule.recipe["source_mode"] == "saved_hidden" else 2,
            "epoch_batch": batch.batch_index + 1,
            "epoch_batches": schedule.epoch_batch_counts[batch.epoch],
        }
        assert [
            [e["tag"]["sample_id"] for e in rank] for rank in command["assignments"]
        ] == [
            [schedule.dataset.entries[i]["sample_id"] for i in rank]
            for rank in batch.assignments
        ]


def test_epoch_cli_composition_uses_scheduler_budget_and_rejects_step_limits(
    dataset, tmp_path
):
    from verl_speco.standalone_tq_training_launcher import (
        build_pipeline_commands,
        resolve_pipeline_config,
    )

    root, target = dataset
    draft = tmp_path / "draft-cli"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 2}))
    prefix = "actor_rollout_ref.rollout.drafter.training."
    args = [
        f"data.train_files={root}",
        f"actor_rollout_ref.model.path={target}",
        f"actor_rollout_ref.rollout.drafter.model_path={draft}",
        "speco.draft_training.data_source=saved_hidden",
        "speco.draft_training.nproc_per_node=2",
        "speco.draft_training.nnodes=1",
        "actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK",
        prefix + "num_epochs=3",
        prefix + "max_packed_tokens=8",
        prefix + "packing.enable=true",
    ]
    launch = resolve_pipeline_config(args, environ={})
    commands = build_pipeline_commands(launch, args, ray_address="local:6379", env={})
    producer = OmegaConf.from_dotlist(
        [o.lstrip("+") for o in commands.producer_overrides]
    )
    consumer = OmegaConf.from_dotlist(
        [o.lstrip("+") for o in commands.consumer_overrides]
    )
    assert producer.speco.standalone_tq_producer.max_samples == 0
    schedule = configure_epoch_pipeline(
        producer, consumer, commands.consumer_overrides
    )
    assert len(schedule.batches) == 3
    with pytest.raises(ValueError, match="num_epochs"):
        build_pipeline_commands(
            launch, [*args, prefix + "max_steps=1000"], ray_address="local:6379", env={}
        )


@pytest.mark.parametrize("draft_path", ["", None])
def test_epoch_fresh_drafter_uses_training_block_size(dataset, tmp_path, draft_path):
    producer, consumer, _ = configure(dataset, tmp_path)
    consumer.actor_rollout_ref.rollout.drafter.model_path = draft_path
    consumer.actor_rollout_ref.rollout.drafter.speculative_algorithm = "DSPARK"
    consumer.actor_rollout_ref.rollout.drafter.training.dspark_block_size = 8
    consumer.actor_rollout_ref.rollout.drafter.training.max_packed_tokens = 16
    consumer.actor_rollout_ref.rollout.drafter.training.prepared_cache_dir = str(tmp_path / "fresh_prepared")
    consumer.actor_rollout_ref.rollout.drafter.training.prepared_metadata = None
    schedule = configure_epoch_pipeline(producer, consumer, [])
    assert schedule.planner.config.alignment == 8


@pytest.mark.parametrize("algorithm,field", [("DSPARK", "dspark_block_size"), ("DSV4_DSPARK", "dsv4_dspark_block_size")])
def test_epoch_training_block_size_takes_precedence_over_checkpoint(dataset, tmp_path, algorithm, field):
    producer, consumer, _ = configure(dataset, tmp_path)
    drafter = consumer.actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = algorithm
    drafter.training[field] = 4
    drafter.training.prepared_cache_dir = str(tmp_path / "override_prepared")
    drafter.training.prepared_metadata = None
    assert configure_epoch_pipeline(producer, consumer, []).planner.config.alignment == 4


@pytest.mark.parametrize("algorithm", ["DSPARK", "DSV4_DSPARK"])
def test_offline_auto_cache_reuses_data_when_block_size_changes(dataset, tmp_path, monkeypatch, algorithm):
    producer, consumer, initial = configure(dataset, tmp_path)
    drafter = consumer.actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = algorithm
    field = f"{algorithm.lower()}_block_size"
    drafter.training[field] = 2
    drafter.training.prepared_metadata = None
    drafter.training.prepared_cache_dir = str(initial.dataset.root)
    original = configure_epoch_pipeline(producer, consumer, [])
    drafter.training.prepared_metadata = None
    drafter.training[field] = 3
    monkeypatch.setattr("verl_speco.trainer.epoch_preparation.prepare_data", lambda *a, **kw: pytest.fail("reprepared"))
    changed = configure_epoch_pipeline(producer, consumer, [])
    assert changed.dataset.root == original.dataset.root
    assert changed.planner.config.alignment == 3
    assert changed.identity != original.identity


@pytest.mark.parametrize("algorithm,expected", [("DSPARK", 7), ("DSV4_DSPARK", 6), ("DFLASH2", 8)])
def test_prepare_block_size_defaults_and_overrides(algorithm, expected):
    from verl_speco.data.prepare_policy import resolve_prepare_block_size

    assert resolve_prepare_block_size(algorithm) == expected
    assert resolve_prepare_block_size(algorithm, 11) == 11


def test_saved_producer_publishes_truncation_for_consumer(dataset, tmp_path):
    from verl_speco.trainer.reference_feature_store import ReferenceFeatureStore
    from verl_speco.trainer.standalone_data import ReadyEntry

    root, _ = dataset
    manifest = root / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for row in rows:
        row["request"]["loss_mask"] = [1.0] * 4
        row["num_tokens"] = 4
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.warns(UserWarning, match="Right-truncating"):
        producer, _, schedule = configure(dataset, tmp_path, budget=2)
    with pytest.warns(UserWarning, match="Right-truncating"):
        _, wire = asyncio.run(collect(producer, batch_size=1))
    store = ReferenceFeatureStore(
        {"run_id": wire[0]["tag"]["run_id"], "reference_lifetime": "persistent"}
    )
    store.connect()
    assert wire and len(wire) == schedule.offsets[-1]
    for item in wire:
        assert item["tag"]["epoch_context_limit"] == 2
        batch = store.prepare_batch(
            [ReadyEntry(item["key"], item["tag"])],
            max_window=None, packing=True, block_size=2, max_packed_len=2,
            streaming=True, pin_memory=False,
        )
        assert batch["input_ids"].tolist() == [[10, 11]]
        assert batch["loss_mask"].tolist() == [[1, 1]]


def test_offline_manual_metadata_uses_prepared_window(dataset, tmp_path):
    producer, consumer, schedule = configure(dataset, tmp_path)
    consumer.actor_rollout_ref.rollout.drafter.training.prepared_metadata = str(
        schedule.dataset.root
    )
    producer.speco.standalone_tq_producer.min_supervised_tokens = 3
    producer.speco.standalone_tq_producer.max_sequence_length = 1
    reused = configure_epoch_pipeline(producer, consumer, [])
    assert reused.dataset.lengths == schedule.dataset.lengths
    assert reused.dataset.fingerprint == schedule.dataset.fingerprint


def test_offline_auto_cache_with_changed_source_and_missing_feature(dataset, tmp_path):
    import shutil

    producer, consumer, schedule = configure(dataset, tmp_path)
    other = tmp_path / "other_hidden"
    shutil.copytree(dataset[0], other)
    manifest = other / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    old = rows[0]["path"]
    new = "renamed.safetensors"
    (other / old).rename(other / new)
    rows[0]["path"] = new
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    producer.speco.standalone_tq_producer.input_path = str(other)
    training = consumer.actor_rollout_ref.rollout.drafter.training
    training.prepared_metadata = None
    training.prepared_cache_dir = str(schedule.dataset.root)
    with pytest.raises(ValueError, match="different data or settings"):
        configure_epoch_pipeline(producer, consumer, [])


@pytest.mark.parametrize("option,value", [
    ("max_sequence_length", 1),
    ("min_supervised_tokens", 999),
])
def test_offline_auto_cache_rejects_changed_preprocessing(dataset, tmp_path, option, value):
    producer, consumer, schedule = configure(dataset, tmp_path)
    training = consumer.actor_rollout_ref.rollout.drafter.training
    training.prepared_metadata = None
    training.prepared_cache_dir = str(schedule.dataset.root)
    producer.speco.standalone_tq_producer[option] = value
    with pytest.raises(ValueError, match="different data or settings"):
        configure_epoch_pipeline(producer, consumer, [])


def test_offline_prepared_cache_survives_data_move_and_mtime_change(dataset, tmp_path, monkeypatch):
    import os
    import shutil

    producer, consumer, schedule = configure(dataset, tmp_path)
    old_root, _ = dataset
    moved_root = tmp_path / "moved_hidden"
    shutil.copytree(old_root, moved_root)
    for path in moved_root.glob("*.safetensors"):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    producer.speco.standalone_tq_producer.input_path = str(moved_root)
    training = consumer.actor_rollout_ref.rollout.drafter.training
    training.prepared_metadata = None
    training.prepared_cache_dir = str(schedule.dataset.root)
    monkeypatch.setattr("verl_speco.trainer.epoch_preparation.prepare_data", lambda *a, **kw: pytest.fail("reprepared"))
    moved = configure_epoch_pipeline(producer, consumer, [])
    assert moved.identity == schedule.identity
    _, wire = asyncio.run(collect(producer, batch_size=1))
    assert wire and all(str(moved_root) in entry["tag"]["hidden_states_path"] for entry in wire)
    from verl_speco.trainer.standalone_resume import save_standalone_resume
    checkpoint = tmp_path / "moved_checkpoint"
    checkpoint.mkdir()
    consumed = set(range(schedule.offsets[1]))
    save_standalone_resume(checkpoint, consumed_sequence_nos=consumed, optimizer_step=1,
                           input_path=old_root, training_plan={"epoch_pipeline_identity": schedule.identity})
    producer.speco.standalone_tq_producer.resume_checkpoint_path = str(checkpoint)
    _, resumed = asyncio.run(collect(producer, batch_size=1))
    assert resumed == wire[schedule.offsets[1]:]


def test_legacy_prepared_fingerprint_uses_recorded_file_stats_after_move(dataset, tmp_path):
    import os
    import shutil
    from verl_speco.data.prepare import _digest, _file_digest
    from verl_speco.trainer.epoch_preparation import _matches_source

    root, _ = dataset
    samples = []
    for path in sorted(root.glob("*.safetensors")):
        stat = path.stat()
        samples.append({"path": path.name, "feature_size": stat.st_size, "feature_mtime_ns": stat.st_mtime_ns})
    options = {"min_supervised_tokens": 1}
    fingerprint = _digest({"metadata": _file_digest(root / "metadata.json"),
                           "manifest": _file_digest(root / "manifest.jsonl"),
                           "token_config": options,
                           "files": [[s["path"], s["feature_size"], s["feature_mtime_ns"]] for s in samples]})
    class LegacyDataset:
        metadata = {"source_mode": "saved_hidden", "preprocessing": {"token_config": options}, "source_fingerprint": fingerprint}
        def __len__(self): return len(samples)
        def __getitem__(self, index): return samples[index]
    moved = tmp_path / "legacy_moved"
    shutil.copytree(root, moved)
    for path in moved.glob("*.safetensors"):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert _matches_source(LegacyDataset(), moved, "saved_hidden", None, options, False)
