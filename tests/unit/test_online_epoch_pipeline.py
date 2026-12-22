# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import asyncio
import copy
import json

import pytest
from omegaconf import OmegaConf
from test_prepare_data_tool import CharacterTokenizer
from test_tq_producer import _config, _Pool

from verl_speco.producer.vllm_feature_client import VllmResponse
from verl_speco.standalone_tq_producer import run_producer
from verl_speco.trainer.scheduler.epoch_pipeline import configure_epoch_pipeline
from verl_speco.trainer.standalone_resume import save_standalone_resume


def setup(tmp_path, monkeypatch, budget=12, in_order=True, count=5, prompt="abc", response="def"):
    from transformers import AutoTokenizer

    tokenizer = CharacterTokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    source = tmp_path / "responses.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"sample_id": str(i), "prompt": prompt, "response": response})
            for i in range(count)
        )
    )
    producer = OmegaConf.create(_config(source))
    producer.speco.draft_training = {
        "data_source": "online",
        "nproc_per_node": 2,
        "nnodes": 1,
    }
    p = producer.speco.standalone_tq_producer
    p.max_feature_length = 0
    p.max_samples = 0
    p.hidden_states_store = {"backend": "file"}
    producer.actor_rollout_ref.model = {"path": "/target"}
    producer.actor_rollout_ref.rollout.drafter.model_path = ""
    t = producer.actor_rollout_ref.rollout.drafter.training
    t.update(
        {
            "num_epochs": 2,
            "in_order": in_order,
            "max_packed_tokens": budget,
            "dspark_block_size": 2,
            "seed": 42,
            "prepare_num_workers": 1,
            "packing": {"enable": True},
            "feature_store": {"type": "ray_reference"},
        }
    )
    t.transfer_queue.expected_feature = {"payload_kind": "vllm_reference"}
    consumer = copy.deepcopy(producer)
    schedule = configure_epoch_pipeline(producer, consumer, [])
    monkeypatch.setattr(
        "verl_speco.standalone_tq_producer._load_target_depth", lambda *a: 32
    )
    monkeypatch.setattr(
        "verl_speco.standalone_tq_producer._load_tokenizer",
        lambda *a: pytest.fail("training loaded tokenizer"),
    )
    monkeypatch.setattr(
        "verl_speco.standalone_tq_producer.tokenize_record",
        lambda *a: pytest.fail("training retokenized"),
    )
    return producer, consumer, schedule


@pytest.mark.parametrize("failure,recipe_version", [(False, 1), (False, 2), (True, 2)])
def test_online_epoch_reuses_tokens_orders_ready_and_preserves_resume(
    tmp_path, monkeypatch, failure, recipe_version
):
    producer, consumer, schedule = setup(tmp_path, monkeypatch)

    class Pool(_Pool):
        async def prefill_reference(self, request):
            assert request.prompt_token_ids == list(map(ord, "abcdef"))
            # Deliberately return later requests first.
            await asyncio.sleep(0.02 if request.sequence_no % 2 == 0 else 0)
            if failure and request.sequence_no == 0:
                raise RuntimeError("service failed")
            path = self.root / f"{request.sequence_no}.safetensors"
            path.write_bytes(b"owned by Consumer")
            self.paths.append(path)
            return VllmResponse(str(path), "http://vllm:8000/v1")

    wire = []

    async def publish(entries):
        wire.extend(entries)

    async def run(config, pool):
        return await asyncio.wait_for(
            run_producer(
                config,
                client_pool=pool,
                on_references=publish,
                reference_batch_size=schedule.max_samples,
            ),
            timeout=10,
        )

    pool = Pool(tmp_path)
    if failure:
        stats = asyncio.run(run(producer, pool))
        assert stats.published_count == schedule.offsets[-1]
        assert [e["tag"]["sequence_no"] for e in wire] == list(
            range(schedule.offsets[-1])
        )
        unavailable = [e for e in wire if e["tag"].get("sample_unavailable")]
        assert len(unavailable) == 1
        assert not any(unavailable[0]["tag"]["request"]["loss_mask"])
        assert pool.closed
        return
    stats = asyncio.run(run(producer, pool))
    assert stats.published_count == schedule.offsets[-1] == 8
    assert sorted(e["tag"]["sequence_no"] for e in wire) == list(range(8))
    assert [e["tag"]["sequence_no"] for e in wire] == list(range(8))
    assert len({e["key"] for e in wire}) == 8
    from verl_speco.trainer.standalone_data import ReadyEntry

    for step in range(len(schedule.batches)):
        entries = [
            ReadyEntry(e["key"], e["tag"])
            for e in wire[schedule.offsets[step] : schedule.offsets[step + 1]]
        ]
        assert len(schedule.assignments(step, entries)) == 2
    expected = wire[schedule.offsets[1] :]
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    from verl_speco.trainer.standalone_resume import producer_data_recipe

    recipe_config = dict(producer.speco.standalone_tq_producer)
    if recipe_version == 1:
        recipe_config.pop("_prepared_epoch_identity")
    save_standalone_resume(
        checkpoint,
        optimizer_step=1,
        input_path=producer.speco.standalone_tq_producer.input_path,
        consumed_sequence_nos=set(range(schedule.offsets[1])),
        training_plan={"epoch_pipeline_identity": schedule.identity},
        producer_shuffle={
            "shuffle": False,
            "shuffle_seed": 42,
            "deterministic_publication": True,
            "data_recipe": producer_data_recipe(recipe_config),
        },
    )
    producer.speco.standalone_tq_producer.max_sequence_length = 1
    producer.speco.standalone_tq_producer.min_supervised_tokens = 999
    producer.speco.standalone_tq_producer.resume_checkpoint_path = str(checkpoint)
    wire.clear()
    asyncio.run(run(producer, Pool(tmp_path)))
    assert sorted(wire, key=lambda e: e["key"]) == sorted(
        expected, key=lambda e: e["key"]
    )
    assert consumer.actor_rollout_ref.rollout.drafter.training.max_steps == len(
        schedule.batches
    )


@pytest.mark.parametrize("initial_step", [0, 1])
def test_online_ready_uses_the_shared_ray_driver(tmp_path, monkeypatch, initial_step):
    import test_saved_epoch_pipeline as shared

    producer, consumer, schedule = setup(tmp_path, monkeypatch)

    class Pool(_Pool):
        async def prefill_reference(self, request):
            path = self.root / f"{request.sequence_no}.safetensors"
            path.write_bytes(b"Consumer owns the payload")
            self.paths.append(path)
            return VllmResponse(str(path), "http://vllm:8000/v1")

    async def collect(config, batch_size=1):
        wire = []

        async def publish(entries):
            wire.extend(entries)

        stats = await run_producer(
            config,
            client_pool=Pool(tmp_path),
            on_references=publish,
            reference_batch_size=batch_size,
        )
        return stats, wire

    monkeypatch.setattr(
        shared, "configure", lambda *a, **kw: (producer, consumer, schedule)
    )
    monkeypatch.setattr(shared, "collect", collect)
    shared.test_ray_driver_dispatches_epoch_assignments_through_existing_commands(
        tmp_path, tmp_path, monkeypatch, initial_step, 2, False
    )


def test_online_long_sample_is_right_truncated_by_real_consumer(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    from verl_speco.trainer.reference_feature_store import ReferenceFeatureStore
    from verl_speco.trainer.standalone_data import ReadyEntry

    with pytest.warns(UserWarning, match="Right-truncating"):
        producer, _, schedule = setup(tmp_path, monkeypatch, budget=4, prompt="ab", response="cdef")

    class Pool(_Pool):
        async def prefill_reference(self, request):
            path = self.root / f"{request.sequence_no}.safetensors"
            save_file(
                {
                    "token_ids": torch.tensor(request.prompt_token_ids),
                    "hidden_states": torch.arange(36).float().reshape(6, 3, 2),
                },
                path,
            )
            return VllmResponse(str(path), "http://vllm:8000/v1")

    wire = []

    async def publish(entries):
        wire.extend(entries)

    with pytest.warns(UserWarning, match="Right-truncating"):
        asyncio.run(
            run_producer(
                producer,
                client_pool=Pool(tmp_path),
                on_references=publish,
                reference_batch_size=schedule.max_samples,
            )
        )
    store = ReferenceFeatureStore({"run_id": "run-a"})
    store.connect()
    group = wire[: schedule.offsets[1]]
    assignments = schedule.assignments(
        0, [ReadyEntry(e["key"], e["tag"]) for e in group]
    )
    for rank in assignments:
        result = store.prepare_batch(
            rank,
            max_window=None,
            packing=True,
            block_size=2,
            max_packed_len=4,
            streaming=True,
            pin_memory=False,
        )
        assert result["input_ids"].tolist() == [list(map(ord, "abcd"))]
        assert result["loss_mask"].tolist() == [[0, 0, 1, 1]]
        assert result["target_last_hidden_states"].shape[1] == 4
        assert result["hidden_states"].shape[1] == 4


@pytest.mark.parametrize("in_order", [True, False])
def test_whole_local_batches_can_publish_without_rank_affinity(
    tmp_path, monkeypatch, in_order
):
    from verl_speco.trainer.standalone_data import ReadyEntry

    producer, _, schedule = setup(
        tmp_path, monkeypatch, budget=6, in_order=in_order, count=8
    )
    wire, chunks = [], []

    class Pool(_Pool):
        async def prefill_reference(self, request):
            # Hold only the first batch while a single other worker completes successors.
            await asyncio.sleep(0.08 if request.sequence_no == 0 else 0)
            path = self.root / f"{request.sequence_no}.safetensors"
            path.write_bytes(b"owned by Consumer")
            self.paths.append(path)
            return VllmResponse(str(path), "http://vllm:8000/v1")

    async def publish(entries):
        chunks.append([e["tag"]["sequence_no"] for e in entries])
        wire.extend(entries)

    async def run():
        return await asyncio.wait_for(
            run_producer(
                producer,
                client_pool=Pool(tmp_path),
                on_references=publish,
                reference_batch_size=schedule.max_samples,
            ),
            timeout=10,
        )

    asyncio.run(run())
    assert len(wire) == 16 and len(chunks) == 16
    assert all(len(chunk) == 1 for chunk in chunks)
    sequences = [e["tag"]["sequence_no"] for e in wire]
    if in_order:
        assert sequences == list(range(16))
    else:
        assert sequences[0] == 1
        assert sequences.index(2) < sequences.index(0)
        assert max(sequences.index(i) for i in range(8)) < min(
            sequences.index(i) for i in range(8, 16)
        )
    entries = [ReadyEntry(e["key"], e["tag"]) for e in wire]
    schedule.note_ready(entries)
    selected = schedule.select_ready(0, entries)
    assignments = schedule.assignments(0, selected)
    consumed = {int(e.tag["sequence_no"]) for group in assignments for e in group}
    assert consumed == ({0, 1} if in_order else {1, 2})
    # Batch 1 originally occupied packing slot 1; now it can execute on rank 0.
    if not in_order:
        assert assignments[0][0].tag["sequence_no"] == 1
    checkpoint = tmp_path / "async-checkpoint"
    checkpoint.mkdir()
    save_standalone_resume(
        checkpoint,
        optimizer_step=1,
        input_path=producer.speco.standalone_tq_producer.input_path,
        consumed_sequence_nos=consumed,
        training_plan={"epoch_pipeline_identity": schedule.identity},
        producer_shuffle={
            "shuffle": False,
            "shuffle_seed": 42,
            "deterministic_publication": in_order,
        },
    )
    producer.speco.standalone_tq_producer.resume_checkpoint_path = str(checkpoint)
    wire.clear()
    asyncio.run(run())
    remaining = {e["tag"]["sequence_no"] for e in wire}
    assert remaining == set(range(16)) - consumed
    assert len(remaining) == len(wire)


def test_unordered_publication_preserves_epoch_and_completion_order_on_resume():
    from types import SimpleNamespace

    from verl_speco.trainer.scheduler.epoch_pipeline import LocalBatchPublication

    batches = {(0, 0): (0,), (0, 1): (1,), (0, 2): (2,), (1, 0): (3,), (1, 1): (4,)}
    pipeline = SimpleNamespace(
        local_batches=batches,
        local_order=list(batches),
        sequence_batch={sequence: key for key, (sequence,) in batches.items()},
        in_order=False,
    )
    publication = LocalBatchPublication(pipeline, {0})
    for sequence in (4, 2, 3):
        publication.add(sequence, sequence)
    assert publication.pop() == [2]
    assert publication.pop() is None
    publication.add(1, 1)
    assert [publication.pop(), publication.pop(), publication.pop()] == [[1], [4], [3]]
    assert publication.pop() is None
    publication.finish()


def test_epoch_configuration_reuses_prepared_dataset(tmp_path, monkeypatch):
    from verl_speco.trainer.scheduler import epoch_pipeline

    original = epoch_pipeline.PreparedDataset
    opened = []
    def load(*args, **kwargs):
        opened.append(args[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(epoch_pipeline, "PreparedDataset", load)
    _, _, schedule = setup(tmp_path, monkeypatch)
    assert opened == [schedule.recipe["prepared_metadata"]]


@pytest.mark.parametrize("algorithm,block_size", [("DSPARK", 2), ("DSV4_DSPARK", 2)])
def test_manual_preparation_reuses_block_independent_data(tmp_path, monkeypatch, algorithm, block_size):
    from verl_speco.data.prepare_cli import run_preparation

    producer, consumer, _ = setup(tmp_path, monkeypatch)
    drafter = consumer.actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = algorithm
    drafter.training[f"{algorithm.lower()}_block_size"] = block_size
    prepared = tmp_path / "manual_prepared"
    run_preparation(
        producer.speco.standalone_tq_producer.input_path, prepared,
        mode="online", tokenizer=CharacterTokenizer(), algorithm=algorithm,
        block_size=block_size, num_workers=1,
    )
    drafter.training.prepared_metadata = str(prepared)
    schedule = configure_epoch_pipeline(producer, consumer, [])
    assert schedule.planner.config.alignment == block_size
    assert schedule.dataset.metadata["preprocessing"]["block_size"] == block_size
    drafter.training[f"{algorithm.lower()}_block_size"] = block_size + 1
    changed = configure_epoch_pipeline(producer, consumer, [])
    assert changed.planner.config.alignment == block_size + 1
    assert changed.dataset.root == schedule.dataset.root
    assert changed.identity != schedule.identity


@pytest.mark.parametrize("algorithm", ["DSPARK", "DSV4_DSPARK"])
def test_online_auto_cache_reuses_data_when_block_size_changes(tmp_path, monkeypatch, algorithm):
    producer, consumer, initial = setup(tmp_path, monkeypatch)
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


def test_manual_dflash2_preparation_rejects_block_size_change(tmp_path, monkeypatch):
    from verl_speco.data.prepare_cli import run_preparation

    producer, consumer, _ = setup(tmp_path, monkeypatch, budget=32, response="abcdefgh")
    drafter = consumer.actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = "DFLASH2"
    drafter.training.dflash2_block_size = 4
    prepared = tmp_path / "dflash2_manual"
    run_preparation(producer.speco.standalone_tq_producer.input_path, prepared,
                    mode="online", tokenizer=CharacterTokenizer(), algorithm="DFLASH2", block_size=4, num_workers=1)
    drafter.training.prepared_metadata = str(prepared)
    assert configure_epoch_pipeline(producer, consumer, []).planner.config.alignment == 4
    drafter.training.dflash2_block_size = 8
    with pytest.raises(ValueError, match="Prepared block_size differs"):
        configure_epoch_pipeline(producer, consumer, [])


def test_ready_selection_can_pair_batches_from_the_same_packing_slot(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from verl_speco.trainer.scheduler.drafter_runtime_state import StandaloneQueueState
    from verl_speco.trainer.scheduler.epoch_pipeline import LocalBatchPublication

    _, _, schedule = setup(tmp_path, monkeypatch, budget=12, in_order=False, count=8)
    publication = LocalBatchPublication(schedule, set())
    publication.add(2, 2)
    assert publication.pop() is None  # Half a local batch cannot be published.
    publication.add(3, 3)
    assert publication.pop() == [2, 3]
    publication.add(6, 6)
    publication.add(7, 7)
    assert publication.pop() == [6, 7]
    assert schedule.sequence_batch[2][1] % 2 == schedule.sequence_batch[6][1] % 2 == 1
    entries = [
        SimpleNamespace(
            key=str(seq),
            tag={
                "sequence_no": seq,
                "sample_id": schedule.dataset.entries[schedule.sequence_index[seq]][
                    "sample_id"
                ],
            },
        )
        for seq in (2, 3, 6, 7, 0, 1, 4, 5)
    ]
    schedule.note_ready(entries)
    selected = schedule.select_ready(0, entries)
    assert [e.tag["sequence_no"] for e in selected] == [2, 3, 6, 7]
    assert [len(group) for group in schedule.assignments(0, selected)] == [2, 2]
    state = StandaloneQueueState(2, schedule.max_samples)
    state.refresh(entries)
    _, reserved = state.reserve(size=4, selected_entries=selected)
    assert [e.key for e in reserved] == ["2", "3", "6", "7"]
    assert [e.key for e in state.ready] == ["0", "1", "4", "5"]
    schedule.validate_consumed({2, 3, 6, 7}, 1)
    with pytest.raises(ValueError, match="partial local batch"):
        schedule.validate_consumed({2, 3, 6}, 1)


@pytest.mark.parametrize("in_order", [True, False])
def test_ready_selection_uses_epoch_index_and_complete_batches(tmp_path, monkeypatch, in_order):
    from types import SimpleNamespace

    _, _, schedule = setup(tmp_path, monkeypatch, budget=12, in_order=in_order, count=8)
    def entry(seq):
        index = schedule.sequence_index[seq]
        return SimpleNamespace(key=str(seq), tag={
            "sequence_no": seq, "sample_id": schedule.dataset.entries[index]["sample_id"]
        })

    # A later epoch and a partial batch must not make the current epoch ready.
    future = entry(schedule.offsets[schedule.epoch_batch_counts[0]])
    first = [entry(seq) for seq in (0, 1)]
    later = [entry(seq) for seq in (2, 3, 6, 7)]
    schedule.note_ready([future, later[0]])
    assert schedule.select_ready(0, [future, later[0]]) == []
    schedule.note_ready(later[1:] + first)
    schedule.note_ready(later)  # Duplicate notifications cannot enqueue twice.
    available = [future, *later, *first]

    class NoFullScan(list):
        def __iter__(self):
            raise AssertionError("selection scanned the full epoch plan")

    schedule.local_order = NoFullScan(schedule.local_order)
    selected = schedule.select_ready(0, available)
    assert schedule.select_ready(0, available) == selected
    expected = [0, 1, 2, 3] if in_order else [2, 3, 6, 7]
    assert [e.tag["sequence_no"] for e in selected] == expected
    schedule.assignments(0, selected)
    if not in_order:
        remaining = [e for e in available if e not in selected]
        assert schedule.select_ready(1, remaining) == []


def test_async_driver_dispatches_actual_ready_batches_not_canonical_pairs(
    tmp_path, monkeypatch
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

    producer, _, schedule = setup(
        tmp_path, monkeypatch, budget=6, in_order=False, count=8
    )
    chunks = []

    class Pool(_Pool):
        async def prefill_reference(self, request):
            await asyncio.sleep(0.1 if request.sequence_no == 0 else 0)
            path = self.root / f"{request.sequence_no}.safetensors"
            path.write_bytes(b"Consumer owns payload")
            return VllmResponse(str(path), "http://vllm:8000/v1")

    async def publish(entries):
        chunks.append(entries)

    asyncio.run(
        run_producer(
            producer,
            client_pool=Pool(tmp_path),
            on_references=publish,
            reference_batch_size=schedule.max_samples,
        )
    )
    config = _runtime_config()
    config.speco.draft_training.nproc_per_node = 2
    config.speco.draft_training.data_source = "online"
    config.actor_rollout_ref.rollout.drafter.speculative_algorithm = "DSPARK"
    t = config.actor_rollout_ref.rollout.drafter.training
    t.feature_store = SimpleNamespace(type="ray_reference")
    t.max_steps = len(schedule.batches)
    t.transfer_queue = {"run_id": "run-a", "consumer_prefetch_batches": 1}
    t.target_feature_replay = {"hidden_states_store": {"backend": "file"}}
    commands = _RecordingQueue()
    items = [{"kind": "consumer_ready", "initial_optimizer_step": 0}]
    items.extend(
        {"kind": "samples_ready", "batch_id": i, "entries": group}
        for i, group in enumerate(chunks)
    )
    for i in range(len(schedule.batches)):
        items.extend(
            [
                {"kind": "training_materialized", "plan_id": i},
                {"kind": "training_applied", "plan_id": i},
                {"kind": "training_completed", "plan_id": i, "successful": True},
            ]
        )
    items.append({"kind": "producer_done"})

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
            if event["kind"] == "training_completed":
                event["keys"] = command["global_keys"]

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
    driver.producer, driver.consumer_wg = driver.ray.producer, _WorkerGroup()
    driver.commands_queue, driver.events_queue = commands, events
    assert driver.run() == 0
    batches = [c for c in commands.items if c["kind"] == "batch"]
    assert batches[0]["global_sequence_nos"] == [1, 2]
    assert batches[0]["rank_local_batch"] == [2, 3]
    sequences = [seq for c in batches for seq in c["global_sequence_nos"]]
    assert sorted(sequences) == list(range(16))
    assert len(set(sequences)) == 16


@pytest.mark.parametrize("in_order", [True, False])
@pytest.mark.parametrize("workers", [1, 4])
def test_epoch_failures_complete_batches_with_credits_and_breaker(
    tmp_path, monkeypatch, in_order, workers
):
    producer, _, schedule = setup(tmp_path, monkeypatch, in_order=in_order)
    producer.speco.standalone_tq_producer.max_inflight_requests = workers
    producer.speco.standalone_tq_producer.max_consecutive_feature_drops = 3
    attempts = {}

    class Pool(_Pool):
        async def prefill_reference(self, request):
            attempts[request.sequence_no] = attempts.get(request.sequence_no, 0) + 1
            await asyncio.sleep(0.01)
            raise RuntimeError("service down")

    wire = []
    acquired = []

    async def acquire(request):
        acquired.append(request.sequence_no)

    async def publish(entries):
        wire.extend(entries)

    with pytest.raises(RuntimeError, match="consecutive failure limit"):
        asyncio.run(
            run_producer(
                producer,
                client_pool=Pool(tmp_path),
                on_references=publish,
                acquire_reference_slot=acquire,
                release_unpublished_slot=lambda *_: None,
                transfer_unpublished_slot=lambda *_: None,
                reference_batch_size=schedule.max_samples,
            )
        )
    assert acquired
    assert 3 <= sum(attempts.values()) <= 3 + workers - 1
    assert all(count == 1 for count in attempts.values())


def test_manual_cli_output_is_accepted_by_training_and_auto_cache(
    tmp_path, monkeypatch
):
    from verl_speco.data.prepare_cli import main
    from verl_speco.trainer.epoch_preparation import ensure_prepared

    producer, consumer, original = setup(tmp_path, monkeypatch)
    source = producer.speco.standalone_tq_producer.input_path
    output = tmp_path / "manual"
    main(
        [
            source,
            "--mode",
            "online",
            "--tokenizer",
            "/target",
            "--num-workers",
            "1",
            "--output",
            str(output),
            "--max-sequence-length",
            str(producer.speco.standalone_tq_producer.max_sequence_length),
            "--max-feature-length",
            "0",
            "--min-supervised-tokens",
            "1",
            "--block-size",
            "2",
        ]
    )
    training = consumer.actor_rollout_ref.rollout.drafter.training
    training.prepared_metadata = str(output)
    schedule = configure_epoch_pipeline(producer, consumer, [])
    assert schedule.dataset.lengths == original.dataset.lengths
    training.prepared_metadata = None
    training.prepared_cache_dir = str(output)
    training.feature_store.path = source
    training.prepare_token_config = schedule.dataset.metadata["preprocessing"][
        "token_config"
    ]
    training.prepare_tokenizer_path = "/target"
    monkeypatch.setattr(
        "verl_speco.trainer.epoch_preparation.prepare_data",
        lambda *a, **kw: pytest.fail("retokenized manual cache"),
    )
    assert ensure_prepared(consumer, rank=0) == str(output)


def test_explicit_online_prepared_ignores_current_truncation_and_filters(
    tmp_path, monkeypatch
):
    producer, consumer, original = setup(tmp_path, monkeypatch)
    consumer.actor_rollout_ref.rollout.drafter.training.prepared_metadata = str(
        original.dataset.root
    )
    producer.speco.standalone_tq_producer.max_sequence_length = 1
    producer.speco.standalone_tq_producer.max_feature_length = 1
    producer.speco.standalone_tq_producer.min_supervised_tokens = 999
    reused = configure_epoch_pipeline(producer, consumer, [])
    assert reused.dataset.lengths == original.dataset.lengths
    assert reused.dataset.fingerprint == original.dataset.fingerprint
    requests = []

    class Pool(_Pool):
        async def prefill_reference(self, request):
            requests.append(request.prompt_token_ids)
            path = self.root / f"{request.sequence_no}.safetensors"
            path.write_bytes(b"Consumer owned")
            self.paths.append(path)
            return VllmResponse(str(path), "http://vllm:8000/v1")

    async def publish(entries):
        pass

    asyncio.run(
        run_producer(
            producer,
            client_pool=Pool(tmp_path),
            on_references=publish,
            reference_batch_size=reused.max_samples,
        )
    )
    assert requests
    assert all(ids == list(map(ord, "abcdef")) for ids in requests)


@pytest.mark.parametrize("option,value", [
    ("max_sequence_length", 1),
    ("min_supervised_tokens", 999),
])
def test_online_auto_cache_rejects_changed_preprocessing(tmp_path, monkeypatch, option, value):
    producer, consumer, schedule = setup(tmp_path, monkeypatch)
    training = consumer.actor_rollout_ref.rollout.drafter.training
    training.prepared_metadata = None
    training.prepared_cache_dir = str(schedule.dataset.root)
    producer.speco.standalone_tq_producer[option] = value
    monkeypatch.setattr(
        "verl_speco.trainer.epoch_preparation.prepare_data",
        lambda *a, **kw: pytest.fail("retokenized cache"),
    )
    with pytest.raises(ValueError, match="different data or settings"):
        configure_epoch_pipeline(producer, consumer, [])


def test_online_prepared_cache_survives_source_move(tmp_path, monkeypatch):
    import shutil

    producer, consumer, schedule = setup(tmp_path, monkeypatch)
    source = producer.speco.standalone_tq_producer.input_path
    moved = tmp_path / "moved.jsonl"
    shutil.copyfile(source, moved)
    producer.speco.standalone_tq_producer.input_path = str(moved)
    training = consumer.actor_rollout_ref.rollout.drafter.training
    training.prepared_metadata = None
    training.prepared_cache_dir = str(schedule.dataset.root)
    monkeypatch.setattr("verl_speco.trainer.epoch_preparation.prepare_data", lambda *a, **kw: pytest.fail("retokenized"))
    assert configure_epoch_pipeline(producer, consumer, []).identity == schedule.identity


def test_truncated_supervision_filters_before_planning_and_resume(monkeypatch, caplog):
    from verl_speco.trainer.scheduler.epoch_pipeline import EpochReferencePipeline

    class Dataset:
        metadata = {"preprocessing": {"token_config": {"min_supervised_tokens": 2}}}
        fingerprint = "dataset"
        lengths = (8, 8, 4, 8)
        entries = [
            {"sample_id": str(i), "context_length": length}
            for i, length in enumerate(lengths)
        ]
        records = [
            {"sample_id": "0", "request": {"feature_positions": [0, 2, 4, 6, 8, 10, 12, 14], "loss_mask": [0] * 8 + [1] * 7}},
            {"sample_id": "1", "request": {"feature_positions": [0, 2, 4, 6, 8, 10, 12, 14], "loss_mask": [0, 0, 1, 0, 1] + [0] * 10}},
            {"sample_id": "2", "request": {"feature_positions": [0, 1, 2, 3], "loss_mask": [0, 1, 1, 1]}},
            {"sample_id": "3", "request": {"feature_positions": list(range(8)), "loss_mask": [0, 0, 1, 0, 0, 1, 1, 1]}},
        ]

        def __init__(self, _):
            pass

        def __len__(self):
            return len(self.entries)

        def __getitem__(self, i):
            return self.records[i]

    monkeypatch.setattr("verl_speco.trainer.scheduler.epoch_pipeline.PreparedDataset", Dataset)
    recipe = {
        "prepared_metadata": "unused", "batch_config": {
            "num_epochs": 2, "max_packed_tokens": 5, "alignment": 2,
        }, "num_replicas": 2, "in_order": False,
    }
    schedule = EpochReferencePipeline(recipe)
    assert schedule.planner.valid_indices == (1, 2)
    assert "filtered 2/4" in caplog.text
    assert all(set().union(*map(set, batch.assignments)) == {1, 2} for batch in schedule.batches)
    completed = set(range(schedule.offsets[1]))
    meta = {"training_plan": {"epoch_pipeline_identity": schedule.identity}, "optimizer_step": 1}
    remaining = list(schedule.publications(completed, meta))
    assert {sample["sample_id"] for _, sample in remaining} == {"1", "2"}
    changed = EpochReferencePipeline({**recipe, "batch_config": {**recipe["batch_config"], "max_packed_tokens": 8}})
    assert changed.identity != schedule.identity
    with pytest.raises(ValueError, match="different dataset or schedule"):
        changed.publications(completed, meta).__next__()
    Dataset.records[3]["request"]["loss_mask"][1] = 1
    changed_members = EpochReferencePipeline(recipe)
    assert changed_members.planner.valid_indices == (1, 2, 3)
    assert changed_members.identity != schedule.identity
    with pytest.raises(ValueError, match="after supervision filtering"):
        EpochReferencePipeline({**recipe, "num_replicas": 4})


def test_fresh_dsv4_epoch_uses_backend_block_default(tmp_path, monkeypatch):
    producer, consumer, _ = setup(tmp_path, monkeypatch, budget=96)
    for config in (producer, consumer):
        config.actor_rollout_ref.rollout.drafter.speculative_algorithm = "DSV4_DSPARK"
    consumer.actor_rollout_ref.rollout.drafter.training.prepared_cache_dir = str(tmp_path / "dsv4_prepared")
    consumer.actor_rollout_ref.rollout.drafter.training.prepared_metadata = None
    schedule = configure_epoch_pipeline(producer, consumer, [])
    assert schedule.planner.config.alignment == 6


@pytest.mark.parametrize("training_size,expected", [(4, 4), (None, 8)])
def test_dflash2_epoch_uses_backend_block_size(tmp_path, monkeypatch, training_size, expected):
    producer, consumer, _ = setup(tmp_path, monkeypatch, budget=32, response="abcdefgh")
    draft = tmp_path / "dflash2"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps({"block_size": 8}))
    drafter = consumer.actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = "DFLASH2"
    drafter.model_path = str(draft)
    drafter.training.dflash2_block_size = training_size
    drafter.training.prepared_metadata = None
    drafter.training.prepared_cache_dir = str(tmp_path / "dflash2_prepared")
    drafter.training.prepare_token_config = {}
    schedule = configure_epoch_pipeline(producer, consumer, [])
    assert schedule.planner.config.alignment == expected
    assert schedule.recipe["context_limit"] == 32
    assert producer.actor_rollout_ref.rollout.drafter.training._epoch_pipeline.batch_config.alignment == expected
    options = schedule.dataset.metadata["preprocessing"]["token_config"]
    assert options["response_block_size"] == expected
    assert options["min_response_feature_rows"] == expected
    from verl_speco.data.prepare_policy import resolve_dflash2_block_size

    assert resolve_dflash2_block_size(drafter.training, 8) == expected
    from verl_speco.standalone_tq_producer import _minimum_response_feature_rows

    assert _minimum_response_feature_rows({
        "speculative_algorithm": "DFLASH2", "dflash2_block_size": expected,
    }) == expected


def test_epoch_pipeline_identity_tracks_each_plan(tmp_path, monkeypatch):
    import hashlib
    from dataclasses import asdict

    _, _, pipeline = setup(tmp_path, monkeypatch)
    planner = pipeline.planner
    base = hashlib.sha256(json.dumps({
        "planner": planner.version,
        "dataset": planner.dataset_fingerprint,
        "config": asdict(planner.config),
        "replicas": planner.num_replicas,
        "total_steps": planner.total_optimizer_steps(),
        "epoch_plan_fingerprints": [
            planner.plan_epoch(epoch).fingerprint
            for epoch in range(planner.config.num_epochs)
        ],
    }, sort_keys=True).encode()).hexdigest()
    expected = hashlib.sha256(json.dumps({
        "base": base, "local_batch_policy": 2, "in_order": pipeline.in_order,
    }, sort_keys=True).encode()).hexdigest()
    assert pipeline.identity == expected
    completed = set(range(pipeline.offsets[1]))
    metadata = {"training_plan": {"epoch_pipeline_identity": expected}, "optimizer_step": 1}
    remaining = list(pipeline.publications(completed, metadata))
    assert {sequence for sequence, _ in remaining} == set(range(pipeline.offsets[1], pipeline.offsets[-1]))


def test_resume_rejects_changed_batch_plan_with_same_steps(tmp_path, monkeypatch):
    from verl_speco.data.epoch_batching import EpochBatchPlanner
    from verl_speco.trainer.scheduler.epoch_pipeline import EpochReferencePipeline

    _, _, original = setup(tmp_path, monkeypatch, budget=6, in_order=False, count=8)
    completed = set(range(original.offsets[1]))
    metadata = {
        "training_plan": {"epoch_pipeline_identity": original.identity},
        "optimizer_step": 1,
    }
    original_pack = EpochBatchPlanner._pack

    def reordered(self, indices, rotation):
        packed = original_pack(self, indices, rotation)
        if packed is None:
            return None
        assignments, tokens = packed
        return tuple(reversed(assignments)), tuple(reversed(tokens))

    monkeypatch.setattr(EpochBatchPlanner, "_pack", reordered)
    changed = EpochReferencePipeline(original.recipe)
    assert len(changed.batches) == len(original.batches)
    assert changed.batches[0].assignments != original.batches[0].assignments
    assert changed.identity != original.identity
    with pytest.raises(ValueError, match="different dataset or schedule"):
        next(changed.publications(completed, metadata))


def test_pipeline_constructs_each_epoch_plan_once(tmp_path, monkeypatch):
    from verl_speco.data.epoch_batching import EpochBatchPlanner
    from verl_speco.trainer.scheduler.epoch_pipeline import EpochReferencePipeline

    _, _, original = setup(tmp_path, monkeypatch)
    plan_epoch = EpochBatchPlanner.plan_epoch
    calls = []

    def counted(self, epoch):
        calls.append(epoch)
        return plan_epoch(self, epoch)

    monkeypatch.setattr(EpochBatchPlanner, "plan_epoch", counted)
    pipeline = EpochReferencePipeline(original.recipe)
    assert calls == list(range(pipeline.planner.config.num_epochs))
    assert pipeline.identity == original.identity
