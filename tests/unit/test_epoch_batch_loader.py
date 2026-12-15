# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import json
from pathlib import Path

import pytest
import torch
from test_standalone_batch_prepare import _contract, _sample

from verl_speco.data.epoch_batching import EpochBatchConfig, EpochBatchPlanner, epoch_context_limit
from verl_speco.data.prepare import prepare_data
from verl_speco.data.prepared_dataset import PreparedDataset
from verl_speco.trainer.reference_feature_store import ReferenceFeatureStore
from verl_speco.trainer.standalone_batch_prepare import prepare_standalone_cpu_batch
from verl_speco.trainer.standalone_data import ReadyEntry
from verl_speco.transport.drafter_sample_protocol import SampleMetadata, make_sample_key


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH", "DFLASH2"])
def test_epoch_assignments_use_existing_packer_and_preserve_supervision(
    tmp_path, streaming, algorithm
):
    contract = _contract(algorithm)
    tags = [
        _sample(tmp_path, contract, length=n, index=i)[0]
        for i, n in enumerate((5, 3, 7, 4, 6))
    ]
    marker = {"format": "standalone_raw_hidden", "schema_version": 1}
    (tmp_path / "metadata.json").write_text(json.dumps(marker))
    rows = [
        {
            **marker,
            "sample_id": str(i),
            "path": Path(tag["hidden_states_path"]).name,
            "sequence_length": len(tag["request"]["feature_positions"]),
            "num_tokens": sum(tag["request"]["loss_mask"]),
            "request": tag["request"],
            "feature_contract": tag["feature_contract"],
        }
        for i, tag in enumerate(tags)
    ]
    (tmp_path / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    output = tmp_path / "prepared"
    prepare_data(tmp_path, output)
    dataset = PreparedDataset(output)
    store = ReferenceFeatureStore({"run_id": "run", "reference_lifetime": "persistent"})
    store.connect()
    config = EpochBatchConfig(2, 20, alignment=4)
    planner = EpochBatchPlanner(dataset.lengths, config, num_replicas=2, dataset_fingerprint=dataset.fingerprint)
    for epoch in range(2):
        plan = planner.plan_epoch(epoch)
        for batch_plan in plan.batches:
            for rank, indices in enumerate(batch_plan.assignments):
                seen = []

                def resolve(sample, current_epoch, seen=seen):
                    seen.append((sample["sample_id"], current_epoch))
                    tag = tags[int(sample["sample_id"])]
                    return ReadyEntry(
                        make_sample_key(SampleMetadata.from_dict(tag)), tag
                    )

                entries = [resolve(dataset[i], epoch) for i in indices]
                entries = [ReadyEntry(e.key, {**e.tag, "epoch_context_limit": epoch_context_limit(config)}) for e in entries]
                actual = store.prepare_batch(entries, max_window=None, packing=True,
                    block_size=4, max_packed_len=20, pin_memory=False, streaming=streaming)
                expected = prepare_standalone_cpu_batch(
                    [tags[i] for i in indices],
                    contract,
                    max_window=None,
                    packing=True,
                    block_size=4,
                    max_packed_len=20,
                    pin_memory=False,
                    streaming=streaming,
                )
                assert seen == [(str(i), epoch) for i in indices]
                for key, value in expected.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(actual[key], value)
                    else:
                        assert actual[key] == value
                assert actual["input_ids"].shape == (1, batch_plan.packed_tokens[rank])
                assert actual["input_ids"].numel() <= 20
                assert actual["loss_mask"].sum() == sum(
                    rows[i]["num_tokens"] for i in indices
                )
                assert torch.all(actual["loss_mask"][actual["document_ids"] < 0] == 0)
    assert all(Path(tag["hidden_states_path"]).is_file() for tag in tags)


def test_early_v2_saved_index_reads_manifest_request_without_tokenizer(tmp_path):
    from verl_speco.data.prepare import _digest
    from verl_speco.trainer.epoch_saved_references import SavedEpochReferences

    tag, _ = _sample(tmp_path, _contract(), length=5)
    (tmp_path / "manifest.jsonl").write_text(
        json.dumps({"sample_id": "0", "request": tag["request"]}) + "\n"
    )

    class Dataset:
        def __init__(self):
            self.entries = [{"sample_id": "0"}]

        def __len__(self):
            return 1

    sample = {
        "sample_id": "0",
        "path": Path(tag["hidden_states_path"]).name,
        "manifest_line": 1,
        "request_sha256": _digest(tag["request"]),
    }
    resolver = SavedEpochReferences(tmp_path, Dataset(), tag["feature_contract"], "run")
    result = resolver(sample, 1)
    assert result.tag["request"] == tag["request"]
    assert result.tag["sequence_no"] == 1


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("positions", [None, [0, 2, 4, 6, 8]])
def test_epoch_right_truncation_keeps_aligned_prefix_and_source_file(
    tmp_path, streaming, positions
):
    contract = _contract("DSPARK")
    tag, hidden = _sample(tmp_path, contract, length=9, positions=positions)
    marker = {"format": "standalone_raw_hidden", "schema_version": 1}
    (tmp_path / "metadata.json").write_text(json.dumps(marker))
    row = {
        **marker,
        "sample_id": "0",
        "path": Path(tag["hidden_states_path"]).name,
        "sequence_length": len(tag["request"]["feature_positions"]),
        "num_tokens": sum(tag["request"]["loss_mask"]),
        "request": tag["request"],
        "feature_contract": tag["feature_contract"],
    }
    (tmp_path / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    prepare_data(tmp_path, tmp_path / "prepared")
    dataset = PreparedDataset(tmp_path / "prepared")
    store = ReferenceFeatureStore({"run_id": "run", "reference_lifetime": "persistent"})
    store.connect()
    with pytest.warns(UserWarning, match="Right-truncating"):
        config = EpochBatchConfig(1, 6, alignment=4)
        planner = EpochBatchPlanner(dataset.lengths, config, num_replicas=1, dataset_fingerprint=dataset.fingerprint)
    plan = planner.plan_epoch(0).batches[0]
    assert plan.packed_tokens == (4,)
    entry = ReadyEntry(make_sample_key(SampleMetadata.from_dict(tag)),
                       {**tag, "epoch_context_limit": epoch_context_limit(config)})
    result = store.prepare_batch([entry], max_window=None, packing=True, block_size=4,
                                 max_packed_len=6, pin_memory=False, streaming=streaming)
    selected = tag["request"]["feature_positions"][:4]
    assert result["input_ids"].tolist() == [selected]
    assert result["loss_mask"].tolist() == [[0.0, 1.0, 1.0, 1.0]]
    assert result["position_ids"].tolist() == [[0, 1, 2, 3]]
    torch.testing.assert_close(
        result["hidden_states"].float(), hidden[selected, :2].reshape(1, 4, -1).float()
    )
    torch.testing.assert_close(
        result["target_last_hidden_states"].float(),
        hidden[selected, -1].unsqueeze(0).float(),
    )
    assert dataset.lengths == (len(tag["request"]["feature_positions"]),)
    assert Path(tag["hidden_states_path"]).exists()


def test_owned_anchor_scan_respects_right_prefix(tmp_path):
    from verl_speco.trainer.standalone_batch_prepare import scan_owned_anchor_inputs

    contract = _contract("DSPARK")
    tag, _ = _sample(tmp_path, contract, length=9)
    tag["epoch_context_limit"] = 4
    scan = scan_owned_anchor_inputs(tag, contract)
    assert scan["input_ids"].tolist() == [[0, 1, 2, 3]]
    assert scan["feature_window"] == (0, 4)
    assert scan["supervised_tokens"] == 3
