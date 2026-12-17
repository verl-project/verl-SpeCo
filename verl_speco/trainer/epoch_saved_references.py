# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Persistent saved-reference lookup, including early v2 metadata directories."""

from pathlib import Path

from verl_speco.data.prepared_dataset import PreparedRequestReader
from verl_speco.trainer.standalone_data import ReadyEntry
from verl_speco.transport.drafter_sample_protocol import (
    PROTOCOL_SCHEMA_VERSION,
    SampleMetadata,
    make_reference_tag,
    make_sample_key,
)


class SavedEpochReferences:
    def __init__(self, root, dataset, contract, run_id):
        self.root, self.dataset, self.contract, self.run_id = (
            Path(root),
            dataset,
            contract,
            run_id,
        )
        self.indices = {
            entry["sample_id"]: i for i, entry in enumerate(dataset.entries)
        }
        self.read_request = PreparedRequestReader(root)

    def __call__(self, sample, epoch):
        path = self.root / sample["path"]
        if "feature_size" in sample:
            stat = path.stat()
            if (
                stat.st_size != sample["feature_size"]
                or stat.st_mtime_ns != sample["feature_mtime_ns"]
            ):
                raise ValueError("Saved hidden feature changed after preparation")
        request = self.read_request(sample)
        meta = SampleMetadata(
            PROTOCOL_SCHEMA_VERSION,
            self.run_id,
            sample["sample_id"],
            epoch * len(self.dataset) + self.indices[sample["sample_id"]],
        )
        tag = make_reference_tag(
            meta, path=str(path), request=request, feature_contract=self.contract
        )
        return ReadyEntry(make_sample_key(meta), tag)
