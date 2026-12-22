# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compact prepared-data index and on-demand record access, without tokenization."""

import hashlib
import json
from pathlib import Path


class PreparedRequestReader:
    """Read embedded requests or resolve early saved-data indices via the manifest."""

    def __init__(self, saved_hidden_root=None):
        self.root = Path(saved_hidden_root) if saved_hidden_root else None
        self.offsets = None

    def __call__(self, sample):
        request = sample.get("request")
        if request is not None:
            return request
        if self.root is None:
            raise ValueError(
                "Saved hidden source path is required for an older prepared record"
            )
        manifest = self.root / "manifest.jsonl"
        if self.offsets is None:
            self.offsets = []
            with manifest.open("rb") as stream:
                offset = 0
                for line in stream:
                    self.offsets.append(offset)
                    offset += len(line)
        with manifest.open("rb") as stream:
            stream.seek(self.offsets[sample["manifest_line"] - 1])
            row = json.loads(stream.readline())
        request = row["request"]
        digest = hashlib.sha256(
            json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            row["sample_id"] != sample["sample_id"]
            or digest != sample["request_sha256"]
        ):
            raise ValueError("Saved manifest changed after preparation")
        return request


def _sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


class PreparedDataset:
    def __init__(
        self,
        directory,
        *,
        expected_preprocessing=None,
        expected_source_fingerprint=None,
        verify_payload=False,
    ):
        self.root = Path(directory).resolve(strict=True)
        self.metadata = json.loads(
            (self.root / "metadata.json").read_text(encoding="utf-8")
        )
        meta = self.metadata
        if (
            meta.get("format") != "speco_prepared_data"
            or meta.get("schema_version") != 2
        ):
            raise ValueError("Expected prepared directory schema_version=2")
        if meta.get("length_basis") not in {
            "saved_feature_positions",
            "prepared_feature_positions",
        }:
            raise ValueError("Unknown prepared length basis")
        if (
            expected_preprocessing is not None
            and meta.get("preprocessing") != expected_preprocessing
        ):
            raise ValueError("Prepared preprocessing is incompatible")
        if (
            expected_source_fingerprint is not None
            and meta.get("source_fingerprint") != expected_source_fingerprint
        ):
            raise ValueError("Prepared source fingerprint is incompatible")
        for name in ("samples.jsonl", "index.jsonl"):
            path = self.root / name
            info = meta["files"][name]
            if path.is_symlink() or path.stat().st_size != info["bytes"]:
                raise ValueError(f"Prepared file size changed: {name}")
            if (verify_payload or name == "index.jsonl") and _sha(path) != info[
                "sha256"
            ]:
                raise ValueError(f"Prepared file checksum mismatch: {name}")
        self.entries = []
        seen, offset = set(), 0
        with (self.root / "index.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                entry = json.loads(line)
                if (
                    not isinstance(entry["sample_id"], str)
                    or not entry["sample_id"]
                    or entry["sample_id"] in seen
                ):
                    raise ValueError("Invalid or duplicate prepared sample ID")
                for key in ("context_length", "size"):
                    if type(entry[key]) is not int or entry[key] <= 0:
                        raise ValueError(f"Invalid prepared {key}")
                if type(entry["offset"]) is not int or entry["offset"] != offset:
                    raise ValueError("Prepared offsets must be contiguous byte ranges")
                if (
                    not isinstance(entry["supervised_tokens"], (int, float))
                    or int(entry["supervised_tokens"]) != entry["supervised_tokens"]
                    or not 0 < entry["supervised_tokens"] <= entry["context_length"]
                ):
                    raise ValueError("Invalid prepared supervision count")
                offset += entry["size"]
                seen.add(entry["sample_id"])
                self.entries.append(entry)
        if (
            not self.entries
            or len(self.entries) != meta["num_samples"]
            or offset != meta["files"]["samples.jsonl"]["bytes"]
        ):
            raise ValueError("Prepared index coverage/count mismatch")
        for field, key in (
            ("context_tokens", "context_length"),
            ("supervised_tokens", "supervised_tokens"),
        ):
            if sum(e[key] for e in self.entries) != meta[field]:
                raise ValueError(f"Prepared {field} mismatch")
        # Earlier v2 indices have no per-record hash; verify their payload once.
        if (
            not verify_payload
            and any("record_sha256" not in e for e in self.entries)
            and _sha(self.root / "samples.jsonl")
            != meta["files"]["samples.jsonl"]["sha256"]
        ):
            raise ValueError("Prepared samples checksum mismatch")

    def __len__(self):
        return len(self.entries)

    @property
    def lengths(self):
        return tuple(entry["context_length"] for entry in self.entries)

    @property
    def fingerprint(self):
        # Includes the index and requests, not just the original source identity.
        return hashlib.sha256(
            json.dumps(self.metadata, sort_keys=True).encode()
        ).hexdigest()

    def __getitem__(self, index):
        entry = self.entries[index]
        with (self.root / "samples.jsonl").open("rb") as stream:
            stream.seek(entry["offset"])
            raw = stream.read(entry["size"])
        if len(raw) != entry["size"] or not raw.endswith(b"\n"):
            raise ValueError("Prepared record is truncated")
        if (
            "record_sha256" in entry
            and hashlib.sha256(raw).hexdigest() != entry["record_sha256"]
        ):
            raise ValueError("Prepared record checksum mismatch")
        sample = json.loads(raw)
        for key in ("sample_id", "context_length", "supervised_tokens"):
            if sample[key] != entry[key]:
                raise ValueError(f"Prepared record/index mismatch: {key}")
        if "request" in sample:
            request = sample["request"]
            positions = request["feature_positions"]
            if (
                "record_sha256" not in entry
                and hashlib.sha256(
                    json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest()
                != sample["request_sha256"]
            ):
                raise ValueError("Prepared request integrity/length mismatch")
            if len(positions) != entry["context_length"]:
                raise ValueError("Prepared request integrity/length mismatch")
            if (
                sum(request["loss_mask"][p] for p in positions)
                != entry["supervised_tokens"]
            ):
                raise ValueError("Prepared request supervision mismatch")
        return sample
