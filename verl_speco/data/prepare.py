#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Prepare online text or index saved raw hidden datasets without loading tensors.

Usage: python tools/prepare_data.py DATASET --output prepared
       python tools/prepare_data.py DATASET --output prepared --check
       python tools/prepare_data.py responses.jsonl --mode online --tokenizer MODEL --output prepared

Lengths describe the saved feature window, not a subsequently truncated training
window. Consumers must reject incompatible window settings or derive new lengths.
This command does not change the dataset or create a batch/shuffle plan.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import stat
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path


def _progress(iterable, *, desc, total=None, unit="sample", weight=None):
    """Render only in the coordinator; advance after each item is consumed."""
    from tqdm import tqdm

    with tqdm(
        total=total,
        desc=desc,
        unit=unit,
        unit_scale=unit == "B",
        dynamic_ncols=True,
        mininterval=1.0,
        bar_format="{l_bar}{bar:30}{r_bar}",
        ascii=True,
    ) as bar:
        for item in iterable:
            yield item
            bar.update(weight(item) if weight is not None else 1)


def _scan_online_source(source):
    """Fingerprint the source and obtain a progress total in one pass."""
    from verl_speco.producer.input_reader import (
        DEFAULT_MAX_JSON_ARRAY_BYTES,
        _load_json_array,
        detect_input_format,
    )

    kind = detect_input_format(source)
    if kind == "parquet":
        from pyarrow.parquet import ParquetFile

        return _file_digest(source), ParquetFile(source).metadata.num_rows
    if kind == "json_array":
        return _file_digest(source), len(
            _load_json_array(source, DEFAULT_MAX_JSON_ARRAY_BYTES)
        )
    digest = hashlib.sha256()
    count = 0
    with source.open("rb") as stream:
        for line in _progress(
            stream,
            desc="Scan input records",
            total=source.stat().st_size,
            unit="B",
            weight=len,
        ):
            digest.update(line)
            count += bool(line.strip())
    return digest.hexdigest(), count


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _file_digest(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


class _SampleWriter:
    """Stream requests and byte-offset entries without retaining token arrays."""

    def __init__(self, directory):
        self.samples = (directory / "samples.jsonl").open("wb")
        self.index = (directory / "index.jsonl").open("wb")
        self.count = 0
        self.hashes = {
            "samples.jsonl": hashlib.sha256(),
            "index.jsonl": hashlib.sha256(),
        }
        self.totals = {"context_length": 0, "supervised_tokens": 0}

    def append(self, sample):
        payload = (
            json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        entry = {
            key: sample[key]
            for key in ("sample_id", "context_length", "supervised_tokens")
        }
        entry.update(
            offset=self.samples.tell(),
            size=len(payload),
            record_sha256=hashlib.sha256(payload).hexdigest(),
        )
        self.samples.write(payload)
        index_payload = (
            json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        self.index.write(index_payload)
        self.hashes["samples.jsonl"].update(payload)
        self.hashes["index.jsonl"].update(index_payload)
        self.count += 1
        for key in self.totals:
            self.totals[key] += sample[key]

    def extend(self, samples):
        for sample in samples:
            self.append(sample)

    def __len__(self):
        return self.count

    def close(self):
        for stream in (self.samples, self.index):
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()


def _total(samples, key):
    return (
        samples.totals[key]
        if isinstance(samples, _SampleWriter)
        else sum(s[key] for s in samples)
    )


_worker_tokenizer = None
_worker_config = None


def _init_worker(tokenizer_path, trust_remote_code, config):
    global _worker_tokenizer, _worker_config
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(1)
    _worker_tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, trust_remote_code=trust_remote_code
    )
    _worker_config = config


def _prepare_record(record, tokenizer, config):
    from verl_speco.producer.input_reader import SampleFilteredError, tokenize_record

    try:
        request = tokenize_record(record, tokenizer, config)
    except SampleFilteredError:
        return None
    values = {
        name: getattr(request, name).tolist()
        for name in (
            "input_ids",
            "loss_mask",
            "position_ids",
            "feature_positions",
            "draft_position_ids",
        )
    }
    values["vllm_prompt_token_ids"] = request.prompt_token_ids
    values["source_metadata"] = request.source_metadata
    return {
        "sample_id": record.sample_id,
        "sequence_no": record.sequence_no,
        "context_length": len(values["feature_positions"]),
        "supervised_tokens": sum(
            values["loss_mask"][p] for p in values["feature_positions"]
        ),
        "request_sha256": _digest(values),
        "request": values,
    }


def _worker_batch(records):
    return [
        _prepare_record(record, _worker_tokenizer, _worker_config) for record in records
    ]


def _ordered_parallel_records(
    records, *, num_workers, tokenizer_path, trust_remote_code, config
):
    """Bound pending work to two chunks per worker; consume in source order."""
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(tokenizer_path, trust_remote_code, config),
    ) as pool:
        pending = deque()
        chunk = []
        try:
            for record in records:
                chunk.append(record)
                if len(chunk) == 32:
                    pending.append(pool.submit(_worker_batch, chunk))
                    chunk = []
                    if len(pending) >= 2 * num_workers:
                        yield from pending.popleft().result()
            if chunk:
                pending.append(pool.submit(_worker_batch, chunk))
            while pending:
                yield from pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def tokenizer_fingerprint(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    vocabulary = backend.to_str() if backend is not None else tokenizer.get_vocab()
    return _digest(
        {
            "class": type(tokenizer).__name__,
            "vocabulary": vocabulary,
            "chat_template": getattr(tokenizer, "chat_template", None),
            "special_tokens_map": getattr(tokenizer, "special_tokens_map", {}),
            "model_max_length": getattr(tokenizer, "model_max_length", None),
            "padding_side": getattr(tokenizer, "padding_side", None),
            "truncation_side": getattr(tokenizer, "truncation_side", None),
        }
    )


def build_online_index(
    dataset,
    *,
    tokenizer,
    token_config=None,
    parser_strict_roles=False,
    num_workers=1,
    tokenizer_path=None,
    trust_remote_code=False,
    sample_writer=None,
):
    """Prepare complete text for online feature extraction using Producer parsing.

    A response must already exist: target-generated responses have unknown lengths
    until generation completes. No hidden states or running service are required.
    """
    from verl_speco.producer.input_reader import iter_input_records

    if type(num_workers) is not int or num_workers < 1:
        raise ValueError("num_workers must be a positive integer")
    if num_workers > 1 and not tokenizer_path:
        raise ValueError(
            "Parallel preparation requires tokenizer_path for worker initialization"
        )

    source = Path(dataset).resolve(strict=True)
    config = dict(token_config or {})
    # Preserve the entire conversation unless explicit Producer window settings
    # are supplied. Persist these settings so a consumer can verify equivalence.
    config.setdefault("prepare_right_truncate", True)
    config.setdefault("preserve_prompt_context", True)
    config.setdefault("response_feature_budget", True)
    tokenizer_identity = tokenizer_fingerprint(tokenizer)
    before, total = _scan_online_source(source)
    samples, seen = sample_writer if sample_writer is not None else [], set()

    def records():
        for record in iter_input_records(
            source, on_error="raise", parser_strict_roles=parser_strict_roles
        ):
            if record.sample_id in seen:
                raise ValueError(f"Duplicate sample_id: {record.sample_id}")
            seen.add(record.sample_id)
            if record.response is None:
                raise ValueError(
                    f"Sample {record.sample_id!r} has no response. Generate responses first; "
                    "prompt lengths cannot define exact training token budgets."
                )
            yield record

    prepared = (
        (_prepare_record(record, tokenizer, config) for record in records())
        if num_workers == 1
        else _ordered_parallel_records(
            records(),
            num_workers=num_workers,
            tokenizer_path=tokenizer_path,
            trust_remote_code=trust_remote_code,
            config=config,
        )
    )
    samples.extend(
        sample
        for sample in _progress(prepared, desc="Prepare online data", total=total)
        if sample is not None
    )
    if not samples:
        raise ValueError("Input contains no training samples")
    if _file_digest(source) != before:
        raise ValueError("Source changed while preparing data")
    settings = {
        "token_config": config,
        "parser_strict_roles": parser_strict_roles,
        "tokenizer_fingerprint": tokenizer_identity,
        "boundary_mode": "local_tokenizer",
    }
    return {
        "format": "speco_prepared_data",
        "schema_version": 1,
        "source_mode": "online",
        "length_basis": "prepared_feature_positions",
        "preprocessing": settings,
        "source_fingerprint": _digest(
            {"source_sha256": before, "preprocessing": settings}
        ),
        "num_samples": len(samples),
        "context_tokens": _total(samples, "context_length"),
        "supervised_tokens": _total(samples, "supervised_tokens"),
        "samples": samples,
    }


def select_saved_training_request(request, config):
    """Use the Producer window builder while preserving saved supervision/positions."""
    from verl_speco.producer.input_reader import _build_tokenized_request

    mask = request["loss_mask"]
    selected = _build_tokenized_request(
        sequence_no=0,
        sample_id="saved_hidden",
        prompt_length=next((i for i, v in enumerate(mask) if v > 0), len(mask)),
        full_ids=request["input_ids"],
        source_metadata=request.get("source_metadata", {}),
        config=config,
        vllm_prompt_token_ids=request.get(
            "vllm_prompt_token_ids", request["input_ids"]
        ),
    ).feature_positions.tolist()
    if (
        config.get("prepare_right_truncate", False)
        and int(config.get("max_sequence_length", 0) or 0) > 0
    ):
        available = set(request["feature_positions"])
        selected = [p for p in selected if p in available]
        minimum = max(1, int(config.get("min_supervised_tokens", 1) or 0))
        if sum(mask[p] for p in selected) < minimum:
            from verl_speco.producer.input_reader import SampleFilteredError

            raise SampleFilteredError("Insufficient supervision in saved prefix")
    if not set(selected).issubset(request["feature_positions"]):
        raise ValueError(
            "Requested training window is not covered by saved hidden features"
        )
    minimum_rows = int(config.get("min_feature_rows", 1))
    response_block = int(config.get("response_block_size", 0) or 0)
    if len(selected) < minimum_rows or (
        response_block and len(selected) <= response_block
    ):
        from verl_speco.producer.input_reader import SampleFilteredError

        raise SampleFilteredError("Saved training window has too few feature rows")
    minimum = max(
        1,
        int(config.get("min_supervised_tokens", 1) or 0),
        int(config.get("min_response_feature_rows", 1)),
    )
    if sum(mask[p] for p in selected) < minimum:
        from verl_speco.producer.input_reader import SampleFilteredError

        raise SampleFilteredError("Insufficient supervision in saved training window")
    positions = request["position_ids"]
    return {
        **request,
        "feature_positions": selected,
        "draft_position_ids": [positions[p] + 1 for p in selected],
    }


def build_index(dataset, *, sample_writer=None, token_config=None):
    """Validate metadata and return a portable, deterministic sample index."""
    from verl_speco.producer.input_reader import SampleFilteredError

    if token_config is not None:
        token_config = {"prepare_right_truncate": True, **token_config}
    root = Path(dataset).resolve(strict=True)
    metadata_bytes = (root / "metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes)
    if (
        metadata.get("format") != "standalone_raw_hidden"
        or metadata.get("schema_version") != 1
    ):
        raise ValueError("Expected standalone_raw_hidden schema_version=1")
    manifest_hash = hashlib.sha256()
    samples, seen, contract = (
        sample_writer if sample_writer is not None else [],
        set(),
        None,
    )
    with (root / "manifest.jsonl").open("rb") as stream:
        for line_no, line in _progress(
            enumerate(stream, 1),
            desc="Prepare saved hidden",
            total=(root / "manifest.jsonl").stat().st_size,
            unit="B",
            weight=lambda item: len(item[1]),
        ):
            manifest_hash.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if (
                row.get("format") != metadata["format"]
                or row.get("schema_version") != 1
            ):
                raise ValueError(f"Manifest format mismatch at line {line_no}")
            sample_id = row["sample_id"]
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                raise ValueError(f"Invalid or duplicate sample_id at line {line_no}")
            seen.add(sample_id)
            name = row["path"]
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or Path(name).suffix != ".safetensors"
            ):
                raise ValueError(f"Invalid feature path at line {line_no}")
            feature = root / name
            try:
                feature_stat = feature.lstat()
            except FileNotFoundError:
                raise ValueError(
                    f"Missing or non-regular feature file: {feature}"
                ) from None
            if not stat.S_ISREG(feature_stat.st_mode):
                raise ValueError(f"Missing or non-regular feature file: {feature}")
            request = row["request"]
            ids, mask = request["input_ids"], request["loss_mask"]
            positions = request["feature_positions"]
            if (
                not isinstance(ids, list)
                or not ids
                or not isinstance(mask, list)
                or len(mask) != len(ids)
            ):
                raise ValueError(f"Invalid token/mask lengths for {sample_id}")
            if any(type(token) is not int or token < 0 for token in ids):
                raise ValueError(f"Invalid token IDs for {sample_id}")
            if any(value not in (0, 1) for value in mask):
                raise ValueError(f"Invalid loss mask for {sample_id}")
            if (
                not isinstance(positions, list)
                or not positions
                or any(type(p) is not int or p < 0 or p >= len(ids) for p in positions)
                or any(a >= b for a, b in pairwise(positions))
            ):
                raise ValueError(f"Invalid feature positions for {sample_id}")
            if row.get("sequence_length") != len(positions) or row.get(
                "num_tokens"
            ) != sum(mask):
                raise ValueError(
                    f"Manifest counts disagree with request for {sample_id}"
                )
            current = row["feature_contract"]
            if not isinstance(current, dict) or not current:
                raise ValueError(f"Missing feature contract for {sample_id}")
            if contract is not None and current != contract:
                raise ValueError("Dataset contains mixed feature contracts")
            contract = current
            if token_config is not None:
                try:
                    request = select_saved_training_request(request, token_config)
                except SampleFilteredError:
                    continue
                positions = request["feature_positions"]
            supervised = sum(mask[p] for p in positions)
            if not supervised:
                continue
            samples.append(
                {
                    "sample_id": sample_id,
                    "manifest_line": line_no,
                    "path": name,
                    "context_length": len(positions),
                    "supervised_tokens": supervised,
                    "request_sha256": _digest(request),
                    "request": request,
                }
            )
    if not samples:
        raise ValueError("Dataset has no committed samples")
    return {
        "format": "speco_prepared_data",
        "schema_version": 1,
        "length_basis": "saved_feature_positions",
        "feature_contract": contract,
        "preprocessing": {
            "token_config": token_config,
            "boundary_mode": "saved_request",
        },
        "source_fingerprint": _digest(
            {
                "metadata": hashlib.sha256(metadata_bytes).hexdigest(),
                "manifest": manifest_hash.hexdigest(),
                "token_config": token_config,
            }
        ),
        "num_samples": len(samples),
        "context_tokens": _total(samples, "context_length"),
        "supervised_tokens": _total(samples, "supervised_tokens"),
        "samples": samples,
    }


def prepare_data(
    dataset,
    output,
    *,
    check=False,
    auto_prepare_identity=None,
    mode="saved_hidden",
    tokenizer=None,
    token_config=None,
    prepare_block_size=None,
    parser_strict_roles=False,
    num_workers=1,
    tokenizer_path=None,
    trust_remote_code=False,
):
    output = Path(output).resolve()
    root = Path(dataset).resolve(strict=True)
    if output == root or output.suffix in {".json", ".jsonl", ".safetensors"}:
        raise ValueError(
            "Output must be a separate prepared directory, not a data file"
        )
    if output.exists() and (not output.is_dir() or output.is_symlink()):
        raise ValueError("Output must be a regular prepared directory")
    if check and not output.is_dir():
        raise ValueError("Prepared directory does not exist")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=output.name + ".prepare-", dir=output.parent
    ) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        writer = _SampleWriter(staged)
        try:
            if mode == "saved_hidden":
                if num_workers != 1:
                    raise ValueError("num_workers only applies to online tokenization")
                metadata = build_index(
                    dataset, sample_writer=writer, token_config=token_config
                )
            elif mode == "online":
                if tokenizer is None:
                    raise ValueError("Online preparation requires a tokenizer")
                metadata = build_online_index(
                    dataset,
                    tokenizer=tokenizer,
                    token_config=token_config,
                    parser_strict_roles=parser_strict_roles,
                    num_workers=num_workers,
                    tokenizer_path=tokenizer_path,
                    trust_remote_code=trust_remote_code,
                    sample_writer=writer,
                )
            else:
                raise ValueError(f"Unknown preparation mode: {mode}")
        finally:
            writer.close()
        metadata.pop("samples")
        if prepare_block_size is not None:
            metadata["preprocessing"]["block_size"] = int(prepare_block_size)
        if auto_prepare_identity is not None:
            metadata["auto_prepare_identity"] = auto_prepare_identity
        elif check and (output / "metadata.json").is_file():
            previous = json.loads(
                (output / "metadata.json").read_text(encoding="utf-8")
            )
            if "auto_prepare_identity" in previous:
                metadata["auto_prepare_identity"] = previous["auto_prepare_identity"]
        metadata["schema_version"] = 2
        metadata["files"] = {
            name: {
                "sha256": writer.hashes[name].hexdigest(),
                "bytes": (staged / name).stat().st_size,
            }
            for name in ("samples.jsonl", "index.jsonl")
        }
        (staged / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists():
            names = {"metadata.json", "samples.jsonl", "index.jsonl"}
            if {p.name for p in output.iterdir()} != names or any(
                (output / name).is_symlink()
                or not (output / name).is_file()
                or _file_digest(output / name)
                != (
                    writer.hashes[name].hexdigest()
                    if name in writer.hashes
                    else _file_digest(staged / name)
                )
                for name in names
            ):
                if (
                    check
                    and mode == "saved_hidden"
                    and {p.name for p in output.iterdir()} == names
                    and not any((output / name).is_symlink() for name in names)
                ):
                    from verl_speco.data.prepared_dataset import PreparedDataset
                    from verl_speco.trainer.epoch_preparation import _matches_source

                    try:
                        existing = PreparedDataset(output, verify_payload=True)
                    except (OSError, ValueError) as exc:
                        raise ValueError(
                            "Prepared metadata is stale or incompatible; choose a new output directory"
                        ) from exc
                    old_block = existing.metadata["preprocessing"].get("block_size")
                    if (
                        old_block is None
                        or prepare_block_size is None
                        or old_block == prepare_block_size
                    ) and _matches_source(
                        existing,
                        root,
                        mode,
                        None,
                        metadata["preprocessing"]["token_config"],
                        False,
                    ):
                        return existing.metadata
                raise ValueError(
                    "Prepared metadata is stale or incompatible; choose a new output directory"
                )
        else:
            # Windows file scanners can briefly hold a just-closed output file.
            for attempt in range(6):
                try:
                    os.rename(staged, output)
                    break
                except PermissionError:
                    if os.name != "nt" or attempt == 5:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        return metadata
