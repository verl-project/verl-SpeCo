# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Initialization effects for shared prepared epoch data."""

import hashlib
import json
from pathlib import Path

from verl_speco.data.prepare import _digest, _file_digest
from verl_speco.data.prepare_cli import run_preparation
from verl_speco.data.prepare_policy import normalize_prepare_options

# Keep the shared entry available under the existing adapter name.
prepare_data = run_preparation


def ensure_prepared(config, *, rank):
    """One writer prepares; callers synchronize before opening the directory."""
    training = config.actor_rollout_ref.rollout.drafter.training
    if training.get("prepared_metadata"):
        return str(Path(training.prepared_metadata).resolve())
    source = Path(training.feature_store.path).resolve(strict=True)
    mode = "saved_hidden" if source.is_dir() else "online"
    drafter = config.actor_rollout_ref.rollout.drafter
    algorithm = str(drafter.get("speculative_algorithm", "DSPARK"))
    options = normalize_prepare_options(
        training.get("prepare_token_config"),
        algorithm=algorithm,
        block_size=training.get(f"{algorithm.lower()}_block_size"),
    )
    files = (
        [source / "metadata.json", source / "manifest.jsonl"]
        if source.is_dir()
        else [source]
    )
    identity = {
        "prepare_policy": "right_truncate_and_filter_v1",
        "source": str(source),
        "content": [_file_digest(p) for p in files],
        "options": options,
        "mode": mode,
        "tokenizer": str(
            training.get("prepare_tokenizer_path")
            or config.actor_rollout_ref.model.path
        ),
    }
    if mode == "saved_hidden":
        digest = hashlib.sha256()
        with (source / "manifest.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    name = json.loads(line)["path"]
                    stat = (source / name).stat()
                    digest.update(
                        json.dumps([name, stat.st_size, stat.st_mtime_ns]).encode()
                    )
        identity["feature_files"] = digest.hexdigest()
    if mode == "online":
        identity["parser_strict_roles"] = bool(
            training.get("prepare_parser_strict_roles", False)
        )
    tokenizer = None
    if mode == "online":
        from transformers import AutoTokenizer

        from verl_speco.data.prepare import tokenizer_fingerprint

        tokenizer = AutoTokenizer.from_pretrained(
            identity["tokenizer"],
            trust_remote_code=bool(training.get("prepare_trust_remote_code", False)),
        )
        identity["tokenizer_fingerprint"] = tokenizer_fingerprint(tokenizer)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = Path(
        training.get("prepared_cache_dir") or source.parent / f"{source.stem}_prepared"
    ).resolve()
    if rank == 0:
        from filelock import FileLock

        from verl_speco.data.prepared_dataset import PreparedDataset

        cache.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(cache) + ".lock"):
            if cache.exists():
                existing = PreparedDataset(cache)
                if existing.metadata.get(
                    "auto_prepare_identity"
                ) != digest and not _matches_source(
                    existing,
                    source,
                    mode,
                    tokenizer,
                    options,
                    identity.get("parser_strict_roles", False),
                ):
                    raise ValueError(
                        f"Prepared directory {cache} belongs to different data or settings; "
                        "choose another prepared_cache_dir or remove it before preparing again"
                    )
            else:
                prepare_data(
                    source,
                    cache,
                    mode=mode,
                    algorithm=algorithm,
                    block_size=training.get(f"{algorithm.lower()}_block_size"),
                    auto_prepare_identity=digest,
                    tokenizer=tokenizer,
                    token_config=options or None,
                    parser_strict_roles=bool(
                        training.get("prepare_parser_strict_roles", False)
                    ),
                    tokenizer_path=identity["tokenizer"] if mode == "online" else None,
                    num_workers=int(training.get("prepare_num_workers", 8))
                    if mode == "online"
                    else 1,
                    trust_remote_code=bool(
                        training.get("prepare_trust_remote_code", False)
                    ),
                )
    return str(cache)


def _matches_source(dataset, source, mode, tokenizer, options, parser_strict_roles):
    """Reuse compatible prepared data after checking its preprocessing settings."""
    from verl_speco.data.prepare import tokenizer_fingerprint

    meta = dataset.metadata
    if meta.get("source_mode", "saved_hidden") != mode:
        return False
    recorded_options = meta["preprocessing"].get("token_config")
    if recorded_options != options:
        return False
    if mode == "online":
        if (
            meta["preprocessing"].get("parser_strict_roles", False)
            != parser_strict_roles
        ):
            return False
        settings = {
            "token_config": recorded_options,
            "parser_strict_roles": meta["preprocessing"].get(
                "parser_strict_roles", False
            ),
            "tokenizer_fingerprint": tokenizer_fingerprint(tokenizer),
            "boundary_mode": "local_tokenizer",
        }
        expected = _digest(
            {"source_sha256": _file_digest(source), "preprocessing": settings}
        )
    else:
        files = []
        for index in range(len(dataset)):
            name = dataset[index]["path"]
            try:
                stat = (source / name).stat()
            except FileNotFoundError:
                return False
            files.append([name, stat.st_size, stat.st_mtime_ns])
        expected = _digest(
            {
                "metadata": _file_digest(source / "metadata.json"),
                "manifest": _file_digest(source / "manifest.jsonl"),
                "files": files,
                "token_config": recorded_options,
            }
        )
    return meta["source_fingerprint"] == expected
