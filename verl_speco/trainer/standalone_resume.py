# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Standalone-only data progress stored beside a drafter checkpoint."""

from __future__ import annotations

from verl_speco.regular_file import regular_file

import gzip
import tempfile
from contextlib import nullcontext
import hashlib
import json
import os
import re
import uuid
import zlib
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import torch

from verl_speco.trainer.feature_store import (
    discover_jsonl_shards,
    is_jsonl_sidecar_name,
)

RESUME_METADATA_NAME = "standalone_resume.json"
CONSUMED_SEQUENCE_NAME = "consumed_sequence_nos.pt"
CONSUMED_GZIP_NAME = "consumed_sequence_nos.i64.gz"
RESUME_SCHEMA_VERSION = 1
_COMPRESSED_SCHEMA_VERSION = 2
_IMMUTABLE_SCHEMA_VERSION = 3
_COMPRESSED_CODEC = "gzip-delta-int64-le-v1"
_MAX_COMPRESSED_ENTRIES = 100_000_000
_MAX_ENCODED_BYTES = 1024**3
_CHUNK_ENTRIES = 131_072
_HASH_FULL_LIMIT_BYTES = 64 * 1024 * 1024
_HASH_CHUNK_BYTES = 64 * 1024
_HASH_SAMPLE_COUNT = 6
JSONL_FINGERPRINT_FORMATS = frozenset({"jsonl_token_replay", "directory"})


def normalize_standalone_training_plan(plan: Any) -> Any:
    """Normalize legacy resume flags and EAGLE step counts in a valid recipe."""
    if not isinstance(plan, dict):
        return plan
    recipe = plan.get("recipe")
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        return plan
    settings = recipe.get("settings")
    if not isinstance(settings, dict):
        return plan
    family = str(plan.get("algorithm", "")).strip().upper()
    legacy_steps = family in {"EAGLE1", "EAGLE2", "EAGLE3"} and isinstance(
        settings.get("ttt_length"), str
    )
    if not legacy_steps and "resume_trainer_state_from_checkpoint" not in settings:
        return plan

    # Validate the original digest before rewriting a legacy recipe. Preserve
    # every other field so unrelated changes still fail identity checks.
    encoded = json.dumps(
        settings, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != recipe.get("sha256"):
        return plan
    settings = dict(settings)
    settings.pop("resume_trainer_state_from_checkpoint", None)
    if legacy_steps:
        from verl_speco.models.eagle_ttt import eagle_ttt_length

        settings["ttt_length"] = eagle_ttt_length(
            settings["ttt_length"], single_step=family != "EAGLE3"
        )
    encoded = json.dumps(
        settings, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return {
        **plan,
        "recipe": {
            **recipe,
            "settings": settings,
            "sha256": hashlib.sha256(encoded).hexdigest(),
        },
    }


def producer_data_recipe(config: Mapping[str, Any]) -> dict[str, Any]:
    """Capture Producer settings that alter selected tokens or sample admission."""
    epoch_identity = config.get("_prepared_epoch_identity")
    if epoch_identity:
        # Prepared requests own their tokens/masks. Their schedule identity
        # includes the dataset, seed, epochs, budget, topology and in_order.
        return {"version": 2, "epoch_pipeline_identity": str(epoch_identity)}
    defaults = {
        "max_sequence_length": 8192,
        "max_feature_length": 512,
        "generation_max_tokens": 511,
        "min_supervised_tokens": 1,
        "on_error": "skip",
        "on_missing_response": "skip",
        "on_truncated_supervision": "keep",
        "parser_strict_roles": False,
    }
    settings = {key: config.get(key, default) for key, default in defaults.items()}
    for key in (
        "max_sequence_length",
        "max_feature_length",
        "generation_max_tokens",
        "min_supervised_tokens",
    ):
        settings[key] = int(settings[key] or 0)
    for key in ("on_error", "on_missing_response", "on_truncated_supervision"):
        settings[key] = str(settings[key] or defaults[key])
    settings["on_missing_response"] = settings["on_missing_response"].lower()
    settings["parser_strict_roles"] = bool(settings["parser_strict_roles"])
    stable_source_ids = config.get("stable_source_ids", False)
    if type(stable_source_ids) is not bool:
        raise ValueError("stable_source_ids must be a boolean")
    if stable_source_ids:
        settings["stable_source_ids"] = True
    if config.get("source_route_wave_samples", 0):
        settings["source_routing"] = {
            "wave_samples": config["source_route_wave_samples"],
            "max_samples": config.get("source_route_max_samples", 64),
            "max_tokens": config.get("source_route_max_tokens", 1048576),
            "max_sequence_tokens": config.get(
                "source_route_max_sequence_tokens", 65536
            ),
            "endpoints": list(config.get("vllm_endpoints") or []),
        }
    settings["render_boundary"] = bool(
        (config.get("render_boundary") or {}).get("enabled", False)
    )
    return {"version": 1, "settings": settings}


def _file_sha256(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(
            f"Input fingerprint requires regular files without symlinks: {path}. Copy with symlinks expanded"
        )
    digest = hashlib.sha256()
    with regular_file(path) as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_cache_content_sha256(directory: str | os.PathLike[str]) -> str:
    """Hash all regular files by relative path and contents, independent of cache location."""
    root = Path(directory)
    symlink_error = "Content-verified model cache requires files and directories without symlinks; copy the HF snapshot with symlinks expanded (cp -rL)"
    if any(path.is_symlink() for path in (root, *root.parents)):
        raise ValueError(symlink_error)
    if not root.is_dir():
        raise ValueError("Content-verified model cache must be a local directory")
    files, directories = [], []

    def fail(error):
        raise error

    for current, children, names in os.walk(root, followlinks=False, onerror=fail):
        current_path = Path(current)
        directories.append((current_path, current_path.stat().st_mtime_ns))
        children.sort()
        for child in children:
            if (current_path / child).is_symlink():
                raise ValueError(symlink_error)
        for name in sorted(names):
            path = current_path / name
            if path.is_symlink():
                raise ValueError(symlink_error)
            if not path.is_file():
                raise ValueError("Model cache contains a non-regular file")
            files.append(path)
            if len(files) > 100_000:
                raise ValueError("Model cache exceeds the file count limit")
    if not (root / "config.json").is_file() or not any(
        path.suffix in {".safetensors", ".bin", ".pt", ".pth"} for path in files
    ):
        raise ValueError("Model cache must contain config.json and model files")
    digest = hashlib.sha256(b"speco-model-cache-v1\0")
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative_name = path.relative_to(root).as_posix().encode("utf-8")
        link_before = path.lstat()
        with regular_file(path) as stream:
            before = os.fstat(stream.fileno())
            digest.update(len(relative_name).to_bytes(8, "big"))
            digest.update(relative_name)
            digest.update(before.st_size.to_bytes(8, "big"))
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            after = os.fstat(stream.fileno())
        link_after, current_stat = path.lstat(), path.stat()

        def signature(item):
            return (
                item.st_dev,
                item.st_ino,
                item.st_size,
                item.st_mtime_ns,
                item.st_ctime_ns,
            )

        # Windows may report different ctime semantics for fstat and stat.
        if (
            signature(before) != signature(after)
            or signature(before)[:4] != signature(current_stat)[:4]
            or signature(link_before) != signature(link_after)
        ):
            raise ValueError("Model cache changed while being fingerprinted")
    if any(path.stat().st_mtime_ns != mtime for path, mtime in directories):
        raise ValueError("Model cache directory changed while being fingerprinted")
    return digest.hexdigest()


def _write_compressed_sequences(values: torch.Tensor, path: Path) -> str:
    """Stream sorted int64 deltas without materializing the full decoded blob."""
    import numpy as np

    if values.numel() > _MAX_COMPRESSED_ENTRIES:
        raise ValueError("Compressed resume progress exceeds the entry limit")
    digest = hashlib.sha256()
    previous = 0
    with path.open("wb") as raw:
        with gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0
        ) as stream:
            for start in range(0, values.numel(), _CHUNK_ENTRIES):
                chunk = (
                    values[start : start + _CHUNK_ENTRIES]
                    .numpy()
                    .astype("<i8", copy=False)
                )
                deltas = np.empty(chunk.size, dtype="<i8")
                deltas[0] = int(chunk[0]) - previous
                np.subtract(chunk[1:], chunk[:-1], out=deltas[1:])
                previous = int(chunk[-1])
                payload = deltas.tobytes()
                digest.update(payload)
                stream.write(payload)
        raw.flush()
        os.fsync(raw.fileno())
    if path.stat().st_size > _MAX_ENCODED_BYTES:
        raise ValueError("Compressed resume progress exceeds the encoded byte limit")
    return digest.hexdigest()


def _validate_compressed_progress(path: Path, metadata: dict[str, Any]) -> int:
    count = metadata.get("consumed_count")
    decoded_bytes = metadata.get("consumed_sequence_decoded_bytes")
    if (
        type(count) is not int
        or count < 0
        or count > _MAX_COMPRESSED_ENTRIES
        or type(decoded_bytes) is not int
        or decoded_bytes != count * 8
    ):
        raise ValueError("Invalid compressed resume progress descriptor")
    if path.is_symlink() or not path.is_file():
        raise ValueError("Compressed resume progress must be a regular file")
    encoded_limit = min(_MAX_ENCODED_BYTES, max(4096, decoded_bytes * 2 + 4096))
    if path.stat().st_size > encoded_limit:
        raise ValueError("Compressed resume progress exceeds the encoded byte limit")
    return count


def _read_compressed_sequences(
    path: Path, metadata: dict[str, Any], *, encoded_snapshot=None
) -> set[int]:
    """Validate checksums, decoded length and strictly increasing int64 values."""
    import numpy as np

    decoded_sha = metadata.get("consumed_sequence_decoded_sha256")
    if (
        not isinstance(decoded_sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", decoded_sha) is None
    ):
        raise ValueError("Invalid compressed resume progress descriptor")
    count = _validate_compressed_progress(path, metadata)
    digest = hashlib.sha256()
    consumed: set[int] = set()
    previous = 0
    seen = 0
    try:
        with (
            (
                regular_file(path)
                if encoded_snapshot is None
                else nullcontext(encoded_snapshot)
            ) as encoded,
            gzip.GzipFile(fileobj=encoded, mode="rb") as stream,
        ):
            while seen < count:
                chunk_count = min(_CHUNK_ENTRIES, count - seen)
                payload = stream.read(chunk_count * 8)
                if len(payload) != chunk_count * 8:
                    raise ValueError("Compressed resume progress is truncated")
                digest.update(payload)
                deltas = np.frombuffer(payload, dtype="<i8")
                if np.any(deltas < 0) or np.any(deltas[1 if seen == 0 else 0 :] == 0):
                    raise ValueError("Invalid compressed resume sequence deltas")
                cumulative = np.cumsum(deltas, dtype=np.int64)
                if (
                    np.any(cumulative < 0)
                    or np.any(np.diff(cumulative) < 0)
                    or int(cumulative[-1]) > (2**63 - 1) - previous
                ):
                    raise ValueError("Compressed resume sequence overflow")
                values = cumulative + previous
                consumed.update(values.tolist())
                previous = int(values[-1])
                seen += chunk_count
            if stream.read(1):
                raise ValueError("Compressed resume progress exceeds decoded size")
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError("Invalid compressed resume progress") from exc
    if digest.hexdigest() != decoded_sha or len(consumed) != count:
        raise ValueError("Compressed resume progress checksum or count mismatch")
    return consumed


def _normalized_feature_store_type(feature_store_type: Any) -> str:
    return (
        feature_store_type.strip().lower()
        if isinstance(feature_store_type, str)
        else ""
    )


def _resume_feature_store_type(
    saved_fingerprint: Any, feature_store_type: str | None
) -> str | None:
    if feature_store_type is not None:
        return feature_store_type
    if (
        isinstance(saved_fingerprint, Mapping)
        and saved_fingerprint.get("format") == "jsonl_token_replay"
    ):
        return "jsonl_token_replay"
    return None


def build_input_fingerprint(
    path: str | os.PathLike[str],
    *,
    include_content_hash: bool = True,
    feature_store_type: str | None = None,
) -> dict[str, Any]:
    input_path = Path(path).resolve()
    normalized_store_type = _normalized_feature_store_type(feature_store_type)
    if input_path.is_dir():
        if normalized_store_type in {"jsonl_token_replay", "jsonl"}:
            jsonl_files = discover_jsonl_shards(input_path, require_shards=True)
            if not jsonl_files:
                raise FileNotFoundError(f"No JSONL file found at {input_path}")
            return {
                "path": str(input_path),
                "format": "jsonl_token_replay",
                "files": {
                    file_path.name: _file_content_fingerprint(file_path)
                    for file_path in jsonl_files
                },
            }
        metadata_path = input_path / "metadata.json"
        manifest_path = input_path / "manifest.jsonl"
        if metadata_path.is_file() and manifest_path.is_file():
            fingerprints = {}
            for name, file_path in (
                ("metadata.json", metadata_path),
                ("manifest.jsonl", manifest_path),
            ):
                fingerprints[name] = _file_sha256(file_path)
            shard_fingerprints: dict[str, dict[str, int]] = {}
            try:
                with regular_file(manifest_path) as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        entry = json.loads(line)
                        shard_name = entry.get("path")
                        if not shard_name:
                            continue
                        shard_stat = (input_path / str(shard_name)).stat()
                        shard_fingerprints[str(shard_name)] = {
                            "size_bytes": int(shard_stat.st_size)
                        }
            except (OSError, ValueError) as exc:
                raise ValueError(
                    f"Cannot fingerprint shard files under {input_path}: {exc}"
                ) from exc
            return {
                "path": str(input_path),
                "format": "standalone_raw_hidden",
                "sampler_version": 1,
                "files": fingerprints,
                "shards": shard_fingerprints,
            }
        jsonl_files = discover_jsonl_shards(input_path, require_shards=False)
        if jsonl_files:
            return {
                "path": str(input_path),
                "format": "jsonl_token_replay",
                "files": {
                    file_path.name: _file_content_fingerprint(file_path)
                    for file_path in jsonl_files
                },
            }
        directory_files = sorted(
            file_path
            for file_path in input_path.rglob("*")
            if file_path.is_file() and not is_jsonl_sidecar_name(file_path.name)
        )
        return {
            "path": str(input_path),
            "format": "directory",
            "files": {
                file_path.relative_to(input_path).as_posix(): _file_content_fingerprint(
                    file_path
                )
                for file_path in directory_files
            },
        }
    from verl_speco.producer.input_reader import detect_input_format

    stat = input_path.stat()
    if normalized_store_type in {
        "jsonl_token_replay",
        "jsonl",
    } and is_jsonl_sidecar_name(input_path.name):
        raise ValueError(
            "A JSONL producer/consumer sidecar cannot be used as training input: "
            f"{input_path}. Pass the training shard instead, or point "
            "feature_store.path at the directory so sidecars are filtered."
        )
    fingerprint = {
        "parser_format": detect_input_format(input_path),
        "path": str(input_path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if include_content_hash:
        if not input_path.is_file():
            raise ValueError(
                f"Standalone resume input must be a regular file: {input_path}"
            )
        fingerprint["sha256"] = _file_sha256(input_path)
        after = input_path.stat()
        if (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(
                "Standalone resume input changed while being fingerprinted"
            )
    return fingerprint


def input_content_identity(fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    """Return a path-independent identity backed by a complete content digest."""
    if not isinstance(fingerprint, Mapping):
        raise ValueError("Standalone input fingerprint is missing")
    digest: object
    if fingerprint.get("format") == "standalone_raw_hidden":
        files = fingerprint.get("files")
        if (
            not isinstance(files, Mapping)
            or set(files) != {"metadata.json", "manifest.jsonl"}
            or any(
                not isinstance(value, str)
                or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in files.values()
            )
        ):
            raise ValueError(
                "Raw hidden input fingerprint requires both manifest checksums"
            )
        digest = hashlib.sha256(
            json.dumps(dict(files), sort_keys=True).encode()
        ).hexdigest()
        identity: dict[str, Any] = {"kind": "raw_hidden", "sha256": digest}
    else:
        digest = fingerprint.get("sha256")
        size = fingerprint.get("size_bytes")
        if type(size) is not int or size < 0:
            raise ValueError("Standalone input fingerprint has invalid size")
        identity = {"kind": "file", "sha256": digest, "size_bytes": size}
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("Standalone input fingerprint requires a SHA-256 digest")
    return identity


def validate_input_identity(identity: Any) -> dict[str, Any]:
    if not isinstance(identity, dict):
        raise ValueError("Standalone input identity is missing")
    kind = identity.get("kind")
    if kind == "file" and set(identity) == {"kind", "sha256", "size_bytes"}:
        reconstructed = input_content_identity(
            {"sha256": identity["sha256"], "size_bytes": identity["size_bytes"]}
        )
    elif kind == "raw_hidden" and set(identity) == {"kind", "sha256"}:
        digest = identity["sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Standalone input identity is malformed")
        reconstructed = dict(identity)
    else:
        raise ValueError("Standalone input identity is malformed")
    if reconstructed != identity:
        raise ValueError("Standalone input identity is malformed")
    return reconstructed


def validate_reference_lease_snapshot(snapshot):
    if (
        not isinstance(snapshot, dict)
        or type(snapshot.get("version")) is not int
        or snapshot["version"] != 1
    ):
        raise ValueError("Invalid reference lease snapshot")
    digest = snapshot.get("sha256")
    payload = {key: value for key, value in snapshot.items() if key != "sha256"}
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    if (
        len(encoded) > 16 * 1024**2
        or not isinstance(digest, str)
        or hashlib.sha256(encoded).hexdigest() != digest
    ):
        raise ValueError("Reference lease snapshot checksum or size differs")
    incarnation = snapshot.get("incarnation")
    if not isinstance(incarnation, str) or not 1 <= len(incarnation) <= 256:
        raise ValueError("Invalid reference lease snapshot incarnation")
    if snapshot.get("drained") is True:
        if set(snapshot) != {"version", "incarnation", "drained", "sha256"}:
            raise ValueError("Invalid drained reference lease snapshot")
        return snapshot
    if (
        set(snapshot)
        != {
            "version",
            "run_id",
            "incarnation",
            "leases",
            "payloads",
            "acknowledgements",
            "sha256",
        }
        or not isinstance(snapshot["run_id"], str)
        or not snapshot["run_id"]
        or any(
            not isinstance(snapshot[key], list)
            for key in ("leases", "payloads", "acknowledgements")
        )
    ):
        raise ValueError("Invalid reference lease snapshot structure")
    owners, phases, ack_counts, lease_keys = {}, {}, {}, {}
    for row in snapshot["leases"]:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or type(row[0]) is not int
            or row[0] < 0
            or row[0] in owners
            or not isinstance(row[1], str)
            or row[1]
            not in {
                "DISPATCH_INTENT",
                "LEASED",
                "MATERIALIZED",
                "RELEASE_INTENT",
                "RELEASED",
            }
            or not isinstance(row[2], str)
        ):
            raise ValueError("Invalid snapshot lease record")
        identity = json.loads(row[2])
        if (
            not isinstance(identity, dict)
            or type(identity.get("owner_count")) is not int
            or not 0 <= identity["owner_count"] <= 65536
            or not isinstance(identity.get("keys"), list)
            or not identity["keys"]
            or any(not isinstance(key, str) or not key for key in identity["keys"])
            or len(set(identity["keys"])) != len(identity["keys"])
            or not isinstance(identity.get("receipt"), str)
            or not identity["receipt"]
        ):
            raise ValueError("Invalid snapshot lease identity")
        owners[row[0]] = identity["owner_count"]
        phases[row[0]], ack_counts[row[0]] = row[1], 0
        lease_keys[row[0]] = set(identity["keys"])
    acknowledgements = set()
    for row in snapshot["acknowledgements"]:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or any(type(value) is not int for value in row)
            or row[0] not in owners
            or phases[row[0]] == "DISPATCH_INTENT"
            or not 0 <= row[1] < owners[row[0]]
            or tuple(row) in acknowledgements
        ):
            raise ValueError("Invalid snapshot acknowledgement")
        acknowledgements.add(tuple(row))
        ack_counts[row[0]] += 1
    if any(
        phases[plan] in {"MATERIALIZED", "RELEASE_INTENT", "RELEASED"}
        and ack_counts[plan] != owners[plan]
        for plan in owners
    ):
        raise ValueError("Snapshot lease is missing owner acknowledgements")
    payloads = set()
    for row in snapshot["payloads"]:
        if (
            not isinstance(row, list)
            or len(row) != 2
            or not isinstance(row[0], str)
            or not row[0]
            or row[0] in payloads
            or not isinstance(row[1], str)
        ):
            raise ValueError("Invalid snapshot payload identity")
        entry = json.loads(row[1])
        if not isinstance(entry, dict) or entry.get("key") != row[0]:
            raise ValueError("Snapshot payload key differs")
        payloads.add(row[0])
    assigned = set()
    for plan, keys in lease_keys.items():
        if phases[plan] != "RELEASED":
            if not keys <= payloads or assigned & keys:
                raise ValueError(
                    "Snapshot lease payload dependencies are missing or duplicated"
                )
            assigned.update(keys)
    return snapshot


def _load_reference_lease_snapshot(checkpoint_dir, digest):
    path = checkpoint_dir / "reference_leases.json"
    limit = 64 * 1024**2
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(
            "Reference lease snapshot is missing or exceeds metadata budget"
        )
    # Bound the read itself: a producer or shared filesystem may change the file
    # after stat(), so the size check alone cannot enforce the metadata budget.
    with regular_file(path) as stream:
        encoded = stream.read(limit + 1)
    if len(encoded) > limit:
        raise ValueError("Reference lease snapshot exceeds metadata budget")
    snapshot = validate_reference_lease_snapshot(json.loads(encoded.decode("utf-8")))
    if snapshot["sha256"] != digest:
        raise ValueError("Reference lease snapshot differs from resume metadata")
    return snapshot


def parse_bool_setting(value: Any, *, default: bool) -> bool:
    """Parse a boolean config value without ``bool("false")`` surprises."""

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"", "null", "none"}:
        return default
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Expected a boolean setting, got {value!r}")


def resolve_resume_trainer_state(training_cfg: Mapping[str, Any]) -> bool:
    """Resolve the current resume option, falling back only for an actual null."""
    setting = training_cfg.get("resume_trainer_state_from_checkpoint")
    if setting is None:
        setting = training_cfg.get("resume_lr_scheduler_from_checkpoint", True)
    return parse_bool_setting(setting, default=False)


def save_standalone_resume(
    checkpoint_path: str | os.PathLike[str],
    consumed_sequence_nos: Iterable[int] | torch.Tensor,
    *,
    optimizer_step: int,
    input_path: str | os.PathLike[str],
    producer_shuffle: dict[str, Any] | None = None,
    training_plan: dict[str, Any] | None = None,
    storage_format: str = "tensor",
    expected_input_identity: Mapping[str, Any] | None = None,
    input_fingerprint_provider: Callable[[], dict[str, Any]] | None = None,
    lease_snapshot_sha256: str | None = None,
    data_progress: dict[str, Any] | None = None,
    loader_config: dict[str, Any] | None = None,
    input_fingerprint: dict[str, Any] | None = None,
) -> None:
    if not isinstance(storage_format, str) or storage_format not in {"tensor", "gzip"}:
        raise ValueError("Standalone resume storage_format must be tensor or gzip")
    if input_fingerprint_provider is not None and expected_input_identity is None:
        raise ValueError(
            "A remote input fingerprint requires a bound Producer identity"
        )

    def checked_input_fingerprint():
        fingerprint = (
            input_fingerprint_provider()
            if input_fingerprint_provider is not None
            else input_fingerprint
            if input_fingerprint is not None
            else build_input_fingerprint(input_path, include_content_hash=True)
        )
        if (
            expected_input_identity is not None
            and input_content_identity(fingerprint) != expected_input_identity
        ):
            raise ValueError(
                "Standalone input changed since training began; checkpoint cannot be published"
            )
        return fingerprint

    if expected_input_identity is not None:
        expected_input_identity = validate_input_identity(expected_input_identity)
        checked_input_fingerprint()
    checkpoint_dir = Path(checkpoint_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if lease_snapshot_sha256 is not None:
        _load_reference_lease_snapshot(checkpoint_dir, lease_snapshot_sha256)
    if isinstance(consumed_sequence_nos, torch.Tensor):
        values = consumed_sequence_nos.detach().to(device="cpu", dtype=torch.int64)
    else:
        values = torch.tensor(
            sorted({int(value) for value in consumed_sequence_nos}),
            dtype=torch.int64,
        )
    values = torch.unique(values.flatten(), sorted=True)
    if values.numel() and int(values[0]) < 0:
        raise ValueError("consumed sequence numbers must be non-negative")

    suffix = "i64.gz" if storage_format == "gzip" else "pt"
    filename = f"consumed_sequence_nos.{uuid.uuid4().hex}.{suffix}"
    data_path = checkpoint_dir / filename
    temporary = data_path.with_suffix(data_path.suffix + ".incomplete")
    try:
        if storage_format == "gzip":
            decoded_sha = _write_compressed_sequences(values, temporary)
        else:
            torch.save(values, temporary)
        encoded_sha = _file_sha256(temporary)
        with temporary.open("rb+") as data_stream:
            os.fsync(data_stream.fileno())
        os.replace(temporary, data_path)
    finally:
        temporary.unlink(missing_ok=True)

    publish_attempted = False
    try:
        fingerprint = checked_input_fingerprint()
        metadata = {
            "schema_version": _IMMUTABLE_SCHEMA_VERSION,
            "storage_format": storage_format,
            "optimizer_step": int(optimizer_step),
            "consumed_count": int(values.numel()),
            "consumed_sequence_file": filename,
            "consumed_sequence_sha256": encoded_sha,
            "input_fingerprint": fingerprint,
        }
        if expected_input_identity is not None:
            metadata["input_content_identity"] = expected_input_identity
        if lease_snapshot_sha256 is not None:
            metadata["reference_lease_snapshot_sha256"] = lease_snapshot_sha256
        if storage_format == "gzip":
            metadata.update(
                {
                    "consumed_sequence_codec": _COMPRESSED_CODEC,
                    "consumed_sequence_decoded_bytes": int(values.numel()) * 8,
                    "consumed_sequence_decoded_sha256": decoded_sha,
                }
            )
        if training_plan is not None:
            metadata["training_plan"] = dict(training_plan)
        if producer_shuffle is not None:
            # Consumed sequence numbers are position-based, so their meaning
            # depends on the producer shuffle settings that produced them. Saved
            # here so a resumed Producer can refuse a mismatched configuration
            # instead of silently reordering the stream.
            shuffle_metadata: dict[str, Any] = {
                "shuffle": bool(producer_shuffle.get("shuffle", False)),
                "shuffle_seed": int(producer_shuffle.get("shuffle_seed", 42)),
            }
            if producer_shuffle.get("deterministic_publication", False):
                shuffle_metadata["deterministic_publication"] = True
            if producer_shuffle.get("source_proportional_field") is not None:
                shuffle_metadata["source_proportional_field"] = producer_shuffle[
                    "source_proportional_field"
                ]
            if producer_shuffle.get("data_recipe") is not None:
                shuffle_metadata["data_recipe"] = producer_shuffle["data_recipe"]
            metadata["producer_shuffle"] = shuffle_metadata
        if data_progress is not None:
            # Deterministic file stores do not need (or maintain) a per-sample
            # consumed set; their loader order is a pure function of
            # ``(seed, epoch, store)``. Persist the batch cursor instead so a
            # resumed run continues at the exact epoch/batch position.
            epoch = int(data_progress.get("epoch", 0) or 0)
            batch_index = int(data_progress.get("batch_index", 0) or 0)
            if epoch < 0 or batch_index < 0:
                raise ValueError(
                    f"data_progress must be non-negative: {data_progress!r}"
                )
            progress_metadata: dict[str, Any] = {
                "epoch": epoch,
                "batch_index": batch_index,
            }
            if "epoch_plan" in data_progress:
                progress_metadata["epoch_plan"] = data_progress["epoch_plan"]
            read_errors = data_progress.get("read_errors")
            if read_errors is not None:
                progress_metadata["read_errors"] = int(read_errors)
            read_errors_exact = data_progress.get("read_errors_exact")
            if read_errors_exact is not None:
                progress_metadata["read_errors_exact"] = bool(read_errors_exact)
            metadata["data_progress"] = progress_metadata
        if loader_config is not None:
            # The cursor is a batch ordinal over the filtered key order, so every
            # setting that changes that order (batch size, sharding, shuffle/seed,
            # filters, ...) must match on resume.
            metadata["data_loader"] = {
                str(key): value for key, value in loader_config.items()
            }
        metadata_path = checkpoint_dir / RESUME_METADATA_NAME
        metadata_temporary = (
            checkpoint_dir / f".{RESUME_METADATA_NAME}.{uuid.uuid4().hex}.incomplete"
        )
        try:
            with metadata_temporary.open("w", encoding="utf-8") as stream:
                json.dump(metadata, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            publish_attempted = True
            os.replace(metadata_temporary, metadata_path)
            if os.name == "posix":
                fd = os.open(
                    checkpoint_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                )
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            metadata_temporary.unlink(missing_ok=True)
    except Exception:
        # A failed replace can have an ambiguous outcome on remote filesystems.
        if not publish_attempted:
            data_path.unlink(missing_ok=True)
        raise


def load_standalone_resume_metadata(
    checkpoint_path: str | os.PathLike[str] | None,
) -> dict[str, Any] | None:
    """Read and validate resume metadata without loading consumed progress."""
    if not checkpoint_path:
        return None
    checkpoint_dir = Path(checkpoint_path)
    metadata_path = checkpoint_dir / RESUME_METADATA_NAME
    if metadata_path.is_symlink():
        raise ValueError("Standalone resume metadata must not be a symlink")
    if not metadata_path.is_file():
        return None
    with regular_file(metadata_path) as stream:
        metadata = json.load(stream)
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid standalone resume metadata: {metadata_path}")
    if "reference_lease_snapshot_sha256" in metadata:
        _load_reference_lease_snapshot(
            checkpoint_dir, metadata["reference_lease_snapshot_sha256"]
        )
    version = metadata.get("schema_version")
    if type(version) is not int or version not in {
        RESUME_SCHEMA_VERSION,
        _COMPRESSED_SCHEMA_VERSION,
        _IMMUTABLE_SCHEMA_VERSION,
    }:
        raise ValueError(f"Unsupported standalone resume metadata: {metadata_path}")
    saved_fingerprint = metadata.get("input_fingerprint")
    if saved_fingerprint is not None:
        if not isinstance(saved_fingerprint, Mapping):
            raise ValueError(f"Invalid standalone input fingerprint in {metadata_path}")
        if "format" in saved_fingerprint and not isinstance(
            saved_fingerprint["format"], str
        ):
            raise ValueError(
                f"Invalid standalone input fingerprint format in {metadata_path}"
            )
    if "input_content_identity" in metadata:
        saved_identity = validate_input_identity(metadata["input_content_identity"])
        if not isinstance(saved_fingerprint, Mapping):
            raise ValueError("Standalone input fingerprint is missing")
        if input_content_identity(saved_fingerprint) != saved_identity:
            raise ValueError(
                "Standalone saved input identity conflicts with its fingerprint"
            )
    tensor_name = metadata.get("consumed_sequence_file")
    if not isinstance(tensor_name, str):
        raise ValueError(f"Invalid consumed sequence file in {metadata_path}")
    compressed = version == _COMPRESSED_SCHEMA_VERSION
    if version == _IMMUTABLE_SCHEMA_VERSION:
        storage_format = metadata.get("storage_format")
        if not isinstance(storage_format, str) or storage_format not in {
            "tensor",
            "gzip",
        }:
            raise ValueError(f"Invalid resume storage format in {metadata_path}")
        compressed = storage_format == "gzip"
        suffix = r"i64\.gz" if compressed else "pt"
        valid_name = (
            re.fullmatch(
                rf"consumed_sequence_nos\.[0-9a-f]{{32}}\.{suffix}", tensor_name
            )
            is not None
        )
    else:
        expected_name = CONSUMED_GZIP_NAME if compressed else CONSUMED_SEQUENCE_NAME
        valid_name = tensor_name == expected_name
    if not isinstance(tensor_name, str) or not valid_name:
        raise ValueError(f"Invalid consumed sequence file in {metadata_path}")
    if compressed and metadata.get("consumed_sequence_codec") != _COMPRESSED_CODEC:
        raise ValueError(f"Unsupported compressed resume codec in {metadata_path}")
    tensor_path = checkpoint_dir / tensor_name
    if tensor_path.is_symlink() or not tensor_path.is_file():
        raise ValueError("Standalone resume tensor must be a regular file")
    if compressed:
        _validate_compressed_progress(tensor_path, metadata)
    expected_sha256 = metadata.get("consumed_sequence_sha256")
    requires_hash = version in {_COMPRESSED_SCHEMA_VERSION, _IMMUTABLE_SCHEMA_VERSION}
    if (expected_sha256 is not None or requires_hash) and (
        not isinstance(expected_sha256, str) or len(expected_sha256) != 64
    ):
        raise ValueError(f"Invalid consumed sequence checksum in {metadata_path}")
    return metadata


def load_standalone_resume(
    checkpoint_path: str | os.PathLike[str] | None,
    *,
    input_path: str | os.PathLike[str] | None = None,
    input_fingerprint: Mapping[str, Any] | None = None,
    current_fingerprint: dict[str, Any] | None = None,
    feature_store_type: str | None = None,
) -> tuple[set[int], dict[str, Any] | None]:
    if input_fingerprint is None:
        input_fingerprint = current_fingerprint
    metadata = load_standalone_resume_metadata(checkpoint_path)
    if metadata is None or not checkpoint_path:
        return set(), None
    checkpoint_dir = Path(checkpoint_path)
    saved_fingerprint = metadata.get("input_fingerprint")
    saved_identity = (
        metadata.get("input_content_identity")
        if "input_content_identity" in metadata
        else None
    )
    version = metadata["schema_version"]
    tensor_name = metadata["consumed_sequence_file"]
    compressed = version == _COMPRESSED_SCHEMA_VERSION or (
        version == _IMMUTABLE_SCHEMA_VERSION and metadata["storage_format"] == "gzip"
    )
    tensor_path = checkpoint_dir / tensor_name
    expected_sha256 = metadata.get("consumed_sequence_sha256")
    # Hash and deserialize the same private snapshot. The named source may be
    # replaced or modified after it is opened, including by another local job.
    with (
        regular_file(tensor_path) as source,
        tempfile.SpooledTemporaryFile(max_size=8 * 1024**2) as snapshot,
    ):
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            snapshot.write(chunk)
            digest.update(chunk)
        if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
            raise ValueError(f"Consumed sequence checksum mismatch in {checkpoint_dir}")
        snapshot.seek(0)
        if compressed:
            consumed = _read_compressed_sequences(
                tensor_path, metadata, encoded_snapshot=snapshot
            )
        else:
            values = torch.load(snapshot, map_location="cpu", weights_only=True)
    if not compressed:
        if not isinstance(values, torch.Tensor) or values.dtype != torch.int64:
            raise ValueError(f"Invalid consumed sequence tensor: {tensor_path}")
        values = values.flatten()
        if values.numel() and bool((values < 0).any()):
            raise ValueError(f"Negative consumed sequence number in {tensor_path}")
        consumed = {int(value) for value in values.tolist()}
        if len(consumed) != int(metadata.get("consumed_count", -1)):
            raise ValueError(f"Consumed sequence count mismatch in {checkpoint_dir}")
    if input_path is not None or input_fingerprint is not None:
        include_content_hash = saved_identity is not None or (
            isinstance(saved_fingerprint, dict) and "sha256" in saved_fingerprint
        )
        if input_fingerprint is not None:
            current_fingerprint = dict(input_fingerprint)
        else:
            assert input_path is not None
            current_fingerprint = build_input_fingerprint(
                input_path,
                include_content_hash=include_content_hash,
                feature_store_type=_resume_feature_store_type(
                    saved_fingerprint, feature_store_type
                ),
            )
        validate_resume_input_fingerprint(metadata, current_fingerprint)
    return consumed, metadata


def validate_resume_input_fingerprint(metadata, fingerprint):
    """Validate a remotely supplied input against already verified resume metadata."""
    _reject_unverifiable_legacy_sidecar_cursor(metadata)
    saved = metadata.get("input_fingerprint")
    identity = metadata.get("input_content_identity")
    current = dict(fingerprint)
    validate_legacy_manifest_jsonl_transition(saved, current)
    if isinstance(saved, dict) and _is_jsonl_fingerprint_format(saved.get("format")):
        if _fingerprint_identity(saved) != _fingerprint_identity(current):
            raise ValueError(
                "Standalone resume input file changed since the checkpoint was saved"
            )
        return
    if (
        isinstance(saved, dict)
        and saved.get("format") == "standalone_raw_hidden"
        and current.get("format") != "standalone_raw_hidden"
    ):
        if current.get("format") == "jsonl_token_replay":
            raise ValueError(
                "Checkpoint fingerprint has format 'standalone_raw_hidden', "
                "which only covers metadata.json and manifest.jsonl and cannot "
                "verify JSONL replay shards for 'jsonl_token_replay'. Exact "
                "resume cannot be established; start a fresh run or write a "
                "new checkpoint with the updated code."
            )
        raise ValueError(
            "Standalone resume input file changed since the checkpoint was saved: "
            f"saved={saved!r}, current={current!r}"
        )
    if (
        isinstance(saved, dict)
        and saved.get("format") == "standalone_raw_hidden"
        and "shards" in saved
    ):
        if saved["shards"] != current.get("shards"):
            raise ValueError(
                "Standalone resume input file changed since the checkpoint was saved"
            )
    if isinstance(saved, dict) and saved.get("format") is None:
        if current.get("format") is not None:
            raise ValueError(
                "Standalone resume input file changed since the checkpoint was saved: "
                f"saved={saved!r}, current={current!r}"
            )
        saved_parser = saved.get("parser_format")
        current_parser = current.get("parser_format")

        def legacy_kind(path):
            suffix = Path(path or "").suffix.lower()
            return (
                "parquet"
                if suffix in {".pq", ".parquet"}
                else "json"
                if suffix == ".json"
                else "jsonl"
            )

        if (saved_parser is not None and saved_parser != current_parser) or (
            saved_parser is None
            and legacy_kind(saved.get("path")) != legacy_kind(current.get("path"))
        ):
            raise ValueError(
                "Standalone resume input parser format changed; identical bytes with a different parser cannot reuse consumed occurrences"
            )
        if saved_parser is None:
            current.pop("parser_format", None)
    if identity is not None:
        identity = validate_input_identity(identity)
        if input_content_identity(saved) != identity:
            raise ValueError(
                "Standalone saved input identity conflicts with its fingerprint"
            )
        differs = input_content_identity(current) != identity
    else:
        if isinstance(saved, dict) and saved.get("format") == "standalone_raw_hidden":
            differs = input_content_identity(saved) != input_content_identity(current)
        elif isinstance(saved, dict) and "sha256" not in saved:
            if saved.get("path") != current.get("path"):
                raise ValueError(
                    "Legacy checkpoint has no content hash. Producer-only cold resume "
                    "requires Consumer-local input at the original path to verify and upgrade the checkpoint."
                )
            current.pop("sha256", None)
            differs = saved != current
        elif isinstance(saved, dict) and "sha256" in saved:
            differs = input_content_identity(saved) != input_content_identity(current)
        else:
            differs = saved != current
    if differs:
        raise ValueError(
            "Standalone resume input file changed since the checkpoint was saved: "
            f"saved={saved!r}, current={current!r}"
        )


__all__ = [
    "CONSUMED_SEQUENCE_NAME",
    "CONSUMED_GZIP_NAME",
    "JSONL_FINGERPRINT_FORMATS",
    "RESUME_METADATA_NAME",
    "build_input_fingerprint",
    "has_unverifiable_legacy_sidecar_cursor",
    "input_fingerprint_identity",
    "load_standalone_resume",
    "load_standalone_resume_metadata",
    "normalize_standalone_training_plan",
    "parse_bool_setting",
    "resolve_resume_trainer_state",
    "save_standalone_resume",
    "validate_legacy_manifest_jsonl_transition",
    "validate_standalone_loader_config",
]


def _file_content_fingerprint(file_path: Path) -> dict[str, Any]:
    if file_path.is_symlink():
        raise ValueError(
            f"Input fingerprint requires regular files without symlinks: {file_path}. Copy with symlinks expanded"
        )
    size = int(file_path.stat().st_size)
    digest = hashlib.sha256()
    digest.update(str(size).encode())
    with regular_file(file_path) as stream:
        if size <= _HASH_FULL_LIMIT_BYTES:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        else:
            offsets = {0, max(size - _HASH_CHUNK_BYTES, 0)}
            for index in range(1, _HASH_SAMPLE_COUNT):
                offsets.add((size * index) // _HASH_SAMPLE_COUNT)
            for offset in sorted(offsets):
                stream.seek(offset)
                digest.update(stream.read(_HASH_CHUNK_BYTES))
    return {"size_bytes": size, "sha256": digest.hexdigest()}


def _is_jsonl_fingerprint_format(value: Any) -> bool:
    return isinstance(value, str) and value in JSONL_FINGERPRINT_FORMATS


def _fingerprint_identity(fingerprint: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match on resume; the mount path is informational only."""

    identity = {key: value for key, value in fingerprint.items() if key != "path"}
    if _is_jsonl_fingerprint_format(identity.get("format")):
        files = identity.get("files")
        if isinstance(files, Mapping):
            # Checkpoints written before sidecar filtering included producer
            # logs in this map. They were never replay inputs, so removing them
            # preserves the file digest identity without resuming wrong samples.
            # Directory fingerprints key files by their relative path, so the
            # basename predicate also removes nested sidecars.
            identity["files"] = {
                name: value
                for name, value in files.items()
                if not is_jsonl_sidecar_name(name)
            }
    return identity


def validate_legacy_manifest_jsonl_transition(saved: Any, current: Any) -> None:
    """Reject legacy manifest-only JSONL fingerprints for directory replay.

    Older checkpoints for a JSONL directory that contained ``manifest.jsonl``
    (and no ``metadata.json``) recorded a single-file JSONL fingerprint of
    ``manifest.jsonl`` only, even if other ``*.jsonl`` shards were present at
    the time. Because no record in the legacy checkpoint proves that
    ``manifest.jsonl`` was the sole shard when the checkpoint was saved,
    deleted or added shards cannot be detected from the current directory
    state and exact resume cannot be established.
    """

    if not isinstance(saved, Mapping) or not isinstance(current, Mapping):
        return
    if saved.get("format") is not None:
        return
    if current.get("format") != "jsonl_token_replay":
        return
    saved_path = saved.get("path")
    if not isinstance(saved_path, str) or Path(saved_path).name != "manifest.jsonl":
        return
    saved_parser = saved.get("parser_format")
    if saved_parser is not None and saved_parser != "jsonl":
        return
    files = current.get("files")
    shard_detail = (
        f" Current JSONL shards: {sorted(map(str, files))}."
        if isinstance(files, Mapping)
        else ""
    )
    raise ValueError(
        "Legacy checkpoint fingerprint recorded only manifest.jsonl as a "
        "single file, which cannot verify whether other JSONL shards existed "
        "in the directory when the checkpoint was saved (for example, a shard "
        "that was later deleted). Exact resume cannot be established; start a "
        f"fresh run or write a new checkpoint with the updated code.{shard_detail}"
    )


def _fingerprint_has_jsonl_sidecars(fingerprint: Any) -> bool:
    """Return whether a saved fingerprint contains reserved JSONL sidecars."""

    if not isinstance(fingerprint, Mapping):
        return False
    if not _is_jsonl_fingerprint_format(fingerprint.get("format")):
        return False
    files = fingerprint.get("files")
    if not isinstance(files, Mapping):
        return False
    return any(is_jsonl_sidecar_name(name) for name in files)


def has_unverifiable_legacy_sidecar_cursor(metadata: Any) -> bool:
    """Return whether a legacy sidecar fingerprint also carries a file-store cursor."""

    if not isinstance(metadata, Mapping):
        return False
    return _fingerprint_has_jsonl_sidecars(
        metadata.get("input_fingerprint")
    ) and isinstance(metadata.get("data_progress"), Mapping)


def _reject_unverifiable_legacy_sidecar_cursor(metadata: Any) -> None:
    if has_unverifiable_legacy_sidecar_cursor(metadata):
        raise ValueError(
            "Legacy checkpoint fingerprint contains JSONL sidecar entries and "
            "a file-store batch cursor. The old cursor cannot be verified "
            "against the filtered sample order; start a fresh run or write a "
            "new checkpoint with the updated code."
        )


def input_fingerprint_identity(fingerprint: Mapping[str, Any]) -> dict[str, Any]:
    """Return the Path-independent, sidecar-normalized input identity."""

    return _fingerprint_identity(dict(fingerprint))


def validate_standalone_loader_config(
    saved: dict[str, Any] | None, current: dict[str, Any]
) -> None:
    """Fail closed when the saved cursor no longer describes this loader.

    ``data_progress`` is a batch ordinal over the filtered key order. Batch
    size, sharding, shuffle/seed, step windows and read-side filters all change
    that order, so resuming with different settings would silently repeat or
    skip samples instead of continuing at the saved position.
    """

    if saved is None:
        return
    mismatched = {
        key: {"saved": saved.get(key), "current": current.get(key)}
        for key in sorted(set(saved) | set(current))
        if saved.get(key) != current.get(key)
    }
    if mismatched:
        raise ValueError(
            "Standalone resume loader configuration changed since the checkpoint "
            f"was saved: {mismatched}"
        )
