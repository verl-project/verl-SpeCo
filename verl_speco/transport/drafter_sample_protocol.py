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
"""Shared TQ sample envelope, hidden reference tags, and feature tensor codec."""

from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch

from verl_speco.trainer.feature_store import DraftFeatureSample


PROTOCOL_SCHEMA_VERSION = 2
DRAFTER_TQ_PARTITION = "speco_drafter_features"
REFERENCE_KIND = "vllm_reference"
REFERENCE_VERSION = 1
_REQUEST_ARRAYS = (
    "input_ids",
    "loss_mask",
    "position_ids",
    "feature_positions",
    "draft_position_ids",
    "vllm_prompt_token_ids",
)

_MANIFEST_FIELD = "sample__manifest_json"
_REQUIRED_SAMPLE_FIELDS = ("input_ids", "loss_mask", "hidden_states")
_OPTIONAL_TENSOR_FIELDS = (
    "last_hidden_states",
    "target",
    "target_logprobs",
    "target_logz",
    "position_ids",
    "next_token_ids",
    "next_token_loss_mask",
)


@dataclass(frozen=True)
class SampleMetadata:
    """Small control-plane envelope; training metadata belongs to the sample."""

    schema_version: int
    run_id: str
    sample_id: str
    sequence_no: int

    def validate(self) -> None:
        if self.schema_version != PROTOCOL_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported drafter protocol schema_version={self.schema_version}; "
                f"expected {PROTOCOL_SCHEMA_VERSION}"
            )
        if not self.run_id:
            raise ValueError("SampleMetadata.run_id must not be empty")
        if not self.sample_id:
            raise ValueError("SampleMetadata.sample_id must not be empty")
        if self.sequence_no < 0:
            raise ValueError("SampleMetadata.sequence_no must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SampleMetadata":
        try:
            meta = cls(
                schema_version=int(payload["schema_version"]),
                run_id=str(payload["run_id"]),
                sample_id=str(payload["sample_id"]),
                sequence_no=int(payload["sequence_no"]),
            )
        except KeyError as exc:
            raise ValueError(
                f"ready tag missing required field {exc.args[0]!r}"
            ) from exc
        meta.validate()
        return meta


@dataclass(frozen=True)
class ExpectedFeatureConfig:
    """Consumer-side transport contract."""

    run_id: str
    algorithm: str | None = None
    target_model_path: str | None = None
    target_revision: str | None = None
    tokenizer_fingerprint: str | None = None
    target_layer_ids: tuple[int, ...] | None = None
    hidden_states_layout: str | None = None
    hidden_dtype: str | None = None
    schema_version: int = PROTOCOL_SCHEMA_VERSION


def make_sample_key(meta: SampleMetadata) -> str:
    meta.validate()
    return (
        f"drafter:v{meta.schema_version}:{meta.run_id}:"
        f"{meta.sequence_no:012d}:{meta.sample_id}"
    )


def make_ready_tag(meta: SampleMetadata) -> dict[str, Any]:
    meta.validate()
    return {"record_type": "sample", "status": "ready", **meta.to_dict()}


def make_reference_tag(
    meta: SampleMetadata,
    *,
    path: str | None = None,
    backend: str = "file",
    handle: str | None = None,
    transfer_params: Mapping[str, Any] | None = None,
    request: Mapping[str, Any],
    feature_contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a ready tag from ordinary lists/dicts supplied by the producer."""
    tag = {
        **make_ready_tag(meta),
        "payload_kind": REFERENCE_KIND,
        "reference_version": REFERENCE_VERSION,
        "backend": backend,
        **({"hidden_states_path": path} if backend == "file" else {"handle": handle}),
        "transfer_params": dict(transfer_params or {}),
        "request": dict(request),
        "feature_contract": dict(feature_contract),
    }
    validate_reference_envelope(tag)
    # Numeric arrays need only a container copy; nested metadata remains owned.
    tag["request"] = {
        name: value.copy() if name in _REQUEST_ARRAYS else deepcopy(value)
        for name, value in tag["request"].items()
    }
    tag["transfer_params"] = deepcopy(tag["transfer_params"])
    tag["feature_contract"] = deepcopy(tag["feature_contract"])
    return tag


def validate_reference_envelope(tag: Mapping[str, Any]) -> None:
    """Check routing and array structure without scanning per-token values."""
    SampleMetadata.from_dict(tag)
    if tag.get("record_type") != "sample" or tag.get("status") != "ready":
        raise ValueError("Hidden reference must be a ready sample")
    if tag.get("payload_kind") != REFERENCE_KIND:
        raise ValueError("Unsupported hidden reference payload_kind")
    if tag.get("reference_version") != REFERENCE_VERSION:
        raise ValueError("Unsupported hidden reference version")
    backend = tag.get("backend")
    if backend not in {"file", "mooncake", "native"}:
        raise ValueError("Hidden references require backend=file, mooncake or native")
    field = "hidden_states_path" if backend == "file" else "handle"
    reference = tag.get(field)
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"Hidden reference requires {field}")
    if backend == "native":
        try:
            if len(reference.encode("utf-8")) > 64 * 1024:
                raise ValueError("Native hidden reference exceeds its byte limit")
            descriptor = json.loads(reference)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise ValueError("Malformed native hidden reference") from exc
        if (
            not isinstance(descriptor, dict)
            or type(descriptor.get("version")) is not int
            or descriptor["version"] != 2
            or descriptor.get("run_id") != tag.get("run_id")
        ):
            raise ValueError("Native hidden reference scope differs")
        try:
            canonical = json.dumps(
                descriptor, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            unsigned = {
                key: value for key, value in descriptor.items() if key != "sha256"
            }
            digest = hashlib.sha256(
                json.dumps(
                    unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode()
            ).hexdigest()
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Malformed native hidden reference") from exc
        if canonical != reference or descriptor.get("sha256") != digest:
            raise ValueError(
                "Native hidden reference is not canonical or its fingerprint differs"
            )
    other = "handle" if backend == "file" else "hidden_states_path"
    if tag.get(other) is not None:
        raise ValueError("Hidden reference must select exactly one backend")
    params = tag.get("transfer_params", {})
    if not isinstance(params, Mapping):
        raise ValueError("Hidden reference transfer_params must be a mapping")
    if field in params and params[field] != reference:
        raise ValueError("Hidden reference and transfer_params disagree")
    request = tag.get("request")
    if not isinstance(request, dict):
        raise ValueError("Hidden references require request metadata")
    for name in _REQUEST_ARRAYS:
        value = request.get(name)
        if not isinstance(value, list) or not value:
            raise ValueError(f"Hidden reference request requires non-empty {name} list")
    if not (
        len(request["input_ids"])
        == len(request["loss_mask"])
        == len(request["position_ids"])
    ):
        raise ValueError("Hidden reference token/mask/position lengths differ")
    if len(request["feature_positions"]) != len(request["draft_position_ids"]):
        raise ValueError("Hidden reference feature/draft position lengths differ")
    if not isinstance(request.get("source_metadata"), dict):
        raise ValueError("Hidden reference requires source_metadata mapping")
    if not isinstance(tag.get("feature_contract"), dict) or not tag["feature_contract"]:
        raise ValueError("Hidden reference requires feature_contract mapping")


def validate_reference_tag(tag: Mapping[str, Any]) -> None:
    """Fully validate metadata once in CPU preparation, before opening hidden data."""
    validate_reference_envelope(tag)
    request = tag["request"]
    for name in _REQUEST_ARRAYS:
        value = request[name]
        if any(
            isinstance(item, bool) or not isinstance(item, (int, float))
            for item in value
        ):
            raise ValueError(f"Hidden reference {name} must contain numbers")
        if name != "loss_mask" and any(not isinstance(item, int) for item in value):
            raise ValueError(f"Hidden reference {name} must contain integers")
    if any(
        p < 0 or p >= len(request["input_ids"]) for p in request["feature_positions"]
    ):
        raise ValueError("Hidden reference feature positions are out of range")
    if tag.get("sample_unavailable"):
        if tag.get("sample_unavailable") is not True or any(request["loss_mask"]):
            raise ValueError("Unavailable samples must have zero supervision")
    _validate_plain_metadata(dict(tag))


def _validate_plain_metadata(value: Any) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _validate_plain_metadata(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _validate_plain_metadata(item)
        return
    raise ValueError("Hidden reference must contain finite plain metadata only")


def parse_ready_tag(
    tag: Mapping[str, Any],
    *,
    run_id: str | None = None,
    schema_version: int = PROTOCOL_SCHEMA_VERSION,
) -> SampleMetadata | None:
    """Return one valid ready envelope, or ``None`` when it is not consumable."""

    if tag.get("record_type") != "sample" or tag.get("status") != "ready":
        return None
    try:
        meta = SampleMetadata.from_dict(tag)
    except (TypeError, ValueError):
        return None
    if meta.schema_version != int(schema_version):
        return None
    if run_id is not None and meta.run_id != str(run_id):
        return None
    return meta


def is_ready_sample_tag(
    tag: Mapping[str, Any],
    *,
    run_id: str,
    schema_version: int = PROTOCOL_SCHEMA_VERSION,
) -> bool:
    return (
        parse_ready_tag(tag, run_id=run_id, schema_version=schema_version) is not None
    )


def encode_sample(
    sample: DraftFeatureSample | Mapping[str, Any], meta: SampleMetadata
) -> dict[str, torch.Tensor]:
    """Losslessly encode one normalized feature sample into TQ tensor fields."""

    meta.validate()
    normalized = (
        sample
        if isinstance(sample, DraftFeatureSample)
        else DraftFeatureSample.from_dict(dict(sample), strict=True)
    )
    normalized.validate(strict=True)
    payload = normalized.to_dict()
    fields: dict[str, torch.Tensor] = {}
    manifest: dict[str, Any] = {
        "draft_feature_schema_version": int(normalized.schema_version),
        "algorithm": str(normalized.algorithm),
        "present_fields": [],
    }

    for name in ("input_ids", "loss_mask", *_OPTIONAL_TENSOR_FIELDS):
        value = payload.get(name)
        if value is None:
            continue
        if not torch.is_tensor(value):
            raise TypeError(f"DraftFeatureSample.{name} must be a torch.Tensor")
        fields[f"sample__{name}"] = _cpu_contiguous(value)
        manifest["present_fields"].append(name)

    hidden = payload["hidden_states"]
    if torch.is_tensor(hidden):
        fields["sample__hidden_states"] = _cpu_contiguous(hidden)
        manifest["hidden_states_kind"] = "tensor"
    elif isinstance(hidden, (list, tuple)):
        hidden_fields: list[str] = []
        for index, value in enumerate(hidden):
            if not torch.is_tensor(value):
                raise TypeError(
                    f"DraftFeatureSample.hidden_states[{index}] must be a torch.Tensor"
                )
            field_name = f"sample__hidden_states__{index:06d}"
            fields[field_name] = _cpu_contiguous(value)
            hidden_fields.append(field_name)
        if not hidden_fields:
            raise ValueError("DraftFeatureSample.hidden_states list must not be empty")
        manifest["hidden_states_kind"] = "list"
        manifest["hidden_states_fields"] = hidden_fields
    else:
        raise TypeError(
            "DraftFeatureSample.hidden_states must be a tensor or tensor list"
        )
    manifest["present_fields"].append("hidden_states")
    manifest["metadata"] = _encode_metadata_tree(
        payload.get("metadata", {}), fields, path="metadata"
    )
    fields[_MANIFEST_FIELD] = _json_to_tensor(manifest)
    return fields


def decode_sample(
    key: str,
    tag: Mapping[str, Any],
    fields: Mapping[str, Any],
    expected_config: ExpectedFeatureConfig | Mapping[str, Any],
) -> DraftFeatureSample:
    """Validate one queue record and restore the complete training sample."""

    expected = (
        expected_config
        if isinstance(expected_config, ExpectedFeatureConfig)
        else ExpectedFeatureConfig(**dict(expected_config))
    )
    meta = parse_ready_tag(
        tag, run_id=expected.run_id, schema_version=expected.schema_version
    )
    if meta is None:
        raise ValueError(f"TQ sample {key!r} has an invalid or unexpected ready tag")
    expected_key = make_sample_key(meta)
    if key != expected_key:
        raise ValueError(
            f"TQ sample key mismatch: got {key!r}, expected {expected_key!r}"
        )
    if _MANIFEST_FIELD not in fields:
        raise ValueError(f"TQ sample {key!r} missing field {_MANIFEST_FIELD!r}")
    manifest = _tensor_to_json(fields[_MANIFEST_FIELD], name=_MANIFEST_FIELD)
    present = manifest.get("present_fields")
    if not isinstance(present, list):
        raise ValueError("sample manifest present_fields must be a list")
    missing = [name for name in _REQUIRED_SAMPLE_FIELDS if name not in present]
    if missing:
        raise ValueError(f"TQ sample {key!r} missing required sample fields: {missing}")

    try:
        sample_schema_version = int(manifest["draft_feature_schema_version"])
        algorithm = str(manifest["algorithm"])
    except KeyError as exc:
        raise ValueError(f"sample manifest missing field {exc.args[0]!r}") from exc
    payload: dict[str, Any] = {
        "schema_version": sample_schema_version,
        "algorithm": algorithm,
        "metadata": _decode_metadata_tree(
            manifest.get("metadata", {}), fields, path="metadata"
        ),
    }
    for name in ("input_ids", "loss_mask", *_OPTIONAL_TENSOR_FIELDS):
        if name in present:
            payload[name] = _require_tensor(fields, f"sample__{name}")
    payload["hidden_states"] = _decode_hidden_states(fields, manifest)
    sample = DraftFeatureSample.from_dict(payload, strict=True)
    _validate_expected_feature(key, sample, expected)
    return sample


def _validate_expected_feature(
    key: str, sample: DraftFeatureSample, expected: ExpectedFeatureConfig
) -> None:
    metadata = sample.metadata
    checks = {
        "algorithm": (
            str(expected.algorithm).upper() if expected.algorithm is not None else None,
            str(sample.algorithm).upper(),
        ),
        "target_model_path": (
            expected.target_model_path,
            metadata.get("target_model_path"),
        ),
        "target_revision": (
            expected.target_revision,
            metadata.get("target_revision"),
        ),
        "tokenizer_fingerprint": (
            expected.tokenizer_fingerprint,
            metadata.get("tokenizer_fingerprint"),
        ),
        "hidden_states_layout": (
            expected.hidden_states_layout,
            metadata.get("hidden_states_layout"),
        ),
    }
    mismatches = [
        f"{name}: expected={wanted!r}, got={actual!r}"
        for name, (wanted, actual) in checks.items()
        if wanted is not None and str(actual) != str(wanted)
    ]
    if expected.target_layer_ids is not None:
        actual_layers = metadata.get("target_layer_ids")
        try:
            normalized_layers = (
                tuple(int(value) for value in actual_layers)
                if actual_layers is not None
                else None
            )
        except (TypeError, ValueError):
            normalized_layers = None
        if normalized_layers != expected.target_layer_ids:
            mismatches.append(
                "target_layer_ids: "
                f"expected={list(expected.target_layer_ids)!r}, got={actual_layers!r}"
            )
    if expected.hidden_dtype is not None:
        hidden_values = (
            sample.hidden_states
            if isinstance(sample.hidden_states, (list, tuple))
            else [sample.hidden_states]
        )
        actual_dtypes = sorted(
            {str(value.dtype).removeprefix("torch.") for value in hidden_values}
        )
        normalized_dtype = str(expected.hidden_dtype).lower().removeprefix("torch.")
        normalized_dtype = {
            "bf16": "bfloat16",
            "fp16": "float16",
            "fp32": "float32",
        }.get(normalized_dtype, normalized_dtype)
        if actual_dtypes != [normalized_dtype]:
            mismatches.append(
                f"hidden_dtype: expected={normalized_dtype!r}, got={actual_dtypes!r}"
            )
    if mismatches:
        raise ValueError(
            f"TQ sample {key!r} does not match the Consumer feature contract: "
            + "; ".join(mismatches)
        )


def make_eos_record(
    run_id: str, total_samples: int
) -> tuple[str, dict[str, torch.Tensor], dict[str, Any]]:
    if not run_id:
        raise ValueError("run_id must not be empty")
    if total_samples < 0:
        raise ValueError("total_samples must be non-negative")
    key = f"control:v{PROTOCOL_SCHEMA_VERSION}:{run_id}:eos"
    fields = {"marker": torch.tensor([1], dtype=torch.uint8)}
    tag = {
        "record_type": "control",
        "status": "eos",
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "run_id": run_id,
        "total_samples": int(total_samples),
    }
    return key, fields, tag


def _encode_metadata_tree(
    value: Any, fields: dict[str, torch.Tensor], *, path: str
) -> Any:
    if torch.is_tensor(value):
        field_name = f"sample__metadata_tensor__{len(fields):06d}"
        fields[field_name] = _cpu_contiguous(value)
        return {"__tq_tensor_ref__": field_name}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"DraftFeatureSample metadata key at {path} must be str"
                )
            encoded[key] = _encode_metadata_tree(item, fields, path=f"{path}.{key}")
        return {"__tq_mapping__": encoded}
    if isinstance(value, (list, tuple)):
        items = [
            _encode_metadata_tree(item, fields, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
        return {
            "__tq_sequence__": "tuple" if isinstance(value, tuple) else "list",
            "items": items,
        }
    raise TypeError(
        f"Unsupported DraftFeatureSample metadata value at {path}: {type(value).__name__}"
    )


def _decode_metadata_tree(value: Any, fields: Mapping[str, Any], *, path: str) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"Invalid metadata manifest node at {path}")
    if "__tq_tensor_ref__" in value:
        return _require_tensor(fields, str(value["__tq_tensor_ref__"]))
    if "__tq_mapping__" in value:
        mapping = value["__tq_mapping__"]
        if not isinstance(mapping, Mapping):
            raise ValueError(f"Invalid metadata mapping node at {path}")
        return {
            str(key): _decode_metadata_tree(item, fields, path=f"{path}.{key}")
            for key, item in mapping.items()
        }
    if "__tq_sequence__" in value:
        items = value.get("items")
        if not isinstance(items, list):
            raise ValueError(f"Invalid metadata sequence node at {path}")
        decoded = [
            _decode_metadata_tree(item, fields, path=f"{path}[{index}]")
            for index, item in enumerate(items)
        ]
        if value["__tq_sequence__"] == "tuple":
            return tuple(decoded)
        if value["__tq_sequence__"] == "list":
            return decoded
    raise ValueError(f"Unknown metadata manifest node at {path}")


def _decode_hidden_states(
    fields: Mapping[str, Any], manifest: Mapping[str, Any]
) -> torch.Tensor | list[torch.Tensor]:
    kind = manifest.get("hidden_states_kind")
    if kind == "tensor":
        return _require_tensor(fields, "sample__hidden_states")
    if kind == "list":
        names = manifest.get("hidden_states_fields")
        if not isinstance(names, list) or not names:
            raise ValueError("sample manifest hidden_states_fields must be non-empty")
        return [_require_tensor(fields, str(name)) for name in names]
    raise ValueError(f"Unsupported hidden_states_kind={kind!r}")


def _json_to_tensor(payload: Mapping[str, Any]) -> torch.Tensor:
    raw = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return torch.tensor(list(raw), dtype=torch.uint8)


def _tensor_to_json(value: Any, *, name: str) -> dict[str, Any]:
    if not torch.is_tensor(value):
        raise TypeError(f"{name} must be a torch.Tensor")
    tensor = value.detach().cpu().to(torch.uint8).reshape(-1)
    try:
        decoded = json.loads(bytes(tensor.tolist()).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{name} is not valid UTF-8 JSON") from exc
    if not isinstance(decoded, dict):
        raise ValueError(f"{name} must decode to a JSON object")
    return decoded


def _require_tensor(fields: Mapping[str, Any], name: str) -> torch.Tensor:
    value = fields.get(name)
    if value is None or not torch.is_tensor(value):
        raise TypeError(f"TQ field {name!r} must be a torch.Tensor")
    return value.detach().cpu().contiguous()


def _cpu_contiguous(value: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise TypeError(f"Expected torch.Tensor, got {type(value)!r}")
    return value.detach().cpu().contiguous()


__all__ = [
    "DRAFTER_TQ_PARTITION",
    "PROTOCOL_SCHEMA_VERSION",
    "ExpectedFeatureConfig",
    "SampleMetadata",
    "decode_sample",
    "encode_sample",
    "is_ready_sample_tag",
    "make_eos_record",
    "make_ready_tag",
    "make_reference_tag",
    "validate_reference_envelope",
    "validate_reference_tag",
    "make_sample_key",
    "parse_ready_tag",
]


def validate_rollout_reference(reference):
    """Shared control-plane validation for online fixed-window references."""
    if reference.get("kind") != "speco_rollout_reference_v1":
        raise ValueError("Unsupported rollout reference schema")
    plan = reference.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("sample_id"), str):
        raise ValueError("Rollout reference requires sample identity")
    if (
        type(reference.get("target_version")) is not int
        or reference["target_version"] < 0
    ):
        raise ValueError("Rollout reference requires serving target version")
    if not isinstance(reference.get("request_id"), str) or not reference["request_id"]:
        raise ValueError("Rollout reference requires request identity")
    if plan.get("window_store") or (reference.get("budget") or {}).get("chunks"):
        import os

        current_run = os.environ.get("SPECO_CAPTURE_RUN_ID")
        if current_run is not None and plan.get("run_id") != current_run:
            raise ValueError(
                "Rollout reference belongs to another run; restore a consistent checkpoint"
            )
        if plan.get("reference_budget") is not None and plan[
            "reference_budget"
        ] != reference.get("budget"):
            raise ValueError("Rollout reference reservation mismatch")
        if (
            plan.get("request_id") != reference["request_id"]
            or plan.get("target_version") != reference["target_version"]
        ):
            raise ValueError("Rollout reference plan/version mismatch")
        if (
            type(plan.get("start")) is not int
            or type(plan.get("end")) is not int
            or plan["start"] < 0
            or plan["end"] <= plan["start"]
        ):
            raise ValueError("Invalid rollout window range")

    if plan.get("window_store") or (reference.get("budget") or {}).get("chunks"):
        for name in ("prompt", "response"):
            tokens = reference.get(name)
            if not isinstance(tokens, list) or any(
                type(token) is not int or token < 0 for token in tokens
            ):
                raise ValueError("Rollout reference requires valid token lists")
