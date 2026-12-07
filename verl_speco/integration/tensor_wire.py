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
"""Lossless CPU tensor transport through Ray's NumPy object-store path."""

import math
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

_MARKER = "_speco_cpu_tensor_wire_v1"


def encode_rollout_requests(requests):
    """Opt-in lossless transport only for vLLM collection requests."""
    result = []
    for bucket in requests:
        encoded = []
        for request in bucket:
            if not str(request.get("collection_id", "")).endswith("-vllm"):
                encoded.append(request)
                continue
            samples = []
            for sample in request.get("samples") or []:
                tensors = {
                    k: v for k, v in sample.items() if isinstance(v, torch.Tensor)
                }
                wire = encode_cpu_tensors(tensors)
                if wire is None:
                    samples.append(sample)
                else:
                    if "_speco_rollout_tensor_wire" in sample:
                        raise ValueError("Reserved rollout wire field collision")
                    samples.append(
                        {
                            **{k: v for k, v in sample.items() if k not in tensors},
                            "_speco_rollout_tensor_wire": wire,
                        }
                    )
            encoded.append({**request, "samples": samples})
        result.append(encoded)
    return result


def decode_rollout_sample(sample):
    if "_speco_rollout_tensor_wire" not in sample:
        return sample
    metadata = {k: v for k, v in sample.items() if k != "_speco_rollout_tensor_wire"}
    tensors = decode_cpu_tensors(sample["_speco_rollout_tensor_wire"])
    if tensors is None or metadata.keys() & tensors.keys():
        raise ValueError("Invalid rollout tensor envelope")
    return {**metadata, **tensors}


_DTYPES = {
    name: getattr(torch, name)
    for name in (
        "float16",
        "bfloat16",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "int32",
        "int64",
        "bool",
    )
}


def encode_cpu_tensors(tensors):
    """Return None before mutation for unsupported values; never quantize.

    Caller owns an independent, immutable CPU snapshot. NumPy views keep that
    storage alive until ray.put/serialization finishes. Consumers only read the
    resulting object-store-backed tensors during the awaited rollout update.
    """
    if (
        not isinstance(tensors, dict)
        or not tensors
        or not all(
            isinstance(name, str)
            and type(tensor) is torch.Tensor
            and tensor.device.type == "cpu"
            and tensor.layout == torch.strided
            and tensor.is_contiguous()
            and not tensor.is_conj()
            and not tensor.is_neg()
            and str(tensor.dtype).removeprefix("torch.") in _DTYPES
            for name, tensor in tensors.items()
        )
    ):
        return None
    return {
        _MARKER: {
            name: {
                "shape": tuple(tensor.shape),
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "data": tensor.detach().reshape(-1).view(torch.uint8).numpy(),
            }
            for name, tensor in tensors.items()
        }
    }


def decode_cpu_tensors(payload):
    if not isinstance(payload, dict) or _MARKER not in payload:
        return payload
    if (
        set(payload) != {_MARKER}
        or not isinstance(payload[_MARKER], dict)
        or not payload[_MARKER]
    ):
        raise ValueError("Invalid CPU tensor wire envelope")
    result = {}
    for name, entry in payload[_MARKER].items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise TypeError("Invalid CPU tensor wire entry")
        shape, dtype, data = entry.get("shape"), entry.get("dtype"), entry.get("data")
        if (
            not isinstance(shape, (list, tuple))
            or not all(type(dim) is int and dim >= 0 for dim in shape)
            or not isinstance(dtype, str)
            or dtype not in _DTYPES
            or not isinstance(data, np.ndarray)
            or data.dtype != np.uint8
            or data.ndim != 1
            or not data.flags.c_contiguous
            or data.nbytes
            != math.prod(shape) * torch.empty((), dtype=_DTYPES[dtype]).element_size()
        ):
            raise ValueError(f"Invalid CPU tensor wire layout: {name}")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The given NumPy array is not writable"
            )
            result[name] = torch.from_numpy(data).view(_DTYPES[dtype]).reshape(shape)
    return result


def tensor_payload_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors.values())


def copy_versioned_head(payload):
    """Copy mutable head data and reuse immutable CPU wire storage."""
    from copy import deepcopy

    wire = payload.get("head_wire")
    if payload.get("weight") is None and isinstance(wire, dict):
        entries = wire.get(_MARKER)
        if (
            isinstance(entries, dict)
            and entries
            and all(
                isinstance(entry, dict)
                and isinstance(entry.get("data"), np.ndarray)
                and not entry["data"].flags.writeable
                for entry in entries.values()
            )
        ):
            decode_cpu_tensors(wire)
            return deepcopy(
                payload,
                {id(entry["data"]): entry["data"] for entry in entries.values()},
            )
    return deepcopy(payload)


def save_versioned_head(path, payload):
    """Keep the Ray wire representation off the pickle path for local snapshots."""
    path = Path(path)
    if "head_wire" in payload:
        decoded = decode_cpu_tensors(payload["head_wire"])
        if set(decoded) != {"weight"} or encode_cpu_tensors(decoded) is None:
            raise ValueError("Invalid target head wire")
        # Only the private file uses this representation. Native tensor storage
        # is written directly and can be mapped without unpickling a NumPy array.
        payload = {**payload, "head_wire": decoded["weight"]}
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_versioned_head(path, version):
    """Map the immutable snapshot and restore the original worker transport."""
    payload = (
        dict(path)
        if isinstance(path, dict)
        else torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    )
    if payload.get("source_target_version") != version:
        raise RuntimeError("Serving target head version mismatch")
    weight = payload.get("head_wire")
    if torch.is_tensor(weight):
        wire = encode_cpu_tensors({"weight": weight})
        if wire is None:
            raise ValueError("Invalid mapped target head")
        payload["head_wire"] = wire
    return payload
