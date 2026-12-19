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
"""Map raw CPU tensors through the job's private Linux tmpfs directory."""

import json
import math
import mmap
import os
import struct

import torch


HEADER_BYTES = 4096
FIELDS = ("hidden_states", "input_ids", "next_token_ids", "present")
DTYPES = {"bfloat16", "int32", "int64", "bool"}


def write_window(path, metadata, payload, *, flush=True):
    fields, views, size = {}, [], HEADER_BYTES
    for name in FIELDS:
        tensor = payload[name]
        dtype = str(tensor.dtype).removeprefix("torch.")
        if (
            tensor.device.type != "cpu"
            or not tensor.is_contiguous()
            or dtype not in DTYPES
        ):
            raise ValueError(f"Invalid CPU hidden tensor {name}")
        view = memoryview(tensor.view(torch.uint8).numpy()).cast("B")
        size = (size + 7) & ~7
        fields[name] = (dtype, list(tensor.shape), size)
        views.append((size, view))
        size += view.nbytes

    header = json.dumps(
        {"metadata": metadata, "fields": fields}, separators=(",", ":")
    ).encode()
    if len(header) > HEADER_BYTES - 4:
        raise ValueError("CPU hidden window header exceeds its reserved space")

    temporary = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    output = temporary.open("x+b")
    try:
        with output:
            os.ftruncate(output.fileno(), size)
            with mmap.mmap(output.fileno(), size, access=mmap.ACCESS_WRITE) as shared:
                struct.pack_into("<I", shared, 0, len(header))
                shared[4 : 4 + len(header)] = header
                for offset, view in views:
                    shared[offset : offset + view.nbytes] = view
                if flush:
                    shared.flush()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_header(shared):
    if len(shared) < HEADER_BYTES:
        raise ValueError("Truncated CPU hidden window header")
    (length,) = struct.unpack_from("<I", shared)
    if not 0 < length <= HEADER_BYTES - 4:
        raise ValueError("Invalid CPU hidden window header")
    header = json.loads(shared[4 : 4 + length])
    if not isinstance(header, dict):
        raise ValueError("Invalid CPU hidden window header")
    metadata, fields = header.get("metadata"), header.get("fields")
    if not isinstance(metadata, dict) or not isinstance(fields, dict):
        raise ValueError("Invalid CPU hidden window metadata or fields")

    descriptors = {}
    spans = []
    for name in FIELDS:
        descriptor = fields.get(name)
        if not isinstance(descriptor, list) or len(descriptor) != 3:
            raise ValueError(f"Invalid CPU hidden tensor descriptor {name}")
        dtype, shape, offset = descriptor
        if (
            not isinstance(dtype, str)
            or dtype not in DTYPES
            or not isinstance(shape, list)
            or not shape
            or any(type(dim) is not int or dim <= 0 for dim in shape)
            or type(offset) is not int
            or offset < HEADER_BYTES
            or offset % 8
        ):
            raise ValueError(f"Invalid CPU hidden tensor descriptor {name}")
        torch_dtype = getattr(torch, dtype)
        count = math.prod(shape)
        end = offset + count * torch_dtype.itemsize
        if end > len(shared):
            raise ValueError(f"CPU hidden tensor {name} extends beyond the file")
        descriptors[name] = torch_dtype, count, offset, shape
        spans.append((offset, end))
    spans.sort()
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:], strict=False)):
        raise ValueError("CPU hidden window tensor regions overlap")
    return metadata, descriptors


def read_window(path):
    with path.open("rb") as source:
        # Private writes keep the shared tensors unchanged. frombuffer retains
        # the mapping until the CPU tensors are released.
        shared = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY)
    try:
        result, descriptors = _read_header(shared)
    except ValueError:
        shared.close()
        raise
    for name, (dtype, count, offset, shape) in descriptors.items():
        result[name] = torch.frombuffer(
            shared, dtype=dtype, count=count, offset=offset
        ).reshape(shape)
    return result
