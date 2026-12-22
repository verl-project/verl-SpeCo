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
"""Frozen-backbone traces from a dedicated, eager Tencent DSpine2 server."""

import hashlib
import json
import uuid
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from verl_speco.integration.dspine2 import (
    BLOCK_SIZE,
    NUM_PROPOSALS,
    read_config,
    validate_draft_config,
    validate_target_config,
)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def draft_identity(directory):
    return {
        name: digest(directory / name) for name in ("config.json", "model.safetensors")
    }


def _validate_block(data, config):
    h, vocab = config["hidden_size"], config["vocab_size"]
    spec = config["dspine2_config"]
    n = data["anchor"].numel()
    shapes = {
        "anchor": (n,),
        "lengths": (n,),
        "labels": (n, NUM_PROPOSALS),
        "hidden": (n, NUM_PROPOSALS, h),
        "predicted": (n, NUM_PROPOSALS, h),
        "spine": (n, NUM_PROPOSALS, spec["qsp_spine_dim"]),
        "candidates": (n, NUM_PROPOSALS, spec["pass1_topk_cand"]),
    }
    if not n or set(data) != set(shapes):
        raise ValueError("Incomplete DSPINE2 trace")
    for name, shape in shapes.items():
        x = data[name]
        if tuple(x.shape) != shape:
            raise ValueError(f"Invalid DSPINE2 {name} shape, expected {shape}")
        if name in ("hidden", "predicted", "spine"):
            if not x.is_floating_point() or not torch.isfinite(x).all():
                raise ValueError(f"Invalid DSPINE2 {name} features")
        elif x.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected integer DSPINE2 {name}")
        elif name == "lengths":
            if x.min() < 1 or x.max() > NUM_PROPOSALS:
                raise ValueError("Invalid DSPINE2 committed prefix length")
        elif x.min() < 0 or x.max() >= vocab:
            raise ValueError(f"DSPINE2 {name} outside vocabulary")
    if (data["candidates"].sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Duplicate DSPINE2 candidate IDs")


class TraceWriter:
    """Only TP rank zero writes. Each capture owns a new directory."""

    def __init__(self, directory, draft, target, embedding, head):
        self.root = Path(directory)
        source = Path(draft)
        self.config = read_config(source)
        validate_draft_config(self.config)
        target_config = read_config(Path(target))
        validate_target_config(target_config, self.config)
        self.root.mkdir(parents=True, exist_ok=False)
        self.step = 0
        vocab = self.root / "vocab.safetensors"
        save_file(
            {
                "embedding": embedding.detach().cpu().contiguous(),
                "head": head.detach().cpu().contiguous(),
            },
            vocab,
        )
        self.identity = {
            "format": 1,
            "capture": uuid.uuid4().hex,
            "target": target_config,
            "draft": draft_identity(source),
            "vocab": digest(vocab),
        }
        (self.root / "trace.json").write_text(
            json.dumps(self.identity), encoding="utf-8"
        )

    @torch.no_grad()
    def write(self, features, committed, lengths):
        anchor, hidden, predicted, spine, slot_candidates = features
        batch = anchor.numel()
        # Verification commits accepted proposals plus a bonus. The bonus is a
        # valid label for the first rejected slot, never an eighth proposal.
        lengths = lengths.reshape(batch).cpu().long()
        if lengths.min() < 1 or lengths.max() > BLOCK_SIZE:
            raise ValueError("Invalid DSPINE2 verification length")
        lengths = lengths.clamp_max(NUM_PROPOSALS)
        labels = committed.view(batch, BLOCK_SIZE)[:, :NUM_PROPOSALS].cpu().long()
        labels = labels.masked_fill(torch.arange(NUM_PROPOSALS) >= lengths[:, None], 0)
        data = {
            "anchor": anchor.reshape(batch),
            "hidden": hidden,
            "predicted": predicted,
            "spine": spine,
            "candidates": slot_candidates.transpose(0, 1),
            "labels": labels,
            "lengths": lengths,
        }
        data = {key: x.detach().cpu().contiguous() for key, x in data.items()}
        _validate_block(data, self.config)
        path = self.root / f"block-{self.step:09d}.safetensors"
        tmp = path.with_suffix(".tmp")
        save_file(
            data,
            tmp,
            metadata={
                "capture": self.identity["capture"],
                "vocab": self.identity["vocab"],
                "draft": self.identity["draft"]["model.safetensors"],
            },
        )
        tmp.rename(path)
        self.step += 1


class TraceDataset:
    """Content-identified offline records, with a memory-mapped target vocabulary."""

    def __init__(self, directory, source, config):
        root = Path(directory)
        meta = json.loads((root / "trace.json").read_text(encoding="utf-8"))
        validate_target_config(meta["target"], config)
        if meta["format"] != 1 or meta["draft"] != draft_identity(source):
            raise ValueError("DSPINE2 traces do not match source draft")
        vocab = root / "vocab.safetensors"
        if meta["vocab"] != digest(vocab):
            raise ValueError("DSPINE2 target vocabulary changed")
        self.vocab = load_file(vocab)
        shape = (config["vocab_size"], config["hidden_size"])
        for key in ("head", "embedding"):
            weight = self.vocab[key]
            if weight.shape != shape or not weight.is_floating_point():
                raise ValueError(f"Invalid DSPINE2 target {key}")
        self.config = config
        self.rows: list[tuple[Path, int]] = []
        fingerprint = hashlib.sha256((root / "trace.json").read_bytes())
        for path in sorted(root.glob("block-*.safetensors")):
            with safe_open(path, framework="pt") as f:
                if f.metadata() != {
                    "capture": meta["capture"],
                    "vocab": meta["vocab"],
                    "draft": meta["draft"]["model.safetensors"],
                }:
                    raise ValueError(f"Mixed DSPINE2 sources at {path}")
                count = f.get_slice("anchor").get_shape()[0]
            fingerprint.update(digest(path).encode())
            self.rows.extend((path, row) for row in range(count))
        if not self.rows:
            raise ValueError("No DSPINE2 verification traces")
        self.identity = fingerprint.hexdigest()

    def batch(self, indices):
        blocks = {}
        rows = []
        for index in indices:
            path, row = self.rows[index]
            if path not in blocks:
                blocks[path] = load_file(path)
                _validate_block(blocks[path], self.config)
            rows.append({key: value[row] for key, value in blocks[path].items()})
        return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
