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
"""Tail or full draft replay traces from a dedicated, eager Tencent server."""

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
    QSA_LAYERS,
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


def _validate_block(data, config, full=False):
    h, vocab = config["hidden_size"], config["vocab_size"]
    spec = config["dspine2_config"]
    n = data["anchor"].numel()
    shapes = {
        "anchor": (n,),
        "lengths": (n,),
        "labels": (n, NUM_PROPOSALS),
    }
    if full:
        heads = spec["qsa_num_heads"]
        d = h // heads
        k = spec["k_sel"]
        shapes.update(
            position=(n,),
            valid_prev=(n,),
            h_prev=(n, h),
            aux_prev=(n, 5, h),
            kv=(n, 5, 2, k, spec["qsa_num_kv_heads"], spec["qsa_head_dim"]),
            kv_mask=(n, 5, k),
            state=(n, 2, 2 * heads, d, d),
            boundary=(n, 2, 3, h),
            teacher=(n, NUM_PROPOSALS, vocab),
        )
    else:
        shapes.update(
            hidden=(n, NUM_PROPOSALS, h),
            predicted=(n, NUM_PROPOSALS, h),
            spine=(n, NUM_PROPOSALS, spec["qsp_spine_dim"]),
            candidates=(n, NUM_PROPOSALS, spec["pass1_topk_cand"]),
        )
    if not n or set(data) != set(shapes):
        raise ValueError("Incomplete DSPINE2 trace")
    for name, shape in shapes.items():
        x = data[name]
        if tuple(x.shape) != shape:
            raise ValueError(f"Invalid DSPINE2 {name} shape, expected {shape}")
        if name in ("valid_prev", "kv_mask"):
            if x.dtype != torch.bool:
                raise ValueError(f"Expected boolean DSPINE2 {name}")
        elif name not in ("anchor", "labels", "lengths", "candidates", "position"):
            if not x.is_floating_point() or not torch.isfinite(x).all():
                raise ValueError(f"Invalid DSPINE2 {name} features")
        elif x.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected integer DSPINE2 {name}")
        elif name == "lengths":
            if x.min() < 1 or x.max() > NUM_PROPOSALS:
                raise ValueError("Invalid DSPINE2 committed prefix length")
        elif x.min() < 0 or (name != "position" and x.max() >= vocab):
            raise ValueError(f"DSPINE2 {name} outside vocabulary")
    if not full and (data["candidates"].sort(-1).values.diff(dim=-1) == 0).any():
        raise ValueError("Duplicate DSPINE2 candidate IDs")


@torch.no_grad()
def snapshot_prefix(worker, batch):
    """Snapshot the TP=1 eager worker *before* verification mutates the caches."""

    def copy(x):
        return x[:batch].detach().to(device="cpu", copy=True).contiguous()

    valid = worker._g_valid_prev[:batch]
    data = dict(
        anchor=copy(worker._g_anc_tok),
        position=copy(worker._g_anc_pos),
        valid_prev=copy(valid),
        h_prev=copy(worker._g_h_prev),
        aux_prev=copy(worker._g_aux_prev),
    )
    kv, masks = [], []
    for i, lid in enumerate(QSA_LAYERS):
        desc = worker._qsa_kv_descs[lid]
        if desc.kv_quant_mode != 0:
            raise ValueError("Full DSPINE2 capture does not support packed FP4 KV")
        slots = worker._g_qsa_sel[i, :batch].long()
        counts = worker._g_qsa_cnt[i, :batch]
        if (counts < 0).any() or (counts > slots.size(1)).any():
            raise ValueError("Invalid DSPINE2 selection counts")
        mask = (torch.arange(slots.size(1), device=slots.device) < counts[:, None]) & (
            slots >= 0
        )
        safe = slots.masked_fill(~mask, 0)
        pair = []
        for buf, scale in (
            (desc.k_buf, desc.k_global_scale),
            (desc.v_buf, desc.v_global_scale),
        ):
            fp8 = buf.dtype == torch.float8_e4m3fn
            if not fp8 and buf.dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                raise ValueError(
                    "Full DSPINE2 capture requires BF16/FP16/FP32 or E4M3FN KV"
                )
            # Advanced indexing on float8 is unavailable in some torch builds.
            storage = buf.view(torch.uint8) if fp8 else buf
            if desc.is_hnd:
                values = storage[safe // desc.page_size, :, safe % desc.page_size, :]
            else:
                values = storage[safe]
            if fp8:
                values = values.view(buf.dtype).bfloat16()
            pair.append(copy(values.masked_fill(~mask[:, :, None, None], 0) * scale))
        kv.append(torch.stack(pair, 1))
        masks.append(copy(mask))
    data["kv"] = torch.stack(kv, 1)
    data["kv_mask"] = torch.stack(masks, 1)
    slots = worker._g_mamba_slots[:batch].long()
    states = []
    for lid in (34, 38):
        state = worker._gdn_ssm_pools[lid][slots.clamp_min(0)]
        state = state.masked_fill(~(valid & (slots >= 0))[:, None, None, None], 0)
        # Tencent's worker sets gdn_k_last=True, storage is [value,key].
        states.append(copy(state.transpose(-1, -2)))
    data["state"] = torch.stack(states, 1)
    boundary = torch.stack((copy(worker._g_bnd34), copy(worker._g_bnd38)), 1)
    data["boundary"] = boundary.masked_fill(
        ~copy(worker._g_bnd_val)[:, None, :, None], 0
    )
    return data


class TraceWriter:
    """Only TP rank zero writes. Each capture owns a new directory."""

    def __init__(self, directory, draft, target, embedding, head, *, full=False):
        self.full = full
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
            "format": 2 if full else 1,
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
        if self.full:
            data = dict(features)
        else:
            anchor, hidden, predicted, spine, slot_candidates = features
            data = dict(
                anchor=anchor.flatten(),
                hidden=hidden,
                predicted=predicted,
                spine=spine,
                candidates=slot_candidates.transpose(0, 1),
            )
        batch = data["anchor"].numel()
        # Verification commits accepted proposals plus a bonus. The bonus is a
        # valid label for the first rejected slot, never an eighth proposal.
        lengths = lengths.reshape(batch).cpu().long()
        if lengths.min() < 1 or lengths.max() > BLOCK_SIZE:
            raise ValueError("Invalid DSPINE2 verification length")
        lengths = lengths.clamp_max(NUM_PROPOSALS)
        labels = committed.view(batch, BLOCK_SIZE)[:, :NUM_PROPOSALS].cpu().long()
        labels = labels.masked_fill(torch.arange(NUM_PROPOSALS) >= lengths[:, None], 0)
        if self.full:
            # Uncommitted verifier rows belong to rejected continuations.
            data["teacher"] = (
                data["teacher"]
                .cpu()
                .masked_fill(
                    (torch.arange(NUM_PROPOSALS) >= lengths[:, None]).unsqueeze(-1), 0
                )
            )
        data.update(labels=labels, lengths=lengths)
        data = {key: x.detach().cpu().contiguous() for key, x in data.items()}
        _validate_block(data, self.config, self.full)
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

    def __init__(self, directory, source, config, *, full=False):
        self.full = full
        root = Path(directory)
        meta = json.loads((root / "trace.json").read_text(encoding="utf-8"))
        validate_target_config(meta["target"], config)
        if meta["format"] != (2 if full else 1):
            raise ValueError("DSPINE2 trace format does not match the training mode")
        if meta["draft"] != draft_identity(source):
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
            rows.append({key: value[row] for key, value in blocks[path].items()})
        batch = {key: torch.stack([row[key] for row in rows]) for key in rows[0]}
        _validate_block(batch, self.config, self.full)
        return batch
