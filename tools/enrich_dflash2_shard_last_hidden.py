#!/usr/bin/env python3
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
"""Enrich an existing DFlash/DFlash2 ``dflash_aux`` torch_shard store with
post-final-RMSNorm target ``last_hidden_state`` (``dflash_aux_plus_last``).

This avoids re-running speculative rollout when running Phase-1 TV / e2e TV /
LK loss ablations on an already-collected Feature Store: the exact same
``input_ids``, ``loss_mask``, and auxiliary context hidden states are preserved
verbatim while appending the target model's final normalized hidden state via
batched offline prefill.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from verl_speco.checkpoint_tensor import (
    CHECKPOINT_FINGERPRINT_PREFIX,
    checkpoint_fingerprint,
)
from verl_speco.models.target.target_head import TargetHead
from verl_speco.trainer.feature_store import (
    MANIFEST_NAME,
    METADATA_NAME,
    DraftFeatureSample,
    DraftStoredSample,
    TorchShardFeatureStore,
)

logger = logging.getLogger("enrich_dflash2_shard_last_hidden")


def _try_import_torch_npu() -> bool:
    try:
        import torch_npu  # noqa: F401

        return bool(hasattr(torch, "npu") and torch.npu.is_available())
    except ImportError:
        return False


def _resolve_dtype(name: str) -> torch.dtype:
    normalized = str(name).strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in mapping:
        raise ValueError(
            f"Unsupported dtype={name!r}; expected one of {sorted(mapping)}"
        )
    return mapping[normalized]


def _resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if _try_import_torch_npu():
        return "npu:0"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _resolve_text_backbone(model: torch.nn.Module) -> torch.nn.Module:
    """Return the text backbone module yielding post-norm last_hidden_state."""
    inner = getattr(model, "model", None)
    if inner is not None:
        inner_lang = getattr(inner, "language_model", None)
        if isinstance(inner_lang, torch.nn.Module):
            return inner_lang
    lang_model = getattr(model, "language_model", None)
    if isinstance(lang_model, torch.nn.Module):
        return lang_model
    if isinstance(inner, torch.nn.Module):
        return inner
    return model


def _module_input_device(module: torch.nn.Module) -> torch.device:
    embed = getattr(module, "embed_tokens", None)
    weight = getattr(embed, "weight", None)
    if isinstance(weight, torch.Tensor):
        return weight.device
    for param in module.parameters():
        return param.device
    return torch.device("cpu")


def load_target_backbone_and_head(
    target_model_path: str,
    *,
    dtype: torch.dtype,
    device: str,
    device_map: str | None,
    trust_remote_code: bool,
    local_files_only: bool,
    attn_implementation: str | None,
) -> tuple[torch.nn.Module, torch.nn.Module, int]:
    """Load the frozen target text backbone and its lm_head for sanity checks."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(
        target_model_path,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    text_config = getattr(config, "text_config", config)
    hidden_size = int(getattr(text_config, "hidden_size"))

    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
    }
    if attn_implementation:
        load_kwargs["attn_implementation"] = attn_implementation
    if device_map:
        load_kwargs["device_map"] = device_map

    model: torch.nn.Module | None = None
    last_exc: Exception | None = None
    loaders: list[Any] = [AutoModelForCausalLM]
    try:
        from transformers import AutoModelForImageTextToText

        loaders.append(AutoModelForImageTextToText)
    except ImportError:
        pass
    loaders.append(AutoModel)

    for loader in loaders:
        try:
            model = loader.from_pretrained(target_model_path, **load_kwargs)
            break
        except (ValueError, OSError) as exc:
            last_exc = exc
            continue
    if model is None:
        raise RuntimeError(
            f"Failed to load target model from {target_model_path}: {last_exc}"
        ) from last_exc

    if not device_map:
        model = model.to(torch.device(device))
    model.eval().requires_grad_(False)

    backbone = _resolve_text_backbone(model)
    lm_head: torch.nn.Module | None = None
    candidate_head = getattr(model, "lm_head", None)
    if isinstance(candidate_head, torch.nn.Module):
        lm_head = candidate_head
    else:
        get_out_emb = getattr(model, "get_output_embeddings", None)
        if callable(get_out_emb):
            out_emb = get_out_emb()
            if isinstance(out_emb, torch.nn.Module):
                lm_head = out_emb
    if lm_head is None:
        lm_head = TargetHead.from_pretrained(target_model_path).to(
            device=_module_input_device(backbone), dtype=dtype
        )
    lm_head.eval().requires_grad_(False)
    return backbone, lm_head, hidden_size


def _backbone_accepts_position_ids(backbone: torch.nn.Module) -> bool:
    try:
        sig = inspect.signature(backbone.forward)
    except (TypeError, ValueError):
        return False
    if "position_ids" in sig.parameters:
        return True
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _extract_last_hidden_batch(
    backbone: torch.nn.Module,
    id_list: list[torch.Tensor],
    *,
    position_ids_list: Sequence[torch.Tensor | None] | None = None,
    pad_token_id: int = 0,
) -> list[torch.Tensor]:
    """Run one batched right-padded prefill pass returning unpadded [T_i, H]."""
    if not id_list:
        return []
    input_device = _module_input_device(backbone)
    lengths = [int(ids.numel()) for ids in id_list]
    max_len = max(lengths)
    batch_size = len(id_list)

    padded_ids = torch.full(
        (batch_size, max_len),
        int(pad_token_id),
        dtype=torch.long,
        device=input_device,
    )
    attention_mask = torch.zeros(
        (batch_size, max_len), dtype=torch.long, device=input_device
    )
    for row, ids in enumerate(id_list):
        seq_len = lengths[row]
        padded_ids[row, :seq_len] = ids.to(device=input_device, dtype=torch.long)
        attention_mask[row, :seq_len] = 1

    forward_kwargs: dict[str, Any] = {
        "input_ids": padded_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
        "return_dict": True,
    }
    if (
        position_ids_list is not None
        and any(pos is not None for pos in position_ids_list)
        and _backbone_accepts_position_ids(backbone)
    ):
        padded_pos = torch.zeros(
            (batch_size, max_len), dtype=torch.long, device=input_device
        )
        for row, pos in enumerate(position_ids_list):
            seq_len = lengths[row]
            if pos is not None:
                flat_pos = pos.reshape(-1)[:seq_len].to(
                    device=input_device, dtype=torch.long
                )
                padded_pos[row, : flat_pos.numel()] = flat_pos
            else:
                padded_pos[row, :seq_len] = torch.arange(
                    seq_len, dtype=torch.long, device=input_device
                )
        forward_kwargs["position_ids"] = padded_pos

    with torch.inference_mode():
        outputs = backbone(**forward_kwargs)
        hidden = (
            outputs.last_hidden_state
            if hasattr(outputs, "last_hidden_state")
            else outputs[0]
        )

    results: list[torch.Tensor] = []
    for row, seq_len in enumerate(lengths):
        results.append(hidden[row, :seq_len].detach().cpu().contiguous())
    return results


def _sanity_check_alignment(
    lm_head: torch.nn.Module,
    sample: DraftFeatureSample,
    last_hidden: torch.Tensor,
) -> tuple[int, int, int]:
    """Verify post-norm alignment via lm_head(last_h[:-1]) vs input_ids[1:]."""
    seq_len = min(int(sample.input_ids.numel()), int(last_hidden.size(0)))
    if seq_len < 2:
        return 0, 0, 0
    next_ids = sample.input_ids[1:seq_len].long()
    next_mask = sample.loss_mask[1:seq_len].float() > 0.5
    if not bool(next_mask.any()):
        next_mask = torch.ones_like(next_ids, dtype=torch.bool)
    positions = next_mask.nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        return 0, 0, 0

    head_param = next(lm_head.parameters())
    with torch.inference_mode():
        h = last_hidden[: seq_len - 1][positions].to(
            device=head_param.device, dtype=head_param.dtype
        )
        logits = lm_head(h).float()
        targets = next_ids[positions].to(device=logits.device)
        top1 = (logits.argmax(dim=-1) == targets).sum().item()
        k = min(5, int(logits.size(-1)))
        topk = logits.topk(k, dim=-1).indices
        top5 = (topk == targets.unsqueeze(-1)).any(dim=-1).sum().item()
    return int(positions.numel()), int(top1), int(top5)


def enrich_sample_with_last_hidden(
    sample: DraftFeatureSample,
    last_hidden: torch.Tensor,
    *,
    expected_hidden_size: int | None = None,
    source_store: str | None = None,
) -> DraftFeatureSample:
    """Append ``last_hidden`` to a ``dflash_aux`` sample (``dflash_aux_plus_last``)."""
    raw_h = sample.hidden_states
    aux_h = (
        torch.cat(list(raw_h), dim=-1) if isinstance(raw_h, (list, tuple)) else raw_h
    )
    if aux_h.dim() == 3 and aux_h.size(0) == 1:
        aux_h = aux_h.squeeze(0)
    if aux_h.dim() != 2:
        raise ValueError(
            f"Expected 2D aux hidden_states [T, K*H], got shape={tuple(aux_h.shape)}"
        )

    existing_layout = sample.metadata.get("hidden_states_layout")
    if existing_layout not in (None, "dflash_aux"):
        raise ValueError(
            "Expected input sample hidden_states_layout='dflash_aux', "
            f"got {existing_layout!r}"
        )

    target_rows = int(aux_h.size(0))
    if int(last_hidden.size(0)) < target_rows:
        raise ValueError(
            f"Extracted last_hidden rows ({last_hidden.size(0)}) "
            f"< aux rows ({target_rows})"
        )
    aligned_last = (
        last_hidden[:target_rows].to(device="cpu", dtype=aux_h.dtype).contiguous()
    )
    if expected_hidden_size is not None and int(aligned_last.size(-1)) != int(
        expected_hidden_size
    ):
        raise ValueError(
            f"last_hidden dim ({aligned_last.size(-1)}) != "
            f"expected hidden_size ({expected_hidden_size})"
        )
    if not bool(torch.isfinite(aligned_last).all().item()):
        raise ValueError("Extracted target last_hidden_state contains NaN or Inf")

    combined = torch.cat([aux_h.detach().cpu(), aligned_last], dim=-1).contiguous()
    metadata = dict(sample.metadata)
    metadata["hidden_states_layout"] = "dflash_aux_plus_last"
    metadata["last_hidden_state_norm"] = "target_final_norm"
    if source_store is not None:
        metadata["enriched_from_store"] = source_store

    return DraftFeatureSample(
        input_ids=sample.input_ids,
        loss_mask=sample.loss_mask,
        hidden_states=combined,
        algorithm=sample.algorithm,
        schema_version=sample.schema_version,
        last_hidden_states=sample.last_hidden_states,
        target=sample.target,
        target_logprobs=sample.target_logprobs,
        target_logz=sample.target_logz,
        position_ids=sample.position_ids,
        next_token_ids=sample.next_token_ids,
        next_token_loss_mask=sample.next_token_loss_mask,
        metadata=metadata,
    )


def _count_committed_samples(store_dir: Path) -> int:
    manifest_path = store_dir / MANIFEST_NAME
    if not manifest_path.exists():
        return 0
    total = 0
    with manifest_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                total += int(json.loads(line).get("num_samples", 0))
    return total


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_manifest_entries(store_dir: Path) -> list[dict[str, Any]]:
    manifest_path = store_dir / MANIFEST_NAME
    entries: list[dict[str, Any]] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        rel_path = str(item["path"])
        shard_path = store_dir / rel_path
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing source shard file: {shard_path}")
        entries.append(
            {
                "path": rel_path,
                "num_samples": int(item.get("num_samples", 0)),
            }
        )
    return entries


def _hash_source_shards(
    store_dir: Path, entries: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        {
            "path": entry["path"],
            "num_samples": int(entry["num_samples"]),
            "sha256": _sha256_file(store_dir / str(entry["path"])),
        }
        for entry in entries
    ]


def _source_shard_inventory(store_dir: Path) -> list[dict[str, Any]]:
    return _hash_source_shards(store_dir, _source_manifest_entries(store_dir))


def _shards_covering_samples(
    inventory: list[dict[str, Any]], sample_count: int
) -> list[dict[str, Any]]:
    if sample_count <= 0:
        return []
    covered: list[dict[str, Any]] = []
    seen = 0
    for entry in inventory:
        covered.append(entry)
        seen += int(entry["num_samples"])
        if seen >= sample_count:
            break
    return covered


def _resolve_target_model_dir(target_model: str, *, local_files_only: bool) -> Path:
    """Resolve a local checkpoint dir or HF Hub ID to one concrete snapshot path."""
    path = Path(target_model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    snapshot_dir = snapshot_download(
        repo_id=target_model,
        local_files_only=local_files_only,
    )
    return Path(snapshot_dir)


def _module_weights_fingerprint(*modules: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for idx, module in enumerate(modules):
        digest.update(f"module:{idx}\0".encode("utf-8"))
        for name, param in sorted(module.state_dict().items()):
            tensor = param.detach().to(device="cpu").contiguous()
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(str(tuple(tensor.shape)).encode("utf-8") + b"\0")
            digest.update(str(tensor.dtype).encode("utf-8") + b"\0")
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return f"in-memory-sha256-{digest.hexdigest()}"


def _has_multiple_documents(doc_ids: Any) -> bool:
    if doc_ids is None:
        return False
    if isinstance(doc_ids, torch.Tensor):
        flat = doc_ids.reshape(-1)
        return flat.numel() > 1 and int(torch.unique(flat).numel()) > 1
    raw = doc_ids.tolist() if callable(getattr(doc_ids, "tolist", None)) else doc_ids
    if isinstance(raw, (list, tuple)):
        flat_values: list[Any] = []
        stack: list[Any] = [raw]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (list, tuple)):
                stack.extend(cur)
            else:
                flat_values.append(cur)
        return len(set(flat_values)) > 1
    return False


_COMPARABLE_TARGET_FP_PREFIXES = (
    CHECKPOINT_FINGERPRINT_PREFIX,
    "in-memory-sha256-",
)


def _extract_comparable_target_fingerprint(meta: Any) -> str | None:
    if not isinstance(meta, dict):
        return None
    for key in (
        "target_checkpoint_fingerprint",
        "target_model_revision",
        "target_revision",
    ):
        value = meta.get(key)
        if isinstance(value, str) and value.startswith(_COMPARABLE_TARGET_FP_PREFIXES):
            return value
    return None


def _target_fingerprint_scheme(value: str) -> str | None:
    for prefix in _COMPARABLE_TARGET_FP_PREFIXES:
        if value.startswith(prefix):
            return prefix
    return None


def _validate_comparable_target_fingerprint(
    source_fp: str | None,
    current_fp: str,
    *,
    label: str,
) -> None:
    if source_fp is None:
        return
    if _target_fingerprint_scheme(source_fp) != _target_fingerprint_scheme(current_fp):
        raise ValueError(
            f"{label} target checkpoint fingerprint scheme mismatch "
            f"(source={source_fp!r}, current={current_fp!r}); "
            "pass matching target_fingerprint explicitly"
        )
    if source_fp != current_fp:
        raise ValueError(
            f"{label} target checkpoint fingerprint mismatch "
            f"(source={source_fp!r}, current={current_fp!r})"
        )


def _validate_sample_for_prefill(sample: DraftFeatureSample) -> None:
    """Reject packed multi-document or cropped-prefix samples that bias replay."""
    pos = sample.position_ids
    if pos is not None:
        flat_pos = pos.reshape(-1)
        if flat_pos.numel() > 0:
            start_pos = int(flat_pos[0].item())
            if start_pos not in {0, 1}:
                raise ValueError(
                    "Enrichment requires uncropped sequences starting at position 0 or "
                    f"1; got position_ids[0]={start_pos}"
                )
            if flat_pos.numel() > 1:
                step_ones = (flat_pos[1:] - flat_pos[:-1]) == 1
                if not bool(step_ones.all().item()):
                    raise ValueError(
                        "Packed or non-contiguous position_ids are not supported by "
                        "offline prefill enrichment"
                    )
    meta = sample.metadata or {}
    for start_key in ("feature_start", "_verl_feature_start", "hidden_position_start"):
        raw_start = meta.get(start_key)
        if raw_start is not None and int(raw_start) > 0:
            raise ValueError(
                "Cropped-prefix samples are not supported by offline prefill "
                f"enrichment ({start_key}={int(raw_start)})"
            )
    if meta.get("packed") is True or int(meta.get("num_documents", 1) or 1) > 1:
        raise ValueError(
            "Packed multi-document samples are not supported by offline prefill "
            "enrichment"
        )
    for doc_ids in (getattr(sample, "document_ids", None), meta.get("document_ids")):
        if _has_multiple_documents(doc_ids):
            raise ValueError(
                "Multi-document samples are not supported by offline prefill enrichment"
            )


def enrich_store(
    *,
    input_store_path: Path,
    output_store_path: Path,
    backbone: torch.nn.Module,
    lm_head: torch.nn.Module,
    hidden_size: int,
    target_fingerprint: str | None = None,
    batch_size: int = 4,
    max_samples_per_shard: int | None = None,
    limit: int | None = None,
    resume: bool = False,
    sanity_check_samples: int = 8,
    min_sanity_top5: float = 0.30,
    pad_token_id: int = 0,
    log_interval: int = 64,
) -> dict[str, Any]:
    """Enrich a ``dflash_aux`` torch_shard store into ``dflash_aux_plus_last``."""
    if not (input_store_path / MANIFEST_NAME).is_file():
        raise FileNotFoundError(
            f"Input feature store missing {MANIFEST_NAME}: {input_store_path}"
        )
    if input_store_path.resolve() == output_store_path.resolve():
        raise ValueError(
            "input_store_path and output_store_path must be distinct directories"
        )

    if output_store_path.exists():
        existing_manifest = output_store_path / MANIFEST_NAME
        if not resume and any(output_store_path.iterdir()):
            raise FileExistsError(
                f"Output store already exists and is non-empty: {output_store_path} "
                "(pass --resume to continue or choose a new directory)"
            )
        already_done = (
            _count_committed_samples(output_store_path)
            if existing_manifest.exists()
            else 0
        )
    else:
        already_done = 0

    src_store = TorchShardFeatureStore(
        input_store_path, read_only=True, strict_schema=True
    )
    src_keys = list(src_store.iter_keys(shuffle=False))
    if limit is not None:
        src_keys = src_keys[: int(limit)]
    if already_done > len(src_keys):
        raise ValueError(
            f"Output store already has {already_done} samples, "
            f"exceeding input count {len(src_keys)}"
        )

    resolved_target_fp = (
        target_fingerprint
        if target_fingerprint is not None
        else _module_weights_fingerprint(backbone, lm_head)
    )
    manifest_entries = _source_manifest_entries(input_store_path)
    required_entries = _shards_covering_samples(manifest_entries, len(src_keys))

    out_meta_path = output_store_path / METADATA_NAME
    out_meta: dict[str, Any]
    if already_done > 0:
        # Validate immutable source shard digests (only shards required for this
        # run, covering both already-committed and pending samples) and target
        # checkpoint identity before opening a writable TorchShardFeatureStore,
        # which rewrites metadata.json.
        if not out_meta_path.is_file():
            raise ValueError(
                f"Cannot resume without {METADATA_NAME} in {output_store_path}"
            )
        existing_meta = json.loads(out_meta_path.read_text(encoding="utf-8"))
        saved_fp = existing_meta.get("target_checkpoint_fingerprint")
        if not saved_fp:
            raise ValueError(
                "Cannot resume: output metadata missing target_checkpoint_fingerprint"
            )
        _validate_comparable_target_fingerprint(
            saved_fp if _target_fingerprint_scheme(saved_fp) is not None else None,
            resolved_target_fp,
            label="Cannot resume:",
        )
        if saved_fp != resolved_target_fp:
            raise ValueError(
                "Cannot resume: target checkpoint fingerprint mismatch "
                f"(saved={saved_fp!r}, current={resolved_target_fp!r})"
            )
        saved_shards = existing_meta.get("source_shards")
        if not isinstance(saved_shards, list):
            raise ValueError(
                "Cannot resume: output metadata missing or incompatible source_shards"
            )
        if limit is None:
            if len(manifest_entries) != len(saved_shards):
                raise ValueError(
                    "Cannot resume: input store manifest shard count changed "
                    f"(saved={len(saved_shards)}, current={len(manifest_entries)})"
                )
            check_entries = manifest_entries
        else:
            n_req = len(required_entries)
            if len(saved_shards) < n_req:
                raise ValueError(
                    "Cannot resume: output metadata missing or incompatible "
                    "source_shards"
                )
            check_entries = required_entries
        checked_shards = _hash_source_shards(input_store_path, check_entries)
        for saved, current in zip(saved_shards[: len(checked_shards)], checked_shards):
            if (
                saved.get("num_samples") != current["num_samples"]
                or saved.get("sha256") != current["sha256"]
            ):
                raise ValueError(
                    "Cannot resume: input store shard content changed "
                    f"(path={current['path']!r})"
                )
        out_meta = existing_meta
    else:
        src_meta_path = input_store_path / METADATA_NAME
        src_meta: dict[str, Any] = {}
        if src_meta_path.is_file():
            src_meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
        src_fp = _extract_comparable_target_fingerprint(src_meta)
        _validate_comparable_target_fingerprint(
            src_fp, resolved_target_fp, label="Source store"
        )
        current_source_shards = _hash_source_shards(input_store_path, manifest_entries)
        out_meta = dict(src_meta)
        out_meta["hidden_states_layout"] = "dflash_aux_plus_last"
        out_meta["last_hidden_state_norm"] = "target_final_norm"
        out_meta["enriched_from_store"] = str(input_store_path.resolve())
        out_meta["target_checkpoint_fingerprint"] = resolved_target_fp
        out_meta["source_shards"] = current_source_shards

    if max_samples_per_shard is None:
        # Preserve input shard sizing when possible.
        first_entry = manifest_entries[0] if manifest_entries else {}
        max_samples_per_shard = max(1, int(first_entry.get("num_samples", 8)))

    dst_store: TorchShardFeatureStore | None = None

    def _get_dst_store() -> TorchShardFeatureStore:
        nonlocal dst_store
        if dst_store is None:
            dst_store = TorchShardFeatureStore(
                output_store_path,
                max_samples_per_shard=int(max_samples_per_shard),
                metadata=out_meta,
                strict_schema=True,
            )
        return dst_store

    remaining_keys = src_keys[already_done:]
    started = time.perf_counter()
    processed = 0
    last_logged = 0
    sanity_checked = 0
    sanity_tokens = 0
    sanity_top1 = 0
    sanity_top5 = 0
    sanity_verified = sanity_check_samples <= 0
    pending_before_sanity: list[DraftStoredSample | dict[str, Any]] = []

    source_store_str = str(input_store_path.resolve())
    for batch_start in range(0, len(remaining_keys), max(1, int(batch_size))):
        batch_keys = remaining_keys[batch_start : batch_start + max(1, int(batch_size))]
        batch_samples: list[DraftFeatureSample] = []
        for key in batch_keys:
            raw_sample = src_store.read(key)
            if not isinstance(raw_sample, DraftFeatureSample):
                raise TypeError(
                    f"Expected DraftFeatureSample, got {type(raw_sample).__name__}"
                )
            _validate_sample_for_prefill(raw_sample)
            sample_fp = _extract_comparable_target_fingerprint(raw_sample.metadata)
            _validate_comparable_target_fingerprint(
                sample_fp, resolved_target_fp, label="Sample"
            )
            batch_samples.append(raw_sample)
        last_hidden_list = _extract_last_hidden_batch(
            backbone,
            [sample.input_ids for sample in batch_samples],
            position_ids_list=[sample.position_ids for sample in batch_samples],
            pad_token_id=pad_token_id,
        )

        enriched_batch: list[DraftStoredSample | dict[str, Any]] = []
        for sample, last_h in zip(batch_samples, last_hidden_list):
            if not sanity_verified and sanity_checked < sanity_check_samples:
                tok, t1, t5 = _sanity_check_alignment(lm_head, sample, last_h)
                sanity_tokens += tok
                sanity_top1 += t1
                sanity_top5 += t5
                sanity_checked += 1
            enriched_batch.append(
                enrich_sample_with_last_hidden(
                    sample,
                    last_h,
                    expected_hidden_size=hidden_size,
                    source_store=source_store_str,
                )
            )

        if not sanity_verified:
            # Hold early batches in memory until the alignment gate passes so a
            # failed sanity check never commits corrupt shards to manifest.jsonl.
            pending_before_sanity.extend(enriched_batch)
            if sanity_checked >= sanity_check_samples or batch_start + len(
                batch_keys
            ) >= len(remaining_keys):
                top1_acc = sanity_top1 / max(sanity_tokens, 1)
                top5_acc = sanity_top5 / max(sanity_tokens, 1)
                logger.info(
                    "[sanity check] samples=%d tokens=%d top1_acc=%.4f top5_acc=%.4f",
                    sanity_checked,
                    sanity_tokens,
                    top1_acc,
                    top5_acc,
                )
                if sanity_tokens > 0 and top5_acc < min_sanity_top5:
                    raise RuntimeError(
                        "Target last_hidden alignment sanity check failed: "
                        f"top1_acc={top1_acc:.4f}, "
                        f"top5_acc={top5_acc:.4f} < {min_sanity_top5:.4f}. "
                        "Verify final RMSNorm and lm_head/backbone pairing."
                    )
                sanity_verified = True
                _get_dst_store().write_many(pending_before_sanity)
                processed += len(pending_before_sanity)
                pending_before_sanity.clear()
        else:
            _get_dst_store().write_many(enriched_batch)
            processed += len(enriched_batch)

        if processed > 0 and (
            processed - last_logged >= max(1, int(log_interval))
            or processed == len(remaining_keys)
        ):
            elapsed = max(time.perf_counter() - started, 1e-6)
            logger.info(
                "Enriched %d/%d samples (total=%d/%d, %.2f samples/s)",
                processed,
                len(remaining_keys),
                already_done + processed,
                len(src_keys),
                processed / elapsed,
            )
            last_logged = processed

    if dst_store is not None:
        dst_store.flush()
    elapsed = time.perf_counter() - started
    summary = {
        "input_store": str(input_store_path),
        "output_store": str(output_store_path),
        "total_samples": len(src_keys),
        "resumed_samples": already_done,
        "newly_enriched": processed,
        "elapsed_s": round(elapsed, 3),
        "sanity_samples": sanity_checked,
        "sanity_tokens": sanity_tokens,
        "sanity_top1_acc": round(sanity_top1 / max(sanity_tokens, 1), 6)
        if sanity_tokens > 0
        else None,
        "sanity_top5_acc": round(sanity_top5 / max(sanity_tokens, 1), 6)
        if sanity_tokens > 0
        else None,
    }
    logger.info("Done: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Append post-norm target last_hidden_state to an existing "
            "DFlash/DFlash2 torch_shard store."
        )
    )
    parser.add_argument(
        "--input-store",
        type=Path,
        required=True,
        help=(
            "Existing torch_shard Feature Store with hidden_states_layout='dflash_aux'."
        ),
    )
    parser.add_argument(
        "--output-store",
        type=Path,
        required=True,
        help=(
            "Output torch_shard directory to write "
            "hidden_states_layout='dflash_aux_plus_last'."
        ),
    )
    parser.add_argument(
        "--target-model",
        type=str,
        required=True,
        help="Local HuggingFace checkpoint directory for the target model.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-samples-per-shard", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Optional HF device_map (e.g. 'auto' across 2 NPUs for 27B models).",
    )
    parser.add_argument("--attn-implementation", type=str, default=None)
    parser.add_argument("--pad-token-id", type=int, default=0)
    parser.add_argument("--sanity-check-samples", type=int, default=8)
    parser.add_argument("--min-sanity-top5", type=float, default=0.30)
    parser.add_argument("--log-interval", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--allow-remote-hub",
        action="store_true",
        help="Allow HF Hub downloads (disabled by default for offline containers).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    dtype = _resolve_dtype(args.dtype)
    device = _resolve_device(args.device)
    logger.info(
        "Loading target model %s (dtype=%s, device=%s, device_map=%s)",
        args.target_model,
        dtype,
        device,
        args.device_map,
    )
    resolved_model_dir = _resolve_target_model_dir(
        args.target_model,
        local_files_only=not args.allow_remote_hub,
    )
    target_fp = checkpoint_fingerprint(resolved_model_dir)
    backbone, lm_head, hidden_size = load_target_backbone_and_head(
        str(resolved_model_dir),
        dtype=dtype,
        device=device,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        local_files_only=True,
        attn_implementation=args.attn_implementation,
    )
    enrich_store(
        input_store_path=args.input_store,
        output_store_path=args.output_store,
        backbone=backbone,
        lm_head=lm_head,
        hidden_size=hidden_size,
        target_fingerprint=target_fp,
        batch_size=args.batch_size,
        max_samples_per_shard=args.max_samples_per_shard,
        limit=args.limit,
        resume=args.resume,
        sanity_check_samples=args.sanity_check_samples,
        min_sanity_top5=args.min_sanity_top5,
        pad_token_id=args.pad_token_id,
        log_interval=args.log_interval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
