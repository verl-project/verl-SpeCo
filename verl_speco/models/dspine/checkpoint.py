# Copyright 2026 The verl-SpeCo contributors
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
"""Load DSpine training checkpoints and export a BF16 draft for serving."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file

from verl_speco.trainer.checkpoint import (
    get_drafter_checkpoint_metadata,
    is_pretrained_drafter_checkpoint,
)

from ..dflash.configuration_dflash import is_dspine_config

# The rollout target supplies the vocabulary embedding and the output head. Only
# the embedding is registered on the SpeCo draft model itself.
_TARGET_EMBEDDING = "embed_tokens.weight"
_VERSIONS = (
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
)
_TERMINAL_WEIGHT = "selected_prefix_bridge.out.weight"


def _validate_control_tensors(state: dict[str, torch.Tensor]) -> None:
    for name in _VERSIONS:
        value = state.get(name)
        if (
            value is None
            or value.dtype != torch.int64
            or value.shape != ()
            or value.item() != 1
        ):
            raise ValueError(f"DSpine requires scalar int64 {name}=1")
    terminal = state.get(_TERMINAL_WEIGHT)
    if terminal is None or torch.count_nonzero(terminal).item() != 0:
        raise ValueError(
            f"DSpine terminal-disabled checkpoints require a zero {_TERMINAL_WEIGHT}"
        )


def _validate_shapes(
    state: dict[str, torch.Tensor], expected: dict[str, torch.Size]
) -> None:
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    if missing or unexpected:
        raise ValueError(
            f"DSpine checkpoint key mismatch: missing={missing}, unexpected={unexpected}"
        )
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or expected[name] != tensor.shape:
            raise ValueError(
                f"DSpine checkpoint shape mismatch for {name}, expected {tuple(expected[name])}"
            )
        if name not in _VERSIONS and not tensor.is_floating_point():
            raise ValueError(
                f"DSpine checkpoint weight {name} must be floating point, got {tensor.dtype}"
            )


def dspine_runtime_state(
    draft_state: dict[str, torch.Tensor],
    expected_shapes: dict[str, torch.Size] | None = None,
) -> dict[str, torch.Tensor]:
    """Project the unwrapped training draft state onto the full runtime checkpoint."""
    state = {
        name: value for name, value in draft_state.items() if name != _TARGET_EMBEDDING
    }
    if expected_shapes is not None:
        _validate_shapes(state, expected_shapes)
    _validate_control_tensors(state)
    return state


def _load_shard(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True)


def _checkpoint_shards(directory: Path) -> dict[Path, set[str] | None]:
    formats = ("model.safetensors", "pytorch_model.bin")
    entries = [
        path
        for filename in formats
        for path in (directory / filename, directory / f"{filename}.index.json")
        if path.is_file()
    ]
    if not entries:
        raise FileNotFoundError(f"No Hugging Face weights found in {directory}")
    if len(entries) != 1:
        raise ValueError(f"Ambiguous DSpine weight files in {directory}: {entries}")
    entry = entries[0]
    if entry.suffix != ".json":
        if not entry.stat().st_size:
            raise ValueError(f"Empty DSpine weights: {entry}")
        return {entry: None}
    index = json.loads(entry.read_text())
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid DSpine weight map: {entry}")
    by_file: dict[Path, set[str]] = {}
    for name, filename in weight_map.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"Invalid DSpine shard name in {entry}")
        by_file.setdefault(directory / filename, set()).add(name)
    for path in by_file:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty DSpine shard: {path}")
    return dict(by_file)


def _check_complete(directory: Path) -> None:
    # Both an alias named draft_step_N and its target can carry a managed step number.
    resolved = directory.resolve()
    names = (directory, resolved) if directory.name != resolved.name else (directory,)
    if not all(is_pretrained_drafter_checkpoint(path) for path in names) or (
        (directory / "metadata.json").exists()
        and get_drafter_checkpoint_metadata(directory).get("complete") is not True
    ):
        raise ValueError(f"Incomplete training checkpoint: {directory}")


def check_resume_source(directory: Path, draft: Path) -> None:
    """Protect newer complete steps while allowing a retry past an interrupted write."""

    def validate(path):
        _check_complete(path)
        # Opening the header also detects a truncated body without loading model tensors.
        for shard, expected in _checkpoint_shards(path).items():
            if shard.suffix == ".safetensors":
                try:
                    with safe_open(shard, framework="pt", device="cpu") as handle:
                        keys = set(handle.keys())
                except SafetensorError as exc:
                    raise ValueError(f"Unreadable DSpine shard: {shard}") from exc
                if not keys or (expected is not None and keys != expected):
                    raise ValueError(f"Incomplete DSpine shard: {shard}")

    resolved_draft = draft.resolve()
    candidates = sorted(
        (
            (int(suffix), path)
            for path in directory.glob("draft_step_*")
            if (suffix := path.name.removeprefix("draft_step_")).isdigit()
            and path.is_dir()
        ),
        reverse=True,
    )
    for _, path in candidates:
        try:
            validate(path)
        except (ValueError, OSError):
            continue
        if path.resolve() != resolved_draft:
            raise ValueError(
                f"Output already has checkpoints. Resume from {path} or use a fresh RUN."
            )
        if path.name != draft.name:
            _check_complete(draft)
        return
    validate(draft)


def _read_checkpoint(directory: Path) -> dict[str, torch.Tensor]:
    state = {}
    for filename, expected in _checkpoint_shards(directory).items():
        shard = _load_shard(filename)
        if expected is not None and set(shard) != expected:
            raise ValueError(
                f"DSpine index and shard disagree for {filename}: {sorted(set(shard) ^ expected)}"
            )
        state.update(shard)
    return state


def load_dspine_checkpoint(
    draft_model: torch.nn.Module, model_path: str | Path, *, assign: bool = False
) -> None:
    """Load only a complete DSpine checkpoint, with no aliasing or partial-key fallback.

    ``assign=True`` allows CPU validation on a meta model backed by safetensors
    memory maps. Training uses normal in-place loading into the model's dtype.
    """
    directory = Path(model_path)
    _check_complete(directory)
    config = json.loads((directory / "config.json").read_text())
    if not is_dspine_config(config) or config.get("model_type") != "qwen3":
        raise ValueError(f"Expected a Qwen3 DSpineDraftModel checkpoint in {directory}")
    state = _read_checkpoint(directory)
    expected = dict(draft_model.state_dict())
    embedding = expected.pop(_TARGET_EMBEDDING)
    shapes = {name: tensor.shape for name, tensor in expected.items()}
    _validate_shapes(state, shapes)
    _validate_control_tensors(state)
    # Satisfy strict loading with the existing target-owned embedding. A plain
    # DFlash checkpoint can never get here even if its backbone is identical.
    state[_TARGET_EMBEDDING] = embedding
    draft_model.load_state_dict(state, strict=True, assign=assign)
    # Persist only the small shape manifest as a Python attribute. It is still
    # available after sharding, without a second all-gather at publish time.
    draft_model.dspine_runtime_shapes = shapes


def _set_mrv2_refinement(raw_config: dict) -> None:
    """Describe exact last-write refinement for upstream vLLM's Tencent layout."""
    draft = raw_config["dflash_config"]
    depth = raw_config["num_hidden_layers"]
    # DSpineConfig also accepts sparse feature layers for SpeCo training.
    # Only the complete causal layout has an equivalent upstream serving mode.
    all_layers = list(range(1, depth + 1))
    if (
        raw_config.get("is_causal") is False
        or draft["selected_prefix_feature_layers"] != all_layers
    ):
        return
    expected = {
        "mode": "serial_table",
        "first_exact": depth - 1,
        "head_topk": draft["selected_prefix_last_write_refine"]["head_topk"],
    }
    if "code_bridge_second_pass" not in raw_config:
        raw_config["code_bridge_second_pass"] = expected
        return
    actual = raw_config["code_bridge_second_pass"]
    if not isinstance(actual, dict) or any(
        actual.get(key) != value for key, value in expected.items()
    ):
        raise ValueError(
            f"Conflicting DSpine code_bridge_second_pass: {actual!r}, expected {expected!r}"
        )


def export_dspine_checkpoint(source: Path, destination: Path) -> None:
    """Write one BF16 safetensors file while preserving the full-precision resume checkpoint."""
    from . import DSpineConfig, DSpineDraftModel

    if destination.exists():
        raise FileExistsError(
            f"Choose a new directory for the serving export: {destination}"
        )
    _check_complete(source)
    config = DSpineConfig.from_pretrained(source)
    raw_config = json.loads((source / "config.json").read_text())
    _set_mrv2_refinement(raw_config)
    # The target owns the embedding. A meta model validates draft shapes without
    # allocating a target-sized embedding or an additional copy of the backbone.
    with torch.device("meta"):
        model = DSpineDraftModel(config)
    load_dspine_checkpoint(model, source, assign=True)
    state = dspine_runtime_state(model.state_dict(), model.dspine_runtime_shapes)
    weights = {}
    for name, tensor in state.items():
        if tensor.is_floating_point():
            tensor = tensor.bfloat16().contiguous()
            for chunk in tensor.reshape(-1).split(1024 * 1024):
                if not torch.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite BF16 serving weight: {name}")
        weights[name] = tensor
    raw_config["architectures"] = config.architectures
    raw_config["torch_dtype"] = "bfloat16"
    if "dtype" in raw_config:
        raw_config["dtype"] = "bfloat16"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "draft"
        stage.mkdir()
        save_file(weights, stage / "model.safetensors", metadata={"format": "pt"})
        (stage / "config.json").write_text(json.dumps(raw_config, indent=2) + "\n")
        stage.rename(destination)
