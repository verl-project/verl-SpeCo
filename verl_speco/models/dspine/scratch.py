# Copyright 2026 The verl-SpeCo contributors
# SPDX-License-Identifier: Apache-2.0

"""Build a fresh Qwen3 DSpine checkpoint from architecture and the frozen target LM head."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from verl_speco.checkpoint_tensor import _load_checkpoint_tensor


_CHUNK = 2048
_BRIDGE = "selected_prefix_bridge."


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _output_head(target, tied):
    index = target / "model.safetensors.index.json"
    single = target / "model.safetensors"
    if index.is_file() == single.is_file():
        raise ValueError(f"Expected one safetensors layout in {target}")
    if index.is_file():
        keys = json.loads(index.read_bytes())["weight_map"]
    else:
        with safe_open(single, framework="pt", device="cpu") as file:
            keys = file.keys()
    key = (
        "model.embed_tokens.weight"
        if tied and "lm_head.weight" not in keys
        else "lm_head.weight"
    )
    if key not in keys:
        raise ValueError(f"Missing target output head {key} in {target}")
    if index.is_file() and Path(keys[key]).name != keys[key]:
        raise ValueError(f"Invalid target output head shard in {index}")
    return key, _load_checkpoint_tensor(str(target), key)


def _update_hash(hasher, tensor):
    hasher.update(memoryview(tensor.contiguous().reshape(-1).view(torch.uint8).numpy()))


def _transfer_space(head, code_size):
    # Appendix A: row normalise, centre, fit PCA, whiten, then normalise per token.
    # Keep the 8B target memory-mapped and never materialise the full head as FP32.
    vocab, width = head.shape
    if not 0 < code_size <= min(vocab - 1, width):
        raise ValueError("Transfer-space dimension exceeds the centered head rank")
    digest = hashlib.sha256()
    summed = torch.zeros(width, dtype=torch.float64)
    gram = torch.zeros((width, width), dtype=torch.float64)
    print(
        f"Scratch init: fitting frozen LM-head PCA on CPU ({vocab} x {width})",
        flush=True,
    )
    for raw in head.split(_CHUNK):
        _update_hash(digest, raw)
        rows = F.normalize(raw.double(), dim=-1)
        summed.add_(rows.sum(dim=0))
        gram.addmm_(rows.T, rows)
    mean = summed / vocab
    centered = gram.addr_(mean, mean, alpha=-vocab)
    if not torch.isfinite(centered).all():
        raise ValueError("Nonfinite target output embeddings")
    eigval, eigvec = torch.linalg.eigh(centered)
    values = eigval[-code_size:].flip((0,))
    if values.min().item() <= 0:
        raise ValueError(
            "Zero retained eigenvalue in the frozen LM-head transfer space"
        )
    basis = eigvec[:, -code_size:].flip((1,)).contiguous()
    # PCA directions have arbitrary signs. Use the same convention for all readouts and codes.
    pivots = basis.abs().argmax(dim=0, keepdim=True)
    basis.mul_(basis.gather(0, pivots).sign())
    readout = basis.T.contiguous().to(torch.bfloat16)
    projection = basis * values.rsqrt()
    table = torch.empty((vocab, code_size), dtype=torch.bfloat16)
    for i, raw in enumerate(head.split(_CHUNK)):
        start = i * _CHUNK
        rows = F.normalize(raw.double(), dim=-1) - mean
        codes = F.normalize(rows @ projection, dim=-1)
        table[start : start + len(codes)].copy_(codes)
    return readout, table, digest.hexdigest()


def _scratch_state(config, readout, codebook, std, seed):
    from verl_speco.models.dspine import DSpineDraftModel
    from verl_speco.models.dspine.checkpoint import dspine_runtime_state

    with torch.device("meta"):
        expected = DSpineDraftModel(config).state_dict()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    zero = {
        _BRIDGE + s
        for s in (
            "feature_write_weights",
            "predecessor_gate.weight",
            "gate.bias",
            "out.weight",
        )
    }
    state = {}
    for name, template in sorted(expected.items()):
        shape = template.shape
        if name == "embed_tokens.weight":
            continue  # SpeCo will load the frozen target embedding; the worker likewise shares it.
        if name.endswith("_version") and shape == () and template.dtype == torch.int64:
            value = torch.ones((), dtype=torch.int64)
        elif name == _BRIDGE + "codebook":
            value = codebook
        elif name == _BRIDGE + "read_weight":
            value = readout
        elif name == _BRIDGE + "early_read_weights":
            value = readout.expand(shape).clone()
        elif name in zero:
            value = torch.zeros(shape, dtype=torch.bfloat16)
        elif name.endswith("norm.weight") and len(shape) == 1:
            value = torch.ones(shape, dtype=torch.bfloat16)
        elif name.endswith(".weight") and len(shape) == 2:
            value = torch.empty(shape, dtype=torch.bfloat16)
            # Generate full-precision normals and round once, bounded by 16 MiB scratch space.
            for part in value.view(-1).split(1 << 22):
                part.copy_(
                    torch.randn(part.shape, dtype=torch.float32, generator=rng).mul_(
                        std
                    )
                )
        else:
            raise ValueError(f"Missing scratch initialization rule for {name} {shape}")
        state[name] = value.contiguous()
    shapes = {k: v.shape for k, v in expected.items() if k != "embed_tokens.weight"}
    return dspine_runtime_state(state, shapes)


@torch.no_grad()
def create_scratch_init(*, target, draft_config, output, seed=42):
    """Return an atomic, validated scratch checkpoint; only the official draft config is read."""
    from verl_speco.models.dflash.configuration_dflash import is_dspine_config
    from verl_speco.models.dspine import DSpineConfig

    target = Path(target).resolve()
    arch_path = Path(draft_config).resolve()
    if arch_path.is_dir():
        arch_path = arch_path / "config.json"
    output = Path(output).resolve()
    config_bytes = arch_path.read_bytes()
    architecture = json.loads(config_bytes)
    if not is_dspine_config(architecture) or architecture.get("model_type") != "qwen3":
        raise ValueError("Expected Qwen3 DSpineDraftModel architecture JSON")
    config = DSpineConfig.from_dict(architecture)
    runtime_config_bytes = config_bytes
    if architecture["architectures"] != config.architectures:
        architecture["architectures"] = config.architectures
        runtime_config_bytes = (json.dumps(architecture, indent=2) + "\n").encode()
    target_config = target / "config.json"
    tgt = json.loads(target_config.read_text())
    if tgt.get("model_type") != "qwen3" or (
        tgt["vocab_size"],
        tgt["hidden_size"],
        tgt["num_hidden_layers"],
    ) != (config.vocab_size, config.hidden_size, config.num_target_layers):
        raise ValueError("Target and DSpine architecture dimensions must match")
    if output == target or output == arch_path.parent:
        raise ValueError("A scratch checkpoint needs its own output directory")
    code_size = int(config.dflash_config["selected_prefix_code_bridge"]["code_size"])
    std = float(
        architecture.get("initializer_range", tgt.get("initializer_range", 0.02))
    )
    if not 0 < std < float("inf"):
        raise ValueError("Invalid initializer_range")
    record = dict(
        init="scratch",
        format_version=1,
        seed=int(seed),
        draft_config_sha256=hashlib.sha256(config_bytes).hexdigest(),
        target_config_sha256=_sha(target_config),
        backbone_init="normal",
        backbone_std=std,
        transfer_dim=code_size,
        transfer_space="row_l2_centered_pca_whiten_row_l2",
        pca_dtype="float64",
        checkpoint_dtype="bfloat16",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    name, head = _output_head(target, tgt.get("tie_word_embeddings"))
    dtype = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}.get(
        head.dtype
    )
    if tuple(head.shape) != (config.vocab_size, config.hidden_size) or not dtype:
        raise ValueError(f"Unexpected target output head: {head.shape} {head.dtype}")
    record.update(target_head_key=name, target_head_dtype=dtype)
    if output.exists():
        provenance = json.loads((output / "init_provenance.json").read_text())
        digest = hashlib.sha256()
        for chunk in head.split(_CHUNK):
            _update_hash(digest, chunk)
        if (
            any(provenance.get(k) != v for k, v in record.items())
            or digest.hexdigest() != provenance["target_head_sha256"]
            or _sha(output / "config.json")
            != hashlib.sha256(runtime_config_bytes).hexdigest()
            or _sha(output / "model.safetensors") != provenance["checkpoint_sha256"]
        ):
            raise ValueError(
                f"Existing scratch init differs from the requested inputs: {output}"
            )
        return output
    readout, codebook, head_hash = _transfer_space(head, code_size)
    record["target_head_sha256"] = head_hash
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        state = _scratch_state(config, readout, codebook, std, seed)
        (stage / "config.json").write_bytes(runtime_config_bytes)
        weights = stage / "model.safetensors"
        save_file(state, weights)
        del state
        record["checkpoint_sha256"] = _sha(weights)
        (stage / "init_provenance.json").write_text(json.dumps(record, indent=2) + "\n")
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Frozen Qwen3 target directory")
    parser.add_argument(
        "draft_config", type=Path, help="DSpine config.json or its directory"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    print(create_scratch_init(**vars(parser.parse_args())))
