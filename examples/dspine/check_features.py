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
"""Check saved DSpine training rows against source JSONL and a local Qwen3 target."""

import argparse
import json
from contextlib import ExitStack, closing
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModel

from verl_speco.trainer.feature_store import (
    JsonlTokenReplayFeatureStore,
    VllmSafetensorsFeatureStore,
)


def check_sample(sample, source, backbone, layers, args):
    meta = sample.metadata
    if (
        sample.algorithm != "DSPINE"
        or meta.get("target_layer_ids") != layers
        or meta.get("hidden_states_layout") != "dflash_aux_plus_last"
        or meta.get("last_hidden_state_norm") != "target_final_norm"
    ):
        raise ValueError("Unexpected DSpine feature layout or target layers")

    positions = torch.as_tensor(meta["hidden_positions"], dtype=torch.long)
    start, end = meta["feature_start"], meta["feature_end"]
    if not 0 <= start < end <= source.input_ids.numel() or not torch.equal(
        positions, torch.arange(start, end)
    ):
        raise ValueError("Saved feature positions do not cover the recorded source window")
    for name in ("input_ids", "position_ids", "loss_mask"):
        if not torch.equal(getattr(sample, name), getattr(source, name)[positions]):
            raise ValueError(f"Saved {name} differs from source JSONL at the captured positions")

    # Decoder outputs are raw residuals, including the final decoder output if
    # selected. Hugging Face applies the target's final RMSNorm in last_hidden_state.
    by_layer = {}

    def collect(layer):
        def save(_module, _inputs, output):
            residual = output[0] if isinstance(output, tuple) else output
            by_layer[layer] = residual[0, start:end].float().cpu()

        return save

    with torch.inference_mode(), ExitStack() as hooks:
        for layer in layers:
            hooks.enter_context(backbone.layers[layer].register_forward_hook(collect(layer)))
        outputs = backbone(
            input_ids=source.input_ids[None, :end].to(args.device),
            attention_mask=source.attention_mask[None, :end].to(args.device),
            position_ids=source.position_ids[None, :end].to(args.device),
            use_cache=False,
        )
    references = [by_layer[layer] for layer in layers] + [outputs.last_hidden_state[0, start:end].float().cpu()]
    width = backbone.config.hidden_size
    if sample.hidden_states.shape != (len(positions), len(references) * width):
        raise ValueError(f"Unexpected saved hidden shape: {tuple(sample.hidden_states.shape)}")

    for name, actual, ref in zip(
        [*layers, "final_norm"], sample.hidden_states.split(width, dim=-1), references, strict=True
    ):
        actual = actual.float()
        ref_norm = ref.norm(dim=-1)
        error = (actual - ref).norm(dim=-1)
        cosine = F.cosine_similarity(actual, ref, dim=-1)
        cosine = torch.where((ref_norm == 0) & (error == 0), 1.0, cosine)
        worst_cosine = cosine.min().item()
        worst_rel_l2 = (error / ref_norm.clamp_min(1e-12)).max().item()
        print(f"layer={name} min_token_cosine={worst_cosine:.6f} max_token_relative_l2={worst_rel_l2:.6g}")
        if not (worst_cosine >= args.min_cosine and worst_rel_l2 <= args.max_relative_l2):
            raise ValueError(f"Feature parity check failed at {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, required=True, help="Original token replay JSONL file or directory"
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--min-cosine", type=float, default=0.99)
    parser.add_argument("--max-relative-l2", type=float, default=0.10)
    args = parser.parse_args()
    if args.samples < 1 or not -1 <= args.min_cosine <= 1 or not args.max_relative_l2 >= 0:
        parser.error("Invalid sample count or feature tolerances")
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

    layers = json.loads((args.draft / "config.json").read_text())["dflash_config"]["target_layer_ids"]
    backbone = AutoModel.from_pretrained(
        args.target, local_files_only=True, torch_dtype=torch.bfloat16
    ).eval().to(args.device)
    if not layers or len(set(layers)) != len(layers) or any(i < 0 or i >= len(backbone.layers) for i in layers):
        raise ValueError(f"Invalid decoder layers in draft config: {layers}")

    with (
        closing(VllmSafetensorsFeatureStore(args.features, read_only=True)) as features,
        closing(JsonlTokenReplayFeatureStore(
            args.data, window_mode="full", tokenizer_path=str(args.target), read_only=True
        )) as inputs,
    ):
        count = 0
        for key in islice(features.iter_keys(), args.samples):
            sample = features.read(key)
            source_key = f"{sample.metadata['jsonl_path']}:{sample.metadata['jsonl_line']}"
            print(f"features={key} source={source_key}")
            check_sample(sample, inputs.read(source_key), backbone, layers, args)
            count += 1
        if count != args.samples:
            raise ValueError(f"Requested {args.samples} samples, found {count}")
    print(f"FEATURE_CHECK_OK samples={count}")


if __name__ == "__main__":
    main()
