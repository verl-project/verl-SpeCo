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
"""Compare CPU and device placement for DFlash context projection on Ascend."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import torch_npu  # noqa: F401

from verl_speco.models.dflash import DFlashConfig, DFlashDraftModel


MIB = 1024**2


def digest(sample):
    data = sample.detach().cpu().contiguous().view(torch.int16).numpy()
    return hashlib.sha256(data.tobytes()).hexdigest()


def measure(device, operation):
    torch.npu.synchronize(device)
    torch.npu.reset_peak_memory_stats(device)
    start = time.perf_counter()
    result = operation()
    torch.npu.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000
    peak = torch.npu.max_memory_allocated(device) / MIB
    return result, elapsed_ms, peak


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placement", choices=["device", "host"], required=True)
    parser.add_argument("--tokens", type=int, default=262144)
    parser.add_argument("--chunk-size", type=int, default=16384)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(8)
    torch.manual_seed(20261216)
    device = torch.device(args.device)
    torch.npu.set_device(device)
    config = DFlashConfig(
        hidden_size=5120,
        intermediate_size=16,
        num_hidden_layers=0,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        target_hidden_size=5120,
        num_context_layers=5,
        num_target_layers=64,
        target_num_hidden_layers=64,
        target_layer_ids=[5, 19, 33, 47, 61],
        vocab_size=32,
        mask_token_id=31,
        max_position_embeddings=8,
        context_projection_chunk_size=args.chunk_size,
        context_cpu_offload=args.placement == "host",
    )
    model = DFlashDraftModel(config).to(device=device, dtype=torch.bfloat16)
    tile = torch.empty((1, 128, model.fc.in_features), dtype=torch.bfloat16)
    tile.uniform_(-0.5, 0.5)
    source = tile.repeat(1, (args.tokens + tile.shape[1] - 1) // tile.shape[1], 1)[
        :, : args.tokens
    ]
    del tile
    inputs = source if args.placement == "host" else source.to(device)
    del source
    # The baseline includes the input if it is resident on the NPU.
    torch.npu.synchronize(device)
    baseline = torch.npu.memory_allocated(device) / MIB
    output, forward_ms, forward_peak = measure(
        device, lambda: model.extract_context_feature(inputs)
    )
    output_hash = digest(output[:, ::4096, ::64])

    def backward():
        grad_output = torch.full_like(output, 2**-20)
        output.backward(grad_output)

    _, backward_ms, backward_peak = measure(device, backward)
    result = {
        "device": torch.npu.get_device_name(device),
        "torch_version": torch.__version__,
        "torch_npu_version": torch_npu.__version__,
        "placement": args.placement,
        "input_device": str(inputs.device),
        "context_tokens": args.tokens,
        "chunk_size": args.chunk_size,
        "dtype": str(inputs.dtype),
        "input_width": model.fc.in_features,
        "output_width": model.fc.out_features,
        "input_mib": inputs.numel() * inputs.element_size() / MIB,
        "baseline_allocated_mib": baseline,
        "forward_peak_allocated_mib": forward_peak,
        "backward_peak_allocated_mib": backward_peak,
        "peak_allocated_mib": max(forward_peak, backward_peak),
        "forward_ms": forward_ms,
        "backward_ms": backward_ms,
        "sampled_output_sha256": output_hash,
        "sampled_fc_grad_sha256": digest(model.fc.weight.grad[::64, ::64]),
        "norm_grad_sha256": digest(model.hidden_norm.weight.grad),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
