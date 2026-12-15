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

"""Measure DFlash2 decoder activation replay with generated inputs and weights."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from verl_speco.backends.dflash_trainer_backend import (
    _resolve_sliding_windows,
    build_dflash_attention_masks,
)
from verl_speco.models.dflash2 import DFlash2Config, DFlash2DraftModel


def _set_checkpointing(model, enabled):
    if enabled:
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()


def _parameter_grads(model):
    return {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }


def _verify_checkpoint_parity(model, inputs, device, accelerator):
    context = inputs["context_feature"]
    accelerator.synchronize(device)

    _set_checkpointing(model, False)
    model.zero_grad(set_to_none=True)
    context.grad = None
    with torch.autocast(device.type, dtype=torch.bfloat16):
        reference = model(**inputs)
    generator = torch.Generator().manual_seed(2026)
    upstream = torch.randn(
        reference.shape, generator=generator, dtype=torch.float32
    ).to(device=reference.device, dtype=reference.dtype)
    reference_output = reference.detach().clone()
    reference.backward(upstream)
    accelerator.synchronize(device)
    reference_context_grad = (
        None if context.grad is None else context.grad.detach().clone()
    )
    reference_grads = _parameter_grads(model)

    _set_checkpointing(model, True)
    model.zero_grad(set_to_none=True)
    context.grad = None
    with torch.autocast(device.type, dtype=torch.bfloat16):
        actual = model(**inputs)
    actual_output = actual.detach().clone()
    actual.backward(upstream)
    accelerator.synchronize(device)
    actual_context_grad = (
        None if context.grad is None else context.grad.detach().clone()
    )
    actual_grads = _parameter_grads(model)

    torch.testing.assert_close(
        actual_output,
        reference_output,
        rtol=2e-2,
        atol=1e-4,
        msg=lambda message: f"decoder output mismatch: {message}",
    )
    if (actual_context_grad is None) != (reference_context_grad is None):
        raise AssertionError("context gradient presence differs with checkpointing")
    if reference_context_grad is not None:
        torch.testing.assert_close(
            actual_context_grad,
            reference_context_grad,
            rtol=2e-2,
            atol=1e-4,
            msg=lambda message: f"context_feature gradient mismatch: {message}",
        )
    if actual_grads.keys() != reference_grads.keys():
        raise AssertionError("parameter set differs with checkpointing")
    for name, reference_grad in reference_grads.items():
        actual_grad = actual_grads[name]
        if (actual_grad is None) != (reference_grad is None):
            raise AssertionError(
                f"gradient presence for {name} differs with checkpointing"
            )
        if reference_grad is not None:
            torch.testing.assert_close(
                actual_grad,
                reference_grad,
                rtol=2e-2,
                atol=1e-4,
                msg=lambda message, name=name: f"{name} gradient mismatch: {message}",
            )

    _set_checkpointing(model, False)
    model.zero_grad(set_to_none=True)
    context.grad = None
    accelerator.empty_cache()


def _measure(model, inputs, device, accelerator, enabled, warmup, repeats):
    _set_checkpointing(model, enabled)

    context = inputs["context_feature"]

    def step():
        model.zero_grad(set_to_none=True)
        context.grad = None
        accelerator.synchronize(device)
        baseline = accelerator.memory_allocated(device)
        accelerator.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            output = model(**inputs)
            loss = output.float().square().mean()
        accelerator.synchronize(device)
        forward = time.perf_counter()
        retained = accelerator.memory_allocated(device) - baseline
        loss.backward()
        accelerator.synchronize(device)
        end = time.perf_counter()
        return {
            "forward_ms": (forward - start) * 1000,
            "backward_ms": (end - forward) * 1000,
            "step_ms": (end - start) * 1000,
            "retained_after_forward_mib": retained / 1024**2,
            "peak_above_baseline_mib": (
                accelerator.max_memory_allocated(device) - baseline
            )
            / 1024**2,
            "loss": loss.item(),
        }

    for _ in range(warmup):
        step()
    model.zero_grad(set_to_none=True)
    context.grad = None
    accelerator.empty_cache()
    return [step() for _ in range(repeats)]


def build_model(config, device):
    torch.manual_seed(17)
    accelerator = torch.get_device_module(device)
    accelerator.set_device(device)

    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = DFlash2DraftModel(config)
    finally:
        torch.set_default_dtype(default_dtype)
    model = model.to(device, dtype=torch.bfloat16).train()
    model.freeze_embedding()
    return model


def run_case(model, device, context_length, anchors, warmup, repeats):
    config = model.config
    accelerator = torch.get_device_module(device)

    window = int(config.sliding_window or 1)
    first_anchor = min(window, context_length - config.block_size)
    anchor_positions = (
        torch.linspace(
            first_anchor, context_length - config.block_size, anchors, device=device
        )
        .long()
        .unsqueeze(0)
    )
    block_mask, dense_mask = build_dflash_attention_masks(
        anchor_positions=anchor_positions,
        block_keep_mask=torch.ones_like(anchor_positions, dtype=torch.bool),
        ctx_len=context_length,
        block_size=config.block_size,
        device=device,
        windows=_resolve_sliding_windows(config),
    )
    draft_positions = (
        anchor_positions[..., None] + torch.arange(config.block_size, device=device)
    ).flatten(1)
    hidden = config.hidden_size
    inputs = dict(
        draft_input_ids=None,
        context_feature=torch.randn(
            1,
            context_length,
            hidden,
            dtype=torch.bfloat16,
            device=device,
            requires_grad=True,
        ),
        noise_embedding=torch.randn(
            1, anchors * config.block_size, hidden, device=device, dtype=torch.bfloat16
        ),
        context_position_ids=torch.arange(context_length, device=device).unsqueeze(0),
        draft_position_ids=draft_positions,
        block_mask=block_mask,
        dense_attention_mask=dense_mask,
    )

    _verify_checkpoint_parity(model, inputs, device, accelerator)

    samples = {"default": [], "checkpoint": []}
    for enabled in (False, True, True, False):
        name = "checkpoint" if enabled else "default"
        samples[name].extend(
            _measure(model, inputs, device, accelerator, enabled, warmup, repeats)
        )

    def summarize(rows):
        summary = {
            key: statistics.median(row[key] for row in rows)
            for key in ("forward_ms", "backward_ms", "step_ms", "loss")
        }
        for key in ("peak_above_baseline_mib", "retained_after_forward_mib"):
            summary[key] = max(row[key] for row in rows)
        return summary

    result = {
        "device": accelerator.get_device_name(device),
        "context_length": context_length,
        "anchors": anchors,
        "block_size": config.block_size,
        "dtype": "bfloat16",
        "layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "default": summarize(samples["default"]),
        "checkpoint": summarize(samples["checkpoint"]),
        "samples": samples,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--context-length", type=int, default=32768)
    parser.add_argument("--anchors", type=int, default=64)
    parser.add_argument(
        "--case",
        action="append",
        metavar="TOKENS:ANCHORS",
        help="Repeat for several shapes using the same model weights.",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.device.startswith("npu:"):
        import torch_npu  # noqa: F401

    device = torch.device(args.device)
    if device.type == "cpu":
        parser.error(
            "the decoder benchmark reads accelerator allocator stats; "
            "pass --device npu:<id> or cuda:<id>"
        )
    config = DFlash2Config.from_dflash2_pretrained(str(args.config_dir))
    with (args.config_dir / "config.json").open(encoding="utf-8") as config_file:
        raw_config = json.load(config_file)
    # Published draft configs can store the target depth as num_target_layers.
    config.target_num_hidden_layers = raw_config.get(
        "target_num_hidden_layers", config.num_target_layers
    )
    config.target_hidden_size = raw_config.get("target_hidden_size", config.hidden_size)
    if args.case:
        try:
            cases = [tuple(map(int, entry.split(":"))) for entry in args.case]
            if any(len(case) != 2 for case in cases):
                raise ValueError
        except ValueError:
            parser.error("each case must use TOKENS:ANCHORS")
    else:
        cases = [(args.context_length, args.anchors)]
    if any(length < config.block_size or anchors < 1 for length, anchors in cases):
        parser.error("context must fit at least one block and anchors must be positive")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    model = build_model(config, device)
    result = [
        run_case(model, device, length, anchors, args.warmup, args.repeats)
        for length, anchors in cases
    ]
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
