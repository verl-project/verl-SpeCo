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
"""Compare full and chunk-replayed vocabulary loss memory and latency.

The benchmark accepts CPU, CUDA, and Ascend NPU. It reports allocator peak
memory relative to the state before each measured call.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel


def _npu_module():
    # torch_npu attaches ``torch.npu`` at runtime; avoid a static attribute
    # lookup so type checking works with a CPU-only torch install.
    return getattr(torch, "npu")


def _sync(device: torch.device) -> None:
    if device.type == "npu":
        _npu_module().synchronize(device)
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device: torch.device, *, reset: bool = False) -> tuple[int, int]:
    if device.type == "npu":
        module = _npu_module()
    elif device.type == "cuda":
        module = torch.cuda
    else:
        return 0, 0
    if reset:
        module.reset_peak_memory_stats(device)
    return int(module.memory_allocated(device)), int(
        module.max_memory_allocated(device)
    )


def _empty_cache(device: torch.device) -> None:
    if device.type == "npu":
        _npu_module().empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _check_free_memory(device: torch.device, required_mib: int) -> None:
    if device.type == "npu":
        free, _ = _npu_module().mem_get_info(device)
    elif device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
    else:
        return
    free_mib = free / 1024**2
    if free_mib < required_mib:
        raise RuntimeError(
            f"{device} has {free_mib:.1f} MiB free; the benchmark needs at "
            f"least {required_mib} MiB. Free the device and retry."
        )


def _measure(
    fn, device: torch.device, *, warmup: int, repeats: int
) -> dict[str, float]:
    # Match the production scripts: allocator reuse and a released warm-up
    # frame are part of the measured execution mode.
    _empty_cache(device)
    for _ in range(warmup):
        fn()
    _empty_cache(device)
    _sync(device)
    baseline, _ = _memory(device)
    _memory(device, reset=True)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - start) * 1000.0)
    _, peak = _memory(device)
    return {
        "median_ms": statistics.median(times),
        "peak_allocated_mib": max(0, peak - baseline) / 1024**2,
    }


def run_case(
    *,
    device: torch.device,
    hidden_size: int,
    vocab_size: int,
    rows: int,
    chunk_size: int,
    dtype: torch.dtype,
    warmup: int,
    repeats: int,
    min_rows: int = 1792,
    min_bytes: int = 0,
) -> dict[str, object]:
    if rows <= 0 or chunk_size <= 0:
        raise ValueError("rows and chunk_size must be positive")
    if min_rows < 0 or min_bytes < 0:
        raise ValueError("min_rows and min_bytes must be non-negative")

    torch.manual_seed(19)
    head = torch.empty((vocab_size, hidden_size), device=device, dtype=dtype)
    head.normal_(std=hidden_size**-0.5)
    hidden = torch.randn(
        rows, hidden_size, device=device, dtype=dtype, requires_grad=True
    )
    targets = torch.randint(0, vocab_size, (rows,), device=device)
    weights = torch.rand(rows, device=device, dtype=torch.float32)

    def run(use_replay: bool) -> None:
        hidden.grad = None
        with torch.autocast(device.type, dtype=dtype):
            if use_replay:
                per_token, _, _, _ = DFlashTrainingModel._replay_ce_chunks(
                    hidden, targets, head, chunk_size
                )
            else:
                logits = F.linear(hidden, head)
                per_token = F.cross_entropy(logits, targets, reduction="none")
                with torch.no_grad():
                    logits.argmax(dim=-1)
                    logits.topk(min(5, vocab_size), dim=-1)
            finite = torch.isfinite(per_token)
            per_token = torch.where(finite, per_token, 0.0)
            weighted = weights * finite
            loss = (per_token * weighted).sum() / weighted.sum().clamp_min(1e-6)
        loss.backward()

    def full() -> None:
        run(False)

    def replay() -> None:
        run(True)

    full_first = _measure(full, device, warmup=warmup, repeats=repeats)
    replay_second = _measure(replay, device, warmup=warmup, repeats=repeats)
    replay_first = _measure(replay, device, warmup=warmup, repeats=repeats)
    full_second = _measure(full, device, warmup=warmup, repeats=repeats)

    def summarize(first, second):
        return {
            "median_ms": statistics.median((first["median_ms"], second["median_ms"])),
            "peak_allocated_mib": max(
                first["peak_allocated_mib"], second["peak_allocated_mib"]
            ),
        }

    full_metrics = summarize(full_first, full_second)
    replay_metrics = summarize(replay_first, replay_second)
    with torch.autocast(device.type, dtype=dtype):
        estimated_logit_bytes = DFlashTrainingModel._estimate_logit_bytes(rows, head)
    rows_gate_met = rows >= min_rows
    bytes_gate_met = min_bytes == 0 or estimated_logit_bytes >= min_bytes
    chunk_gate_met = 0 < chunk_size < rows
    training_trigger = {
        "loss_recompute_min_rows": min_rows,
        "loss_recompute_min_bytes": min_bytes,
        "estimated_logit_bytes": estimated_logit_bytes,
        "rows_gate_met": rows_gate_met,
        "bytes_gate_met": bytes_gate_met,
        "chunk_gate_met": chunk_gate_met,
        "would_replay_in_training": (
            rows_gate_met and bytes_gate_met and chunk_gate_met
        ),
        "benchmark_forces_replay": True,
        "note": (
            "The benchmark measures _replay_ce_chunks directly. Training replay "
            "also requires training mode, grad enabled, full_vocab loss mode, and "
            "no VAT or OPD e2e_tv objective."
        ),
    }
    return {
        "device": str(device),
        "rows": rows,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "chunk_size": chunk_size,
        "dtype": str(dtype),
        "training_trigger": training_trigger,
        "full": full_metrics,
        "replay": replay_metrics,
        "peak_reduction_mib": (
            full_metrics["peak_allocated_mib"] - replay_metrics["peak_allocated_mib"]
        ),
        "latency_change_pct": (
            replay_metrics["median_ms"] / full_metrics["median_ms"] - 1.0
        )
        * 100.0,
        "raw": {
            "full_first": full_first,
            "replay_second": replay_second,
            "replay_first": replay_first,
            "full_second": full_second,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--rows", type=int, default=3584)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--loss-recompute-min-rows", type=int, default=1792)
    parser.add_argument("--loss-recompute-min-bytes", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

    device = torch.device(args.device)
    if device.type == "npu":
        _npu_module().set_device(device)
    _empty_cache(device)
    # The head, inputs, and the largest full-logits frame must coexist. Use a
    # conservative lower bound; allocate the actual matrices in run_case so a
    # busy device still reports torch's detailed OOM locality.
    required_mib = (
        args.vocab_size * args.hidden_size * 2
        + args.rows * args.hidden_size * 2
        + args.rows * args.vocab_size * 4
        + args.rows * args.vocab_size * 2
    ) // 1024**2
    _check_free_memory(device, required_mib)
    result = run_case(
        device=device,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        rows=args.rows,
        chunk_size=args.chunk_size,
        dtype=torch.bfloat16 if args.dtype == "bfloat16" else torch.float16,
        warmup=args.warmup,
        repeats=args.repeats,
        min_rows=args.loss_recompute_min_rows,
        min_bytes=args.loss_recompute_min_bytes,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
