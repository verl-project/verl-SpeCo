# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
"""Compare the batched trace planner with a planner from a local Git revision.

Example (from the repository root)::

    python tools/benchmark_trace_anchors.py --baseline-ref 873a28d --device cpu

Use --device cuda or --device npu on the corresponding accelerator. The timer
synchronizes that device before each timestamp; results include RNG and packing.
"""

import argparse
import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch.utils.benchmark import Timer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_baseline(ref):
    source = subprocess.check_output(
        ["git", "show", f"{ref}:verl_speco/backends/drafter_opd.py"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "plan_trace_anchors"
    )
    namespace = {"torch": torch, "math": math}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), "<baseline planner>", "exec"
        ),
        namespace,
    )
    return namespace["plan_trace_anchors"]


def main():
    from verl_speco.backends.drafter_opd import plan_trace_anchors

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-ref",
        required=True,
        help="Local Git revision containing the old planner",
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "npu"))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 64])
    parser.add_argument("--trace-lengths", nargs="+", type=int, default=[512, 4096])
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--min-run-time", type=float, default=0.2)
    args = parser.parse_args()
    if args.budget <= 0 or min(args.batch_sizes + args.trace_lengths) <= 0:
        parser.error("batch sizes, trace lengths and budget must be positive")
    if args.device == "npu":
        import torch_npu  # noqa: F401
    device = torch.device(args.device)
    baseline = load_baseline(args.baseline_ref)

    def timer():
        if device.type != "cpu":
            getattr(torch, device.type).synchronize()
        return time.perf_counter()

    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "device": str(device),
                "baseline": args.baseline_ref,
                "threads": 1,
            }
        )
    )
    for bsz in args.batch_sizes:
        for length in args.trace_lengths:
            anchors = (
                torch.arange(args.budget, device=device) * max(1, length // args.budget)
            ) % length
            anchors = anchors.expand(bsz, -1).contiguous()
            keep = torch.ones_like(anchors, dtype=torch.bool)
            keep[:, -args.budget // 4 :] = False
            trace = torch.full((bsz, length, 3), -1, device=device, dtype=torch.long)
            trace[:, ::4] = torch.tensor([1, 3, 1], device=device)
            for planner in ("mixed", "trace"):
                inputs = dict(
                    anchors=anchors,
                    keep=keep,
                    trace=trace,
                    planner=planner,
                    random_ratio=0.25,
                )
                times = {}
                for name, function in (
                    ("before", baseline),
                    ("after", plan_trace_anchors),
                ):
                    measurement = Timer(
                        "function(**inputs)",
                        globals={"function": function, "inputs": inputs},
                        timer=timer,
                        num_threads=1,
                    ).blocked_autorange(min_run_time=args.min_run_time)
                    times[name] = measurement.median * 1e3
                print(
                    json.dumps(
                        {
                            "batch": bsz,
                            "trace_length": length,
                            "budget": args.budget,
                            "planner": planner,
                            "before_ms": round(times["before"], 4),
                            "after_ms": round(times["after"], 4),
                            "speedup": round(times["before"] / times["after"], 2),
                        }
                    )
                )


if __name__ == "__main__":
    main()
