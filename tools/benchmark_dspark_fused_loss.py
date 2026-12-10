# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Run with python -m tools.benchmark_dspark_fused_loss on a single CUDA or Ascend device."""

import argparse
import statistics
import time

import torch

from verl_speco.ops import dspark_fused_loss as ops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--vocab", type=int, default=131072)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        import torch_npu  # noqa: F401

    device = torch.device("cuda" if torch.cuda.is_available() else "npu")
    runtime = getattr(torch, device.type)
    runtime.set_device(0)
    torch.manual_seed(123)
    x = torch.randn(args.tokens, args.vocab, dtype=torch.bfloat16, device=device)
    target = torch.randn_like(x)
    labels = torch.randint(args.vocab, (args.tokens,), device=device)
    weights = torch.linspace(0.25, 1, args.tokens, device=device)
    modes = ("split", "joint", "metrics", "inplace", "prevalidated")

    def step(mode):
        # Each mode pays for a fresh input since inplace destroys it during backward.
        logits = x.clone().requires_grad_()
        fast = mode not in ("split", "joint")
        if mode == "split":
            ce = ops.fused_label_cross_entropy(logits, labels)
            tv = ops.fused_total_variation(logits, target)
        else:
            tv, ce, metrics = ops.fused_total_variation_and_label_ce_with_metrics(
                logits,
                target,
                labels,
                return_metrics=fast,
                inplace=mode in ("inplace", "prevalidated"),
                validate_labels=mode != "prevalidated",
            )
        with torch.no_grad():
            top1 = metrics["draft_argmax"] if fast else logits.argmax(-1)
            top5 = (
                metrics["top5_hit"]
                if fast
                else logits.topk(5).indices.eq(labels[:, None]).any(-1)
            )
            counts = top1.eq(labels).sum(), top5.sum()
        loss = ((0.1 * ce + 1.8 * tv) * weights).mean()
        (grad,) = torch.autograd.grad(loss, logits)
        return loss, grad, counts

    print(runtime.get_device_name(0), args, flush=True)
    samples = {mode: [] for mode in modes}
    reference = step("split")
    for mode in modes:
        loss, grad, counts = step(mode)
        torch.testing.assert_close(loss, reference[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(grad, reference[1], atol=2e-5, rtol=0.02)
        torch.testing.assert_close(counts[0], reference[2][0])
        for _ in range(4):
            step(mode)
    del reference, grad
    for r in range(args.rounds):
        for mode in modes[r % len(modes) :] + modes[: r % len(modes)]:
            runtime.synchronize()
            start = time.perf_counter()
            for _ in range(args.iters):
                step(mode)
            runtime.synchronize()
            samples[mode].append((time.perf_counter() - start) / args.iters)
    for mode, times in samples.items():
        sec = statistics.median(times)
        print(
            f"{mode:14} {sec * 1000:.3f} ms  {args.tokens / sec:.0f} tokens/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
