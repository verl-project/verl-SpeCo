# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Benchmark DSpark fused loss modes on a single CUDA or Ascend device.

Examples:
  # Existing logits-level micro-benchmark:
  python -m tools.benchmark_dspark_fused_loss

  # Full LM-head + Markov + CE/TV/Confidence/Top5 forward+backward benchmark
  # comparing legacy, joint-fused, and unified chunked vocab loss:
  python -m tools.benchmark_dspark_fused_loss --chunked --tokens 4096 --vocab 151936 --chunk-sizes 512 1024 2048
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from verl_speco.ops import dspark_fused_loss as ops


def _measure(fn, runtime, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    runtime.synchronize()
    runtime.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    runtime.synchronize()
    elapsed = (time.perf_counter() - start) / iters
    peak_gb = runtime.max_memory_allocated() / (1024**3)
    return elapsed, peak_gb


def _run_logits_benchmark(args, device, runtime) -> None:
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
    samples: dict[str, list[float]] = {mode: [] for mode in modes}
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


def _run_chunked_benchmark(args, device, runtime) -> None:
    torch.manual_seed(123)
    n, h, r, v = args.tokens, args.hidden, args.markov_rank, args.vocab
    lm_head = torch.randn(v, h, dtype=torch.bfloat16, device=device) * 0.02
    h_base = torch.randn(n, h, dtype=torch.bfloat16, device=device)
    m_base = torch.randn(n, r, dtype=torch.bfloat16, device=device) * 0.1
    w2_base = torch.randn(v, r, dtype=torch.float32, device=device) * 0.02
    th = torch.randn(n, h, dtype=torch.bfloat16, device=device)
    labels = torch.randint(v, (n,), device=device)
    weights = torch.rand(n, dtype=torch.float32, device=device) + 0.1
    compute_top5 = not args.no_top5
    teacher_ce = args.teacher_ce
    greedy = args.conf_mode == "greedy"

    def run_legacy():
        h_in = h_base.detach().clone().requires_grad_(True)
        m_in = m_base.detach().clone().requires_grad_(True)
        w2 = w2_base.detach().clone().requires_grad_(True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = F.linear(h_in, lm_head) + F.linear(m_in, w2)
            if teacher_ce:
                with torch.no_grad():
                    t_full = F.linear(th, lm_head)
                    ce_targets = t_full.argmax(dim=-1)
            else:
                t_full = None
                ce_targets = labels
            ce = ops.fused_label_cross_entropy(logits, ce_targets)
            den = weights.sum().clamp(min=1e-6)
            ce_loss = (ce * weights).sum() / den
            l1_sum = weights.new_zeros(())
            chunk = 512 if t_full is None else n
            for s in range(0, n, chunk):
                e = min(s + chunk, n)
                dl = logits[s:e]
                with torch.no_grad():
                    tl = (
                        t_full[s:e]
                        if t_full is not None
                        else F.linear(th[s:e], lm_head)
                    )
                tv = ops.fused_total_variation(dl, tl)
                l1_sum = l1_sum + (2.0 * tv * weights[s:e]).sum()
                if greedy:
                    with torch.no_grad():
                        tp = torch.softmax(tl.float(), dim=-1)
                        _ = tp.gather(-1, dl.argmax(dim=-1, keepdim=True))
            loss = 0.1 * ce_loss + 0.45 * (l1_sum / den)
            with torch.no_grad():
                _ = logits.argmax(dim=-1)
                if compute_top5:
                    _ = logits.topk(5, dim=-1).indices.eq(ce_targets[:, None]).any(-1)
        loss.backward()
        return loss.detach(), h_in.grad, m_in.grad, w2.grad

    def run_unified_chunked(chunk_size: int, *, overlap_streams: bool = True):
        h_in = h_base.detach().clone().requires_grad_(True)
        m_in = m_base.detach().clone().requires_grad_(True)
        w2 = w2_base.detach().clone().requires_grad_(True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss, *_ = ops.fused_chunked_vocab_loss(
                active_hidden=h_in,
                lm_head_weight=lm_head,
                active_weights=weights,
                markov_in=m_in,
                markov_w2_weight=w2,
                active_target_hidden=th,
                labels=None if teacher_ce else labels,
                ce_loss_alpha=0.1,
                l1_loss_alpha=0.45,
                has_target=True,
                teacher_ce=teacher_ce,
                compute_tv=True,
                compute_greedy=greedy,
                return_metrics=True,
                return_top5=compute_top5,
                chunk_size=chunk_size,
                validate_labels=False,
                use_triton=True,
                overlap_streams=overlap_streams,
            )
        loss.backward()
        return loss.detach(), h_in.grad, m_in.grad, w2.grad

    print(
        f"{runtime.get_device_name(0)} | N={n} V={v} H={h} R={r} "
        f"teacher_ce={teacher_ce} conf={args.conf_mode} top5={compute_top5}",
        flush=True,
    )
    ref = run_legacy()
    for overlap in (False, True):
        chk = run_unified_chunked(args.chunk_sizes[0], overlap_streams=overlap)
        torch.testing.assert_close(chk[0], ref[0], atol=2e-4, rtol=1e-3)
        torch.testing.assert_close(chk[1], ref[1], atol=3e-3, rtol=3e-2)
        torch.testing.assert_close(chk[2], ref[2], atol=3e-3, rtol=3e-2)
        torch.testing.assert_close(chk[3], ref[3], atol=3e-3, rtol=3e-2)
    del ref, chk

    leg_sec, leg_gb = _measure(run_legacy, runtime, warmup=3, iters=args.iters)
    print(
        f"legacy                {leg_sec * 1000:7.2f} ms | {n / leg_sec:9.0f} tok/s | "
        f"peak={leg_gb:5.2f} GB",
        flush=True,
    )
    for csz in args.chunk_sizes:
        for label, overlap in (("1s", False), ("2s", True)):
            sec, gb = _measure(
                lambda c=csz, o=overlap: run_unified_chunked(c, overlap_streams=o),
                runtime,
                warmup=3,
                iters=args.iters,
            )
            print(
                f"chunked {label} (C={csz:4d})  {sec * 1000:7.2f} ms ({leg_sec / sec:.2f}x) | "
                f"{n / sec:9.0f} tok/s | peak={gb:5.2f} GB (saved {leg_gb - gb:+.2f} GB)",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunked", action="store_true")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--vocab", type=int, default=131072)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--markov-rank", type=int, default=256)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument(
        "--conf-mode", choices=("greedy", "probabilistic"), default="greedy"
    )
    parser.add_argument("--teacher-ce", action="store_true")
    parser.add_argument("--no-top5", action="store_true")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        import torch_npu  # noqa: F401

    device = torch.device("cuda" if torch.cuda.is_available() else "npu")
    runtime = getattr(torch, device.type)
    runtime.set_device(0)
    if args.chunked:
        _run_chunked_benchmark(args, device, runtime)
    else:
        _run_logits_benchmark(args, device, runtime)


if __name__ == "__main__":
    main()
