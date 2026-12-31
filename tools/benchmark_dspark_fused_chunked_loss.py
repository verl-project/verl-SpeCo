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
"""Standalone parity & speed/memory micro-benchmark for Stage 2 fused chunked DSpark loss.

Runs directly on a single Ascend 910B NPU or CUDA GPU without vLLM or Ray (~30s):
  ASCEND_RT_VISIBLE_DEVICES=4 python3 tools/benchmark_dspark_fused_chunked_loss.py

Verifies:
  1. Forward loss (CE, TV, combined loss), acceptance targets (probabilistic & greedy),
     and top-1 accuracy match the legacy fused path.
  2. Backward gradients (d_hidden, d_markov_in, d_markov_w2) match the legacy path.
  3. Reports exact forward+backward latency (ms) and peak HBM (GB) reduction across
     active_tokens in {4096, 8192} and chunk_size in {512, 1024}.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from verl_speco.backends.target_hidden import select_chunked_targets  # noqa: E402
from verl_speco.ops.dspark_fused_chunked_loss import (  # noqa: E402
    fused_chunked_dspark_vocab_loss,
)
from verl_speco.ops.dspark_fused_loss import (  # noqa: E402
    fused_label_cross_entropy,
    fused_loss_capability,
    fused_total_variation,
)


def _detect_device():
    try:
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu:0"), torch.npu
    except ImportError:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda:0"), torch.cuda
    return torch.device("cpu"), None


def _legacy_step(
    *,
    active_hidden: torch.Tensor,
    markov_in: torch.Tensor,
    markov_w2: torch.Tensor,
    lm_head: torch.Tensor,
    target_hidden: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    ce_alpha: float,
    l1_alpha: float,
    conf_mode: str,
    l1_chunk_size: int,
    use_triton: bool,
    compute_top5: bool,
):
    """Exact mirror of legacy DSparkTrainingModel vocab forward + backward."""
    n = active_hidden.size(0)
    with torch.amp.autocast(
        device_type=active_hidden.device.type, dtype=torch.bfloat16
    ):
        active_logits = F.linear(active_hidden, lm_head) + F.linear(
            markov_in, markov_w2
        )
        if use_triton:
            ce_raw = fused_label_cross_entropy(active_logits, labels)
        else:
            ce_raw = F.cross_entropy(active_logits.float(), labels, reduction="none")
        den = weights.float().sum().clamp(min=1e-6)
        ce_loss = (ce_raw * weights.float()).sum() / den

        chunk = l1_chunk_size if l1_chunk_size > 0 else n
        l1_sum = weights.new_zeros((), dtype=torch.float32)
        accept_chunks = []
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            dl = active_logits[s:e]
            with torch.no_grad():
                tl = F.linear(target_hidden[s:e], lm_head)
            if use_triton:
                tv = fused_total_variation(dl, tl)
            else:
                dp = torch.softmax(dl.float(), dim=-1)
                tp = torch.softmax(tl.float(), dim=-1)
                tv = 0.5 * (dp - tp).abs().sum(dim=-1)
            l1_sum = l1_sum + (2.0 * tv * weights[s:e].float()).sum()
            if conf_mode == "greedy":
                with torch.no_grad():
                    tp = torch.softmax(tl.float(), dim=-1)
                    arg = dl.argmax(dim=-1, keepdim=True)
                    accept_chunks.append(tp.gather(-1, arg).squeeze(-1))
            else:
                accept_chunks.append((1.0 - tv).clamp(0.0, 1.0).detach())
        l1_loss = l1_sum / den
        loss = ce_alpha * ce_loss + l1_alpha * l1_loss
        with torch.no_grad():
            top1 = active_logits.argmax(dim=-1)
            if compute_top5:
                _ = active_logits.topk(min(5, active_logits.size(-1)), dim=-1).indices
    loss.backward()
    return (
        loss.detach(),
        ce_raw.detach(),
        torch.cat(accept_chunks).detach(),
        top1.detach(),
    )


def _fused_step(
    *,
    active_hidden: torch.Tensor,
    markov_in: torch.Tensor,
    markov_w2: torch.Tensor,
    lm_head: torch.Tensor,
    target_hidden: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    ce_alpha: float,
    l1_alpha: float,
    conf_mode: str,
    chunk_size: int,
    use_triton: bool,
    compute_top5: bool,
    check_overflow_ratio: bool = True,
):
    finite_target = (
        torch.isfinite(target_hidden).all(dim=-1) if check_overflow_ratio else None
    )
    with torch.amp.autocast(
        device_type=active_hidden.device.type, dtype=torch.bfloat16
    ):
        loss, ce_raw, tv_raw, greedy_acc, top1, _, _ = fused_chunked_dspark_vocab_loss(
            active_hidden=active_hidden,
            markov_in=markov_in,
            markov_w2_weight=markov_w2,
            lm_head_weight=lm_head,
            active_target_hidden=target_hidden,
            ce_targets=labels,
            active_weights=weights,
            finite_target_hidden=finite_target,
            ce_loss_alpha=ce_alpha,
            l1_loss_alpha=l1_alpha,
            has_target=True,
            compute_greedy=(conf_mode == "greedy"),
            compute_top5=compute_top5,
            chunk_size=chunk_size,
            use_triton=use_triton,
            # Labels are generated in range. Match the trainer and skip the host check.
            validate_labels=False,
            check_overflow_ratio=check_overflow_ratio,
        )
    loss.backward()
    accept = greedy_acc if conf_mode == "greedy" else (1.0 - tv_raw).clamp(0.0, 1.0)
    return loss.detach(), ce_raw.detach(), accept.detach(), top1.detach()


def _measure(fn, device_mod, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    if device_mod is not None:
        device_mod.synchronize()
        device_mod.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if device_mod is not None:
        device_mod.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_gb = (
        float(device_mod.max_memory_allocated()) / (1024.0**3)
        if device_mod is not None
        else 0.0
    )
    return ms, peak_gb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--markov-rank", type=int, default=256)
    parser.add_argument("--active-tokens", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[512, 1024, 2048])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument(
        "--compare-combined",
        action="store_true",
        help="Compare trainer target selection with the raw single-pass and unbounded loss paths.",
    )
    args = parser.parse_args()

    device, device_mod = _detect_device()
    cap = fused_loss_capability(device)
    print(f"[bench] device={device} fused_capability={cap}")
    torch.manual_seed(42)

    # 1) Parity check on moderate shape (works fast even with full vocab).
    n_check = min(512, max(args.active_tokens))
    for conf_mode in ("probabilistic", "greedy"):
        lm_head = (
            torch.randn(args.vocab, args.hidden, device=device, dtype=torch.bfloat16)
            * 0.02
        )
        h0 = torch.randn(n_check, args.hidden, device=device, dtype=torch.bfloat16)
        m0 = (
            torch.randn(n_check, args.markov_rank, device=device, dtype=torch.bfloat16)
            * 0.1
        )
        w2_0 = (
            torch.randn(
                args.vocab, args.markov_rank, device=device, dtype=torch.float32
            )
            * 0.02
        )
        th = torch.randn(n_check, args.hidden, device=device, dtype=torch.bfloat16)
        labels = torch.randint(0, args.vocab, (n_check,), device=device)
        weights = torch.rand(n_check, device=device, dtype=torch.float32) + 0.1

        h_leg = h0.clone().detach().requires_grad_(True)
        m_leg = m0.clone().detach().requires_grad_(True)
        w2_leg = w2_0.clone().detach().requires_grad_(True)
        loss_leg, ce_leg, acc_leg, top1_leg = _legacy_step(
            active_hidden=h_leg,
            markov_in=m_leg,
            markov_w2=w2_leg,
            lm_head=lm_head,
            target_hidden=th,
            labels=labels,
            weights=weights,
            ce_alpha=0.1,
            l1_alpha=0.9,
            conf_mode=conf_mode,
            l1_chunk_size=256,
            use_triton=cap.available,
            compute_top5=True,
        )

        h_fus = h0.clone().detach().requires_grad_(True)
        m_fus = m0.clone().detach().requires_grad_(True)
        w2_fus = w2_0.clone().detach().requires_grad_(True)
        loss_fus, ce_fus, acc_fus, top1_fus = _fused_step(
            active_hidden=h_fus,
            markov_in=m_fus,
            markov_w2=w2_fus,
            lm_head=lm_head,
            target_hidden=th,
            labels=labels,
            weights=weights,
            ce_alpha=0.1,
            l1_alpha=0.9,
            conf_mode=conf_mode,
            chunk_size=256,
            use_triton=cap.available,
            compute_top5=True,
            check_overflow_ratio=False,
        )

        loss_diff = (loss_leg - loss_fus).abs().item()
        acc_diff = (acc_leg - acc_fus).abs().max().item()
        top1_eq = float((top1_leg == top1_fus).float().mean().item())
        assert h_leg.grad is not None and h_fus.grad is not None
        assert m_leg.grad is not None and m_fus.grad is not None
        assert w2_leg.grad is not None and w2_fus.grad is not None
        dh_diff = (h_leg.grad.float() - h_fus.grad.float()).abs().max().item()
        dm_diff = (m_leg.grad.float() - m_fus.grad.float()).abs().max().item()
        dw2_diff = (w2_leg.grad.float() - w2_fus.grad.float()).abs().max().item()
        print(
            f"[parity conf={conf_mode:13s}] loss_diff={loss_diff:.2e} accept_max_diff={acc_diff:.2e} "
            f"top1_match={top1_eq * 100:.2f}% max_grad_diff(h={dh_diff:.2e}, m={dm_diff:.2e}, w2={dw2_diff:.2e})"
        )

    # Do not carry the parity model, gradients or last logits into peak HBM.
    del (
        lm_head,
        h_leg,
        m_leg,
        w2_leg,
        h_fus,
        m_fus,
        w2_fus,
        h0,
        m0,
        w2_0,
        th,
        labels,
        weights,
        loss_leg,
        ce_leg,
        acc_leg,
        top1_leg,
        loss_fus,
        ce_fus,
        acc_fus,
        top1_fus,
    )

    # 2) Speed & peak HBM benchmark at production Qwen3-8B vocab size.
    lm_head = (
        torch.randn(args.vocab, args.hidden, device=device, dtype=torch.bfloat16) * 0.02
    )
    w2_base = (
        torch.randn(args.vocab, args.markov_rank, device=device, dtype=torch.float32)
        * 0.02
    )

    print("\n================ Speed & Peak HBM (Forward + Backward) ================")
    for n_act in args.active_tokens:
        h_base = torch.randn(n_act, args.hidden, device=device, dtype=torch.bfloat16)
        m_base = (
            torch.randn(n_act, args.markov_rank, device=device, dtype=torch.bfloat16)
            * 0.1
        )
        th = torch.randn(n_act, args.hidden, device=device, dtype=torch.bfloat16)
        labels = torch.randint(0, args.vocab, (n_act,), device=device)
        weights = torch.rand(n_act, device=device, dtype=torch.float32) + 0.1

        active_mask = weights > 0
        active_rows = torch.arange(n_act, device=device)

        for conf_mode in ("probabilistic", "greedy"):

            def run_legacy():
                h = h_base.detach().clone().requires_grad_(True)
                m = m_base.detach().clone().requires_grad_(True)
                w2 = w2_base.detach().clone().requires_grad_(True)
                _legacy_step(
                    active_hidden=h,
                    markov_in=m,
                    markov_w2=w2,
                    lm_head=lm_head,
                    target_hidden=th[active_mask],
                    labels=labels,
                    weights=weights,
                    ce_alpha=0.1,
                    l1_alpha=0.9,
                    conf_mode=conf_mode,
                    l1_chunk_size=512,
                    use_triton=cap.available,
                    compute_top5=True,
                )

            leg_ms, leg_gb = _measure(run_legacy, device_mod, args.warmup, args.iters)
            print(
                f"[N={n_act:4d} conf={conf_mode:13s}] LEGACY (l1_chunk=512)  : "
                f"{leg_ms:7.2f} ms | peak={leg_gb:5.2f} GB"
            )
            for csz in args.chunk_sizes:

                def run_fused(chunk_sz=csz, *, checked=None):
                    # Include the same target gather as the trainer in all modes so
                    # --compare-combined isolates select_chunked_targets overhead cleanly.
                    if checked is None:
                        target, bounded = select_chunked_targets(
                            th, active_mask, active_rows, lm_head, torch.bfloat16
                        )
                        checked = not bounded
                    else:
                        target = th.index_select(0, active_rows)
                    h = h_base.detach().clone().requires_grad_(True)
                    m = m_base.detach().clone().requires_grad_(True)
                    w2 = w2_base.detach().clone().requires_grad_(True)
                    _fused_step(
                        active_hidden=h,
                        markov_in=m,
                        markov_w2=w2,
                        lm_head=lm_head,
                        target_hidden=target,
                        labels=labels,
                        weights=weights,
                        ce_alpha=0.1,
                        l1_alpha=0.9,
                        conf_mode=conf_mode,
                        chunk_size=chunk_sz,
                        check_overflow_ratio=checked,
                        use_triton=cap.available,
                        compute_top5=True,
                    )

                fus_ms, fus_gb = _measure(
                    run_fused, device_mod, args.warmup, args.iters
                )
                speedup = leg_ms / max(fus_ms, 1e-6)
                mem_saved = leg_gb - fus_gb
                print(
                    f"[N={n_act:4d} conf={conf_mode:13s}] FUSED  (chunk={csz:4d})  : "
                    f"{fus_ms:7.2f} ms ({speedup:.2f}x) | peak={fus_gb:5.2f} GB (saved {mem_saved:+.2f} GB)"
                )
                if args.compare_combined:
                    combined_ms, combined_gb = _measure(
                        lambda: run_fused(checked=False),
                        device_mod,
                        args.warmup,
                        args.iters,
                    )
                    unbounded_ms, unbounded_gb = _measure(
                        lambda: run_fused(checked=True),
                        device_mod,
                        args.warmup,
                        args.iters,
                    )
                    delta = 100.0 * (fus_ms / max(combined_ms, 1e-6) - 1.0)
                    print(
                        f"  combined={combined_ms:.2f} ms | peak={combined_gb:.2f} GB "
                        f"| trainer delta={delta:+.1f}% / {fus_gb - combined_gb:+.2f} GB "
                        f"| preflight={unbounded_ms:.2f} ms / {unbounded_gb:.2f} GB"
                    )


if __name__ == "__main__":
    main()
