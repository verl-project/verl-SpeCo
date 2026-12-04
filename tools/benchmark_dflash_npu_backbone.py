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
"""Standalone parity & latency/memory micro-benchmark for PR 3 DFlash/DSpark NPU Backbone.

Runs directly on a single Ascend 910B NPU (or CPU/GPU for smoke tests) without vLLM or Ray:

  # Full parity + A/B speed/memory comparison (default Qwen3-8B 5-layer DFlash dims):
  ASCEND_RT_VISIBLE_DEVICES=0 python3 tools/benchmark_dflash_npu_backbone.py

  # Single-path mode for msprof / tools/summarize_msprof.py op breakdown:
  msprof --output=./prof_eager --application="python3 tools/benchmark_dflash_npu_backbone.py --mode eager --ctx-lens 2048 --warmup 1 --iters 2 --skip-parity"
  msprof --output=./prof_npu --application="python3 tools/benchmark_dflash_npu_backbone.py --mode npu_split_per_doc --ctx-lens 2048 --warmup 1 --iters 2 --skip-parity"
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from verl_speco.models.dflash import (  # noqa: E402
    DFlashConfig,
    DFlashDraftModel,
    build_dflash_split_attention_specs,
)


def _create_dflash_dense_attention_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    ctx_len: int,
    block_size: int,
    sliding_window: int | None = None,
    document_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    draft_len = num_blocks * block_size

    query_indices = torch.arange(draft_len, device=device)
    query_block_ids = query_indices // block_size
    query_anchors = anchor_positions.index_select(1, query_block_ids)
    query_valid = block_keep_mask.index_select(1, query_block_ids)

    context_indices = torch.arange(ctx_len, device=device)
    context_allowed = context_indices.view(1, 1, ctx_len) < query_anchors.unsqueeze(-1)
    if sliding_window is not None:
        context_allowed = context_allowed & (
            context_indices.view(1, 1, ctx_len)
            >= (query_anchors - sliding_window).unsqueeze(-1)
        )
    if document_ids is not None:
        query_docs = torch.gather(document_ids, 1, query_anchors)
        context_allowed = (
            context_allowed
            & (document_ids.unsqueeze(1) == query_docs.unsqueeze(-1))
            & (document_ids.unsqueeze(1) >= 0)
        )

    draft_block_ids = torch.arange(draft_len, device=device) // block_size
    draft_allowed = (
        query_block_ids.view(1, draft_len, 1) == draft_block_ids.view(1, 1, draft_len)
    ).expand(bsz, -1, -1)
    allowed = torch.cat([context_allowed, draft_allowed], dim=-1)

    total_len = ctx_len + draft_len
    key_indices = torch.arange(total_len, device=device)
    safe_self = key_indices.view(1, 1, total_len) == (ctx_len + query_indices).view(
        1, draft_len, 1
    )
    allowed = torch.where(query_valid.unsqueeze(-1), allowed, safe_self)
    return allowed.unsqueeze(1)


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


def _sync(device_mod) -> None:
    if device_mod is not None:
        device_mod.synchronize()


def _reset_peak_mem(device_mod) -> None:
    if device_mod is not None and hasattr(device_mod, "reset_peak_memory_stats"):
        device_mod.reset_peak_memory_stats()


def _peak_mem_gb(device_mod) -> float:
    if device_mod is not None and hasattr(device_mod, "max_memory_allocated"):
        return device_mod.max_memory_allocated() / (1024**3)
    return 0.0


@contextmanager
def _env_overrides(overrides: dict[str, str]):
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            os.environ[key] = value
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


_MODE_ENVS: dict[str, dict[str, str]] = {
    "eager": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "0",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "0",
        "VERL_SPECO_DFLASH_NPU_ROPE": "0",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "0",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "0",
    },
    "npu_rms_only": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "0",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "0",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "0",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "0",
    },
    "npu_rms_kv_fuse": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "0",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "0",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "1",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "0",
    },
    "npu_split": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "1",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "1",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "1",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "0",
    },
    "npu_split_per_doc": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "1",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "1",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "1",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "1",
    },
    "npu_split_per_doc_no_rope": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "1",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "0",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "1",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "1",
    },
    "npu_split_per_doc_no_kv_fuse": {
        "VERL_SPECO_DFLASH_NPU_ATTENTION": "1",
        "VERL_SPECO_DFLASH_NPU_RMS_NORM": "1",
        "VERL_SPECO_DFLASH_NPU_ROPE": "1",
        "VERL_SPECO_DFLASH_FUSE_KV_INPUT": "0",
        "VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT": "1",
    },
}


def _make_packed_inputs(
    *,
    ctx_len: int,
    num_anchors: int,
    block_size: int,
    num_docs: int,
    num_context_layers: int,
    hidden_size: int,
    device: torch.device,
    seed: int = 123,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    doc_ids = torch.full((1, ctx_len), -1, dtype=torch.long)
    usable = max(ctx_len - 4, 1)
    base_len = usable // num_docs
    anchors_list: list[int] = []
    keep_list: list[bool] = []

    anchors_per_doc = max(num_anchors // num_docs, 1)
    for d in range(num_docs):
        start = d * base_len
        end = (d + 1) * base_len if d + 1 < num_docs else usable
        if end <= start:
            continue
        doc_ids[0, start:end] = d
        # Include doc start (anchor with 0 context keys) + evenly spaced anchors.
        max_valid = max(end - block_size, start)
        span = max(max_valid - start, 1)
        count = (
            anchors_per_doc
            if d + 1 < num_docs
            else max(num_anchors - len(anchors_list) - 4, 0)
        )
        for i in range(count):
            if len(anchors_list) >= num_anchors:
                break
            pos = start + (i * span) // max(count, 1)
            anchors_list.append(min(pos, max_valid))
            keep_list.append(True)

    while len(anchors_list) < num_anchors:
        anchors_list.append(0)
        keep_list.append(False)

    anchors = torch.tensor(
        [anchors_list[:num_anchors]], dtype=torch.long, device=device
    )
    keep = torch.tensor([keep_list[:num_anchors]], dtype=torch.bool, device=device)
    doc_ids = doc_ids.to(device)

    draft_len = num_anchors * block_size
    ctx_pos = torch.arange(ctx_len, device=device).unsqueeze(0)
    draft_pos = (
        anchors.unsqueeze(-1) + torch.arange(block_size, device=device).view(1, 1, -1)
    ).view(1, draft_len)

    hidden_list = [
        torch.randn((1, ctx_len, hidden_size), generator=gen, dtype=torch.bfloat16).to(
            device
        )
        for _ in range(num_context_layers)
    ]
    noise_emb = torch.randn(
        (1, draft_len, hidden_size), generator=gen, dtype=torch.bfloat16
    ).to(device)
    grad_out = torch.randn(
        (1, draft_len, hidden_size), generator=gen, dtype=torch.bfloat16
    ).to(device)
    return {
        "document_ids": doc_ids,
        "anchors": anchors,
        "keep": keep,
        "ctx_pos": ctx_pos,
        "draft_pos": draft_pos,
        "hidden_list": hidden_list,
        "noise_emb": noise_emb,
        "grad_out": grad_out,
    }


def _run_one_step(
    model: DFlashDraftModel,
    batch: dict,
    *,
    mode: str,
    block_size: int,
    windows: list[int | None],
    use_autocast: bool,
    device: torch.device,
    device_mod,
) -> tuple[torch.Tensor, float, float]:
    ctx_len = batch["ctx_pos"].shape[1]
    mode_env = _MODE_ENVS[mode]
    use_split = mode_env["VERL_SPECO_DFLASH_NPU_ATTENTION"] == "1"
    enable_per_doc = mode_env["VERL_SPECO_DFLASH_NPU_PER_DOC_CONTEXT"] == "1"

    model.zero_grad(set_to_none=True)
    _sync(device_mod)
    t0 = time.perf_counter()

    with (
        _env_overrides(_MODE_ENVS[mode]),
        torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast
        ),
    ):
        context_feature = model.extract_context_feature(batch["hidden_list"])
        if use_split:
            split_specs = build_dflash_split_attention_specs(
                anchor_positions=batch["anchors"],
                block_keep_mask=batch["keep"],
                ctx_len=ctx_len,
                block_size=block_size,
                windows=windows,
                document_ids=batch["document_ids"],
                enable_per_doc_context=enable_per_doc,
            )
            out = model(
                draft_input_ids=None,
                context_feature=context_feature,
                draft_position_ids=batch["draft_pos"],
                context_position_ids=batch["ctx_pos"],
                split_attention_spec=split_specs,
                noise_embedding=batch["noise_emb"],
            )
        else:
            unique_w = list(dict.fromkeys(windows))
            mask_cache = {
                w: _create_dflash_dense_attention_mask(
                    batch["anchors"],
                    batch["keep"],
                    ctx_len,
                    block_size,
                    sliding_window=w,
                    document_ids=batch["document_ids"],
                )
                for w in unique_w
            }
            dense_mask = (
                mask_cache[unique_w[0]]
                if len(unique_w) == 1
                else [mask_cache[w] for w in windows]
            )
            out = model(
                draft_input_ids=None,
                context_feature=context_feature,
                draft_position_ids=batch["draft_pos"],
                context_position_ids=batch["ctx_pos"],
                dense_attention_mask=dense_mask,
                noise_embedding=batch["noise_emb"],
            )

    _sync(device_mod)
    t1 = time.perf_counter()

    (out * batch["grad_out"].to(out.dtype)).mean().backward()

    _sync(device_mod)
    t2 = time.perf_counter()
    return out.detach(), (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


def _cosine_and_rel_err(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    # Compute parity metrics in scale-normalized CPU FP64 so tiny gradients
    # (e.g. 1e-10..1e-30 under mean() loss) neither suffer F.cosine_similarity's
    # eps=1e-8 bias nor FP32 norm underflow, without invoking FP64 ops on NPU.
    af = a.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    bf = b.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if not bool(torch.isfinite(af).all().item()) or not bool(
        torch.isfinite(bf).all().item()
    ):
        return float("nan"), float("nan")
    if af.numel() == 0:
        return 1.0, 0.0
    max_abs = float(max(af.abs().max().item(), bf.abs().max().item()))
    if max_abs == 0.0:
        return 1.0, 0.0
    af_s = af / max_abs
    bf_s = bf / max_abs
    a_norm = float(af_s.norm().item())
    b_norm = float(bf_s.norm().item())
    diff_norm = float((af_s - bf_s).norm().item())
    if b_norm == 0.0:
        return 0.0, float("inf")
    rel = diff_norm / b_norm
    if a_norm == 0.0:
        return 0.0, rel
    cos = float((af_s * bf_s).sum().item() / (a_norm * b_norm))
    cos = max(-1.0, min(1.0, cos))
    return cos, rel


def _compare_parity(
    out: torch.Tensor,
    ref_out: torch.Tensor,
    test_grads: dict[str, torch.Tensor | None],
    ref_grads: dict[str, torch.Tensor],
) -> dict[str, object]:
    out_finite = bool(torch.isfinite(out).all().item())
    ref_out_finite = bool(torch.isfinite(ref_out).all().item())
    if out_finite and ref_out_finite:
        out_max = float((out.float() - ref_out.float()).abs().max().item())
        out_cos, out_rel = _cosine_and_rel_err(out, ref_out)
    else:
        out_max = float("nan")
        out_cos = float("nan")
        out_rel = float("nan")

    missing_grads: list[str] = []
    extra_grads: list[str] = []
    nonfinite_grads: list[str] = []
    min_grad_cos = 1.0
    max_grad_rel = 0.0
    worst_param = ""
    compared = 0

    for name, ref_grad in ref_grads.items():
        grad = test_grads.get(name)
        if grad is None:
            missing_grads.append(name)
            continue
        if not bool(torch.isfinite(grad).all().item()) or not bool(
            torch.isfinite(ref_grad).all().item()
        ):
            nonfinite_grads.append(name)
            min_grad_cos = float("nan")
            max_grad_rel = float("nan")
            worst_param = name
            continue
        compared += 1
        g_cos, g_rel = _cosine_and_rel_err(grad, ref_grad)
        if math.isnan(g_cos) or math.isnan(g_rel):
            nonfinite_grads.append(name)
            min_grad_cos = float("nan")
            max_grad_rel = float("nan")
            worst_param = name
            continue
        if not math.isnan(min_grad_cos) and g_cos < min_grad_cos:
            min_grad_cos = g_cos
            worst_param = name
        if not math.isnan(max_grad_rel) and g_rel > max_grad_rel:
            max_grad_rel = g_rel

    for name, grad in test_grads.items():
        if grad is not None and name not in ref_grads:
            extra_grads.append(name)

    if not ref_grads:
        min_grad_cos = float("nan")
        max_grad_rel = float("nan")
    elif missing_grads and compared == 0 and not nonfinite_grads:
        min_grad_cos = float("nan")
        max_grad_rel = float("nan")
        worst_param = missing_grads[0]

    grads_ok = not nonfinite_grads and not missing_grads and not extra_grads
    finite = out_finite and ref_out_finite and grads_ok and bool(ref_grads)
    return {
        "out_max": out_max,
        "out_rel": out_rel,
        "out_cos": out_cos,
        "out_finite": out_finite,
        "max_grad_rel": max_grad_rel,
        "min_grad_cos": min_grad_cos,
        "worst_param": worst_param,
        "missing_grads": missing_grads,
        "extra_grads": extra_grads,
        "nonfinite_grads": nonfinite_grads,
        "finite": finite,
    }


def _verify_parity(
    base_model: DFlashDraftModel,
    batch: dict,
    *,
    modes: list[str],
    block_size: int,
    windows: list[int | None],
    use_autocast: bool,
    device: torch.device,
    device_mod,
) -> bool:
    print("\n[Parity Check] comparing outputs & gradients against eager dense SDPA...")
    ref_model = deepcopy(base_model).to(device)
    ref_out, _, _ = _run_one_step(
        ref_model,
        batch,
        mode="eager",
        block_size=block_size,
        windows=windows,
        use_autocast=use_autocast,
        device=device,
        device_mod=device_mod,
    )
    ref_grads = {
        name: param.grad.detach().float().clone()
        for name, param in ref_model.named_parameters()
        if param.grad is not None
    }

    all_ok = True
    for mode in modes:
        if mode == "eager":
            continue
        test_model = deepcopy(base_model).to(device)
        out, _, _ = _run_one_step(
            test_model,
            batch,
            mode=mode,
            block_size=block_size,
            windows=windows,
            use_autocast=use_autocast,
            device=device,
            device_mod=device_mod,
        )
        test_grads = {
            name: (param.grad.detach() if param.grad is not None else None)
            for name, param in test_model.named_parameters()
        }
        stats = _compare_parity(out, ref_out, test_grads, ref_grads)
        if not stats["finite"]:
            all_ok = False
        extra_notes: list[str] = []
        if stats["missing_grads"]:
            extra_notes.append(f"missing_grads={len(stats['missing_grads'])}")
        if stats["extra_grads"]:
            extra_notes.append(f"extra_grads={len(stats['extra_grads'])}")
        if stats["nonfinite_grads"]:
            extra_notes.append(f"nonfinite_grads={len(stats['nonfinite_grads'])}")
        suffix = f" | {' '.join(extra_notes)}" if extra_notes else ""
        print(
            f"  mode={mode:<28} | out_max={stats['out_max']:.3e} "
            f"out_rel={stats['out_rel']:.3e} out_cos={stats['out_cos']:.6f} | "
            f"grad_max_rel={stats['max_grad_rel']:.3e} "
            f"min_grad_cos={stats['min_grad_cos']:.6f} ({stats['worst_param']}) | "
            f"finite={stats['finite']}{suffix}"
        )
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone Ascend 910B parity & speed micro-benchmark for DFlash/DSpark backbone."
    )
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", *_MODE_ENVS.keys()],
        help="Run 'all' comparison modes or a single mode (for msprof).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Include intermediate ablation modes (npu_rms_only, npu_rms_kv_fuse, no_rope, no_kv_fuse).",
    )
    parser.add_argument("--ctx-lens", type=int, nargs="+", default=[2048, 3736])
    parser.add_argument("--num-anchors", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--num-docs", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=5)
    parser.add_argument("--num-context-layers", type=int, default=5)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=12288)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--sliding-window", type=int, default=None)
    parser.add_argument(
        "--param-dtype",
        choices=["fp32", "bf16"],
        default="fp32",
        help="Parameter storage dtype (fp32+autocast mirrors DDP; bf16 mirrors FSDP2).",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    device, device_mod = _detect_device()
    use_autocast = device.type in {"npu", "cuda"} and args.param_dtype == "fp32"

    if args.mode == "all":
        modes = ["eager", "npu_split", "npu_split_per_doc"]
        if args.ablation:
            modes = [
                "eager",
                "npu_rms_only",
                "npu_rms_kv_fuse",
                "npu_split",
                "npu_split_per_doc_no_rope",
                "npu_split_per_doc_no_kv_fuse",
                "npu_split_per_doc",
            ]
    else:
        modes = [args.mode]

    print(
        f"[Config] device={device} param_dtype={args.param_dtype} autocast={use_autocast} "
        f"layers={args.num_layers} H={args.hidden_size} inter={args.intermediate_size} "
        f"Nq={args.num_heads} Nkv={args.num_kv_heads} D={args.head_dim} "
        f"anchors={args.num_anchors} block={args.block_size} docs={args.num_docs} "
        f"window={args.sliding_window}"
    )

    cfg = DFlashConfig(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        vocab_size=1024,
        num_target_layers=36,
        num_context_layers=args.num_context_layers,
        target_hidden_size=args.hidden_size,
        target_num_hidden_layers=36,
        target_layer_ids=[1, 9, 17, 25, 33][: args.num_context_layers],
        sliding_window=args.sliding_window,
        use_sliding_window=args.sliding_window is not None,
    )
    windows = [args.sliding_window] * args.num_layers

    torch.manual_seed(0)
    base_model = DFlashDraftModel(cfg)
    if args.param_dtype == "bf16":
        base_model = base_model.to(torch.bfloat16)

    if not args.skip_parity and len(modes) > 1:
        parity_batch = _make_packed_inputs(
            ctx_len=min(args.ctx_lens[0], 512),
            num_anchors=min(args.num_anchors, 64),
            block_size=args.block_size,
            num_docs=args.num_docs,
            num_context_layers=args.num_context_layers,
            hidden_size=args.hidden_size,
            device=device,
        )
        parity_ok = _verify_parity(
            base_model,
            parity_batch,
            modes=modes,
            block_size=args.block_size,
            windows=windows,
            use_autocast=use_autocast,
            device=device,
            device_mod=device_mod,
        )
        if not parity_ok:
            print(
                "[Parity Check] FAILED: non-finite, missing, or unexpected "
                "outputs/gradients detected.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    model = base_model.to(device)
    for ctx_len in args.ctx_lens:
        print(
            f"\n=== Benchmark ctx_len={ctx_len}, draft_len={args.num_anchors * args.block_size}, "
            f"docs={args.num_docs}, warmup={args.warmup}, iters={args.iters} ==="
        )
        batch = _make_packed_inputs(
            ctx_len=ctx_len,
            num_anchors=args.num_anchors,
            block_size=args.block_size,
            num_docs=args.num_docs,
            num_context_layers=args.num_context_layers,
            hidden_size=args.hidden_size,
            device=device,
        )
        eager_total_med = None
        for mode in modes:
            for _ in range(args.warmup):
                _run_one_step(
                    model,
                    batch,
                    mode=mode,
                    block_size=args.block_size,
                    windows=windows,
                    use_autocast=use_autocast,
                    device=device,
                    device_mod=device_mod,
                )
            _reset_peak_mem(device_mod)
            fwd_times: list[float] = []
            bwd_times: list[float] = []
            for _ in range(args.iters):
                _, f_ms, b_ms = _run_one_step(
                    model,
                    batch,
                    mode=mode,
                    block_size=args.block_size,
                    windows=windows,
                    use_autocast=use_autocast,
                    device=device,
                    device_mod=device_mod,
                )
                fwd_times.append(f_ms)
                bwd_times.append(b_ms)
            f_med = statistics.median(fwd_times)
            b_med = statistics.median(bwd_times)
            tot_med = statistics.median([f + b for f, b in zip(fwd_times, bwd_times)])
            peak_gb = _peak_mem_gb(device_mod)
            if mode == "eager":
                eager_total_med = tot_med
            speedup = (
                f"{eager_total_med / tot_med:.2f}x"
                if eager_total_med is not None and tot_med > 0
                else "-"
            )
            print(
                f"  {mode:<28} | fwd_p50={f_med:7.2f} ms | bwd_p50={b_med:7.2f} ms | "
                f"total_p50={tot_med:7.2f} ms | peak={peak_gb:5.2f} GB | speedup={speedup}"
            )


if __name__ == "__main__":
    main()
