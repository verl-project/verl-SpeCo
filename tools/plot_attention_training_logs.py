# SPDX-License-Identifier: Apache-2.0
"""Compare standalone training logs without importing the training environment.

Requires matplotlib. Example:
python tools/plot_attention_training_logs.py --log-dir /path/to/run/logs --output-dir /path/to/results
"""

import argparse
import csv
import json
import math
import re
from collections import deque
from pathlib import Path
from statistics import fmean

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[-+]?(?:nan|inf)"
PAIR = re.compile(rf"([A-Za-z_][\w/.-]*)\s*[:=]\s*({NUMBER})(?:s)?(?![\w.])", re.I)
STEP = re.compile(r"\bstep\s*[:=]\s*(\d+)")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ALIASES = {
    "avg_loss": "train/avg_loss", "avg_acc": "train/avg_acc",
    "top1": "train/top1_acc", "top5": "train/top5_acc",
    "mean_accept_length": "train/mean_accept_length", "lr": "train/lr",
    "simulated_acc_len": "train/simulated_acc_len",
}


def parse_log(path):
    """Merge compact rank-zero and console records by step; console has priority."""
    rows, priorities = {}, {}
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = ANSI.sub("", line)
            compact = "[standalone drafter metrics]" in line
            console = bool(re.search(r"\bstep:\s*\d+", line)) and "train/" in line
            if not (compact or console):
                continue
            match = STEP.search(line)
            if not match:
                continue
            step = int(match[1])
            row = rows.setdefault(step, {})
            priority = 1 if console else 0
            for key, raw in PAIR.findall(line[match.end():]):
                if key == "step":
                    continue
                key = ALIASES.get(key, "perf/" + key if "/" not in key and key.endswith("_time") else key)
                if not key.startswith(("train/", "perf/")):
                    continue
                if priority >= priorities.get((step, key), -1):
                    row[key] = float(raw)
                    priorities[step, key] = priority
    return {step: row for step, row in sorted(rows.items()) if row}


def smooth(values, window):
    queue, total, result = deque(), 0.0, []
    for value in values:
        queue.append(value)
        total += value
        if len(queue) > window:
            total -= queue.popleft()
        result.append(total / len(queue))
    return result


def parse_memory(path, min_seconds=0, max_seconds=None):
    """Read actual board-wide samples in MiB; aggregate only complete query ticks."""
    samples, invalid = {}, 0
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            try:
                elapsed = float(row["elapsed_s"])
                used, total = float(row["memory_used_mib"]), float(row["memory_total_mib"])
                expected = int(row["expected_gpu_count"])
                sample = int(row["sample_id"])
                gpu = str(int(row["gpu_index"]))
                if not all(math.isfinite(v) for v in (elapsed, used, total)) or not (
                    elapsed >= 0 and 0 <= used <= total and total > 0 and expected > 0 and sample >= 0
                ):
                    raise ValueError("Invalid sample")
                if elapsed < min_seconds or (max_seconds is not None and elapsed > max_seconds):
                    continue
                tick = samples.setdefault(sample, {"elapsed": elapsed, "expected": expected, "values": {}})
                if tick["expected"] != expected or tick["elapsed"] != elapsed:
                    raise ValueError("Inconsistent sample metadata")
                tick["values"][gpu] = used
            except (KeyError, TypeError, ValueError):
                invalid += 1
    series, incomplete = {}, 0
    for tick in sorted(samples.values(), key=lambda tick: tick["elapsed"]):
        for gpu, used in tick["values"].items():
            series.setdefault("gpu_" + gpu, []).append((tick["elapsed"], used))
        if len(tick["values"]) == tick["expected"]:
            series.setdefault("all_gpus", []).append((tick["elapsed"], sum(tick["values"].values())))
        else:
            incomplete += 1
    return {"series": series, "incomplete_samples": incomplete, "invalid_rows": invalid}


def memory_statistics(data):
    return {key: {"mean_mib": fmean(v for _, v in points),
                  "peak_mib": max(v for _, v in points), "samples": len(points)}
            for key, points in data["series"].items() if points}


def find_draft_config(log_path):
    """Locate the newest completed draft checkpoint, never the teacher config."""
    kind = log_path.stem.removeprefix("train_")
    folder = {"baseline": "gqa", "mamba": "mamba2_block"}.get(kind, kind)
    root = log_path.parent.parent / folder
    candidates = [p for p in root.glob("draft_step_*") if re.fullmatch(r"draft_step_\d+", p.name)]
    for checkpoint in sorted(candidates, key=lambda p: int(p.name.rsplit("_", 1)[1]), reverse=True):
        metadata = checkpoint / "metadata.json"
        if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")).get("complete") is False:
            continue
        for name in ("speco_training_config.json", "config.json"):
            path = checkpoint / name
            if path.is_file():
                return path
    return None


def estimate_cache(config, context_len, dtype_bytes=2, tp_size=1):
    """Logical persistent payload matching draft_attention/*.py cache_bytes formulas.

    Dependency-free for plotting without torch. Excludes block-local workspace,
    weights, allocator/page and serving overhead.
    """
    cfg = dict(config)
    if isinstance(cfg.get("transformer_layer_config"), dict):
        cfg.update({k: v for k, v in cfg["transformer_layer_config"].items() if v is not None})

    def positive(name, value):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be an explicit positive integer; got {value!r}")
        return value

    def dimension(name):
        return positive(name, cfg.get(name))

    positive("context_len", context_len)
    positive("dtype_bytes", dtype_bytes)
    positive("tp_size", tp_size)
    layers = dimension("num_hidden_layers")
    kind = cfg.get("draft_attn") or (
        "mamba2_block" if cfg.get("mamba_inner_size") is not None
        else "mla" if cfg.get("kv_lora_rank") is not None else "gqa"
    )
    kv, ssm, conv = 0, 0, 0
    if kind == "mamba2_block":
        if tp_size != 1:
            raise ValueError("Mamba state layout only supports draft TP=1")
        if cfg.get("mamba_state_dtype", "float32") != "float32" or cfg.get("mamba_version", 1) != 1:
            raise ValueError("Only the implemented Mamba v1 FP32 state layout is supported")
        inner, state, width = (dimension(k) for k in ("mamba_inner_size", "mamba_state_size", "mamba_conv_width"))
        ssm = layers * 4 * inner * state
        conv = layers * dtype_bytes * (width - 1) * (inner + state)
    elif kind in {"gqa", "mla"}:
        heads = dimension("num_attention_heads")
        if heads % tp_size:
            raise ValueError("num_attention_heads must be divisible by draft TP")
        if kind == "mla":
            if cfg.get("sliding_window") is not None:
                raise ValueError("MLA does not support sliding_window")
            kv = layers * context_len * dtype_bytes * (dimension("kv_lora_rank") + dimension("qk_rope_head_dim"))
        else:
            kv_heads = dimension("num_key_value_heads")
            if heads % kv_heads or max(kv_heads, tp_size) % min(kv_heads, tp_size):
                raise ValueError("KV heads must divide query heads and shard/replicate evenly across TP")
            head_dim = cfg.get("head_dim")
            if head_dim is None:
                hidden = dimension("hidden_size")
                if hidden % heads:
                    raise ValueError("Cannot derive head_dim")
                head_dim = hidden // heads
            positive("head_dim", head_dim)
            tokens = layers * context_len
            window = cfg.get("sliding_window")
            if window is not None and cfg.get("use_sliding_window") is True:
                positive("sliding_window", window)
                types = cfg.get("layer_types")
                if types is not None and len(types) != layers:
                    raise ValueError("layer_types length must match draft layer count")
                count = layers if types is None else sum(t == "sliding_attention" for t in types)
                tokens -= count * max(0, context_len - window)
            kv = dtype_bytes * tokens * 2 * max(1, kv_heads // tp_size) * head_dim
    else:
        raise ValueError(f"Unsupported draft attention: {kind}")
    return dict(kind=kind, estimated_bytes=kv + ssm + conv, kv_payload_bytes=kv,
                ssm_state_bytes=ssm, conv_history_bytes=conv, serving_supported=kind != "mamba2_block")


def compare_cache_estimates(paths, labels, out, plt, args):
    dtype_bytes = {"bf16": 2, "fp16": 2, "fp32": 4}[args.cache_dtype]
    lengths = sorted(set(args.cache_context_lengths))
    notes = ["THEORETICAL ESTIMATE: persistent draft KV/state payload (not measured VRAM)",
             f"Common contexts: {lengths}; dtype: {args.cache_dtype}; draft TP: {args.cache_tp_size}",
             "Scope: ONE sequence, ALL draft layers, ONE draft TP rank; teacher TP/training GPU count are irrelevant.",
             "GQA: dtype_bytes * 2 * layers * context * local_KV_heads * head_dim (window-aware).",
             "MLA: dtype_bytes * layers * context * (kv_lora_rank + qk_rope_head_dim).",
             "MLA assumes compressed latent KV retention; not materialized full K/V used during training.",
             "Mamba: layers * [4 * inner * state + dtype_bytes * (conv_width-1) * (inner+state)].",
             "Mamba FP32 SSM state + requested-dtype convolution history is context-independent;",
             "it is a logical state estimate of the TRAINING-ONLY design, not proven vLLM inference memory.",
             "Excluded: weights, activations, gradients, optimizer, temporary block-local KV/workspace,",
             "paging, alignment, rollback/checkpoint copies, allocator and serving overhead.",
             "No nvidia-smi sample is used in these formulas. No mean/peak is assigned to analytical values.", ""]
    records, provenance = [], {}
    for index, (label, log) in enumerate(zip(labels, paths)):
        try:
            config_path = args.draft_configs[index] if args.draft_configs else find_draft_config(log)
            if config_path is None:
                raise ValueError("No saved draft config found; supply --draft-configs in log order")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            group = [dict(label=label, context_tokens=length, cache_dtype=args.cache_dtype,
                          draft_tp_size=args.cache_tp_size, measurement_type="theoretical_estimate", measured=False,
                          config_source=str(config_path.resolve()),
                          **estimate_cache(config, length, dtype_bytes, args.cache_tp_size)) for length in lengths]
            provenance[label] = dict(config_source=str(config_path.resolve()), config=config)
            notes += [f"[{label}] config={config_path.resolve()}", "context_tokens\testimated_MiB\tkind"]
            for record in group:
                record["estimated_mib"] = record["estimated_bytes"] / 2**20
                notes.append(f"{record['context_tokens']}\t{record['estimated_mib']:.6f}\t{record['kind']}")
            records.extend(group)
        except (OSError, ValueError, TypeError) as error:
            provenance[label] = {"unavailable_reason": str(error)}
            notes.append(f"[{label}] N/A: {error}")
        notes.append("")
    columns = ["label", "kind", "measurement_type", "measured", "context_tokens", "cache_dtype", "draft_tp_size", "estimated_bytes",
               "estimated_mib", "kv_payload_bytes", "ssm_state_bytes", "conv_history_bytes",
               "serving_supported", "config_source"]
    with (out / "kv_state_estimates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    (out / "kv_state_estimates.json").write_text(json.dumps(
        dict(measured=False, scope="per_sequence_all_draft_layers_per_draft_TP_rank", records=records,
             config_provenance=provenance), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "kv_state_estimates.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for index, label in enumerate(labels):
        points = [r for r in records if r["label"] == label]
        for ax in axes:
            if points:
                suffix = " (state; training-only)" if points[0]["kind"] == "mamba2_block" else ""
                ax.plot([p["context_tokens"] for p in points], [p["estimated_mib"] for p in points],
                        label=label + suffix, marker="o", color=f"C{index % 10}")
    for ax in axes:
        ax.set_title(f"ESTIMATE: logical KV/state, {args.cache_dtype}, draft TP={args.cache_tp_size}")
        ax.set_xlabel("Common context length (tokens)")
        ax.set_ylabel("MiB per sequence / all draft layers / TP rank")
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "N/A: supply saved draft configs", ha="center", transform=ax.transAxes)
    if records:
        axes[1].set_yscale("log")
    fig.savefig(out / "kv_state_estimates.png", dpi=160)
    plt.close(fig)
    return notes


def compare_memory(paths, labels, out, plt, args):
    notes = ["GPU memory: actual nvidia-smi board-wide memory.used samples (MiB).",
             "Not process-isolated; includes CUDA context, allocator pools, other processes, etc.",
             "Window: each group launch through final checkpoint/worker exit; teacher is already running.",
             "Means are arithmetic sample means; peaks are maximum observed samples, not exact runtime peaks.",
             "all_gpus: sum at the same query tick; never sum independent per-GPU peaks.",
             "Incomplete ticks are excluded from all_gpus; valid per-GPU observations remain.",
             "Training step filters do NOT apply to memory. Use --memory-min-seconds/--memory-max-seconds.",
             f"Memory seconds filter: {args.memory_min_seconds}..{args.memory_max_seconds or 'end'}", ""]
    data = {role: {} for role in ("teacher", "training")}
    table = []
    for label, path in zip(labels, paths):
        for role in data:
            kind = path.stem.removeprefix("train_")
            memory_path = (args.memory_dir or path.parent) / f"memory_{kind}_{role}.csv"
            if not memory_path.is_file():
                notes.append(f"[{label}/{role}] NO MEASUREMENT: {memory_path}")
                continue
            measured = parse_memory(memory_path, args.memory_min_seconds, args.memory_max_seconds)
            data[role][label] = measured
            notes += [f"[{label}/{role}] {memory_path.resolve()}",
                      f"Invalid rows: {measured['invalid_rows']}; incomplete ticks: {measured['incomplete_samples']}",
                      "scope\tmean_GiB\tsampled_peak_GiB\tsamples"]
            stats = memory_statistics(measured)
            if not stats:
                notes.append("NO VALID SAMPLES in selected time range")
            for scope, values in sorted(stats.items()):
                mean, peak, count = values["mean_mib"] / 1024, values["peak_mib"] / 1024, values["samples"]
                notes.append(f"{scope}\t{mean:.6f}\t{peak:.6f}\t{count}")
                table.append([label, role, scope, mean, peak, count])
            notes.append("")
    with (out / "gpu_memory_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "role", "scope", "mean_gib", "sampled_peak_gib", "samples"])
        writer.writerows(table)
    for role, runs in data.items():
        scopes = sorted({scope for measured in runs.values() for scope in measured["series"]})
        if not scopes:
            continue
        fig, axes = plt.subplots(math.ceil(len(scopes) / 2), 2, squeeze=False,
                                 figsize=(14, 4 * math.ceil(len(scopes) / 2)), layout="constrained")
        for ax, scope in zip(axes.flat, scopes):
            for index, label in enumerate(labels):
                points = runs.get(label, {}).get("series", {}).get(scope, [])
                if points:
                    x, y = zip(*points)
                    ax.plot(x, smooth([v / 1024 for v in y], args.smooth_window),
                            label=label, color=f"C{index % 10}", linewidth=1.2)
            ax.set_title(f"{role}/{scope}: measured board memory (not KV cache)")
            ax.set_xlabel("Seconds since group launch (includes initialization and saving)")
            ax.set_ylabel("GiB")
            ax.grid(alpha=0.25)
            ax.legend()
        for ax in list(axes.flat)[len(scopes):]:
            ax.set_visible(False)
        fig.savefig(out / f"memory_{role}.png", dpi=160)
        plt.close(fig)
    kv_notes = ["KV CACHE / STATE: measurement versus estimate", "",
                "nvidia-smi memory.used is sampled whole-board VRAM, NOT a KV-cache measurement.",
                "No measured draft inference KV/state bytes are collected by standalone training.",
                "Draft logical estimates are in kv_state_estimates.png/.csv/.txt/.json, not derived from VRAM.",
                "The separate compare_dspark_attention.py logical_cache_bytes is a THEORETICAL ESTIMATE",
                "per sequence/per TP rank/all draft layers, excluding allocator/page overhead; not loaded here.",
                "teacher.log GPU KV cache usage (%) is runtime block occupancy of the common TEACHER.",
                "Teacher startup Available KV cache memory/token capacity is profiling/layout-derived capacity,",
                "potentially including CUDA-graph estimates; neither is a measured draft cache footprint.",
                "Missing draft cache measurements are N/A, never zero."]
    (out / "kv_cache_notes.txt").write_text("\n".join(kv_notes) + "\n", encoding="utf-8")
    (out / "memory_summary.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    return notes + [""] + kv_notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log-dir", type=Path, help="Directory containing train_baseline/mla/mamba.log")
    source.add_argument("--logs", type=Path, nargs="+", help="Explicit log paths, in legend order")
    parser.add_argument("--labels", nargs="+", help="Optional legend names, one per log")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-step", type=int, default=1, help="Inclusive; use to exclude warmup")
    parser.add_argument("--max-step", type=int, help="Inclusive")
    parser.add_argument("--smooth-window", type=int, default=1, help="Trailing mean for plots only")
    parser.add_argument("--memory-dir", type=Path, help="Memory CSV directory; default: each training log's directory")
    parser.add_argument("--memory-min-seconds", type=float, default=0)
    parser.add_argument("--memory-max-seconds", type=float)
    parser.add_argument("--draft-configs", type=Path, nargs="+",
                        help="Saved draft config JSONs, one per log; default: newest checkpoint beside logs")
    parser.add_argument("--cache-context-lengths", type=int, nargs="+", default=[2048, 8192, 32768])
    parser.add_argument("--cache-dtype", choices=("bf16", "fp16", "fp32"), default="bf16",
                        help="KV/conv dtype; Mamba SSM state always stays FP32")
    parser.add_argument("--cache-tp-size", type=int, default=1, help="Draft cache TP, independent of teacher TP")
    args = parser.parse_args()
    if args.smooth_window < 1 or args.min_step < 0:
        parser.error("smooth-window must be positive and min-step non-negative")
    if args.max_step is not None and args.max_step < args.min_step:
        parser.error("max-step must be >= min-step")
    if not math.isfinite(args.memory_min_seconds) or args.memory_min_seconds < 0 or (
        args.memory_max_seconds is not None and (
            not math.isfinite(args.memory_max_seconds) or args.memory_max_seconds < args.memory_min_seconds
        )
    ):
        parser.error("Memory time range must be finite, non-negative and ordered")
    paths = args.logs or [args.log_dir / f"train_{kind}.log" for kind in ("baseline", "mla", "mamba")]
    labels = args.labels or [p.stem.removeprefix("train_") for p in paths]
    if len(labels) != len(paths) or len(set(labels)) != len(labels):
        parser.error("Provide one unique label per log")
    if args.draft_configs and len(args.draft_configs) != len(paths):
        parser.error("Provide one --draft-configs path per log, in the same order")
    if args.cache_tp_size < 1 or any(length < 1 for length in args.cache_context_lengths):
        parser.error("Cache context lengths and TP size must be positive")
    runs = {}
    for label, path in zip(labels, paths):
        if not path.is_file():
            parser.error(f"Missing log: {path}")
        rows = parse_log(path)
        rows = {s: r for s, r in rows.items() if s >= args.min_step and (args.max_step is None or s <= args.max_step)}
        if not rows:
            parser.error(f"No training metrics in selected step range: {path}")
        runs[label] = rows
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error("matplotlib is required; install its wheel in the plotting environment")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metrics = sorted({key for rows in runs.values() for row in rows.values() for key in row
                      if key not in {"train/step", "train/global_step"}})
    summary = ["Standalone training log comparison", "",
               "Means: arithmetic mean of finite logged values per step (not token weighted).",
               "Duplicate step/metric: last record wins; console takes priority over compact logs.",
               "Step resets in concatenated runs are merged; use separate logs for separate runs.",
               "Missing/nonfinite values are excluded; no zero filling or interpolation.",
               "Plots alone use trailing smoothing; statistics and CSV always use raw values.",
               f"Step filter: {args.min_step}..{args.max_step or 'end'}; smoothing: {args.smooth_window}",
               "Acceptance length is the training log metric, not a vLLM inference measurement.", ""]
    for label, path in zip(labels, paths):
        rows = runs[label]
        summary += [f"[{label}]", f"Source: {path.resolve()}",
                    f"Logged steps: {len(rows)}; range: {min(rows)}..{max(rows)}",
                    "metric\tmean\tfinite_count\tnonfinite_count"]
        for metric in metrics:
            values = [r[metric] for r in rows.values() if metric in r]
            finite = [v for v in values if math.isfinite(v)]
            mean = f"{fmean(finite):.10g}" if finite else "N/A"
            summary.append(f"{metric}\t{mean}\t{len(finite)}\t{len(values) - len(finite)}")
        summary.append("")
    positions = sorted((m for m in metrics if re.fullmatch(r"train/acc_\d+", m)),
                       key=lambda m: int(m.rsplit("_", 1)[1]))
    if not positions:
        summary.append("Per-position accs are absent from these logs; avg_acc/top1/top5 are plotted when present.")
    summary += ["", *compare_memory(paths, labels, out, plt, args)]
    summary += ["", *compare_cache_estimates(paths, labels, out, plt, args)]
    (out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "step", *metrics])
        for label, rows in runs.items():
            for step, row in rows.items():
                writer.writerow([label, step, *(row.get(m, "") for m in metrics)])

    def draw(ax, metric):
        for index, (label, rows) in enumerate(runs.items()):
            points = [(s, row[metric]) for s, row in rows.items()
                      if metric in row and math.isfinite(row[metric])]
            if points:
                x, y = zip(*points)
                ax.plot(x, smooth(y, args.smooth_window), label=label,
                        color=f"C{index % 10}", linewidth=1.2, marker="." if len(x) < 20 else None)
        ax.set_title(metric)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Seconds" if metric.startswith("perf/") and "time" in metric else "Value")
        ax.grid(alpha=0.25)
        if ax.lines:
            ax.legend()

    for metric in metrics:
        fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
        draw(ax, metric)
        fig.savefig(out / (metric.replace("/", "__") + ".png"), dpi=160)
        plt.close(fig)
    overview = [m for m in ("train/mean_accept_length", "train/avg_acc", "perf/step_time",
                            "train/avg_loss", "train/top1_acc", "train/top5_acc") if m in metrics]
    for name, group in (("overview", overview), ("accs", positions)):
        if not group:
            continue
        fig, axes = plt.subplots(math.ceil(len(group) / 2), 2, squeeze=False,
                                 figsize=(14, 4 * math.ceil(len(group) / 2)), layout="constrained")
        for ax, metric in zip(axes.flat, group):
            draw(ax, metric)
        for ax in list(axes.flat)[len(group):]:
            ax.set_visible(False)
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
    print(f"Saved {len(runs)} runs, {len(metrics)} metrics to {out.resolve()}")
    print("Summary: summary.txt; raw values: metrics.csv; plots: *.png")


if __name__ == "__main__":
    main()
