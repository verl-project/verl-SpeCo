# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Compare complete, aligned training logs including trial and rollback steps."""

import argparse
import io
import math
from pathlib import Path
import re
import zipfile
from contextlib import contextmanager


@contextmanager
def open_log(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".log")]
            if len(names) != 1:
                raise ValueError("Expected exactly one .log per archive")
            with io.TextIOWrapper(archive.open(names[0]), errors="replace") as stream:
                yield stream
    else:
        with path.open(encoding="utf8", errors="replace") as stream:
            yield stream


def load(path):
    rows = {}
    with open_log(path) as stream:
        for line in stream:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
            match = re.search(r"\bstep:\s*(\d+)\s+-\s+", line)
            if not match or "timing_s/" not in line:
                continue
            step = int(match[1])
            if step in rows:
                raise ValueError(f"Duplicate step {step} in {path}")
            fields = dict(
                re.findall(
                    r"(timing_s/gen|timing_s/step|spec_decode/effective_output_tokens):\s*([^\s]+)",
                    line,
                )
            )
            row = {}
            for key in (
                "timing_s/gen",
                "timing_s/step",
                "spec_decode/effective_output_tokens",
            ):
                if key not in fields and key.startswith("spec_decode"):
                    continue
                value = float(fields.get(key, "nan"))
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(
                        f"Missing or invalid {key} at step {step} in {path}"
                    )
                row[key] = value
            rows[step] = row
    if not rows or max(rows) - min(rows) + 1 != len(rows):
        raise ValueError(f"Empty or nonconsecutive step range in {path}")
    return rows


def summarize(rows):
    totals = {
        name: sum(row[name] for row in rows.values())
        for name in ("timing_s/gen", "timing_s/step")
    }
    key = "spec_decode/effective_output_tokens"
    if all(key in row for row in rows.values()):
        tokens = sum(row[key] for row in rows.values())
        totals["output_tokens"] = tokens
        totals["gen_s_per_M_tokens"] = totals["timing_s/gen"] * 1e6 / tokens
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    ref = load(args.baseline)
    before = summarize(ref)
    print(f"Steps {min(ref)}-{max(ref)} ({len(ref)} steps)")
    print("Baseline", before)
    if args.candidate:
        run = load(args.candidate)
        if ref.keys() != run.keys():
            parser.error("The two logs must cover the same step IDs")
        after = summarize(run)
        print("Candidate", after)
        for key in before:
            if key not in after or key == "output_tokens":
                continue
            print(
                f"{key} saved {before[key] - after[key]:+.3f} s ({1 - after[key] / before[key]:+.2%})"
            )
        if "output_tokens" in before and "output_tokens" in after:
            print(
                f"Output volume change {after['output_tokens'] / before['output_tokens'] - 1:+.2%}"
            )
        else:
            print(
                "Output volume unavailable. Check equivalent workloads before attributing savings."
            )


if __name__ == "__main__":
    main()
