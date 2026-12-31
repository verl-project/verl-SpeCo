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
"""Estimate logical draft KV bytes per sequence per rank from a draft config."""

import argparse
import json
from pathlib import Path

from verl_speco.models.dflash.draft_attention.cache import cache_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Draft config.json or checkpoint directory"
    )
    parser.add_argument("--context-len", type=int, required=True)
    parser.add_argument("--tp", nargs="+", type=int, default=[1])
    parser.add_argument("--dtype-bytes", type=int, default=2)
    args = parser.parse_args()
    path = args.config / "config.json" if args.config.is_dir() else args.config
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        for tp in args.tp:
            size = cache_bytes(config, args.context_len, args.dtype_bytes, tp)
            print(
                f"TP={tp} logical KV/sequence/rank: {size} bytes ({size / 2**20:.3f} MiB)"
            )
        if config.get("sliding_window"):
            print(
                "Window savings assume eviction. Actual engine allocations can be larger."
            )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
