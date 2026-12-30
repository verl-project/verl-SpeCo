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
"""Shared rollout contract for the Qwen4 DSpine2 b8 checkpoint."""

import json
from pathlib import Path
from typing import Any

BLOCK_SIZE = 8
NUM_PROPOSALS = BLOCK_SIZE - 1


def validate_dspine2(drafter: dict[str, Any]) -> int:
    """SpeCo counts the anchor in the verification block on both engines."""
    if drafter.get("enable_drafter_training"):
        raise ValueError("DSPINE2 rollout requires enable_drafter_training=false")
    path = drafter.get("model_path")
    if not path:
        raise ValueError("DSPINE2 requires drafter.model_path")
    block = BLOCK_SIZE
    verify = (drafter.get("rollout") or {}).get("spec_verify_tokens")
    if verify is not None and str(verify) != str(block):
        raise ValueError(
            f"DSPINE2 requires drafter.rollout.spec_verify_tokens={block}, got {verify}"
        )

    # Remote HF IDs are resolved by the engine on the rollout worker.
    directory = Path(path)
    if directory.is_dir():
        if not (directory / "config.json").is_file():
            raise ValueError(f"DSPINE2 checkpoint is missing config.json at {path}")
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"Invalid DSPINE2 config.json at {path}")
        spec = config.get("dspine2_config")
        if (
            "Qwen4DSpine2DraftModel" not in (config.get("architectures") or [])
            or not isinstance(spec, dict)
            or spec.get("version", 2) != 2
        ):
            raise ValueError(
                f"Expected a Qwen4DSpine2DraftModel v2 checkpoint at {path}"
            )
        for section in (config, config.get("dflash_config") or {}, spec):
            if (
                not isinstance(section, dict)
                or section.get("block_size", block) != block
                or section.get("num_proposals", NUM_PROPOSALS) != NUM_PROPOSALS
            ):
                raise ValueError("DSPINE2 b8 requires block_size=8 and num_proposals=7")
    return block
