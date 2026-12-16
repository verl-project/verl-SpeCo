# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Build an upstream vLLM patch from a local checkout, without modifying it."""

import argparse
import difflib
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Upstream API changed, expected one occurrence of {old!r}")
    return source.replace(old, new, 1)


def build_patch(upstream):
    path = "vllm/models/kimi_k3/nvidia/dspark_mla.py"
    original = (upstream / path).read_text(encoding="utf-8")
    modified = original
    for old, new in (
        (
            "class K3DSparkDecoderLayer(nn.Module):",
            "class K3DSparkDecoderLayer(nn.Module):\n    attention_class = K3DSparkAttention\n",
        ),
        (
            "self.self_attn = K3DSparkAttention(",
            "self.self_attn = self.attention_class(",
        ),
        (
            "class K3DSparkModel(nn.Module):",
            "class K3DSparkModel(nn.Module):\n    decoder_layer_class = K3DSparkDecoderLayer\n",
        ),
        (
            "self.config.target_hidden_size * self.config.num_target_layers,",
            "self.get_context_input_size(),",
        ),
        (
            "                K3DSparkDecoderLayer(",
            "                self.decoder_layer_class(",
        ),
        (
            "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n        assert self.embed_tokens",
            "    def get_context_input_size(self):\n        return self.config.target_hidden_size * self.config.num_target_layers\n\n    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n        assert self.embed_tokens",
        ),
        (
            "class K3DSparkForCausalLM(nn.Module):",
            "class K3DSparkForCausalLM(nn.Module):\n    model_class = K3DSparkModel\n",
        ),
        ("self.model = K3DSparkModel(", "self.model = self.model_class("),
    ):
        modified = replace_once(modified, old, new)
    files = [(path, original, modified)]

    path = "vllm/model_executor/models/registry.py"
    original = (upstream / path).read_text(encoding="utf-8")
    modified = replace_once(
        original,
        '    "K3DSparkModel": (',
        '    "Glm5DSparkForCausalLM": (\n        "vllm.models.kimi_k3.nvidia.glm5_dspark",\n        "Glm5DSparkForCausalLM",\n    ),\n    "K3DSparkModel": (',
    )
    files.append((path, original, modified))

    path = "vllm/v1/worker/gpu/spec_decode/dspark/config.py"
    original = (upstream / path).read_text(encoding="utf-8")
    modified = replace_once(
        original,
        '"MistralLarge4DSparkModel" in draft.architectures',
        'any(\n                arch in draft.architectures\n                for arch in ("MistralLarge4DSparkModel", "Glm5DSparkForCausalLM")\n            )',
    )
    files.append((path, original, modified))
    for name in ("glm5_dspark.py", "glm5_dspark_ops.py"):
        files.append(
            (
                f"vllm/models/kimi_k3/nvidia/{name}",
                "",
                Path(__file__).with_name(name).read_text(encoding="utf-8"),
            )
        )
    files.append(
        (
            "vllm/models/kimi_k3/nvidia/glm5_dspark_update.py",
            "",
            (
                Path(__file__).resolve().parents[2]
                / "verl_speco/ops/draft_weight_update.py"
            ).read_text(encoding="utf-8"),
        )
    )

    parts = []
    for path, original, modified in files:
        parts.append(f"diff --git a/{path} b/{path}\n")
        if not original:
            parts.append("new file mode 100644\n")
        parts.extend(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                modified.splitlines(keepends=True),
                fromfile=f"a/{path}" if original else "/dev/null",
                tofile=f"b/{path}",
            )
        )
    return "".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("vllm-glm5-dspark.patch"),
    )
    args = parser.parse_args()
    args.output.write_text(build_patch(args.upstream), encoding="utf-8", newline="\n")
