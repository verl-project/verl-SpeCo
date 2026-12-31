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
"""CPU tests for the DeepSeek-V4.1 checkout-export key mapping.

The converter only depends on the standard library at import time, so this runs
without the Ascend/transformers stack.
"""

from __future__ import annotations

import json

import pytest

from verl_speco.tools.convert_checkpoint import (
    _aux_layer_ids_for_release,
    _map_key,
)


def test_v41_aux_layer_ids_are_verbatim():
    # DeepSeek-V4.1 reads dspark_target_layer_ids verbatim (aux == decoder).
    assert _aux_layer_ids_for_release([37, 38, 39], "v41") == [37, 38, 39]


def test_v4_aux_layer_ids_shift_by_one():
    # DeepSeek-V4 keeps the capture-after +1 convention; an unknown/auto
    # variant defaults to the V4 behaviour.
    assert _aux_layer_ids_for_release([40, 41, 42], "v4") == [41, 42, 43]
    assert _aux_layer_ids_for_release([40, 41, 42], "auto") == [41, 42, 43]


def test_v41_markov_keys_use_released_embed_head_names():
    # Serving (vLLM) expects ``markov_head.embed`` / ``markov_head.head`` for
    # DeepSeek-V4.1 and remaps them to markov_w1/markov_w2 at load time.
    assert _map_key("markov_head.markov_w1.weight", 3, "v41") == [
        "mtp.2.markov_head.embed.weight"
    ]
    assert _map_key("markov_head.markov_w2.weight", 3, "v41") == [
        "mtp.2.markov_head.head.weight"
    ]


def test_v4_markov_keys_unchanged():
    assert _map_key("markov_head.markov_w1.weight", 3, "v4") == [
        "mtp.2.markov_head.markov_w1.weight"
    ]


def test_v41_confidence_and_projection_keys():
    assert _map_key("confidence_head.proj.weight", 3, "v41") == [
        "mtp.2.confidence_head.proj.weight"
    ]
    assert _map_key("fc.weight", 3, "v41") == ["mtp.0.main_proj.weight"]
    assert _map_key("hidden_norm.weight", 3, "v41") == ["mtp.0.main_norm.weight"]
    assert _map_key("norm.weight", 3, "v41") == ["mtp.2.norm.weight"]


def test_v41_drops_hc_head_but_v4_keeps_it():
    # DeepSeek-V4.1 ships no learned hc_head, so nothing is emitted even if a
    # stale parameter is present.
    assert _map_key("hc_head.hc_fn", 3, "v41") is None
    assert _map_key("hc_head.hc_fn", 3, "v4") == ["mtp.2.hc_head_fn"]


def test_v41_layer_and_expert_keys():
    assert _map_key("layers.0.ffn.experts.w1", 3, "v41") == [
        "mtp.0.ffn.experts.{e}.w1.weight"
    ]
    assert _map_key("layers.1.ffn.router.weight", 3, "v41") == ["mtp.1.ffn.gate.weight"]
    assert _map_key("layers.0.attn_hc.fn", 3, "v41") == ["mtp.0.hc_attn_fn"]


def test_main_writes_variant_aware_aux_layer_ids(tmp_path, monkeypatch):
    """End-to-end: exported aux IDs follow the variant convention.

    v41 keeps ``dspark_target_layer_ids`` verbatim; v4 shifts by +1 — the same
    contract as the training-side runtime-config rewrite. torch/safetensors are
    imported lazily so the module itself stays stdlib-only.
    """

    import sys

    safetensors = pytest.importorskip("safetensors.torch")
    torch = pytest.importorskip("torch")

    from verl_speco.tools import convert_checkpoint

    for variant_dir, model_type, expected in (
        ("v41", "deepseek_v41", [37, 38, 39]),
        ("v4", "deepseek_v4", [38, 39, 40]),
    ):
        in_dir = tmp_path / variant_dir / "in"
        out_dir = tmp_path / variant_dir / "out"
        in_dir.mkdir(parents=True)
        safetensors.save_file(
            {
                "layers.0.ffn.router.weight": torch.zeros(4, 2),
                "norm.weight": torch.zeros(2),
            },
            str(in_dir / "model.safetensors"),
        )
        (in_dir / "config.json").write_text(
            json.dumps(
                {
                    "model_type": model_type,
                    "dspark_target_layer_ids": [37, 38, 39],
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            sys,
            "argv",
            ["convert_checkpoint", "--in", str(in_dir), "--out", str(out_dir)],
        )

        convert_checkpoint.main()

        exported = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        assert exported["eagle_aux_hidden_state_layer_ids"] == expected, variant_dir
        if variant_dir == "v41":
            # M3: the exported config must use the exact architecture name the
            # serving registry resolves. Pinned against the vLLM registry
            # (vllm/model_executor/models/registry.py):
            #   "DSparkV41DraftModel": (
            #       "vllm.models.deepseek_v41", "DSparkDeepseekV4ForCausalLM")
            # A rename here silently produces a checkpoint no engine can load.
            assert exported["architectures"] == ["DSparkV41DraftModel"]
            assert exported["model_type"] == "deepseek_v41"
            assert exported["num_nextn_predict_layers"] == 1


def test_map_key_accepts_variant_aliases():
    assert _map_key("markov_head.markov_w1.weight", 3, "deepseek_v41") == [
        "mtp.2.markov_head.embed.weight"
    ]
    assert _map_key("hc_head.hc_fn", 3, "v4.1") is None


def test_main_auto_detects_nested_v41_config(tmp_path, monkeypatch):
    import sys

    safetensors = pytest.importorskip("safetensors.torch")
    torch = pytest.importorskip("torch")

    from verl_speco.tools import convert_checkpoint

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    safetensors.save_file(
        {
            "layers.0.ffn.router.weight": torch.zeros(4, 2),
            "markov_head.markov_w1.weight": torch.zeros(8, 16),
            "hc_head.hc_fn": torch.zeros(2, 8),
        },
        str(in_dir / "model.safetensors"),
    )
    (in_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "model_type": "deepseek_v41_text",
                    "dspark_target_layer_ids": [37, 38, 39],
                    "dspark_n_routed_experts": 128,
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["convert_checkpoint", "--in", str(in_dir), "--out", str(out_dir)],
    )

    convert_checkpoint.main()

    converted = safetensors.load_file(str(out_dir / "model.safetensors"))
    assert "mtp.0.hc_head_fn" not in converted
    assert "mtp.0.markov_head.embed.weight" in converted
    assert "mtp.0.markov_head.markov_w1.weight" not in converted
    exported = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert exported["model_type"] == "deepseek_v41"
    assert exported["architectures"] == ["DSparkV41DraftModel"]
    assert exported["eagle_aux_hidden_state_layer_ids"] == [37, 38, 39]
    assert exported["num_nextn_predict_layers"] == 1
