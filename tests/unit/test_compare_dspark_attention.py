# SPDX-License-Identifier: Apache-2.0
"""Exercise the JSONL -> Qwen3 -> cached features -> three drafter checkpoints CLI."""

import json
import sys

import torch
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from tools.compare_dspark_attention import KINDS, main


def test_separate_training_matches_joint_run(tmp_path, monkeypatch):
    """Frozen inputs/initialization must make group order irrelevant."""
    from safetensors.torch import load_file

    joint, separate = tmp_path / "joint", tmp_path / "separate"
    for out, phase in ((joint, "all"), (separate, "prepare")):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare",
                "--synthetic",
                "--out",
                str(out),
                "--phase",
                phase,
                "--steps",
                "2",
                "--eval-samples",
                "1",
                "--layers",
                "1",
                "--max-length",
                "24",
                "--seed",
                "29",
                "--lr",
                "0.0003",
            ],
        )
        main()
    for kind in reversed(KINDS):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "compare",
                "--out",
                str(separate),
                "--phase",
                "train",
                "--kind",
                kind,
            ],
        )
        main()
        a = load_file(joint / kind / "checkpoint/model.safetensors")
        b = load_file(separate / kind / "checkpoint/model.safetensors")
        assert a.keys() == b.keys()
        for name in a:
            torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)
    joint_rows = json.loads((joint / "comparison.json").read_text())
    separate_rows = json.loads((separate / "comparison.json").read_text())
    for a, b in zip(joint_rows, separate_rows, strict=True):
        for key in ("train_loss", "train_tokens", "accuracy", "position_accuracy"):
            assert a[key] == b[key]
        assert b["cache_estimate"]["measured"] is False
        assert b["cache_estimate"]["training_persistent_kv_cache"] is False
        memory = json.loads((separate / b["kind"] / "training_memory.json").read_text())
        assert len(memory["steps"]) == 2
        assert memory["peak_allocated_bytes"] is None
        assert memory["steps"][0]["after_forward"] is None
    with pytest.raises(FileExistsError, match="already trained"):
        main()


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5_text", "qwen3_5"])
def test_local_teacher(tmp_path, monkeypatch, family):
    target = tmp_path / "teacher"
    out = tmp_path / "result"
    torch.manual_seed(75)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
    )
    if family == "qwen3":
        teacher = Qwen3ForCausalLM(config)
    else:
        from transformers import (
            Qwen3_5Config,
            Qwen3_5TextConfig,
            Qwen3_5VisionConfig,
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
        )

        text = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            max_position_embeddings=128,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 3, 3],
            },
        )
        if family == "qwen3_5_text":
            teacher = Qwen3_5ForCausalLM(text)
        else:
            vision = Qwen3_5VisionConfig(
                depth=1,
                hidden_size=32,
                intermediate_size=64,
                num_heads=4,
                out_hidden_size=64,
                num_position_embeddings=16,
            )
            teacher = Qwen3_5ForConditionalGeneration(
                Qwen3_5Config(text_config=text, vision_config=vision)
            )
    teacher.save_pretrained(target)
    tokens = Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    tokens.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokens, unk_token="0").save_pretrained(
        target
    )
    args = [
        "compare",
        "--out",
        str(out),
        "--target",
        str(target),
        "--steps",
        "2",
        "--eval-samples",
        "2",
        "--layers",
        "1",
    ]
    for i, split in enumerate(("train", "eval")):
        path = tmp_path / (split + ".jsonl")
        path.write_text(
            "\n".join(
                json.dumps(
                    {"text": " ".join(map(str, range(4 + 2 * i + j, 30 + 2 * i + j)))}
                )
                for j in range(2)
            ),
            encoding="utf8",
        )
        args.extend(["--" + split, str(path)])
    monkeypatch.setattr(sys, "argv", args)
    main()
    rows = json.loads((out / "comparison.json").read_text())
    assert [r["kind"] for r in rows] == list(KINDS)
    for r in rows:
        assert r["train_tokens"] == r["eval_tokens"] == 64
        assert r["blocks"] == 8
        assert len(r["train_loss"]) == 2 and all(
            torch.isfinite(torch.tensor(r["train_loss"]))
        )
        assert len(r["position_accuracy"]) == 8
        assert (out / r["kind"] / "checkpoint" / "model.safetensors").exists()
    assert len(set(rows[2]["logical_cache_bytes"].values())) == 1
    assert all(len(set(row["logical_cache_bytes"].values())) == 3 for row in rows[:2])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["teacher_model_type"] == family
    features = torch.load(out / "train-000000.pt", weights_only=True)
    backbone = teacher.model.language_model if family == "qwen3_5" else teacher.model
    with torch.no_grad():
        reference = backbone(
            features["input_ids"], use_cache=False, output_hidden_states=True
        )
    for actual, index in zip(
        features["hidden_states_list"], manifest["target_layers"], strict=True
    ):
        torch.testing.assert_close(
            actual, reference.hidden_states[index + 1], rtol=0, atol=0
        )
    torch.testing.assert_close(
        features["target_last_hidden_states"],
        reference.last_hidden_state,
        rtol=0,
        atol=0,
    )
    if family != "qwen3":
        assert set(manifest["teacher_layer_types"]) == {
            "linear_attention",
            "full_attention",
        }
        gqa = json.loads((out / "gqa/initial/config.json").read_text())
        assert gqa["head_dim"] == 32 and gqa["hidden_size"] == 64
