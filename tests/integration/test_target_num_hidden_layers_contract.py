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
"""Contract and cross-component parity tests for target ``num_hidden_layers`` resolution."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from verl_speco.standalone_tq_training_launcher import (
    _target_final_layer_id,
    _vllm_capture_layer_ids,
    build_pipeline_commands,
    resolve_pipeline_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_config(model_dir: Path, payload: Any) -> str:
    model_dir.mkdir(parents=True, exist_ok=True)
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (model_dir / "config.json").write_text(text, encoding="utf-8")
    return str(model_dir)


def test_target_config_module_stays_torch_and_transformers_free() -> None:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    )
    script = (
        "import sys; "
        "import verl_speco.producer.target_config as tc; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert callable(tc.resolve_local_num_hidden_layers); "
        "assert callable(tc.resolve_num_hidden_layers_from_config)"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("config_obj", "expected"),
    [
        ({"num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": 48}}, 48),
        ({"num_hidden_layers": 9, "text_config": {"num_hidden_layers": 40}}, 40),
        ({"num_hidden_layers": 9, "llm_config": {"num_hidden_layers": 32}}, 32),
        ({"num_hidden_layers": 9, "language_config": {"num_hidden_layers": 28}}, 28),
        (
            {
                "num_hidden_layers": 9,
                "language_config": {"num_hidden_layers": 28},
                "llm_config": {"num_hidden_layers": 32},
                "text_config": {"num_hidden_layers": 40},
            },
            40,
        ),
        (
            {
                "num_hidden_layers": 9,
                "language_config": {"num_hidden_layers": 28},
                "llm_config": {"num_hidden_layers": 32},
            },
            32,
        ),
        ({"text_config": {}, "num_hidden_layers": 36}, 36),
        ({"text_config": None, "num_hidden_layers": 36}, 36),
        ({"text_config": "not-a-dict", "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": True}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": 0}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": -4}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": 40.5}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": "bad"}, "num_hidden_layers": 36}, 36),
        ({"num_hidden_layers": " 40 "}, 40),
        (SimpleNamespace(num_hidden_layers=36), 36),
        (
            SimpleNamespace(
                num_hidden_layers=9,
                text_config=SimpleNamespace(num_hidden_layers=40),
            ),
            40,
        ),
        (
            SimpleNamespace(
                num_hidden_layers=9,
                text_config={"num_hidden_layers": 40},
            ),
            40,
        ),
        (
            SimpleNamespace(
                num_hidden_layers=9,
                llm_config=SimpleNamespace(num_hidden_layers=32),
            ),
            32,
        ),
        (
            SimpleNamespace(
                num_hidden_layers=9,
                language_config=SimpleNamespace(num_hidden_layers=28),
            ),
            28,
        ),
        (SimpleNamespace(text_config=None, num_hidden_layers=36), 36),
        ({"num_hidden_layers": True}, None),
        ({"num_hidden_layers": False}, None),
        ({"num_hidden_layers": 0}, None),
        ({"num_hidden_layers": -8}, None),
        ({"num_hidden_layers": 40.5}, None),
        ({"num_hidden_layers": 40.0}, None),
        ({"num_hidden_layers": "bad"}, None),
        ({"num_hidden_layers": ""}, None),
        ({"num_hidden_layers": "-5"}, None),
        ({"num_hidden_layers": None}, None),
        ({}, None),
        (None, None),
        ([40], None),
        (40, None),
        ("40", None),
    ],
)
def test_resolve_num_hidden_layers_from_config_canonical_precedence_and_types(
    config_obj: Any, expected: int | None
) -> None:
    from verl_speco.producer.target_config import resolve_num_hidden_layers_from_config

    assert resolve_num_hidden_layers_from_config(config_obj) == expected


def test_resolve_local_num_hidden_layers_handles_paths_and_malformed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from verl_speco.producer.target_config import resolve_local_num_hidden_layers

    valid_dir = tmp_path / "valid"
    _write_config(
        valid_dir, {"num_hidden_layers": 9, "text_config": {"num_hidden_layers": 40}}
    )
    assert resolve_local_num_hidden_layers(valid_dir) == 40
    assert resolve_local_num_hidden_layers(str(valid_dir)) == 40

    # Empty / whitespace paths must never accidentally read ./config.json from CWD.
    monkeypatch.chdir(valid_dir)
    assert resolve_local_num_hidden_layers("") is None
    assert resolve_local_num_hidden_layers("   ") is None
    assert resolve_local_num_hidden_layers(None) is None

    # Non-local Hugging Face repo ID or missing directory.
    assert resolve_local_num_hidden_layers("Qwen/Qwen3-8B") is None
    assert resolve_local_num_hidden_layers(tmp_path / "missing") is None

    # Malformed JSON, invalid UTF-8, and non-object JSON return None.
    bad_json = tmp_path / "bad_json"
    _write_config(bad_json, "{not-json")
    assert resolve_local_num_hidden_layers(bad_json) is None

    bad_utf8 = tmp_path / "bad_utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "config.json").write_bytes(b"\xff\xfe\x00")
    assert resolve_local_num_hidden_layers(bad_utf8) is None

    list_json = tmp_path / "list_json"
    _write_config(list_json, [40])
    assert resolve_local_num_hidden_layers(list_json) is None


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": 48}}, 48),
        (
            {
                "model_type": "deepseek_v41",
                "num_hidden_layers": 9,
                "text_config": {"num_hidden_layers": 40},
            },
            40,
        ),
        ({"num_hidden_layers": 9, "llm_config": {"num_hidden_layers": 32}}, 32),
        ({"num_hidden_layers": 9, "language_config": {"num_hidden_layers": 28}}, 28),
        ({"text_config": {}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": True}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": 0}, "num_hidden_layers": 36}, 36),
        ({"text_config": {"num_hidden_layers": "bad"}, "num_hidden_layers": 36}, 36),
        ({"text_config": "invalid", "num_hidden_layers": 36}, 36),
    ],
)
def test_producer_and_launcher_resolve_identical_depth_across_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
    expected: int,
) -> None:
    pytest.importorskip("torch")
    from verl_speco.standalone_tq_producer import _load_target_depth

    def _fail_autoconfig(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("local config.json must bypass AutoConfig.from_pretrained")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=_fail_autoconfig)),
    )

    model_path = _write_config(tmp_path / "target", payload)
    producer_depth = _load_target_depth(model_path, trust_remote_code=False)
    launcher_depth = _target_final_layer_id(model_path, (1, 9, 17))
    assert producer_depth == expected
    assert launcher_depth == expected


@pytest.mark.parametrize(
    "config_content",
    [
        None,
        "{broken-json",
        "[40]",
        "{}",
        json.dumps({"num_hidden_layers": 0}),
        json.dumps({"num_hidden_layers": -3}),
        json.dumps({"num_hidden_layers": True}),
        json.dumps(
            {"text_config": {"num_hidden_layers": "bad"}, "num_hidden_layers": 0}
        ),
    ],
)
def test_producer_and_launcher_fallback_consistently_on_unusable_local_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_content: str | None,
) -> None:
    pytest.importorskip("torch")
    from verl_speco.standalone_tq_producer import _load_target_depth

    model_dir = tmp_path / "target"
    model_dir.mkdir()
    if config_content is not None:
        (model_dir / "config.json").write_text(config_content, encoding="utf-8")

    seen_calls: list[tuple[str, bool]] = []

    def _fake_from_pretrained(path: str, trust_remote_code: bool = False) -> Any:
        seen_calls.append((path, trust_remote_code))
        return SimpleNamespace(
            num_hidden_layers=9,
            text_config=SimpleNamespace(num_hidden_layers=40),
        )

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=_fake_from_pretrained)
        ),
    )

    assert _target_final_layer_id(str(model_dir), (1, 9, 17, 25, 33)) == 36
    assert _load_target_depth(str(model_dir), trust_remote_code=True) == 40
    assert seen_calls == [(str(model_dir), True)]


@pytest.mark.parametrize(
    "bad_config",
    [
        SimpleNamespace(),
        SimpleNamespace(num_hidden_layers=0),
        SimpleNamespace(num_hidden_layers=-5),
        SimpleNamespace(num_hidden_layers=True),
        SimpleNamespace(num_hidden_layers=40.5),
        SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=False)),
    ],
)
def test_producer_autoconfig_fallback_rejects_missing_non_positive_or_bool_depth(
    monkeypatch: pytest.MonkeyPatch, bad_config: Any
) -> None:
    pytest.importorskip("torch")
    from verl_speco.standalone_tq_producer import _load_target_depth

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw: bad_config)
        ),
    )

    with pytest.raises(ValueError, match="num_hidden_layers"):
        _load_target_depth("org/non-local-model", trust_remote_code=False)


def test_launcher_non_local_fallback_and_divergent_capture_ids(
    tmp_path: Path,
) -> None:
    assert _target_final_layer_id("Qwen/Qwen3-8B", (1, 9, 17, 25, 33)) == 36

    model_dir = tmp_path / "target"
    _write_config(
        model_dir,
        {
            "model_type": "deepseek_v41",
            "num_hidden_layers": 9,
            "text_config": {"num_hidden_layers": 40},
        },
    )
    final_layer_id = _target_final_layer_id(str(model_dir), (37, 38, 39))
    assert final_layer_id == 40
    assert _vllm_capture_layer_ids((37, 38, 39), final_layer_id) == [37, 38, 39, 40]


def test_launcher_build_pipeline_commands_vllm_capture_plan_for_divergent_config(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    model_dir = tmp_path / "target"
    _write_config(
        model_dir,
        {
            "model_type": "deepseek_v41",
            "num_hidden_layers": 9,
            "text_config": {"num_hidden_layers": 40},
        },
    )
    args = [
        "data.train_files=/data/train.jsonl",
        f"actor_rollout_ref.model.path={model_dir}",
        "actor_rollout_ref.rollout.drafter.model_path=/models/drafter",
        "actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK",
        "actor_rollout_ref.rollout.drafter.training.max_steps=10",
        "speco.standalone_tq_producer.vllm_aux_hidden_state_layer_ids=[37,38,39]",
    ]
    config = resolve_pipeline_config(args, environ={})
    commands = build_pipeline_commands(
        config,
        args,
        ray_address="127.0.0.1:6379",
        python_executable="python",
        env={},
    )
    assert commands.vllm is not None
    spec_index = commands.vllm.index("--speculative-config") + 1
    speculative_config = json.loads(commands.vllm[spec_index])
    assert speculative_config["draft_model_config"]["hf_config"][
        "eagle_aux_hidden_state_layer_ids"
    ] == [37, 38, 39, 40]


def test_launcher_saved_hidden_depth_validation_uses_canonical_precedence(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from verl_speco.checkpoint_tensor import checkpoint_fingerprint
    from verl_speco.producer.hidden_states_store import (
        RawHiddenDatasetWriter,
        RawHiddenSample,
    )
    from verl_speco.standalone_tq_training_launcher import (
        _saved_hidden_tokenizer_fingerprint,
    )

    target = tmp_path / "target"
    _write_config(
        target,
        {
            "model_type": "deepseek_v41",
            "num_hidden_layers": 9,
            "text_config": {"num_hidden_layers": 40},
        },
    )
    (target / "model.safetensors").write_bytes(b"checkpoint-a")

    def _build_with_saved_depth(saved_depth: int, subdir: str) -> Any:
        root = tmp_path / subdir
        writer = RawHiddenDatasetWriter(root)
        writer.write_many(
            [
                RawHiddenSample(
                    {
                        "token_ids": torch.tensor([1, 2]),
                        "hidden_states": torch.zeros((2, 4, 4), dtype=torch.float32),
                    },
                    "s-0",
                    0,
                    {
                        "input_ids": [1, 2],
                        "loss_mask": [0.0, 1.0],
                        "position_ids": [0, 1],
                        "feature_positions": [0, 1],
                        "draft_position_ids": [0, 1],
                        "vllm_prompt_token_ids": [1, 2],
                        "source_metadata": {"sample_id": "s-0"},
                    },
                    {
                        "contract_type": "raw_capture",
                        "target_model_id": str(target),
                        "target_model_revision": checkpoint_fingerprint(target),
                        "tokenizer_fingerprint": _saved_hidden_tokenizer_fingerprint(
                            str(target)
                        ),
                        "vllm_aux_hidden_state_layer_ids": [37, 38, 39],
                        "target_num_hidden_layers": saved_depth,
                        "include_final_hidden": True,
                        "raw_hidden_dtype": "torch.float32",
                        "source": "standalone_data_generate",
                    },
                )
            ]
        )
        writer.close()
        args = [
            f"data.train_files={root}",
            "speco.draft_training.data_source=saved_hidden",
            f"actor_rollout_ref.model.path={target}",
            f"actor_rollout_ref.rollout.drafter.model_path={tmp_path / 'drafter'}",
            "actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK",
            "actor_rollout_ref.rollout.drafter.training.max_steps=2",
        ]
        cfg = resolve_pipeline_config(args, environ={})
        return build_pipeline_commands(
            cfg, args, ray_address="127.0.0.1:6379", python_executable="python", env={}
        )

    # Canonical depth (40 from text_config) passes validation; stale top-level (9) fails.
    _build_with_saved_depth(40, "hidden_ok")
    with pytest.raises(ValueError, match="depth mismatch"):
        _build_with_saved_depth(9, "hidden_mismatch")


def test_standalone_data_generate_uses_canonical_local_depth_without_autoconfig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    pytest.importorskip("httpx")
    from omegaconf import OmegaConf
    from safetensors.torch import save_file

    if importlib.util.find_spec("hydra") is None:
        monkeypatch.setitem(
            sys.modules,
            "hydra",
            SimpleNamespace(main=lambda *a, **kw: (lambda fn: fn)),
        )

    from verl_speco import standalone_data_generate as generation
    from verl_speco.producer import vllm_feature_client as client_module
    from verl_speco.producer.hidden_states_store import load_raw_hidden_manifest

    cfg = OmegaConf.to_container(
        OmegaConf.load(REPO_ROOT / "verl_speco/config/standalone_data_generation.yaml")
    )["standalone_data_generation"]
    input_path = tmp_path / "input.jsonl"
    input_path.write_text(
        json.dumps({"sample_id": "row-0", "prompt": "q", "response": "a"}) + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "target"
    _write_config(
        target,
        {
            "model_type": "deepseek_v41",
            "num_hidden_layers": 9,
            "text_config": {"num_hidden_layers": 40},
        },
    )
    (target / "model.safetensors").write_bytes(b"checkpoint-a")

    cfg.update(
        task="hidden",
        input_path=str(input_path),
        output_path=str(tmp_path / "hidden"),
        max_samples=1,
    )
    cfg["vllm"].update(
        model="test",
        endpoints=["http://first/v1"],
        concurrency=1,
        per_endpoint_concurrency=1,
        endpoint_cooldown=0,
    )
    cfg["hidden"].update(
        target_model_path=str(target),
        vllm_aux_hidden_state_layer_ids=[37, 38, 39],
    )

    class _Tokenizer:
        def __call__(self, text: str, **kwargs: Any) -> dict[str, list[int]]:
            return {"input_ids": [ord(ch) for ch in text]}

    def _fail_autoconfig(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("deepseek_v41")

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *a, **kw: _Tokenizer()
            ),
            AutoConfig=SimpleNamespace(from_pretrained=_fail_autoconfig),
        ),
    )

    class _Pool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def start(self) -> None:
            pass

        async def close(self) -> None:
            pass

        async def prefill_reference(self, request: Any) -> Any:
            source = tmp_path / "connector.safetensors"
            save_file(
                {
                    "token_ids": torch.tensor(request.prompt_token_ids),
                    "hidden_states": torch.zeros(
                        (len(request.prompt_token_ids), 4, 4), dtype=torch.float32
                    ),
                },
                str(source),
            )
            return client_module.VllmResponse(
                hidden_states_path=str(source), endpoint_url="fake"
            )

    monkeypatch.setattr(client_module, "VllmFeatureClientPool", _Pool)
    monkeypatch.setattr(client_module, "delete_temporary_result", lambda raw: None)

    result = asyncio.run(generation.generate(cfg))
    assert result["written"] == 1
    manifest = load_raw_hidden_manifest(cfg["output_path"])
    assert manifest[0]["feature_contract"]["target_num_hidden_layers"] == 40
