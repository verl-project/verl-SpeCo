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
"""Contract tests for canonical target ``num_hidden_layers`` resolution (#169).

The TQ Producer, the TQ training launcher, and standalone hidden-feature capture
must agree on a target model's transformer depth. These tests pin the shared
rule in ``verl_speco.producer.target_config`` and check the components agree for
the divergent config that motivated the RFC.

Everything here is torch-free and transformers-free: the resolver must stay
importable from the torch-free CPU contract job.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from verl_speco.producer.target_config import (
    resolve_local_num_hidden_layers,
    resolve_num_hidden_layers_from_config,
    resolve_strict_local_num_hidden_layers,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Shared resolver: canonical precedence
# ---------------------------------------------------------------------------


def _write_config(directory: Path, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def test_both_fields_differ_prefers_text_config(tmp_path: Path) -> None:
    """The RFC's motivating case: top-level 9 vs. text_config 40 resolves to 40."""
    model_dir = _write_config(
        tmp_path,
        {"num_hidden_layers": 9, "text_config": {"num_hidden_layers": 40}},
    )

    assert resolve_local_num_hidden_layers(model_dir) == 40
    assert (
        resolve_num_hidden_layers_from_config(
            {"num_hidden_layers": 9, "text_config": {"num_hidden_layers": 40}}
        )
        == 40
    )


def test_text_config_without_depth_falls_back_to_top_level(tmp_path: Path) -> None:
    model_dir = _write_config(
        tmp_path,
        {"text_config": {"hidden_size": 16}, "num_hidden_layers": 12},
    )

    assert resolve_local_num_hidden_layers(model_dir) == 12


def test_top_level_only_and_text_config_only_keep_current_results(
    tmp_path: Path,
) -> None:
    top_level = _write_config(tmp_path / "top", {"num_hidden_layers": 36})
    nested = _write_config(
        tmp_path / "nested", {"text_config": {"num_hidden_layers": 36}}
    )

    assert resolve_local_num_hidden_layers(top_level) == 36
    assert resolve_local_num_hidden_layers(nested) == 36


def test_equal_fields_keep_current_result(tmp_path: Path) -> None:
    model_dir = _write_config(
        tmp_path,
        {"num_hidden_layers": 28, "text_config": {"num_hidden_layers": 28}},
    )

    assert resolve_local_num_hidden_layers(model_dir) == 28


@pytest.mark.parametrize("key", ["llm_config", "language_config"])
def test_other_wrapper_keys_are_out_of_scope(tmp_path: Path, key: str) -> None:
    """RFC #169 §5.1/§14: only text_config and the top level are consulted.

    Other wrapper spellings must not silently change the resolved depth; the
    top-level value wins and the wrapper key is ignored.
    """
    model_dir = _write_config(
        tmp_path,
        {"num_hidden_layers": 9, key: {"num_hidden_layers": 40}},
    )

    assert resolve_local_num_hidden_layers(model_dir) == 9


@pytest.mark.parametrize(
    "candidate",
    [None, True, False, 0, -1, 0.0, -3.5, 40.5, "", "  ", "not-a-number", [], {}],
)
def test_non_positive_or_unparseable_candidates_are_skipped(
    candidate, tmp_path: Path
) -> None:
    model_dir = _write_config(
        tmp_path,
        {"text_config": {"num_hidden_layers": candidate}, "num_hidden_layers": 12},
    )

    assert resolve_local_num_hidden_layers(model_dir) == 12


@pytest.mark.parametrize("candidate", ["40", " 40 "])
def test_plain_decimal_strings_are_accepted(candidate: str, tmp_path: Path) -> None:
    model_dir = _write_config(tmp_path, {"num_hidden_layers": candidate})

    assert resolve_local_num_hidden_layers(model_dir) == 40


@pytest.mark.parametrize("candidate", [36.0, 40.0])
def test_integral_floats_are_accepted(candidate: float, tmp_path: Path) -> None:
    model_dir = _write_config(tmp_path, {"num_hidden_layers": candidate})

    assert resolve_local_num_hidden_layers(model_dir) == int(candidate)


@pytest.mark.parametrize(
    "payload",
    [
        {"text_config": {"num_hidden_layers": 0}, "num_hidden_layers": -4},
        {"text_config": "deepseek_v41", "num_hidden_layers": {"layers": 9}},
        {"text_config": None},
        {},
    ],
)
def test_no_usable_candidate_returns_none(payload: dict, tmp_path: Path) -> None:
    model_dir = _write_config(tmp_path, payload)

    assert resolve_local_num_hidden_layers(model_dir) is None


def test_boolean_is_not_treated_as_an_int() -> None:
    assert resolve_num_hidden_layers_from_config({"num_hidden_layers": True}) is None


def test_config_object_attributes_are_read(tmp_path: Path) -> None:
    """``AutoConfig`` objects must work through the same resolver."""

    class _TextConfig:
        num_hidden_layers = 40

    class _Config:
        num_hidden_layers = 9
        text_config = _TextConfig()

    assert resolve_num_hidden_layers_from_config(_Config()) == 40


def test_config_object_top_level_attribute_fallback() -> None:
    class _Config:
        num_hidden_layers = 32

    assert resolve_num_hidden_layers_from_config(_Config()) == 32


# ---------------------------------------------------------------------------
# Shared resolver: local file handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["{not-json", "[]", '"40"', "null", "42"],
)
def test_malformed_local_config_returns_none(text: str, tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(text, encoding="utf-8")

    assert resolve_local_num_hidden_layers(tmp_path) is None


def test_missing_local_config_returns_none(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    assert resolve_local_num_hidden_layers(empty) is None
    assert resolve_local_num_hidden_layers(tmp_path / "does-not-exist") is None


def test_strict_resolver_handles_local_and_non_local_paths(tmp_path: Path) -> None:
    model_dir = _write_config(tmp_path / "valid", {"num_hidden_layers": 36})
    assert resolve_strict_local_num_hidden_layers(model_dir) == 36
    assert resolve_strict_local_num_hidden_layers("Qwen/Qwen3-4B") is None

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="has no config.json"):
        resolve_strict_local_num_hidden_layers(empty)
    with pytest.raises(ValueError, match="does not exist"):
        resolve_strict_local_num_hidden_layers(tmp_path / "missing-absolute")


@pytest.mark.parametrize("model_path", [None, "", "   "])
def test_empty_model_path_returns_none(model_path) -> None:
    assert resolve_local_num_hidden_layers(model_path) is None


def test_non_local_model_id_returns_none() -> None:
    """Hub ids must not be treated as local directories."""
    assert resolve_local_num_hidden_layers("Qwen/Qwen3-4B") is None


def test_unreadable_config_returns_none(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"num_hidden_layers": 36}), encoding="utf-8")

    def _boom(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_text", _boom)

    assert resolve_local_num_hidden_layers(tmp_path) is None


# ---------------------------------------------------------------------------
# Import hygiene: the resolver must stay torch-free / transformers-free
# ---------------------------------------------------------------------------


def test_resolver_imports_without_torch_or_transformers() -> None:
    """Import the resolver in a subprocess where torch/transformers are absent."""
    script = "\n".join(
        [
            "import sys",
            "sys.modules['torch'] = None",
            "sys.modules['transformers'] = None",
            "from verl_speco.producer.target_config import (",
            "    resolve_local_num_hidden_layers,",
            "    resolve_num_hidden_layers_from_config,",
            ")",
            "assert resolve_num_hidden_layers_from_config(",
            "    {'text_config': {'num_hidden_layers': 40}, 'num_hidden_layers': 9}",
            ") == 40",
            "assert 'torch' not in [m for m in sys.modules if m == 'torch' and sys.modules[m]]",
            "print('ok')",
        ]
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


# ---------------------------------------------------------------------------
# Cross-component parity: Producer and launcher must agree
# ---------------------------------------------------------------------------


def _import_producer_loader():
    """Import the Producer's depth loader, skipping when torch is unavailable."""
    pytest.importorskip("torch")
    from verl_speco.standalone_tq_producer import _load_target_depth

    return _load_target_depth


def _import_launcher_layer_resolver():
    """Import the launcher's final-layer resolver, skipping when torch is absent."""
    pytest.importorskip("torch")
    from verl_speco.standalone_tq_training_launcher import _target_final_layer_id

    return _target_final_layer_id


DIVERGENT_CONFIGS = [
    {"num_hidden_layers": 9, "text_config": {"num_hidden_layers": 40}},
    {"text_config": {"hidden_size": 16}, "num_hidden_layers": 12},
    {"num_hidden_layers": 36},
    {"text_config": {"num_hidden_layers": 36}},
    {"text_config": {"num_hidden_layers": 36.0}},
]


@pytest.mark.parametrize("payload", DIVERGENT_CONFIGS)
def test_producer_and_launcher_agree_on_local_depth(
    payload: dict, tmp_path: Path
) -> None:
    load_target_depth = _import_producer_loader()
    target_final_layer_id = _import_launcher_layer_resolver()

    model_dir = _write_config(tmp_path, payload)

    producer_depth = load_target_depth(str(model_dir), False)
    launcher_depth = target_final_layer_id(str(model_dir), (2, 10, 20))

    assert producer_depth == launcher_depth
    assert producer_depth == resolve_local_num_hidden_layers(model_dir)


def test_divergent_config_resolves_to_the_language_backbone_depth(
    tmp_path: Path,
) -> None:
    load_target_depth = _import_producer_loader()
    target_final_layer_id = _import_launcher_layer_resolver()

    model_dir = _write_config(
        tmp_path,
        {"num_hidden_layers": 9, "text_config": {"num_hidden_layers": 40}},
    )

    # Both components must follow text_config, as the Producer historically did.
    assert load_target_depth(str(model_dir), False) == 40
    assert target_final_layer_id(str(model_dir), (2, 10, 20)) == 40


def test_launcher_non_local_fallback_is_unchanged() -> None:
    target_final_layer_id = _import_launcher_layer_resolver()

    assert target_final_layer_id("Qwen/Qwen3-4B", (1, 9, 17, 25, 33)) == 36


def test_launcher_malformed_local_config_fails_closed(tmp_path: Path) -> None:
    """A broken local config is an error, not a silent ``+3`` guess.

    The ``max(target_layer_ids) + 3`` heuristic has no fixed relationship to the
    true depth, so falling back here could request a middle layer while the
    Producer resolves the real depth through ``AutoConfig`` (RFC #169 §5.4,
    §10). The failing local directory is reported before capture begins.
    """
    target_final_layer_id = _import_launcher_layer_resolver()

    config_path = tmp_path / "config.json"
    config_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(
        ValueError, match="no usable positive num_hidden_layers"
    ) as excinfo:
        target_final_layer_id(str(tmp_path), (1, 9, 17, 25, 33))
    assert str(config_path) in str(excinfo.value)


def test_launcher_depthless_local_config_fails_closed(tmp_path: Path) -> None:
    """A local config without a usable depth is rejected, not guessed."""
    target_final_layer_id = _import_launcher_layer_resolver()

    _write_config(tmp_path, {"text_config": {"num_hidden_layers": 0}})

    with pytest.raises(ValueError, match="no usable positive num_hidden_layers"):
        target_final_layer_id(str(tmp_path), (1, 9, 17, 25, 33))


def test_parallel_local_config_on_the_other_path_fails_closed(
    tmp_path: Path,
) -> None:
    """Non-object and non-positive payloads on the local path also fail closed."""
    target_final_layer_id = _import_launcher_layer_resolver()

    non_object = tmp_path / "non-object"
    non_object.mkdir()
    (non_object / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable positive num_hidden_layers"):
        target_final_layer_id(str(non_object), (1, 9, 17, 25, 33))


def test_launcher_non_local_id_uses_documented_fallback(tmp_path: Path, caplog) -> None:
    """Hub ids have no local config, so the documented fallback still applies."""
    target_final_layer_id = _import_launcher_layer_resolver()

    with caplog.at_level("WARNING"):
        assert target_final_layer_id("Qwen/Qwen3-4B", (1, 9, 17, 25, 33)) == 36

    assert not any(
        "no usable positive num_hidden_layers" in record.message
        for record in caplog.records
    )


def test_broken_local_config_fails_closed_in_both_components(
    tmp_path: Path,
) -> None:
    """A broken local config must not diverge between Producer and launcher.

    Both components must reject an existing local config without a usable
    depth instead of letting one fall back to ``AutoConfig`` and the other to
    ``max(target_layer_ids) + 3``.
    """
    load_target_depth = _import_producer_loader()
    target_final_layer_id = _import_launcher_layer_resolver()

    _write_config(tmp_path, {"text_config": {"num_hidden_layers": 0}})

    resolved = resolve_local_num_hidden_layers(tmp_path)
    assert resolved is None  # the shared resolver is lenient

    with pytest.raises(ValueError, match="no usable positive num_hidden_layers"):
        target_final_layer_id(str(tmp_path), (1, 9, 17, 25, 33))
    with pytest.raises(ValueError, match="no usable positive num_hidden_layers"):
        load_target_depth(str(tmp_path), False)


def test_local_directory_without_config_fails_closed(tmp_path: Path) -> None:
    load_target_depth = _import_producer_loader()
    target_final_layer_id = _import_launcher_layer_resolver()
    empty = tmp_path / "empty-model"
    empty.mkdir()

    with pytest.raises(ValueError, match="has no config.json"):
        target_final_layer_id(str(empty), (1, 9, 17, 25, 33))
    with pytest.raises(ValueError, match="has no config.json"):
        load_target_depth(str(empty), False)
