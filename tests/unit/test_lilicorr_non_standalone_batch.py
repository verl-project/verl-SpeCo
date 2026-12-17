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
"""Non-standalone batch wiring guards for LiLiCorr (P1-2)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from verl_speco.trainer.base_trainer import DrafterBaseTrainer

_BASE_TRAINER = (
    Path(__file__).resolve().parents[2] / "verl_speco" / "trainer" / "base_trainer.py"
)


def _model_type_sets() -> list[set[str]]:
    tree = ast.parse(_BASE_TRAINER.read_text(encoding="utf-8"))
    result: list[set[str]] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.In)
            and isinstance(node.comparators[0], ast.Set)
        ):
            continue
        left = node.left
        is_model_type = isinstance(left, ast.Attribute) and left.attr == "model_type"
        if not is_model_type and isinstance(left, ast.Call):
            is_model_type = (
                isinstance(left.func, ast.Name)
                and left.func.id == "getattr"
                and len(left.args) >= 2
                and isinstance(left.args[1], ast.Constant)
                and left.args[1].value == "model_type"
            )
        if not is_model_type:
            continue
        values = {
            element.value
            for element in node.comparators[0].elts
            if isinstance(element, ast.Constant) and isinstance(element.value, str)
        }
        result.append(values)
    return result


def test_block_drafter_backend_includes_lilicorr():
    trainer = SimpleNamespace(backend=SimpleNamespace(model_type="lilicorr"))
    assert DrafterBaseTrainer._is_block_drafter_backend(trainer) is True


def test_target_last_hidden_gates_include_lilicorr():
    gates = [
        values
        for values in _model_type_sets()
        if {"dflash", "dspark", "dsv4_dspark"} <= values
    ]
    assert len(gates) >= 6
    for values in gates:
        assert "lilicorr" in values, values


def test_standalone_training_metric_gate_includes_lilicorr():
    gates = [values for values in _model_type_sets() if "eagle3" in values]
    assert any("lilicorr" in values and "dflash2" in values for values in gates)
