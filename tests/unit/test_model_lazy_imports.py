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
"""Tests for PEP 562 lazy model/package imports."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _run_python(code: str) -> subprocess.CompletedProcess:
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    pythonpath = [str(repo_root)]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_weights_import_does_not_load_modeling_stack():
    proc = _run_python(
        "import sys\n"
        "import verl_speco.models.dsv4_dspark as pkg\n"
        "weights = pkg.weights\n"
        "assert weights.__name__ == 'verl_speco.models.dsv4_dspark.weights'\n"
        "assert 'verl_speco.models.dsv4_dspark.modeling_dsv4_dspark' not in sys.modules\n"
        "assert 'verl_speco.models.dsv4_dspark.configuration_dsv4_dspark' not in sys.modules\n"
        "assert 'verl_speco.models.dflash' not in sys.modules\n"
        "assert 'transformers' not in sys.modules\n"
        "assert weights.map_released_key('mtp.0.main_proj.weight') == 'fc.weight'\n"
        "assert pkg.weights is weights\n"
        "assert 'weights' in dir(pkg) and 'DSV4DSparkConfig' in dir(pkg)\n"
        "print('OK')\n"
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_models_getattr_caches_exports_and_submodules(monkeypatch):
    import verl_speco.models as models

    calls: list[str] = []
    sentinel_config = object()
    sentinel_submodule = object()

    def fake_import(name):
        calls.append(name)
        if name == "verl_speco.models.dflash":
            return SimpleNamespace(DFlashConfig=sentinel_config)
        if name == "verl_speco.models.auto":
            return sentinel_submodule
        raise AssertionError(f"unexpected import {name}")

    saved = {
        name: models.__dict__.pop(name)
        for name in ("DFlashConfig", "auto")
        if name in models.__dict__
    }
    monkeypatch.setattr(models, "importlib", SimpleNamespace(import_module=fake_import))
    try:
        assert getattr(models, "DFlashConfig") is sentinel_config
        assert getattr(models, "DFlashConfig") is sentinel_config
        assert getattr(models, "auto") is sentinel_submodule
        assert getattr(models, "auto") is sentinel_submodule
        assert calls == ["verl_speco.models.dflash", "verl_speco.models.auto"]

        with pytest.raises(AttributeError, match="no attribute 'not_an_export'"):
            getattr(models, "not_an_export")
    finally:
        for name in ("DFlashConfig", "auto"):
            models.__dict__.pop(name, None)
        models.__dict__.update(saved)


def test_models_lazy_exports_still_importable():
    for module_name in ("transformers", "verl.utils.device"):
        try:
            importlib.import_module(module_name)
        except (ImportError, OSError, RuntimeError) as exc:
            pytest.skip(f"optional stack {module_name!r} is unavailable: {exc}")
    from verl_speco.models import (
        AutoDraftModelConfig,
        AutoEagle3DraftModel,
        DFlashConfig,
        DFlashDraftModel,
        LlamaForCausalLMEagle3,
        TargetHead,
    )
    import verl_speco.models as models
    import verl_speco.models.dflash as dflash_module

    assert models.dflash is dflash_module
    assert set(models._EXPORTS) == set(models.__all__)
    assert {"dflash", "auto", "lilicorr"} <= set(dir(models))
    assert all(
        obj is not None
        for obj in (
            AutoDraftModelConfig,
            AutoEagle3DraftModel,
            DFlashConfig,
            DFlashDraftModel,
            LlamaForCausalLMEagle3,
            TargetHead,
        )
    )
