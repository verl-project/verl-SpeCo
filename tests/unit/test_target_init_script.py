# SPDX-License-Identifier: Apache-2.0
"""Execute the shell launchers and inspect arguments at the Python boundary."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf


def bash_executable():
    if os.name == "nt":
        git = shutil.which("git")
        candidate = Path(git).parent.parent / "usr" / "bin" / "bash.exe" if git else None
        if candidate and candidate.is_file():
            return str(candidate)
        pytest.skip("Git Bash is required to test shell launchers on Windows")
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("bash is unavailable")
    return bash


@pytest.mark.parametrize(
    "script,settings,extra,expected",
    [
        (
            "run_qwen3-8b_drafter_dspark_separate_training.sh",
            {},
            [],
            (False, ["attention"], "top"),
        ),
        (
            "run_qwen3-8b_drafter_dspark_separate_training.sh",
            {},
            [
                "actor_rollout_ref.rollout.drafter.training.target_init.enabled=true",
                "actor_rollout_ref.rollout.drafter.training.target_init.modules=[qo,kv,layer_norm]",
                "actor_rollout_ref.rollout.drafter.training.target_init.layer_map=[20,24,28,32,35]",
            ],
            (True, ["qo", "kv", "layer_norm"], [20, 24, 28, 32, 35]),
        ),
        ("run_qwen3_target_init_ab.sh", {}, [], (False, ["attention"], "top")),
        (
            "run_qwen3_target_init_ab.sh",
            {"TARGET_INIT_VARIANT": "inherited"},
            [],
            (True, ["attention"], "top"),
        ),
        (
            "run_qwen3_target_init_ab.sh",
            {
                "TARGET_INIT_VARIANT": "inherited",
                "TARGET_INIT_ENABLED": "false",
                "TARGET_INIT_MODULES": "[kv]",
                "TARGET_INIT_LAYER_MAP": "[20,24,28,32,35]",
            },
            [],
            (False, ["kv"], [20, 24, 28, 32, 35]),
        ),
        (
            "run_qwen3-8b_drafter_dspark_separate_training.sh",
            {},
            [
                "actor_rollout_ref.rollout.drafter.training.target_init.enabled=true",
                "actor_rollout_ref.rollout.drafter.training.target_init.modules=[qo]",
            ],
            (True, ["qo"], "top"),
        ),
    ],
)
def test_script_forwards_target_init(tmp_path, script, settings, extra, expected):
    bash = bash_executable()
    recorder = tmp_path / "record-python.sh"
    recorder.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    recorder.chmod(0o755)
    env = os.environ.copy()
    for name in (
        "TARGET_INIT_VARIANT",
        "TARGET_INIT_ENABLED",
        "TARGET_INIT_MODULES",
        "TARGET_INIT_LAYER_MAP",
    ):
        env.pop(name, None)
    env.update(settings)
    env.update(
        {
            "DATA_SOURCE": "saved_hidden",
            "PYTHON_BIN": recorder.as_posix(),
            "PATH": str(Path(bash).parent) + os.pathsep + env["PATH"],
        }
    )
    root = Path(__file__).resolve().parents[2]
    subprocess.run(
        [bash, "-n", f"examples/{script}"], cwd=root, check=True, capture_output=True
    )
    result = subprocess.run(
        [bash, f"examples/{script}", *extra],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    prefix = "actor_rollout_ref.rollout.drafter.training.target_init."
    args = [
        line[len(prefix) :]
        for line in result.stdout.splitlines()
        if line.startswith(prefix)
    ]
    defaults = OmegaConf.load(root / "verl_speco/config/speco_base.yaml")
    config = OmegaConf.merge(
        defaults.actor_rollout_ref.rollout.drafter.training.target_init,
        OmegaConf.from_dotlist(args),
    )
    assert config.enabled is expected[0]
    assert list(config.modules) == expected[1]
    assert config.layer_map == expected[2]
