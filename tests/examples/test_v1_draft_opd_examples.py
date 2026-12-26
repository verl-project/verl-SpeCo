# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
import argparse
import base64
import importlib.util
import os
import re
import shlex
import shutil
import sys
from pathlib import Path
import subprocess

from hydra import compose, initialize_config_dir
import pytest
from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin
from tests.examples.test_example_scripts import _require_working_bash

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "verl_speco/config"
spec = importlib.util.spec_from_file_location(
    "compare_v1", ROOT / "tools/compare_v1_cotrain_draft_opd.py"
)
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


@pytest.fixture(scope="module", autouse=True)
def source_config_tree(tmp_path_factory):
    """Compose source YAML without importing the optional upstream runtime."""
    global CONFIG_DIR
    candidates = [Path(os.environ["VERL_SPECO_UPSTREAM_ROOT"])] if os.environ.get("VERL_SPECO_UPSTREAM_ROOT") else []
    candidates.extend(Path(entry) for entry in sys.path if entry)
    upstream = next((base / "verl/trainer/config" for base in candidates
                     if (base / "verl/trainer/config/ppo_trainer.yaml").is_file()), None)
    if upstream is None:
        pytest.skip("configuration contracts require an upstream verl source checkout")
    original = CONFIG_DIR
    CONFIG_DIR = tmp_path_factory.mktemp("v1-config")
    shutil.copytree(upstream, CONFIG_DIR, dirs_exist_ok=True)
    shutil.copytree(original, CONFIG_DIR, dirs_exist_ok=True)
    for path in CONFIG_DIR.rglob("*.yaml"):
        text = path.read_text(encoding="utf-8").replace(
            "pkg://verl.trainer.config", CONFIG_DIR.as_uri()
        )
        path.write_text(text, encoding="utf-8")
    try:
        yield
    finally:
        CONFIG_DIR = original


def capture(script, extra=()):
    bash = _require_working_bash()
    path = script.as_posix()
    result = subprocess.run(
        [
            bash,
            "-c",
            'python3() { printf "%s\\0" "$@"; }; '
            'mapfile -d "" -t extra < <(printf "%s" "$SPECO_TEST_ARGS" | base64 -d); '
            'source "$SPECO_TEST_SCRIPT" "${extra[@]}"',
        ],
        capture_output=True,
        check=True,
        env={
            **os.environ,
            "SPECO_TEST_SCRIPT": path,
            "SPECO_TEST_ARGS": base64.b64encode(
                b"".join(arg.encode() + b"\0" for arg in extra)
            ).decode(),
            "MODEL_PATH": "/models/target",
            "DRAFTER_PATH": "/models/draft",
        },
    )
    args = result.stdout.decode().rstrip("\0").split("\0")
    assert args[:2] == ["-m", "verl_speco.main"]
    assert "--config-name=speco_v1_trainer" in args
    with initialize_config_dir(
        version_base=None, config_dir=str(CONFIG_DIR)
    ):
        cfg = compose(
            config_name="speco_v1_trainer",
            overrides=[arg for arg in args[2:] if not arg.startswith("--")],
        )
    SpecoV1Mixin._speco_validate_v1_training_config(cfg)
    return cfg


@pytest.mark.parametrize("backend", ["dflash", "dspark"])
def test_new_v1_launch_composes(backend):
    cfg = capture(ROOT / f"examples/run_qwen3-8b-opd_v1_drafter_{backend}_vllm.sh")
    assert cfg.trainer.use_v1 and cfg.transfer_queue.enable
    assert cfg.actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode == "opd"
    assert cfg.trainer.v1.sync.parameter_sync_step == 1


@pytest.mark.parametrize("backend", ["dflash", "dspark"])
@pytest.mark.parametrize("matched", [False, True])
def test_comparison_reuses_examples_and_composes_both_arms(tmp_path, backend, matched):
    args = argparse.Namespace(
        backend=backend,
        model="/models/target",
        drafter="/models/draft",
        train_file="/data/train.parquet",
        val_file="/data/val.parquet",
        seed=42,
        temperature=0.6,
        steps=5,
        matched_full_vocab=matched,
        output=tmp_path,
        bash="bash",
        override=[],
        compose_only=False,
    )
    configs = {}
    for arm, command in compare.commands(args).items():
        configs[arm] = capture(Path(command[1]), command[2:])
        assert configs[arm].trainer.use_v1
        assert configs[arm].actor_rollout_ref.model.path == args.model
        assert configs[arm].data.train_files == args.train_file
    first, second = configs.values()
    assert first.data == second.data
    assert first.actor_rollout_ref.actor == second.actor_rollout_ref.actor
    assert first.actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode == "off"
    assert second.actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode == "opd"
    assert first.trainer.default_local_dir != second.trainer.default_local_dir


def test_summary_rejects_incomplete_or_missing_training_evidence():
    raw = "\n".join(
        f"step:{i} - drafter/train_optimizer_step_max:{i} - drafter/published:1 - dspark/opd/trace_blocks:4"
        for i in (1, 2)
    )
    stats = compare.summarize(raw, 2)
    compare.check_training(stats, opd=True, backend="dspark")
    assert stats["dspark/opd/trace_blocks"]["mean"] == 4
    with pytest.raises(ValueError, match="missing steps"):
        compare.summarize(raw, 3)
    del stats["dspark/opd/trace_blocks"]
    with pytest.raises(ValueError, match="trace_blocks"):
        compare.check_training(stats, opd=True, backend="dspark")


def compose_source(script, extra=()):
    """Resolve the simple assignment/continuation recipes without invoking Bash."""
    variables = {"repo_root": ROOT.as_posix(), "RUN_TIMESTAMP": "test"}

    def expand(text):
        for _ in range(10):
            updated = re.sub(
                r"\$\{([^{}]+)\}",
                lambda m: variables.get(m[1].split(":-")[0], m[1].split(":-", 1)[-1]),
                text,
            )
            if updated == text:
                break
            text = updated
        return text

    overrides = []
    launch = False
    for line in script.read_text(encoding="utf-8").splitlines():
        line = line.strip().removesuffix("\\").strip()
        if "python3 -m verl_speco.main" in line:
            launch = True
            continue
        if not launch:
            match = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*)=(.*)", line)
            if match and "$(" not in match[2]:
                variables[match[1]] = expand(match[2].strip("\"'"))
        else:
            overrides.extend(expand(arg) for arg in shlex.split(line) if "=" in arg)
    overrides.extend(arg for arg in extra if not arg.startswith("--"))
    with initialize_config_dir(
        version_base=None, config_dir=str(CONFIG_DIR)
    ):
        cfg = compose(config_name="speco_v1_trainer", overrides=overrides)
    SpecoV1Mixin._speco_validate_v1_training_config(cfg)
    return cfg


@pytest.mark.parametrize("backend", ["dflash", "dspark"])
def test_new_v1_config_without_shell(backend):
    cfg = compose_source(
        ROOT / f"examples/run_qwen3-8b-opd_v1_drafter_{backend}_vllm.sh"
    )
    assert cfg.trainer.use_v1 and cfg.transfer_queue.enable
    assert cfg.actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode == "opd"


@pytest.mark.parametrize("backend", ["dflash", "dspark"])
@pytest.mark.parametrize("matched", [False, True])
def test_comparison_configs_without_shell(tmp_path, backend, matched):
    args = argparse.Namespace(
        backend=backend,
        model="/models/target",
        drafter="/models/draft",
        train_file="/data/train.parquet",
        val_file="/data/val.parquet",
        seed=42,
        temperature=0.6,
        steps=5,
        matched_full_vocab=matched,
        output=tmp_path,
        bash="bash",
        override=[],
        compose_only=False,
    )
    configs = {
        arm: compose_source(Path(cmd[1]), cmd[2:])
        for arm, cmd in compare.commands(args).items()
    }
    first, second = configs.values()
    assert first.data == second.data
    assert first.actor_rollout_ref.actor == second.actor_rollout_ref.actor
    assert first.actor_rollout_ref.model.path == args.model
    assert first.actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode == "off"
    assert second.actor_rollout_ref.rollout.drafter.training.rollout_feedback.mode == "opd"


@pytest.mark.parametrize(
    "mode, gpu_local_steps", [("colocate_async", 1), ("separate_async", 2)]
)
@pytest.mark.parametrize("matched", [True, False])
@pytest.mark.parametrize("backend", ["dflash", "dspark"])
def test_async_comparison_composes_native_v1_recipe(
    tmp_path, mode, gpu_local_steps, matched, backend
):
    args = argparse.Namespace(
        mode=mode,
        backend=backend,
        model="/models/target",
        drafter="/models/draft",
        train_file="/data/train.parquet",
        val_file="/data/val.parquet",
        seed=42,
        temperature=1.0,
        steps=5,
        max_policy_staleness=1,
        max_drafter_staleness=0,
        matched_full_vocab=matched,
        output=tmp_path,
        bash="bash",
        override=[],
        compose_only=False,
    )
    configs = []
    for cmd in compare.commands(args).values():
        script = Path(cmd[1])
        assert (
            script
            == ROOT / (f"examples/dspark_mrv2/run_qwen3-4b_drafter_dspark_{mode}_vllm.sh"
                       if backend == "dspark" else
                       f"examples/run_qwen3-4b-opd_v1_drafter_dflash_{mode}_vllm.sh")
        )
        cfg = compose_source(script, cmd[2:])
        assert cfg.trainer.v1.trainer_mode == mode
        assert cfg.trainer.v1[mode].get("parameter_sync_step", 1) == gpu_local_steps
        assert cfg.trainer.use_v1 and cfg.transfer_queue.enable
        configs.append(cfg)
    first, second = configs
    assert first.data == second.data
    assert first.actor_rollout_ref.actor == second.actor_rollout_ref.actor
    baseline = first.actor_rollout_ref.rollout.drafter.training
    treatment = second.actor_rollout_ref.rollout.drafter.training
    assert first.actor_rollout_ref.rollout.drafter.enable_drafter_training
    assert baseline.rollout_feedback.mode == "off"
    assert baseline[f"{backend}_loss_mode"] == ("full_vocab" if matched or backend == "dflash" else "restricted_ce")
    assert treatment.rollout_feedback.mode == "opd" and treatment.rollout_feedback.capture
    assert treatment.rollout_feedback.max_policy_staleness == 1
    assert treatment[f"{backend}_loss_mode"] == "full_vocab"
    assert first.trainer.default_local_dir != second.trainer.default_local_dir


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
@pytest.mark.parametrize("backend", ["dspark", "dflash"])
def test_new_async_opd_examples_compose_directly(mode, backend):
    cfg = compose_source(ROOT / f"examples/run_qwen3-4b-opd_v1_drafter_{backend}_{mode}_vllm.sh")
    assert cfg.trainer.v1.trainer_mode == mode
    assert cfg.transfer_queue.enable and cfg.trainer.use_v1
    training = cfg.actor_rollout_ref.rollout.drafter.training
    assert training.rollout_feedback.mode == "opd" and training[f"{backend}_loss_mode"] == "full_vocab"
    if mode == "separate_async":
        assert cfg.trainer.n_gpus_per_node == 2
        assert cfg.actor_rollout_ref.rollout.n_gpus_per_node == 2


@pytest.mark.parametrize("backend", ["dspark", "dflash"])
def test_historical_8b_recipes_document_their_4b_defaults(backend):
    script = ROOT / f"examples/run_qwen3-8b-opd_v1_drafter_{backend}_vllm.sh"
    text = script.read_text(encoding="utf-8")
    assert "Historical 8b filename" in text
    cfg = compose_source(script)
    assert cfg.actor_rollout_ref.model.path.endswith("Qwen3-4B")
    assert "4b" in cfg.trainer.experiment_name
    assert "4b" in cfg.actor_rollout_ref.rollout.drafter.model_path.lower()


@pytest.mark.parametrize("matched", [False, True])
def test_comparison_records_resolved_method_and_resource_differences(tmp_path, matched):
    args = argparse.Namespace(
        mode="separate_async", backend="dspark", model="/models/target", drafter="/models/draft",
        train_file="/data/train.parquet", val_file="/data/val.parquet", seed=7, temperature=1.0,
        steps=5, max_policy_staleness=1, max_drafter_staleness=0, matched_full_vocab=matched,
        output=tmp_path, bash="bash", override=["trainer.n_gpus_per_node=3"], compose_only=False,
        arm_order="treatment-first",
    )
    commands = compare.commands(args)
    assert list(commands) == ["draft_opd", "co_train"]
    descriptions = {}
    for arm, command in commands.items():
        cfg = compose_source(Path(command[1]), command[2:])
        descriptions[arm] = compare.configuration_summary(cfg, "dspark")
    assert descriptions["co_train"]["loss_mode"] == ("full_vocab" if matched else "restricted_ce")
    assert descriptions["draft_opd"]["loss_mode"] == "full_vocab"
    assert descriptions["draft_opd"]["per_position_loss_weight"] == "fixed_exp_decay"
    assert descriptions["co_train"]["anchors"]["planner"] == "random"
    assert descriptions["draft_opd"]["anchors"]["planner"] == "mixed"
    assert descriptions["co_train"]["resources"]["trainer_gpus_per_node"] == 3
    assert descriptions["co_train"]["resources"]["rollout_gpus_per_node"] == 1
    assert descriptions["co_train"]["resources"]["rollout_tp"] == 1


@pytest.mark.parametrize("compose_only", [False, True])
def test_comparison_writes_resolved_experiment_manifest(tmp_path, monkeypatch, compose_only):
    import json
    import yaml
    from omegaconf import OmegaConf
    args = ["compare", "--mode", "separate_async", "--model", "target", "--drafter", "draft",
            "--train-file", "train", "--val-file", "val", "--output", str(tmp_path),
            "--matched-full-vocab", "--arm-order", "treatment-first"]
    if compose_only:
        args.append("--compose-only")
    monkeypatch.setattr(sys, "argv", args)
    calls = []
    def run(command, **kwargs):
        if command[-3:] == ["--cfg", "job", "--resolve"]:
            cfg = compose_source(Path(command[1]), command[2:-3])
            yaml.safe_dump(OmegaConf.to_container(cfg, resolve=True), kwargs["stdout"])
        else:
            assert len(calls) >= 2  # Both recipes resolve before any training.
            for step in (1, 2, 3, 4, 5):
                kwargs["stdout"].write(f"step:{step} - drafter/train_optimizer_step_max:{step} - drafter/published:1 - dspark/opd/trace_blocks:4\n")
        calls.append(command)
    monkeypatch.setattr(compare.subprocess, "run", run)
    compare.main()
    manifest = json.loads((tmp_path / "commands.json").read_text())
    assert manifest["matched_full_vocab"]
    assert manifest["execution_order"] == ["draft_opd", "co_train"]
    assert len(calls) == (2 if compose_only else 4)
    if not compose_only:
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["_experiment"] == manifest
        assert summary["draft_opd"]["dspark/opd/trace_blocks"]["mean"] == 4
    for arm in manifest["execution_order"]:
        assert manifest["configurations"][arm]["loss_mode"] == "full_vocab"
        assert (tmp_path / manifest["configurations"][arm]["resolved_config"]).is_file()
        assert "dspark_mrv2/" in manifest["configurations"][arm]["recipe"]


@pytest.mark.parametrize("window,fallback", [(None, 2), (2, 0), (0, 64), (-1, 64), (None, 0), (None, -1)])
def test_opd_window_validation_without_training_runtime(monkeypatch, window, fallback):
    import builtins

    original_import = builtins.__import__

    def lightweight_import(name, *args, **kwargs):
        if name.split(".")[0] in {"ray", "torch"} or name == "verl_speco.trainer.speco_ray_trainer":
            raise AssertionError(f"Configuration validation imported runtime dependency: {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", lightweight_import)
    overrides = [
        "actor_rollout_ref.rollout.drafter.training.hidden_state_window_tokens_per_sample="
        + ("null" if window is None else str(window)),
        f"actor_rollout_ref.rollout.drafter.training.hidden_state_window_min_rows={fallback}",
    ]
    script = ROOT / "examples/run_qwen3-8b-opd_v1_drafter_dflash_vllm.sh"
    if (fallback if window is None else window) <= 0:
        with pytest.raises(ValueError, match="hidden_state_window_tokens_per_sample"):
            compose_source(script, overrides)
    else:
        compose_source(script, overrides)


@pytest.mark.parametrize("mode", ["draft-opd", "specopd"])
def test_smoke_wrapper_uses_rollout_feedback_and_preserves_overrides(tmp_path, mode):
    from omegaconf import OmegaConf
    from verl_speco.rollout_feedback_config import resolve_rollout_feedback_config
    from verl_speco.specopd_config import SpecOPDConfig

    bash = _require_working_bash()
    base = tmp_path / "base.sh"
    base.write_text('printf "%s\\0" "$@"\n', encoding="utf-8")
    result = subprocess.run(
        [bash, (ROOT / "tools/run_v1_opd_smoke.sh").as_posix(), mode,
         "trainer.total_training_steps=1"],
        env={**os.environ, "BASE_SCRIPT": base.as_posix(), "DRAFTER_MODEL_PATH": "/models/draft"},
        check=True, capture_output=True,
    )
    args = result.stdout.decode().rstrip("\0").split("\0")
    assert args[-1] == "trainer.total_training_steps=1"
    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "verl_speco/config/speco_base.yaml"),
        OmegaConf.from_dotlist([arg.lstrip("+") for arg in args]),
    )
    training = config.actor_rollout_ref.rollout.drafter.training
    feedback = resolve_rollout_feedback_config(training)
    assert feedback.mode == ("opd" if mode == "draft-opd" else "specopd")
    assert feedback.uses_verify_trace == (mode == "draft-opd")
    if mode == "specopd":
        spec = SpecOPDConfig.from_training(training, algorithm="dspark", verify_tokens=7)
        assert spec.enable and spec.objective == "tv" and spec.anchor_count == 32
