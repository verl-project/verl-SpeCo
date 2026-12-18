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
"""Contract for the SPECO entry-level native bypass.

When speculative drafting is disabled, ``verl_speco.main`` must fall through to
verl's native ``run_ppo`` so the actor -> rollout weight-sync path matches
upstream verl exactly.  SPECO's task runner, runtime bridge and weight-sync
compat extension stay unloaded.  ``SpecoTaskRunner.run`` additionally refuses a
drafter-disabled config so accidental reuse of the SPECO runner can never
change the no-drafter reward distribution.
"""

from __future__ import annotations

import pytest

omegaconf = pytest.importorskip("omegaconf", reason="bypass contract needs omegaconf")
OmegaConf = omegaconf.OmegaConf


def _config(*, enable=False, training=False) -> object:
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "enable": enable,
                        "enable_drafter_training": training,
                    }
                }
            },
        }
    )


def test_drafter_diagnostic_env_only_forwards_explicit_switches(monkeypatch) -> None:
    from verl_speco.main import drafter_diagnostic_env

    monkeypatch.delenv("VERL_DRAFTER_MEMORY_DIAGNOSTICS", raising=False)
    monkeypatch.delenv("VERL_DRAFTER_KEEP_HOT_TRIM_CACHE", raising=False)
    monkeypatch.delenv("VERL_SPECO_PHASE_TIMING", raising=False)
    monkeypatch.delenv("VERL_SPECO_DIAGNOSTIC_PAUSE_EMPTY_IDLE_POLL", raising=False)
    monkeypatch.delenv("SPECO_CAPTURE_EXPORT_ROOT", raising=False)
    monkeypatch.delenv("SPECO_CAPTURE_RUN_ID", raising=False)
    monkeypatch.delenv("SPECO_CAPTURE_GPU_FILTER", raising=False)
    assert drafter_diagnostic_env() == {}
    monkeypatch.setenv("VERL_DRAFTER_MEMORY_DIAGNOSTICS", "true")
    monkeypatch.setenv("VERL_DRAFTER_KEEP_HOT_TRIM_CACHE", "false")
    monkeypatch.setenv("UNRELATED_SECRET", "not-forwarded")
    assert drafter_diagnostic_env() == {
        "VERL_DRAFTER_MEMORY_DIAGNOSTICS": "true",
        "VERL_DRAFTER_KEEP_HOT_TRIM_CACHE": "false",
    }
    monkeypatch.setenv("VERL_SPECO_DIAGNOSTIC_PAUSE_EMPTY_IDLE_POLL", "true")
    assert (
        drafter_diagnostic_env()["VERL_SPECO_DIAGNOSTIC_PAUSE_EMPTY_IDLE_POLL"]
        == "true"
    )
    monkeypatch.setenv("SPECO_CAPTURE_EXPORT_ROOT", "/nas/shared/speco/run1")
    assert (
        drafter_diagnostic_env()["SPECO_CAPTURE_EXPORT_ROOT"]
        == "/nas/shared/speco/run1"
    )


def test_drafter_runtime_forwards_async_head_settings(monkeypatch):
    from verl_speco.main import drafter_diagnostic_env

    settings = {
        "SPECO_ASYNC_HEAD_STORAGE": "memory",
        "SPECO_ASYNC_HEAD_MAX_BYTES": "4294967296",
        "SPECO_ASYNC_HEAD_WRITE_MAX_BYTES": "0",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    forwarded = drafter_diagnostic_env()
    assert {name: forwarded[name] for name in settings} == settings


def test_should_bypass_true_when_drafter_disabled() -> None:
    from verl_speco.main import should_bypass_speco

    assert should_bypass_speco(_config()) is True


def test_should_bypass_false_when_drafter_rollout_enabled() -> None:
    from verl_speco.main import should_bypass_speco

    assert should_bypass_speco(_config(enable=True)) is False


def test_should_bypass_false_when_drafter_training_enabled() -> None:
    from verl_speco.main import should_bypass_speco

    assert should_bypass_speco(_config(enable=True, training=True)) is False


def test_should_bypass_rejects_training_without_rollout() -> None:
    from verl_speco.main import should_bypass_speco

    with pytest.raises(
        ValueError,
        match="enable_drafter_training=true requires drafter.enable=true",
    ):
        should_bypass_speco(_config(enable=False, training=True))


def test_should_bypass_defaults_true_when_speco_block_missing() -> None:
    from verl_speco.main import should_bypass_speco

    config = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"drafter": {"enable": False}}}}
    )
    assert should_bypass_speco(config) is True


def _patch_verl_entry(monkeypatch) -> list:
    import sys

    import verl.trainer.main_ppo as main_ppo
    import verl.utils.device as device
    import verl_speco.integration.compat as compat

    calls: list = []

    def fake_run_ppo(config, task_runner_class=None):
        calls.append(task_runner_class)

    monkeypatch.setattr(main_ppo, "run_ppo", fake_run_ppo)
    monkeypatch.setattr(device, "auto_set_device", lambda config: None)
    monkeypatch.setattr(compat, "check_compatible_verl", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_ppo, "migrate_legacy_reward_impl", None, raising=False)
    # Drop any cached SPECO task-runner module so the no-drafter dispatch can
    # prove the bypass never imports it.  monkeypatch restores the originals.
    for mod in list(sys.modules):
        if mod == "verl_speco.integration.task_runner" or mod.startswith(
            "verl_speco.integration.task_runner."
        ):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    return calls


def test_run_bypasses_to_native_verl_when_drafter_disabled(monkeypatch) -> None:
    pytest.importorskip("verl", reason="dispatch contract needs verl")
    pytest.importorskip("ray", reason="dispatch contract needs ray")
    import sys

    from verl_speco.main import run

    calls = _patch_verl_entry(monkeypatch)
    run(_config())

    # Native verl path: run_ppo is called without a SPECO task runner so verl
    # selects its own legacy or V1 TaskRunner.
    assert calls == [None]
    # The no-drafter bypass must never import the SPECO task runner, which
    # would pull in the runtime bridge, weight-sync compat extension and
    # forced no-async-scheduling configuration.
    assert "verl_speco.integration.task_runner" not in sys.modules


@pytest.mark.parametrize("use_v1", [False, True])
def test_native_bypass_selects_required_upstream_runner(monkeypatch, use_v1) -> None:
    pytest.importorskip("verl", reason="dispatch contract needs verl")
    pytest.importorskip("ray", reason="dispatch contract needs ray")
    import sys
    from types import SimpleNamespace

    import verl.trainer.main_ppo as main_ppo

    from verl_speco.main import run

    calls = _patch_verl_entry(monkeypatch)
    v1_runner, legacy_runner = object(), object()
    monkeypatch.setattr(main_ppo, "TaskRunnerV1", v1_runner, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "verl.trainer.main_ppo_v0",
        SimpleNamespace(TaskRunner=legacy_runner),
    )

    def required_runner(config, task_runner_class):
        calls.append(task_runner_class)
        assert "drafter" not in config.actor_rollout_ref.rollout

    monkeypatch.setattr(main_ppo, "run_ppo", required_runner)
    config = _config()
    config.trainer = {"use_v1": use_v1}
    run(config)
    assert calls == [v1_runner if use_v1 else legacy_runner]
    assert "verl_speco.integration.task_runner" not in sys.modules


@pytest.mark.parametrize(
    ("diagnostic_enabled", "driver_trim", "configured_trim", "expected_trim"),
    [
        (False, None, None, None),
        (True, None, None, None),
        (False, "1", None, "1"),
        (False, "1", "0", "0"),
        (False, None, "1", "1"),
        (False, None, True, "1"),
        (False, "true", False, "0"),
    ],
)
def test_run_uses_speco_task_runner_when_drafter_enabled(
    monkeypatch, diagnostic_enabled, driver_trim, configured_trim, expected_trim
) -> None:
    pytest.importorskip("verl", reason="dispatch contract needs verl")
    pytest.importorskip("ray", reason="dispatch contract needs ray")

    import ray
    from verl_speco import main

    env = {"VERL_SPECO_PHASE_TIMING": "1"} if diagnostic_enabled else {}
    trim_key = "SPECO_ACTOR_PRESYNC_CACHE_TRIM"
    if driver_trim is None:
        monkeypatch.delenv(trim_key, raising=False)
    else:
        monkeypatch.setenv(trim_key, driver_trim)
    config = _config(enable=True)
    OmegaConf.update(config, "actor_rollout_ref.actor.strategy", "megatron", force_add=True)
    env_path = "ray_kwargs.ray_init.runtime_env.env_vars"
    OmegaConf.update(config, env_path, {"EXISTING": "kept"}, force_add=True)
    if configured_trim is not None:
        OmegaConf.update(config, f"{env_path}.{trim_key}", configured_trim, force_add=True)
    monkeypatch.setattr(main, "configure_compile_cache_runtime_env", lambda config: {})
    monkeypatch.setattr(main, "drafter_diagnostic_env", lambda: env)
    actors, options = [], []
    sentinel = object()

    class Actor:
        def options(self, **kwargs):
            options.append(kwargs)
            return sentinel

    actor = Actor()

    def remote(**kwargs):
        assert kwargs == {"num_cpus": 1}

        def wrap(cls):
            actors.append(cls)
            return actor

        return wrap

    calls = _patch_verl_entry(monkeypatch)
    from verl_speco.integration.task_runner import SpecoTaskRunner

    # Import real runner classes before spying on entrypoint actor creation.
    monkeypatch.setattr(ray, "remote", remote)
    main.run(config)

    assert len(calls) == 1
    task_runner_class = calls[0]
    assert task_runner_class is not None
    assert actors == [SpecoTaskRunner]
    assert task_runner_class is sentinel
    assert len(options) == 1
    forwarded = options[0]["runtime_env"]["env_vars"]
    from verl_speco.integration.drafter_config_env import SPECO_DRAFTER_CONFIG_ENV
    import json
    assert json.loads(forwarded[SPECO_DRAFTER_CONFIG_ENV])["enable"] is True
    expected_env = dict(env)
    if expected_trim is not None:
        expected_env[trim_key] = expected_trim
    assert {
        key: value for key, value in forwarded.items() if key != SPECO_DRAFTER_CONFIG_ENV
    } == expected_env
    root_env = OmegaConf.select(config, env_path)
    assert root_env.EXISTING == "kept"
    assert root_env.get(trim_key) == expected_trim


def test_run_bypass_propagates_training_without_rollout_error(monkeypatch) -> None:
    pytest.importorskip("verl", reason="dispatch contract needs verl")
    pytest.importorskip("ray", reason="dispatch contract needs ray")

    from verl_speco.main import run

    _patch_verl_entry(monkeypatch)
    with pytest.raises(
        ValueError,
        match="enable_drafter_training=true requires drafter.enable=true",
    ):
        run(_config(enable=False, training=True))


def test_run_bypass_strips_speco_overlay_before_native_run(monkeypatch) -> None:
    pytest.importorskip("verl", reason="dispatch contract needs verl")
    pytest.importorskip("ray", reason="dispatch contract needs ray")
    from omegaconf import OmegaConf

    import verl.trainer.main_ppo as main_ppo
    import verl.utils.device as device
    import verl_speco.integration.compat as compat

    seen: list = []

    def fake_run_ppo(config, task_runner_class=None):
        seen.append(config)

    monkeypatch.setattr(main_ppo, "run_ppo", fake_run_ppo)
    monkeypatch.setattr(device, "auto_set_device", lambda config: None)
    monkeypatch.setattr(compat, "check_compatible_verl", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_ppo, "migrate_legacy_reward_impl", None, raising=False)

    from verl_speco.main import run

    config = OmegaConf.create(
        {
            "speco": {"enable": True},
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "n": 1,
                    "drafter": {"enable": False, "enable_drafter_training": False},
                }
            },
        }
    )

    run(config)

    assert len(seen) == 1
    native_config = seen[0]
    # The speco_base drafter overlay is rejected by verl's RolloutConfig, so
    # the bypass must drop it (and the top-level speco block) before run_ppo.
    assert "drafter" not in native_config.actor_rollout_ref.rollout
    assert "speco" not in native_config
    # The strip must be surgical: native rollout keys stay intact.
    assert native_config.actor_rollout_ref.rollout.name == "vllm"
    assert native_config.actor_rollout_ref.rollout.n == 1


def test_drafter_runtime_config_is_resolved_before_ray_start():
    import json
    from verl_speco.main import configure_drafter_runtime_env
    from verl_speco.integration.drafter_config_env import SPECO_DRAFTER_CONFIG_ENV

    config = _config(enable=True, training=True)
    config.actor_rollout_ref.rollout.drafter.training = {
        "drafter_opd": {"enable": True, "method": "draft_opd"},
        "window": "${actor_rollout_ref.rollout.drafter.enable}",
    }
    env = configure_drafter_runtime_env(config)
    assert config.ray_kwargs.ray_init.runtime_env.env_vars[SPECO_DRAFTER_CONFIG_ENV] == env[SPECO_DRAFTER_CONFIG_ENV]
    assert json.loads(env[SPECO_DRAFTER_CONFIG_ENV])["training"] == {
        "drafter_opd": {"enable": True, "method": "draft_opd"}, "window": True,
    }
    assert configure_drafter_runtime_env(_config()) == {}
