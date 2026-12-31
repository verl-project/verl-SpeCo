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
"""Exercise SpeCo's driver and Ray actor boundary without creating a cluster."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, create_autospec

import pytest
from omegaconf import OmegaConf

from verl_speco import main
from verl_speco.integration import compat
from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin


def _module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__path__ = []
    vars(module).update(attributes)
    monkeypatch.setitem(sys.modules, name, module)
    if "." in name:
        parent, child = name.rsplit(".", 1)
        monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    return module


@pytest.fixture
def runtime_upstream(monkeypatch):
    for name in ("verl", "verl.trainer", "verl.trainer.ppo", "verl.utils"):
        _module(monkeypatch, name)
    _module(
        monkeypatch,
        "verl.trainer.ppo.utils",
        need_critic=Mock(),
        need_reference_policy=Mock(),
    )
    _module(monkeypatch, "verl.utils.config", validate_config=Mock())
    _module(monkeypatch, "verl.utils.device", auto_set_device=Mock())
    entry = _module(monkeypatch, "verl.trainer.main_ppo", TaskRunnerV1=object())
    monkeypatch.delitem(sys.modules, "verl.trainer.main_ppo_v0", raising=False)
    _module(monkeypatch, "ray", remote=Mock())
    _module(monkeypatch, "torch", set_num_threads=Mock())
    _module(monkeypatch, "verl.trainer.constants_ppo", available_physical_cores=lambda: 2)
    _module(monkeypatch, "verl.utils.logging_utils", configure_verl_logging=Mock())
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    return entry


@pytest.fixture
def upstream(runtime_upstream, monkeypatch):
    monkeypatch.setattr(compat, "check_compatible_verl", Mock())
    return runtime_upstream


def _load_runner(monkeypatch):
    name = "verl_speco.integration.task_runner"
    path = Path(compat.__file__).with_name("task_runner.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "rollout, training, mode",
    [
        (False, False, "sync"),
        (True, False, "sync"),
        (True, True, "sync"),
        (True, False, "separate_async"),
    ],
)
def test_original_recipe_flags_reach_correct_runner(
    upstream, monkeypatch, rollout, training, mode
):
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": False, "v1": {"trainer_mode": mode}},
            "transfer_queue": {"enable": False},
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "drafter": {
                        "enable": rollout,
                        "enable_drafter_training": training,
                        "training": {"collect_hidden_states_from_old_logprob": True},
                    },
                }
            },
            "algorithm": {},
        }
    )
    check_sync_api = Mock()
    monkeypatch.setattr(compat, "validate_v1_sync_trainer_api", check_sync_api)
    monkeypatch.setattr(main, "configure_compile_cache_runtime_env", lambda _: {})
    monkeypatch.setattr(main, "configure_drafter_runtime_env", lambda _: {})
    monkeypatch.setattr(main, "drafter_diagnostic_env", dict)
    monkeypatch.setattr(main, "configure_phase_diagnostic_runtime_env", lambda _: None)
    monkeypatch.delitem(
        sys.modules, "verl_speco.integration.task_runner", raising=False
    )
    if rollout:
        adapter = _load_runner(monkeypatch)
        assert adapter._VERL_TASK_RUNNER_API == "v1-only"
        remote = sys.modules["ray"].remote
        remote.return_value.side_effect = lambda cls: cls
        delegated = Mock()
        monkeypatch.setattr(adapter.SpecoTaskRunner, "_run_with_v1_trainer", delegated)
        monkeypatch.setattr(
            adapter, "_install_vllm_import_compat_for_task_runner", Mock()
        )

    def run_ppo(config, task_runner_class):
        assert config.trainer.use_v1 and config.transfer_queue.enable
        if rollout:
            assert task_runner_class is adapter.SpecoTaskRunner
            task_runner_class().run(config)
            delegated.assert_called_once_with(config)
            assert os.environ["OMP_NUM_THREADS"] == "2"
            sys.modules["torch"].set_num_threads.assert_called_once_with(2)
            sys.modules["verl.utils.logging_utils"].configure_verl_logging.assert_called_once_with()
            with pytest.raises(RuntimeError, match="legacy runner"):
                task_runner_class()._run_with_speco_trainer(config)
            SpecoV1Mixin._speco_validate_v1_training_config(config)
            assert SpecoV1Mixin._speco_online_enabled_from_config(config) == training
        else:
            assert task_runner_class is upstream.TaskRunnerV1
            assert "drafter" not in config.actor_rollout_ref.rollout
            assert "verl_speco.integration.task_runner" not in sys.modules

    upstream.run_ppo = run_ppo
    main.run(config)
    if rollout and mode == "sync":
        check_sync_api.assert_called_once_with()
    else:
        check_sync_api.assert_not_called()


def test_native_v1_baseline_ignores_specopd_with_drafter_disabled(upstream):
    config = OmegaConf.load(Path(main.__file__).parent / "config" / "speco_base.yaml")
    config.actor_rollout_ref.rollout.drafter.training.specopd.enable = True
    upstream.run_ppo = create_autospec(lambda config, task_runner_class: None)

    main.run(config)

    upstream.run_ppo.assert_called_once_with(config, task_runner_class=upstream.TaskRunnerV1)
    assert config.trainer.use_v1 and config.transfer_queue.enable
    assert "drafter" not in config.actor_rollout_ref.rollout
    assert "speco" not in config


def test_explicit_native_v1_ignores_broken_v0_and_speco_api_checks(
    upstream, monkeypatch
):
    config = OmegaConf.load(Path(main.__file__).parent / "config" / "speco_base.yaml")
    OmegaConf.update(config, "trainer.use_v1", True, force_add=True)
    OmegaConf.update(config, "transfer_queue.enable", False, force_add=True)
    env_path = "ray_kwargs.ray_init.runtime_env.env_vars"
    OmegaConf.update(config, env_path, {"EXISTING": "kept"}, force_add=True)
    OmegaConf.set_struct(config, True)
    monkeypatch.setenv(compat.STRICT_COMPAT_ENV, "1")
    broken_v0_import = Mock(side_effect=ModuleNotFoundError(name="v0_only_dependency"))
    monkeypatch.setattr(compat, "import_optional_verl_module", broken_v0_import)
    check_sync_api = Mock()
    monkeypatch.setattr(compat, "validate_v1_sync_trainer_api", check_sync_api)
    upstream.run_ppo = create_autospec(lambda config, task_runner_class: None)

    main.run(config)

    upstream.run_ppo.assert_called_once_with(
        config, task_runner_class=upstream.TaskRunnerV1
    )
    assert config.transfer_queue.enable
    assert OmegaConf.select(config, env_path) == {
        "EXISTING": "kept",
        "TRANSFER_QUEUE_ENABLE": "1",
    }
    broken_v0_import.assert_not_called()
    compat.check_compatible_verl.assert_not_called()
    check_sync_api.assert_not_called()


@pytest.mark.parametrize(
    "backend,needing_training,specopd,expected",
    [
        ("vllm", True, False, "collect_hidden_states_from_old_logprob=true"),
        ("sglang", True, False, "rollout.name=vllm"),
        ("vllm", True, True, "SpecOPD.*v1-only"),
    ],
)
def test_legacy_recipe_errors_before_ray(upstream, backend, needing_training, specopd, expected):
    config = OmegaConf.load(Path(main.__file__).parent / "config" / "speco_base.yaml")
    config = OmegaConf.merge(config, {
        "trainer": {"v1": {"trainer_mode": "sync"}, "use_v1": False},
        "actor_rollout_ref": {"rollout": {"name": backend, "drafter": {
            "enable": True, "enable_drafter_training": needing_training,
            "training": {"specopd": {"enable": specopd}},
        }}},
        "algorithm": {},
    })
    upstream.run_ppo = Mock()
    with pytest.raises(ValueError, match=expected):
        main.run(config)
    upstream.run_ppo.assert_not_called()
    sys.modules["ray"].remote.assert_not_called()


@pytest.mark.parametrize("api", ["0.8", "0.9"])
def test_legacy_runner_still_uses_installed_base(upstream, monkeypatch, api):
    class LegacyRunner:
        pass

    if api == "0.8":
        del upstream.TaskRunnerV1
        upstream.TaskRunner = LegacyRunner
    else:
        _module(monkeypatch, "verl.trainer.main_ppo_v0", BaseTaskRunner=LegacyRunner)
    assert compat.resolve_task_runner_api(upstream) == api
    adapter = _load_runner(monkeypatch)
    assert adapter._VERL_TASK_RUNNER_API == api
    assert issubclass(adapter.SpecoTaskRunner, LegacyRunner)


@pytest.mark.parametrize("fail", [False, True])
def test_v1_lifecycle_closes_driver_resources(upstream, monkeypatch, fail):
    adapter = _load_runner(monkeypatch)
    config = OmegaConf.create(
        {
            "trainer": {"v1": {"trainer_mode": "sync"}},
            "transfer_queue": {"enable": True},
            "actor_rollout_ref": {"rollout": {"drafter": {"enable": True}}},
        }
    )
    from verl_speco.integration import agent_loop_runtime
    from verl_speco.trainer.v1 import factory

    tq = _module(monkeypatch, "transfer_queue", init=Mock(), close=Mock())
    manager_cls = Mock()
    _module(monkeypatch, "verl.trainer.ppo.v1", AgentLoopManagerTQ=manager_cls)
    _module(monkeypatch, "verl.utils.import_utils", load_class_from_fqn=Mock())
    trainer = Mock()
    monkeypatch.setattr(
        factory, "get_speco_v1_trainer_cls", lambda _: lambda config: trainer
    )
    monkeypatch.setattr(agent_loop_runtime, "install_agent_loop_runtime_patch", Mock())
    monkeypatch.setattr(
        agent_loop_runtime, "install_v1_agent_loop_worker_bridge", Mock()
    )
    if fail:
        trainer.fit.side_effect = RuntimeError("fit failed")
        with pytest.raises(RuntimeError, match="fit failed"):
            adapter.SpecoTaskRunner()._run_with_v1_trainer(config)
    else:
        adapter.SpecoTaskRunner()._run_with_v1_trainer(config)
    trainer.init.assert_called_once_with()
    trainer.prepare_for_fit.assert_called_once_with(manager_cls.create.return_value)
    trainer.fit.assert_called_once_with(manager_cls.create.return_value)
    assert (
        "drafter"
        not in manager_cls.create.call_args.kwargs["config"].actor_rollout_ref.rollout
    )
    assert config.actor_rollout_ref.rollout.drafter.enable
    trainer.close_dataloaders.assert_called_once_with()
    trainer.logger.finish.assert_called_once_with(exit_code=int(fail))
    tq.init.assert_called_once_with(config.transfer_queue)
    tq.close.assert_called_once_with()


@pytest.mark.parametrize(
    "version, accepted",
    [
        ("0.10.0.dev", True),
        ("0.10.0.dev0+local", True),
        ("0.10.0rc1", True),
        ("0.10.0", True),
        ("0.10.2", True),
        ("0.11.0.dev0", True),
        ("0.11.0", True),
        ("0.12.0", True),
        ("1.0.0", False),
        ("0.9.1", False),
        ("invalid", False),
    ],
)
def test_v1_release_line_requires_matching_api(monkeypatch, version, accepted):
    monkeypatch.delenv(compat.ALLOW_UNSUPPORTED_ENV, raising=False)
    monkeypatch.setattr(compat, "_read_imported_verl_version", lambda: version)
    monkeypatch.setattr(compat, "_read_distribution_vcs_info", lambda: (None, "main"))
    check = Mock(return_value=())
    monkeypatch.setattr(compat, "_missing_required_api", check)
    assert compat.resolve_verl_compatibility().supported is accepted
    if accepted:
        check.assert_called_once_with(compat.V1_VERSION_RANGE, runs_v1=False)
        check.return_value = ("verl.trainer.ppo.v1.PPOTrainerSync",)
        assert not compat.resolve_verl_compatibility().supported
        with pytest.raises(RuntimeError, match="PPOTrainerSync"):
            compat.check_compatible_verl(strict=True)


def test_unknown_major_is_not_accepted_via_stale_legacy_metadata(monkeypatch):
    monkeypatch.delenv(compat.ALLOW_UNSUPPORTED_ENV, raising=False)
    monkeypatch.setattr(compat, "_read_imported_verl_version", lambda: "1.0.0rc1")
    monkeypatch.setattr(compat, "_read_distribution_vcs_info", lambda: (None, "release/v0.9.0"))
    assert not compat.resolve_verl_compatibility().supported


def test_empty_v0_shim_uses_available_runner_exports(upstream, monkeypatch):
    _module(monkeypatch, "verl.trainer.main_ppo_v0")
    assert compat.resolve_task_runner_api(upstream) == "v1-only"
    assert _load_runner(monkeypatch)._VERL_TASK_RUNNER_API == "v1-only"
    upstream.TaskRunner = type("LegacyRunner", (), {})
    assert issubclass(_load_runner(monkeypatch).SpecoTaskRunner, upstream.TaskRunner)


@pytest.mark.parametrize(
    "constants",
    [{}, {"available_physical_cores": 2}, None],
    ids=["missing_helper", "non_callable", "missing_module"],
)
def test_empty_v0_shim_preserves_threads_without_core_helper(
    upstream, monkeypatch, constants
):
    _module(monkeypatch, "verl.trainer.main_ppo_v0")
    if constants is None:
        monkeypatch.delitem(sys.modules, "verl.trainer.constants_ppo")
        monkeypatch.delattr(sys.modules["verl.trainer"], "constants_ppo")
        monkeypatch.delenv("OMP_NUM_THREADS")
    else:
        _module(monkeypatch, "verl.trainer.constants_ppo", **constants)

    original_threads = os.getenv("OMP_NUM_THREADS")
    adapter = _load_runner(monkeypatch)
    assert adapter._VERL_TASK_RUNNER_API == "v1-only"
    delegated = Mock()
    monkeypatch.setattr(adapter.SpecoTaskRunner, "_run_with_v1_trainer", delegated)
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": True},
            "actor_rollout_ref": {"rollout": {"drafter": {"enable": True}}},
        }
    )
    adapter.SpecoTaskRunner().run(config)

    delegated.assert_called_once_with(config)
    assert os.getenv("OMP_NUM_THREADS") == original_threads
    sys.modules["torch"].set_num_threads.assert_not_called()
    sys.modules["verl.utils.logging_utils"].configure_verl_logging.assert_called_once_with()


@pytest.mark.parametrize("use_v1", [True, False])
def test_task_runner_only_v0_shim_supports_speco_v1(upstream, monkeypatch, use_v1):
    _module(monkeypatch, "verl.trainer.main_ppo_v0", TaskRunner=object())
    adapter = _load_runner(monkeypatch)
    assert adapter._VERL_TASK_RUNNER_API == "0.9"
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": use_v1},
            "transfer_queue": {"enable": False},
            "ray_kwargs": {
                "ray_init": {
                    "runtime_env": {
                        "working_dir": "/workspace",
                        "env_vars": {"EXISTING": "kept"},
                    }
                }
            },
            "actor_rollout_ref": {"rollout": {"drafter": {"enable": True}}},
        }
    )
    OmegaConf.set_struct(config, True)
    upstream.run_ppo = create_autospec(lambda config, task_runner_class: None)
    ray_remote = sys.modules["ray"].remote

    if use_v1:
        monkeypatch.setattr(compat, "validate_v1_sync_trainer_api", Mock())
        delegated = Mock()
        monkeypatch.setattr(adapter.SpecoTaskRunner, "_run_with_v1_trainer", delegated)
        runner = Mock()
        runner.options.return_value = runner
        ray_remote.return_value.return_value = runner

        def check_before_ray(config, task_runner_class):
            assert config.transfer_queue.enable
            runtime_env = config.ray_kwargs.ray_init.runtime_env
            assert runtime_env.working_dir == "/workspace"
            assert runtime_env.env_vars.EXISTING == "kept"
            assert runtime_env.env_vars.TRANSFER_QUEUE_ENABLE == "1"

        upstream.run_ppo.side_effect = check_before_ray
        main.run(config)

        ray_remote.return_value.assert_called_once_with(adapter.SpecoTaskRunner)
        upstream.run_ppo.assert_called_once_with(config, task_runner_class=runner)
        adapter.SpecoTaskRunner().run(config)
        delegated.assert_called_once_with(config)
    else:
        with pytest.raises(ImportError, match="main_ppo_v0.BaseTaskRunner"):
            main.run(config)
        upstream.run_ppo.assert_not_called()
        ray_remote.assert_not_called()


@pytest.mark.parametrize(
    ("use_v1", "missing_v1_api", "expected_error"),
    [
        (True, False, None),
        (False, False, r"main_ppo_v0\.BaseTaskRunner"),
        (True, True, r"ppo\.v1\.PPOTrainerSync"),
    ],
)
def test_v09_strict_compatibility_checks_selected_runner(
    runtime_upstream, monkeypatch, use_v1, missing_v1_api, expected_error
):
    class SyncTrainer:
        def init(self):
            pass

        def fit(self, manager):
            pass

    shim = _module(monkeypatch, "verl.trainer.main_ppo_v0", TaskRunner=object())
    v1 = _module(
        monkeypatch,
        "verl.trainer.ppo.v1",
        PPOTrainerColocateAsync=object(),
        PPOTrainerSeparateAsync=object(),
        AgentLoopManagerTQ=object(),
    )
    if not missing_v1_api:
        v1.PPOTrainerSync = SyncTrainer

    # Stub the installed upstream modules. Run the real strict validator at
    # both entry points, including the legacy-only BaseTaskRunner requirement.
    modules = {}
    for name, symbols in compat.REQUIRED_VERL_API_BY_RELEASE["0.9.0"]:
        exports = modules.setdefault(name, SimpleNamespace())
        vars(exports).update(dict.fromkeys(symbols))
    modules.update({module.__name__: module for module in (runtime_upstream, shim, v1)})
    monkeypatch.setattr(
        compat, "importlib", SimpleNamespace(import_module=modules.__getitem__)
    )
    monkeypatch.setattr(compat, "_read_distribution_vcs_info", lambda: (None, None))
    monkeypatch.setattr(sys.modules["verl"], "__version__", "0.9.0", raising=False)
    monkeypatch.delenv(compat.ALLOW_UNSUPPORTED_ENV, raising=False)
    monkeypatch.setenv(compat.STRICT_COMPAT_ENV, "1")
    runtime_upstream.run_ppo = Mock()

    adapter = _load_runner(monkeypatch)
    delegated = Mock()
    monkeypatch.setattr(adapter.SpecoTaskRunner, "_run_with_v1_trainer", delegated)
    remote = sys.modules["ray"].remote
    runner = Mock()
    runner.options.return_value = runner
    remote.return_value.return_value = runner
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": use_v1},
            "transfer_queue": {"enable": False},
            "actor_rollout_ref": {"rollout": {"drafter": {"enable": True}}},
        }
    )

    if expected_error:
        with pytest.raises(RuntimeError, match=expected_error):
            main.run(config)
        runtime_upstream.run_ppo.assert_not_called()
        remote.assert_not_called()
    else:
        main.run(config)
        runtime_upstream.run_ppo.assert_called_once_with(config, task_runner_class=runner)
        adapter.SpecoTaskRunner().run(config)
        delegated.assert_called_once_with(config)


def test_runner_probe_propagates_missing_transitive_dependency(upstream, monkeypatch):
    missing = ModuleNotFoundError("missing dependency", name="broken_dependency")
    monkeypatch.setattr(
        compat, "importlib", SimpleNamespace(import_module=Mock(side_effect=missing))
    )
    with pytest.raises(ModuleNotFoundError) as err:
        compat.resolve_task_runner_api(upstream)
    assert err.value is missing


@pytest.mark.parametrize(
    ("version", "revision", "expected"),
    [
        ("0.8.0", "release/v0.9.0", "0.8.0"),
        ("0.9.0.dev0", "release/v0.8.0", "0.9.0"),
        (None, "release/v0.9.0", "0.9.0"),
    ],
)
def test_imported_release_selects_api_contract(
    monkeypatch, version, revision, expected
):
    monkeypatch.setattr(compat, "_read_imported_verl_version", lambda: version)
    monkeypatch.setattr(compat, "_read_distribution_vcs_info", lambda: (None, revision))
    check = Mock(return_value=())
    monkeypatch.setattr(compat, "_missing_required_api", check)
    assert compat.resolve_verl_compatibility().supported
    check.assert_called_once_with(expected, runs_v1=False)


@pytest.mark.parametrize("mode", ["sync", " SYNC "])
def test_v1_sync_api_checks_how_driver_calls_methods(upstream, monkeypatch, mode):
    class Trainer:
        @classmethod
        def init(cls, optional=None):
            pass

        def fit(self, *, manager):
            pass

        def close_dataloaders(self):
            pass

    name = "verl.trainer.ppo.v1"
    _module(monkeypatch, name, PPOTrainerSync=Trainer)
    monkeypatch.setitem(
        compat.REQUIRED_VERL_API_BY_RELEASE,
        compat.V1_VERSION_RANGE,
        ((name, ("PPOTrainerSync",)),),
    )
    assert compat._missing_required_api(compat.V1_VERSION_RANGE) == ()

    config = OmegaConf.load(Path(main.__file__).parent / "config" / "speco_base.yaml")
    config.actor_rollout_ref.rollout.drafter.enable = True
    OmegaConf.update(config, "trainer.v1.trainer_mode", mode, force_add=True)
    upstream.run_ppo = Mock()
    with pytest.raises(ValueError, match=r"PPOTrainerSync\.fit"):
        main.run(config)
    upstream.run_ppo.assert_not_called()
    sys.modules["ray"].remote.assert_not_called()

    Trainer.fit = staticmethod(lambda renamed, optional=None: None)
    del Trainer.close_dataloaders
    compat.validate_v1_sync_trainer_api()


@pytest.mark.parametrize(
    ("api", "use_v1", "mode", "expected"),
    [
        ("0.8", True, "sync", "0.8 verl runner layout"),
        ("0.9", False, "sync", "trainer.use_v1=true"),
        ("0.9", True, "separate_async", "trainer_mode=sync"),
    ],
)
def test_specopd_runner_preflight_does_not_start_ray(
    upstream, monkeypatch, api, use_v1, mode, expected
):
    if api == "0.8":
        upstream.TaskRunner = type("LegacyRunner", (), {})
    else:
        _module(monkeypatch, "verl.trainer.main_ppo_v0", BaseTaskRunner=object)
    config = OmegaConf.load(Path(main.__file__).parent / "config" / "speco_base.yaml")
    OmegaConf.update(config, "trainer.use_v1", use_v1, force_add=True)
    OmegaConf.update(config, "trainer.v1.trainer_mode", mode, force_add=True)
    drafter = config.actor_rollout_ref.rollout.drafter
    drafter.enable = drafter.enable_drafter_training = True
    drafter.training.specopd.enable = True
    upstream.run_ppo = Mock()
    with pytest.raises(ValueError, match=expected):
        main.run(config)
    upstream.run_ppo.assert_not_called()
    sys.modules["ray"].remote.assert_not_called()


@pytest.mark.parametrize(
    ("version", "specopd", "accepted"),
    [
        ("0.9.0", True, True),
        ("0.9.0.dev0+local", True, True),
        ("0.10.0.dev", True, False),
        ("0.10.0.dev", False, True),
        ("0.9.1", True, False),
        ("invalid", True, False),
        (None, True, False),
    ],
)
def test_specopd_checks_installed_release_with_v0_shim(
    runtime_upstream, monkeypatch, version, specopd, accepted
):
    _module(monkeypatch, "verl.trainer.main_ppo_v0", TaskRunner=object())
    monkeypatch.setattr(sys.modules["verl"], "__version__", version, raising=False)
    # A stale editable-install revision cannot establish the running release.
    monkeypatch.setattr(
        compat, "_read_distribution_vcs_info", lambda: (None, "release/v0.9.0")
    )
    monkeypatch.setattr(compat, "metadata", SimpleNamespace(version=lambda _: None))
    monkeypatch.delenv(compat.STRICT_COMPAT_ENV, raising=False)
    monkeypatch.setattr(compat, "_missing_required_api", lambda *args, **kwargs: ())
    monkeypatch.setattr(compat, "validate_v1_sync_trainer_api", Mock())
    adapter = _load_runner(monkeypatch)
    assert adapter._VERL_TASK_RUNNER_API == "0.9"
    monkeypatch.setattr(adapter, "_install_vllm_import_compat_for_task_runner", Mock())
    delegated = Mock()
    monkeypatch.setattr(adapter.SpecoTaskRunner, "_run_with_v1_trainer", delegated)
    runtime_upstream.run_ppo = Mock()
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "actor_rollout_ref": {
                "model": {"use_remove_padding": False},
                "rollout": {
                    "name": "vllm",
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "speculative_algorithm": "DSPARK",
                        "training": {"specopd": {"enable": specopd}},
                    },
                },
            },
        }
    )

    if accepted:
        main.run(config)
        runtime_upstream.run_ppo.assert_called_once()
        adapter.SpecoTaskRunner().run(config)
        delegated.assert_called_once_with(config)
    else:
        with pytest.raises(ValueError, match=r"SpecOPD requires verl release/v0\.9\.0"):
            main.run(config)
        runtime_upstream.run_ppo.assert_not_called()
        sys.modules["ray"].remote.assert_not_called()
        with pytest.raises(ValueError, match=r"SpecOPD requires verl release/v0\.9\.0"):
            adapter.SpecoTaskRunner().run(config)
        delegated.assert_not_called()
