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
"""Hydra entrypoint for SPECO training.

When speculative drafting is disabled, SPECO falls through to verl's native
``run_ppo`` so the actor -> rollout weight-sync path matches upstream verl
exactly.  SPECO's runtime bridge, weight-sync compat extension and trainer are
only imported when a drafter is enabled, keeping the no-drafter reward
distribution aligned with verl.
"""

import inspect
import json
import logging
import os

import hydra

logger = logging.getLogger(__name__)


def drafter_diagnostic_env() -> dict[str, str]:
    """Explicitly propagate opt-in diagnostics to the Ray actor tree."""
    return {
        name: os.environ[name]
        for name in (
            "SPECO_CAPTURE_DIAGNOSTICS",
            "SPECO_CAPTURE_RUN_ID",
            "SPECO_CAPTURE_GPU_FILTER",
            "SPECO_CAPTURE_EXPORT_ROOT",
            "SPECO_CAPTURE_PACK_CHUNKS",
            "SPECO_REFERENCE_CHUNK_MAX_BYTES",
            "SPECO_REFERENCE_MAX_BYTES",
            "SPECO_CAPTURE_EXPORT_MAX_BYTES",
            "SPECO_CAPTURE_EXPORT_MAX_PENDING",
            "SPECO_REFERENCE_SAMPLE_BYTES",
            "SPECO_REFERENCE_PREFETCH_MAX_BYTES",
            "SPECO_REFERENCE_PREFETCH_CAPACITY",
            "SPECO_ASYNC_HEAD_STORAGE",
            "SPECO_ASYNC_HEAD_MAX_BYTES",
            "SPECO_ASYNC_HEAD_WRITE_MAX_BYTES",
            "SPECO_CAPTURE_GPU_TIMING_STRIDE",
            "SPECO_CAPTURE_V2_REPORT_EVERY",
            "SPECO_CAPTURE_VERIFY_TRANSPORT",
            "SPECO_CAPTURE_STAGE_NUMPY",
            "SPECO_CAPTURE_DIAGNOSTICS_DETAIL",
            "VERL_DRAFTER_MEMORY_DIAGNOSTICS",
            "VERL_DRAFTER_KEEP_HOT_TRIM_CACHE",
            "VERL_SPECO_PHASE_TIMING",
            "VERL_SPECO_DIAGNOSTIC_PAUSE_EMPTY_IDLE_POLL",
            "VERL_SPECO_DIAGNOSTIC_GPU_FIRST_STEPS",
            "VERL_SPECO_DIAGNOSTIC_IDLE_REJECTIONS",
            "VERL_SPECO_DIAGNOSTIC_ROLLOUT_PERF",
        )
        if name in os.environ
    }


def _config_get(config, *path, default=None):
    """Read a nested config value from OmegaConf or plain namespaces."""

    node = config
    for key in path:
        if node is None:
            return default
        if hasattr(node, "get"):
            node = node.get(key, None)
        else:
            node = getattr(node, key, None)
    return default if node is None else node


def configure_reference_run(config) -> None:
    """Give reference files a run-scoped shared root and a fresh ownership epoch."""
    from verl_speco.trainer.v1.training_config import rollout_reference_enabled

    training = _config_get(
        config, "actor_rollout_ref", "rollout", "drafter", "training", default={}
    )
    if not rollout_reference_enabled(training):
        return
    import uuid
    from pathlib import Path

    root = os.environ.get("SPECO_CAPTURE_EXPORT_ROOT")
    if not root or not Path(root).is_absolute():
        raise ValueError(
            "Reference capture requires an absolute shared SPECO_CAPTURE_EXPORT_ROOT"
        )
    run_id = uuid.uuid4().hex
    run_root = Path(root) / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    (run_root / "run.json").write_text(json.dumps({"run_id": run_id}))
    os.environ["SPECO_CAPTURE_RUN_ID"] = run_id
    os.environ["SPECO_CAPTURE_EXPORT_ROOT"] = str(run_root)
    print(
        f"[rollout reference] event=run run_id={run_id} export_root={run_root}",
        flush=True,
    )


def should_bypass_speco(config) -> bool:
    """Return whether the run should skip SPECO and use verl's native path.

    A run always bypasses SPECO when the drafter is disabled for both rollout
    and training, so the actor -> rollout weight-sync path matches upstream
    verl exactly.  Requesting drafter training without enabling rollout is
    rejected so the bypass never hides an inconsistent configuration.
    """

    rollout_enabled = bool(
        _config_get(
            config,
            "actor_rollout_ref",
            "rollout",
            "drafter",
            "enable",
            default=False,
        )
    )
    training_enabled = bool(
        _config_get(
            config,
            "actor_rollout_ref",
            "rollout",
            "drafter",
            "enable_drafter_training",
            default=False,
        )
    )
    if training_enabled and not rollout_enabled:
        raise ValueError("enable_drafter_training=true requires drafter.enable=true")

    return not rollout_enabled and not training_enabled


def _strip_speco_overlay_for_native_run(config) -> None:
    """Drop SPECO-only config keys so verl's native ``run_ppo`` accepts it.

    The bypass path hands the config to verl directly. verl instantiates its
    ``RolloutConfig`` from ``actor_rollout_ref.rollout`` and rejects the
    speco_base ``drafter`` overlay; the top-level ``speco`` block is also
    SPECO-only. Removing both keeps the native run free of SPECO config.
    """

    from omegaconf import OmegaConf, open_dict

    with open_dict(config):
        rollout = _config_get(config, "actor_rollout_ref", "rollout")
        if OmegaConf.is_config(rollout) and "drafter" in rollout:
            del rollout["drafter"]
        if OmegaConf.is_config(config) and "speco" in config:
            del config["speco"]


def configure_phase_diagnostic_runtime_env(config) -> None:
    """Keep opt-in Bubble/CUDA diagnostics visible in Ray's root env too.

    The actor-class override below is still needed for already running Ray
    clusters. Configuring both also survives upstream wrappers that replace
    class runtime options (for example a profiler runtime environment).
    """
    from omegaconf import OmegaConf

    for name in (
        "SPECO_CAPTURE_DIAGNOSTICS",
        "SPECO_CAPTURE_RUN_ID",
        "SPECO_CAPTURE_GPU_FILTER",
        "SPECO_CAPTURE_EXPORT_ROOT",
        "SPECO_CAPTURE_PACK_CHUNKS",
        "SPECO_REFERENCE_CHUNK_MAX_BYTES",
        "SPECO_REFERENCE_MAX_BYTES",
        "SPECO_CAPTURE_EXPORT_MAX_BYTES",
        "SPECO_CAPTURE_EXPORT_MAX_PENDING",
        "SPECO_REFERENCE_SAMPLE_BYTES",
        "SPECO_REFERENCE_PREFETCH_MAX_BYTES",
        "SPECO_REFERENCE_PREFETCH_CAPACITY",
        "SPECO_CAPTURE_GPU_TIMING_STRIDE",
        "SPECO_CAPTURE_V2_REPORT_EVERY",
        "SPECO_CAPTURE_VERIFY_TRANSPORT",
        "SPECO_CAPTURE_STAGE_NUMPY",
        "SPECO_CAPTURE_DIAGNOSTICS_DETAIL",
        "VERL_SPECO_DIAGNOSTIC_GPU_FIRST_STEPS",
        "VERL_SPECO_DIAGNOSTIC_IDLE_REJECTIONS",
        "VERL_SPECO_DIAGNOSTIC_ROLLOUT_PERF",
    ):
        if name in os.environ:
            OmegaConf.update(
                config,
                f"ray_kwargs.ray_init.runtime_env.env_vars.{name}",
                os.environ[name],
                force_add=True,
            )
    from verl_speco.utils.env import env_flag

    if (
        not env_flag("VERL_SPECO_PHASE_TIMING")
        or _config_get(
            config,
            "actor_rollout_ref",
            "rollout",
            "drafter",
            "training",
            "scheduler",
            "execution",
            "strategy",
            default="sync",
        )
        != "rollout_idle_worker"
        and _config_get(config, "trainer", "device", default="") != "cuda"
    ):
        return

    OmegaConf.update(
        config,
        "ray_kwargs.ray_init.runtime_env.env_vars.VERL_SPECO_PHASE_TIMING",
        os.environ["VERL_SPECO_PHASE_TIMING"],
        force_add=True,
    )
    ablation = os.environ.get("VERL_SPECO_DIAGNOSTIC_PAUSE_EMPTY_IDLE_POLL")
    if (
        ablation is not None
        and _config_get(
            config,
            "actor_rollout_ref",
            "rollout",
            "drafter",
            "training",
            "scheduler",
            "execution",
            "strategy",
            default="sync",
        )
        == "rollout_idle_worker"
    ):
        OmegaConf.update(
            config,
            "ray_kwargs.ray_init.runtime_env.env_vars.VERL_SPECO_DIAGNOSTIC_PAUSE_EMPTY_IDLE_POLL",
            ablation,
            force_add=True,
        )


def configure_drafter_runtime_env(config) -> dict[str, str]:
    """Give every Ray child the resolved drafter config before worker imports."""
    import json
    from omegaconf import OmegaConf
    from verl_speco.integration.drafter_config_env import SPECO_DRAFTER_CONFIG_ENV

    drafter = _config_get(config, "actor_rollout_ref", "rollout", "drafter")
    if not drafter or not drafter.get("enable", False):
        return {}
    payload = json.dumps(OmegaConf.to_container(drafter, resolve=True), sort_keys=True)
    OmegaConf.update(
        config,
        f"ray_kwargs.ray_init.runtime_env.env_vars.{SPECO_DRAFTER_CONFIG_ENV}",
        payload,
        force_add=True,
    )
    return {SPECO_DRAFTER_CONFIG_ENV: payload}


def configure_actor_presync_cache_runtime_env(config) -> dict[str, str]:
    """Forward an explicit trim setting to Ray, including prestarted clusters."""
    from omegaconf import OmegaConf

    name = "SPECO_ACTOR_PRESYNC_CACHE_TRIM"
    path = ("ray_kwargs", "ray_init", "runtime_env", "env_vars", name)
    value = _config_get(config, *path, default=os.getenv(name))
    if value is None:
        return {}

    value = str(value).strip().lower()
    if value in {"1", "true", "yes"}:
        value = "1"
    elif value in {"0", "false", "no"}:
        value = "0"
    else:
        raise ValueError(f"{name} expects 1/0, true/false, or yes/no")

    OmegaConf.update(config, ".".join(path), value, force_add=True)
    return {name: value}


def configure_compile_cache_runtime_env(config) -> dict[str, str]:
    """Forward explicit compiler cache paths; never choose or create a directory."""
    from omegaconf import OmegaConf

    configured = (
        _config_get(
            config, "ray_kwargs", "ray_init", "runtime_env", "env_vars", default={}
        )
        or {}
    )
    cache_env = {}
    for name in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
        value = configured.get(name) if name in configured else os.getenv(name)
        if value is not None:
            cache_env[name] = str(value)
            OmegaConf.update(
                config,
                f"ray_kwargs.ray_init.runtime_env.env_vars.{name}",
                str(value),
                force_add=True,
            )
    return cache_env


def _rl_insight_backend_supported() -> bool:
    """Return whether the installed verl can build the RL-Insight logger."""

    try:
        from verl.utils.tracking import RLInsightLogger, Tracking
    except Exception:  # noqa: BLE001 - any import failure means unsupported
        return False
    return RLInsightLogger is not None and "rl_insight" in getattr(
        Tracking, "supported_backend", ()
    )


def _rl_insight_config_payload(config) -> dict | None:
    """Return ``trainer.rl_insight`` as a JSON-safe mapping, if configured."""

    value = _config_get(config, "trainer", "rl_insight")
    if value is None:
        return None
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=True)
        else:
            value = dict(value)
    except Exception:  # noqa: BLE001 - malformed config is not fatal
        return None
    return value or None


def _forward_rl_insight_worker_env(config) -> None:
    """Forward RL-Insight metadata to Ray workers via the job runtime env.

    Ray worker processes (``SpecoWorker``) never build
    ``Tracking``/``RLInsightLogger``, and rl-insight keeps its
    ``project``/``experiment_name`` labels per process, so workers would
    otherwise emit worker metrics/traces without those labels (and, on
    multi-node clusters, without ``RL_INSIGHT_SERVER_URL`` at all). The trainer
    process learns the names from ``trainer.project_name`` /
    ``trainer.experiment_name``, the resolved monitoring overrides from
    ``trainer.rl_insight`` and the server URL from the environment; this pushes
    all of them into the Ray runtime env that upstream ``run_ppo`` merges
    before ``ray.init``. Existing environment values are never overridden.

    RL-Insight support is a capability of the installed verl release. Validate
    it here so a v0.8.x install fails with an actionable message instead of the
    upstream ``Tracking`` assertion.
    """

    trainer_logger = _config_get(config, "trainer", "logger", default=[])
    loggers = (
        [trainer_logger] if isinstance(trainer_logger, str) else (trainer_logger or [])
    )
    if "rl_insight" not in loggers:
        return
    if not _rl_insight_backend_supported():
        raise RuntimeError(
            "trainer.logger includes 'rl_insight', but the installed verl does "
            "not provide the RL-Insight backend. Install verl release/v0.9.0 "
            "(see REQUIRED_VERL.txt and README 'Online Monitoring with "
            "RL-Insight') before enabling this logger."
        )

    env_vars = {}
    project = _config_get(config, "trainer", "project_name")
    experiment = _config_get(config, "trainer", "experiment_name")
    if project:
        env_vars["VERL_RL_INSIGHT_PROJECT_NAME"] = str(project)
    if experiment:
        env_vars["VERL_RL_INSIGHT_EXPERIMENT_NAME"] = str(experiment)
    server_url = os.environ.get("RL_INSIGHT_SERVER_URL")
    if server_url:
        env_vars["RL_INSIGHT_SERVER_URL"] = server_url
    rl_insight_config = _rl_insight_config_payload(config)
    if rl_insight_config:
        from verl_speco.rl_insight_bridge import CONFIG_ENV

        env_vars[CONFIG_ENV] = json.dumps(rl_insight_config, sort_keys=True)
    if not env_vars:
        return

    for key, value in env_vars.items():
        os.environ.setdefault(key, value)

    try:
        from omegaconf import open_dict

        with open_dict(config):
            node = config
            for key in ("ray_kwargs", "ray_init", "runtime_env", "env_vars"):
                if key not in node or node[key] is None:
                    node[key] = {}
                node = node[key]
            for key, value in env_vars.items():
                if key not in node:
                    node[key] = value
    except Exception:
        # The config may be a read-only/plain namespace; the exported env vars
        # still cover single-node runs where Ray workers inherit the driver env.
        pass


def run(config) -> None:
    """Resolve SPECO/verl compatibility, device and the task-runner dispatch."""

    from omegaconf import OmegaConf
    from verl.trainer import main_ppo
    from verl.utils.device import auto_set_device

    from verl_speco.integration.compat import (
        check_compatible_verl,
        resolve_task_runner_api,
        validate_v1_sync_trainer_api,
    )

    auto_set_device(config)
    migrate_legacy_reward_impl = getattr(main_ppo, "migrate_legacy_reward_impl", None)
    if migrate_legacy_reward_impl is not None:
        # Present in verl 0.8 and intentionally removed from the 0.9 legacy
        # runner.  Apply it only where upstream still defines the migration.
        config = migrate_legacy_reward_impl(config)

    bypass = should_bypass_speco(config)
    # An explicit native V1 recipe does not need an importable V0 shim.
    use_v1 = _config_get(config, "trainer", "use_v1", default=False)
    native_v1 = (
        bypass and use_v1 and getattr(main_ppo, "TaskRunnerV1", None) is not None
    )
    if not bypass:
        check_compatible_verl()
    runner_api = None if native_v1 else resolve_task_runner_api(main_ppo)
    v1_only = runner_api == "v1-only"
    runs_v1 = native_v1 or v1_only or (runner_api == "0.9" and use_v1)
    if not bypass:
        from verl_speco.specopd_config import validate_specopd_runner

        validate_specopd_runner(config, runner_api)
    if native_v1 or v1_only:
        if not bypass:
            from verl_speco.trainer.v1.training_config import (
                validate_v1_training_config,
            )

            validate_v1_training_config(config)

        # Older recipes explicitly disable both. run_ppo reads the queue flag
        # while building the Ray environment, before the task runner starts.
        if _config_get(config, "trainer", "use_v1") is False or (
            _config_get(config, "transfer_queue", "enable") is False
        ):
            logger.warning(
                "Enabling trainer.use_v1 and transfer_queue.enable before Ray initialization for the V1 runner"
            )
        OmegaConf.update(config, "trainer.use_v1", True, force_add=True)
        OmegaConf.update(config, "transfer_queue.enable", True, force_add=True)

    if runs_v1 and _config_get(config, "transfer_queue", "enable"):
        # verl 0.9 writes this key directly into the Ray runtime environment.
        # Declare it before run_ppo so the write is valid under OmegaConf struct mode.
        env_path = "ray_kwargs.ray_init.runtime_env.env_vars"
        env_vars = OmegaConf.select(config, env_path) or {}
        if "TRANSFER_QUEUE_ENABLE" not in env_vars:
            OmegaConf.update(
                config, f"{env_path}.TRANSFER_QUEUE_ENABLE", "1", force_add=True
            )

    if bypass:
        # Native verl path: keep SPECO runtime/compat patches unloaded so the
        # actor -> rollout weight sync matches verl exactly.  verl selects its
        # own TaskRunner (legacy on 0.8, legacy or V1 on 0.9).
        _strip_speco_overlay_for_native_run(config)
        runner_parameter = inspect.signature(main_ppo.run_ppo).parameters.get(
            "task_runner_class"
        )
        if (
            runner_parameter is not None
            and runner_parameter.default is inspect.Parameter.empty
        ):
            # Newer verl releases require the native runner explicitly, just
            # as their own main() entrypoint selects it from trainer.use_v1.
            if _config_get(config, "trainer", "use_v1", default=False):
                task_runner_class = main_ppo.TaskRunnerV1
            else:
                from verl.trainer.main_ppo_v0 import TaskRunner

                task_runner_class = TaskRunner
            main_ppo.run_ppo(config, task_runner_class=task_runner_class)
        else:
            main_ppo.run_ppo(config)
        return

    if runs_v1:
        from verl_speco.trainer.v1.factory import normalize_v1_trainer_mode

        trainer_mode = str(
            _config_get(config, "trainer", "v1", "trainer_mode", default="sync")
        )
        if normalize_v1_trainer_mode(trainer_mode) == "sync":
            validate_v1_sync_trainer_api()

    actor_trim_env = configure_actor_presync_cache_runtime_env(config)
    if actor_trim_env.get("SPECO_ACTOR_PRESYNC_CACHE_TRIM") == "1":
        strategy = _config_get(config, "actor_rollout_ref", "actor", "strategy")
        if str(strategy).strip().lower() != "megatron":
            raise ValueError(
                "SPECO Actor presync cache trim requires actor_rollout_ref.actor.strategy=megatron"
            )

    import ray

    from verl_speco.integration.task_runner import (
        SpecoTaskRunner,
        validate_legacy_task_runner_api,
    )

    if not runs_v1:
        validate_legacy_task_runner_api()
    _forward_rl_insight_worker_env(config)
    configure_reference_run(config)
    configure_phase_diagnostic_runtime_env(config)
    runner = ray.remote(num_cpus=1)(SpecoTaskRunner)
    diagnostic_env = {
        **configure_drafter_runtime_env(config),
        **configure_compile_cache_runtime_env(config),
        **actor_trim_env,
        **drafter_diagnostic_env(),
    }
    if diagnostic_env:
        runner = runner.options(runtime_env={"env_vars": diagnostic_env})
    main_ppo.run_ppo(config, task_runner_class=runner)


@hydra.main(config_path="config", config_name="speco_trainer", version_base=None)
def main(config):
    run(config)


if __name__ == "__main__":
    main()
