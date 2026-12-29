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
"""TaskRunner hook for the SPECO trainer."""

import json
import logging
import os
import socket
from pprint import pprint
from typing import TYPE_CHECKING

import ray
from omegaconf import OmegaConf, open_dict
from verl.trainer import main_ppo
from verl.trainer.ppo.utils import (
    need_critic,
    need_reference_policy,
)
from verl.utils.config import validate_config
from verl_speco.integration.compat import (
    check_compatible_verl,
    import_optional_verl_module,
    resolve_task_runner_api,
    uses_v1_task_runner,
)
from verl_speco.integration.drafter_config_env import (
    SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY,
    serialize_worker_drafter_config,
)
from verl_speco.integration.opd_cotrain import validate_sync_opd_cotrain_config

_VERL_TASK_RUNNER_API = resolve_task_runner_api(main_ppo)
if TYPE_CHECKING:
    from verl.trainer.main_ppo_v0 import BaseTaskRunner as _TaskRunnerBase
elif _VERL_TASK_RUNNER_API == "0.9":
    from verl.trainer import main_ppo_v0

    legacy_base = getattr(main_ppo_v0, "BaseTaskRunner", None)
    _TaskRunnerBase = legacy_base if isinstance(legacy_base, type) else object
elif _VERL_TASK_RUNNER_API == "0.8":
    from verl.trainer.main_ppo import TaskRunner as _TaskRunnerBase
else:
    # TaskRunnerV1 is already a Ray actor. Wrap the SpeCo driver exactly once.
    _TaskRunnerBase = object

logger = logging.getLogger(__name__)


def validate_legacy_task_runner_api() -> None:
    if _VERL_TASK_RUNNER_API not in {"0.8", "0.9"}:
        raise RuntimeError(
            "The legacy trainer requires a verl 0.8 or 0.9 legacy runner"
        )
    if _TaskRunnerBase is object:
        raise ImportError(
            "SpeCo requires verl.trainer.main_ppo_v0.BaseTaskRunner to extend the legacy runner"
        )


def _serialize_drafter_config(config):
    """Persist the worker's acceptance locator for later trainer initialization."""
    try:
        rollout = config.actor_rollout_ref.rollout
        drafter_config = rollout.drafter
        drafter = OmegaConf.to_container(drafter_config, resolve=True)
    except Exception:  # noqa: BLE001
        return ""
    if not isinstance(drafter, dict):
        return ""

    try:
        run_dir = config.trainer.default_local_dir
    except (AttributeError, KeyError, TypeError):
        run_dir = None
    sidecar_key = SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY
    if rollout.get("name") == "vllm":
        from verl_speco.integration.vllm_runtime import _vllm_acceptance_sidecar_enabled

        engine_config = (rollout.get("engine_kwargs") or {}).get("vllm") or {}
        explicit_dir = (engine_config.get("additional_config") or {}).get(sidecar_key)
        if not _vllm_acceptance_sidecar_enabled(drafter):
            drafter[sidecar_key] = None
        elif explicit_dir:
            drafter[sidecar_key] = explicit_dir
    serialized = serialize_worker_drafter_config(drafter, run_dir=run_dir)
    if run_dir:
        sidecar_dir = json.loads(serialized).get(sidecar_key)
        if sidecar_dir:
            with open_dict(drafter_config):
                drafter_config[sidecar_key] = sidecar_dir
    return serialized


def _unwrap_ray_remote_actor_class(worker_cls):
    return getattr(worker_cls, "__ray_actor_class__", worker_cls)


def _remotify_like_worker_mapping_value(role_worker_cls, wrapped_cls):
    if hasattr(role_worker_cls, "__ray_actor_class__"):
        return ray.remote(wrapped_cls)
    return wrapped_cls


def _drafter_rollout_enabled(config) -> bool:
    try:
        drafter = config.actor_rollout_ref.rollout.get("drafter")
    except (AttributeError, TypeError):
        return False
    if drafter is None:
        return False
    if hasattr(drafter, "get"):
        return bool(drafter.get("enable", False))
    return bool(getattr(drafter, "enable", False))


def _rollout_name(config):
    try:
        return config.actor_rollout_ref.rollout.get("name")
    except (AttributeError, TypeError):
        return None


def _install_vllm_import_compat_for_task_runner(config) -> bool:
    if _rollout_name(config) != "vllm":
        return False
    from verl_speco.integration.verl_npu_vllm_compat import (
        install_verl_npu_vllm_import_compat,
    )

    return install_verl_npu_vllm_import_compat()


class SpecoTaskRunner(_TaskRunnerBase):
    """Run SpeCo with the installed legacy or V1 PPO trainer."""

    def add_actor_rollout_worker(self, config):
        worker_cls, ray_worker_group_cls = super().add_actor_rollout_worker(config)
        if _rollout_name(config) != "vllm":
            return worker_cls, ray_worker_group_cls

        from verl_speco.integration.verl_npu_vllm_compat import (
            VerlNPUVLLMImportCompatMixin,
        )

        raw_worker_cls = _unwrap_ray_remote_actor_class(worker_cls)
        if issubclass(raw_worker_cls, VerlNPUVLLMImportCompatMixin):
            return worker_cls, ray_worker_group_cls

        wrapped_cls = type(
            f"SpecoVLLMCompat{raw_worker_cls.__name__}",
            (VerlNPUVLLMImportCompatMixin, raw_worker_cls),
            {
                "__module__": __name__,
                "__doc__": raw_worker_cls.__doc__,
            },
        )
        for role, role_worker_cls in list(self.role_worker_mapping.items()):
            raw_role_worker_cls = _unwrap_ray_remote_actor_class(role_worker_cls)
            if role_worker_cls is worker_cls or raw_role_worker_cls is raw_worker_cls:
                self.role_worker_mapping[role] = _remotify_like_worker_mapping_value(
                    role_worker_cls, wrapped_cls
                )
        logger.warning(
            "SPECO vLLM worker import compatibility enabled: %s", wrapped_cls.__name__
        )
        return _remotify_like_worker_mapping_value(
            worker_cls, wrapped_cls
        ), ray_worker_group_cls

    def add_speco_drafter_worker(self, config):
        """Return the external SPECO drafter worker class when online training is enabled."""
        from verl_speco.workers import SpecoWorker

        enable_drafter = bool(
            config.actor_rollout_ref.rollout.drafter.enable
            and config.actor_rollout_ref.rollout.drafter.enable_drafter_training
        )
        if not enable_drafter:
            return None
        return ray.remote(SpecoWorker)

    def _with_speco_rollout_publish_mixin(self, worker_cls, config):
        from verl_speco.integration.rollout_publish import DraftWeightPublishMixin

        enable_drafter = bool(config.actor_rollout_ref.rollout.drafter.enable)
        raw_worker_cls = _unwrap_ray_remote_actor_class(worker_cls)
        if not enable_drafter or issubclass(raw_worker_cls, DraftWeightPublishMixin):
            return worker_cls

        wrapped_cls = type(
            f"Speco{raw_worker_cls.__name__}",
            (DraftWeightPublishMixin, raw_worker_cls),
            {
                "__module__": __name__,
                "__doc__": raw_worker_cls.__doc__,
                "_speco_drafter_config_env": _serialize_drafter_config(config),
            },
        )
        for role, role_worker_cls in list(self.role_worker_mapping.items()):
            raw_role_worker_cls = _unwrap_ray_remote_actor_class(role_worker_cls)
            if role_worker_cls is worker_cls or raw_role_worker_cls is raw_worker_cls:
                self.role_worker_mapping[role] = _remotify_like_worker_mapping_value(
                    role_worker_cls, wrapped_cls
                )
        return _remotify_like_worker_mapping_value(worker_cls, wrapped_cls)

    def run(self, config):
        from verl_speco.specopd_config import validate_specopd_config

        if _VERL_TASK_RUNNER_API == "v1-only":
            from verl.utils.logging_utils import configure_verl_logging

            # Some downstream V1 runners predate verl's thread tuning helper.
            constants = import_optional_verl_module("verl.trainer.constants_ppo")
            get_core_count = getattr(constants, "available_physical_cores", None)
            if callable(get_core_count):
                import torch

                threads = get_core_count()
                os.environ["OMP_NUM_THREADS"] = str(threads)
                torch.set_num_threads(threads)
            configure_verl_logging()

        validate_specopd_config(config, runner_api=_VERL_TASK_RUNNER_API)
        validate_sync_opd_cotrain_config(config)
        trainer_config = getattr(config, "trainer", None)
        use_v1 = (
            trainer_config.get("use_v1", False)
            if hasattr(trainer_config, "get")
            else getattr(trainer_config, "use_v1", False)
        )
        runs_v1 = uses_v1_task_runner(_VERL_TASK_RUNNER_API, bool(use_v1))
        check_compatible_verl(runs_v1=runs_v1)
        if runs_v1:
            # Install this in the task-runner process before V1 creates its
            # LLMServerManager and Ray workers, just as the legacy path does.
            _install_vllm_import_compat_for_task_runner(config)
            return self._run_with_v1_trainer(config)
        if not _drafter_rollout_enabled(config):
            # The no-drafter path must reach verl through the entry-level bypass
            # in ``verl_speco.main`` so SPECO runtime/compat patches stay
            # unloaded.  Refuse here so accidental reuse of the SPECO runner can
            # never change the actor -> rollout weight-sync path.
            raise RuntimeError(
                "SpecoTaskRunner requires drafter.enable=true; "
                "use the native verl bypass path for a no-drafter run"
            )
        # Ray actors do not share imported modules. Install this in the task
        # runner process before LLMServerManager imports verl's vLLM adapter.
        _install_vllm_import_compat_for_task_runner(config)
        return self._run_with_speco_trainer(config)

    @staticmethod
    def _v1_agent_loop_config(config):
        """Return the upstream-facing V1 agent-loop config without SPECO extensions."""
        agent_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        rollout = agent_config.actor_rollout_ref.rollout
        if "drafter" in rollout:
            with open_dict(rollout):
                del rollout["drafter"]
        return agent_config

    def _run_with_v1_trainer(self, config):
        """Run SPECO through verl's native V1 TransferQueue trainer.

        V1 owns dataset construction, workers, replay-buffer sampling, and
        checkpoint lifecycle.  The SPECO adapter is selected by mode and does
        not replace the V1 agent-loop manager; this is important for a later
        Uni-Agent integration.
        """
        if _VERL_TASK_RUNNER_API == "0.8":
            raise RuntimeError("trainer.use_v1 requires a verl V1 trainer")

        import transfer_queue as tq
        from pprint import pprint

        from verl.trainer.ppo.v1 import AgentLoopManagerTQ
        from verl.utils.import_utils import load_class_from_fqn
        from verl_speco.integration.agent_loop_runtime import (
            install_agent_loop_runtime_patch,
            install_v1_agent_loop_worker_bridge,
        )
        from verl_speco.trainer.v1.factory import get_speco_v1_trainer_cls

        OmegaConf.resolve(config)
        mode = str(config.trainer.v1.get("trainer_mode", "sync"))
        trainer_cls = get_speco_v1_trainer_cls(mode)
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))

        logger.info("Initializing SPECO V1 TransferQueue")
        tq.init(config.transfer_queue)
        logger.info("Initialized SPECO V1 TransferQueue")
        succeeded = False
        trainer = None
        try:
            trainer = trainer_cls(config=config)
            trainer.init()
            manager_fqn = config.actor_rollout_ref.rollout.get("agent", {}).get(
                "agent_loop_manager_class"
            )
            manager_cls = (
                load_class_from_fqn(manager_fqn, "AgentLoopManager")
                if manager_fqn
                else AgentLoopManagerTQ
            )
            # V1 constructs agent-loop actors directly rather than through the
            # legacy trainer.  Install the request-context and drain bridge
            # before Ray snapshots their method table.
            if _drafter_rollout_enabled(config):
                install_agent_loop_runtime_patch()
                install_v1_agent_loop_worker_bridge(manager_cls)
            manager = manager_cls.create(
                config=self._v1_agent_loop_config(config),
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            logger.info(
                "SPECO V1 trainer=%s manager=%s",
                type(trainer).__name__,
                type(manager).__name__,
            )
            # Uni-Agent reports rollout failures through its replay buffer.
            check_rollout_errors = getattr(manager, "check_rollout_errors", None)
            replay_buffer = getattr(trainer, "replay_buffer", None)
            if callable(check_rollout_errors):
                if replay_buffer is None:
                    logger.warning(
                        "Unable to attach Uni-Agent rollout error hook: no replay buffer"
                    )
                else:
                    try:
                        replay_buffer.check_rollout_errors = check_rollout_errors
                        if replay_buffer.check_rollout_errors != check_rollout_errors:
                            raise AttributeError("hook assignment did not take effect")
                    except (AttributeError, TypeError) as exc:
                        raise RuntimeError(
                            "Unable to attach Uni-Agent rollout error hook to "
                            f"{type(replay_buffer).__qualname__}.check_rollout_errors"
                        ) from exc
            # Keep drafter activation and the first real async decode outside
            # trainer.fit(), so step 1 measures training work rather than lazy
            # runtime initialization. The warmup batch remains normal step-1
            # data in TransferQueue and is not regenerated or discarded.
            trainer.prepare_for_fit(manager)
            trainer.fit(manager)
            logger.info("Completed SPECO V1 trainer fit")
            succeeded = True
        finally:
            try:
                close_dataloaders = getattr(trainer, "close_dataloaders", None)
                if close_dataloaders is not None:
                    close_dataloaders()
            finally:
                try:
                    tracking = getattr(trainer, "logger", None)
                    if tracking is not None:
                        logger.info("Finishing SPECO V1 tracking")
                        tracking.finish(exit_code=0 if succeeded else 1)
                        logger.info("Finished SPECO V1 tracking")
                finally:
                    logger.info("Closing SPECO V1 TransferQueue")
                    tq.close()
                    logger.info("Closed SPECO V1 TransferQueue")

    def _run_with_speco_trainer(self, config):
        validate_legacy_task_runner_api()
        from verl.utils.dataset.rl_dataset import collate_fn

        from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

        if _VERL_TASK_RUNNER_API == "0.9":
            from verl.trainer.ppo.utils import create_rl_dataset, create_rl_sampler
            from verl.utils.config import omega_conf_to_dataclass
            from verl.workers.config import HFModelConfig
        else:
            from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler
            from verl.utils import hf_processor, hf_tokenizer
            from verl.utils.fs import copy_to_local

        print(f"SpecoTaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        actor_rollout_cls = self._with_speco_rollout_publish_mixin(
            actor_rollout_cls, config
        )
        self.add_critic_worker(config)
        speco_worker_cls = self.add_speco_drafter_worker(config)
        self.add_reward_model_resource_pool(config)
        self.add_teacher_model_resource_pool(config)
        self.add_ref_policy_worker(config, actor_rollout_cls)

        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        if _VERL_TASK_RUNNER_API == "0.9":
            model_config: HFModelConfig = omega_conf_to_dataclass(
                config.actor_rollout_ref.model
            )
            tokenizer = model_config.tokenizer
            processor = model_config.processor
        else:
            local_path = copy_to_local(
                config.actor_rollout_ref.model.path,
                use_shm=config.actor_rollout_ref.model.get("use_shm", False),
            )
            trust_remote_code = config.data.get("trust_remote_code", False)
            tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
            processor = hf_processor(
                local_path,
                trust_remote_code=trust_remote_code,
                use_fast=True,
            )

        resource_pool_manager = self.init_resource_pool_mgr(config)

        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        trainer = SpecoRayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            speco_worker_cls=speco_worker_cls,
        )

        trainer.init_workers()
        trainer.fit()
