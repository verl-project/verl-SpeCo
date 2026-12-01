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
"""Exercise the installed V1-only runtime on a CPU runner."""

import os
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("SPECO_REQUIRE_V1_ONLY") != "1", reason="requires pinned V1-only verl"
)


@pytest.mark.parametrize("name", ["speco_trainer", "speco_v1_trainer"])
def test_real_v1_sync_config_and_shared_hooks(name, monkeypatch):
    from hydra import compose, initialize_config_dir
    from verl.trainer import main_ppo
    from verl.trainer.ppo.v1 import PPOTrainerSync
    from verl_speco import main
    from verl_speco.integration import task_runner, verl_npu_vllm_compat
    from verl_speco.trainer.v1.factory import get_speco_v1_trainer_cls

    with initialize_config_dir(
        config_dir=str(Path(main.__file__).parent / "config"), version_base=None
    ):
        cfg = compose(
            config_name=name,
            overrides=[
                "actor_rollout_ref.rollout.name=vllm",
                "actor_rollout_ref.rollout.drafter.enable=true",
                "actor_rollout_ref.rollout.drafter.enable_drafter_training=true",
                "actor_rollout_ref.rollout.drafter.training.collect_hidden_states_from_old_logprob=true",
                "algorithm.adv_estimator=grpo",
            ],
        )

    reached = []

    def inspect_before_ray(config, task_runner_class):
        assert task_runner._VERL_TASK_RUNNER_API == "v1-only"
        assert not verl_npu_vllm_compat._needs_legacy_fused_moe_guard()
        assert callable(task_runner_class.remote)
        assert config.trainer.use_v1 and config.transfer_queue.enable
        cls = get_speco_v1_trainer_cls("sync")
        assert issubclass(cls, PPOTrainerSync)
        trainer = cls(config=config)
        assert trainer.trainer_mode == "sync"
        # The V1 mixin binds the actual legacy hook module on demand.
        worker_group = object()
        trainer.drafter_wg = worker_group
        assert trainer._require_speco_worker_group() is worker_group
        trainer._speco_validate_v1_training_config(config)
        trainer.close_dataloaders()
        reached.append(True)

    monkeypatch.setattr(main_ppo, "run_ppo", inspect_before_ray)
    main.run(cfg)
    assert reached == [True]


@pytest.mark.parametrize("structured", [False, True])
def test_owner_and_target_sync_routing(structured):
    from verl.single_controller.base.worker import CollectInfo, DispatchInfo
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    ranks = [0, 0, 1, 1, 2, 2]
    mask = [True, False, True, False, False, False]
    dispatch = (
        [DispatchInfo(dp_rank=n, is_mp_src=i % 2 == 0) for i, n in enumerate(ranks)]
        if structured
        else ranks
    )
    collect = [CollectInfo(is_collect=v) for v in mask] if structured else mask
    trainer = object.__new__(SpecoRayPPOTrainer)
    trainer.global_steps = 5
    trainer.drafter_wg = SimpleNamespace(
        _dispatch_info={},
        _collect_info={},
        _query_dispatch_info=lambda _: dispatch,
        _query_collect_info=lambda _: collect,
    )
    assert trainer._speco_dispatch_bucket_count() == 3
    assert trainer._speco_owner_bucket_count() == 2
    assert trainer._speco_owner_route_collect_mask() == mask
    payload = {"weight": "tensor"}
    assert trainer._speco_build_drafter_target_lm_head_sync_args(payload) == (
        [payload] * 3,
        [5] * 3,
        3,
    )
    assert trainer.drafter_wg._dispatch_info["drafter_owner_route"] is dispatch
    assert trainer.drafter_wg._collect_info["drafter_owner_route"] is collect


def test_v1_hooks_load_with_empty_legacy_trainer_shim(monkeypatch):
    name = "verl.trainer.ppo.ray_trainer"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    import verl_speco.trainer.speco_ray_trainer as shared

    namespace = runpy.run_path(shared.__file__)
    cls = namespace["SpecoRayPPOTrainer"]
    # Constructing the upstream legacy base would produce an unusable trainer.
    with pytest.raises(RuntimeError, match="Legacy SpeCo training requires"):
        cls.__bases__[0]()


def test_sft_worker_initialization_reads_structured_owner_ranks(monkeypatch):
    from verl.single_controller import ray as ray_controller
    from verl.single_controller.base.worker import DispatchInfo
    from verl_speco.trainer.speco_sft_trainer import SpecoRaySFTRayTrainer

    group = Mock(world_size=4)
    group._query_dispatch_info.return_value = [
        DispatchInfo(dp_rank=i // 2, is_mp_src=i % 2 == 0) for i in range(4)
    ]
    monkeypatch.setattr(ray_controller, "RayWorkerGroup", Mock(return_value=group))
    monkeypatch.setattr(ray_controller, "RayClassWithInitArgs", Mock())
    trainer = object.__new__(SpecoRaySFTRayTrainer)
    trainer.speco_worker_cls = object
    trainer.device_name = "cpu"
    trainer.config = {}
    trainer._speco_actor_resource_pool = Mock()
    trainer._speco_init_worker_group()
    group.init_model.assert_called_once_with()
    group._query_dispatch_info.assert_called_once_with("drafter_owner_route")
    assert trainer._speco_owner_count_cache == 2
