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

"""Exercise native V1 startup against the verl 0.9 Ray runtime setup."""

from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize("env_vars", [None, {"EXISTING": "kept"}])
def test_native_v1_transfer_queue_with_structured_runtime_env(monkeypatch, env_vars):
    pytest.importorskip("verl.trainer.main_ppo_v0")
    from verl.trainer import main_ppo

    from verl_speco import main

    runtime_env = {"working_dir": "/workspace"}
    if env_vars is not None:
        runtime_env["env_vars"] = env_vars
    config = OmegaConf.create(
        {
            "trainer": {"use_v1": True, "device": "cpu"},
            "transfer_queue": {"enable": False},
            "actor_rollout_ref": {
                "rollout": {"full_determinism": False, "drafter": {"enable": False}}
            },
            "reward": {"reward_model": {"enable": False, "rollout": {}}},
            "global_profiler": {"tool": None},
            "ray_kwargs": {"ray_init": {"runtime_env": runtime_env}},
        }
    )
    OmegaConf.set_struct(config, True)
    monkeypatch.setattr(main_ppo, "get_ppo_ray_runtime_env", lambda _: {})
    monkeypatch.setattr(main_ppo.ray, "is_initialized", lambda: False)
    ray_init = Mock()
    monkeypatch.setattr(main_ppo.ray, "init", ray_init)
    monkeypatch.setattr(main_ppo.ray, "get", Mock())
    native_runner = Mock()
    monkeypatch.setattr(main_ppo, "TaskRunnerV1", native_runner)

    main.run(config)

    forwarded = ray_init.call_args.kwargs["runtime_env"]
    assert forwarded["working_dir"] == "/workspace"
    assert forwarded["env_vars"] == {**(env_vars or {}), "TRANSFER_QUEUE_ENABLE": "1"}
    native_runner.remote.return_value.run.remote.assert_called_once_with(config)
