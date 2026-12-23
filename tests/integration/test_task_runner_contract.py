# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Contracts for SPECO task-runner runtime payload transport."""

from __future__ import annotations

import json
import os

import pytest


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize("planner", ["random", "trace"])
def test_task_runner_rejects_incomplete_rar_before_backend_setup(backend, planner):
    pytest.importorskip("ray")
    pytest.importorskip("verl")
    from omegaconf import OmegaConf

    from verl_speco.integration.task_runner import SpecoTaskRunner

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "name": backend,
                    "drafter": {
                        "training": {
                            "rollout_feedback": {
                                "mode": "rar",
                                "anchor_planner": planner,
                            }
                        }
                    },
                }
            }
        }
    )
    # No runner initialization or backend resources should be necessary.
    with pytest.raises(ValueError, match="drafter.enable and rollout_feedback.capture=true"):
        SpecoTaskRunner.run(None, config)


def test_worker_drafter_payload_keeps_generated_acceptance_sidecar(monkeypatch):
    pytest.importorskip("ray")
    pytest.importorskip("verl")
    from omegaconf import OmegaConf

    from verl_speco.integration.drafter_config_env import SPECO_DRAFTER_CONFIG_ENV
    from verl_speco.integration.task_runner import _serialize_drafter_config

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {"enable": True, "model_path": "/models/drafter"}
                }
            }
        }
    )
    monkeypatch.setenv(
        SPECO_DRAFTER_CONFIG_ENV,
        json.dumps(
            {
                "enable": True,
                "_speco_acceptance_stats_dir": "/tmp/run/.spec_decode_stats/run-x",
            }
        ),
    )

    payload = json.loads(_serialize_drafter_config(config))

    assert payload["model_path"] == "/models/drafter"
    assert payload["_speco_acceptance_stats_dir"] == "/tmp/run/.spec_decode_stats/run-x"


@pytest.mark.parametrize("sidecar_mode", ["generated", "explicit", "disabled"])
def test_legacy_worker_and_vllm_runtime_use_the_same_acceptance_sidecar(
    monkeypatch, tmp_path, sidecar_mode
):
    pytest.importorskip("ray")
    pytest.importorskip("verl")
    from omegaconf import OmegaConf

    from verl_speco.integration.drafter_config_env import SPECO_DRAFTER_CONFIG_ENV
    from verl_speco.integration.task_runner import _serialize_drafter_config
    from verl_speco.integration import vllm_runtime

    key = vllm_runtime.SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY
    explicit = str(tmp_path / "acceptance") if sidecar_mode == "explicit" else None
    config = OmegaConf.create(
        {
            "trainer": {"default_local_dir": str(tmp_path)},
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "drafter": {
                        "enable": True,
                        "speculative_algorithm": "EAGLE3",
                        "model_path": "/models/drafter",
                        "rollout": {"spec_steps": 3},
                        "vllm": {
                            "acceptance_sidecar_enabled": sidecar_mode != "disabled"
                        },
                    },
                    "engine_kwargs": {"vllm": {"additional_config": {key: explicit}}},
                }
            },
        }
    )
    OmegaConf.set_struct(config, True)
    monkeypatch.setenv(SPECO_DRAFTER_CONFIG_ENV, json.dumps({"enable": True}))
    monkeypatch.setattr(
        vllm_runtime, "install_upstream_vllm_runtime_bridge", lambda: True
    )

    payload = json.loads(_serialize_drafter_config(config))
    vllm_runtime.configure_vllm_runtime_from_config(config)
    persisted = json.loads(os.environ[SPECO_DRAFTER_CONFIG_ENV])

    sidecar_dir = payload[key]
    assert (
        sidecar_dir == persisted[key] == config.actor_rollout_ref.rollout.drafter[key]
    )
    if sidecar_mode == "generated":
        assert sidecar_dir.startswith(str(tmp_path / ".spec_decode_stats"))
        assert "/run-" in sidecar_dir.replace("\\", "/")
    else:
        assert sidecar_dir == explicit
