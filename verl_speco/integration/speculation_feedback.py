# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Pull bounded worker snapshots once per trainer reporting boundary."""

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from verl_speco.speculation.config import WorkloadConfig
from verl_speco.speculation.controller import SpeculationController
from verl_speco.speculation.publication import PublicationError

logger = logging.getLogger(__name__)


def _write_recommendations(directory, step, reports):
    """Atomically replace the trainer's latest read-only recommendation."""
    path = Path(directory) / "speculation_recommendations.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"step": int(step), "workers": reports}, indent=2, allow_nan=False
    )
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(payload.encode("utf-8"))
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def collect_feedback(trainer, step):
    config = getattr(trainer, "config", None)
    if config is None:
        return {}
    try:
        controller = getattr(trainer, "_speco_speculation_controller", None)
        if controller is None:
            from verl_speco.integration.vllm_runtime import (
                _drafter_config_from_config,
                _rollout_config_from_config,
            )

            rollout = _rollout_config_from_config(config) or {}
            if rollout.get("name") != "vllm":
                return {}
            drafter = _drafter_config_from_config(config)
            options = WorkloadConfig.from_drafter(drafter)
            if (
                not options.enabled
                or not options.metrics_interval
                or not drafter.get("enable")
                or str(drafter.get("speculative_algorithm", "")).upper() != "DSPARK"
            ):
                return {}
            controller = trainer._speco_speculation_controller = SpeculationController(
                options
            )
        if getattr(trainer, "_speco_feedback_step", None) == step:
            return {}
        servers = []
        for name in ("llm_server_manager", "standalone_server_manager"):
            manager = getattr(trainer, name, None)
            servers.extend(getattr(manager, "server_handles", ()) or ())
        if not servers:
            if controller.publisher and controller.publisher.trial:
                raise PublicationError("Lost the serving engine during a K trial")
            return {}
        from .speculation_adapter import VLLMSpeculationAdapter

        trainer._speco_feedback_step = step
        try:
            windows = VLLMSpeculationAdapter().snapshots(
                servers, controller.state.cursors
            )
        except Exception:
            if not controller.publisher or not controller.publisher.trial:
                raise
            logger.warning(
                "Trial feedback missing; checking rollback deadline", exc_info=True
            )
            windows = []
        metrics = controller.observe(windows)
        if (
            metrics
            and controller.optimizer is not None
            and controller.config.optimizer.save_json
        ):
            directory = (config.get("trainer") or {}).get("default_local_dir")
            if directory:
                try:
                    _write_recommendations(
                        directory, step, controller.optimizer.recommendations
                    )
                except (OSError, TypeError, ValueError):
                    logger.warning(
                        "Unable to write K recommendation report", exc_info=True
                    )
        if controller.publisher is not None:
            mode = ((config.get("trainer") or {}).get("v1") or {}).get(
                "trainer_mode", "sync"
            )
            if len(servers) == 1 and mode == "sync":
                import ray

                def apply(request):
                    return ray.get(
                        servers[0].speco_publish_schedule.remote(request), timeout=30
                    )

                last = getattr(trainer, "total_training_steps", None)
                remaining = last - step if isinstance(last, int) and last > 0 else None
                metrics.update(
                    controller.publisher.advance(
                        int(step),
                        controller.optimizer,
                        apply,
                        fresh=bool(metrics)
                        and not metrics.get("spec_decode/missed_windows"),
                        final=remaining is not None
                        and (
                            remaining <= 0
                            or (
                                not controller.publisher.trial
                                and remaining < controller.config.optimizer.trial_steps
                            )
                        ),
                    )
                )
            elif controller.publisher.trial:
                raise PublicationError("Rollout topology changed during a K trial")
            else:
                metrics["speculation_optimizer/unsupported_topology"] = 1
        scheduler = getattr(trainer, "_drafter_scheduler", None)
        record = getattr(scheduler, "record_execution_feedback", None)
        if metrics and callable(record):
            record(step, metrics)
        return metrics
    except PublicationError:
        raise
    except Exception:
        logger.warning("Could not collect speculation feedback", exc_info=True)
        return {}
