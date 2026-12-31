# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Pull bounded worker snapshots once per trainer reporting boundary."""

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from verl_speco.integration.speculation_diagnostics import (
    publication_metrics,
    snapshot_metrics,
)
from verl_speco.speculation.capabilities import ASYNC_MODES
from verl_speco.speculation.config import WorkloadConfig
from verl_speco.speculation.controller import SpeculationController
from verl_speco.speculation.publication import PublicationError

logger = logging.getLogger(__name__)


def _ensure_visible_warning_logger(target: logging.Logger) -> None:
    """Keep feedback warnings visible even if parent loggers are suppressed."""
    level = target.level
    target.disabled = False
    target.setLevel(level if 0 < level < logging.WARNING else logging.WARNING)
    if not any(
        getattr(handler, "_speco_feedback_handler", False)
        for handler in target.handlers
    ):
        handler = logging.StreamHandler()
        handler._speco_feedback_handler = True  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter("%(levelname)s:%(asctime)s:%(message)s"))
        target.addHandler(handler)
    target.propagate = False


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


def collect_feedback(
    trainer, step, gen_s=None, *, step_s=None, gen_unit=None, tail_s=None
):
    config = getattr(trainer, "config", None)
    if config is None:
        return {}
    try:
        mode = str(
            ((config.get("trainer") or {}).get("v1") or {}).get("trainer_mode", "sync")
        ).lower()
        asynchronous = mode in ASYNC_MODES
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
            _ensure_visible_warning_logger(
                logging.getLogger("verl_speco.speculation.controller")
            )
            _ensure_visible_warning_logger(
                logging.getLogger("verl_speco.speculation.publication")
            )
        if getattr(trainer, "_speco_feedback_step", None) == step:
            return {}
        async_pub = None
        if asynchronous and controller.publisher is not None:
            from .async_publication import AsyncPublication

            async_pub = getattr(trainer, "_speco_async_publication", None)
            if async_pub is None:
                async_pub = trainer._speco_async_publication = AsyncPublication(
                    controller.config.optimizer
                )
        routes = {}
        servers = []

        def publish_async(missed=0):
            if async_pub is None:
                return {}
            try:
                return async_pub.advance(
                    int(step),
                    getattr(trainer, "total_training_steps", None),
                    controller.optimizer,
                    routes,
                    servers,
                    missed=missed,
                )
            except Exception as exc:
                raise PublicationError("V1 asynchronous K publication failed") from exc

        managers = ("llm_server_manager", "standalone_server_manager")
        if mode == "separate_async":
            managers = ("standalone_server_manager",)
        elif mode == "colocate_async":
            managers = ("llm_server_manager",)
        for name in managers:
            manager = getattr(trainer, name, None)
            servers.extend(getattr(manager, "server_handles", ()) or ())
        if not servers:
            if controller.publisher and controller.publisher.trial:
                raise PublicationError("Lost the serving engine during a K trial")
            if controller.publisher or asynchronous:
                return {
                    "speculation_optimizer/skip_reason/no_server": 1,
                    **publish_async(),
                }
            return {}
        from .speculation_adapter import VLLMSpeculationAdapter

        trainer._speco_feedback_step = step
        source_step = step
        try:
            adapter = VLLMSpeculationAdapter()
            if asynchronous:
                # Keep at most one in-flight collection. Never block a V1 training
                # step on a busy rollout for the synchronous RPC timeout.
                import ray

                pending = getattr(trainer, "_speco_pending_feedback", None)
                if pending is None:
                    pending = (
                        step,
                        adapter.request_snapshots(servers, controller.state.cursors),
                        servers,
                    )
                    trainer._speco_pending_feedback = pending
                source_step, refs, servers = pending
                _, waiting = ray.wait(refs, num_returns=len(refs), timeout=0.05)
                if waiting:
                    return {"spec_decode/snapshot_pending": 1, **publish_async()}
                trainer._speco_pending_feedback = None
                windows = adapter.read_snapshots(refs, routes)
            else:
                windows = adapter.snapshots(servers, controller.state.cursors)
        except PublicationError:
            raise
        except Exception:
            _ensure_visible_warning_logger(logger)
            if asynchronous:
                routes.clear()
                trainer._speco_pending_feedback = None
                logger.warning("Async speculation feedback failed", exc_info=True)
                return {
                    "speculation_optimizer/skip_reason/snapshot_error": 1,
                    **publish_async(),
                }
            if not controller.publisher:
                raise
            if not controller.publisher.trial:
                logger.warning(
                    "[SpeculationPublisher] step=%s skipped=snapshot_error",
                    step,
                    exc_info=True,
                )
                return {"speculation_optimizer/skip_reason/snapshot_error": 1}
            logger.warning(
                "Missing K feedback; checking publication state", exc_info=True
            )
            windows = []
        warmup = (
            controller.optimizer is not None
            and 0 < int(source_step) <= controller.config.optimizer.warmup_steps
        )
        if controller.optimizer is not None:
            controller.optimizer.require_timings = (
                not asynchronous and controller.publisher is not None
            )
            controller.optimizer.step_s = None if asynchronous else step_s
            controller.optimizer.gen_s = None if asynchronous else gen_s
            controller.optimizer.gen_unit = None if asynchronous else gen_unit
            controller.optimizer.tail_s = None if asynchronous else tail_s
        metrics = controller.observe(windows, warmup=warmup)
        if asynchronous and metrics:
            metrics["spec_decode/snapshot_step"] = int(source_step)
            if controller.optimizer is not None and async_pub is None:
                metrics["speculation_optimizer/recommend_only"] = 1
        if metrics and controller.config.adaptive_verification:
            training = (
                ((config.get("actor_rollout_ref") or {}).get("rollout") or {}).get(
                    "drafter"
                )
                or {}
            ).get("training") or {}
            if "dspark_confidence_loss_alpha" in training:
                metrics["spec_decode/confidence_loss_enabled"] = int(
                    float(training["dspark_confidence_loss_alpha"] or 0) > 0
                )
        if (
            metrics
            and controller.optimizer is not None
            and not warmup
            and not metrics.get("spec_decode/missed_windows")
            and controller.config.optimizer.save_json
        ):
            directory = (config.get("trainer") or {}).get("default_local_dir")
            if directory:
                try:
                    _write_recommendations(
                        directory, source_step, controller.optimizer.recommendations
                    )
                except (OSError, TypeError, ValueError):
                    _ensure_visible_warning_logger(logger)
                    logger.warning(
                        "Unable to write K recommendation report", exc_info=True
                    )
        if controller.publisher is not None and warmup:
            metrics["speculation_optimizer/skip_reason/warmup"] = 1
        if controller.publisher is not None and not warmup:
            if async_pub is not None:
                if not metrics:
                    routes.clear()
                metrics.update(
                    publish_async(metrics.get("spec_decode/missed_windows", 0))
                )
            elif len(servers) == 1 and mode == "sync":
                import ray

                def apply(request):
                    reply = ray.get(
                        servers[0].speco_publish_schedule.remote(request), timeout=30
                    )
                    metrics.update(publication_metrics(reply, request["rollback"]))
                    return reply

                last = getattr(trainer, "total_training_steps", None)
                remaining = last - step if isinstance(last, int) and last > 0 else None
                metrics.update(
                    controller.publisher.advance(
                        int(step),
                        controller.optimizer,
                        apply,
                        total_steps=last,
                        missed_windows=metrics.get("spec_decode/missed_windows", 0),
                        fresh=bool(metrics)
                        and not metrics.get("spec_decode/missed_windows"),
                        final=remaining is not None
                        and (
                            remaining <= 0
                            or (
                                not controller.config.optimizer.adaptive_intervals
                                and not controller.publisher.trial
                                and remaining < controller.config.optimizer.trial_steps
                            )
                        ),
                    )
                )
            elif controller.publisher.trial:
                raise PublicationError("Rollout topology changed during a K trial")
            else:
                metrics["speculation_optimizer/unsupported_topology"] = 1
                metrics["speculation_optimizer/skip_reason/unsupported_topology"] = 1
        if metrics:
            diagnostics = snapshot_metrics(windows)
            metrics.update(
                {
                    key: value
                    for key, value in diagnostics.items()
                    if controller.config.detailed_metrics
                    or key.endswith(("/graphs", "/snapshot_ms", "/gpu_query_ms"))
                }
            )
        if not asynchronous and gen_s and step_s and 0 < gen_s <= step_s < float("inf"):
            totals = getattr(trainer, "_speco_timing_totals", (0, 0.0, 0.0))
            count, gen_total, step_total = totals
            trainer._speco_timing_totals = (
                count + 1,
                gen_total + gen_s,
                step_total + step_s,
            )
            metrics.update(
                {
                    "speculation_optimizer/timed_steps": count + 1,
                    "speculation_optimizer/total_gen_s": gen_total + gen_s,
                    "speculation_optimizer/total_step_s": step_total + step_s,
                }
            )
        scheduler = getattr(trainer, "_drafter_scheduler", None)
        record = getattr(scheduler, "record_execution_feedback", None)
        if metrics and callable(record):
            record(step, metrics)
        return metrics
    except PublicationError:
        raise
    except Exception:
        _ensure_visible_warning_logger(logger)
        logger.warning(
            "[SpeculationFeedback] step=%s failed to collect speculation feedback",
            step,
            exc_info=True,
        )
        return {}
