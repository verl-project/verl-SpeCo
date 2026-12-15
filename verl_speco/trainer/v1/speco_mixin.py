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

"""Thin lifecycle integration for the verl V1 PPO trainers."""

from __future__ import annotations

import inspect
import json
import logging
import os
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
import tempfile
import time
from dataclasses import replace
from typing import Any, cast

from verl_speco.trainer.bubble_lifecycle import BUBBLE_RUNTIME_FIELDS
from verl_speco.trainer.collection_config import resolve_oldlogprob_window_train_rows
from verl_speco.trainer.v1.bubble_mixin import V1BubbleMixin
from verl_speco.trainer.v1 import specopd_adapter
from verl_speco.trainer.v1.training_config import (
    rollout_reference_enabled,
    validate_v1_training_config,
)
from verl_speco.rl_insight_bridge import trace_state as _rl_insight_trace_state

from verl_speco.integration.specopd_protocol import PROPOSAL_KEY
from verl_speco.integration.verify_trace import TRACE_KEY

logger = logging.getLogger(__name__)

# RL-Insight trace lane for the trainer-side phases owned by the V1 lifecycle.
# Keep in sync with the legacy SpecoRayPPOTrainer lane.
_SPECO_RL_INSIGHT_TRAINER_LANE = "speco_trainer"


def _plain_config(value):
    """Convert an OmegaConf/plain mapping to a JSON-safe value."""
    try:
        from omegaconf import OmegaConf

        return OmegaConf.to_container(value, resolve=True)
    except Exception:  # noqa: BLE001
        if isinstance(value, dict) or hasattr(value, "items"):
            return {str(key): _plain_config(item) for key, item in value.items()}
        return value


def _serialize_v1_worker_drafter_config(drafter_config):
    """Serialize the drafter payload with its runtime sidecar locator.

    V1's actor worker wrapper replaces ``VERL_SPECO_DRAFTER_CONFIG`` inside
    the worker process. Preserve the run-scoped acceptance directory there so
    the spawned vLLM EngineCore inherits the same locator as the trainer.
    """
    from verl_speco.integration.drafter_config_env import (
        serialize_worker_drafter_config,
    )

    payload = _plain_config(drafter_config or {})
    if not isinstance(payload, dict):
        payload = {}
    return serialize_worker_drafter_config(payload)


def _unwrap_remote(cls):
    return getattr(cls, "__ray_actor_class__", cls)


def _remotify_like(original, cls):
    import ray

    return ray.remote(cls) if hasattr(original, "__ray_actor_class__") else cls


class SpecoV1Mixin(V1BubbleMixin):
    """Add SPECO worker/runtime wiring while preserving the V1 PPO loop.

    Phase 1 deliberately does not alter V1's ``KVBatchMeta`` pipeline.  The
    V1 loop owns sampling and policy updates; the shared SPECO scheduler,
    collector, feature store, and publication facade are delegated to the
    legacy adapter implementation.
    """

    speco_worker_cls = None
    global_steps: int
    _speco_prepared_for_fit = False
    _speco_prefit_reissue_consumed = False
    _speco_prefit_on_train_begin_consumed = False

    @staticmethod
    def _speco_v1_standalone_publish_worker_cls(drafter_config=None):
        """Return a rollout-side worker that can consume a draft IPC payload.

        ``separate_async`` gives its continuously-serving replicas their own
        ``CheckpointEngineWorker`` group.  Unlike a hybrid actor/rollout worker,
        that upstream worker has no draft-publish RPC, even though its embedded
        vLLM rollout already has the required IPC receiver.  Add the narrow
        publish facade before the standalone replicas are created.
        """
        serialized_drafter_config = _serialize_v1_worker_drafter_config(drafter_config)
        cached = getattr(
            SpecoV1Mixin, "_speco_v1_standalone_publish_worker_remote", None
        )
        if (
            cached is not None
            and getattr(
                SpecoV1Mixin, "_speco_v1_standalone_publish_worker_config", None
            )
            == serialized_drafter_config
        ):
            return cached

        import ray
        from verl.checkpoint_engine.base import CheckpointEngineWorker
        from verl_speco.integration.rollout_publish import DraftWeightPublishMixin

        class SpecoV1StandalonePublishWorker(
            DraftWeightPublishMixin, CheckpointEngineWorker
        ):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.rollout = self.server_adapter
                # Upstream RolloutConfig deliberately has no SPECO ``drafter``
                # extension.  Preserve it in the facade config so a standalone
                # publish RPC reaches the embedded rollout instead of no-oping.
                self.config = {
                    "rollout": {
                        "name": self.rollout_config.name,
                        "drafter": json.loads(type(self)._speco_drafter_config_env),
                    }
                }

        SpecoV1StandalonePublishWorker.__module__ = __name__
        SpecoV1StandalonePublishWorker._speco_drafter_config_env = (
            serialized_drafter_config
        )
        globals()[SpecoV1StandalonePublishWorker.__name__] = (
            SpecoV1StandalonePublishWorker
        )
        cached = ray.remote(SpecoV1StandalonePublishWorker)
        SpecoV1Mixin._speco_v1_standalone_publish_worker_remote = cached
        SpecoV1Mixin._speco_v1_standalone_publish_worker_config = (
            serialized_drafter_config
        )
        return cached

    def _speco_install_v1_standalone_publish_worker(self) -> None:
        mode = str(self.config.trainer.v1.get("trainer_mode", "sync")).lower()
        drafter = self.config.actor_rollout_ref.rollout.get("drafter", {}) or {}
        if mode != "separate_async" or not bool(drafter.get("enable", False)):
            return

        from verl.workers.rollout.replica import RolloutMode, RolloutReplica

        if getattr(RolloutReplica, "_speco_v1_publish_worker_patched", False):
            return
        original = RolloutReplica.get_ray_class_with_init_args

        def get_ray_class_with_speco_publish(replica):
            init_args = original(replica)
            if getattr(replica, "rollout_mode", None) == RolloutMode.STANDALONE:
                init_args.cls = SpecoV1Mixin._speco_v1_standalone_publish_worker_cls(
                    drafter
                )
            return init_args

        RolloutReplica.get_ray_class_with_init_args = get_ray_class_with_speco_publish
        RolloutReplica._speco_v1_publish_worker_patched = True

    def _speco_init_state(self):
        from verl_speco.trainer.scheduler import DrafterRuntimeState, DrafterScheduler

        print(
            f"[speco trainer capture init] pid={os.getpid()} file={__file__} "
            f"SPECO_CAPTURE_DIAGNOSTICS={os.getenv('SPECO_CAPTURE_DIAGNOSTICS')!r}",
            flush=True,
        )
        self.device_name = getattr(
            self, "device_name", self.config.trainer.get("device", "cuda")
        )
        self.drafter_wg = None
        self._drafter_scheduler = DrafterScheduler()
        self._drafter_runtime_state = DrafterRuntimeState()
        self._pending_drafter_publish_refs = None
        self._pending_drafter_checkpoint_refs = []
        self._pending_target_lm_head_sync = None
        self._speco_last_raw_drafter_samples = 0
        self._speco_last_collected_samples = 0
        self._speco_last_oldlogprob_candidate_samples = 0
        self._speco_last_oldlogprob_short_response_skipped = 0
        self._speco_last_oldlogprob_planned_samples = 0
        self._speco_last_oldlogprob_collected_samples = 0
        self._speco_last_oldlogprob_collected_rows = 0
        self._speco_last_oldlogprob_payload_mib = 0.0
        self._speco_last_oldlogprob_select_elapsed_sec = 0.0
        self._speco_last_oldlogprob_sp_merge_elapsed_sec = 0.0
        self._speco_last_oldlogprob_concat_elapsed_sec = 0.0
        self._speco_last_oldlogprob_cpu_copy_elapsed_sec = 0.0
        self._speco_last_oldlogprob_ray_put_elapsed_sec = 0.0
        self._speco_last_oldlogprob_prepare_elapsed_sec = 0.0
        self._speco_last_oldlogprob_compute_elapsed_sec = 0.0
        self._speco_last_oldlogprob_collect_elapsed_sec = 0.0
        self._speco_last_oldlogprob_collect_rpc_elapsed_sec = 0.0
        self._speco_last_oldlogprob_total_elapsed_sec = 0.0
        self._speco_last_collect_interval_matched = 0
        self._speco_last_collection_outcome = None
        self._speco_drafter_frozen = False
        self._speco_freeze_policy = None
        self._speco_freeze_policy_active = False
        self._speco_last_freeze_decision = None
        self._speco_freeze_branch_save_pending = None
        self._speco_freeze_branch_saved = False
        self._speco_last_checkpoint_saved_step = None
        self._speco_last_request_accept_len_records = []
        self._speco_pending_request_accept_len_payloads = []
        self._speco_last_request_accept_len_var = 0.0
        self._speco_v1_evidence_step = None
        drafter = self.config.actor_rollout_ref.rollout.get("drafter", {}) or {}
        adaptive = (drafter.get("training") or {}).get("adaptive_schedule") or {}
        if adaptive.get("enable", False):
            self._speco_restore_adaptive_state(self._drafter_scheduler)

    def __getattr__(self, name):
        """Lazily expose the stable SPECO facade implemented by the legacy adapter.

        The V1 trainer owns the PPO loop, while the scheduler, feature-store,
        and worker RPC facade are shared with the legacy trainer.  Lazy binding
        avoids importing the legacy Ray trainer during V1 module discovery and
        keeps one implementation of the runtime protocol.
        """
        session = self.__dict__.get("_speco_bubble_lifecycle")
        state = getattr(session, "runtime_state", None)
        if state is not None and name in BUBBLE_RUNTIME_FIELDS:
            # The descriptor already checked the session. A deleted field
            # stays absent rather than falling through to the legacy facade.
            raise AttributeError(name)
        if (
            name.startswith("_speco")
            or name.startswith("speco_")
            or name.startswith("is_drafter_")
            or name
            in {
                "_ray_get_if_needed",
                "_first_non_null",
                "_require_speco_worker_group",
            }
        ):
            from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

            descriptor = inspect.getattr_static(SpecoRayPPOTrainer, name, None)
            if descriptor is not None:
                return descriptor.__get__(self, type(self))
        raise AttributeError(name)

    @staticmethod
    def _speco_flatten_checkpoint_results(value: Any) -> list[dict[str, Any]]:
        if isinstance(value, dict):
            return [value]
        if isinstance(value, (list, tuple)):
            flattened: list[dict[str, Any]] = []
            for item in value:
                flattened.extend(SpecoV1Mixin._speco_flatten_checkpoint_results(item))
            return flattened
        return []

    def _speco_feature_store_checkpoint_configured(self) -> bool:
        training = (self.config.actor_rollout_ref.rollout.get("drafter", {}) or {}).get(
            "training", {}
        ) or {}
        feature_store = training.get("feature_store", None)
        return bool(feature_store and feature_store.get("path", None))

    def _speco_v1_checkpoint_directory(self, global_step: int | None = None) -> str:
        step = self.global_steps if global_step is None else global_step
        return os.path.join(
            str(self.config.trainer.default_local_dir), f"global_step_{int(step)}"
        )

    def _speco_v1_joint_checkpoint_manifest_path(
        self, global_step: int | None = None
    ) -> str:
        return os.path.join(
            self._speco_v1_checkpoint_directory(global_step), "speco_v1_manifest.json"
        )

    def _speco_v1_explicit_resume_directory(self) -> str | None:
        trainer = self.config.trainer
        if trainer.get("resume_mode") == "resume_path":
            path = trainer.get("resume_from_path")
            if path:
                return os.path.abspath(os.fspath(path))
        return None

    def _speco_finalize_v1_drafter_publish(self) -> dict[str, Any]:
        if not getattr(self, "_speco_v1_pending_training", False):
            return {}
        publish_started = time.perf_counter()
        training_plan = getattr(self, "_speco_v1_training_plan", None)
        try:
            policy = getattr(self, "_speco_freeze_policy", None)
            run_probe = policy is not None and policy.probe_due(
                policy.drafter_version + 1
            )
            before_arm = None
            probe = None
            probe_error = None
            if run_probe:
                try:
                    before_arm = self._speco_run_freeze_probe_arm()
                except Exception:  # noqa: BLE001 - retain fail-open policy semantics
                    probe_error = "before_arm_failed"
                    logger.exception("SPECO V1 paired probe before-arm failed")
            # Keep the established V1 order: the parent completes its actor
            # weight sync before drafter SHM reload starts.  The publish RPC is
            # still awaited here, so the next V1 step cannot consume a partial
            # drafter revision.
            submit_started = time.perf_counter()
            metrics = self._speco_publish_drafter_weights(
                True, training_plan, after_weight_update=True
            )
            wait_started = time.perf_counter()
            waited = self._speco_wait_pending_drafter_publish()
            metrics["timing_s/drafter_v1_publish_submit"] = (
                wait_started - submit_started
            )
            metrics["timing_s/drafter_v1_publish_confirm"] = (
                time.perf_counter() - wait_started
            )
            if self._speco_v1_opd_config() and metrics.get("drafter/published", False):
                revision = self.__dict__.get("_speco_v1_opd_drafter_revision", 0)
                self._speco_rollout_admission_rpc(
                    "speco_set_serving_drafter_revision", revision
                )
                metrics["opd/serving_drafter_revision"] = revision
            if (
                getattr(self, "_speco_colocate_admission_closed", False)
                and policy is not None
                and bool(metrics.get("drafter/published", False))
            ):
                # Label requests only after successful atomic commits on every
                # serving replica. No ordinary request can race this RPC.
                self._speco_rollout_admission_rpc(
                    "speco_set_serving_drafter_revision", policy.drafter_version + 1
                )
            metrics["drafter/publish_waited_after_weight_sync"] = int(waited)
            metrics["drafter/publish_safe_point_after_weight_sync"] = 1
            if run_probe and before_arm is not None and policy is not None:
                try:
                    probe = self._speco_build_freeze_probe_comparison(
                        before_arm,
                        self._speco_run_freeze_probe_arm(),
                        version_before=policy.drafter_version,
                    )
                except Exception:  # noqa: BLE001 - missing evidence keeps training
                    probe_error = "after_arm_failed"
                    logger.exception("SPECO V1 paired probe after-arm failed")
            if policy is not None:
                total_cost = float(getattr(self, "_speco_v1_train_cost_seconds", 0.0))
                total_cost += self._speco_freeze_publish_cost_seconds(metrics) or 0.0
                self._speco_freeze_observe_publish(
                    metrics, update_cost_seconds=total_cost, probe=probe
                )
                if run_probe:
                    self._speco_freeze_log_probe(probe, probe_error)
                metrics.update(self._speco_freeze_metrics())
            # Non-overlapping host hook time only. Old-logprob collection has
            # its own stage timings and must not be counted a second time.
            publish_elapsed = max(0.0, time.perf_counter() - publish_started)
            publish_elapsed += float(
                metrics.get("timing_s/drafter_sync_snapshot_prefetch_submit", 0.0)
            )
            metrics["timing_s/drafter_v1_publish_blocking"] = publish_elapsed
            metrics["timing_s/drafter"] = (
                float(self.__dict__.get("_speco_v1_drafter_hook_cost_seconds", 0.0))
                + publish_elapsed
            )
            return metrics
        finally:
            # A failed publish raises after the legacy facade has restored the
            # previous payload.  Do not retry it from a later checkpoint hook.
            self._speco_v1_pending_training = False
            self._speco_v1_training_plan = None

    def _speco_freeze_probe_prompt_ids(self, chunk):
        """Encode the fixed V1 raw prompts with the serving tokenizer path."""
        cached = chunk.get("_speco_v1_probe_prompt_ids")
        if cached is not None:
            return cached
        if "input_ids" in chunk and "attention_mask" in chunk:
            prompts = [
                ids[mask.bool()].tolist()
                for ids, mask in zip(
                    chunk["input_ids"], chunk["attention_mask"], strict=True
                )
            ]
        else:
            # Current native V1 datasets defer tokenization to AgentLoop.
            # Use exactly its ContinuousToken builder and left-truncation,
            # rather than guessing a chat template or retokenizing each arm.
            from transformers import AutoConfig
            from verl.utils.tokenizer.continuous_token_wiring import (
                create_continuous_token_builder,
            )

            model_cfg = self.config.actor_rollout_ref.model
            hf_config = AutoConfig.from_pretrained(
                model_cfg.path,
                trust_remote_code=model_cfg.get("trust_remote_code", False),
            )
            builder = create_continuous_token_builder(
                self.tokenizer,
                hf_model_type=hf_config.model_type,
                chat_template_kwargs=dict(
                    self.config.data.get("apply_chat_template_kwargs", {})
                ),
                mm_processor_kwargs=dict(
                    self.config.data.get("mm_processor_kwargs", {})
                ),
                processor=self.processor,
            )
            limit = int(self.config.actor_rollout_ref.rollout.prompt_length)
            prompts = [
                builder.build_initial_tokens(list(messages))[-limit:]
                for messages in chunk["raw_prompt"]
            ]
        chunk["_speco_v1_probe_prompt_ids"] = prompts
        return prompts

    def _speco_run_freeze_probe_arm(self):
        """Probe the serving V1 engines without inserting samples into TQ.

        Both arms run at the post-target-sync boundary in sync mode. Fixed
        prompt order maps each pair to the same server. V1 collects features
        only during actor old-logprob inference, which these direct serving
        calls bypass. Probe tokens never enter PPO/rewards or the TQ buffer.
        """
        import ray
        from uuid import uuid4

        servers = self._speco_v1_probe_servers()
        if not servers:
            raise RuntimeError("V1 paired probes require initialized rollout servers")
        max_tokens = int(self._speco_freeze_probe_config().get("max_new_tokens", 2048))
        rows, offset, wall_seconds = [], 0, 0.0
        for chunk in self._speco_freeze_probe_pool_data():
            prompts = self._speco_freeze_probe_prompt_ids(chunk)
            refs = []
            for index, prompt_ids in enumerate(prompts):
                pair_id = f"speco-freeze-probe-{offset + index:04d}"
                server = servers[(offset + index) % len(servers)]
                generate = (
                    server.speco_generate_probe
                    if getattr(self, "_speco_colocate_admission_closed", False)
                    else server.generate
                )
                refs.append(
                    generate.remote(
                        prompt_ids=prompt_ids,
                        sampling_params={
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "top_k": -1,
                            "max_tokens": max_tokens,
                            "logprobs": False,
                        },
                        request_id=f"{pair_id}-{uuid4().hex}",
                    )
                )
            started = time.perf_counter()
            outputs = ray.get(refs)
            wall_seconds += time.perf_counter() - started
            for index, output in enumerate(outputs):
                fields = getattr(output, "extra_fields", {}) or {}
                expected_revision = getattr(
                    self, "_speco_v1_probe_expected_revision", None
                )
                if expected_revision is not None and (
                    fields.get("_speco_drafter_revision_min") != expected_revision
                    or fields.get("_speco_drafter_revision_max") != expected_revision
                ):
                    raise RuntimeError(
                        "V1 Bubble probe has missing or mixed serving revisions"
                    )
                accept = fields.get("_verl_request_mean_accept_len")
                if accept is None:
                    rounds = fields.get("spec_num_verify_steps", 0) or 0
                    accepted = fields.get("spec_num_accepted_tokens", 0) or 0
                    accept = (
                        1.0 + float(accepted) / float(rounds) if rounds > 0 else None
                    )
                seconds = fields.get("_speco_vllm_request_elapsed_sec")
                rows.append(
                    {
                        "uid": f"speco-freeze-probe-{offset + index:04d}",
                        "accept": accept,
                        "tokens": len(getattr(output, "token_ids", [])),
                        "seconds": float(seconds)
                        if seconds is not None and float(seconds) > 0
                        else None,
                    }
                )
            offset += len(outputs)
        if not rows:
            raise RuntimeError("V1 paired probe returned no rows")
        return rows, wall_seconds

    def _speco_snapshot_v1_feature_store_checkpoint(self) -> list[dict[str, Any]]:
        if not self._speco_feature_store_checkpoint_configured():
            return []
        results = self._ray_get_if_needed(
            self.speco_get_feature_store_checkpoint_state(self.global_steps)
        )
        flattened = self._speco_flatten_checkpoint_results(results)
        failures = [
            result
            for result in flattened
            if not bool(result.get("saved", False))
            and result.get("reason")
            not in {"not_in_training_group", "not_feature_store_leader"}
        ]
        if failures:
            raise RuntimeError(
                f"Feature-store checkpoint cursor save failed: {failures}"
            )
        saved = [result for result in flattened if bool(result.get("saved", False))]
        if not saved:
            raise RuntimeError(
                "Feature-store checkpoint cursor produced no saved state"
            )
        return saved

    def _speco_write_v1_joint_checkpoint_manifest(
        self,
        *,
        drafter_results: Any,
        feature_store: list[dict[str, Any]],
    ) -> str:
        checkpoint_dir = self._speco_v1_checkpoint_directory()
        os.makedirs(checkpoint_dir, exist_ok=True)
        manifest_path = self._speco_v1_joint_checkpoint_manifest_path()
        manifest = {
            "format": "speco_v1_joint_checkpoint",
            "version": 1,
            "global_step": int(self.global_steps),
            "trainer_mode": str(self.trainer_mode),
            # This is the revision actually committed to rollout, which can
            # legitimately lag global_step when a training plan does not publish.
            "drafter_version": getattr(self, "_speco_last_published_drafter_step", 0),
            "drafter_checkpoints": self._speco_flatten_checkpoint_results(
                drafter_results
            ),
            "feature_store": feature_store,
        }
        if "_speco_v1_opd_drafter_revision" in self.__dict__:
            manifest["opd_drafter_revision"] = self._speco_v1_opd_drafter_revision
        async_evidence = getattr(self, "_speco_v1_async_checkpoint_evidence", None)
        if self._speco_rollout_idle_worker_enabled():
            from verl_speco.trainer.v1.checkpoint_commit import saved_drafter_entries

            saved = saved_drafter_entries(manifest["drafter_checkpoints"])
            if not saved:
                raise RuntimeError(
                    "Cannot commit a Bubble checkpoint without saved drafter state"
                )
            run_root = Path(checkpoint_dir).resolve().parent
            portable_entries = []
            for entry in saved:
                path = Path(entry["path"]).resolve()
                portable_entry = {**entry, "path": str(path)}
                if path.is_relative_to(run_root):
                    portable_entry["run_relative_path"] = path.relative_to(
                        run_root
                    ).as_posix()
                portable_entries.append(portable_entry)
            manifest["drafter_checkpoints"] = portable_entries
            portable_cursors = []
            for record in feature_store:
                cursor = record.get("cursor")
                if isinstance(cursor, dict) and cursor.get("path"):
                    path = Path(cursor["path"]).resolve()
                    if path.is_relative_to(run_root):
                        record = {
                            **record,
                            "run_relative_path": path.relative_to(run_root).as_posix(),
                        }
                portable_cursors.append(record)
            manifest["feature_store"] = portable_cursors
            session = self._speco_bubble_session()
            if (
                session.pending
                or session.receipts
                or self._speco_checkpoint_pending_quota()
            ):
                raise RuntimeError(
                    "Cannot commit a Bubble checkpoint before quota/publication completion"
                )
            policy = getattr(self, "_speco_freeze_policy", None)
            manifest["bubble"] = {
                "quota_complete": True,
                "writer_group": list(
                    self._speco_get_drafter_scheduler().idle_writer_group() or ()
                ),
                "published_plan_ids": sorted(session.published_ids),
                "policy_drafter_version": policy.drafter_version
                if policy is not None
                else None,
            }
        if async_evidence is not None:
            manifest["async_rollout_checkpoint"] = async_evidence
        fd, temporary_path = tempfile.mkstemp(
            prefix=".speco_v1_manifest.", suffix=".tmp", dir=checkpoint_dir
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=True, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, manifest_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)
        return manifest_path

    def _speco_read_v1_resume_manifest(self, resume_step: int) -> dict[str, Any]:
        from verl_speco.trainer.v1.checkpoint_commit import is_unpublished_checkpoint

        resume_directory = self._speco_v1_explicit_resume_directory()
        manifest_path = (
            os.path.join(resume_directory, "speco_v1_manifest.json")
            if resume_directory is not None
            else self._speco_v1_joint_checkpoint_manifest_path(resume_step)
        )
        if not os.path.isfile(manifest_path):
            raise RuntimeError(
                f"V1 resume requires a joint SPECO checkpoint manifest: {manifest_path}"
            )
        if is_unpublished_checkpoint(Path(manifest_path).parent):
            raise RuntimeError(
                f"V1 joint checkpoint was not committed: {manifest_path}"
            )
        try:
            with open(manifest_path, encoding="utf-8") as stream:
                manifest = json.load(stream)
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Invalid V1 SPECO checkpoint manifest: {manifest_path}"
            ) from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != "speco_v1_joint_checkpoint"
            or int(manifest.get("version", 0)) != 1
            or int(manifest.get("global_step", -1)) != int(resume_step)
        ):
            raise RuntimeError(
                f"V1 SPECO checkpoint manifest does not match resumed step {resume_step}"
            )
        return manifest

    def _speco_validate_v1_drafter_resume_source(self) -> None:
        resume_step = self._speco_resume_global_step_hint()
        if resume_step is None:
            return
        manifest = self._speco_read_v1_resume_manifest(resume_step)
        from verl_speco.trainer.checkpoint import (
            freeze_policy_sidecar_path,
            get_drafter_checkpoint_step,
            is_pretrained_drafter_checkpoint,
        )
        from verl_speco.trainer.v1.checkpoint_commit import saved_drafter_entries

        drafter = self.config.actor_rollout_ref.rollout.drafter
        model_path = drafter.get("model_path")
        resume_directory = (
            self._speco_v1_explicit_resume_directory()
            or self._speco_v1_checkpoint_directory(resume_step)
        )
        state = manifest.get("bubble")
        if not isinstance(state, dict) or state.get("quota_complete") is not True:
            raise RuntimeError("V1 Bubble checkpoint has no completed quota boundary")
        if state.get("policy_drafter_version") is not None and not os.path.isfile(
            freeze_policy_sidecar_path(resume_directory)
        ):
            raise RuntimeError(
                "V1 Bubble checkpoint is missing its freeze-policy state"
            )
        run_root = Path(resume_directory).resolve().parent
        candidates: dict[Path, tuple[Path, Path | None]] = {}
        for entry in saved_drafter_entries(manifest.get("drafter_checkpoints")):
            original = Path(entry["path"]).resolve()
            relative = entry.get("run_relative_path")
            if relative is None:
                candidates[original] = (original, None)
            elif (
                isinstance(relative, str)
                and relative
                and not Path(relative).is_absolute()
            ):
                path = (run_root / relative).resolve()
                if path.is_relative_to(run_root):
                    candidates[path] = (original, path.parent.relative_to(run_root))
        candidates = {
            path: provenance
            for path, provenance in candidates.items()
            if is_pretrained_drafter_checkpoint(path)
            and get_drafter_checkpoint_step(path) == resume_step
        }
        selected = Path(model_path).resolve() if model_path else None
        if selected is None or selected not in candidates:
            if model_path is None and len(candidates) != 1:
                raise RuntimeError(
                    "V1 Bubble drafter model_path is unset and the joint manifest "
                    f"for step {resume_step} has {len(candidates)} usable drafter checkpoints"
                )
            if len(candidates) != 1 or (
                model_path
                and is_pretrained_drafter_checkpoint(model_path)
                and get_drafter_checkpoint_step(model_path) == resume_step
            ):
                raise RuntimeError(
                    f"V1 Bubble drafter model_path={model_path!r} does not match a saved "
                    f"drafter checkpoint in the joint manifest for step {resume_step}"
                )
            selected = next(iter(candidates))
            logger.warning(
                "V1 Bubble resume: setting drafter model_path from %r to %s "
                "using the joint manifest for step %s",
                model_path,
                selected,
                resume_step,
            )
            self._speco_set_config_value(drafter, "model_path", str(selected))

        original, relative_parent = candidates[selected]
        save_path = drafter.get("checkpoint_path")
        output_root = self.config.trainer.get("default_local_dir")
        if save_path and output_root and relative_parent is not None:
            configured = Path(save_path).resolve()
            # Only rebase a destination that still points at the source run.
            # An explicitly configured independent destination stays in effect.
            if configured in {original, original.parent, selected, selected.parent}:
                destination = Path(output_root).resolve() / relative_parent
                if configured != destination:
                    logger.warning(
                        "V1 Bubble resume: rebasing drafter checkpoint_path from %s to %s",
                        configured,
                        destination,
                    )
                    self._speco_set_config_value(
                        drafter, "checkpoint_path", str(destination)
                    )

    def _speco_restore_v1_feature_store_checkpoint(self) -> None:
        feature_store_configured = self._speco_feature_store_checkpoint_configured()
        bubble = self._speco_rollout_idle_worker_enabled()
        if not feature_store_configured and not bubble:
            return
        resume_step = self._speco_resume_global_step_hint()
        if resume_step is None:
            return
        manifest = self._speco_read_v1_resume_manifest(resume_step)
        if bubble:
            state = manifest.get("bubble", {})
            if state.get("quota_complete") is not True:
                raise RuntimeError(
                    "V1 Bubble checkpoint has no completed quota boundary"
                )
            scheduler = self._speco_get_drafter_scheduler()
            writer = tuple(str(rank) for rank in state.get("writer_group", []))
            if writer:
                if writer not in scheduler._metadata_idle_training_groups:
                    raise RuntimeError(
                        "V1 Bubble checkpoint writer does not match the current collectives"
                    )
                scheduler._idle_worker_writer_group = writer
            self._speco_last_published_drafter_step = manifest["drafter_version"]
            self._speco_published_drafter_version = manifest["drafter_version"]
            self._speco_bubble_session().published_ids.update(
                state.get("published_plan_ids", [])
            )
            self._speco_v1_restored_policy_version = state.get("policy_drafter_version")
        if not feature_store_configured:
            return
        states = manifest.get("feature_store")
        if not isinstance(states, list) or not states:
            raise RuntimeError(
                "V1 SPECO checkpoint manifest must contain a Feature Store cursor"
            )
        # Writers have rank/PID-specific shard prefixes and can flush unequal
        # numbers of shards. Their local next indices are not part of the
        # shared manifest prefix that restore validates.
        unique_states = {
            json.dumps(
                {
                    key: value
                    for key, value in state["cursor"].items()
                    if key != "next_shard_index"
                },
                sort_keys=True,
            ): state
            for state in states
            if isinstance(state, dict) and isinstance(state.get("cursor"), dict)
        }
        if len(unique_states) != 1:
            raise RuntimeError(
                "V1 SPECO checkpoint manifest must contain one unique Feature Store cursor"
            )
        state = next(iter(unique_states.values()))
        relative = state.get("run_relative_path")
        if relative is not None:
            resume_directory = (
                self._speco_v1_explicit_resume_directory()
                or self._speco_v1_checkpoint_directory(resume_step)
            )
            run_root = Path(resume_directory).resolve().parent
            if (
                not isinstance(relative, str)
                or not relative
                or Path(relative).is_absolute()
            ):
                raise RuntimeError("Invalid run-relative Feature Store checkpoint path")
            path = (run_root / relative).resolve()
            if not path.is_relative_to(run_root):
                raise RuntimeError(
                    "Feature Store checkpoint path escapes the run directory"
                )
            # The worker still checks the configured path and manifest prefix.
            state = {**state, "cursor": {**state["cursor"], "path": str(path)}}
        results = self._ray_get_if_needed(
            self.speco_restore_feature_store_checkpoint_state(state)
        )
        flattened = self._speco_flatten_checkpoint_results(results)
        failures = [
            result
            for result in flattened
            if not bool(result.get("restored", False))
            and result.get("reason")
            not in {"not_in_training_group", "not_feature_store_leader"}
        ]
        if failures or not any(result.get("restored", False) for result in flattened):
            raise RuntimeError(
                "Feature-store checkpoint cursor restore failed: "
                f"{failures or flattened}"
            )
        logger.info("SPECO V1 restored Feature Store cursor from step=%s", resume_step)

    def attach_speco_worker_group(self, worker_group):
        """Bind V1 drafter workers to the shared SPECO adapter facade."""
        from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

        return SpecoRayPPOTrainer.attach_speco_worker_group(self, worker_group)

    @staticmethod
    def _speco_online_enabled_from_config(config) -> bool:
        drafter = config.actor_rollout_ref.rollout.get("drafter", {}) or {}
        return bool(
            drafter.get("enable", False)
            and drafter.get("enable_drafter_training", False)
        )

    def _speco_v1_async_rollout_enabled(self) -> bool:
        mode = str(self.config.trainer.v1.get("trainer_mode", "sync")).lower()
        drafter = self.config.actor_rollout_ref.rollout.get("drafter", {}) or {}
        return mode in {"colocate_async", "separate_async"} and bool(
            drafter.get("enable", False)
        )

    def _speco_v1_opd_config(self):
        config = getattr(self, "config", None)
        if config is None:
            return {}
        from verl_speco.trainer.speco_ray_trainer import _get_nested

        opd = (
            _get_nested(
                config,
                ("actor_rollout_ref", "rollout", "drafter", "training", "drafter_opd"),
            )
            or {}
        )
        return opd if opd.get("enable", False) else {}

    @staticmethod
    def _speco_validate_v1_drafter_opd_config(config) -> None:
        drafter = config.actor_rollout_ref.rollout.get("drafter", {}) or {}
        training = drafter.get("training", {}) or {}
        opd = training.get("drafter_opd", {}) or {}
        if not opd.get("enable", False):
            return
        import math

        from verl_speco.trainer.scheduler import DrafterScheduleConfig

        def require(condition, setting):
            if not condition:
                raise ValueError(f"V1 Draft-OPD requires {setting}")

        require(
            not (training.get("specopd") or {}).get("enable", False),
            "specopd.enable=false (enable only one of SpecOPD and Draft-OPD)",
        )
        require(not training.get("use_logits", False), "use_logits=false")
        require(
            resolve_oldlogprob_window_train_rows(training) > 0,
            "hidden_state_window_tokens_per_sample (or hidden_state_window_min_rows "
            "when unset) > 0",
        )
        require(
            type(training.get("target_lm_head_row_restricted_sync", True)) is bool,
            "target_lm_head_row_restricted_sync to be a boolean",
        )
        require(drafter.get("enable", False), "drafter.enable=true")
        require(
            drafter.get("enable_drafter_training", False),
            "enable_drafter_training=true",
        )
        require(
            opd.get("capture_verify_trace", False),
            "drafter_opd.capture_verify_trace=true",
        )
        algorithm = str(drafter.get("speculative_algorithm", "")).upper()
        require(
            algorithm in {"DFLASH", "DSPARK"}, "speculative_algorithm=DFLASH or DSPARK"
        )
        require(
            str(training.get(f"{algorithm.lower()}_loss_mode", "full_vocab"))
            == "full_vocab",
            f"{algorithm.lower()}_loss_mode=full_vocab",
        )
        require(
            training.get(
                f"{algorithm.lower()}_per_position_loss_weight", "fixed_exp_decay"
            )
            in ("fixed_exp_decay", "vat"),
            f"{algorithm.lower()}_per_position_loss_weight=fixed_exp_decay or vat",
        )
        require(
            opd.get("anchor_planner", "mixed") in ("random", "trace", "mixed"),
            "drafter_opd.anchor_planner=random, trace or mixed",
        )
        require(
            opd.get("loss", "e2e_tv") in ("ce", "e2e_tv"),
            "drafter_opd.loss=ce or e2e_tv",
        )
        for key, value, allow_zero in (
            ("random_anchor_ratio", opd.get("random_anchor_ratio", 0.25), True),
            ("first_reject_weight", opd.get("first_reject_weight", 2.0), False),
            ("lk_temperature", training.get("lk_temperature", 1.0), False),
        ):
            require(
                type(value) in {int, float}
                and math.isfinite(value)
                and (0 <= value <= 1 if allow_zero else value > 0),
                f"{key} to be finite and "
                + ("in [0, 1]" if allow_zero else "positive"),
            )
        require(
            type(opd.get("chunk_size", 1024)) is int
            and opd.get("chunk_size", 1024) > 0,
            "drafter_opd.chunk_size to be a positive integer",
        )
        require(
            not (training.get("packing", {}) or {}).get("enable", False),
            "packing.enable=false",
        )
        mode = str(config.trainer.v1.get("trainer_mode", "sync"))
        require(
            mode in {"sync", "colocate_async", "separate_async"},
            "trainer.v1.trainer_mode=sync, colocate_async or separate_async",
        )
        require(
            mode != "separate_async"
            or not (
                (config.trainer.v1.get("separate_async") or {}).get("hybrid_rollout")
                or {}
            ).get("enable_switch", False),
            "trainer.v1.separate_async.hybrid_rollout.enable_switch=false",
        )
        schedule = DrafterScheduleConfig.from_mapping(training)
        require(
            schedule.execution_strategy.value == "sync",
            "scheduler.execution.strategy=sync (Bubble is P3)",
        )
        local_updates = int(
            (config.trainer.v1.get(mode) or {}).get("parameter_sync_step", 1)
        )
        require(local_updates > 0, f"trainer.v1.{mode}.parameter_sync_step >= 1")
        if mode != "separate_async":
            require(local_updates == 1, f"trainer.v1.{mode}.parameter_sync_step=1")
        for key in ("max_policy_staleness", "max_drafter_staleness"):
            value = opd.get(key, 0)
            require(
                type(value) is int and value >= 0,
                f"drafter_opd.{key} to be a nonnegative integer",
            )
        if opd.get("max_drafter_staleness", 0) == 0:
            publish_period = int(cast(Any, schedule.publish_interval_steps or 0))
            train_period = schedule.training_interval_steps
            train_period = 1 if train_period is None else int(cast(Any, train_period))
            require(
                publish_period <= 1
                or (
                    not schedule.adaptive_schedule.enable
                    and train_period % publish_period == 0
                ),
                "publication on every drafter training step when max_drafter_staleness=0 "
                "(set publish_interval_steps=0 or align it with training_interval_steps)",
            )
        if mode == "sync":
            require(
                not training.get("use_data_buffer", False)
                or int(training.get("sample_last_n_steps", 1)) == 1,
                "use_data_buffer=false or sample_last_n_steps=1 in sync mode",
            )
        require(not training.get("publish_async", False), "publish_async=false")
        require(
            not (training.get("drafter_convergence_freeze", {}) or {}).get(
                "enabled", False
            ),
            "drafter_convergence_freeze.enabled=false (freeze is P3)",
        )

    @staticmethod
    def _speco_validate_v1_training_config(config) -> None:
        SpecoV1Mixin._speco_validate_v1_drafter_opd_config(config)
        validate_v1_training_config(config)

    def _setup(self):
        self._speco_validate_v1_training_config(self.config)
        self._speco_v1_bubble_enabled_cache = self._speco_rollout_idle_worker_enabled()
        if self._speco_rollout_idle_worker_enabled():
            from verl_speco.trainer.v1.checkpoint_commit import (
                validate_synchronous_checkpoint_config,
            )

            validate_synchronous_checkpoint_config(
                self.config, use_critic=self.use_critic
            )
            drafter = self.config.actor_rollout_ref.rollout.drafter
            training = drafter.get("training") or {}
            resume_state = training.get("resume_trainer_state_from_checkpoint")
            if resume_state is None:
                resume_state = training.get("resume_lr_scheduler_from_checkpoint", True)
            from verl_speco.trainer.standalone_resume import parse_bool_setting

            resume_enabled = (
                False
                if resume_state is None
                else parse_bool_setting(resume_state, default=False)
            )
            if not resume_enabled and self._speco_resume_global_step_hint() is not None:
                raise ValueError(
                    "V1 Bubble Time requires resume_trainer_state_from_checkpoint=true "
                    "when resuming a checkpoint to restore the matching drafter weights and state"
                )
            self._speco_v1_log_runtime_provenance()
        from verl_speco.integration.vllm_runtime import (
            configure_vllm_runtime_from_config,
        )

        # Must precede PPOTrainerSeparateAsync's standalone LLMServerManager
        # construction, otherwise its CheckpointEngineWorker actors are already
        # fixed without the draft-publication facade.
        self._speco_install_v1_standalone_publish_worker()
        self._speco_init_state()
        if self._speco_rollout_idle_worker_enabled():
            self._speco_configure_rollout_idle_event_bus()
            self._speco_bubble_session()
        if self._speco_online_enabled_from_config(self.config):
            # Resolve a resumed draft checkpoint before V1 creates the rollout
            # server.  The server reads drafter.model_path during construction.
            if self._speco_rollout_idle_worker_enabled():
                self._speco_validate_v1_drafter_resume_source()
            resume_directory = self._speco_v1_explicit_resume_directory()
            if resume_directory is None:
                self._speco_prepare_drafter_checkpoint_for_worker_init()
            else:
                self._speco_prepare_drafter_checkpoint_for_worker_init(
                    resume_checkpoint_dir=resume_directory
                )

        configure_vllm_runtime_from_config(self.config)
        self._speco_drafter_config_for_worker_wrap = (
            self.config.actor_rollout_ref.rollout.get("drafter", None)
        )
        # SPECO translates this extension field into vLLM-native
        # ``engine_kwargs.vllm.speculative_config`` above.  Keep the source
        # field present as well: custom/third-party V1 launchers may read it,
        # and removing it here would make their rollout replicas silently lose
        # speculative decoding.
        result = super()._setup()
        if self._speco_online_enabled_from_config(self.config):
            # The actor/rollout workers and their placement group now exist, so
            # the drafter can safely share their bundles before the first
            # checkpoint-manager weight update in on_init_end().
            self._init_v1_speco_drafter_workers()
            self._speco_restore_v1_feature_store_checkpoint()
        self._speco_v1_state = {"drafter_version": None, "features_collected": 0}
        return result

    def _init_resource_pool_mgr(self):
        result = super()._init_resource_pool_mgr()
        self._wrap_v1_actor_worker()
        return result

    def _speco_drafter_publish_method(self, method_name: str):
        """Route both publish and rollback to the replicas serving rollouts.

        The hybrid actor worker is in trainer mode during this boundary.  Its
        vLLM server must not consume the draft IPC stream; doing so races the
        detached actor's own weight lifecycle.  The standalone rollout workers
        are the replicas that serve the next batch, so publish directly to them.
        """
        mode = str(self.config.trainer.v1.get("trainer_mode", "sync")).lower()
        if mode != "separate_async":
            from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

            return SpecoRayPPOTrainer._speco_drafter_publish_method(
                cast(Any, self), method_name
            )

        manager = getattr(self, "standalone_server_manager", None)
        replicas = manager.get_replicas() if manager is not None else []
        workers = [worker for replica in replicas for worker in replica.workers]
        if not workers:
            raise RuntimeError(
                "V1 separate_async drafter publish requires initialized standalone rollout workers"
            )

        from verl.single_controller.ray.base import RayClassWithInitArgs, RayWorkerGroup

        worker_group = RayWorkerGroup(
            worker_handles=workers,
            ray_cls_with_init=RayClassWithInitArgs(
                cls=self._speco_v1_standalone_publish_worker_cls()
            ),
        )
        return getattr(worker_group, method_name)

    def _wrap_v1_actor_worker(self):
        rollout = self.config.actor_rollout_ref.rollout
        drafter_config = getattr(self, "_speco_drafter_config_for_worker_wrap", None)
        if str(rollout.get("name", "")).lower() != "vllm":
            return
        from verl.trainer.ppo.utils import Role

        from verl_speco.integration.rollout_publish import DraftWeightPublishMixin
        from verl_speco.integration.verl_npu_vllm_compat import (
            VerlNPUVLLMImportCompatMixin,
        )

        for role, worker_cls in list(self.role_worker_mapping.items()):
            if role not in {Role.Actor, Role.ActorRollout, Role.ActorRolloutRef}:
                continue
            raw = _unwrap_remote(worker_cls)
            bases = []
            if not issubclass(raw, VerlNPUVLLMImportCompatMixin):
                bases.append(VerlNPUVLLMImportCompatMixin)
            # Its init_model also installs Actor hidden capture and phase hooks.
            if bool(
                (drafter_config or rollout.get("drafter", {})).get("enable", False)
            ) and not issubclass(raw, DraftWeightPublishMixin):
                bases.append(DraftWeightPublishMixin)
            if not bases:
                continue
            wrapped = type(
                f"SpecoV1{raw.__name__}",
                tuple(bases) + (raw,),
                {
                    "__module__": __name__,
                    "__doc__": raw.__doc__,
                    "_speco_drafter_config_env": _serialize_v1_worker_drafter_config(
                        drafter_config or rollout.get("drafter", {})
                    ),
                },
            )
            self.role_worker_mapping[role] = _remotify_like(worker_cls, wrapped)
            logger.info("SPECO V1 wrapped actor worker: %s", wrapped.__name__)

    def _speco_async_rollout_capture_enabled(self):
        training = self.config.actor_rollout_ref.rollout.get("drafter", {}).get(
            "training", {}
        )
        return bool(training.get("collect_hidden_states_from_vllm", False)) and str(
            self.config.trainer.v1.get("trainer_mode", "sync")
        ) in {"colocate_async", "separate_async"}

    def _speco_install_async_head_snapshots(self):
        if not self._speco_async_rollout_capture_enabled():
            return
        import tempfile
        from concurrent.futures import wait
        from pathlib import Path
        from shutil import rmtree

        from verl_speco.trainer.target_embedding_sync import (
            parse_target_embedding_sync_config,
        )

        self._speco_async_head_paths = {}
        # Bound disk usage by default and require an explicit budget for RAM.
        memory_heads = os.getenv("SPECO_ASYNC_HEAD_STORAGE", "disk")
        default_head_bytes = str(32 << 30) if memory_heads == "disk" else "0"
        max_head_bytes = int(
            os.getenv("SPECO_ASYNC_HEAD_MAX_BYTES", default_head_bytes)
        )
        if max_head_bytes < 0:
            raise ValueError("SPECO_ASYNC_HEAD_MAX_BYTES must be nonnegative")
        if memory_heads not in {"disk", "memory"}:
            raise ValueError("SPECO_ASYNC_HEAD_STORAGE must be disk or memory")
        if memory_heads == "memory" and max_head_bytes == 0:
            raise ValueError("Memory head storage requires SPECO_ASYNC_HEAD_MAX_BYTES")
        async_write_max_bytes = int(
            os.getenv("SPECO_ASYNC_HEAD_WRITE_MAX_BYTES", str(2 << 30))
        )
        if async_write_max_bytes < 0:
            raise ValueError("SPECO_ASYNC_HEAD_WRITE_MAX_BYTES must be nonnegative")
        pending_write = None
        pending_embed_write = None
        memory_sizes = {}
        embed_memory_sizes = {}
        failed_publication_version = None
        publishing_async_version = None
        training = self.config.actor_rollout_ref.rollout.get("drafter", {}).get(
            "training", {}
        )
        emb_sync_enabled = bool(parse_target_embedding_sync_config(training).enabled)
        max_embed_bytes = int(
            os.getenv("SPECO_ASYNC_EMBED_MAX_BYTES", str(max_head_bytes))
        )
        if emb_sync_enabled:
            if max_embed_bytes < 0:
                raise ValueError("SPECO_ASYNC_EMBED_MAX_BYTES must be nonnegative")
            if memory_heads == "memory" and max_embed_bytes == 0:
                raise ValueError(
                    "Memory embedding storage requires SPECO_ASYNC_EMBED_MAX_BYTES"
                )
            self._speco_async_embedding_paths = {}
        # A rollout can collect under the PPO step following its serving version.
        sample_max_age = max(1, int(training.get("sample_last_n_steps", 2)))
        history = sample_max_age + 1

        closed = False
        # Explicit ownership prevents interpreter finalizers from removing files
        # while a timed-out daemon writer can still be using them.
        directory = Path(tempfile.mkdtemp(prefix="speco-versioned-head-"))
        self._speco_async_head_directory = directory

        def close_snapshots():
            nonlocal closed, pending_write, pending_embed_write
            closed = True
            active_writes = []
            if pending_write is not None:
                active_writes.append(("head", pending_write))
            if pending_embed_write is not None:
                active_writes.append(("embedding", pending_embed_write))
            if active_writes:
                futures = [entry[1][2] for entry in active_writes]
                _, unfinished = wait(futures, timeout=30)
                if unfinished:
                    raise TimeoutError(
                        f"Async target head writer still active; preserved {directory}"
                    )
                for label, (_, _, future) in active_writes:
                    try:
                        future.result()
                    except Exception:
                        logger.exception(
                            "Background target %s write failed during shutdown", label
                        )
                pending_write = None
                pending_embed_write = None
            if directory.exists():
                rmtree(directory)
            self._speco_async_head_paths.clear()
            if emb_sync_enabled:
                self._speco_async_embedding_paths.clear()

        self._speco_close_async_head_snapshots = close_snapshots

        def reap_pending_embed_write():
            nonlocal pending_embed_write
            if pending_embed_write is None:
                return
            pending_version, pending_path, future = pending_embed_write
            if not future.done():
                return
            pending_embed_write = None
            try:
                future.result()
            except Exception:
                logger.exception(
                    "Background target embedding write failed for version %s; "
                    "retaining its in-memory snapshot",
                    pending_version,
                )
            else:
                self._speco_async_embedding_paths[pending_version] = pending_path
                del embed_memory_sizes[pending_version]

        def prune_heads(cutoff, publishing_version):
            pinned = {
                sample["target_version"]
                for sample, _, _ in self.__dict__.get(
                    "_speco_late_references", {}
                ).values()
                if int(self.global_steps) - sample["global_step"] < sample_max_age
            }
            collected_target = getattr(self, "_speco_rollout_collected_target", None)
            if collected_target is not None and collected_target[0] == int(
                self.global_steps
            ):
                pinned.add(collected_target[1])
            for old_version, old_path in list(self._speco_async_head_paths.items()):
                if (
                    (pending_write is None or old_version != pending_write[0])
                    and old_version < cutoff
                    and old_version not in pinned
                    and old_version != publishing_version
                ):
                    if isinstance(old_path, dict):
                        del memory_sizes[old_version]
                    else:
                        try:
                            old_path.unlink(missing_ok=True)
                        except OSError:
                            logger.warning(
                                "Could not remove target head snapshot version %s; "
                                "keeping it charged to the budget for retry",
                                old_version,
                                exc_info=True,
                            )
                            continue
                    del self._speco_async_head_paths[old_version]
            if emb_sync_enabled:
                for old_version, old_path in list(
                    self._speco_async_embedding_paths.items()
                ):
                    if (
                        (
                            pending_embed_write is None
                            or old_version != pending_embed_write[0]
                        )
                        and old_version < cutoff
                        and old_version not in pinned
                        and old_version != publishing_version
                    ):
                        if isinstance(old_path, dict):
                            embed_memory_sizes.pop(old_version, None)
                        else:
                            try:
                                old_path.unlink(missing_ok=True)
                            except OSError:
                                logger.warning(
                                    "Could not remove target embedding snapshot "
                                    "version %s; keeping it charged to the budget "
                                    "for retry",
                                    old_version,
                                    exc_info=True,
                                )
                                continue
                        del self._speco_async_embedding_paths[old_version]

        def capture_embedding_snapshot(version):
            nonlocal pending_embed_write
            if not emb_sync_enabled:
                return
            if closed:
                raise RuntimeError("Async target embedding snapshots are closed")
            import torch
            from verl_speco.integration.tensor_wire import (
                copy_versioned_head,
                save_versioned_head,
                submit_versioned_head,
            )

            version = int(version)
            reap_pending_embed_write()
            if version in self._speco_async_embedding_paths:
                return
            get_actor_embedding = getattr(
                self.actor_rollout_wg, "get_actor_embedding_weight", None
            )
            if not callable(get_actor_embedding):
                raise RuntimeError(
                    "Async rollout embedding sync requires "
                    "actor_rollout_wg.get_actor_embedding_weight"
                )
            emb_payload = self._first_non_null(
                self._ray_get_if_needed(get_actor_embedding()) or []
            )
            if not isinstance(emb_payload, dict) or not torch.is_tensor(
                emb_payload.get("weight")
            ):
                raise RuntimeError(
                    "Async rollout requires a metadata-bearing target embedding"
                )
            emb_payload = dict(emb_payload)
            emb_payload["source_target_version"] = version
            embed_path = directory / f"embed-{version}.pt"
            weight = emb_payload["weight"]
            required_bytes = int(weight.numel()) * int(weight.element_size()) + 65536
            if max_embed_bytes or memory_heads == "disk":
                from shutil import disk_usage

                retained_bytes = 0
                if max_embed_bytes:
                    retained_bytes = (
                        sum(embed_memory_sizes.values())
                        if memory_heads == "memory"
                        else sum(
                            (
                                snap.stat().st_size
                                if not isinstance(snap, dict)
                                else embed_memory_sizes[retained_version]
                            )
                            for retained_version, snap in (
                                self._speco_async_embedding_paths.items()
                            )
                        )
                    )
                install_bytes = (
                    2 * required_bytes if memory_heads == "memory" else required_bytes
                )
                pending_bytes = (
                    embed_memory_sizes.get(pending_embed_write[0], 0)
                    if pending_embed_write
                    else 0
                )
                if (
                    max_embed_bytes and retained_bytes + install_bytes > max_embed_bytes
                ) or (
                    memory_heads == "disk"
                    and required_bytes + pending_bytes
                    > disk_usage(embed_path.parent).free
                ):
                    raise RuntimeError(
                        "Insufficient async target-embedding snapshot budget before "
                        f"weight publication (retained_bytes={retained_bytes}, "
                        f"required_bytes={install_bytes}, "
                        f"configured_max_bytes={max_embed_bytes})"
                    )
            if memory_heads == "memory":
                self._speco_async_embedding_paths[version] = copy_versioned_head(
                    emb_payload
                )
                embed_memory_sizes[version] = required_bytes
            elif not embed_memory_sizes and required_bytes <= async_write_max_bytes:
                snapshot = copy_versioned_head(emb_payload)
                future = submit_versioned_head(embed_path, snapshot)
                pending_embed_write = (version, embed_path, future)
                embed_memory_sizes[version] = required_bytes
                self._speco_async_embedding_paths[version] = snapshot
            else:
                save_versioned_head(embed_path, emb_payload)
                self._speco_async_embedding_paths[version] = embed_path

        if emb_sync_enabled:
            self._speco_capture_async_embedding_snapshot = capture_embedding_snapshot

        for name in ("checkpoint_manager", "standalone_checkpoint_manager"):
            manager = getattr(self, name, None)
            if manager is None:
                continue
            original = manager.update_weights

            def update(version, *args, _original=original, **kwargs):
                from verl_speco.integration.tensor_wire import (
                    copy_versioned_head,
                    save_versioned_head,
                    submit_versioned_head,
                )

                nonlocal failed_publication_version, pending_write
                nonlocal publishing_async_version
                if closed:
                    raise RuntimeError("Async target head snapshots are closed")
                version = int(version)
                if failed_publication_version is not None:
                    raise RuntimeError(
                        f"Async target publication for version {failed_publication_version} "
                        "may have partially succeeded. Restart from a consistent checkpoint "
                        "before publishing more weights."
                    )
                if publishing_async_version is not None:
                    raise RuntimeError(
                        f"Async target publication {publishing_async_version} is still in progress"
                    )
                if pending_write is not None:
                    pending_version, pending_path, future = pending_write
                    if future.done():
                        pending_write = None
                        try:
                            future.result()
                        except Exception:
                            # The published version still owns its in-memory head.
                            # Keep charging it until normal version pruning.
                            logger.exception(
                                "Background target head write failed for version %s; "
                                "retaining its in-memory snapshot",
                                pending_version,
                            )
                        else:
                            self._speco_async_head_paths[pending_version] = pending_path
                            del memory_sizes[pending_version]
                reap_pending_embed_write()
                fetch_seconds = save_seconds = 0.0
                queued_write = False
                # Reclaim snapshots whose retention period already expired
                # before reserving disk for a new serving version.
                prune_heads(self.__dict__.get("_speco_head_cutoff", 0), version)
                if version not in self._speco_async_head_paths:
                    fetch_started = time.perf_counter()
                    payload = self._first_non_null(
                        self._ray_get_if_needed(
                            self.actor_rollout_wg.get_actor_lm_head_weight(
                                None, keep_model_on_device=False
                            )
                        )
                        or []
                    )
                    fetch_seconds = time.perf_counter() - fetch_started
                    if not isinstance(payload, dict):
                        raise RuntimeError(
                            "Async rollout requires a metadata-bearing target head"
                        )
                    payload = dict(payload)
                    payload["source_target_version"] = version
                    path = directory / f"{version}.pt"
                    if max_head_bytes or memory_heads == "disk":
                        from shutil import disk_usage

                        retained_bytes = 0
                        if max_head_bytes:
                            retained_bytes = (
                                sum(memory_sizes.values())
                                if memory_heads == "memory"
                                else sum(
                                    (
                                        head.stat().st_size
                                        if not isinstance(head, dict)
                                        else memory_sizes[retained_version]
                                    )
                                    for retained_version, head in self._speco_async_head_paths.items()
                                )
                            )
                        weight = payload.get("weight")
                        if "head_wire" in payload:
                            from verl_speco.integration.tensor_wire import (
                                decode_cpu_tensors,
                            )

                            weight = decode_cpu_tensors(payload["head_wire"])["weight"]
                        required_bytes = weight.numel() * weight.element_size() + 65536
                        # Keep room for both the fetched payload and the
                        # immutable copy while the snapshot is being installed.
                        install_bytes = (
                            2 * required_bytes
                            if memory_heads == "memory"
                            else required_bytes
                        )
                        if (
                            max_head_bytes
                            and retained_bytes + install_bytes > max_head_bytes
                        ) or (
                            memory_heads == "disk"
                            and required_bytes
                            + (memory_sizes[pending_write[0]] if pending_write else 0)
                            > disk_usage(path.parent).free
                        ):
                            raise RuntimeError(
                                "Insufficient async target-head snapshot budget before weight publication "
                                f"(retained_bytes={retained_bytes}, required_bytes={install_bytes}, "
                                f"configured_max_bytes={max_head_bytes})"
                            )
                    save_started = time.perf_counter()
                    if memory_heads == "memory":
                        self._speco_async_head_paths[version] = copy_versioned_head(
                            payload
                        )
                        memory_sizes[version] = required_bytes
                    elif not memory_sizes and required_bytes <= async_write_max_bytes:
                        snapshot = copy_versioned_head(payload)
                        future = submit_versioned_head(path, snapshot)
                        pending_write = (version, path, future)
                        memory_sizes[version] = required_bytes
                        self._speco_async_head_paths[version] = snapshot
                        queued_write = True
                    else:
                        save_versioned_head(path, payload)
                        self._speco_async_head_paths[version] = path
                    save_seconds = time.perf_counter() - save_started
                if emb_sync_enabled:
                    capture_embedding_snapshot(version)
                from inspect import isawaitable

                update_started = time.perf_counter()

                def finish_publication():
                    update_seconds = time.perf_counter() - update_started
                    cutoff = max(
                        version - history + 1,
                        self.__dict__.get("_speco_head_cutoff", 0),
                    )
                    prune_heads(cutoff, version)
                    self._speco_head_cutoff = cutoff
                    paths = self._speco_async_head_paths
                    try:
                        retained_bytes = (
                            sum(memory_sizes.values())
                            if memory_heads == "memory"
                            else sum(
                                memory_sizes[v]
                                if isinstance(path, dict)
                                else path.stat().st_size
                                for v, path in paths.items()
                            )
                        )
                    except OSError:
                        retained_bytes = -1
                    print(
                        f"[speco async target publish] version={version} "
                        f"head_fetch_s={fetch_seconds:.6f} head_save_s={save_seconds:.6f} "
                        f"upstream_update_weights_s={update_seconds:.6f} "
                        f"head_storage={memory_heads} head_write_queued={int(queued_write)} "
                        f"retained_heads={len(paths)} "
                        f"retained_head_bytes={retained_bytes} "
                        f"oldest_head_version={min(paths, default=-1)}",
                        flush=True,
                    )

                try:
                    result = _original(version, *args, **kwargs)
                except BaseException:
                    failed_publication_version = version
                    raise
                if isawaitable(result):
                    publishing_async_version = version

                    async def await_publication():
                        nonlocal failed_publication_version, publishing_async_version
                        try:
                            value = await result
                        except BaseException:
                            # Async failures can also leave replicas on mixed versions.
                            failed_publication_version = version
                            raise
                        finally:
                            publishing_async_version = None
                        finish_publication()
                        return value

                    return await_publication()
                finish_publication()
                return result

            manager.update_weights = update

    def on_init_end(self):
        self._speco_install_async_head_snapshots()
        try:
            result = super().on_init_end()
        except BaseException:
            close_heads = self.__dict__.get("_speco_close_async_head_snapshots")
            if close_heads is not None:
                try:
                    close_heads()
                except Exception:
                    logger.exception(
                        "Async target head cleanup failed after init failure"
                    )
            raise
        online_drafter = bool(
            self.config.actor_rollout_ref.rollout.get("drafter", {}).get(
                "enable_drafter_training", False
            )
        )
        logger.info(
            "SPECO V1 trainer initialized: mode=%s, online_drafter=%s",
            self.trainer_mode,
            online_drafter,
        )
        return result

    def _speco_prefetch_sync_cpu_snapshot(self):
        """Fetch one immutable host snapshot while upstream synchronizes actors."""
        if (
            not getattr(self, "_speco_v1_pending_training", False)
            or str(getattr(self, "device_name", "")) != "cuda"
            or self._speco_rollout_idle_worker_enabled()
            or not self._speco_drafter_schedule_config().publish_async
        ):
            return
        if not self._speco_drafter_training_config().get(
            "gpu_publish_snapshot_prefetch", False
        ):
            return
        if getattr(self, "_speco_publish_snapshot_prefetch", None) is not None:
            raise RuntimeError("Previous publish snapshot prefetch was not consumed")
        worker_group = self._require_speco_worker_group()
        export = getattr(worker_group, "maybe_publish_async", None)
        if not callable(export):
            return
        started = time.perf_counter()
        refs = export(source_step=int(self.global_steps), sync_cpu_only=True)
        self._speco_publish_snapshot_prefetch = {
            "refs": refs,
            "source_step": int(self.global_steps),
            "sync_cpu_only": True,
            "submitted_at": started,
            "submit_sec": time.perf_counter() - started,
        }

    def _speco_sync_rollout_capture_gate(self):
        config = self.__dict__.get("config", getattr(type(self), "config", None))
        if config is None:
            return
        training = (
            config.actor_rollout_ref.rollout.get("drafter", {}).get("training", {})
            or {}
        )
        if not training.get("collect_hidden_states_from_vllm", False):
            return
        if not (training.get("drafter_convergence_freeze") or {}).get("enabled", False):
            return
        allowed = not bool(getattr(self, "_speco_drafter_frozen", False))
        acks = self._speco_rollout_admission_rpc(
            "speco_set_rollout_capture_allowed", allowed
        )
        if not acks or any(
            not isinstance(ack, dict) or ack.get("capture_allowed") is not allowed
            for ack in acks
        ):
            raise RuntimeError(
                "Rollout capture freeze gate was not acknowledged by every server"
            )

    def on_step_end(self):
        if specopd_adapter.enabled(self):
            result = super().on_step_end()
            value = specopd_adapter.driver(self)
            value.finish_step()
            self._pending_sync_metrics = {
                **(getattr(self, "_pending_sync_metrics", None) or {}),
                **value.metrics,
            }
            return result
        if self.__dict__.get("_speco_reference_deferred_batch") is not None:
            # Critic warmup can bypass the actor update hook entirely.
            metrics = {}
            self._speco_finish_deferred_reference_collection(metrics)
            self._pending_sync_metrics = {
                **(getattr(self, "_pending_sync_metrics", None) or {}),
                **metrics,
            }
        prefetcher = self.__dict__.pop("_speco_reference_prefetcher", None)
        if prefetcher is not None:
            prefetcher.close()
        finalizer = self.__dict__.get("_speco_reference_finalizer")
        if finalizer is not None:
            finalizer.drain()
            pending_acks = self.__dict__.get("_speco_pending_reference_acks")
            if pending_acks:
                from verl_speco.integration.rollout_reference import (
                    retry_skipped_acknowledgements,
                )

                from functools import partial

                # The finalizer owns the queue again after submission.
                # Let disk cleanup overlap the next step.
                finalizer.submit(partial(retry_skipped_acknowledgements, pending_acks))
        if self.__dict__.get("_speco_sync_reference_receipts"):
            raise RuntimeError(
                "PPO step ended with unresolved reference commit receipts"
            )
        self.__dict__.pop("_speco_sync_reference_cache", None)
        self.__dict__.pop("_speco_reference_committed_ids", None)
        self._speco_sync_rollout_capture_gate()
        if self._speco_rollout_idle_worker_enabled():
            started = time.perf_counter()
            upstream_seconds = 0.0
            parent = super().on_step_end

            def timed_parent():
                nonlocal upstream_seconds
                upstream_started = time.perf_counter()
                try:
                    return parent()
                finally:
                    upstream_seconds += time.perf_counter() - upstream_started

            try:
                return self._speco_v1_bubble_step_end(timed_parent)
            finally:
                if getattr(self, "_speco_pending_request_accept_len_payloads", None):
                    self._speco_flush_request_accept_len_payloads()
                elapsed = time.perf_counter() - started
                self._speco_v1_record_timing(
                    "drafter_v1_upstream_step_end", upstream_seconds
                )
                self._speco_v1_record_timing("drafter_v1_step_end_total", elapsed)
                checkpoint_seconds = self._speco_v1_timings.get(
                    "drafter_v1_checkpoint", 0.0
                )
                checkpoint_restore_seconds = self._speco_v1_timings.get(
                    "checkpoint_rollout_restore", 0.0
                )
                self._speco_v1_record_timing(
                    "drafter_v1_publish_blocking",
                    elapsed
                    - upstream_seconds
                    - checkpoint_seconds
                    - checkpoint_restore_seconds,
                )
        try:
            lifecycle_started = time.perf_counter()
            opd_async = (
                self._speco_v1_opd_config() and self._speco_v1_async_rollout_enabled()
            )
            if opd_async and self.config.trainer.v1.trainer_mode == "separate_async":
                self._speco_rollout_admission_rpc("speco_close_rollout_admission")
                self._speco_colocate_admission_closed = True
                self.standalone_checkpoint_manager.abort_replicas()
                self._speco_rollout_admission_rpc("speco_wait_rollout_idle", True)
            self._speco_prefetch_sync_cpu_snapshot()
            prefetch_submitted = bool(
                (self.__dict__.get("_speco_publish_snapshot_prefetch") or {}).get(
                    "sync_cpu_only", False
                )
            )
            upstream_started = time.perf_counter()
            result = super().on_step_end()
            upstream_elapsed = time.perf_counter() - upstream_started
            # Native colocate_async resumes the engine during target sync.
            # Keep ordinary requests behind admission until both probe arms
            # and the drafter publication have settled at that fixed target.
            if getattr(self, "_speco_v1_pending_training", False):
                with _rl_insight_trace_state(
                    "drafter/publish",
                    state_lane_id=_SPECO_RL_INSIGHT_TRAINER_LANE,
                    global_step=getattr(self, "global_steps", None),
                    trained=1,
                    deferred=True,
                ):
                    publish_metrics = self._speco_finalize_v1_drafter_publish()
            else:
                publish_metrics = self._speco_finalize_v1_drafter_publish()
            if self.__dict__.get("device_name") == "cuda":
                # Inclusive lifecycle spans: do not sum with update_weights.
                publish_metrics.update(
                    {
                        "timing_s/drafter_v1_upstream_step_end": upstream_elapsed,
                        "drafter/sync_snapshot_prefetch_submitted": int(
                            prefetch_submitted
                        ),
                        "timing_s/drafter_v1_step_end_total": (
                            time.perf_counter() - lifecycle_started
                        ),
                    }
                )
            if publish_metrics:
                self._pending_sync_metrics = {
                    **(getattr(self, "_pending_sync_metrics", None) or {}),
                    **publish_metrics,
                }
            return result
        finally:
            if getattr(self, "_speco_colocate_admission_closed", False):
                self._speco_rollout_admission_rpc("speco_resume_rollout_admission")
                self._speco_colocate_admission_closed = False

    def _save_checkpoint(self):
        if self._speco_rollout_idle_worker_enabled():
            session = self._speco_bubble_session()
            session.close("v1_checkpoint")
            if self._speco_checkpoint_pending_quota() or session.pending:
                self._speco_deferred_checkpoint_step = int(self.global_steps)
                return None
            if not getattr(self, "_speco_colocate_admission_closed", False):
                with self._speco_v1_quiescent_boundary(charge_cost=False):
                    with self._speco_v1_checkpoint_replicas_asleep():
                        return self._save_checkpoint()
        if (
            getattr(self, "_speco_last_checkpoint_saved_step", None)
            == self.global_steps
        ):
            return None
        if self._speco_rollout_idle_worker_enabled():
            from verl_speco.trainer.v1.checkpoint_commit import (
                begin_checkpoint_commit,
                commit_latest,
                defer_native_checkpoint_commit,
                validate_checkpoint_step,
            )

            root = self.config.trainer.default_local_dir
            validate_checkpoint_step(root, self.global_steps)
            # Worker configs were serialized during setup. This scope defers
            # the native driver's pointer/retention only, not worker writes.
            with defer_native_checkpoint_commit(
                self.config, use_critic=self.use_critic, root=root
            ):
                begin_checkpoint_commit(root, self.global_steps)
                result = self._speco_save_v1_checkpoint_components()
            commit_latest(root, self.global_steps)
        else:
            result = self._speco_save_v1_checkpoint_components()
        self._speco_last_checkpoint_saved_step = self.global_steps
        self._speco_deferred_checkpoint_step = None
        if self._speco_rollout_idle_worker_enabled():
            self._speco_finalize_v1_checkpoint_retention()
        return result

    def _speco_finalize_v1_checkpoint_retention(self):
        from verl_speco.trainer.v1.checkpoint_commit import (
            committed_steps,
            prune_checkpoint_roles,
        )
        from verl.trainer.ppo.utils import Role

        root = str(self.config.trainer.default_local_dir)
        steps = committed_steps(root, int(self.global_steps))
        groups = [(self.actor_rollout_wg, "actor", "max_actor_ckpt_to_keep")]
        if self.use_critic:
            groups.append((self.critic_wg, str(Role.Critic), "max_critic_ckpt_to_keep"))
        refs = []
        for group, role, setting in groups:
            keep = (
                1
                if self.config.trainer.get("remove_previous_ckpt_in_save", False)
                else self.config.trainer.get(setting)
            )
            if not isinstance(keep, int) or keep <= 0:
                continue
            refs.extend(
                worker.execute_with_func_generator.remote(
                    prune_checkpoint_roles,
                    root,
                    steps,
                    role,
                    keep,
                    int(self.global_steps),
                )
                for worker in group.workers
            )
        self._ray_get_if_needed(refs)

    def _speco_save_v1_checkpoint_components(self):
        drafter_results = None
        if self._speco_online_enabled_from_config(self.config):
            self._speco_wait_pending_drafter_publish()
            drafter_results = self._speco_save_drafter_checkpoint(wait=True)
            self._speco_freeze_save_state()
        result = super()._save_checkpoint()
        if (
            getattr(self, "_speco_colocate_admission_closed", False)
            and self._speco_v1_async_rollout_enabled()
            and self._speco_freeze_branch_config().get("enabled", False)
        ):
            queue_path = os.path.join(
                self._speco_v1_checkpoint_directory(), "transfer_queue"
            )
            if not os.path.isdir(queue_path) or not os.listdir(queue_path):
                raise RuntimeError(
                    "Async freeze branch is incomplete: TransferQueue snapshot is missing"
                )
            self._speco_v1_async_checkpoint_evidence = {
                "transfer_queue": queue_path,
                "checkpoint_step": int(self.global_steps),
                "inflight_prompts_reissued_on_resume": True,
            }
        if self._speco_online_enabled_from_config(self.config):
            feature_store = self._speco_snapshot_v1_feature_store_checkpoint()
            self._speco_write_v1_joint_checkpoint_manifest(
                drafter_results=drafter_results,
                feature_store=feature_store,
            )
            self._speco_save_adaptive_state()
        return result

    def on_sample_end(self):
        if self._speco_rollout_idle_worker_enabled():
            started = time.perf_counter()
            self._speco_record_rollout_idle_metrics(
                self._speco_bubble_session().close("v1_sample_end")
            )
            self._speco_v1_record_timing(
                "drafter_v1_sample_end", time.perf_counter() - started
            )
            return super().on_sample_end()
        if not (
            self._speco_colocate_probe_boundary_enabled()
            or (
                self._speco_v1_opd_config()
                and self.config.trainer.v1.get("trainer_mode", "sync")
                == "colocate_async"
            )
        ):
            return super().on_sample_end()
        self._speco_rollout_admission_rpc("speco_close_rollout_admission")
        self._speco_colocate_admission_closed = True
        try:
            # Wait only for serving RPCs after abort, not for TQ agent loops:
            # those loops can be waiting to retry when cards are returned.
            self.checkpoint_manager.abort_replicas()
            if self._speco_v1_opd_config():
                self._speco_rollout_admission_rpc("speco_wait_rollout_idle", True)
            else:
                self._speco_rollout_admission_rpc("speco_wait_rollout_idle")
            self.checkpoint_manager.sleep_replicas()
            # The V1-only upstream stops rollout profiling in on_sample_end.
            # Older supported releases have no separate rollout stop hook.
            if getattr(self, "curr_step_profile", False):
                stop = getattr(self, "_stop_rollout_profiling", None)
                if callable(stop):
                    stop()
        except BaseException:
            self._speco_rollout_admission_rpc("speco_resume_rollout_admission")
            self._speco_colocate_admission_closed = False
            raise

    def _speco_colocate_probe_boundary_enabled(self):
        training = self._speco_drafter_training_config() or {}
        return str(
            self.config.trainer.v1.get("trainer_mode", "sync")
        ).lower() == "colocate_async" and bool(
            training.get("drafter_convergence_freeze", {}).get("enabled", False)
        )

    def _speco_rollout_admission_rpc(self, method, *args, include_hybrid=False):
        import ray

        if (
            self._speco_v1_opd_config()
            and self.config.trainer.v1.get("trainer_mode", "sync") == "separate_async"
        ):
            servers = list(self.standalone_server_manager.server_handles)
            if include_hybrid:
                # Upstream also pools hybrid servers during the initial warmup.
                servers.extend(self._speco_v1_probe_servers())
        else:
            servers = self._speco_v1_probe_servers()
        if not servers:
            raise RuntimeError(
                "V1 rollout admission requires initialized serving replicas"
            )
        return ray.get([getattr(server, method).remote(*args) for server in servers])

    def prepare_step(self):
        """Avoid creating an unconsumed rollout at the async loop boundary.

        V1 calls ``prepare_step`` before sampling the current batch.  In
        ``colocate_async`` that method submits a batch which becomes
        unconsumed at the final loop boundary, because upstream ``fit``
        returns immediately after the step.  Its agent-loop request then
        races Ray's rollout-server teardown and surfaces as an
        ``ActorDiedError`` or vLLM ``EngineDeadError``.

        Sync mode must retain the parent behavior because it creates the batch
        consumed by the current step rather than maintaining an async prefetch
        buffer.  ``separate_async`` must also retain its parent behavior: its
        final ``prepare_step`` submits the batch that is consumed by the final
        update, then waits for it and switches hybrid workers back to trainer
        mode.  The V1 agent-loop drain in ``fit`` makes any post-final queued
        work safe before teardown.
        """
        self._speco_sync_rollout_capture_gate()
        mode = str(self.config.trainer.v1.get("trainer_mode", "sync")).lower()
        is_last_step = int(self.global_steps) >= int(self.total_training_steps)
        if mode == "colocate_async" and is_last_step:
            logger.info(
                "SPECO V1 skipping final async rollout prefetch at step=%s; "
                "the batch cannot be consumed before trainer teardown",
                self.global_steps,
            )
            return {}
        return super().prepare_step()

    @staticmethod
    def _speco_v1_drain_agent_loop(agent_loop_manager: Any) -> int:
        """Wait for all requests submitted before V1 destroys rollout actors."""
        workers = list(getattr(agent_loop_manager, "agent_loop_workers", None) or [])
        drain_refs = []
        for worker in workers:
            drain = getattr(worker, "speco_drain", None)
            remote = getattr(drain, "remote", None)
            if callable(remote):
                drain_refs.append(remote())
        if not drain_refs:
            return 0

        import ray

        ray.get(drain_refs)
        logger.info(
            "SPECO V1 drained %s agent-loop workers before rollout teardown",
            len(drain_refs),
        )
        return len(drain_refs)

    def _speco_v1_shutdown_dataloaders(self) -> int:
        """Stop StatefulDataLoader workers before the owning Ray task exits.

        verl V1 keeps the training iterator alive in ``train_dataloader_it``.
        If it is left for Ray process teardown, Ray kills the iterator's child
        processes and PyTorch's SIGCHLD handler reports a misleading
        ``DataLoader worker ... is killed by signal: Killed`` after the final
        training step.  StatefulDataLoader currently exposes worker shutdown on
        its iterator, so clean up every live iterator while the task is still
        in normal Python control flow.
        """
        holders = [(self, "train_dataloader_it")]
        for loader_name in ("train_dataloader", "val_dataloader"):
            loader = getattr(self, loader_name, None)
            if loader is not None:
                holders.append((loader, "_iterator"))

        shutdown_count = 0
        seen: set[int] = set()
        for owner, attribute in holders:
            iterator = getattr(owner, attribute, None)
            if iterator is None or id(iterator) in seen:
                continue
            seen.add(id(iterator))
            shutdown_workers = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown_workers):
                shutdown_workers()
                shutdown_count += 1

        # Drop all references after shutdown so a later destructor cannot race
        # Ray teardown or attempt to close the same multiprocessing iterator.
        for owner, attribute in holders:
            if hasattr(owner, attribute):
                setattr(owner, attribute, None)

        if shutdown_count:
            logger.info(
                "SPECO V1 shut down %s DataLoader iterator(s) before Ray teardown",
                shutdown_count,
            )
        return shutdown_count

    def _init_v1_speco_drafter_workers(self):
        from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
        from verl.trainer.ppo.utils import Role
        from verl_speco.workers import SpecoWorker

        actor_role = next(
            (
                role
                for role in (Role.Actor, Role.ActorRolloutRef, Role.ActorRollout)
                if role in self.role_worker_mapping
            ),
            None,
        )
        if actor_role is None:
            raise RuntimeError("SPECO V1 drafter requires an Actor resource pool")
        resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        worker_cls = self.speco_worker_cls or SpecoWorker
        remote_worker_cls = (
            worker_cls
            if hasattr(worker_cls, "__ray_actor_class__")
            else __import__("ray").remote(worker_cls)
        )
        drafter_cls = RayClassWithInitArgs(
            cls=remote_worker_cls,
            config=self.config.actor_rollout_ref,
            role="drafter",
            device_name=self.config.trainer.device,
            require_resource_identity=self._speco_rollout_idle_worker_enabled(),
        )
        worker_group = RayWorkerGroup(
            resource_pool=resource_pool,
            ray_cls_with_init=drafter_cls,
            name_prefix="speco_v1_drafter",
            device_name=self.config.trainer.device,
        )
        worker_group.init_model()
        self.attach_speco_worker_group(worker_group)

    def _speco_resolve_reference_for_training(self, reference):
        from collections import deque
        from verl_speco.integration.rollout_reference import resolve_for_training

        reasons = self.__dict__.setdefault("_speco_reference_skip_reasons", deque())
        return resolve_for_training(reference, on_skip=reasons.append)

    def _speco_v1_batch_data(self, batch):
        import transfer_queue as tq
        from verl.protocol import DataProto
        from verl_speco.trainer.v1.batch_adapter import to_legacy_padded_batch

        fields = ["prompts", "responses", "input_ids", "response_mask", "position_ids"]
        if bool(
            self.config.actor_rollout_ref.rollout.get("calculate_log_probs", False)
        ):
            fields.append("rollout_log_probs")
        if bool(
            self.config.actor_rollout_ref.rollout.get(
                "enable_rollout_routing_replay", False
            )
        ):
            fields.append("routed_experts")
        # Fetch metadata with its token row in the same TQ response.
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=[*fields, "extra_fields"],
        )
        pad_token_id = getattr(getattr(self, "tokenizer", None), "pad_token_id", 0)
        result = DataProto(batch=to_legacy_padded_batch(data, pad_token_id or 0))
        cells = data.get("extra_fields", [])
        if hasattr(cells, "tolist"):
            cells = cells.tolist()
        import numpy as np

        request_fields = [getattr(cell, "data", cell) for cell in cells]
        if self._speco_v1_opd_config() and len(request_fields) != len(result):
            raise ValueError("Draft-OPD request metadata row count differs from batch")
        # Upstream balances V1 batches with synthetic zero-loss trajectories.
        # Their extra_fields are copied from a real trajectory, including its
        # request ID/counters. Keep those actor rows, but never count them as
        # serving requests or hard-sampling evidence.
        tags = getattr(batch, "tags", [])
        padding = [
            bool(tags[index].get("is_padding", False)) if index < len(tags) else False
            for index in range(len(request_fields))
        ]
        result.meta_info["speco_v1_padding_rows"] = sum(padding)
        result.non_tensor_batch["_speco_v1_is_padding"] = np.asarray(
            padding, dtype=bool
        )
        result.non_tensor_batch["_specopd_padding"] = np.asarray(padding, dtype=bool)
        rollout_capture = bool(
            (
                self.config.actor_rollout_ref.rollout.get("drafter", {}).get(
                    "training", {}
                )
                or {}
            ).get("collect_hidden_states_from_vllm", False)
        )
        if rollout_capture:
            if os.getenv("SPECO_CAPTURE_DIAGNOSTICS") == "1":
                rows = []
                for index, cell in enumerate(request_fields):
                    fields = cell if isinstance(cell, dict) else {}
                    sample = fields.get("drafter_sample")
                    metadata = sample if isinstance(sample, dict) else {}
                    plan = metadata.get("plan") or {}
                    rows.append(
                        {
                            "row": index,
                            "padding": padding[index],
                            "request_id": fields.get("_speco_vllm_request_id"),
                            "has_sample": sample is not None,
                            "sample_request_id": metadata.get("request_id"),
                            "sample_id": metadata.get("_speco_sample_id")
                            or plan.get("sample_id"),
                        }
                    )
                print(
                    f"[speco TQ capture] step={self.global_steps} batch_rows={len(result)} "
                    f"metadata_rows={len(request_fields)} rows={json.dumps(rows, default=str)}",
                    flush=True,
                )

            # Keep true lengths so a captured suffix cannot match synthetic padding.
            result.non_tensor_batch["_speco_response_lengths"] = np.asarray(
                [row.numel() for row in data["responses"].unbind()], dtype=np.int64
            )
            cache = self.__dict__.setdefault("_speco_sync_reference_cache", {})
            if cache.get("step") != self.global_steps:
                cache.clear()
                cache["step"] = self.global_steps
            prefetcher = self.__dict__.get("_speco_reference_prefetcher")
            prepared = {}
            if prefetcher is not None:
                references = [
                    cell["drafter_sample"]
                    for index, cell in enumerate(request_fields)
                    if not padding[index]
                    and isinstance(cell, dict)
                    and isinstance(cell.get("drafter_sample"), dict)
                    and cell["drafter_sample"].get("kind")
                    == "speco_rollout_reference_v1"
                ]
                prepared = prefetcher.drain_ready(references)
            converted = []
            for index, cell in enumerate(request_fields):
                reference = (
                    cell.get("drafter_sample") if isinstance(cell, dict) else None
                )
                if (
                    not padding[index]
                    and isinstance(reference, dict)
                    and reference.get("kind") == "speco_rollout_reference_v1"
                ):
                    identity = reference["plan"]["sample_id"]
                    signature = (
                        reference.get("request_id"),
                        reference.get("target_version"),
                        repr(sorted(reference["plan"].items())),
                        tuple(reference.get("prompt", [])),
                        tuple(reference.get("response", [])),
                        json.dumps(reference.get("budget"), sort_keys=True),
                    )
                    signatures = cache.setdefault("reference_signatures", {})
                    if identity in signatures and signatures[identity] != signature:
                        raise RuntimeError(
                            "Conflicting duplicate rollout reference identity"
                        )
                    signatures[identity] = signature
                    if identity not in cache:
                        if prefetcher is None:
                            cache[identity] = (
                                self._speco_resolve_reference_for_training(reference)
                            )
                        else:
                            key = prefetcher.identity(reference)
                            cache[identity] = (
                                prepared[key]
                                if key in prepared
                                else prefetcher.take(reference)
                            )
                        self.__dict__.setdefault("_speco_sync_reference_receipts", {})[
                            identity
                        ] = reference
                    cell = {**cell, "drafter_sample": cache[identity]}
                converted.append(cell)
            request_fields = converted
        rollout_fields = (
            ("drafter_sample", "_speco_capture_rows", "_speco_capture_skipped_capacity")
            if rollout_capture
            else ()
        )
        for key in (
            *rollout_fields,
            "_speco_rollout_hidden_session",
            PROPOSAL_KEY,
            "_verl_request_mean_accept_len",
            TRACE_KEY,
            "_speco_vllm_request_id",
            "_speco_vllm_request_verify_rounds",
            "_speco_vllm_request_accepted_tokens",
            "_speco_vllm_request_completion_index",
            "_speco_vllm_request_elapsed_sec",
            "_speco_drafter_revision_min",
            "_speco_drafter_revision_max",
            "_speco_drafter_revision_stats",
        ):
            values = [
                cell.get(key) if isinstance(cell, dict) and not padding[index] else None
                for index, cell in enumerate(request_fields)
            ]
            if len(values) == len(result):
                result.non_tensor_batch[key] = np.asarray(values, dtype=object)
        if self._speco_v1_opd_config():
            from verl_speco.integration.verify_trace import trace_staleness

            from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

            training = self.config.actor_rollout_ref.rollout.drafter.training
            hidden_rows = (
                SpecoRayPPOTrainer._speco_oldlogprob_window_train_rows(training) + 1
            )
            prompt_width = result.batch["prompts"].shape[1]
            mask = result.batch["attention_mask"]
            target = max(0, int(self.global_steps) - 1)
            revision = self.__dict__.get("_speco_v1_opd_drafter_revision", 0)
            for name in ("policy_lag", "drafter_lag", "mixed_revision_turns"):
                result.non_tensor_batch[f"_speco_opd_{name}"] = np.zeros(
                    len(result), dtype=int
                )
            for index, trace in enumerate(result.non_tensor_batch[TRACE_KEY]):
                if padding[index]:
                    continue
                # Match collection eligibility before requiring version evidence.
                # Empty aborts intentionally carry no trace turn.
                if (
                    int(mask[index, :prompt_width].sum().item()) <= 0
                    or int(mask[index, prompt_width:].sum().item()) < hidden_rows
                ):
                    continue
                request_id = result.non_tensor_batch["_speco_vllm_request_id"][index]
                context = f"step={self.global_steps}, batch_idx={index}, request_id={request_id}"
                tag = tags[index].get("min_global_steps") if index < len(tags) else None
                try:
                    policy, drafter, mixed = trace_staleness(
                        trace,
                        target_version=target,
                        drafter_revision=revision,
                        policy_tag=tag,
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Draft-OPD trace invalid at {context}: {exc}"
                    ) from exc
                result.non_tensor_batch[TRACE_KEY][index] = {
                    **trace,
                    "target_revision_min": target - policy,
                }
                result.non_tensor_batch["_speco_opd_policy_lag"][index] = policy
                result.non_tensor_batch["_speco_opd_drafter_lag"][index] = drafter
                result.non_tensor_batch["_speco_opd_mixed_revision_turns"][index] = (
                    mixed
                )
        return data, result

    def _speco_observe_async_revision_evidence(self, evidence, metrics):
        import numpy as np
        from verl.protocol import DataProto
        from verl_speco.integration.partial_rollout_stats import (
            group_serving_revision_evidence,
        )

        current = self._speco_freeze_policy.drafter_version
        groups, matched = group_serving_revision_evidence(
            evidence.non_tensor_batch, len(evidence), current
        )
        metrics["drafter/freeze_revision_matched_rows"] = matched
        metrics["drafter/freeze_revision_excluded_rows"] = len(evidence) - matched
        versions = sorted(groups) or [current]
        opportunity = bool(self._speco_should_train_drafter_this_step())
        try:
            for position, version in enumerate(versions):
                rows = groups.get(version, [])
                projection = DataProto(
                    non_tensor_batch={
                        "_speco_vllm_request_id": np.array(
                            [row["id"] for row in rows], dtype=object
                        ),
                        "_verl_request_mean_accept_len": np.array(
                            [row["mean"] for row in rows]
                        ),
                    },
                    meta_info={
                        "metrics": {
                            "response_length/mean": sum(row["tokens"] for row in rows)
                            / len(rows)
                            if rows
                            else 0.0
                        }
                    },
                )
                self._speco_populate_request_accept_len_records(projection)
                self._speco_observe_rollout_evidence(
                    projection,
                    version,
                    generation_seconds=sum(row["seconds"] for row in rows),
                    opportunity_this_step=opportunity and position == len(versions) - 1,
                )
        finally:
            # Hard sampling/PPO retain complete original trajectories; only
            # freeze windows use per-request, per-serving-revision projections.
            self._speco_populate_request_accept_len_records(evidence)

    def _speco_route_late_references(self, evidence, receipts, plan, metrics):
        """Keep bounded, validated CPU samples with their original receipts until consumed or expired."""
        from types import SimpleNamespace
        from verl_speco.trainer.v1.feature_adapter import (
            validate_async_rollout_versions,
        )

        pending = self.__dict__.setdefault("_speco_late_references", {})
        current = [
            s for s in evidence.non_tensor_batch["drafter_sample"] if s is not None
        ]
        from collections import Counter

        if (
            any(s["_speco_sample_id"] in pending for s in current)
            or pending.keys() & receipts.keys()
        ):
            raise RuntimeError("Duplicate rollout reference across PPO steps")
        interval_skip = plan.reason == "interval_not_reached"
        age_limit = self._speco_drafter_schedule_config().sample_last_n_steps
        eligible = []
        released = 0
        for identity, (sample, reference, _) in list(pending.items()):
            if self.global_steps - sample["global_step"] >= age_limit or not (
                plan.collect or interval_skip
            ):
                if reference is not None:
                    receipts[identity] = reference
                del pending[identity]
                released += 1
            elif plan.collect:
                eligible.append(sample)
        metrics["drafter/late_reference_input_inline"] = sum(
            s["_speco_sample_id"] not in receipts for s in current
        )
        if plan.collect:
            eligible.extend(
                s for s in current if self.global_steps - s["global_step"] < age_limit
            )
        counts = Counter(sample["target_version"] for sample in eligible)
        if counts:
            version = max(counts, key=lambda v: (counts[v], v))
            eligible = [s for s in eligible if s["target_version"] == version]
            validate_async_rollout_versions(
                eligible, self._speco_async_head_paths, self.global_steps
            )
            emb_paths = self.__dict__.get("_speco_async_embedding_paths")
            if emb_paths is not None:
                validate_async_rollout_versions(
                    eligible,
                    emb_paths,
                    self.global_steps,
                    snapshot_label="embedding",
                )
        selected = {sample["_speco_sample_id"] for sample in eligible}
        carried = selected.intersection(pending)
        for identity in carried:
            reference = pending.pop(identity)[1]
            if reference is not None:
                receipts[identity] = reference

        limit = int(os.getenv("SPECO_REFERENCE_PREFETCH_MAX_BYTES", str(256 << 20)))
        retained = sum(entry[2] for entry in pending.values())
        capacity_skips = 0
        if interval_skip or plan.collect:
            for sample in current:
                identity = sample["_speco_sample_id"]
                if (
                    identity in selected
                    or self.global_steps - sample["global_step"] >= age_limit
                ):
                    continue
                storages = {
                    value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
                    for value in sample.values()
                    if hasattr(value, "untyped_storage")
                }
                size = sum(storages.values())
                if retained + size > limit or len(pending) >= 1024:
                    capacity_skips += 1
                    continue
                pending[identity] = (sample, receipts.pop(identity, None), size)
                retained += size
        metrics["drafter/late_reference_released_unused"] = released
        metrics["drafter/late_reference_capacity_skipped"] = capacity_skips
        metrics["drafter/late_reference_selected"] = len(carried)
        metrics["drafter/late_reference_retained"] = len(pending)
        if interval_skip:
            metrics["drafter/late_reference_pending"] = len(pending)
            return evidence
        return SimpleNamespace(non_tensor_batch={"drafter_sample": eligible})

    def _compute_old_log_prob(self, batch, metrics, *, _reference_resume=False):
        if specopd_adapter.enabled(self):
            if specopd_adapter.driver(self).update_due:
                return specopd_adapter.old_log_prob(self, batch, metrics)
            return super()._compute_old_log_prob(batch, metrics)
        # Only the opt-in sync reference path changes ordering: give serving
        # background preparation the parent old-logprob compute window. This
        # does not update actor parameters or alter the actor collection branch.
        reference_training = (
            self.config.actor_rollout_ref.rollout.get("drafter", {}).get("training", {})
            or {}
        )
        if reference_training.get("collect_hidden_states_from_rollout", False):
            if int(getattr(self, "local_trigger_step", 0)) != 0:
                return super()._compute_old_log_prob(batch, metrics)
            from verl_speco.trainer.v1.online_rollout_ingest import (
                collect_rollout_hidden,
                prefetch_rollout_hidden,
            )

            if reference_training.get("rollout_hidden_node_local", False):
                from contextlib import closing

                with closing(
                    prefetch_rollout_hidden(self, batch, metrics)
                ) as collection:
                    next(collection, None)
                    actor_started = time.perf_counter()
                    result = super()._compute_old_log_prob(batch, metrics)
                    metrics["timing_s/green_oldlogprob_actor"] = (
                        time.perf_counter() - actor_started
                    )
                    next(collection, None)
                    return result
            collect_rollout_hidden(self, batch, metrics)
            return super()._compute_old_log_prob(batch, metrics)
        parent_computed = rollout_reference_enabled(reference_training)
        parent_result = batch if _reference_resume else None
        if parent_computed and not _reference_resume:
            if self.__dict__.get("_speco_reference_deferred_batch") is not None:
                raise RuntimeError(
                    "Deferred reference collection must drain before the next PPO batch"
                )
            # Fetch only control handles on the trainer thread. Background jobs
            # perform file/CPU work and never touch TQ or actor collectives.
            import transfer_queue as tq
            from verl_speco.integration.rollout_reference import (
                ReferencePrefetcher,
            )

            prefetcher = self.__dict__.get("_speco_reference_prefetcher")
            if prefetcher is None:
                prefetcher = self._speco_reference_prefetcher = ReferencePrefetcher(
                    resolver=self._speco_resolve_reference_for_training
                )
            controls = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["extra_fields"],
            ).get("extra_fields", [])
            prefetch_admitted = prefetch_deferred = 0
            tags = getattr(batch, "tags", [])
            for index, cell in enumerate(controls):
                if index < len(tags) and tags[index].get("is_padding", False):
                    continue
                cell = getattr(cell, "data", cell)
                reference = (
                    cell.get("drafter_sample") if isinstance(cell, dict) else None
                )
                if (
                    isinstance(reference, dict)
                    and reference.get("kind") == "speco_rollout_reference_v1"
                ):
                    from verl_speco.transport.drafter_sample_protocol import (
                        validate_rollout_reference,
                    )

                    validate_rollout_reference(reference)
                    if prefetcher.submit(reference, defer=True):
                        prefetch_admitted += 1
                    else:
                        prefetch_deferred += 1
            metrics["drafter/rollout_prefetch_admitted"] = prefetch_admitted
            metrics["drafter/rollout_prefetch_deferred"] = prefetch_deferred
            started = time.perf_counter()
            parent_result = super()._compute_old_log_prob(batch, metrics)
            metrics["timing_s/drafter_rollout_parent_oldlogprob"] = (
                time.perf_counter() - started
            )
            batch = parent_result
            from verl_speco.trainer.scheduler import DrafterScheduler

            if (
                DrafterScheduler.reference_collection_boundary(reference_training)
                == "before_actor_update"
            ):
                self._speco_reference_deferred_batch = (int(self.global_steps), batch)
                metrics["drafter/reference_collection_deferred"] = 1
                return parent_result
        if (
            parent_computed
            and self.__dict__.get("_speco_reference_prefetcher") is not None
        ):
            metrics.update(self._speco_reference_prefetcher.boundary_metrics())
        evidence = None
        if self._speco_rollout_idle_worker_enabled():
            _, evidence = self._speco_v1_batch_data(batch)
            # Bubble bypasses the inline actor-update logger. Observe every
            # local batch, including frozen steps with feature capture off.
            self._speco_log_request_accept_len_variance_from_batch(
                evidence, source="v1_oldlogprob"
            )
        policy = getattr(self, "_speco_freeze_policy", None)
        if (
            policy is not None
            and getattr(self, "_speco_v1_evidence_step", None) != self.global_steps
        ):
            if evidence is None:
                _, evidence = self._speco_v1_batch_data(batch)
            metrics["drafter/request_padding_rows"] = evidence.meta_info[
                "speco_v1_padding_rows"
            ]
            self._speco_populate_request_accept_len_records(evidence)
            if (
                self._speco_colocate_probe_boundary_enabled()
                or self._speco_rollout_idle_worker_enabled()
            ):
                self._speco_observe_async_revision_evidence(evidence, metrics)
            else:
                self._speco_observe_rollout_evidence(evidence, policy.drafter_version)
            self._speco_v1_evidence_step = self.global_steps
            metrics.update(self._speco_freeze_metrics())
        if (
            self.config.actor_rollout_ref.rollout.get("drafter", {}).get("training", {})
            or {}
        ).get("collect_hidden_states_from_vllm", False):
            evidence_started = time.perf_counter()
            if evidence is None:
                _, evidence = self._speco_v1_batch_data(batch)
                metrics["timing_s/drafter_rollout_tq_fetch_convert"] = (
                    time.perf_counter() - evidence_started
                )
            from verl_speco.trainer.v1.feature_adapter import validate_rollout_samples

            validation_started = time.perf_counter()
            async_capture = self._speco_async_rollout_capture_enabled()
            route_versions = (
                parent_computed
                and async_capture
                and int(getattr(self, "parameter_sync_step", 1)) == 1
                and not self._speco_rollout_idle_worker_enabled()
            )
            if async_capture:
                from verl_speco.trainer.v1.feature_adapter import (
                    validate_async_rollout_versions,
                )

                # Keep PPO row alignment and let the normal receipt path ACK expired references.
                rows = evidence.non_tensor_batch.get("drafter_sample", [])
                cutoff = self.__dict__.get("_speco_head_cutoff", 0)
                emb_paths = self.__dict__.get("_speco_async_embedding_paths")
                expired = 0
                for index, sample in enumerate(rows):
                    version = (
                        sample.get("target_version") if sample is not None else None
                    )
                    if (
                        type(version) is int
                        and 0 <= version < cutoff
                        and (
                            version not in self._speco_async_head_paths
                            or (emb_paths is not None and version not in emb_paths)
                        )
                    ):
                        rows[index] = None
                        expired += 1
                metrics["drafter/expired_head_samples"] = expired
                validate_async_rollout_versions(
                    rows,
                    self._speco_async_head_paths,
                    self.global_steps,
                    allow_mixed=route_versions,
                )
                if emb_paths is not None:
                    validate_async_rollout_versions(
                        rows,
                        emb_paths,
                        self.global_steps,
                        allow_mixed=route_versions,
                        snapshot_label="embedding",
                    )
            # Keep PPO rows and receipts intact. Unselected references follow
            # the existing negative receipt path, including deferred collection.
            rejected = validate_rollout_samples(
                evidence,
                self.global_steps,
                allow_stale=async_capture,
                reject_misaligned=True,
            )
            metrics["drafter/rejected_response_mismatch"] = rejected
            metrics["timing_s/drafter_rollout_validate"] = (
                time.perf_counter() - validation_started
            )
            collection_started = time.perf_counter()
            if parent_computed:
                self._speco_last_collection_outcome = None
            receipts = self.__dict__.get("_speco_sync_reference_receipts", {})
            capture_plan = None
            collection_evidence = evidence
            if route_versions:
                receipts = self.__dict__.setdefault(
                    "_speco_sync_reference_receipts", {}
                )
                capture_plan = self._speco_plan_drafter_collection(
                    self._speco_rollout_collection_source()
                )
                collection_evidence = self._speco_route_late_references(
                    evidence, receipts, capture_plan, metrics
                )
            transaction_references = list(receipts.values()) if parent_computed else []
            if transaction_references:
                from verl_speco.integration.rollout_reference import begin_collection

                begin_collection(transaction_references)
            collect_started = time.perf_counter()
            if parent_computed:
                metrics["timing_s/reference_begin_receipts"] = (
                    collect_started - collection_started
                )
                pool = self.__dict__.get("_speco_reference_prefetcher")
                if pool is not None:
                    metrics["drafter/reference_sync_resolves"] = pool.sync_resolves
                    metrics["timing_s/reference_sync_resolve"] = pool.sync_resolve_s
                    metrics["timing_s/reference_future_wait"] = pool.future_wait_s
            dispatch_rows = {}
            if parent_computed:
                self._speco_reference_dispatch_rows = dispatch_rows
                self._speco_reference_dispatch_timings = metrics
            try:
                if capture_plan is None:
                    collected = self._speco_collect_generation_samples(evidence)
                else:
                    collected = self._speco_collect_generation_samples(
                        collection_evidence, collection_plan=capture_plan
                    )
            finally:
                self.__dict__.pop("_speco_reference_dispatch_rows", None)
                self.__dict__.pop("_speco_reference_dispatch_timings", None)
            if parent_computed:
                finish_started = time.perf_counter()
                metrics["timing_s/reference_collect_dispatch"] = (
                    finish_started - collect_started
                )
                outcome = self.__dict__.get("_speco_last_collection_outcome")
                from verl_speco.integration.rollout_reference import (
                    committed_reference_metrics,
                )

                accepted_ids, receipt_metrics = committed_reference_metrics(
                    outcome, dispatch_rows, transaction_references
                )
                metrics.update(receipt_metrics)
                if transaction_references:
                    from verl_speco.integration.rollout_reference import (
                        finish_collection,
                    )

                    if collected > 0 and outcome is None:
                        raise RuntimeError(
                            "Reference collection returned samples without a commit receipt"
                        )
                    for accepted in (True, False):
                        group = [
                            ref
                            for ref in transaction_references
                            if (ref["plan"]["sample_id"] in accepted_ids) == accepted
                        ]
                        finish_collection(group, collected=accepted)
                    self.__dict__.setdefault(
                        "_speco_reference_committed_ids", set()
                    ).update(ref["plan"]["sample_id"] for ref in transaction_references)
                metrics["timing_s/reference_finish_receipts"] = (
                    time.perf_counter() - finish_started
                )
            from verl_speco.integration.rollout_reference import (
                retry_skipped_acknowledgements,
            )

            receipts = self.__dict__.get("_speco_sync_reference_receipts", {})
            if receipts:
                from collections import deque
                from functools import partial
                from verl_speco.trainer.standalone_batch_finalize import (
                    AsyncBatchFinalizer,
                )

                finalizer = self.__dict__.get("_speco_reference_finalizer")
                if finalizer is None:
                    finalizer = self._speco_reference_finalizer = AsyncBatchFinalizer(
                        capacity=4
                    )
                submit_started = time.perf_counter()
                pending_acks = self.__dict__.setdefault(
                    "_speco_pending_reference_acks", deque()
                )
                finalizer.submit(
                    partial(
                        retry_skipped_acknowledgements,
                        pending_acks,
                        tuple(receipts.values()),
                    )
                )
                receipts.clear()
                metrics["timing_s/reference_ack_submit"] = (
                    time.perf_counter() - submit_started
                )
            reasons = self.__dict__.get("_speco_reference_skip_reasons")
            while reasons:
                key = f"drafter/reference_skipped_{reasons.popleft()}"
                metrics[key] = metrics.get(key, 0) + 1
            metrics["timing_s/drafter_rollout_receive_store"] = (
                time.perf_counter() - collection_started
            )
            self._speco_v1_state["features_collected"] = int(
                self._speco_v1_state.get("features_collected", 0) + collected
            )
            metrics["drafter/raw_drafter_samples"] = (
                self._speco_last_raw_drafter_samples
            )
            metrics["drafter/collected_samples"] = collected
            if (
                int(getattr(self, "parameter_sync_step", 1)) > 1
                and not self._speco_rollout_idle_worker_enabled()
                and not getattr(self, "_speco_drafter_frozen", False)
                and (int(getattr(self, "local_trigger_step", 0)) == 0 or collected > 0)
                and getattr(self, "_speco_rollout_prepared_head_step", None)
                != int(self.global_steps)
            ):
                head_metrics, pending = self._speco_start_target_lm_head_weight_sync(
                    None
                )
                if pending is not None:
                    head_metrics.update(
                        self._speco_finish_target_lm_head_weight_sync(pending)
                    )
                metrics.update(head_metrics)
                if head_metrics.get("drafter/target_lm_head_synced"):
                    self._speco_rollout_prepared_head_step = int(self.global_steps)
                    emb_enabled = getattr(
                        self, "_speco_target_embedding_sync_enabled", None
                    )
                    if callable(emb_enabled) and emb_enabled():
                        metrics.update(
                            self._speco_sync_target_embeddings_weight(
                                None, force_full_vocab=True
                            )
                        )
            if (
                collected > 0
                and self._speco_rollout_idle_worker_enabled()
                and not getattr(self, "_speco_drafter_frozen", False)
            ):
                # Fence this immutable source head while the actor still owns
                # the policy which produced the just-returned rollout.
                self._speco_v1_cache_old_policy_head()
            # PPO old-logprob computation stays on the parent's original path.
            if parent_computed:
                return parent_result
            oldlog_started = time.perf_counter()
            result = super()._compute_old_log_prob(batch, metrics)
            metrics["timing_s/drafter_rollout_parent_oldlogprob"] = (
                time.perf_counter() - oldlog_started
            )
            return result
        if not self._speco_oldlogprob_collection_enabled():
            return super()._compute_old_log_prob(batch, metrics)

        history_enabled = getattr(self, "_speco_dspark_history_enabled", None)
        if history_enabled is not None and history_enabled():
            # Each local PPO update can change the actor head. Collect once
            # per global step so that its history bucket has one revision.
            if int(getattr(self, "local_trigger_step", 0)) != 0:
                return super()._compute_old_log_prob(batch, metrics)
            self._speco_set_drafter_global_step()

        collection_started = time.perf_counter()
        # Reset only diagnostics; never reuse sums from a previous collection.
        for name in (
            "select",
            "sp_merge",
            "concat",
            "cpu_copy",
            "ray_put",
            "context_build",
            "control_copy",
        ):
            setattr(self, f"_speco_last_oldlogprob_{name}_elapsed_sec", 0.0)
        self._speco_last_oldlogprob_control_bytes = 0
        self._speco_last_oldlogprob_bulk_host_contexts = 0
        self._speco_last_oldlogprob_collect_rpc_elapsed_sec = 0.0

        import transfer_queue as tq
        import torch
        from verl.utils import tensordict_utils as tu
        from verl.workers.utils.padding import (
            left_right_2_no_padding,
            no_padding_2_padding,
            response_to_nested,
        )
        from verl_speco.integration.oldlogprob_runtime import (
            OLD_LOGPROB_AUX_LAYER_IDS_KEY,
            OLD_LOGPROB_COLLECT_MASK_KEY,
            OLD_LOGPROB_HIDDEN_CAPTURE_IMPL_KEY,
            OLD_LOGPROB_HIDDEN_LAYOUT_KEY,
            OLD_LOGPROB_HIDDEN_OBJECT_REF_KEY,
            OLD_LOGPROB_HIDDEN_POSITION_MASK_KEY,
            OLD_LOGPROB_HIDDEN_POSITIONS_KEY,
            OLD_LOGPROB_OWNER_RANK_KEY,
            OLD_LOGPROB_SOURCE_BATCH_INDICES_KEY,
        )

        nested_data, data_proto = self._speco_v1_batch_data(batch)
        collect_plan = self._speco_build_oldlogprob_collect_plan(data_proto)
        if self._speco_v1_opd_config():
            for name in ("policy_lag", "drafter_lag"):
                values = data_proto.non_tensor_batch[f"_speco_opd_{name}"]
                metrics[f"opd/{name}_max"] = int(values.max(initial=0))
            if self.__dict__.get("_speco_v1_opd_counts_step") != self.global_steps:
                self._speco_v1_opd_counts_step = self.global_steps
                self._speco_v1_opd_counts = {}
            for name, count in {
                **self._speco_last_opd_stale_samples_skipped,
                "collection_rows": int(
                    (~data_proto.non_tensor_batch["_speco_v1_is_padding"]).sum()
                ),
                "collection_selected": collect_plan["selected_count"]
                if collect_plan
                else 0,
                "mixed_revision_turns": data_proto.non_tensor_batch[
                    "_speco_opd_mixed_revision_turns"
                ].sum(),
            }.items():
                self._speco_v1_opd_counts[f"opd/{name}"] = (
                    self._speco_v1_opd_counts.get(f"opd/{name}", 0) + int(count)
                )
        metrics["drafter/oldlogprob_padding_skipped"] = int(
            getattr(self, "_speco_last_oldlogprob_padding_skipped", 0)
        )
        if collect_plan is None:
            return super()._compute_old_log_prob(batch, metrics)

        control = data_proto.to_tensordict()
        control = left_right_2_no_padding(control)
        control[OLD_LOGPROB_COLLECT_MASK_KEY] = collect_plan["collect_mask"]
        control[OLD_LOGPROB_HIDDEN_POSITIONS_KEY] = collect_plan["hidden_positions"]
        control[OLD_LOGPROB_HIDDEN_POSITION_MASK_KEY] = collect_plan[
            "hidden_position_mask"
        ]
        control[OLD_LOGPROB_OWNER_RANK_KEY] = collect_plan["owner_rank"]
        control[OLD_LOGPROB_SOURCE_BATCH_INDICES_KEY] = torch.arange(
            len(data_proto), device=control["input_ids"].device
        )
        tu.assign_non_tensor_data(
            control,
            OLD_LOGPROB_AUX_LAYER_IDS_KEY,
            self._speco_oldlogprob_aux_layer_ids(),
        )
        tu.assign_non_tensor_data(
            control,
            OLD_LOGPROB_HIDDEN_CAPTURE_IMPL_KEY,
            self._speco_oldlogprob_hidden_capture_impl(),
        )
        tu.assign_non_tensor_data(
            control,
            OLD_LOGPROB_HIDDEN_LAYOUT_KEY,
            self._speco_oldlogprob_hidden_layout(),
        )
        tu.assign_non_tensor_data(control, OLD_LOGPROB_HIDDEN_OBJECT_REF_KEY, True)
        actor_megatron_cfg = self.config.actor_rollout_ref.actor.get("megatron", {})
        tu.assign_non_tensor_data(
            control,
            "speco_oldlogprob_sp_disabled",
            not bool(actor_megatron_cfg.get("sequence_parallel", True)),
        )
        tu.assign_non_tensor(
            control,
            # V1 always computes entropy in this stage.  Preserve that contract
            # even though the legacy adapter permits disabling it.
            calculate_entropy=True,
            compute_loss=False,
            temperature=self.config.actor_rollout_ref.rollout.temperature,
        )
        prepared_at = time.perf_counter()
        with _rl_insight_trace_state(
            "drafter/collect",
            state_lane_id=_SPECO_RL_INSIGHT_TRAINER_LANE,
            global_step=getattr(self, "global_steps", None),
        ):
            output = self._speco_compute_collection_log_prob(control)
            computed_at = time.perf_counter()
            output_data = output
            collected = self._speco_collect_oldlogprob_features(
                data_proto, collect_plan, output_data
            )
            collected_at = time.perf_counter()
        self._speco_v1_state["features_collected"] = int(
            self._speco_v1_state.get("features_collected", 0) + collected
        )
        collection_plan_data = collect_plan["collection_plan"]
        collection_outcome = getattr(self, "_speco_last_collection_outcome", None)
        metrics.update(
            {
                "drafter/oldlogprob_candidate_samples": int(
                    getattr(self, "_speco_last_oldlogprob_candidate_samples", 0)
                ),
                "drafter/oldlogprob_short_response_skipped": int(
                    getattr(self, "_speco_last_oldlogprob_short_response_skipped", 0)
                ),
                "drafter/oldlogprob_planned_samples": int(
                    getattr(self, "_speco_last_oldlogprob_planned_samples", 0)
                ),
                "drafter/oldlogprob_collected_samples": int(
                    getattr(self, "_speco_last_oldlogprob_collected_samples", 0)
                ),
                "drafter/oldlogprob_collected_rows": int(
                    getattr(self, "_speco_last_oldlogprob_collected_rows", 0)
                ),
            }
        )
        metrics.update(collection_plan_data.metrics())
        metrics.update(getattr(self, "_speco_last_hard_selection_metrics", {}) or {})
        if collection_outcome is not None:
            metrics.update(collection_outcome.metrics())
            worker_versions = [
                (
                    result.worker_id,
                    result.data_version,
                    result.buffer_version_before,
                    result.buffer_version_after,
                )
                for result in (collection_outcome.worker_results or [])
            ]
            logger.info(
                "SPECO V1 old-logprob collection step=%s collection_id=%s "
                "candidates=%s planned=%s collected=%s rows=%s reason=%s "
                "worker_versions=%s",
                collection_plan_data.source_global_step,
                collection_plan_data.collection_id,
                self._speco_last_oldlogprob_candidate_samples,
                self._speco_last_oldlogprob_planned_samples,
                self._speco_last_oldlogprob_collected_samples,
                self._speco_last_oldlogprob_collected_rows,
                collection_outcome.reason,
                worker_versions,
            )

        response_mask = data_proto.batch.get("response_mask")
        log_probs = no_padding_2_padding(output_data["log_probs"], control)
        entropy = output_data.get("entropy")
        entropy = (
            no_padding_2_padding(entropy, control)
            if entropy is not None
            else torch.zeros_like(log_probs)
        )
        nested_data["old_log_probs"] = response_to_nested(
            log_probs.float(), nested_data["response_mask"]
        )
        nested_data["entropy"] = response_to_nested(
            entropy.float(), nested_data["response_mask"]
        )
        updated_batch = tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=nested_data.select("old_log_probs", "entropy"),
        )
        if bool(
            self.config.actor_rollout_ref.rollout.get("calculate_log_probs", False)
        ):
            from verl.utils.debug.metrics import calculate_debug_metrics

            # The V1 batch is normally kept in TransferQueue, so construct the
            # same padded view expected by the upstream debug helper after the
            # new old-logprobs have been produced.
            data_proto.batch["old_log_probs"] = log_probs.float()
            metrics.update(calculate_debug_metrics(data_proto))
        from verl.trainer.ppo.core_algos import agg_loss

        actor_config = self.config.actor_rollout_ref.actor
        entropy_agg = agg_loss(
            loss_mat=entropy,
            loss_mask=response_mask,
            loss_agg_mode=actor_config.loss_agg_mode,
            loss_scale_factor=actor_config.loss_scale_factor,
        )
        metrics["actor/entropy"] = entropy_agg.detach().item()
        finished_at = time.perf_counter()
        metrics.update(
            {
                "timing_s/oldlogprob_prepare": prepared_at - collection_started,
                "timing_s/oldlogprob_compute_with_capture": computed_at - prepared_at,
                "timing_s/oldlogprob_collect": collected_at - computed_at,
                "timing_s/oldlogprob_restore": finished_at - collected_at,
                "timing_s/oldlogprob_collection_path_total": finished_at
                - collection_started,
                "timing_s/oldlogprob_collect_rpc": self._speco_last_oldlogprob_collect_rpc_elapsed_sec,
                "oldlogprob/host_control_bytes": self._speco_last_oldlogprob_control_bytes,
                "oldlogprob/bulk_host_contexts": self._speco_last_oldlogprob_bulk_host_contexts,
            }
        )
        # Returned worker timings are sums and overlap the compute interval above.
        worker_sums = {}
        for name in (
            "select",
            "sp_merge",
            "concat",
            "cpu_copy",
            "ray_put",
            "context_build",
            "control_copy",
        ):
            value = self.__dict__.get(f"_speco_last_oldlogprob_{name}_elapsed_sec", 0.0)
            metrics[f"timing_s/oldlogprob_worker_{name}_sum"] = value
            worker_sums[name] = value
        logger.warning(
            "[SPECO V1 collection timing] step=%s prepare_s=%.6f compute_with_capture_s=%.6f "
            "collect_s=%.6f restore_s=%.6f total_s=%.6f host_control_bytes=%s bulk_host_contexts=%s "
            "worker_sums_sec=%s timing_mode=host_wall_no_device_sync",
            getattr(self, "global_steps", None),
            prepared_at - collection_started,
            computed_at - prepared_at,
            collected_at - computed_at,
            finished_at - collected_at,
            finished_at - collection_started,
            self._speco_last_oldlogprob_control_bytes,
            self._speco_last_oldlogprob_bulk_host_contexts,
            worker_sums,
        )
        return updated_batch

    def _speco_compute_collection_log_prob(self, control):
        """Keep separate-async's fixed proximal policy during collection.

        The collection forward bypasses the parent's KVBatchMeta adapter, but
        must not bypass PPOTrainerSeparateAsync's CPU policy snapshots. Share
        its snapshot slots so collected and non-collected local steps can be
        interleaved within the same parameter-sync cycle.
        """
        worker = self.actor_rollout_wg
        if (
            self.config.trainer.v1.get("trainer_mode", "sync") == "separate_async"
            and self.local_trigger_step == 0
        ):
            worker.save_model_to_cpu(0)
        with self._speco_v1_old_policy():
            output = worker.compute_log_prob(control)
            if self._speco_v1_opd_config():
                from verl_speco.trainer.speco_ray_trainer import _get_nested
                from verl_speco.integration.sglang_adapter import (
                    speco_step_matches_interval,
                )
                from verl_speco.trainer.scheduler import DrafterScheduleConfig

                training = self.config.actor_rollout_ref.rollout.drafter.training
                schedule = DrafterScheduleConfig.from_mapping(training)
                key = int(self.global_steps)
                # Sync/colocate prepare the head before updating the actor.
                # Separate-async needs a proximal head only at the final local
                # update, when the training interval matches. The collection
                # has not reached the drafter buffer/preflight yet, so an eventual
                # no-launch plan can still leave one unused proximal-head copy.
                cache_head = (
                    self.config.trainer.v1.get("trainer_mode", "sync")
                    == "separate_async"
                    and int(getattr(self, "local_trigger_step", 0))
                    == max(int(getattr(self, "parameter_sync_step", 1)), 1) - 1
                    and speco_step_matches_interval(
                        key, schedule.training_interval_steps
                    )
                )
                if (
                    cache_head
                    and self.__dict__.get("_speco_v1_opd_head_version") != key
                ):
                    keep_on_device = (
                        str(
                            _get_nested(
                                self.config,
                                ("actor_rollout_ref", "actor", "strategy"),
                                "",
                            )
                        ).lower()
                        == "veomni"
                        and str(getattr(self, "device_name", "")).lower() == "npu"
                        and bool(
                            _get_nested(
                                self.config,
                                (
                                    "actor_rollout_ref",
                                    "actor",
                                    "veomni",
                                    "param_offload",
                                ),
                                False,
                            )
                        )
                    )
                    payloads = (
                        self._ray_get_if_needed(
                            worker.get_actor_lm_head_weight(
                                None, keep_model_on_device=keep_on_device
                            )
                        )
                        or []
                    )
                    payload = self._first_non_null(payloads)
                    if payload is None:
                        raise RuntimeError(
                            "Draft-OPD proximal LM head export returned no payload"
                        )
                    self._speco_v1_opd_head_payload = payload
                    self._speco_v1_opd_head_version = key
            else:
                self._speco_v1_cache_old_policy_head()
            return output

    @contextmanager
    def _speco_v1_old_policy(self):
        local_step = getattr(self, "local_trigger_step", 0)
        if (
            self.config.trainer.v1.get("trainer_mode", "sync") != "separate_async"
            or local_step == 0
        ):
            yield
            return
        worker = self.actor_rollout_wg
        worker.save_model_to_cpu(local_step)
        try:
            worker.restore_model_from_cpu(0)
            yield
        finally:
            # Restore before releasing the only copy of the training weights;
            # if restoration fails, leave that snapshot available for recovery.
            worker.restore_model_from_cpu(local_step)
            worker.clear_cpu_model(local_step)

    def _speco_start_target_lm_head_weight_sync(
        self,
        training_plan=None,
        *,
        history_capture: bool = False,
        capture_metrics: dict[str, Any] | None = None,
    ):
        from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

        policy: AbstractContextManager = nullcontext()
        if self._speco_v1_opd_config() and (
            training_plan is None or training_plan.launch
        ):
            # Export the head from the same proximal snapshot as the features.
            if self._speco_rollout_idle_worker_enabled():
                raise ValueError(
                    "Draft-OPD proximal head export requires sync execution"
                )
            if self.__dict__.get("_speco_v1_opd_head_version") != int(
                self.global_steps
            ):
                policy = self._speco_v1_old_policy()
        with policy:
            return SpecoRayPPOTrainer._speco_start_target_lm_head_weight_sync(
                cast(SpecoRayPPOTrainer, self),
                training_plan,
                history_capture=history_capture,
                capture_metrics=capture_metrics,
            )

    def speco_set_global_step(self, global_step):
        worker = self._require_speco_worker_group()
        if self._speco_v1_opd_config():
            return worker.set_global_step(
                global_step,
                opd_drafter_revision=self.__dict__.get(
                    "_speco_v1_opd_drafter_revision", 0
                ),
            )
        return worker.set_global_step(global_step)

    def _speco_v1_spec_decode_sidecar_metrics(self) -> dict[str, float]:
        """Read cumulative EngineCore counters when RequestOutput has no stats."""

        shm = os.environ.get("SPECO_VLLM_ACCEPTANCE_SHM_DIR")
        if shm:
            from verl_speco.integration.acceptance_memory import step_metrics

            return step_metrics(self, shm)

        from verl_speco.integration.vllm_runtime import (
            _drafter_config_from_config,
            _vllm_acceptance_sidecar_enabled,
            SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY,
            read_vllm_spec_decode_sidecar_totals,
        )

        if not _vllm_acceptance_sidecar_enabled(
            _drafter_config_from_config(self.config)
        ):
            return {}

        run_dir = getattr(
            getattr(getattr(self, "config", None), "trainer", None),
            "default_local_dir",
            None,
        )
        actor_rollout_ref = getattr(self.config, "actor_rollout_ref", None)
        rollout = getattr(actor_rollout_ref, "rollout", {}) or {}
        engine_kwargs = rollout.get("engine_kwargs", {}) or {}
        vllm_kwargs = engine_kwargs.get("vllm", {}) or {}
        additional_config = vllm_kwargs.get("additional_config", {}) or {}
        directory = additional_config.get(SPECO_VLLM_SPEC_DECODE_SIDECAR_KEY)
        if not directory and run_dir:
            # Compatibility fallback for launchers configured before per-run
            # sidecar directories were introduced.
            directory = os.path.join(os.fspath(run_dir), ".spec_decode_stats")
        current = read_vllm_spec_decode_sidecar_totals(directory)
        previous = self.__dict__.get(
            "_speco_vllm_spec_decode_sidecar_previous",
            {"drafts": 0.0, "accepted_tokens": 0.0, "draft_tokens": 0.0},
        )
        self._speco_vllm_spec_decode_sidecar_previous = current
        drafts = max(0.0, current["drafts"] - float(previous.get("drafts", 0.0)))
        accepted = max(
            0.0,
            current["accepted_tokens"] - float(previous.get("accepted_tokens", 0.0)),
        )
        if drafts <= 0.0:
            return {}
        return {
            "drafter/spec_decode/mean_acceptance_length": 1.0 + accepted / drafts,
        }

    def _speco_v1_collect_acceptance_feedback(self, batch: Any) -> None:
        """Collect adaptive feedback once per request before global-step planning."""
        if getattr(batch, "keys", None) is None:
            return
        drafter = self.config.actor_rollout_ref.rollout.get("drafter", {}) or {}
        training = drafter.get("training", {}) or {}
        adaptive = training.get("adaptive_schedule", {}) or {}
        if not adaptive.get("enable", False):
            return
        step = getattr(self, "global_steps", None)
        if step is None:
            return
        if self.__dict__.get("_speco_last_rollout_metrics_step") != step:
            self._speco_last_rollout_metrics_step = step
            self._speco_last_rollout_metrics: dict[str, float] = {}
            self._speco_v1_feedback_seen: set[tuple[Any, Any]] = set()
        try:
            import transfer_queue as tq

            extra_fields = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["extra_fields"],
            ).get("extra_fields")
        except ImportError:
            return
        except Exception as exc:  # noqa: BLE001
            logger.debug("SPECO V1 could not read acceptance feedback: %s", exc)
            return
        if hasattr(extra_fields, "tolist"):
            extra_fields = extra_fields.tolist()
        if not isinstance(extra_fields, list):
            return
        from verl_speco.integration.acceptance_metrics import (
            request_acceptance_counters,
        )

        tags = list(getattr(batch, "tags", None) or [])
        for index, (key, fields) in enumerate(zip(batch.keys, extra_fields)):
            if index < len(tags) and bool(tags[index].get("is_padding", False)):
                continue
            identity = (batch.partition_id, key)
            if identity in self._speco_v1_feedback_seen:
                continue
            fields = getattr(fields, "data", fields)
            counters = (
                request_acceptance_counters(fields)
                if isinstance(fields, dict)
                else None
            )
            if counters is None:
                continue
            self._speco_v1_feedback_seen.add(identity)
            stats = self._speco_last_rollout_metrics
            for name, value in zip(
                (
                    "_speco_vllm_spec_decode_drafts",
                    "_speco_vllm_spec_decode_accepted_tokens",
                ),
                counters,
            ):
                stats[name] = stats.get(name, 0.0) + value

    def _speco_v1_spec_decode_metrics(self, batch: Any) -> dict[str, float]:
        """Aggregate SpeCo's vLLM acceptance counters for one V1 global step.

        V1's upstream metric collector only fetches ``extra_fields`` when the
        upstream MTP feature is enabled.  SpeCo speculative decoding is
        configured independently, so its counters would otherwise remain in
        TransferQueue and never reach the trainer logger.
        """
        try:
            import transfer_queue as tq
        except ImportError:
            return self._speco_v1_spec_decode_sidecar_metrics()

        try:
            stats_data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["extra_fields"],
            )
            extra_fields = stats_data.pop("extra_fields", None)
        except Exception as exc:  # noqa: BLE001
            logger.debug("SPECO V1 could not read speculative metrics: %s", exc)
            return self._speco_v1_spec_decode_sidecar_metrics()

        if hasattr(extra_fields, "tolist"):
            extra_fields = extra_fields.tolist()
        if not isinstance(extra_fields, list):
            return self._speco_v1_spec_decode_sidecar_metrics()

        from verl_speco.integration.acceptance_metrics import (
            request_acceptance_counters,
        )

        if len(extra_fields) != len(batch.keys):
            logger.warning(
                "V1 acceptance metrics row mismatch: expected=%s actual=%s",
                len(batch.keys),
                len(extra_fields),
            )
            return {
                **self._speco_v1_spec_decode_sidecar_metrics(),
                "drafter/spec_decode/extra_fields_row_mismatch": 1,
            }

        total_drafts = 0.0
        total_accepted = 0.0
        requests_with_stats = 0
        tags = list(getattr(batch, "tags", None) or [])
        real_requests = sum(
            not (index < len(tags) and tags[index].get("is_padding", False))
            for index in range(len(batch.keys))
        )
        for index, fields in enumerate(extra_fields[: len(batch.keys)]):
            if index < len(tags) and bool(tags[index].get("is_padding", False)):
                continue
            # TransferQueue returns object-backed values for ``extra_fields``
            # in the live V1 replay-buffer path.  They expose the user dict
            # through ``.data`` rather than being dict instances themselves.
            # The initial bridge only covered plain dicts, silently dropping
            # every real rollout counter.
            fields = getattr(fields, "data", fields)
            if not isinstance(fields, dict):
                continue
            counters = request_acceptance_counters(fields)
            if counters is None:
                continue
            drafts, accepted = counters
            requests_with_stats += 1
            total_drafts += drafts
            total_accepted += accepted

        coverage = {
            "drafter/spec_decode/requests_with_stats": requests_with_stats,
            "drafter/spec_decode/requests_missing_stats": real_requests
            - requests_with_stats,
            "drafter/spec_decode/request_stats_coverage": requests_with_stats
            / max(real_requests, 1),
        }
        if total_drafts <= 0.0:
            return {**coverage, **self._speco_v1_spec_decode_sidecar_metrics()}
        return {
            **coverage,
            "drafter/spec_decode/mean_acceptance_length": 1.0
            + total_accepted / total_drafts,
            "drafter/spec_decode/num_verify_steps": total_drafts,
            "drafter/spec_decode/num_accepted_tokens": total_accepted,
        }

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        """Preserve upstream V1 metrics and add SpeCo speculative decoding."""
        result = super()._compute_metrics(
            batch, metrics, timing_raw, global_steps, epoch
        )
        metrics.update(self._speco_v1_spec_decode_metrics(batch))
        if self.__dict__.get("_speco_v1_opd_counts_step") == global_steps:
            metrics.update(self._speco_v1_opd_counts)
        if self.__dict__.get("_speco_v1_timing_step") == global_steps:
            metrics.update(self._speco_v1_timing_metrics())
        scheduler = self.__dict__.get("_drafter_scheduler")
        if scheduler is not None and self._speco_rollout_idle_worker_enabled():
            # Event/collection metrics may have been captured before a later
            # completion repaid quota (or this step registered a new quota).
            with self._speco_bubble_training_lock():
                metrics.update(scheduler.training_quota_metrics(global_steps))
                totals = scheduler.training_work_metrics()
            # Derive step counts from the scheduler's single accounting point.
            # A later top-up result can otherwise overwrite the idle count.
            counted_step, baseline, last_totals = self.__dict__.get(
                "_speco_v1_work_counts", (None, {}, {})
            )
            if counted_step != global_steps:
                baseline = last_totals
            for key, total in totals.items():
                metrics[key.removesuffix("_total")] = total - baseline.get(key, 0)
            metrics.update(totals)
            self._speco_v1_work_counts = (global_steps, baseline, totals)
        if getattr(self, "_speco_freeze_policy", None) is not None:
            metrics.update(self._speco_freeze_metrics())
        if getattr(self, "_speco_ci_result", None) is not None:
            # Shared training/publication facades already record their own
            # outcomes; count only generation here to avoid double counting.
            self._speco_ci_result.record_metrics({"training/global_step": global_steps})
        return result

    def _speco_finish_deferred_reference_collection(self, metrics):
        pending = self.__dict__.get("_speco_reference_deferred_batch")
        if pending is None:
            return
        step, original_batch = pending
        if step != int(self.global_steps):
            raise RuntimeError(
                "Deferred reference collection crossed a target update boundary"
            )
        started = time.perf_counter()
        # Re-enter just the collection half, with the original native PPO batch;
        # the parent's old-logprob forward is never executed a second time.
        SpecoV1Mixin._compute_old_log_prob(
            self, original_batch, metrics, _reference_resume=True
        )
        self._speco_reference_deferred_batch = None
        metrics["timing_s/drafter_reference_collection_tail"] = (
            time.perf_counter() - started
        )
        metrics["drafter/reference_collection_deferred"] = 0

    def _update_actor(self, batch, metrics):
        if specopd_adapter.enabled(self):
            value = specopd_adapter.driver(self)
            drafter_started = time.perf_counter()
            value.before_actor_update()
            actor_started = time.perf_counter()
            result = super()._update_actor(batch, metrics)
            actor_elapsed = time.perf_counter() - actor_started
            metrics.update(value.metrics)
            metrics["timing_s/actor_update_without_drafter"] = actor_elapsed
            metrics["timing_s/specopd_before_actor_update"] = (
                actor_started - drafter_started
            )
            return result
        self._speco_finish_deferred_reference_collection(metrics)
        if not self._speco_online_enabled_from_config(self.config):
            return super()._update_actor(batch, metrics)
        if self._speco_rollout_idle_worker_enabled():
            return self._speco_v1_bubble_update_actor(
                batch, metrics, super()._update_actor
            )

        self._speco_v1_collect_acceptance_feedback(batch)

        metrics["timing_s/drafter"] = 0.0
        self._speco_v1_drafter_hook_cost_seconds = 0.0

        # A V1 global step can contain several local actor updates when
        # ``parameter_sync_step > 1``.  Those updates all share one global
        # weight version and one drafter publication boundary, so training the
        # drafter at every local update would perform multiple optimizer steps
        # for a single global step.  Let the preceding local updates collect
        # their features into the data buffer, then schedule exactly once after
        # the final actor update.
        parameter_sync_step = max(int(getattr(self, "parameter_sync_step", 1)), 1)
        local_trigger_step = int(getattr(self, "local_trigger_step", 0))
        history_enabled = getattr(self, "_speco_dspark_history_enabled", None)
        use_history = history_enabled is not None and history_enabled()
        if local_trigger_step == 0:
            self._speco_v1_actor_update_seconds = 0.0
            if use_history:
                metrics.update(self._speco_capture_dspark_history_head())
        if local_trigger_step < parameter_sync_step - 1:
            metrics["drafter/training_deferred_to_global_step_end"] = 1
            if local_trigger_step == 0:
                emb_enabled = getattr(
                    self, "_speco_target_embedding_sync_enabled", None
                )
                if callable(emb_enabled) and emb_enabled():
                    # Capture pre-update pi_old actor embeddings before the
                    # first local actor update mutates actor weights; later
                    # local updates in the same global_step see duplicate_step
                    # and will not re-export mutated weights.
                    metrics.update(
                        self._speco_sync_target_embeddings_weight(force_full_vocab=True)
                    )
            actor_started = time.perf_counter()
            result = super()._update_actor(batch, metrics)
            self._speco_v1_actor_update_seconds = self.__dict__.get(
                "_speco_v1_actor_update_seconds", 0.0
            ) + max(0.0, time.perf_counter() - actor_started)
            metrics["timing_s/actor_update_without_drafter"] = (
                self._speco_v1_actor_update_seconds
            )
            return result

        before_started = time.perf_counter()
        if self._speco_v1_opd_config() and self._speco_drafter_training_config().get(
            "use_data_buffer"
        ):
            # Even an entirely stale batch (or a disabled collection interval)
            # must advance the workers' replay filter before scheduler preflight.
            self._speco_set_drafter_global_step()
        with _rl_insight_trace_state(
            "drafter/prepare",
            state_lane_id=_SPECO_RL_INSIGHT_TRAINER_LANE,
            global_step=getattr(self, "global_steps", None),
        ):
            event = self._speco_on_before_actor_update()
        plan = event.training_plan
        if use_history and plan is not None and plan.launch:
            plan = replace(plan, required_target_version=None)
        metrics.update(event.metrics or {})
        before_elapsed = max(0.0, time.perf_counter() - before_started)
        actor_started = time.perf_counter()
        result = super()._update_actor(batch, metrics)
        after_started = time.perf_counter()
        self._speco_v1_actor_update_seconds = self.__dict__.get(
            "_speco_v1_actor_update_seconds", 0.0
        ) + max(0.0, after_started - actor_started)
        metrics["timing_s/actor_update_without_drafter"] = (
            self._speco_v1_actor_update_seconds
        )
        pending_sync = getattr(self, "_pending_target_lm_head_sync", None)
        if pending_sync is not None:
            metrics.update(self._speco_finish_target_lm_head_weight_sync(pending_sync))
            self._pending_target_lm_head_sync = None
        if plan is not None:
            if plan.launch:
                started = time.perf_counter()
                execution_strategy = getattr(plan, "execution_strategy", "")
                with _rl_insight_trace_state(
                    "drafter/train",
                    state_lane_id=_SPECO_RL_INSIGHT_TRAINER_LANE,
                    global_step=getattr(self, "global_steps", None),
                    strategy=str(
                        getattr(execution_strategy, "value", execution_strategy)
                    ),
                    max_batches=int(getattr(plan, "max_batches", 0)),
                ):
                    trained, train_metrics = self._speco_train_drafter(plan)
                self._speco_v1_train_cost_seconds = time.perf_counter() - started
            else:
                trained = False
                train_metrics = {
                    "drafter/trained": 0,
                    "drafter/train_successful_steps_max": 0,
                    "drafter/train_no_trainable_batch": int(
                        plan.reason == "no_trainable_batch"
                    ),
                    "drafter/train_activation_failed": 0,
                }
            metrics.update(train_metrics)
            if trained and self._speco_v1_opd_config():
                self._speco_v1_opd_drafter_revision = (
                    self.__dict__.get("_speco_v1_opd_drafter_revision", 0) + 1
                )
            self._speco_v1_pending_training = bool(trained)
            self._speco_v1_training_plan = plan
        if getattr(self, "_speco_freeze_policy", None) is not None:
            self._speco_maybe_save_freeze_branch_checkpoint()
            self._speco_flush_request_accept_len_payloads()
        after_elapsed = max(0.0, time.perf_counter() - after_started)
        self._speco_v1_drafter_hook_cost_seconds = before_elapsed + after_elapsed
        metrics["timing_s/drafter_v1_before_actor"] = before_elapsed
        metrics["timing_s/drafter_v1_after_actor"] = after_elapsed
        metrics["timing_s/drafter"] = self._speco_v1_drafter_hook_cost_seconds
        return result

    def _speco_async_prefit_rollout_warmup_enabled(self) -> bool:
        v1_config = self.config.trainer.v1
        mode = str(v1_config.get("trainer_mode", "sync")).lower()
        return mode in {"colocate_async", "separate_async"} and bool(
            v1_config.get("pre_fit_rollout_warmup", True)
        )

    def _speco_ensure_async_prefit_embedding_snapshot(self) -> None:
        """Capture the initial target_version (e.g. 0) embedding snapshot before warmup."""
        if not self._speco_async_rollout_capture_enabled():
            return
        emb_paths = self.__dict__.get("_speco_async_embedding_paths")
        capture_emb = self.__dict__.get("_speco_capture_async_embedding_snapshot")
        if emb_paths is None or not callable(capture_emb):
            return
        initial_version = int(getattr(self, "global_steps", 0))
        if initial_version not in emb_paths:
            capture_emb(initial_version)

    def _speco_run_async_prefit_rollout_warmup(self, agent_loop_manager) -> None:
        """Finish V1's initial rollout batch before the timed training loop.

        Upstream async trainers submit ``num_warmup_batches`` from
        ``on_train_begin`` but enter step 1 immediately.  The first step then
        absorbs vLLM/MRV2's first real decode and waits for the replay buffer.
        Run the same hooks at the upcoming global step and wait for one full
        training batch here; the batch remains in TQ and is consumed normally
        by step 1, so this changes timing boundaries rather than training data.
        """

        if not self._speco_async_prefit_rollout_warmup_enabled():
            return

        self._speco_ensure_async_prefit_embedding_snapshot()

        from verl.utils.skip import SkipManager

        self.agent_loop_manager = agent_loop_manager
        next_global_step = int(getattr(self, "global_steps", 0)) + 1
        SkipManager.init(self.config)
        SkipManager.set_step(next_global_step)

        original_global_steps = self.global_steps
        started = time.perf_counter()
        try:
            self.global_steps = next_global_step
            upstream = cast(Any, super())
            reissued = int(upstream._reissue_inflight_prompts() or 0)
            upstream.on_train_begin()
        finally:
            self.global_steps = original_global_steps

        mode = str(self.config.trainer.v1.get("trainer_mode", "sync")).lower()
        mode_config = self.config.trainer.v1.get(mode, {}) or {}
        skip_rollout = bool(self.config.skip.rollout_tq.get("enable", False))
        warmup_batches = (
            0 if skip_rollout else int(mode_config.get("num_warmup_batches", 0) or 0)
        )
        submitted = warmup_batches * int(self.config.data.train_batch_size)
        target_count = min(
            max(reissued + submitted, 0), int(self.config.data.train_batch_size)
        )
        if target_count > 0:
            self.replay_buffer.wait_for_sampleable(
                next_global_step, "train", target_count
            )

        # Upstream fit() invokes these hooks after incrementing global_steps.
        # They have already run for that exact step, so consume those calls once.
        self._speco_prefit_reissue_consumed = True
        self._speco_prefit_on_train_begin_consumed = True
        logger.info(
            "SPECO V1 async rollout pre-fit warmup completed: step=%s, "
            "reissued=%s, submitted=%s, sampleable_target=%s, elapsed=%.3fs",
            next_global_step,
            reissued,
            submitted,
            target_count,
            time.perf_counter() - started,
        )

    def _submit_batch_to_rollout(self, batch):
        if specopd_adapter.enabled(self):
            batch = specopd_adapter.prepare_rollout(self, batch)
        return super()._submit_batch_to_rollout(batch)

    def prepare_for_fit(self, agent_loop_manager) -> None:
        """Run expensive V1 activation/warmup before entering trainer.fit()."""

        if bool(getattr(self, "_speco_prepared_for_fit", False)):
            return
        self._speco_init_ci_result()
        if self._speco_online_enabled_from_config(self.config):
            if self._speco_rollout_idle_worker_enabled():
                with self._speco_v1_quiescent_boundary():
                    self.checkpoint_manager.sleep_replicas()
                    self._speco_activate_drafter_training_model_before_fit()
                    self.checkpoint_manager.update_weights(self.global_steps)
            else:
                self._speco_activate_drafter_training_model_before_fit()
            self._speco_ensure_async_prefit_embedding_snapshot()
            self._speco_freeze_policy = self._speco_init_freeze_policy()
            restored_policy_version = getattr(
                self, "_speco_v1_restored_policy_version", None
            )
            if restored_policy_version is not None and (
                self._speco_freeze_policy is None
                or self._speco_freeze_policy.drafter_version != restored_policy_version
            ):
                raise RuntimeError(
                    "V1 Bubble checkpoint and freeze-policy revisions disagree"
                )
            self._speco_validate_freeze_branch_config()
            if self._speco_v1_opd_config():
                resume_step = int(self.global_steps)
                manifest = (
                    self._speco_read_v1_resume_manifest(resume_step)
                    if resume_step
                    else {}
                )
                # Older manifests have no per-training-cycle revision. Start
                # from the resume step to distinguish new serving from old
                # traces which were all stamped as revision zero.
                revision = int(manifest.get("opd_drafter_revision", resume_step))
                self._speco_v1_opd_drafter_revision = revision
                self._speco_rollout_admission_rpc(
                    "speco_set_serving_drafter_revision", revision, include_hybrid=True
                )
            if (
                self._speco_rollout_idle_worker_enabled()
                and self._speco_freeze_policy is not None
            ):
                import ray

                ray.get(
                    [
                        server.speco_set_serving_drafter_revision.remote(
                            self._speco_freeze_policy.drafter_version
                        )
                        for server in self.llm_server_manager.server_handles
                    ]
                )
            if self._speco_colocate_probe_boundary_enabled():
                if self._speco_freeze_policy is None:
                    raise RuntimeError("V1 async freeze requires an initialized policy")
                if self._speco_freeze_branch_config().get("enabled", False):
                    from verl.trainer.ppo.v1 import trainer_base

                    check = getattr(trainer_base, "_tq_supports_checkpoint", None)
                    if check is None:
                        # V1-only verl calls these APIs directly.
                        import transfer_queue as tq

                        supported = all(
                            callable(getattr(tq, op, None))
                            for op in ("save_checkpoint", "load_checkpoint")
                        )
                    else:
                        supported = check()
                    if not supported:
                        raise RuntimeError(
                            "V1 async freeze branch requires TransferQueue checkpoint/reissue support"
                        )
                self._speco_rollout_admission_rpc(
                    "speco_set_serving_drafter_revision",
                    self._speco_freeze_policy.drafter_version,
                )
        if self._speco_v1_async_rollout_enabled():
            self._speco_run_async_prefit_rollout_warmup(agent_loop_manager)
        if specopd_adapter.enabled(self):
            specopd_adapter.driver(self).bootstrap()
        self._speco_prepared_for_fit = True

    def _reissue_inflight_prompts(self, *args, **kwargs):
        if bool(getattr(self, "_speco_prefit_reissue_consumed", False)):
            self._speco_prefit_reissue_consumed = False
            return 0
        return super()._reissue_inflight_prompts(*args, **kwargs)

    def on_train_begin(self):
        if self._speco_rollout_idle_worker_enabled():
            self._speco_bubble_session().start()
        if bool(getattr(self, "_speco_prefit_on_train_begin_consumed", False)):
            self._speco_prefit_on_train_begin_consumed = False
            logger.info(
                "SPECO V1 skipped duplicate in-fit warmup submission; "
                "pre-fit rollout batch is already sampleable"
            )
            return None
        return super().on_train_begin()

    def _speco_init_ci_result(self):
        if (
            os.getenv("SPECO_CI_RESULT_PATH")
            and getattr(self, "_speco_ci_result", None) is None
        ):
            from verl_speco.integration.ci_result import CIResult

            self._speco_ci_result = CIResult(
                self._speco_online_enabled_from_config(self.config)
            )

    def fit(self, agent_loop_manager):
        result_path = os.getenv("SPECO_CI_RESULT_PATH")
        if not result_path:
            return self._speco_fit_impl(agent_loop_manager)
        self._speco_init_ci_result()
        failed = False
        try:
            result = self._speco_fit_impl(agent_loop_manager)
            self._speco_ci_result.data["completed"] = True
            return result
        except BaseException as error:
            failed = True
            self._speco_ci_result.data["errors"].append(
                {"type": type(error).__name__, "message": str(error)}
            )
            raise
        finally:
            try:
                self._speco_ci_result.write(result_path)
            except Exception:
                if not failed:
                    raise
                logger.exception("Could not write CI result after training failure")

    def _speco_close_reference_workers(self, primary_error=None):
        first_cleanup_error = None
        for name in ("_speco_reference_prefetcher", "_speco_reference_finalizer"):
            worker = self.__dict__.pop(name, None)
            if worker is None:
                continue
            try:
                worker.close()
            except Exception as exc:
                logger.exception("Reference cleanup failed in %s", name)
                if first_cleanup_error is None:
                    first_cleanup_error = exc
        pending = self.__dict__.get("_speco_late_references", {})
        if pending:
            from verl_speco.integration.rollout_reference import (
                begin_collection,
                finish_collection,
            )

            references = [ref for _, ref, _ in pending.values() if ref is not None]
            if references:
                begin_collection(references)
                finish_collection(references, collected=False)
                if first_cleanup_error is None:
                    from collections import deque

                    self.__dict__.setdefault(
                        "_speco_pending_reference_acks", deque()
                    ).extend(references)
            pending.clear()
        pending_acks = self.__dict__.get("_speco_pending_reference_acks")
        if pending_acks and first_cleanup_error is None:
            from verl_speco.integration.rollout_reference import (
                retry_skipped_acknowledgements,
            )

            try:
                retry_skipped_acknowledgements(pending_acks)
            except Exception as exc:
                logger.exception("Final rollout reference ACK retry failed")
                first_cleanup_error = exc
            if pending_acks:
                logger.warning(
                    "%d rollout reference ACKs remain pending at shutdown; "
                    "durable receipts are available for stopped-run recovery",
                    len(pending_acks),
                )
        if primary_error is None and first_cleanup_error is not None:
            raise first_cleanup_error

    def _speco_fit_impl(self, agent_loop_manager):
        completed = False
        try:
            if not bool(getattr(self, "_speco_prepared_for_fit", False)):
                # Compatibility fallback for callers other than SpecoTaskRunner.
                self.prepare_for_fit(agent_loop_manager)
            result = super().fit(agent_loop_manager)
            completed = True
            return result
        finally:
            first_cleanup_error = None

            def attempt(action, *args):
                nonlocal first_cleanup_error
                try:
                    return action(*args)
                except Exception as exc:
                    logger.exception("Training cleanup failed in %s", action.__name__)
                    if first_cleanup_error is None:
                        first_cleanup_error = exc
                    return None

            if attempt(self._speco_rollout_idle_worker_enabled):

                def close_bubble():
                    self._speco_bubble_session().close("v1_fit_exit")

                attempt(close_bubble)
            if attempt(self._speco_v1_async_rollout_enabled):
                cancelled = False
                if not completed:

                    def cancel_pending():
                        import ray

                        refs = []
                        for worker in (
                            getattr(agent_loop_manager, "agent_loop_workers", ()) or ()
                        ):
                            cancel = getattr(worker, "speco_cancel_pending", None)
                            if cancel is not None:
                                refs.append(cancel.remote())
                        if refs:
                            ray.get(refs)
                        return bool(refs)

                    cancelled = attempt(cancel_pending)
                if not cancelled:
                    attempt(self._speco_v1_drain_agent_loop, agent_loop_manager)
            if attempt(self._speco_online_enabled_from_config, self.config):
                emb_enabled_fn = getattr(
                    self, "_speco_target_embedding_sync_enabled", None
                )
                wait_emb_fn = getattr(
                    self, "_speco_wait_target_embedding_prefetch", None
                )
                if callable(wait_emb_fn) and (
                    (callable(emb_enabled_fn) and attempt(emb_enabled_fn))
                    or self.__dict__.get("_pending_target_embedding_sync") is not None
                    or self.__dict__.get("_deferred_embedding_reaps")
                ):
                    attempt(wait_emb_fn)
                attempt(self._speco_wait_pending_drafter_publish)
                attempt(self._speco_wait_pending_drafter_checkpoint)
            attempt(self._speco_v1_shutdown_dataloaders)
            attempt(self._speco_close_reference_workers)
            close_heads = self.__dict__.get("_speco_close_async_head_snapshots")
            if close_heads is not None:
                attempt(close_heads)
            if completed and first_cleanup_error is not None:
                raise first_cleanup_error

    def speco_v1_status(self) -> dict[str, Any]:
        """Return diagnostics used by smoke tests and startup logging."""

        return {
            "trainer_mode": str(self.trainer_mode),
            "adapter": type(self).__name__,
            "features_collected": int(
                getattr(self, "_speco_v1_state", {}).get("features_collected", 0)
            ),
        }
