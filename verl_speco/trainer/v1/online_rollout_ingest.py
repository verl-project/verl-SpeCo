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
"""Read and validate Uni-Agent rollout windows from CPU shared memory."""

import logging
import os
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from verl_speco.trainer.scheduler.schedule_types import DrafterCollectionSource
from verl_speco.trainer.v1.rollout_hidden_sample import (
    CAPTURE_DIR_ENV,
    ROLLOUT_HIDDEN_WIDTH,
    SESSION_KEY,
    SESSION_RE,
    WINDOW_QUOTA_PER_REPLICA,
    WINDOWS_PER_SESSION,
)

from verl_speco.trainer.v1.rollout_window_spool import get_spool

logger = logging.getLogger(__name__)


def discard_expired_windows(root, min_revision):
    """Reclaim only this run's expired capture files and empty directories."""
    if not root.is_dir():
        return
    for directory in root.iterdir():
        if (
            not directory.name.isascii()
            or not directory.name.isdigit()
            or int(directory.name) >= min_revision
            or not directory.is_dir()
            or directory.is_symlink()
        ):
            continue
        for session in directory.iterdir():
            if (
                not SESSION_RE.fullmatch(session.name)
                or not session.is_dir()
                or session.is_symlink()
            ):
                continue
            try:
                for path in session.iterdir():
                    if (
                        path.suffix in {".shm", ".tmp"}
                        and re.fullmatch(r"[0-9a-f]{32}", path.stem)
                        and path.is_file()
                        and not path.is_symlink()
                    ):
                        path.unlink(missing_ok=True)
                session.rmdir()
            except OSError as error:
                logger.debug(
                    "Deferred rollout spool cleanup for %s: %s", session, error
                )
        try:
            directory.rmdir()
        except OSError:
            pass


def _retained_windows_by_owner(replies, owners):
    counts = [[] for _ in range(owners)]
    for reply in replies:
        if reply is not None:
            owner, count = reply
            if not 0 <= owner < owners or count < 0:
                raise RuntimeError(f"Invalid rollout window quota reply: {reply!r}")
            counts[owner].append(count)
    if not all(counts):
        raise RuntimeError(
            f"Missing rollout window quota reply for a drafter replica: {counts}"
        )
    # All SP ranks normally report the same pool. Use the largest count
    # so a divergent rank cannot exceed its memory quota during top-up.
    return [max(replica_counts) for replica_counts in counts]


def collect_rollout_hidden(trainer, batch, metrics):
    for _ in prefetch_rollout_hidden(trainer, batch, metrics):
        pass


def prefetch_rollout_hidden(trainer, batch, metrics):
    """Yield after starting validation so Actor old-logprob can run in parallel."""
    plan = trainer._speco_plan_drafter_collection(DrafterCollectionSource.ROLLOUT)
    metrics.update(plan.metrics())
    trainer._speco_last_collected_samples = 0
    trainer._speco_last_collected_step = None
    if not plan.collect:
        return

    _, padded = trainer._speco_v1_batch_data(batch)
    if padded.batch["prompts"].size(0) == 0:
        metrics["drafter/rollout_hidden_collected"] = 0
        return
    if SESSION_KEY not in padded.non_tensor_batch:
        raise RuntimeError(
            f"Rollout hidden collection requires {SESSION_KEY} on non-empty trajectories. "
            "Stage the session bridge with "
            "python -m verl_speco.integration.uni_agent_rollout_bridge "
            "--uni-agent <uni_agent package path> --verl <verl package path>."
        )
    sessions = padded.non_tensor_batch[SESSION_KEY]

    step = int(trainer.global_steps)
    root = Path(os.environ[CAPTURE_DIR_ENV])
    training = trainer._speco_drafter_training_config()
    history = int(training.get("sample_last_n_steps", 4))
    min_version = max(1, step - history)
    mode = "ray" if training.get("rollout_hidden_node_local", False) else "efs"
    spool = get_spool(trainer, root, mode, metrics)
    spool.expire(min_version - 1)
    revisions = list(range(step - 1, min_version - 2, -1))
    quota = WINDOW_QUOTA_PER_REPLICA
    if (
        int(training["training_interval_steps"]) != 2
        or history != 1
        or not training["use_data_buffer"]
        or int(training["batch_size_per_gpu"]) > quota
    ):
        raise RuntimeError(
            "Rollout window quota requires a two-step cached drafter update"
        )
    owners = int(trainer._speco_owner_bucket_count() or 1)
    if step % 2:
        trainer._speco_set_drafter_global_step()
        retained = [0] * owners
    else:
        replies = trainer._ray_get_if_needed(
            trainer._require_speco_worker_group().set_global_step(
                step, report_rollout_windows=True
            )
        )
        retained = _retained_windows_by_owner(replies, owners)
    room = [max(quota - count, 0) for count in retained]
    metrics["drafter/rollout_hidden_update_cap_per_replica"] = quota
    for owner, count in enumerate(retained):
        metrics[f"drafter/rollout_hidden_retained_owner_{owner}"] = count
    if not any(room):
        metrics["drafter/rollout_hidden_collected"] = 0
        return
    prompt_width = padded.batch["prompts"].size(1)
    window = trainer._speco_oldlogprob_window_train_rows(training)
    sample_limit = min(
        len(sessions) * WINDOWS_PER_SESSION,
        int(training["dspark_collect_samples_per_step"]),
    )
    sample_limit = min(sample_limit, sum(room))
    max_samples = plan.max_samples_per_replica
    max_tokens = plan.max_tokens_per_replica
    # Try one valid window from each trajectory before admitting a second.
    by_slot: list[list[tuple]] = [[] for _ in range(WINDOWS_PER_SESSION)]
    visited = set()
    trajectories = {}
    reject_reasons = Counter()
    spool_sessions = 0
    started = perf_counter()
    for i, session in enumerate(sessions):
        if (
            not isinstance(session, str)
            or not SESSION_RE.fullmatch(session)
            or session in trajectories
        ):
            continue
        row_mask = padded.batch["attention_mask"][i].bool()
        ids = padded.batch["input_ids"][i][row_mask].cpu()
        response_mask = (
            padded.batch["response_mask"][i][row_mask[prompt_width:]].bool().cpu()
        )
        mask = torch.cat(
            (
                torch.zeros(ids.numel() - response_mask.numel(), dtype=torch.bool),
                response_mask,
            )
        )
        trajectories[session] = ids, mask
    matches = spool.index(revisions, list(trajectories))
    metrics["timing_s/green_spool_index"] = perf_counter() - started
    started = perf_counter()
    verification = spool.begin_verify(
        matches, trajectories, (step, window, ROLLOUT_HIDDEN_WIDTH, min_version)
    )
    yield
    wait_started = perf_counter()
    validated = spool.finish_verify(verification)
    metrics["timing_s/green_spool_verify"] = perf_counter() - started
    metrics["timing_s/green_spool_verify_tail"] = perf_counter() - wait_started
    for session in trajectories:
        candidates = matches.get(session, ())
        spool_sessions += bool(candidates)
        spans = []
        for path in candidates:
            entry, node = path
            item, reason, window_start = validated[node][entry]
            if item is None:
                reject_reasons[reason] += 1
                continue
            # Shared prefixes are fine. Deduplicate overlapping supervision
            # from retries by using the sampled response interval.
            start = item["_speco_rollout_context_start"]
            first_active = int(item["speco_window_loss_mask"][0].nonzero()[0])
            span = start + first_active, start + item["input_ids"].numel()
            if any(span[0] < last and first < span[1] for first, last in spans):
                reject_reasons["overlap"] += 1
                continue
            by_slot[len(spans)].append((path, item, start - window_start))
            spans.append(span)
            if len(spans) == WINDOWS_PER_SESSION:
                break
        if spans:
            visited.add(session)

    # Rotate the second step's first owner so both steps together stay balanced.
    # A partial commit gives no trustworthy offset and leaves the default of zero.
    previous_step, next_owner = getattr(
        trainer, "_speco_rollout_owner_cursor", (None, 0)
    )
    first_owner = next_owner if step % 2 == 0 and previous_step == step - 1 else 0
    samples, paths, bucket, pending = [], [], [], []
    started = perf_counter()
    admitted_sessions = Counter()
    admitted_starts = []
    counts = [0] * owners
    tokens = [0] * owners
    candidates = [entry for group in by_slot for entry in group]
    for path, item, hidden_start in candidates:
        if len(samples) >= sample_limit:
            break
        length = item["input_ids"].numel()
        eligible = [
            owner
            for owner in range(owners)
            if counts[owner] < room[owner]
            and (max_samples is None or counts[owner] < max_samples)
            and (max_tokens is None or tokens[owner] + length <= max_tokens)
        ]
        if not eligible:
            reject_reasons["owner_budget"] += 1
            continue
        routing = min(
            eligible,
            key=lambda owner: (
                retained[owner] + counts[owner],
                (owner - first_owner) % owners,
            ),
        )
        item["source_replica_rank"] = routing
        item["replica_rank"] = routing
        item["hidden_states_ref"] = spool.queue(path, hidden_start, length - 1, pending)
        counts[routing] += 1
        tokens[routing] += length
        samples.append(item)
        admitted_sessions[path[0][-1]] += 1
        admitted_starts.append(item.pop("_speco_rollout_context_start"))
        paths.append(path)
        bucket.append(routing)
    metrics["drafter/rollout_hidden_collected"] = 0
    metrics["drafter/rollout_hidden_candidates"] = len(candidates)
    spool.finish(pending)
    metrics["timing_s/green_spool_publish_refs"] = perf_counter() - started
    metrics["drafter/rollout_hidden_distinct_sessions"] = len(visited)
    metrics["drafter/rollout_hidden_spool_sessions"] = spool_sessions
    metrics["drafter/rollout_hidden_rejected_sessions"] = spool_sessions - len(visited)
    logger.warning(
        "SPECO prefix ingest step=%d eligible_sessions=%d spool_sessions=%d verified=%d admitted=%s reject=%s",
        step,
        len(trajectories),
        spool_sessions,
        len(candidates),
        counts,
        dict(reject_reasons),
    )
    if not samples:
        return
    metrics["drafter/rollout_hidden_two_window_candidates"] = len(by_slot[1])
    metrics["drafter/rollout_hidden_two_window_admitted"] = sum(
        count == 2 for count in admitted_sessions.values()
    )
    metrics["drafter/rollout_hidden_overlap_rejected"] = reject_reasons["overlap"]
    for version, count in Counter(item["target_version"] for item in samples).items():
        metrics[f"drafter/rollout_hidden_target_version_{version}"] = count

    payload = trainer._speco_get_drafter_scheduler().prepare_collection_payload(
        source=DrafterCollectionSource.ROLLOUT,
        samples=samples,
        owners=bucket,
        owner_count=owners,
        dispatch_bucket_count=trainer._speco_dispatch_bucket_count(),
        raw_samples=len(samples),
        collection_id=plan.collection_id,
    )
    outcome = trainer._speco_execute_collection(plan, payload)
    trainer._speco_last_collected_samples = outcome.collected_samples
    trainer._speco_last_collected_step = step if outcome.collected_samples else None
    metrics.update(outcome.metrics())
    metrics["drafter/rollout_hidden_collected"] = outcome.collected_samples
    logger.info(
        "SPECO_GREEN_WINDOWS step=%d last_n=%d verified=%d admitted=%d collected=%d "
        "two_window_candidates=%d two_window_admitted=%d overlap_rejected=%d "
        "start_range=%s target_versions=%s",
        step,
        history,
        len(candidates),
        len(samples),
        outcome.collected_samples,
        len(by_slot[1]),
        sum(count == 2 for count in admitted_sessions.values()),
        reject_reasons["overlap"],
        (min(admitted_starts), max(admitted_starts)),
        dict(Counter(item["target_version"] for item in samples)),
    )
    if outcome.collected_samples == len(paths):
        trainer._speco_rollout_owner_cursor = step, (first_owner + len(paths)) % owners
        counts = Counter(bucket)
        for owner in range(owners):
            metrics[f"drafter/rollout_hidden_collected_owner_{owner}"] = counts[owner]
        spool.remove(paths)
