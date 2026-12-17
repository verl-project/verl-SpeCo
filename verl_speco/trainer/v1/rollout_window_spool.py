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
"""Read and validate Rollout windows on the node that wrote them."""

import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import ray
import torch

from verl_speco.trainer.v1.rollout_hidden_memory import read_window
from verl_speco.trainer.v1.rollout_hidden_sample import CAPTURE_DIR_ENV, verified_sample


class WindowStore:
    def __init__(self, root, node_local=False):
        self.root = Path(root)
        if node_local:
            configured = os.getenv(CAPTURE_DIR_ENV)
            if not configured or Path(configured) != self.root:
                raise ValueError(
                    f"Rollout spool on node {ray.get_runtime_context().get_node_id()} "
                    f"requires {CAPTURE_DIR_ENV}={self.root}, got {configured!r}"
                )
            torch.set_num_threads(1)

    def acceptance_counts(self, directory):
        from verl_speco.integration.acceptance_memory import read_counts

        return ray.get_runtime_context().get_node_id(), read_counts(directory)

    def index(self, revisions, sessions):
        output = defaultdict(list)
        for order, revision in enumerate(revisions):
            for session in sessions:
                folder = self.root / str(revision) / session
                for path in sorted(folder.glob("*.shm")):
                    output[session].append((order, path.name, revision, session))
        return dict(output)

    def path(self, entry):
        _, name, revision, session = entry
        return self.root / str(revision) / session / name

    def verify(self, requests, step, rows, width, min_version):
        results = {}
        for entry, ids, mask in requests:
            try:
                data = read_window(self.path(entry))
                revision = data.get("target_revision")
                if type(revision) is not int or revision != entry[2]:
                    results[entry] = (None, "revision", None)
                    continue
                item, reason = verified_sample(
                    data,
                    ids,
                    mask,
                    session=entry[-1],
                    step=step,
                    rows=rows,
                    width=width,
                    min_version=min_version,
                )
                if item is not None:
                    del item["hidden_states"]
                    # A slice may otherwise serialize the original trajectory storage.
                    item["input_ids"] = item["input_ids"].clone()
                results[entry] = (
                    item,
                    reason,
                    data["start_position"] if item is not None else None,
                )
                del data
            except (OSError, RuntimeError, ValueError):
                results[entry] = (None, "read_error", None)
        return results

    def publish(self, entry, start, rows):
        hidden = read_window(self.path(entry))["hidden_states"][:, start : start + rows]
        flat = hidden.transpose(0, 1).reshape(1, rows, -1)
        if flat.untyped_storage().nbytes() != flat.numel() * flat.element_size():
            flat = flat.clone()
        return flat, True

    def remove(self, entries):
        for entry in entries:
            self.path(entry).unlink(missing_ok=True)

    def expire(self, min_revision):
        from verl_speco.trainer.v1.online_rollout_ingest import discard_expired_windows

        discard_expired_windows(self.root, min_revision)


class RolloutSpool:
    def __init__(self, root, mode, *, nnodes=2, n_gpus_per_node=16):
        self.cluster = mode == "ray"
        if not self.cluster:
            self.stores = [WindowStore(root)]
            return

        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        live = {
            node["NodeID"]: node["Resources"] for node in ray.nodes() if node["Alive"]
        }
        nodes = sorted(
            node
            for node, resources in live.items()
            if resources.get("NPU", 0) == n_gpus_per_node
        )
        if min(nnodes, n_gpus_per_node) <= 0 or len(nodes) != nnodes:
            observed = {
                node: {key: resources.get(key, 0) for key in ("CPU", "GPU", "NPU")}
                for node, resources in live.items()
            }
            raise RuntimeError(
                f"Rollout spool expected trainer.nnodes={nnodes} with "
                f"NPU=trainer.n_gpus_per_node={n_gpus_per_node} each, "
                f"matched {len(nodes)}. Live Ray resources: {observed}"
            )
        worker = ray.remote(num_cpus=0)(WindowStore)
        self.stores = [
            worker.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False)
            ).remote(str(root), node_local=True)
            for node in nodes
        ]

    def call_all(self, method, *args_by_store):
        if self.cluster:
            refs = [
                getattr(store, method).remote(*args)
                for store, args in zip(self.stores, args_by_store, strict=True)
            ]
            return ray.get(refs, timeout=300)
        return [getattr(self.stores[0], method)(*args_by_store[0])]

    def expire(self, min_revision):
        self.call_all("expire", *[(min_revision,) for _ in self.stores])

    def index(self, revisions, sessions):
        matches = self.call_all("index", *[(revisions, sessions) for _ in self.stores])
        merged = defaultdict(list)
        for node, match in enumerate(matches):
            for session, entries in match.items():
                merged[session].extend((entry, node) for entry in entries)
        for entries in merged.values():
            entries.sort()  # newest revision first, then original filename order
        return merged

    def begin_verify(self, matches, trajectories, settings):
        requests = [[] for _ in self.stores]
        for session, candidates in matches.items():
            ids, mask = trajectories[session]
            for entry, node in candidates:
                requests[node].append((entry, ids, mask))
        if self.cluster:
            return [
                store.verify.remote(batch, *settings)
                for store, batch in zip(self.stores, requests, strict=True)
            ]
        return [self.stores[0].verify(requests[0], *settings)]

    def finish_verify(self, verification):
        if self.cluster:
            return ray.get(verification, timeout=300)
        return verification

    def queue(self, address, start, rows, pending):
        entry, node = address
        if self.cluster:
            data, done = (
                self.stores[node]
                .publish.options(num_returns=2)
                .remote(entry, start, rows)
            )
            pending.append(done)
            return data
        hidden, _ = self.stores[0].publish(entry, start, rows)
        return ray.put(hidden)

    def finish(self, pending):
        if pending:
            ray.get(pending, timeout=300)

    def remove(self, addresses):
        paths = [[] for _ in self.stores]
        for entry, node in addresses:
            paths[node].append(entry)
        self.call_all("remove", *[(entries,) for entries in paths])


def get_spool(trainer, root, mode, metrics):
    started = perf_counter()
    spool = getattr(trainer, "_speco_rollout_spool", None)
    if spool is None:
        if mode == "ray":
            config = trainer.config.trainer
            spool = RolloutSpool(
                root,
                mode,
                nnodes=int(config.nnodes),
                n_gpus_per_node=int(config.n_gpus_per_node),
            )
        else:
            spool = RolloutSpool(root, mode)
        trainer._speco_rollout_spool = spool
    metrics["timing_s/green_spool_init"] = perf_counter() - started
    return spool
