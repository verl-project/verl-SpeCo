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
"""Worker routing for legacy scalar and structured verl mesh metadata."""

import os
from functools import partial
from numbers import Integral


def normalize_dispatch_ranks(mesh_name, mapping) -> list[int]:
    ranks = []
    for worker_rank, info in enumerate(mapping):
        rank = getattr(info, "dp_rank", info)
        if isinstance(rank, bool) or not isinstance(rank, Integral) or rank < 0:
            raise ValueError(
                f"Mesh {mesh_name!r}, worker {worker_rank}: expected a nonnegative integer dp_rank, got {rank!r}"
            )
        ranks.append(int(rank))
    # Workers can share a DP rank, but a missing rank would leave a batch shard unassigned.
    unique_ranks = set(ranks)
    if ranks and len(unique_ranks) != max(ranks) + 1:
        raise ValueError(
            f"Mesh {mesh_name!r}: expected contiguous dp_rank values starting at 0, got {sorted(unique_ranks)}"
        )
    return ranks


def normalize_collect_mask(mesh_name, mapping) -> list[bool]:
    mask = []
    for worker_rank, info in enumerate(mapping):
        flag = getattr(info, "is_collect", info)
        if not isinstance(flag, Integral) or flag not in (0, 1):
            raise ValueError(
                f"Mesh {mesh_name!r}, worker {worker_rank}: invalid is_collect flag {flag!r}"
            )
        mask.append(bool(flag))
    return mask


def resolve_owner_buckets(
    mesh_name, mapping, collect_info, *, world_size: int
) -> tuple[tuple[int, ...], int]:
    """Return the ranks that collect samples and the full RPC bucket count."""
    if mapping is None or collect_info is None:
        raise ValueError(f"Mesh {mesh_name!r}: missing dispatch or collect metadata")
    ranks = normalize_dispatch_ranks(mesh_name, mapping)
    mask = normalize_collect_mask(mesh_name, collect_info)
    if len(ranks) != world_size or len(mask) != world_size:
        raise ValueError(
            f"Mesh {mesh_name!r}: expected {world_size} workers, "
            f"got {len(ranks)} dispatch ranks and {len(mask)} collect flags"
        )
    owners = {ranks[i] for i, collect in enumerate(mask) if collect}
    if not owners:
        raise ValueError(f"Mesh {mesh_name!r}: no worker collects samples")
    # Workers outside the training group still need an empty slot for dispatch.
    return tuple(sorted(owners)), max(ranks) + 1


def _dispatch_nd_compute(
    dp_rank_mapping: list[int], dp_size, worker_group, *args, **kwargs
):
    from verl.single_controller.base.worker_group import WorkerGroup
    from verl.utils.ray_utils import parallel_put

    assert isinstance(worker_group, WorkerGroup)

    def dispatch_value(value):
        if not isinstance(value, (tuple, list)):
            return [value for _ in range(worker_group.world_size)]
        assert len(value) == dp_size
        max_workers = max(1, min(len(value), os.cpu_count()))
        value_refs = parallel_put(value, max_workers=max_workers)
        return [value_refs[dp_rank_mapping[i]] for i in range(worker_group.world_size)]

    all_args = [dispatch_value(arg) for arg in args]
    all_kwargs = {key: dispatch_value(value) for key, value in kwargs.items()}

    return tuple(all_args), all_kwargs


def _collect_nd_compute(collect_mask: list[bool], worker_group, output):
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    assert len(output) == worker_group.world_size
    return [
        output[global_rank]
        for global_rank in range(worker_group.world_size)
        if collect_mask[global_rank]
    ]


def _dispatch_lazy_compute(mesh_name, worker_group, *args, **kwargs):
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)

    if mesh_name not in worker_group._dispatch_info:
        worker_group._dispatch_info[mesh_name] = worker_group._query_dispatch_info(
            mesh_name
        )
        assert len(worker_group._dispatch_info[mesh_name]) == worker_group.world_size

    dp_rank_mapping = normalize_dispatch_ranks(
        mesh_name, worker_group._dispatch_info[mesh_name]
    )
    dp_size = max(dp_rank_mapping) + 1
    return _dispatch_nd_compute(dp_rank_mapping, dp_size, worker_group, *args, **kwargs)


def _collect_lazy_compute(mesh_name, worker_group, *args, **kwargs):
    from verl.single_controller.base.worker_group import WorkerGroup

    assert isinstance(worker_group, WorkerGroup)
    assert mesh_name in worker_group._dispatch_info

    if mesh_name not in worker_group._collect_info:
        worker_group._collect_info[mesh_name] = worker_group._query_collect_info(
            mesh_name
        )
        assert len(worker_group._collect_info[mesh_name]) == worker_group.world_size

    collect_mask = normalize_collect_mask(
        mesh_name, worker_group._collect_info[mesh_name]
    )
    return _collect_nd_compute(collect_mask, worker_group, *args, **kwargs)


def make_nd_compute_dispatch_fn(mesh_name):
    return {
        "dispatch_fn": partial(_dispatch_lazy_compute, mesh_name),
        "collect_fn": partial(_collect_lazy_compute, mesh_name),
    }
