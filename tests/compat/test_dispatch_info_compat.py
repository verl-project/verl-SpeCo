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
"""Cover legacy and structured verl worker routing metadata."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from verl_speco.workers.dispatch import (
    make_nd_compute_dispatch_fn,
    normalize_collect_mask,
    normalize_dispatch_ranks,
    resolve_owner_buckets,
)


@pytest.mark.parametrize("structured", [False, True])
def test_worker_dispatch_and_collect(structured):
    class WorkerGroup:
        world_size = 4

    group = WorkerGroup()
    ranks = [0, 0, 1, 1]
    mask = [True, False, True, False]
    dispatch = (
        [SimpleNamespace(dp_rank=n, is_mp_src=i % 2 == 0) for i, n in enumerate(ranks)]
        if structured
        else ranks
    )
    collect = [SimpleNamespace(is_collect=v) for v in mask] if structured else mask
    group._dispatch_info = {}
    group._collect_info = {}
    group._query_dispatch_info = lambda _: dispatch
    group._query_collect_info = lambda _: collect
    route = make_nd_compute_dispatch_fn("route")
    worker_module = types.ModuleType("verl.single_controller.base.worker_group")
    worker_module.WorkerGroup = WorkerGroup
    ray_module = types.ModuleType("verl.utils.ray_utils")
    ray_module.parallel_put = lambda value, max_workers: value
    with patch.dict(
        sys.modules,
        {worker_module.__name__: worker_module, ray_module.__name__: ray_module},
    ):
        args, kwargs = route["dispatch_fn"](group, [10, 20], token=["a", "b"])
        assert args == ([10, 10, 20, 20],)
        assert kwargs == {"token": ["a", "a", "b", "b"]}
        assert route["collect_fn"](group, [11, 12, 21, 22]) == [
            11,
            21,
        ]
    assert group._dispatch_info["route"] is dispatch
    assert group._collect_info["route"] is collect


@pytest.mark.parametrize("bad_rank", [None, True, -1, 0.5, "1", object()])
def test_dispatch_rank_reports_invalid_worker(bad_rank):
    with pytest.raises(ValueError, match="actor.*worker 1.*dp_rank"):
        normalize_dispatch_ranks("actor", [0, SimpleNamespace(dp_rank=bad_rank)])


def test_dispatch_ranks_preserve_worker_order_and_replicas():
    assert normalize_dispatch_ranks("route", [1, 0, 1, 0]) == [1, 0, 1, 0]


@pytest.mark.parametrize("ranks", [[0, 0, 2, 2], [1, 1]])
@pytest.mark.parametrize("structured", [False, True])
def test_dispatch_ranks_reject_missing_buckets(ranks, structured):
    mapping = [SimpleNamespace(dp_rank=n) for n in ranks] if structured else ranks
    with pytest.raises(ValueError, match="Mesh 'route'.*contiguous.*starting at 0"):
        normalize_dispatch_ranks("route", mapping)


@pytest.mark.parametrize("invalid", [None, 2, "False", SimpleNamespace(other=False)])
def test_collect_flag_reports_invalid_worker(invalid):
    with pytest.raises(ValueError, match="train.*worker 1.*is_collect"):
        normalize_collect_mask("train", [True, invalid])


@pytest.mark.parametrize("structured", [False, True])
def test_owner_buckets_keep_dispatch_slots_without_collectors(structured):
    ranks = [0, 2, 1, 2]
    mask = [True, False, True, False]
    if structured:
        ranks = [SimpleNamespace(dp_rank=r) for r in ranks]
        mask = [SimpleNamespace(is_collect=v) for v in mask]
    assert resolve_owner_buckets("route", ranks, mask, world_size=4) == ((0, 1), 3)


@pytest.mark.parametrize(
    ("ranks", "mask"),
    [
        ([0, 1], None),
        (None, [True, False]),
        ([0, 1], [True]),
        ([0], [True, False]),
        ([0], [True]),
        ([0, 1], [False, False]),
    ],
)
def test_owner_buckets_reject_invalid_routing(ranks, mask):
    with pytest.raises(ValueError, match="route"):
        resolve_owner_buckets("route", ranks, mask, world_size=2)
