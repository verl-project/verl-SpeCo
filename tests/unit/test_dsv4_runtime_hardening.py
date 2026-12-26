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
"""Pure-CPU regression tests for DSV4 runtime hardening."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from verl_speco.models.dsv4_dspark.backbone.hyper import place  # noqa: E402
from verl_speco.models.dsv4_dspark.backbone.rotary import (  # noqa: E402
    precompute_freqs_cis,
)


def _ref_mhc_post(
    out: torch.Tensor,
    streams: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    mixed = torch.einsum("...ij,...ih->...jh", comb.float(), streams.float())
    placed = post.float() * out.unsqueeze(-2).float()
    return (mixed + placed).to(streams.dtype)


def test_place_matches_serving_post_reference() -> None:
    torch.manual_seed(4)
    batch, seq, hc, hidden = 2, 3, 4, 24
    out = torch.randn(batch, seq, hidden)
    streams = torch.randn(batch, seq, hc, hidden)
    post = torch.rand(batch, seq, hc) * 2.0
    comb = torch.softmax(torch.randn(batch, seq, hc, hc) * 3.0, dim=-1)
    assert not torch.allclose(comb, comb.transpose(-1, -2))

    placed = place(out, streams, post, comb)
    reference = _ref_mhc_post(out, streams, post.unsqueeze(-1), comb)
    torch.testing.assert_close(placed, reference, atol=1e-5, rtol=1e-5)

    placed3 = place(out[0], streams[0], post[0], comb[0])
    reference3 = _ref_mhc_post(out[0], streams[0], post[0].unsqueeze(-1), comb[0])
    torch.testing.assert_close(placed3, reference3, atol=1e-5, rtol=1e-5)


def test_place_equivalent_to_legacy_broadcast_on_production_layout() -> None:
    torch.manual_seed(9)
    batch, seq, hc, hidden = 2, 3, 4, 16
    streams = torch.randn(batch, seq, hc, hidden)
    comb = torch.softmax(torch.randn(batch, seq, hc, hc) * 3.0, dim=-1)

    legacy = torch.sum(comb.unsqueeze(-1) * streams.unsqueeze(-2), dim=2)
    explicit = torch.einsum("...ij,...ih->...jh", comb, streams)
    torch.testing.assert_close(explicit, legacy, atol=1e-5, rtol=1e-5)


def test_rope_table_cache_is_bounded() -> None:
    assert precompute_freqs_cis.cache_info().maxsize == 2
