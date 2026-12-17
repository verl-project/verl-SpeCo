# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""The DSV4 router must renormalize exactly like the serving contract.

Serving reads ``config.norm_topk_prob`` (default true) for the fused top-k
renormalization. Training previously assumed the default unconditionally, so a
checkpoint shipping ``norm_topk_prob=false`` trained a different routing
distribution than it served.
"""

import json
import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from verl_speco.models.dsv4_dspark import DSV4DSparkConfig, _BackboneConfig
from verl_speco.models.dsv4_dspark.backbone.moe import Router


def _backbone_values(**overrides):
    values = dict(
        hidden_size=8,
        rms_norm_eps=1e-6,
        num_hidden_layers=2,
        dsv4_num_heads=2,
        dsv4_head_dim=4,
        dsv4_rope_head_dim=2,
        dsv4_q_lora_rank=4,
        dsv4_o_lora_rank=4,
        dsv4_o_groups=1,
        dsv4_rope_theta=10000.0,
        dsv4_rope_factor=1.0,
        dsv4_original_seq_len=4096,
        dsv4_beta_fast=32.0,
        dsv4_beta_slow=1.0,
        dsv4_n_routed_experts=4,
        dsv4_n_shared_experts=1,
        dsv4_n_activated_experts=2,
        dsv4_moe_inter_dim=16,
        dsv4_score_func="softmax",
        dsv4_route_scale=1.0,
        dsv4_swiglu_limit=10.0,
        dsv4_hc_mult=4,
        dsv4_hc_sinkhorn_iters=20,
        dsv4_hc_eps=1e-6,
    )
    values.update(overrides)
    return values


def _backbone_config(**overrides):
    return SimpleNamespace(**_backbone_values(**overrides))


def _router(score_func="softmax", norm_topk_prob=None):
    cfg = SimpleNamespace(
        n_activated_experts=2,
        route_scale=1.0,
        score_func=score_func,
        n_routed_experts=4,
        hidden_size=8,
    )
    if norm_topk_prob is not None:
        cfg.norm_topk_prob = norm_topk_prob
    return Router(cfg)


def test_backbone_config_forwards_norm_topk_prob():
    """The plain-attribute backbone config must carry the serving flag."""
    assert (
        _BackboneConfig(_backbone_config(norm_topk_prob=False)).norm_topk_prob is False
    )
    assert _BackboneConfig(_backbone_config(norm_topk_prob=True)).norm_topk_prob is True
    # An explicit null counts as "unset"; the serving default is true.
    assert _BackboneConfig(_backbone_config(norm_topk_prob=None)).norm_topk_prob is True


def test_backbone_config_defaults_to_serving_true_when_absent():
    assert _BackboneConfig(_backbone_config()).norm_topk_prob is True


def test_checkpoint_loader_maps_scoring_func_before_norm_topk_validation(tmp_path):
    """A serving-valid softmax checkpoint must not trip the sqrtsoftplus guard.

    vLLM serving reads the standard ``scoring_func`` field. The production
    loader must map it onto ``dsv4_score_func`` before Router validates
    ``norm_topk_prob``; otherwise this checkpoint is rejected as if it were
    sqrtsoftplus.
    """
    values = _backbone_values(norm_topk_prob=False)
    values.pop("dsv4_score_func")
    values["scoring_func"] = "softmax"
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")

    config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert config.dsv4_score_func == "softmax"

    router = Router(_BackboneConfig(config))
    assert router.score_func == "softmax"
    assert router.renormalize is False


def test_checkpoint_loader_treats_null_internal_score_func_as_unset(tmp_path):
    values = _backbone_values(dsv4_score_func=None, norm_topk_prob=False)
    values["scoring_func"] = "softmax"
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")

    config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert config.dsv4_score_func == "softmax"
    assert Router(_BackboneConfig(config)).score_func == "softmax"


def test_checkpoint_loader_prefers_serving_scoring_func_on_conflict(
    tmp_path, caplog
):
    """Legacy SpeCo exports carry the stale internal sqrtsoftplus default.

    ``scoring_func`` is what vLLM serves, so it must win over a conflicting
    ``dsv4_score_func``; otherwise the old export is rejected by the Router
    guard when norm_topk_prob=false.
    """
    values = _backbone_values(dsv4_score_func="sqrtsoftplus", norm_topk_prob=False)
    values["scoring_func"] = "softmax"
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))

    assert config.dsv4_score_func == "softmax"
    assert "conflicting scoring_func" in caplog.text
    exported = config.to_dict()
    assert exported["scoring_func"] == "softmax"
    assert exported["dsv4_score_func"] == "softmax"
    router = Router(_BackboneConfig(config))
    assert router.score_func == "softmax"
    assert router.renormalize is False


def test_checkpoint_loader_uses_internal_score_func_when_standard_absent(tmp_path):
    values = _backbone_values(dsv4_score_func="sigmoid", norm_topk_prob=True)
    values.pop("scoring_func", None)
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")

    config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert config.dsv4_score_func == "sigmoid"


def test_checkpoint_config_normalizes_null_norm_topk_prob_for_export(tmp_path):
    values = _backbone_values(dsv4_score_func="sqrtsoftplus", norm_topk_prob=None)
    (tmp_path / "config.json").write_text(json.dumps(values), encoding="utf-8")

    config = DSV4DSparkConfig.from_dsv4_dspark_pretrained(str(tmp_path))
    assert config.norm_topk_prob is True
    # Serving consumes the exported config; it must never see null/None.
    assert config.to_dict()["norm_topk_prob"] is True


def test_checkpoint_config_rejects_non_boolean_norm_topk_prob():
    with pytest.raises(TypeError, match="norm_topk_prob"):
        DSV4DSparkConfig.from_dsv4_dspark_dict(
            _backbone_values(norm_topk_prob="true")
        )


def test_diff_export_always_carries_norm_topk_prob():
    default = DSV4DSparkConfig(**_backbone_values())
    assert default.to_diff_dict()["norm_topk_prob"] is True
    disabled = DSV4DSparkConfig(**_backbone_values(norm_topk_prob=False))
    assert disabled.to_diff_dict()["norm_topk_prob"] is False


def test_router_softmax_renormalizes_only_when_configured():
    torch.manual_seed(0)
    inputs = torch.randn(5, 8)

    default = _router("softmax")
    assert default.renormalize is True
    weights_default, _ = default(inputs)
    assert torch.allclose(weights_default.sum(-1), torch.ones(5), atol=1e-5)

    disabled = _router("softmax", norm_topk_prob=False)
    assert disabled.renormalize is False
    weights_disabled, _ = disabled(inputs)
    # Top-2 of a 4-way softmax cannot sum to one without renormalization.
    assert not torch.allclose(weights_disabled.sum(-1), torch.ones(5), atol=1e-5)


def test_router_sqrtsoftplus_always_renormalizes():
    torch.manual_seed(0)
    router = _router("sqrtsoftplus")
    assert router.renormalize is True
    weights, _ = router(torch.randn(5, 8))
    assert torch.allclose(weights.sum(-1), torch.ones(5), atol=1e-5)


@pytest.mark.parametrize("score_func", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("norm_topk_prob", [True, False])
def test_router_matches_serving_topk_weights(score_func, norm_topk_prob):
    """Compare actual top-k weights, not just the renormalize flag.

    Pinned vLLM-Ascend semantics:
    - softmax and sigmoid honor ``norm_topk_prob``; sigmoid + false falls back
      to the grouped router, which skips normalization;
    - sqrtsoftplus is always renormalized by the fused hash op, regardless of
      the flag.
    """
    torch.manual_seed(0)
    inputs = torch.randn(5, 8)
    router = _router(score_func, norm_topk_prob=norm_topk_prob)
    weights, indices = router(inputs)

    logits = F.linear(inputs.float(), router.weight.float())
    if score_func == "softmax":
        scores = logits.softmax(dim=-1)
    elif score_func == "sigmoid":
        scores = logits.sigmoid()
    else:
        scores = F.softplus(logits).clamp_min(1e-6).sqrt()
    expected_indices = scores.topk(router.topk, dim=-1)[1]
    expected = scores.gather(1, expected_indices)
    should_renormalize = score_func == "sqrtsoftplus" or norm_topk_prob
    if should_renormalize:
        expected = expected / (expected.sum(dim=-1, keepdim=True) + 1e-8)
    expected = expected * router.route_scale

    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(weights, expected, rtol=1e-6, atol=1e-6)

    if should_renormalize:
        assert torch.allclose(weights.sum(-1), torch.ones(5), atol=1e-5)
    else:
        assert not torch.allclose(weights.sum(-1), torch.ones(5), atol=1e-5)
