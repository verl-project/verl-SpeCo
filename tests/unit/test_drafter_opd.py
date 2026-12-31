# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
from torch.nn import functional as F

from verl_speco.backends.drafter_opd import (
    DraftOPDObjective,
    plan_trace_anchors,
    preprocess_trace,
)
from verl_speco.rollout_feedback_config import resolve_rollout_feedback_config
from verl_speco.integration.verify_trace import (
    TRACE_KEY,
    TURN_TRACES,
    collect_turn_trace,
    finish_verify_step,
    merge_turn_traces,
    snapshot_verify_step,
    token_digest,
    validate_verify_trace,
    align_trace_to_prompt,
)


def opd_config(**options):
    opd = {key: options.pop(key) for key in ("loss", "chunk_size") if key in options}
    return resolve_rollout_feedback_config(
        {"rollout_feedback": {"mode": "opd", "capture": True, **options, "opd": opd}}
    )


def trace(layout="dspark", capacity=3):
    return {
        "layout": layout,
        "num_spec_tokens": capacity,
        "prompt_length": 3,
        "response_length": 6,
        "steps": [
            {
                "anchor": 2,
                "commit": 1,
                "drafts": 0,
                "accepted": 0,
                "raw_generated": 1,
                "truncated": False,
            },
            {
                "anchor": 3,
                "commit": 2,
                "drafts": 3,
                "accepted": 1,
                "raw_generated": 2,
                "truncated": False,
            },
            {
                "anchor": 5,
                "commit": 3,
                "drafts": 3,
                "accepted": 3,
                "raw_generated": 4,
                "truncated": True,
            },
        ],
    }


def test_scheduler_snapshot_preserves_raw_acceptance_after_stop_and_grammar():
    request = SimpleNamespace(
        prompt_token_ids=[1, 2, 3], _output_token_ids=[4], is_finished=lambda: False
    )
    scheduler = SimpleNamespace(requests={"r": request})
    scheduled = SimpleNamespace(
        num_scheduled_tokens={"r": 4},
        scheduled_spec_decode_tokens={"r": [-1] * 3},
        num_invalid_spec_tokens={"r": 1},
    )
    output = SimpleNamespace(req_id_to_index={"r": 0}, sampled_token_ids=[[5, 6, 7]])
    snapshot = snapshot_verify_step(scheduler, scheduled, output)
    # Scheduler truncates at EOS and removes the finished request.
    request._output_token_ids.append(5)
    scheduler.requests.clear()
    result = finish_verify_step(snapshot, layout="dspark", capacity=3)["r"]
    step = result["steps"][0]
    assert step == {
        "anchor": 3,
        "commit": 1,
        "drafts": 2,
        "accepted": 2,
        "raw_generated": 3,
        "truncated": True,
    }


@pytest.mark.parametrize("layout", ["dflash", "dspark"])
def test_trace_crop_retains_first_response_anchor_and_does_not_invent_rejection(layout):
    source = trace(layout)
    validate_verify_trace(source, layout=layout, capacity=3)
    plan = preprocess_trace(
        {TRACE_KEY: source, "_verl_feature_start": 2},
        start=1,
        end=7,
        layout=layout,
        capacity=3,
        device="cpu",
    )
    assert plan[0].tolist() == [1, 2, 1]
    assert plan[2].tolist() == [3, 3, 0]
    assert (plan[1] == -1).all()


def test_missing_trace_fails_unless_allowed():
    kwargs = dict(start=0, end=4, layout="dspark", capacity=3, device="cpu")
    with pytest.raises(ValueError, match="captured verification trace"):
        preprocess_trace({}, **kwargs)
    plan = preprocess_trace({}, allow_missing=True, **kwargs)
    assert plan.shape == (4, 3) and (plan == -1).all()
    # A malformed trace still fails when missing traces are allowed.
    source = trace()
    source["steps"][1]["accepted"] = 4
    with pytest.raises(ValueError):
        preprocess_trace({TRACE_KEY: source}, allow_missing=True, **kwargs)


def test_mixed_plan_never_repeats_a_random_anchor_as_trace_anchor():
    anchors = torch.tensor([[2, 5]]).expand(256, -1)
    keep = torch.ones_like(anchors, dtype=torch.bool)
    coords = torch.full((256, 8, 3), -1)
    coords[:, 2] = torch.tensor([1, 2, 1])
    coords[:, 5] = torch.tensor([0, 1, 1])
    torch.manual_seed(3)
    result, valid, accepted, visible, _ = plan_trace_anchors(
        anchors, keep, coords, planner="mixed", random_ratio=0.5
    )
    assert valid.all()
    assert (result[:, 0] != result[:, 1]).all()
    assert ((accepted[:, 0] == -1) & (visible[:, 0] == -1)).all()
    assert (visible[:, 1] > 0).all()


def test_plan_rows_mask_leaves_rows_untouched_without_drawing_randomness():
    anchors = torch.tensor([[1, 3], [1, 3]])
    keep = torch.ones_like(anchors, dtype=torch.bool)
    coords = torch.full((2, 6, 3), -1)
    coords[:, 4] = torch.tensor([0, 2, 1])
    torch.manual_seed(5)
    full = plan_trace_anchors(anchors, keep, coords, planner="mixed", random_ratio=0.5)
    torch.manual_seed(5)
    masked = plan_trace_anchors(
        anchors, keep, coords, planner="mixed", random_ratio=0.5,
        rows=torch.tensor([True, False]),
    )
    assert torch.equal(masked[0][0], full[0][0]) and torch.equal(masked[1][0], full[1][0])
    assert masked[0][1].tolist() == [1, 3] and masked[1][1].all()
    assert (masked[2][1] == -1).all()


def test_mixed_plan_overlap_keeps_random_priority_and_masks_shortfall():
    anchors = torch.tensor([[10, 11, 12, 13]])
    keep = torch.tensor([[True, False, False, False]])
    coords = torch.full((1, 31, 3), -1)
    coords[0, 10] = torch.tensor([1, 2, 1])
    coords[0, 20] = torch.tensor([2, 3, 0])
    coords[0, 30] = torch.tensor([0, 1, 1])
    result, valid, accepted, visible, reject = plan_trace_anchors(
        anchors, keep, coords, planner="mixed", random_ratio=0.25
    )
    assert valid.tolist() == [[True, True, True, False]]
    assert result[0, 0] == 10 and accepted[0, 0] == visible[0, 0] == -1
    assert not reject[0, 0]
    assert set(result[valid].tolist()) == {10, 20, 30}
    for slot in (1, 2):
        expected = coords[0, result[0, slot]]
        assert accepted[0, slot] == expected[0]
        assert visible[0, slot] == expected[1]
        assert reject[0, slot] == expected[2].bool()


def test_batched_mixed_plan_packs_different_shortfalls_per_row():
    anchors = torch.tensor([[10, 11, 12, 13]]).expand(3, -1)
    keep = torch.tensor([[False, False, False, False],
                         [True, False, False, False],
                         [True, True, False, False]])
    coords = torch.full((3, 31, 3), -1)
    coords[:, 10] = torch.tensor([1, 2, 1])
    coords[:, 20] = torch.tensor([2, 3, 0])
    coords[:, 30] = torch.tensor([0, 1, 1])
    result, valid, accepted, visible, reject = plan_trace_anchors(
        anchors, keep, coords, planner="mixed", random_ratio=0.5
    )
    assert valid.sum(1).tolist() == [2, 3, 4]
    for row in range(3):
        assert valid[row].tolist() == [True] * (row + 2) + [False] * (2 - row)
        assert set(result[row, :row].tolist()) == set(anchors[row, keep[row]].tolist())
        assert (accepted[row, :row] == -1).all()
        assert (visible[row, :row] == -1).all()
        assert not reject[row, :row].any()
        trace_slots = valid[row] & (accepted[row] >= 0)
        selected = result[row, trace_slots]
        assert selected.unique().numel() == 2
        assert not torch.isin(selected, result[row, :row]).any()
        assert torch.equal(accepted[row, trace_slots], coords[row, selected, 0])
        assert torch.equal(visible[row, trace_slots], coords[row, selected, 1])
        assert torch.equal(reject[row, trace_slots], coords[row, selected, 2].bool())


@pytest.mark.parametrize("planner", ["mixed", "trace"])
def test_excluded_rows_do_not_advance_rng_and_keep_sparse_sampler(planner):
    anchors = torch.tensor([[1, 3, 5, 7], [0, 2, 4, 6], [2, 4, 6, 8]])
    keep = torch.tensor([[True, False, True, False]]).expand(3, -1).clone()
    coords = torch.full((3, 10, 3), -1)
    coords[:, [2, 4, 6, 8]] = torch.tensor([1, 2, 1])
    rows = torch.tensor([True, False, True])
    torch.manual_seed(13)
    reference = plan_trace_anchors(
        anchors[rows], keep[rows], coords[rows], planner=planner, random_ratio=0.25
    )
    reference_rng = torch.random.get_rng_state().clone()
    torch.manual_seed(13)
    actual = plan_trace_anchors(
        anchors, keep, coords, planner=planner, random_ratio=0.25, rows=rows
    )
    assert torch.equal(torch.random.get_rng_state(), reference_rng)
    for output, expected in zip(actual, reference, strict=True):
        assert torch.equal(output[rows], expected)
    assert torch.equal(actual[0][~rows], anchors[~rows])
    assert torch.equal(actual[1][~rows], keep[~rows])
    assert (actual[2][~rows] == -1).all() and (actual[3][~rows] == -1).all()
    assert not actual[4][~rows].any()
    before = torch.random.get_rng_state().clone()
    plan_trace_anchors(
        anchors, keep, coords, planner=planner, random_ratio=0.25,
        rows=torch.zeros(3, dtype=torch.bool),
    )
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("bsz,budget,trace_len", [(0, 4, 8), (2, 0, 8), (2, 4, 0), (2, 4, 1)])
@pytest.mark.parametrize("planner,ratio", [("trace", 0), ("mixed", 0), ("mixed", 1)])
def test_batched_planner_handles_empty_pools(bsz, budget, trace_len, planner, ratio):
    anchors = torch.zeros((bsz, budget), dtype=torch.long)
    keep = torch.zeros_like(anchors, dtype=torch.bool)
    coords = torch.full((bsz, trace_len, 3), -1)
    result = plan_trace_anchors(anchors, keep, coords, planner=planner, random_ratio=ratio)
    assert all(t.shape == anchors.shape for t in result)
    assert not result[1].any()
    assert (result[2] == -1).all() and (result[3] == -1).all()
    assert not result[4].any()


def test_opd_plan_keeps_random_blocks_untruncated():
    objective = DraftOPDObjective(opd_config(), layout="dspark", loss_mode="full_vocab",
                                  per_position_loss_weight="fixed_exp_decay")
    coords = torch.full((1, 6, 3), -1)
    coords[0, 4] = torch.tensor([0, 2, 1])
    _, keep, accepted, visible, _ = objective.plan(
        torch.tensor([[1, 3, 5, 0]]), torch.ones(1, 4, dtype=torch.bool), coords
    )
    trace_slots = accepted >= 0
    assert (visible[~trace_slots] == torch.iinfo(torch.long).max).all()
    assert visible[trace_slots].tolist() == [2]


@pytest.mark.parametrize(
    "field,value", [("accepted", 4), ("anchor", 4), ("truncated", True), ("commit", 0)]
)
def test_malformed_trace_fails(field, value):
    source = trace()
    source["steps"][1][field] = value
    with pytest.raises(ValueError):
        validate_verify_trace(source, layout="dspark", capacity=3)


def test_trace_layout_and_capacity_must_match():
    with pytest.raises(ValueError):
        validate_verify_trace(trace(), layout="dflash", capacity=3)
    with pytest.raises(ValueError):
        validate_verify_trace(trace(), layout="dspark", capacity=2)


@pytest.mark.parametrize("layout", ["dflash", "dspark"])
def test_e2e_tv_matches_dense_reference_and_gradient(layout):
    torch.manual_seed(7)
    offset = int(layout == "dflash")
    base = torch.zeros(1, 3, 3 + offset)
    base[0, 0, offset : offset + 2] = 1
    base[0, 1, offset:] = 1
    active = base.reshape(-1).bool()
    logits = torch.randn(5, 7, requires_grad=True)
    hidden = torch.randn(5, 4)
    weight = torch.randn(7, 4)
    objective = DraftOPDObjective(
        opd_config(chunk_size=2),
        layout=layout,
        loss_mode="full_vocab",
        per_position_loss_weight="fixed_exp_decay",
    )
    actual = objective(logits, hidden, weight, base, active, position_weights=base)
    tv = (F.softmax(hidden @ weight.T, -1) - F.softmax(logits, -1)).abs().sum(-1) / 2
    expected = torch.stack(
        [1 - (1 - tv[:2]).cumprod(0).mean(), 1 - (1 - tv[2:]).cumprod(0).mean()]
    ).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits, retain_graph=True)[0],
        torch.autograd.grad(expected, logits)[0],
    )


def test_empty_tv_keeps_gradient_graph():
    objective = DraftOPDObjective(
        opd_config(),
        layout="dspark",
        loss_mode="full_vocab",
        per_position_loss_weight="fixed_exp_decay",
    )
    logits = torch.empty(0, 7, requires_grad=True)
    loss = objective(
        logits,
        torch.empty(0, 4),
        torch.randn(7, 4),
        torch.zeros(1, 2, 3),
        torch.zeros(6, dtype=torch.bool),
        position_weights=torch.zeros(1, 2, 3),
    )
    loss.backward()
    assert loss.item() == 0
    assert logits.grad is not None


@pytest.mark.parametrize("layout", ["dflash", "dspark"])
@pytest.mark.parametrize("gamma", [None, 7.0])
def test_e2e_tv_position_weights_match_dense_loss_and_gradient(layout, gamma):
    torch.manual_seed(17)
    offset = int(layout == "dflash")
    base = torch.zeros(1, 3, 3 + offset)
    base[0, 0, offset : offset + 2] = 1  # accepted token, then first rejection
    base[0, 1, offset:] = 1  # random block
    active = base.reshape(-1).bool()
    logits = torch.randn(5, 7, requires_grad=True)
    hidden, head = torch.randn(5, 4), torch.randn(7, 4)
    objective = DraftOPDObjective(
        opd_config(first_reject_weight=2.0, chunk_size=2), layout=layout,
        loss_mode="full_vocab", per_position_loss_weight="fixed_exp_decay",
    )
    weights = objective.weights(
        base, torch.tensor([[1, -1, 0]]), torch.tensor([[True, False, True]]),
        gamma=gamma,
    )
    actual = objective(
        logits, hidden, head, base, active, position_weights=weights,
    )
    tv = ((hidden @ head.T).softmax(-1) - logits.softmax(-1)).abs().sum(-1) / 2
    random_weights = (
        torch.ones(3) if gamma is None else torch.exp(-torch.arange(3) / gamma)
    )
    expected = torch.stack([
        ((1 - (1 - tv[:2]).cumprod(0)) * torch.tensor([1.0, 2.0])).sum() / 2,
        ((1 - (1 - tv[2:]).cumprod(0)) * random_weights).sum() / 3,
    ]).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits, retain_graph=True)[0],
        torch.autograd.grad(expected, logits)[0],
    )


@pytest.mark.parametrize("layout", ["dflash", "dspark"])
def test_e2e_tv_single_first_rejection_scales_loss_and_gradient(layout):
    offset = int(layout == "dflash")
    base = torch.ones(1, 1, 1 + offset)
    base[..., :offset] = 0
    logits = torch.tensor([[2.0, -1.0]], requires_grad=True)
    hidden, head = torch.ones(1, 1), torch.tensor([[0.0], [1.0]])
    results = []
    for multiplier in (1.0, 2.0):
        objective = DraftOPDObjective(
            opd_config(first_reject_weight=multiplier), layout=layout,
            loss_mode="full_vocab", per_position_loss_weight="fixed_exp_decay",
        )
        weights = objective.weights(base, torch.tensor([[0]]), torch.tensor([[True]]))
        loss = objective(
            logits, hidden, head, base, base.reshape(-1).bool(),
            position_weights=weights,
        )
        results.append((loss, torch.autograd.grad(loss, logits)[0]))
    torch.testing.assert_close(results[1][0], 2 * results[0][0])
    torch.testing.assert_close(results[1][1], 2 * results[0][1])


@pytest.mark.parametrize(
    "planner,expected_random", [("random", 4), ("trace", 0), ("mixed", 1)]
)
def test_planner_has_fixed_budget_and_explicit_random_quota(planner, expected_random):
    objective = DraftOPDObjective(
        opd_config(anchor_planner=planner),
        layout="dspark",
        loss_mode="full_vocab",
        per_position_loss_weight="fixed_exp_decay",
    )
    coords = torch.full((1, 10, 3), -1)
    coords[0, 2] = torch.tensor([0, 1, 1])
    coords[0, 5] = torch.tensor([2, 3, 1])
    anchors, keep, accepted, visible, reject = objective.plan(
        torch.tensor([[1, 3, 6, 7]]), torch.ones(1, 4, dtype=torch.bool), coords
    )
    assert anchors.shape == (1, 4)
    assert ((accepted == -1) & keep).sum().item() == expected_random
    assert keep.sum().item() == expected_random + min(4 - expected_random, 2)
    if planner == "trace":
        assert set(anchors[keep].tolist()) == {2, 5}


def test_truncated_step_does_not_receive_false_first_reject_weight():
    objective = DraftOPDObjective(
        opd_config(),
        layout="dspark",
        loss_mode="full_vocab",
        per_position_loss_weight="fixed_exp_decay",
    )
    base = objective.mask(torch.ones(1, 2, 3), torch.tensor([[1, 2]]))
    weights = objective.weights(
        base, torch.tensor([[2, 1]]), torch.tensor([[True, True]])
    )
    assert weights.tolist() == [[[1, 0, 0], [1, 2, 0]]]


def test_tool_turn_and_partial_segments_keep_absolute_coordinates():
    tokens = list(range(12))
    first = trace()
    first["prefix_digest"] = token_digest(tokens[:9])
    second = {
        "layout": "dspark",
        "num_spec_tokens": 3,
        "prompt_length": 10,
        "response_length": 2,
        "steps": [
            {
                "anchor": 9,
                "commit": 2,
                "drafts": 3,
                "accepted": 1,
                "raw_generated": 2,
                "truncated": False,
            }
        ],
        "prefix_digest": token_digest(tokens),
    }
    context = TURN_TRACES.set([])
    try:
        for turn in (first, second):
            collect_turn_trace(SimpleNamespace(extra_fields={TRACE_KEY: turn}))
        output = SimpleNamespace(
            prompt_ids=tokens[:3], response_ids=tokens[3:], extra_fields={}
        )
        merge_turn_traces(output)
        plan = preprocess_trace(
            {TRACE_KEY: output.extra_fields[TRACE_KEY]},
            start=0,
            end=12,
            layout="dspark",
            capacity=3,
            device="cpu",
        )
        assert plan[9].tolist() == [1, 2, 1]
        output.response_ids[-1] = 99
        with pytest.raises(ValueError, match="tokens differ"):
            merge_turn_traces(output)
    finally:
        TURN_TRACES.reset(context)


def test_missing_trace_fails_instead_of_changing_anchor_policy():
    with pytest.raises(ValueError, match="requires a captured"):
        preprocess_trace({}, start=0, end=5, layout="dspark", capacity=3, device="cpu")


def test_left_padding_offset_is_removed_after_feature_and_window_crop():
    aligned = align_trace_to_prompt(trace(), prompt_width=7)
    plan = preprocess_trace(
        {TRACE_KEY: aligned, "_verl_feature_start": 5},
        start=2,
        end=8,
        layout="dspark",
        capacity=3,
        device="cpu",
    )
    assert plan[0].tolist() == [1, 2, 1]  # absolute anchor 3 + pad 4 - crop 7
    assert plan[2].tolist() == [3, 3, 0]


def test_tv_uses_configured_temperature():
    objective = DraftOPDObjective(
        opd_config(),
        layout="dspark",
        loss_mode="full_vocab",
        per_position_loss_weight="fixed_exp_decay",
        temperature=0.6,
    )
    logits = torch.tensor([[2.0, -1.0, 0.0]])
    hidden, weight = torch.ones(1, 1), torch.tensor([[0.0], [1.0], [2.0]])
    expected = (
        logits.div(0.6).softmax(-1) - (hidden @ weight.T).div(0.6).softmax(-1)
    ).abs().sum(-1) / 2
    torch.testing.assert_close(objective._tv(logits, hidden, weight), expected)


def test_chunked_prefill_and_failed_kv_load_produce_no_false_verify_step():
    request = SimpleNamespace(
        prompt_token_ids=[1, 2], _output_token_ids=[], is_finished=lambda: False
    )
    scheduler = SimpleNamespace(requests={"r": request})
    scheduled = SimpleNamespace(
        num_scheduled_tokens={"r": 1},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens={},
    )
    output = SimpleNamespace(req_id_to_index={"r": 0}, sampled_token_ids=[])
    snapshots = snapshot_verify_step(scheduler, scheduled, output)
    result = finish_verify_step(snapshots, layout="dspark", capacity=3)["r"]
    assert result["steps"] == []
    output.req_id_to_index.clear()
    assert snapshot_verify_step(scheduler, scheduled, output) == []


@pytest.mark.parametrize("layout", ["dflash", "dspark"])
@pytest.mark.parametrize("accepted,visible", [(1, 2), (3, 1)])
def test_vat_uses_observed_acceptance_only_on_the_visible_prefix(
    layout, accepted, visible
):
    from verl_speco.backends.verification_aware import VATObjective

    objective = VATObjective(
        2, layout=layout, gamma=7, config={"kd_weight": 0}, loss_mode="full_vocab"
    )
    offset = int(layout == "dflash")
    if objective.accept_head is not None:
        with torch.no_grad():
            objective.accept_head.weight.zero_()
            objective.accept_head.bias.fill_(2)
    mask = torch.zeros(1, 1, 3 + offset)
    mask[..., offset : offset + visible] = 1
    hidden = torch.ones(visible, 2)
    _, _, metrics = objective(
        torch.zeros(visible, 4, requires_grad=True),
        hidden,
        hidden,
        torch.zeros(4, 2),
        mask,
        mask.reshape(-1).bool(),
        torch.zeros(visible, dtype=torch.long),
        confidence_logits=torch.full((visible,), 2.0),
        observed_accepted=torch.tensor([[accepted]]),
    )
    expected_targets = (torch.arange(visible) < accepted).float()
    expected = F.binary_cross_entropy_with_logits(
        torch.full((visible,), 2.0), expected_targets
    )
    torch.testing.assert_close(metrics["vat/accept_loss"], expected)
    assert metrics["vat/sim_vs_obs_visible_accept_gap"].item() == (
        1 if visible == 2 else 0
    )


@pytest.mark.parametrize("layout", ["dflash", "dspark"])
def test_uniform_fp16_tv_is_finite_zero(layout):
    objective = DraftOPDObjective(opd_config(), layout=layout, loss_mode="full_vocab",
                                  per_position_loss_weight="fixed_exp_decay")
    logits = torch.full((1, 1024), -100., dtype=torch.float16, requires_grad=True)
    base = torch.ones(1, 1, 1 + int(layout == "dflash"))
    if layout == "dflash":
        base[..., 0] = 0
    loss = objective(logits, torch.zeros(1, 2, dtype=torch.float16),
                     torch.zeros(1024, 2, dtype=torch.float16), base,
                     base.flatten().bool(), position_weights=base)
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_mixed_random_quota_samples_all_valid_sorted_slots():
    objective = DraftOPDObjective(opd_config(anchor_planner="mixed"), layout="dspark",
                                 loss_mode="full_vocab", per_position_loss_weight="fixed_exp_decay")
    anchors = torch.arange(8).expand(1024, -1)
    keep = torch.ones_like(anchors, dtype=torch.bool)
    keep[:, 0] = False
    coords = torch.full((1024, 8, 3), -1)
    torch.manual_seed(42)
    result, valid, accepted, *_ = objective.plan(anchors, keep, coords)
    random = result[valid & (accepted < 0)]
    assert random.numel() == 2048
    counts = torch.bincount(random, minlength=8)
    assert counts[0] == 0
    assert (counts[1:] > 200).all() and (counts[1:] < 400).all()
    assert (result[:, 0] != result[:, 1]).all()
