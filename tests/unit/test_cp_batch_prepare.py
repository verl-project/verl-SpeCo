# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import pytest
import torch
from dataclasses import replace
from test_standalone_batch_prepare import _contract, _sample

from verl_speco.trainer.standalone_batch_prepare import (
    prepare_cp_batches,
    prepare_standalone_cpu_batch,
)


@pytest.mark.parametrize("algorithm", ["DSPARK", "DFLASH", "DFLASH2"])
def test_packed_shards_preserve_rows_and_labels(tmp_path, algorithm):
    contract = _contract(algorithm)
    tags = []
    for i, length in enumerate((11, 17)):
        tag, _ = _sample(tmp_path, contract, length=length, index=i)
        tag["epoch_context_limit"] = 32
        tags.append(tag)
    full = prepare_standalone_cpu_batch(
        tags, contract, packing=True, block_size=4, pin_memory=False
    )
    shards = prepare_cp_batches(
        tags,
        contract,
        size=3,
        method="ulysses",
        block_size=4,
        num_anchors=22,
        seed=42,
        streaming=True,
        windows=(None, 5),
    )
    assert shards[0]["_speco_token_counts"] == full["_speco_token_counts"]
    assert all(not any(s["_speco_token_counts"].values()) for s in shards[1:])
    assert all(s["_speco_failed_samples"] == 0 for s in shards[1:])
    actual = torch.cat([s["preselected_anchor_positions"] for s in shards], dim=1)
    active = torch.cat([s["preselected_anchor_keep_mask"] for s in shards], dim=1)
    # The documents occupy [0,11) and [12,29). Their first tokens are masked.
    shift = int(algorithm == "DSPARK")
    assert actual[active].tolist() == [*range(1, 8 - shift), *range(13, 26 - shift)]
    assert actual.shape == (1, 24)
    assert not active[:, 22:].any()
    rows = torch.cat([s["context_indices"] for s in shards], dim=1)[0]
    features = torch.cat([s["hidden_states"] for s in shards], dim=1)
    assert torch.equal(rows.sort().values, torch.arange(-1, 32))
    assert torch.equal(features[:, rows.argsort()[1:]], full["hidden_states"])
    assert not features[:, rows < 0].any()
    if algorithm == "DSPARK":
        teacher = torch.cat([s["aligned_target_hidden"] for s in shards], dim=1)
        indices = (actual[active][:, None] + torch.arange(4)).clamp_max(31)
        assert torch.equal(
            teacher[active], full["target_last_hidden_states"][0, indices]
        )
    else:
        assert all("aligned_target_hidden" not in s for s in shards)


def test_clipping_precedes_sampling_and_preserves_raw_targets(tmp_path):
    contract = _contract()
    tag, _ = _sample(tmp_path, contract, length=8)
    tag["epoch_context_limit"] = 8
    shards = prepare_cp_batches(
        [tag],
        contract,
        size=2,
        method="ulysses",
        block_size=2,
        num_anchors=1,
        seed=1,
        clip_value=5,
    )
    for shard in shards:
        assert shard["hidden_states"].abs().max() <= 5
        assert not shard["loss_mask"].any()
        assert not shard["preselected_anchor_keep_mask"].any()
        assert shard["last_hidden_state_norm"] == "raw_target_residual"


def test_dflash2_lk_target_hidden_is_aligned_for_each_shard(tmp_path):
    contract = replace(_contract("DFLASH2"), hidden_states_layout="dflash_aux_plus_last")
    tag, _ = _sample(tmp_path, contract, length=12)
    full = prepare_standalone_cpu_batch([tag], contract, packing=True, block_size=2, pin_memory=False)
    shards = prepare_cp_batches(
        [tag], contract, size=2, method="ulysses", block_size=2, num_anchors=4, seed=42
    )
    for shard in shards:
        anchors = shard["preselected_anchor_positions"]
        keep = shard["preselected_anchor_keep_mask"]
        labels = (anchors.unsqueeze(-1) + torch.arange(2) - 1).clamp(0, 11)
        expected = full["target_last_hidden_states"][0, labels[0]]
        torch.testing.assert_close(shard["aligned_target_hidden"][0][keep[0]], expected[keep[0]])
