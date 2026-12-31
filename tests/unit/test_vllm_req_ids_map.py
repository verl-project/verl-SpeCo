# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License")
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from verl_speco.integration.verify_trace import (
    output_req_id_map,
    snapshot_verify_step,
)


def test_output_req_id_map_prefers_mapping_and_falls_back_to_req_ids():
    both = SimpleNamespace(req_ids=["b", "a"], req_id_to_index={"a": 0, "b": 1})
    assert output_req_id_map(both) == {"a": 0, "b": 1}
    assert output_req_id_map(SimpleNamespace(req_ids=["b", "a"])) == {"b": 0, "a": 1}
    assert output_req_id_map(SimpleNamespace()) is None


def test_snapshot_verify_step_uses_req_ids_when_mapping_is_absent():
    request = SimpleNamespace(
        prompt_token_ids=[1, 2],
        _output_token_ids=[3],
        is_finished=lambda: False,
    )
    scheduler = SimpleNamespace(requests={"r": request})
    scheduled = SimpleNamespace(
        num_scheduled_tokens={"r": 1},
        scheduled_spec_decode_tokens={"r": [9]},
        num_invalid_spec_tokens=None,
    )
    output = SimpleNamespace(req_ids=["r"], sampled_token_ids=[[4, 5]])
    snapshots = snapshot_verify_step(scheduler, scheduled, output)
    assert len(snapshots) == 1
    assert snapshots[0][0] == "r"
    assert snapshots[0][3] == 1
    assert snapshots[0][4] == 2
