# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from test_standalone_batch_prepare import _contract, _sample

from verl_speco.trainer.standalone_batch_prepare import prepare_standalone_cpu_batch


def test_partial_failures_accumulate_across_batches_and_success_resets(tmp_path, monkeypatch):
    from verl_speco.producer.hidden_states_store import FileHiddenStatesStore
    from verl_speco.trainer.reference_batch_prefetch import _update_epoch_read_failures
    from verl_speco.trainer.standalone_data import ReadyEntry

    contract = _contract()
    good, _ = _sample(tmp_path, contract, length=6, index=0)
    bad, _ = _sample(tmp_path, contract, length=6, index=1)
    for tag in (good, bad):
        tag["epoch_context_limit"] = 6
        tag["epoch_feature_recovery"] = {"retries": 0, "max_consecutive_failures": 3}
    store = FileHiddenStatesStore()
    load = store.load
    def fail_bad(reference, **kwargs):
        if reference == bad["hidden_states_path"]:
            raise TimeoutError("temporary read failure")
        return load(reference, **kwargs)
    monkeypatch.setattr(store, "load", fail_bad)

    def prepare(tags):
        return prepare_standalone_cpu_batch(
            tags, contract, pin_memory=False, hidden_states_store=store,
            defer_epoch_breaker=True,
        )

    entries = [ReadyEntry(str(i), tag) for i, tag in enumerate((good, bad))]
    partial = prepare([good, bad])
    assert partial["_speco_failed_samples"] == partial["_speco_read_failures"] == 1
    good_batch = prepare([good])
    for key in ("input_ids", "hidden_states", "loss_mask", "position_ids"):
        torch.testing.assert_close(partial[key], good_batch[key])
    empty = prepare_standalone_cpu_batch(
        [bad], contract, pin_memory=False, hidden_states_store=store,
        defer_epoch_breaker=True, target_hidden_size=2,
    )
    assert empty["_speco_token_counts"]["samples"] == 0
    assert not empty["loss_mask"].any()
    count = _update_epoch_read_failures(0, partial, entries)
    count = _update_epoch_read_failures(count, prepare([good, bad]), entries)
    with pytest.raises(RuntimeError, match="consecutive failure limit"):
        _update_epoch_read_failures(count, prepare([good, bad]), entries)
    count = _update_epoch_read_failures(count, prepare([good]), entries)
    assert count == 0
    assert _update_epoch_read_failures(count, prepare([good, bad]), entries) == 1
    for _ in range(2):
        prepare_standalone_cpu_batch(
            [good, bad], contract, pin_memory=False, hidden_states_store=store
        )
    assert store._epoch_read_failures == 2
    prepare_standalone_cpu_batch(
        [good], contract, pin_memory=False, hidden_states_store=store
    )
    assert store._epoch_read_failures == 0
    for _ in range(2):
        prepare_standalone_cpu_batch(
            [good, bad], contract, pin_memory=False, hidden_states_store=store
        )
    with pytest.raises(RuntimeError, match="consecutive failure limit"):
        prepare_standalone_cpu_batch(
            [good, bad], contract, pin_memory=False, hidden_states_store=store
        )


@pytest.mark.parametrize("damage", ["missing", "tokens", "nan", "shape"])
@pytest.mark.parametrize("streaming", [False, True])
def test_consumer_rejects_invalid_capture_without_skipping(
    tmp_path, monkeypatch, streaming, damage
):
    from transformers import AutoConfig

    monkeypatch.setattr(
        AutoConfig, "from_pretrained", lambda *a, **kw: pytest.fail("worker loaded model config")
    )
    contract = _contract()
    good, _ = _sample(tmp_path, contract, length=6, index=0)
    bad, _ = _sample(tmp_path, contract, length=6, index=1)
    payload = {
        key: value.clone()
        for key, value in load_file(bad["hidden_states_path"]).items()
    }
    if damage == "tokens":
        payload["token_ids"] += 1
    elif damage == "nan":
        payload["hidden_states"][0, 0, 0] = float("nan")
    elif damage == "shape":
        payload["hidden_states"] = payload["hidden_states"].flatten()
    save_file(payload, bad["hidden_states_path"])
    if damage == "missing":
        __import__("pathlib").Path(bad["hidden_states_path"]).unlink()
    for tag in (good, bad):
        tag["epoch_context_limit"] = 6
        tag["epoch_feature_recovery"] = {"retries": 2, "max_consecutive_failures": 20}
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        prepare_standalone_cpu_batch([good, bad], contract, pin_memory=False, streaming=streaming)


def test_consumer_rejects_missing_first_header_before_packing(tmp_path):
    contract = _contract()
    bad, _ = _sample(tmp_path, contract, length=6, index=0)
    good, _ = _sample(tmp_path, contract, length=6, index=1)
    __import__("pathlib").Path(bad["hidden_states_path"]).unlink()
    for tag in (bad, good):
        tag["epoch_context_limit"] = 6
    with pytest.raises(FileNotFoundError):
        prepare_standalone_cpu_batch(
            [bad, good], contract, pin_memory=False, streaming=True, max_output_bytes=100000
        )


def test_remote_read_retry_gets_a_fresh_deadline(tmp_path, monkeypatch):
    import torch
    from transformers import AutoConfig

    from verl_speco.trainer import standalone_batch_prepare as prepare

    monkeypatch.setattr(
        AutoConfig, "from_pretrained", lambda *a, **kw: SimpleNamespace(hidden_size=2)
    )
    contract = _contract()
    tag, hidden = _sample(tmp_path, contract, length=6)
    tag.update(
        backend="mooncake",
        hidden_states_path=None,
        handle="capture",
        transfer_params={"handle": "capture"},
        epoch_context_limit=6,
    )
    clock = [0.0]
    monkeypatch.setattr(prepare.time, "monotonic", lambda: clock[0])
    calls = []

    class Store:
        backend = "mooncake"

        def load(self, reference, *, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                clock[0] = 10.0
                raise TimeoutError("first read timed out")
            return {"token_ids": torch.arange(6), "hidden_states": hidden}, 0

    batch = prepare_standalone_cpu_batch(
        [tag],
        contract,
        pin_memory=False,
        streaming=True,
        read_timeout=1.0,
        hidden_states_store=Store(),
    )
    assert len(calls) == 2
    assert all(value > 0 for value in calls)
    assert batch["_speco_token_counts"]["samples"] == 1
    assert not batch["_speco_failed_samples"]


@pytest.mark.parametrize("error", [ValueError("bad shape"), RuntimeError("bad dtype"), FileNotFoundError("missing")])
def test_nontransient_read_error_is_not_retried(error):
    from verl_speco.trainer.standalone_batch_prepare import _recover_epoch_read

    calls = []
    def read():
        calls.append(1)
        raise error
    with pytest.raises(type(error)) as caught:
        _recover_epoch_read({"epoch_context_limit": 4}, read)
    assert caught.value is error
    assert len(calls) == 1
