# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from test_prepare_data_tool import CharacterTokenizer

from verl_speco.data.prepared_dataset import PreparedDataset
from verl_speco.trainer import epoch_preparation


def test_online_auto_prepare_reuses_cache_without_retokenizing(tmp_path, monkeypatch):
    from transformers import AutoTokenizer

    tokenizer = CharacterTokenizer()
    monkeypatch.setattr(
        AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
    )
    source = tmp_path / "responses.jsonl"
    source.write_text(json.dumps({"prompt": "abc", "response": "def"}) + "\n")
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": "tokenizer"},
                "rollout": {
                    "drafter": {
                        "training": {
                            "feature_store": {"path": str(source)},
                            "prepare_num_workers": 1,
                        }
                    }
                },
            }
        }
    )
    path = epoch_preparation.ensure_prepared(config, rank=0)
    assert Path(path) == tmp_path / "responses_prepared"
    assert {p.name for p in Path(path).iterdir()} == {
        "metadata.json",
        "samples.jsonl",
        "index.jsonl",
    }
    assert PreparedDataset(path).lengths == (6,)
    monkeypatch.setattr(
        epoch_preparation,
        "prepare_data",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("retokenized")),
    )
    assert epoch_preparation.ensure_prepared(config, rank=0) == path
    assert epoch_preparation.ensure_prepared(config, rank=1) == path
    config.actor_rollout_ref.rollout.drafter.training.prepare_token_config = {
        "max_sequence_length": 1,
        "min_supervised_tokens": 999,
    }
    with pytest.raises(ValueError, match="different data or settings"):
        epoch_preparation.ensure_prepared(config, rank=0)
    config.actor_rollout_ref.rollout.drafter.training.prepare_token_config = {}
    source.write_text(json.dumps({"prompt": "changed", "response": "def"}) + "\n")
    with pytest.raises(ValueError, match="different data or settings"):
        epoch_preparation.ensure_prepared(config, rank=0)
    config.actor_rollout_ref.rollout.drafter.training.prepared_metadata = path
    source.unlink()
    assert epoch_preparation.ensure_prepared(config, rank=0) == path
