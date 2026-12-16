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
import pytest

from verl_speco.models.dflash.draft_attention.cache import cache_bytes


GQA = dict(
    num_hidden_layers=5, num_attention_heads=32, num_key_value_heads=8, head_dim=128
)


@pytest.mark.parametrize("tp,per_layer", [(1, 2048), (4, 512), (8, 256), (16, 256)])
def test_kv_payload(tp, per_layer):
    assert cache_bytes(GQA, 32768, 2, tp) == per_layer * 32768 * 2 * 5
    mla = dict(GQA, draft_attn="mla", kv_lora_rank=512, qk_rope_head_dim=64)
    assert cache_bytes(mla, 32768, 2, tp) == 576 * 32768 * 2 * 5


def test_windows_and_replication():
    cfg = dict(GQA, num_key_value_heads=1, sliding_window=2048, use_sliding_window=True)
    assert cache_bytes(cfg, 32768, tp_size=8) == 5 * 1024**2
    cfg["layer_types"] = ["full_attention"] + ["sliding_attention"] * 4
    assert cache_bytes(cfg, 32768, tp_size=8) == 20 * 1024**2
    assert cache_bytes(cfg, 10, 1, 8) == 10 * 256 * 5


@pytest.mark.parametrize("tp", [0, 3, 64])
def test_bad_tp(tp):
    with pytest.raises(ValueError):
        cache_bytes(GQA, 32, tp_size=tp)


def test_cli(tmp_path, monkeypatch, capsys):
    import json
    import sys
    from verl_speco.tools.estimate_draft_kv import main

    (tmp_path / "config.json").write_text(json.dumps(GQA), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["estimate", str(tmp_path), "--context-len", "32768", "--tp", "1", "8"],
    )
    main()
    output = capsys.readouterr().out
    assert "640.000 MiB" in output and "80.000 MiB" in output
