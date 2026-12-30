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

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from verl_speco.trainer.feature_store import DraftFeatureSample, DraftReplaySample  # noqa: E402
from verl_speco.trainer.target_feature_replay import (  # noqa: E402
    BoundedReplayCache,
    FeatureContract,
    HiddenStateAlignmentError,
    TargetFeatureReplayer,
    _VllmEndpointState,
    _normalize_vllm_endpoints,
    feature_from_vllm_payload,
    load_vllm_final_norm,
)


def _feature_sample() -> DraftFeatureSample:
    return DraftFeatureSample(
        input_ids=torch.arange(8),
        loss_mask=torch.ones(8),
        hidden_states=torch.zeros(8, 16),
        position_ids=torch.arange(1, 9),
    )




def test_normalize_vllm_endpoints_prefers_pool_and_deduplicates():
    assert _normalize_vllm_endpoints(
        {
            "vllm_endpoint": "http://legacy:8000/v1",
            "vllm_endpoints": [
                "http://host1:8000/v1/",
                "http://host2:8000/v1",
                "http://host1:8000/v1",
            ],
        }
    ) == ["http://host1:8000/v1", "http://host2:8000/v1"]


def test_vllm_request_fails_over_to_another_endpoint(monkeypatch):
    class _Completions:
        def __init__(self, error=None):
            self.error = error
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.error is not None:
                raise self.error
            return SimpleNamespace(choices=[])

    failed = _Completions(RuntimeError("endpoint down"))
    healthy = _Completions()
    replayer = TargetFeatureReplayer.__new__(TargetFeatureReplayer)
    replayer.rank = 0
    replayer.vllm_timeout = 1
    replayer.vllm_max_retries = 1
    replayer.vllm_endpoint_cooldown = 5
    replayer.vllm_requests = 0
    replayer.vllm_request_seconds = 0.0
    replayer._metrics_lock = threading.Lock()
    replayer._endpoint_lock = threading.Lock()
    replayer._vllm_clients_initialized = True
    replayer._vllm_endpoint_states = [
        _VllmEndpointState(
            index=0,
            url="http://host1:8000/v1",
            client=SimpleNamespace(completions=failed),
            model="target",
        ),
        _VllmEndpointState(
            index=1,
            url="http://host2:8000/v1",
            client=SimpleNamespace(completions=healthy),
            model="target",
        ),
    ]
    monkeypatch.setattr(
        "verl_speco.trainer.target_feature_replay.time.sleep", lambda _: None
    )

    response = replayer._request_vllm_response([1, 2, 3])

    assert response.choices == []
    assert failed.calls == 1
    assert healthy.calls == 1
    assert replayer._vllm_endpoint_states[0].failures == 1
    assert replayer._vllm_endpoint_states[1].requests == 1


def test_bounded_replay_cache_roundtrip(tmp_path):
    cache = BoundedReplayCache(
        tmp_path,
        max_size_gb=0.01,
        rank=1,
        world_size=2,
    )

    assert cache.put("sample", _feature_sample()) is True
    loaded = cache.get("sample")

    assert loaded is not None
    assert torch.equal(loaded.input_ids, torch.arange(8))
    assert cache.metrics()["replay/cache_size_gb"] > 0
    assert (tmp_path / "rank00001" / "sample.pt").exists()


def test_bounded_replay_cache_disables_zero_budget(tmp_path):
    cache = BoundedReplayCache(
        tmp_path,
        max_size_gb=0,
        rank=0,
        world_size=1,
    )

    assert cache.put("sample", _feature_sample()) is False
    assert cache.get("sample") is None


def test_token_replay_algorithm_mismatch_is_warning_not_error(caplog):
    replayer = TargetFeatureReplayer.__new__(TargetFeatureReplayer)
    replayer.rank = 0
    replayer.algorithm = "DFLASH"
    replayer.target_layer_ids = [1, 3]
    replayer.hidden_layout = "dflash_aux"
    replayer.strict_target_model_path = False
    replayer._warned_replay_algorithm_mismatch = False
    replayer._warned_replay_layer_mismatch = False
    replayer._warned_replay_layout_mismatch = False
    sample = DraftReplaySample(
        algorithm="DSPARK",
        input_ids=torch.arange(8),
        loss_mask=torch.ones(8),
        attention_mask=torch.ones(8, dtype=torch.bool),
        position_ids=torch.arange(8),
        feature_positions=torch.arange(2, 6),
        draft_position_ids=torch.arange(3, 7),
        metadata={
            "target_layer_ids": [2, 4],
            "hidden_states_layout": "dflash_aux_plus_last",
        },
    )

    replayer._validate_target_path(sample)

    assert "token replay algorithm differs" in caplog.text
    assert "token replay target layers differ" in caplog.text
    assert "token replay hidden layout differs" in caplog.text


def test_vllm_payload_maps_suffix_hidden_rows_to_absolute_positions():
    replayer = TargetFeatureReplayer.__new__(TargetFeatureReplayer)
    replayer.rank = 0
    replayer.target_layer_ids = [1, 3]
    replayer.hidden_layout = "dflash_aux_plus_last"
    replayer.dtype = torch.float32
    replayer.model_path = "/target"
    replayer.target_revision = None
    replayer.target_config_fingerprint = "unit"
    replayer.use_logits = False
    replayer.vllm_final_norm = torch.nn.RMSNorm(4, eps=1e-6)

    sample = DraftReplaySample(
        algorithm="DSPARK",
        input_ids=torch.arange(10, dtype=torch.long),
        loss_mask=torch.ones(10, dtype=torch.float32),
        attention_mask=torch.ones(10, dtype=torch.bool),
        position_ids=torch.arange(10, dtype=torch.long),
        feature_positions=torch.arange(4, 10, dtype=torch.long),
        draft_position_ids=torch.arange(5, 11, dtype=torch.long),
        metadata={"global_step": 1},
    )
    hidden = torch.arange(5 * 3 * 4, dtype=torch.float32).reshape(5, 3, 4)
    payload = {
        "token_ids": torch.arange(10, dtype=torch.long),
        "hidden_states": hidden,
    }

    feature = replayer._feature_from_vllm_payload(
        sample,
        payload,
        prompt_ids=list(range(10)),
        source="token_replay_vllm_file",
    )

    assert torch.equal(feature.input_ids, torch.arange(5, 10))
    assert torch.equal(feature.position_ids, torch.arange(6, 11))
    assert feature.hidden_states.shape == (5, 12)
    assert feature.metadata["feature_start"] == 5
    assert feature.metadata["feature_end"] == 10
    assert feature.metadata["vllm_hidden_position_offset"] == 5
    torch.testing.assert_close(feature.hidden_states[:, :8], hidden[:, :2].flatten(1))
    torch.testing.assert_close(
        feature.hidden_states[:, 8:], replayer.vllm_final_norm(hidden[:, 2])
    )


def test_vllm_final_norm_unwraps_nested_text_config(tmp_path):
    """Qwen3.6-style targets expose the text backbone only through ``text_config``."""
    transformers = pytest.importorskip("transformers")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if "qwen3_moe" not in CONFIG_MAPPING:
        pytest.skip("Installed Transformers does not include qwen3_moe")
    text_config = transformers.AutoConfig.for_model(
        "qwen3_moe",
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        rms_norm_eps=1e-5,
        head_dim=4,
        moe_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = transformers.AutoModelForCausalLM.from_config(text_config).eval()
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 2.0, 8))
    model.save_pretrained(tmp_path)

    # Mimic a wrapper config: it carries the text backbone but none of its own
    # architecture attributes, so building the top-level config must fail.
    wrapper = SimpleNamespace(text_config=text_config)
    norm = load_vllm_final_norm(
        str(tmp_path), dtype=torch.float32, target_config=wrapper
    )

    torch.testing.assert_close(norm.weight, torch.linspace(0.5, 2.0, 8))
    assert norm._speco_target_num_hidden_layers == 2


@pytest.mark.parametrize("model_type", ["llama", "qwen2", "qwen3", "qwen3_moe"])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_vllm_final_norm_matches_target_forward(
    tmp_path, monkeypatch, model_type, sharded, dtype
):
    transformers = pytest.importorskip("transformers")
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from verl_speco import checkpoint_tensor

    if model_type not in CONFIG_MAPPING:
        pytest.skip(f"Installed Transformers does not include {model_type}")
    config = transformers.AutoConfig.for_model(
        model_type,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
        rms_norm_eps=1e-5,
        head_dim=4,
        moe_intermediate_size=8,
        num_experts=2,
        num_experts_per_tok=1,
    )
    model = transformers.AutoModelForCausalLM.from_config(config).to(dtype).eval()
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 2.0, 8))
    model.save_pretrained(tmp_path, max_shard_size="1KB" if sharded else "1GB")
    loaded_keys = []
    original_load = checkpoint_tensor._load_checkpoint_tensor

    def load_one(path, key):
        loaded_keys.append(key)
        return original_load(path, key)

    monkeypatch.setattr(checkpoint_tensor, "_load_checkpoint_tensor", load_one)
    norm = load_vllm_final_norm(str(tmp_path), dtype=dtype)
    assert loaded_keys == ["model.norm.weight"]
    assert all(
        p.device.type == "cpu" and not p.requires_grad for p in norm.parameters()
    )

    captured = {}
    handle = model.model.norm.register_forward_pre_hook(
        lambda module, args: captured.update(final_input=args[0].detach().clone())
    )
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        output = model(ids, output_hidden_states=True)
    handle.remove()
    # A connector-style payload: auxiliary layer output + final PRE-norm output.
    raw = torch.stack([output.hidden_states[1][0], captured["final_input"][0]], dim=1)
    original_raw = raw.clone()
    request = DraftReplaySample(
        input_ids=ids[0],
        loss_mask=torch.ones(4),
        attention_mask=torch.ones(4),
        position_ids=torch.arange(4),
        feature_positions=torch.arange(4),
        draft_position_ids=torch.arange(1, 5),
    )
    for algorithm, layout in [
        ("DSPARK", "dflash_aux_plus_last"),
        ("EAGLE3", "eagle3_aux_plus_last"),
    ]:
        contract = FeatureContract(
            algorithm=algorithm,
            target_layer_ids=[0],
            vllm_aux_hidden_state_layer_ids=[1],
            hidden_states_layout=layout,
            dtype=dtype,
            target_model_id=str(tmp_path),
            target_model_revision=None,
            tokenizer_fingerprint="test",
        )
        payload = {"token_ids": ids[0], "hidden_states": raw}
        feature = feature_from_vllm_payload(payload, request, contract, final_norm=norm)
        torch.testing.assert_close(
            feature.hidden_states[:, :8], raw[:, 0], rtol=0, atol=0
        )
        torch.testing.assert_close(
            feature.hidden_states[:, 8:], output.hidden_states[-1][0]
        )
        torch.testing.assert_close(raw, original_raw, rtol=0, atol=0)
        assert not feature.hidden_states.requires_grad
        # Re-reading the same raw payload must not apply norm to an already-mutated tensor.
        again = feature_from_vllm_payload(payload, request, contract, final_norm=norm)
        torch.testing.assert_close(
            again.hidden_states, feature.hidden_states, rtol=0, atol=0
        )
        with pytest.raises(ValueError, match="require the target final norm"):
            feature_from_vllm_payload(payload, request, contract)
        aux_only = feature_from_vllm_payload(
            payload,
            request,
            replace(contract, hidden_states_layout="dflash_aux", algorithm="DFLASH"),
        )
        torch.testing.assert_close(aux_only.hidden_states, raw[:, 0], rtol=0, atol=0)


def test_plus_last_reuses_final_layer_when_it_is_already_an_aux_layer():
    rows = 4
    hidden_size = 3
    token_ids = torch.arange(rows)
    raw = torch.arange(rows * 2 * hidden_size, dtype=torch.float32).reshape(
        rows, 2, hidden_size
    )
    request = DraftReplaySample(
        input_ids=token_ids,
        loss_mask=torch.ones(rows),
        attention_mask=torch.ones(rows),
        position_ids=torch.arange(rows),
        feature_positions=torch.arange(rows),
        draft_position_ids=torch.arange(1, rows + 1),
    )
    contract = FeatureContract(
        algorithm="DSPARK",
        target_layer_ids=[0, 1],
        vllm_aux_hidden_state_layer_ids=[1, 2],
        hidden_states_layout="dflash_aux_plus_last",
        dtype=torch.float32,
        target_model_id="target",
        target_model_revision=None,
        tokenizer_fingerprint="test",
        target_num_hidden_layers=2,
    )

    feature = feature_from_vllm_payload(
        {"token_ids": token_ids, "hidden_states": raw},
        request,
        contract,
        final_norm=torch.nn.Identity(),
    )

    assert feature.hidden_states.shape == (rows, hidden_size * 3)
    torch.testing.assert_close(feature.hidden_states[:, : hidden_size * 2], raw.flatten(1))
    torch.testing.assert_close(feature.hidden_states[:, hidden_size * 2 :], raw[:, 1])
    assert feature.metadata["final_hidden_source_index"] == 1
    assert feature.metadata["final_hidden_reused_from_aux"] is True


def test_final_norm_loader_requires_checkpoint_weight(tmp_path):
    transformers = pytest.importorskip("transformers")
    from safetensors import SafetensorError
    from safetensors.torch import save_file

    config = transformers.LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
    )
    config.save_pretrained(tmp_path)
    save_file({"unrelated.weight": torch.ones(8)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(SafetensorError, match="model.norm.weight"):
        load_vllm_final_norm(str(tmp_path), dtype=torch.float32)


def _eagle3_file_replay_config(tmp_path, monkeypatch, layers, *, paired=False, depth=12):
    from omegaconf import OmegaConf
    from transformers import LlamaConfig

    LlamaConfig(num_hidden_layers=depth, hidden_size=8, num_attention_heads=2).save_pretrained(tmp_path)
    norm = torch.nn.RMSNorm(8)
    monkeypatch.setattr(
        "verl_speco.trainer.target_feature_replay.load_vllm_final_norm", lambda *a, **kw: norm
    )
    training = {
        "target_feature_replay": {"backend": "vllm_file", "dtype": "float32"},
        "old_logprob_hidden_capture_impl": "forward_hook",
        "collect_hidden_states_from_old_logprob": paired,
        "eagle3_target_layer_ids": layers,
    }
    drafter = {"speculative_algorithm": "EAGLE3", "training": training}
    actor = {"model": {"path": str(tmp_path)}, "rollout": {"drafter": drafter}}
    return OmegaConf.create({"actor_rollout_ref": actor}), norm


@pytest.mark.parametrize(
    "layers, paired, depth, error",
    [
        ([0, 12], True, 12, "final norm"),
        ([0, 13], False, 12, "target_layer_ids"),
        ([12, 4], False, 12, "strictly increasing"),
        ([-1, 4], False, 12, "strictly increasing"),
        ([4, 0], False, 12, "strictly increasing"),
        ([4, 4], False, 12, "strictly increasing"),
        ([12, -1], False, 12, "strictly increasing"),
        (None, False, 6, "strictly increasing"),  # Default outputs [2, 3, 3].
    ],
)
def test_eagle3_file_replay_rejects_invalid_outputs(tmp_path, monkeypatch, layers, paired, depth, error):
    config, _ = _eagle3_file_replay_config(tmp_path, monkeypatch, layers, paired=paired, depth=depth)
    with pytest.raises(ValueError, match=error):
        TargetFeatureReplayer(config, rank=0, world_size=1, device=torch.device("cpu"))


@pytest.mark.parametrize(
    "layers, resolved",
    [([0, 4], [0, 4]), ([0, 12], [0, 12]), ([0, 4, 12], [0, 4, 12]), ([4, -1], [4, 12])],
)
def test_eagle3_file_replay_uses_output_indices(tmp_path, monkeypatch, layers, resolved):
    config, norm = _eagle3_file_replay_config(tmp_path, monkeypatch, layers)
    replay = TargetFeatureReplayer(config, rank=0, world_size=1, device=torch.device("cpu"))
    assert replay.target_layer_ids == resolved
    ids = torch.arange(4)
    sample = DraftReplaySample(
        input_ids=ids, loss_mask=torch.ones(4), attention_mask=torch.ones(4),
        position_ids=ids, feature_positions=ids, draft_position_ids=ids + 1,
    )
    # Output 0 is the embedding. Reuse the raw final residual only when selected.
    raw = torch.arange(4 * 4 * 8, dtype=torch.float32).reshape(4, 4, 8)

    def convert(blocks):
        return replay._feature_from_vllm_payload(
            sample, {"token_ids": ids, "hidden_states": blocks}, prompt_ids=ids.tolist(), source="test"
        )

    # A stale server can return [0, 4, 7, 12]. Never take slot 7 for the teacher.
    with pytest.raises(HiddenStateAlignmentError, match="EAGLE3"):
        convert(raw)
    # Simulate vLLM returning each output once in model order, including the teacher.
    slots = [i for i, layer in enumerate([0, 4, 7, 12]) if layer in resolved or layer == 12]
    expected = raw[:, slots]
    with pytest.raises(HiddenStateAlignmentError, match="EAGLE3"):
        convert(expected[:, :-1])
    feature = convert(expected)
    torch.testing.assert_close(feature.hidden_states[:, :-8], expected[:, :len(layers)].flatten(1))
    torch.testing.assert_close(feature.hidden_states[:, -8:], norm(raw[:, -1]))


def test_vllm_replay_initializes_norm_and_invalidates_old_cache(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    import transformers

    transformers.LlamaConfig(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
    ).save_pretrained(tmp_path)
    calls = []
    norm = torch.nn.RMSNorm(8)

    def loader(*args, **kwargs):
        calls.append(args)
        return norm

    monkeypatch.setattr(
        "verl_speco.trainer.target_feature_replay.load_vllm_final_norm", loader
    )
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": str(tmp_path)},
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DSPARK",
                        "target_layer_ids": [0],
                        "training": {
                            "use_logits": False,
                            "dspark_l1_loss_alpha": 0.9,
                            "target_feature_replay": {
                                "backend": "vllm_file",
                                "dtype": "float32",
                            },
                        },
                    }
                },
            }
        }
    )
    replayer = TargetFeatureReplayer(
        config, rank=0, world_size=1, device=torch.device("cpu")
    )
    assert calls == [(str(tmp_path),)]
    assert not hasattr(replayer, "model")  # Generation never loads a full target model.
    assert replayer.vllm_final_norm is norm
    sample = DraftReplaySample(
        input_ids=torch.arange(4),
        loss_mask=torch.ones(4),
        attention_mask=torch.ones(4),
        position_ids=torch.arange(4),
        feature_positions=torch.arange(4),
        draft_position_ids=torch.arange(1, 5),
    )
    new_key = replayer._cache_key(sample)
    replayer.backend = "torch"
    assert new_key != replayer._cache_key(sample)
    config.actor_rollout_ref.rollout.drafter.training.target_feature_replay.backend = (
        "torch"
    )
    calls.clear()
    with pytest.raises(ValueError, match="only vllm_file"):
        TargetFeatureReplayer(config, rank=0, world_size=1, device=torch.device("cpu"))
    assert calls == []


def test_vllm_file_replay_routes_handles_through_the_store() -> None:
    class _Store:
        def __init__(self) -> None:
            self.loaded: list[str] = []

        def load(self, reference: str):
            self.loaded.append(reference)
            return {"hidden_states": torch.zeros(2, 4)}, 0

    replayer = TargetFeatureReplayer.__new__(TargetFeatureReplayer)
    store = _Store()
    replayer.vllm_hidden_states_store = store
    response = SimpleNamespace(
        choices=[SimpleNamespace(prompt_token_ids=[1, 2])],
        kv_transfer_params={"handle": "hs-key"},
    )

    path, handle = replayer._extract_transfer_reference(response, [1, 2])

    assert path == ""
    assert handle == "hs-key"
    # The Mooncake store consumes the full transfer manifest, not the bare
    # handle, when loading.
    payload = replayer._load_vllm_hidden_states(response.kv_transfer_params)
    assert "hidden_states" in payload
    assert store.loaded == [response.kv_transfer_params]


@pytest.mark.parametrize(
    ("algorithm", "layout", "position_shift"),
    [("DSPINE", "dflash_aux_plus_last", 0), ("DFLASH2", "dflash_aux", 1)],
)
def test_block_offline_features_roundtrip(tmp_path, algorithm, layout, position_shift):
    from verl_speco.standalone_layer_ids import normalize_standalone_layer_ids
    from verl_speco.trainer.feature_store import VllmSafetensorsFeatureStore

    rows, width = 8, 4
    taps = [0, 2, 4, 6, 8]
    _, outputs = normalize_standalone_layer_ids(algorithm, taps, None)
    assert outputs == (1, 3, 5, 7, 9)
    ids = torch.arange(rows)
    mask = (ids >= 2).float()
    request = DraftReplaySample(
        algorithm=algorithm,
        input_ids=ids,
        loss_mask=mask,
        attention_mask=torch.ones_like(ids),
        position_ids=ids,
        feature_positions=ids,
        draft_position_ids=ids + 1,
        metadata={"target_model_cache_sha256": "untrusted"}
        if algorithm == "DSPINE"
        else {},
    )
    contract = FeatureContract(
        algorithm=algorithm,
        target_layer_ids=taps,
        hidden_states_layout=layout,
        dtype=torch.float32,
        target_model_id="tiny",
        target_model_revision=None,
        tokenizer_fingerprint="tiny",
        target_num_hidden_layers=10,
        vllm_aux_hidden_state_layer_ids=list(outputs),
        require_full_alignment=True,
    )
    layers = len(taps) + int(layout.endswith("_plus_last"))
    hidden = (1 + torch.arange(rows * layers * width, dtype=torch.float32)).reshape(
        rows, layers, width
    )
    norm = torch.nn.RMSNorm(width, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.4, 0.7, 1.3, 1.8]))
    if algorithm == "DSPINE":
        for tokens, states, error in (
            (ids.float() + 0.25, hidden, "integer"),
            (ids, hidden.long(), "floating"),
        ):
            with pytest.raises(HiddenStateAlignmentError, match=error):
                feature_from_vllm_payload(
                    {"token_ids": tokens, "hidden_states": states},
                    request,
                    contract,
                    final_norm=norm,
                )
        wrong_layers = torch.cat([hidden, hidden[:, -1:]], dim=1)
        with pytest.raises(HiddenStateAlignmentError, match="expected 6"):
            feature_from_vllm_payload(
                {"token_ids": ids, "hidden_states": wrong_layers}, request, contract, final_norm=norm
            )
    if algorithm == "DSPINE":
        legacy = feature_from_vllm_payload(
            {"token_ids": ids, "hidden_states": hidden},
            request,
            contract,
            final_norm=norm,
        )
        assert "target_model_cache_sha256" not in legacy.metadata
        contract = replace(contract, target_model_cache_sha256="a" * 64)
    sample = feature_from_vllm_payload(
        {"token_ids": ids, "hidden_states": hidden}, request, contract, final_norm=norm
    )
    store = VllmSafetensorsFeatureStore(tmp_path)
    (key,) = store.write_many([sample])
    store.close()
    store = VllmSafetensorsFeatureStore(tmp_path, read_only=True)
    try:
        item = store.read(key).to_training_item()
        assert item["algorithm"] == algorithm
        assert (
            item.get("target_model_cache_sha256") == contract.target_model_cache_sha256
        )
        assert item["target_layer_ids"] == taps
        torch.testing.assert_close(item["input_ids"], ids)
        torch.testing.assert_close(item["position_ids"], ids + position_shift)
        torch.testing.assert_close(item["loss_mask"], mask)
        expected = hidden[:, : len(taps)].flatten(1)
        if layout.endswith("_plus_last"):
            assert item["last_hidden_state_norm"] == "target_final_norm"
            expected = torch.cat([expected, norm(hidden[:, -1])], dim=-1)
        torch.testing.assert_close(item["hidden_states"], expected)
    finally:
        store.close()


@pytest.mark.parametrize("verify_full_cache", [False, True])
def test_dspine_replay_cache_key_binds_target_contents(tmp_path, monkeypatch, verify_full_cache):
    import transformers
    from omegaconf import OmegaConf
    from safetensors.torch import save_file

    transformers.Qwen3Config(
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=32,
    ).save_pretrained(tmp_path)
    monkeypatch.setattr(
        "verl_speco.trainer.target_feature_replay.load_vllm_final_norm",
        lambda *args, **kwargs: torch.nn.RMSNorm(8),
    )
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": str(tmp_path)},
                "rollout": {
                    "drafter": {
                        "speculative_algorithm": "DSPINE",
                        "target_layer_ids": [0, 2],
                        "training": {"target_model_cache_content_identity": verify_full_cache},
                    }
                },
            }
        }
    )
    ids = torch.arange(4)
    sample = DraftReplaySample(
        input_ids=ids,
        loss_mask=torch.ones(4),
        attention_mask=torch.ones(4),
        position_ids=ids,
        feature_positions=ids,
        draft_position_ids=ids + 1,
        algorithm="DSPINE",
    )
    keys = []
    for value in (0.0, 1.0):
        save_file({"w": torch.full((2,), value)}, tmp_path / "model.safetensors")
        replayer = TargetFeatureReplayer(
            cfg, rank=0, world_size=1, device=torch.device("cpu")
        )
        try:
            assert replayer.target_model_cache_sha256
            keys.append(replayer._cache_key(sample))
        finally:
            replayer.close()
    assert keys[0] != keys[1]


def test_dspine_digest_rejects_shard_change_during_read(tmp_path, monkeypatch):
    from verl_speco.trainer import standalone_resume
    from verl_speco.trainer.target_feature_replay import dspine_target_content_sha256

    (tmp_path / "config.json").write_text("{}")
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"before")
    original = standalone_resume._file_sha256

    def read_then_change(path):
        digest = original(path)
        if path.name == weights.name:
            weights.write_bytes(b"after")
        return digest

    monkeypatch.setattr(standalone_resume, "_file_sha256", read_then_change)
    with pytest.raises(ValueError, match="target changed"):
        dspine_target_content_sha256(tmp_path)


def test_dspine_sharded_target_digest_tracks_hf_symlink_content(tmp_path):
    import json
    import shutil

    from verl_speco.trainer.target_feature_replay import dspine_target_content_sha256

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    mapping = {"a": "weight1.safetensors", "b": "weight2.safetensors"}
    index = snapshot / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": mapping}))
    for name in mapping.values():
        blob = tmp_path / name
        blob.write_bytes(b"weights")
        try:
            (snapshot / name).symlink_to(blob)
        except OSError:
            pytest.skip("Symlinks unavailable")
    initial = dspine_target_content_sha256(snapshot)
    copied = shutil.copytree(snapshot, tmp_path / "new-mount")
    assert dspine_target_content_sha256(copied) == initial
    (tmp_path / mapping["b"]).write_bytes(b"changed")
    assert dspine_target_content_sha256(snapshot) != initial
    # Swapping the index mappings must change the identity even for equal blobs.
    mapping["a"], mapping["b"] = mapping["b"], mapping["a"]
    (copied / index.name).write_text(json.dumps({"weight_map": mapping}))
    assert dspine_target_content_sha256(copied) != initial
