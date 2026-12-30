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
"""Cross-module contracts for standalone and online DFlash training."""

from types import SimpleNamespace as NS

import pytest

pytestmark = pytest.mark.usefixtures("cpu_training_only")


@pytest.mark.parametrize(
    "field,value",
    [("tv_loss_alpha", 1), ("lk_loss_alpha", 1), ("per_position_loss_weight", "vat")],
)
def test_sglang_capture_before_publication(monkeypatch, field, value):
    from verl_speco.integration import sglang_runtime as s

    published = []
    monkeypatch.setattr(s, "set_drafter_config_env", published.append)
    training = {
        "collect_hidden_states_from_sgl": True,
        "allow_sglang_prenorm_last_layer": True,
        "dflash_" + field: value,
    }
    drafter = dict(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm="DFLASH",
        training=training,
    )
    rollout = dict(name="sglang", drafter=drafter)
    config = dict(actor_rollout_ref=dict(rollout=rollout))
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        s.configure_sglang_runtime_from_config(config)
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        s._server_args_overrides_from_drafter(drafter, supported_fields=set())
    server = s._SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._speco_drafter_config = drafter
    server._drafter_collection_step = None
    server._drafter_collection_samples = server._drafter_collection_tokens = 0
    sampling = {"custom_params": {"keep": True}}
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        server._speco_request_hidden_state_params(
            sampling,
            prompt_len=8,
            request_id="dflash",
            collection_global_steps=1,
            max_new_tokens=16,
        )
    assert sampling == {"custom_params": {"keep": True}}
    assert server._drafter_collection_step is None
    assert server._drafter_collection_samples == server._drafter_collection_tokens == 0
    training["use_logits"] = True
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        s.configure_sglang_runtime_from_config(config)
    training.pop("use_logits")
    assert not published
    rollout["name"] = "vllm"
    assert s.configure_sglang_runtime_from_config(config)
    rollout["name"] = "sglang"
    training["collect_hidden_states_from_sgl"] = False
    assert s.configure_sglang_runtime_from_config(config)
    training.clear()
    training["collect_hidden_states_from_sgl"] = True
    assert s.configure_sglang_runtime_from_config(config)


def _trainer(algorithm, training):
    from verl_speco.trainer.base_trainer import DrafterBaseTrainer

    b = object.__new__(DrafterBaseTrainer)
    b.backend = NS(model_type=algorithm.lower())
    b.config = NS(rollout=NS(drafter=NS(training=training, rollout={})))
    b.rank = b.pad_token_id = b.buffer_version = 0
    b.copy_stream = None
    b.model_config = NS(
        pad_token_id=0, hidden_size=2, target_hidden_size=2, num_context_layers=2
    )
    b.current_rl_step = 1
    b.use_data_buffer = False
    b.collected_data = []
    return b


@pytest.mark.parametrize("algo", ["DFLASH", "DFLASH2"])
def test_online_layout_before_buffer(monkeypatch, algo):
    import torch
    from verl_speco.trainer import base_trainer

    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    b = _trainer(algo, {algo.lower() + "_tv_loss_alpha": 1})
    batch = {"input_ids": torch.arange(6).unsqueeze(0)}
    for width, layout in [(4, None), (4, "dflash_aux_plus_last"), (6, "dflash_aux")]:
        with pytest.raises(ValueError, match="dflash_aux_plus_last"):
            b.collect_online_data(
                dict(batch, hidden_states_layout=layout), torch.zeros(1, 5, width)
            )
        assert not b.collected_data
    assert b.collect_online_data(batch, torch.zeros(1, 5, 6))
    assert b.collected_data[0]["hidden_states_layout"] == "dflash_aux_plus_last"


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"tv_loss_alpha": 1},
        {"selector_loss_type": "tv"},
        {"lk_loss_alpha": 1},
        {"per_position_loss_weight": "vat"},
    ],
)
def test_complete_head_despite_legacy_restriction(extra):
    import torch
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    cfg = {
        "dflash_loss_mode": "restricted_ce",
        **{"dflash2_" + k: v for k, v in extra.items()},
    }
    b = _trainer("DFLASH2", cfg)
    b._target_lm_head_vocab_size = lambda: 8
    b._dflash_target_lm_head_row_source_items = lambda: [
        {"input_ids": torch.tensor([1, 3])}
    ]
    drafter = {"speculative_algorithm": "DFLASH"}
    ray = NS(
        _speco_drafter_training_config=lambda: cfg,
        _speco_drafter_config=lambda: drafter,
        _ray_get_if_needed=lambda x: x,
        speco_get_drafter_target_lm_head_row_indices=lambda: [
            {"row_indices": [1, 3], "source_vocab_size": 8}
        ],
    )
    select = SpecoRayPPOTrainer._speco_get_drafter_target_lm_head_row_selection
    assert select(ray)["selected_rows"] == 2
    drafter["speculative_algorithm"] = "DFLASH2"
    assert b.get_target_lm_head_row_indices() is None
    selection = select(ray)
    assert selection is None
    head = torch.nn.Linear(2, 8, bias=False).requires_grad_(False)
    b.backend.target_lm_head = NS(fc=head)
    b._target_lm_head_weight_step = 1
    source = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    b._pending_target_lm_head_row_indices = selection
    b._pending_target_lm_head_source_vocab_size = 8
    b._pending_target_lm_head_weight = source
    assert b._apply_pending_target_lm_head_weight()
    torch.testing.assert_close(head(torch.ones(2)), source.sum(1))


@pytest.mark.parametrize(
    "key,value",
    [
        ("dflash_ce_loss_alpha", True),
        ("dflash_lk_loss_alpha", -1),
        ("dflash_tv_loss_type", "bad"),
        ("dflash_distribution_loss_impl", "other"),
        ("dflash_tv_temperature", 0),
        ("dflash2_ce_loss_alpha", float("inf")),
        ("dflash2_lk_loss_alpha", -1),
        ("dflash2_selector_loss_weight", float("nan")),
        ("dflash2_selector_loss_weight", False),
        ("dflash2_selector_loss_type", "invalid"),
        ("dflash2_selector_tv_temperature", -1),
        ("dflash2_tv_chunk_size", 1.5),
        ("dflash2_tv_chunk_size", -1),
        ("lk_chunk_size", True),
        ("lk_temperature", 0),
        ("dflash2_lk_loss_type", "bad"),
        ("dflash2_lk_hybrid_eta", -1),
        ("dflash2_dpace_alpha", 1.1),
        ("dflash2_per_position_loss_weight", "unknown"),
    ],
)
def test_invalid_before_launch_or_asset_loading(key, value):
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.integration.oldlogprob_layer_ids import validate_tv_accumulation
    from verl_speco.standalone_tq_training_launcher import _dflash_capture_settings

    family = "DFLASH" if key.startswith("dflash_") else "DFLASH2"
    cls = DFlashTrainerBackend if family == "DFLASH" else DFlash2TrainerBackend
    b = cls.__new__(cls)
    b.config = NS(rollout=NS(drafter=NS(training={key: value})))
    with pytest.raises(ValueError, match=key):
        validate_tv_accumulation(family, {key: value})
    with pytest.raises(ValueError, match=key):
        _dflash_capture_settings(
            family, [f"actor_rollout_ref.rollout.drafter.training.{key}={value}"]
        )
    with pytest.raises(ValueError, match=key):
        b.build_model()


def test_consumer_only_loss_settings():
    from verl_speco.standalone_tq_training_launcher import _dflash_capture_settings

    prefix = "actor_rollout_ref.rollout.drafter.training."
    args = [
        prefix + x
        for x in (
            "dflash2_selector_loss_weight=null",
            "dflash2_tv_chunk_size=0",
            "dflash2_selector_tv_temperature=null",
            "dflash2_tv_loss_type=tv",
            "dflash2_distribution_loss_impl=eager",
            "dflash2_ce_loss_alpha=0",
            "lk_chunk_size=0",
        )
    ]
    _, forward, consumer = _dflash_capture_settings("DFLASH2", args)
    assert consumer == args
    assert forward == args[:1]


@pytest.mark.parametrize(
    "key,value",
    [
        ("ce_loss_alpha", -1),
        ("lk_loss_alpha", True),
        ("tv_loss_alpha", True),
        ("selector_loss_weight", float("nan")),
        ("selector_tv_temperature", False),
        ("tv_chunk_size", -1),
        ("lk_chunk_size", 0.5),
    ],
)
def test_direct_model_guard(key, value):
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainingModel

    with pytest.raises(ValueError, match=key):
        DFlash2TrainingModel(NS(config=NS()), **{key: value})


def test_collect_only_rejects_aux_before_writer():
    import torch
    from verl_speco.workers.speco_worker import SpecoWorker

    worker = SpecoWorker.__new__(SpecoWorker)
    worker.is_drafter_group_leader = True
    worker.trainer = _trainer("DFLASH", {"dflash_tv_loss_alpha": 1})
    worker.config = worker.trainer.config
    worker.config.rollout.drafter.speculative_algorithm = "DFLASH"
    worker._get_feature_writer = lambda: pytest.fail(
        "writer opened for aux-only sample"
    )
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        worker._write_rollout_feature_sample({}, torch.zeros(1, 5, 4), None)


def test_non_tv_opd_and_consumer_only_overrides():
    from verl_speco.standalone_tq_training_launcher import _dflash_capture_settings

    prefix = "actor_rollout_ref.rollout.drafter.training."
    args = [
        prefix + x
        for x in (
            "drafter_opd.enable=true",
            "dflash_tv_temperature=2",
            "dflash_tv_chunk_size=0",
        )
    ]
    layout, forward, consumer = _dflash_capture_settings("DFLASH", args)
    assert layout["drafter_opd"]["enable"]
    assert forward == args[:1]
    assert consumer == args


def test_direct_model_null_chunk_sizes_disable_chunking():
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainingModel

    model = DFlashTrainingModel(NS(config=NS()), tv_chunk_size=None, lk_chunk_size=None)
    assert model.tv_chunk_size == model.lk_chunk_size == 0


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"dflash_tv_loss_alpha": 1},
        {"dflash_lk_loss_alpha": 1},
        {"dflash_per_position_loss_weight": "vat"},
    ],
)
def test_r8_sparse_source(extra):
    import torch

    b = _trainer("DFLASH", dict(dflash_loss_mode="restricted_ce", **extra))
    b._target_lm_head_vocab_size = lambda: 8
    b._dflash_target_lm_head_row_source_items = lambda: [
        {"input_ids": torch.tensor([1, 3])}
    ]
    result = b.get_target_lm_head_row_indices()
    if extra:
        assert result is None
    else:
        assert result["row_indices"].tolist() == [1, 3]


@pytest.mark.parametrize("tv", [0, 1])
def test_r8_dflash2_before_publish(monkeypatch, tv):
    from verl_speco.integration import sglang_runtime as s

    published = []
    monkeypatch.setattr(s, "set_drafter_config_env", published.append)
    training = dict(collect_hidden_states_from_sgl=True, dflash2_tv_loss_alpha=tv)
    drafter = dict(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm="DFLASH2",
        training=training,
    )
    rollout = dict(name="sglang", drafter=drafter)
    cfg = dict(actor_rollout_ref=dict(rollout=rollout))
    with pytest.raises(ValueError, match="collect_hidden_states_from_old_logprob"):
        s.configure_sglang_runtime_from_config(cfg)
    assert not published
    rollout["name"] = "vllm"
    assert s.configure_sglang_runtime_from_config(cfg) == drafter
    assert len(published) == 1


@pytest.mark.parametrize("kind", ["lazy", "depth", "list", "tuple"])
def test_r8_layout(kind, monkeypatch):
    import torch
    from verl_speco.trainer import base_trainer

    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    b = _trainer(
        "DFLASH2", dict(dflash2_tv_loss_alpha=1, dflash2_target_layer_ids=[1, 3])
    )
    b.config.model = NS(hf_config=NS(hidden_size=2))
    b.model_config = (
        None if kind == "lazy" else NS(num_target_layers=36, target_hidden_size=2)
    )
    batch = {"input_ids": torch.arange(6).unsqueeze(0)}

    def hidden(n):
        parts = [torch.ones(1, 5, 2)] * n
        return (
            parts
            if kind == "list"
            else tuple(parts)
            if kind == "tuple"
            else torch.cat(parts, -1)
        )

    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        b.collect_online_data(batch, hidden(2))
    assert b.collect_online_data(batch, hidden(3))
    assert b.collected_data[0]["hidden_states_layout"] == "dflash_aux_plus_last"


def _sft_trainer_class():
    """Load both real trainers without importing the unused multimodal dataset."""
    import sys
    from runpy import run_module

    adapter = "verl_speco.trainer.speco_sft_trainer"
    if adapter in sys.modules:
        return sys.modules[adapter].SpecoRaySFTRayTrainer

    def unexpected_dataset(*args, **kwargs):
        pytest.fail("SFT contract tests must not build a dataset")

    # verl 0.8 eagerly imports Qwen2-VL through MultiTurnSFTDataset. Execute
    # both modules privately so no cached trainer retains the dataset stub.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            sys.modules,
            "verl.utils.dataset.multiturn_sft_dataset",
            NS(MultiTurnSFTDataset=unexpected_dataset),
        )
        upstream = "verl.trainer.sft_trainer_ray"
        if upstream not in sys.modules:
            base = run_module(upstream)["SFTTrainer"]
            patch.setitem(sys.modules, upstream, NS(SFTTrainer=base))
        return run_module(adapter)["SpecoRaySFTRayTrainer"]


@pytest.mark.parametrize("entry", ["ppo", "sft", "v1", "epoch"])
@pytest.mark.parametrize("recipe", ["mixed", "pure", "disabled", "vat_zero"])
def test_r8_initialization(entry, monkeypatch, recipe):
    from functools import partial
    from omegaconf import OmegaConf

    drafter = dict(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm="DFLASH2",
        training=dict(
            dflash2_tv_loss_alpha=1, gradient_accumulation_steps=2, num_epochs=1
        ),
    )
    error = "gradient_accumulation_steps=1"
    training = drafter["training"]
    if recipe != "mixed":
        training.update(dflash2_ce_loss_alpha=0, dflash2_selector_loss_weight=0)
    if recipe == "pure" and entry == "sft":
        training["execution_strategy"] = "rollout_idle_worker"
    if recipe in {"disabled", "vat_zero"}:
        training["dflash2_tv_loss_alpha"] = 0
        error = "at least one"
    if recipe == "vat_zero":
        training.update(
            dflash2_per_position_loss_weight="vat",
            vat=dict(kd_weight=0, accept_head_weight=0, self_cov_weight=0),
        )
    rollout = dict(name="vllm", drafter=drafter)
    cfg = OmegaConf.create(
        dict(
            actor_rollout_ref=dict(rollout=rollout),
            rollout=rollout,
            speco=dict(sft_specific=dict(enable_drafter_training=True)),
        )
    )
    if entry == "v1":
        from verl_speco.trainer.v1.training_config import validate_v1_training_config

        run = partial(validate_v1_training_config, cfg)
    elif entry == "epoch":
        from verl_speco.trainer.scheduler.epoch_pipeline import configure_epoch_pipeline

        run = partial(configure_epoch_pipeline, None, cfg, [])
    else:
        if entry == "ppo":
            from verl_speco.trainer.speco_ray_trainer import (
                SpecoRayPPOTrainer as trainer,
            )
        else:
            trainer = _sft_trainer_class()
        monkeypatch.setattr(
            trainer.__bases__[0],
            "__init__",
            lambda self, config: setattr(self, "config", config),
        )
        run = partial(trainer, config=cfg)
    with pytest.raises(ValueError, match=error):
        run()


def test_r8_bubble():
    from verl_speco.trainer.scheduler import DrafterScheduler
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from omegaconf import OmegaConf

    scheduler = DrafterScheduler()
    scheduler._metadata_full_collective_idle_groups = (("a", "b"),)
    p = object.__new__(SpecoRayPPOTrainer)
    p.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "speculative_algorithm": "DFLASH",
                        "training": {
                            "dflash_tv_loss_alpha": 1,
                            "execution_strategy": "rollout_idle_worker",
                        },
                    }
                }
            }
        }
    )
    cfg = p._speco_drafter_schedule_config()
    assert scheduler._idle_gradient_accumulation_steps(cfg, ("a", "b")) == 1
    with pytest.raises(ValueError, match="replica_ratio=2"):
        scheduler._idle_gradient_accumulation_steps(cfg, ("a",))
    for key in ("dflash_ce_loss_alpha", "dflash_tv_loss_alpha"):
        p.config.actor_rollout_ref.rollout.drafter.training[key] = 0
        assert (
            scheduler._idle_gradient_accumulation_steps(
                p._speco_drafter_schedule_config(), ("a",)
            )
            == 2
        )


def test_r8_collect_only_before_activation():
    import torch
    from omegaconf import OmegaConf
    from verl_speco.workers.speco_worker import SpecoWorker

    worker = SpecoWorker.__new__(SpecoWorker)
    worker.is_drafter_group_leader = True
    worker.last_global_step = 0
    worker.config = OmegaConf.create(
        {
            "model": {"path": "local"},
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "DFLASH",
                    "training": {
                        "mode": "collect_only",
                        "dflash_tv_loss_alpha": 1,
                        "dflash_num_target_layers": 2,
                    },
                }
            },
        }
    )
    loads = []

    def load_config():
        loads.append(1)
        return NS(text_config=NS(hidden_size=2))

    worker.trainer = NS(
        model_config=None, backend=NS(_get_target_hf_config=load_config)
    )
    samples = []
    worker._get_feature_writer = lambda: NS(write_many=samples.extend)
    batch = {"input_ids": torch.arange(6), "loss_mask": torch.ones(6)}
    layers = [torch.ones(1, 5, 2)] * 3
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        worker._write_rollout_feature_sample(batch, layers[:2], None)
    assert not samples
    assert worker._write_rollout_feature_sample(batch, layers, None)
    assert samples[0].metadata["hidden_states_layout"] == "dflash_aux_plus_last"
    assert len(loads) == 1


@pytest.mark.parametrize(
    "checkpoint,counts,expected",
    [
        (
            {"dflash_config": {"target_layer_ids": [1, 3]}},
            {"dflash2_num_target_layers": 5},
            2,
        ),
        ({"dflash_config": {"num_context_layers": 3}}, {}, 3),
        ({}, {"dflash_num_target_layers": 3}, 3),
        ({}, {}, 5),
    ],
)
def test_r8_close_lazy_capture(tmp_path, monkeypatch, checkpoint, counts, expected):
    import json
    import torch
    from omegaconf import OmegaConf
    from verl_speco.trainer import base_trainer
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    (tmp_path / "config.json").write_text(json.dumps(checkpoint))
    training = dict(dflash2_tv_loss_alpha=1, **counts)
    b = _trainer("DFLASH2", training)
    b.model_config = None
    b.config = OmegaConf.create(
        {
            "model": {"hidden_size": 2, "num_hidden_layers": 36},
            "rollout": {
                "drafter": {
                    "speculative_algorithm": "DFLASH2",
                    "model_path": str(tmp_path),
                    "training": training,
                }
            },
        }
    )
    p = object.__new__(SpecoRayPPOTrainer)
    p.config = NS(actor_rollout_ref=b.config)
    ids = p._speco_oldlogprob_aux_layer_ids()
    assert len(ids) == expected
    batch = {"input_ids": torch.arange(6).unsqueeze(0)}
    aux = torch.ones(1, 5, expected * 2)
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        b.collect_online_data(batch, aux)
    assert b.collect_online_data(batch, torch.ones(1, 5, (expected + 1) * 2))
    assert b.collect_online_data(
        dict(batch, target_layer_ids=ids), [aux, torch.ones(1, 5, 2)]
    )


@pytest.mark.parametrize(
    "disabled", ["enable", "enable_drafter_training", "collect_only"]
)
def test_r8_close_idle_disabled(disabled):
    from omegaconf import OmegaConf
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    p = object.__new__(SpecoRayPPOTrainer)
    drafter = dict(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm="DFLASH2",
        training=dict(
            execution_strategy="rollout_idle_worker",
            gradient_accumulation_steps=2,
            dflash2_tv_loss_alpha=1,
        ),
    )
    if disabled == "collect_only":
        drafter["training"]["mode"] = " Collect_Only "
    else:
        drafter[disabled] = False
    p.config = OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"drafter": drafter}}}
    )
    assert not p._speco_drafter_schedule_config().mixed_tv


def test_r8_close_grouped_layers():
    import torch
    from verl_speco.integration.oldlogprob_layer_ids import normalize_collected_hidden

    aux, last = torch.ones(3, 6), torch.zeros(3, 2)
    assert torch.equal(
        normalize_collected_hidden((aux, last)), torch.cat([aux, last], dim=-1)
    )
    with pytest.raises(ValueError, match="hidden layers") as exc:
        normalize_collected_hidden([aux, last[:2]])
    assert "plus_last" not in str(exc.value)


def test_r8_close_dflash2_request():
    from verl_speco.integration import sglang_runtime as s

    server = s._SpecoSGLangHttpServerMixin()
    server.replica_rank = 0
    server._drafter_collection_step = None
    server._drafter_collection_samples = server._drafter_collection_tokens = 0
    server._speco_drafter_config = dict(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm="DFLASH2",
        training=dict(collect_hidden_states_from_sgl=True, dflash2_tv_loss_alpha=1),
    )
    with pytest.raises(ValueError, match="collect_hidden_states_from_old_logprob"):
        server._speco_request_hidden_state_params(
            {},
            prompt_len=8,
            request_id="tv",
            collection_global_steps=1,
            max_new_tokens=16,
        )


def test_r8_close_capture_payload():
    import torch
    from verl_speco.trainer import speco_ray_trainer as ray

    trainer = object.__new__(ray.SpecoRayPPOTrainer)
    trainer.global_steps = 1
    drafter = NS(speculative_algorithm="DFLASH2", training={"dflash2_tv_loss_alpha": 1})
    trainer.config = NS(actor_rollout_ref=NS(rollout=NS(drafter=drafter)))
    trainer._speco_dispatch_bucket_count = lambda: None
    captured = []

    def collect(plan, payload):
        captured.extend(payload.buckets[0])
        return NS(collected_samples=len(captured))

    trainer._speco_execute_collection = collect
    batch = NS(
        batch=dict(
            prompts=torch.tensor([[1, 2]]),
            responses=torch.tensor([[3, 4]]),
            attention_mask=torch.ones(1, 4),
        )
    )
    plan = dict(
        target_layer_ids=[1, 3],
        collect_mask=torch.tensor([True]),
        hidden_positions=torch.arange(3).unsqueeze(0),
        owner_rank=torch.tensor([0]),
        prompt_lens=[2],
        response_lens=[2],
        selected_count=1,
        owner_count=1,
        collection_plan=NS(collection_id="layers"),
    )
    output = {ray.OLD_LOGPROB_HIDDEN_STATES_KEY: torch.ones(1, 3, 6)}
    assert trainer._speco_collect_oldlogprob_features(batch, plan, output) == 1
    assert captured[0]["target_layer_ids"] == [1, 3]


@pytest.mark.parametrize("mode", ["online", "collect_only"])
@pytest.mark.parametrize(
    "algorithm,payload,training,layers",
    [
        ("DFLASH", {"hidden_layer_ids": [1, 8, 15]}, {}, 3),
        (
            "DFLASH2",
            {"hidden_layer_ids": [1, 8, 15], "target_layer_ids": [1, 3]},
            {},
            2,
        ),
        (
            "DFLASH2",
            {"hidden_layer_ids": [1, 8, 15], "target_layer_ids": None},
            {"dflash_target_layer_ids": [2, 4]},
            3,
        ),
        ("DFLASH2", {}, {"dflash_target_layer_ids": [2, 4]}, 2),
        (
            "DFLASH2",
            {},
            {"dflash2_target_layer_ids": None, "dflash_target_layer_ids": [2, 4]},
            2,
        ),
        (
            "DFLASH2",
            {},
            {"dflash2_target_layer_ids": [1, 3, 5], "dflash_target_layer_ids": [2, 4]},
            3,
        ),
    ],
)
def test_r8_vllm_lazy_layer_ids(
    monkeypatch, mode, algorithm, payload, training, layers
):
    import torch
    from omegaconf import OmegaConf
    from verl_speco.trainer import base_trainer
    from verl_speco.workers.speco_worker import SpecoWorker

    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    options = dict(training, mode=mode, collect_hidden_states_from_vllm=True)
    options[f"{algorithm.lower()}_tv_loss_alpha"] = 1
    worker = SpecoWorker.__new__(SpecoWorker)
    worker.enable_drafter = worker.in_drafter_train_group = (
        worker.is_drafter_group_leader
    ) = True
    worker.last_global_step = 1
    worker.trainer = _trainer(algorithm, options)
    worker.trainer.model_config = None
    worker.config = worker.trainer.config = OmegaConf.create(
        {
            "model": {"hidden_size": 2},
            "rollout": {
                "drafter": {"speculative_algorithm": algorithm, "training": options}
            },
        }
    )
    written = []
    worker._get_feature_writer = lambda: NS(write_many=written.extend)
    batch = dict(
        payload,
        input_ids=torch.arange(6).unsqueeze(0),
        loss_mask=torch.ones(1, 6),
        hidden_positions=torch.arange(5).unsqueeze(0),
        hidden_source="vllm_rollout",
        hidden_states_layout="dflash_aux_plus_last",
    )
    with pytest.raises(ValueError, match="dflash_aux_plus_last"):
        worker._store_rollout_sample(batch, torch.ones(1, 5, layers * 2))
    assert not written and not worker.trainer.collected_data
    assert worker._store_rollout_sample(batch, torch.ones(1, 5, (layers + 1) * 2))
    if mode == "collect_only":
        assert len(written) == 1
        if "hidden_layer_ids" in payload:
            assert written[0].metadata["target_layer_ids"] == (
                payload.get("target_layer_ids") or payload["hidden_layer_ids"]
            )
    else:
        assert len(worker.trainer.collected_data) == 1


@pytest.mark.parametrize(
    "algorithm", ["DSPARK", "EAGLE3", "LILICORR", "DFLASH", "DFLASH2"]
)
def test_r8c_resume_shared_defaults(tmp_path, algorithm):
    from pathlib import Path
    from omegaconf import OmegaConf
    from verl_speco.trainer.draft_training_loop import (
        _standalone_recipe,
        _load_resume_across_ranks,
        save_standalone_resume,
        _validate_resume_training_plan,
    )

    defaults = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "verl_speco/config/speco_base.yaml"
    ).actor_rollout_ref.rollout.drafter.training
    old = {"lr": 1e-5, "dflash2_selector_loss_weight": 1.0, "dflash_ce_loss_alpha": 1.0}
    new = dict(old)
    for prefix, names in {
        "dflash": "tv_loss_alpha tv_loss_type tv_temperature tv_chunk_size distribution_loss_impl",
        "dflash2": "tv_loss_alpha tv_loss_type tv_temperature tv_chunk_size distribution_loss_impl front_position_weight front_position_count selector_loss_type selector_tv_temperature ce_loss_alpha lk_loss_alpha lk_loss_type lk_hybrid_eta per_position_loss_weight dpace_alpha",
    }.items():
        for name in names.split():
            key = f"{prefix}_{name}"
            new[key] = defaults[key]

    def plan(cfg):
        return dict(
            algorithm=algorithm,
            recipe=_standalone_recipe(cfg, None, algorithm=algorithm),
        )

    source = tmp_path / "input.jsonl"
    source.write_text("{}\n")
    checkpoint = tmp_path / "ckpt"
    saved = plan(old)
    save_standalone_resume(
        checkpoint, [0], optimizer_step=1, input_path=source, training_plan=saved
    )
    assert _load_resume_across_ranks(checkpoint, source, plan(new), 1)[0] == {0}
    meta = dict(training_plan=saved, optimizer_step=1)
    for key, value in [
        ("lr", 0.01),
        ("dflash2_selector_loss_weight", 0),
        ("dflash2_tv_loss_alpha", 1),
        ("dflash_tv_temperature", 2),
        ("dflash2_selector_loss_type", "tv"),
    ]:
        with pytest.raises(ValueError, match="training plan changed"):
            _validate_resume_training_plan(meta, plan({**new, key: value}))
    saved["recipe"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="training plan changed"):
        _validate_resume_training_plan(meta, plan(new))


@pytest.mark.parametrize(
    "store,fields,error",
    [
        (
            "torch_shard",
            dict(
                dflash2_tv_loss_alpha=1,
                dflash2_selector_loss_weight=0,
                gradient_accumulation_steps=2,
            ),
            "gradient_accumulation_steps=1",
        ),
        (
            "torch_shard",
            dict(dflash2_tv_loss_alpha=1, dflash2_selector_loss_weight=0),
            None,
        ),
        ("torch_shard", dict(gradient_accumulation_steps=2), None),
        ("torch_shard", dict(dflash2_selector_loss_weight=0), "at least one"),
        ("tq", dict(dflash2_selector_loss_weight=0), "at least one"),
        ("ray_reference", dict(dflash2_selector_loss_weight=0), "at least one"),
        (
            "ray_reference",
            dict(
                dflash2_per_position_loss_weight="vat",
                vat=dict(kd_weight=0, accept_head_weight=0, self_cov_weight=0),
            ),
            "selector CE",
        ),
        ("tq", {}, "selector CE"),
        (" Ray_Reference ", {}, "selector CE"),
        ("ray_reference", dict(dflash2_selector_loss_weight=None), "selector CE"),
        ("ray_reference", dict(dflash2_selector_loss_type="tv"), None),
        ("ray_reference", dict(dflash2_lk_loss_alpha=1), None),
        ("ray_reference", dict(dflash2_per_position_loss_weight="vat"), None),
        ("ray_reference", dict(dflash2_ce_loss_alpha=1), None),
    ],
)
def test_r8c_standalone_before_distributed(monkeypatch, store, fields, error):
    import asyncio
    from omegaconf import OmegaConf
    from verl_speco.trainer import draft_training_loop as loop

    training = {"dflash2_ce_loss_alpha": 0, "feature_store": {"type": store}, **fields}
    cfg = OmegaConf.create(
        dict(
            actor_rollout_ref=dict(
                rollout=dict(
                    drafter=dict(speculative_algorithm="DFLASH2", training=training)
                )
            )
        )
    )

    def stop():
        raise RuntimeError("reached distributed init")

    monkeypatch.setattr(loop, "_init_distributed", stop)
    with pytest.raises(
        ValueError if error else RuntimeError, match=error or "reached distributed init"
    ):
        asyncio.run(loop._run_standalone_draft_training_async(cfg))


@pytest.mark.parametrize(
    "algorithm,fields,error",
    [
        (
            "DFLASH",
            [
                "dflash_tv_loss_alpha=1",
                "dflash_ce_loss_alpha=0",
                "gradient_accumulation_steps=2",
            ],
            "gradient_accumulation_steps=1",
        ),
        ("DFLASH2", ["dflash2_ce_loss_alpha=0"], "selector CE"),
        (
            "DFLASH2",
            ["dflash2_ce_loss_alpha=0", "dflash2_selector_loss_weight=0"],
            "at least one",
        ),
        (
            "DFLASH2",
            [
                "dflash2_ce_loss_alpha=0",
                "dflash2_per_position_loss_weight=vat",
                "vat.kd_weight=0",
                "vat.accept_head_weight=0",
                "vat.self_cov_weight=0",
            ],
            "selector CE",
        ),
    ],
)
def test_r8c_launcher_before_capture(algorithm, fields, error):
    from verl_speco.standalone_tq_training_launcher import (
        build_pipeline_commands,
        resolve_pipeline_config,
    )

    prefix = "actor_rollout_ref.rollout.drafter."
    args = [
        "data.train_files=/data/train.jsonl",
        "actor_rollout_ref.model.path=Qwen/Qwen3-8B",
        prefix + "model_path=/models/draft",
        prefix + "speculative_algorithm=" + algorithm,
        prefix + "training.max_steps=10",
        *[prefix + "training." + field for field in fields],
    ]
    with pytest.raises(ValueError, match=error):
        build_pipeline_commands(
            resolve_pipeline_config(args, environ={}),
            args,
            ray_address="10.0.0.1:6379",
            env={},
        )


@pytest.mark.parametrize(
    "key", ["dflash2_target_layer_ids", "dflash_target_layer_ids", "checkpoint"]
)
def test_r8c_capture_identity(tmp_path, key):
    import torch
    from omegaconf import OmegaConf
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.integration.oldlogprob_layer_ids import resolve_collected_layout

    ids = [2, 6, 9]
    training = dict(dflash2_num_target_layers=3, dflash2_tv_loss_alpha=1)
    drafter = dict(speculative_algorithm="DFLASH2", training=training)
    if key == "checkpoint":
        (tmp_path / "config.json").write_text(
            '{"dflash_config":{"target_layer_ids":[2,6,9]}}'
        )
        drafter["model_path"] = str(tmp_path)
    else:
        training[key] = ids
    cfg = OmegaConf.create(
        dict(rollout=dict(drafter=drafter), model=dict(num_hidden_layers=16))
    )
    sft = object.__new__(_sft_trainer_class())
    sft.config = cfg
    sft._speco_get_num_hidden_layers = lambda: 16
    ppo = object.__new__(SpecoRayPPOTrainer)
    ppo.config = NS(actor_rollout_ref=cfg)
    assert (
        sft._speco_oldlogprob_aux_layer_ids()
        == ppo._speco_oldlogprob_aux_layer_ids()
        == ids
    )
    model = NS(target_layer_ids=ids, num_context_layers=3, target_hidden_size=16)
    if key != "checkpoint":
        backend = object.__new__(DFlash2TrainerBackend)
        backend.config = cfg
        model = backend._build_fallback_config(
            NS(
                hidden_size=16,
                num_hidden_layers=16,
                num_attention_heads=2,
                vocab_size=128,
            )
        )
        assert list(model.target_layer_ids) == ids
    for active in (None, model):

        def resolve(payload):
            return resolve_collected_layout(
                "DFLASH2",
                training,
                None,
                active,
                torch.zeros(4, 64),
                target_config={"hidden_size": 16},
                drafter_cfg=drafter,
                target_layer_ids=payload,
            )

        assert resolve(ids) == "dflash_aux_plus_last"
        with pytest.raises(ValueError, match="target_layer_ids"):
            resolve(ids[::-1])


def test_r8c_snapshot(tmp_path):
    import torch
    from verl_speco.trainer.checkpoint import (
        read_standalone_trainable_snapshot,
        write_standalone_trainable_snapshot,
    )
    from verl_speco.trainer.draft_training_loop import _standalone_recipe

    path = tmp_path / "snapshot"

    def plan(alpha):
        return {
            "algorithm": "DSPARK",
            "recipe": _standalone_recipe(
                {} if alpha is None else {"dflash_tv_loss_alpha": alpha}, None
            ),
        }

    write_standalone_trainable_snapshot(
        path, step=1, tensors={"p": torch.ones(1)}, training_plan=plan(None)
    )
    weights, _ = read_standalone_trainable_snapshot(
        path, expected_training_plan=plan(0.0)
    )
    assert weights["p"].item() == 1
    with pytest.raises(ValueError, match="identity differs"):
        read_standalone_trainable_snapshot(path, expected_training_plan=plan(1.0))


def test_r8c_sft_uses_dispatched_ids(monkeypatch):
    import torch
    from tests.unit.test_speco_sft_ordering import (
        _build_inputs,
        _make_mock_trainer,
        SpecoRaySFTRayTrainer,
    )

    batch, plan, output, refs = _build_inputs(3, 4, 2, torch.arange(3))
    trainer, captured = _make_mock_trainer(monkeypatch, refs)
    plan["target_layer_ids"] = [1, 4]
    trainer._speco_oldlogprob_aux_layer_ids.return_value = [2, 5]
    assert (
        SpecoRaySFTRayTrainer._speco_collect_sft_features(trainer, batch, plan, output)
        == 3
    )
    assert all(row["target_layer_ids"] == [1, 4] for row in captured["buckets"][0])
    trainer._speco_oldlogprob_aux_layer_ids.assert_not_called()


@pytest.mark.parametrize(
    "algorithm,key",
    [("DFLASH", "dflash_tv_loss_alpha"), ("DFLASH2", "dflash2_selector_loss_type")],
)
def test_r8c_tv_oldlogprob_scope(algorithm, key):
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_oldlogprob_aux_layer_ids,
    )

    training = {
        algorithm.lower() + "_target_layer_ids": [2, 6, 9],
        algorithm.lower() + "_num_target_layers": 3,
    }
    cfg = {"speculative_algorithm": algorithm, "training": training}
    assert resolve_oldlogprob_aux_layer_ids(cfg, target_num_hidden_layers=16) == [
        1,
        7,
        13,
    ]
    training[key] = 1 if algorithm == "DFLASH" else "tv"
    assert resolve_oldlogprob_aux_layer_ids(cfg, target_num_hidden_layers=16) == [
        2,
        6,
        9,
    ]


@pytest.mark.parametrize("algorithm", ["DFLASH", "DFLASH2"])
@pytest.mark.parametrize("case", ["mixed_buffer", "old_only", "allow_cross_step", "ce"])
def test_sft_tv_selects_only_synced_head_version(monkeypatch, algorithm, case):
    from unittest.mock import MagicMock

    import ray
    import torch
    from omegaconf import OmegaConf
    from verl_speco.trainer import base_trainer
    from verl_speco.trainer.data_buffer import DataBuffer

    monkeypatch.setattr(ray, "get", lambda value: value)
    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    cfg = OmegaConf.merge(
        OmegaConf.load("verl_speco/config/speco_base.yaml"),
        OmegaConf.load("verl_speco/config/speco_sft_trainer.yaml"),
    )
    drafter = cfg.actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = algorithm
    tv = case != "ce"
    if tv:
        if algorithm == "DFLASH2" and case == "allow_cross_step":
            drafter.training.dflash2_selector_loss_type = "tv"
        else:
            drafter.training[algorithm.lower() + "_tv_loss_alpha"] = 1
    drafter.training.allow_cross_step_hidden = case == "allow_cross_step"
    b = _trainer(algorithm, drafter.training)
    b.use_data_buffer = drafter.training.use_data_buffer
    b.data_buffer = DataBuffer(store_hidden_states=False)
    b.batch_size = 8
    b.training_steps = 0
    b.use_ulysses_sp = False
    b.model = torch.nn.Linear(2, 2)
    b._applied_target_lm_head_weight_step = b._target_lm_head_weight_step = 5
    for step in (4, 5):
        b.increment_rl_step(step)
        if step == 5 and case == "old_only":
            continue
        assert b.collect_online_data(
            dict(
                global_step=step,
                input_ids=torch.arange(11)[None],
                loss_mask=torch.ones(1, 11),
            ),
            torch.full((1, 10, 6 if tv else 4), float(step)),
        )

    trainer = MagicMock(global_steps=5)
    trainer.config.rollout.drafter = drafter
    trainer._ray_get_if_needed.side_effect = lambda value: value
    trainer._speco_publish_during_sft.return_value = False
    wg = trainer._require_speco_worker_group.return_value
    expected = [] if case == "old_only" else [5] if tv else [4, 5]

    def status(n, full, **bounds):
        step = 5 if tv else None
        assert bounds == dict(min_sample_step=step, max_sample_step=step)
        data = b.get_training_data_status(
            sample_last_n_steps=n, require_full_batch=full, **bounds
        )
        assert data["trainable_samples"] == len(expected)
        return [dict(data, available=True, rank=0, worker_incarnation=1)]

    wg.get_drafter_training_data_status.side_effect = status
    wg.preflight_drafter_training.side_effect = lambda plan: [
        {
            "ready": b.get_training_data_status(
                min_sample_step=plan["min_sample_step"],
                max_sample_step=plan["max_sample_step"],
            )["trainable_batches"]
            >= plan["min_batches"]
        }
    ]
    wg.train_drafter.return_value = [{"trained": True, "successful_steps": 1}]
    _sft_trainer_class().speco_train_drafter(trainer)
    plan = wg.preflight_drafter_training.call_args.args[0]
    assert plan["required_target_version"] == (5 if tv else None)
    bounds = {key: plan[key] for key in ("min_sample_step", "max_sample_step")}
    assert tuple(bounds.values()) == ((5, 5) if tv else (0, 5))
    if not expected:
        wg.train_drafter.assert_not_called()
        assert b._prepare_training_batch(**bounds) is None
        return
    wg.train_drafter.assert_called_once_with(plan)

    def inspect(items, *_):
        assert [item["target_version"] for item in items] == expected
        assert [float(item["hidden_states"].flatten()[0]) for item in items] == expected
        raise StopIteration

    b.backend.preprocess_individual_items = inspect
    with pytest.raises(StopIteration):
        b._prepare_training_batch(**bounds)


@pytest.mark.parametrize("algorithm", ["DFLASH", "DFLASH2"])
@pytest.mark.parametrize(
    "source",
    [
        "fallback",
        "shallow",
        "count",
        "explicit",
        "checkpoint",
        "output",
        "stale",
        "indexed",
        "bin",
    ],
)
def test_tv_capture_matches_loaded_model(tmp_path, algorithm, source):
    import json

    import torch
    from omegaconf import OmegaConf
    from verl_speco.backends.dflash_trainer_backend import DFlashTrainerBackend
    from verl_speco.backends.dflash2_trainer_backend import DFlash2TrainerBackend
    from verl_speco.models.dflash import DFlashConfig
    from verl_speco.models.dflash2 import DFlash2Config
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
    from verl_speco.workers.speco_worker import SpecoWorker

    drafter = OmegaConf.load(
        "verl_speco/config/speco_base.yaml"
    ).actor_rollout_ref.rollout.drafter
    drafter.speculative_algorithm = algorithm
    drafter.model_path = str(tmp_path)
    drafter.checkpoint_path = None
    prefix = algorithm.lower()
    drafter.training[prefix + "_tv_loss_alpha"] = 1
    drafter.training.mode = "collect_only"
    ids = [1, 7, 13]
    checkpoint = dict(
        num_context_layers=3,
        num_target_layers=16,
        hidden_size=16,
        target_hidden_size=16,
    )
    if source in {"fallback", "shallow"}:
        drafter.training[prefix + "_num_target_layers"] = 3
    if source == "output":
        drafter.training[prefix + "_num_target_layers"] = 3
        checkpoint.pop("num_context_layers")
        output = tmp_path / "output"
        output.mkdir()
        (output / "config.json").write_text('{"num_context_layers":5}')
        drafter.checkpoint_path = str(output)
    if source in {"stale", "indexed", "bin"}:
        # Both YAML and the old JSON say five. The actual projection takes three.
        checkpoint["num_context_layers"] = 5
        key = "module.draft_model.fc.weight"
        state = {key: torch.zeros(16, 48)}
        if source == "bin":
            torch.save(state, tmp_path / "pytorch_model.bin")
        else:
            from safetensors.torch import save_file

            name = "model.safetensors"
            if source == "indexed":
                name = "part-1.safetensors"
                (tmp_path / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {key: name}})
                )
            save_file(state, str(tmp_path / name))
    if source == "shallow":
        ids = [0, 2, 3]
    if source in {"explicit", "checkpoint"}:
        ids = [2, 6, 9]
        drafter.training[prefix + "_target_layer_ids"] = ids
    if source == "checkpoint":
        ids = [3, 5, 7]
        checkpoint["dflash_config"] = {"target_layer_ids": ids}
    target = NS(
        hidden_size=16, num_hidden_layers=16, num_attention_heads=2, vocab_size=128
    )
    if source == "shallow":
        target.num_hidden_layers = 4
    cfg = OmegaConf.create(dict(rollout=dict(drafter=drafter), model=vars(target)))
    if source == "indexed":
        # Before PPO activation the target may only be available by path.
        target_dir = tmp_path / "target"
        target_dir.mkdir()
        (target_dir / "config.json").write_text(
            json.dumps({"text_config": vars(target)})
        )
        cfg.model = {"path": str(target_dir), "num_hidden_layers": 16}
        checkpoint.pop("target_hidden_size")
    if algorithm == "DFLASH2":
        backend = object.__new__(DFlash2TrainerBackend)
        load = DFlash2Config.from_dflash2_pretrained
    else:
        backend = object.__new__(DFlashTrainerBackend)
        load = DFlashConfig.from_dflash_pretrained
    backend._get_target_hf_config = lambda: target
    backend.config = cfg
    if source in {"fallback", "shallow"}:
        model = backend._build_fallback_config(target)
    else:
        (tmp_path / "config.json").write_text(json.dumps(checkpoint))

        def normalize(width):
            return backend._normalize_dflash_config(
                load(str(tmp_path)),
                target,
                {"fc.weight": torch.zeros(16, width)},
                str(tmp_path),
            )

        if source in {"stale", "indexed", "bin"}:
            loaded = backend._normalize_draft_state_dict(
                backend._load_draft_state_dict(str(tmp_path))
            )
            model = backend._normalize_dflash_config(
                load(str(tmp_path)), target, loaded, str(tmp_path)
            )
        else:
            model = normalize(48)
        if source in {"explicit", "checkpoint"}:
            with pytest.raises(ValueError, match="fc.weight"):
                normalize(32)
    sft = object.__new__(_sft_trainer_class())
    sft.config = cfg
    sft._speco_get_num_hidden_layers = lambda: target.num_hidden_layers
    ppo = object.__new__(SpecoRayPPOTrainer)
    ppo.config = NS(actor_rollout_ref=cfg)
    assert (
        sft._speco_oldlogprob_aux_layer_ids()
        == ppo._speco_oldlogprob_aux_layer_ids()
        == list(model.target_layer_ids)
        == ids
    )
    worker = object.__new__(SpecoWorker)
    worker.is_drafter_group_leader = True
    worker.last_global_step = 5
    worker.config = cfg
    written = []
    worker._get_feature_writer = lambda: NS(write_many=written.extend)
    for active in (None, model):
        worker.trainer = NS(model_config=active, backend=backend)

        def write(payload, width):
            batch = dict(
                input_ids=torch.arange(6),
                loss_mask=torch.ones(6),
                target_layer_ids=payload,
            )
            return worker._write_rollout_feature_sample(
                batch, torch.ones(1, 5, width), None
            )

        written.clear()
        for bad, width in [
            (ids[::-1], 64),
            (ids[:2], 48),
            (ids, 48),
            ([1, 4, 7, 10, 13], 96),
        ]:
            with pytest.raises(
                ValueError, match="target_layer_ids|dflash_aux_plus_last"
            ):
                write(bad, width)
        assert not written
        assert write(ids, 64)
        assert len(written) == 1


@pytest.mark.parametrize("algorithm", ["DFLASH", "DFLASH2"])
def test_only_idle_worker_can_accumulate_online_pure_tv(algorithm):
    from verl_speco.integration.oldlogprob_layer_ids import validate_online_accumulation

    training = dict(
        gradient_accumulation_steps=2,
        dflash2_selector_loss_weight=0,
        execution_strategy="rollout_idle_worker",
    )
    training[algorithm.lower() + "_ce_loss_alpha"] = 0
    training[algorithm.lower() + "_tv_loss_alpha"] = 1
    drafter = dict(speculative_algorithm=algorithm, training=training)
    assert not validate_online_accumulation(drafter)
    training["scheduler"] = {"execution": {"strategy": "sync"}}
    with pytest.raises(ValueError, match="Synchronous TV"):
        validate_online_accumulation(drafter)
    training["gradient_accumulation_steps"] = 1
    assert not validate_online_accumulation(drafter)
    training.update(mode="collect_only", gradient_accumulation_steps=2)
    assert not validate_online_accumulation(drafter)
    training[algorithm.lower() + "_tv_loss_alpha"] = 0
    assert not validate_online_accumulation(drafter)
    training.update(mode="online", dflash2_selector_loss_weight=1)
    training[algorithm.lower() + "_ce_loss_alpha"] = 1
    assert not validate_online_accumulation(drafter)


@pytest.mark.parametrize(
    "active", ["kd_weight", "accept_head_weight", "self_cov_weight", "null", "none"]
)
def test_scheduled_vat_supervision(active):
    from verl_speco.integration.oldlogprob_layer_ids import validate_standalone_dflash
    from verl_speco.standalone_tq_training_launcher import _dflash_capture_settings
    from verl_speco.trainer.scheduler.epoch_pipeline import configure_epoch_pipeline

    vat = dict(kd_weight=0, accept_head_weight=0, self_cov_weight=0)
    if active == "null":
        vat["kd_weight"] = None
    elif active != "none":
        vat[active] = 0.5
    fields = dict(dflash2_ce_loss_alpha=0, dflash2_per_position_loss_weight="vat")
    prefix = "actor_rollout_ref.rollout.drafter.training."
    args = [f"{prefix}{k}={v}" for k, v in fields.items()]
    args.extend(
        f"{prefix}vat.{k}={v if v is not None else 'null'}" for k, v in vat.items()
    )
    layout, forward, consumer = _dflash_capture_settings("DFLASH2", args)
    assert consumer == args and all(".vat." not in arg for arg in forward)
    training = dict(fields, vat=vat)
    for config in (layout, training):
        if active == "none":
            with pytest.raises(ValueError, match="selector CE"):
                validate_standalone_dflash("DFLASH2", config, scheduled=True)
            validate_standalone_dflash("DFLASH2", config, scheduled=False)
        else:
            validate_standalone_dflash("DFLASH2", config, scheduled=True)
    if active == "none":
        drafter = NS(speculative_algorithm="DFLASH2", training=training)
        cfg = NS(actor_rollout_ref=NS(rollout=NS(drafter=drafter)))
        for epochs in (None, 1):
            training["num_epochs"] = epochs
            with pytest.raises(ValueError, match="selector CE"):
                configure_epoch_pipeline(None, cfg, [])


def test_disabled_dflash2_rejected_before_optimizer_update():
    import torch
    from verl_speco.backends.dflash2_trainer_backend import (
        DFlash2TrainingModel,
        DFlash2TrainerBackend,
    )
    from verl_speco.models.dflash2 import DFlash2DraftModel
    from tests.unit.test_dflash2_tv_loss import _tiny_dflash2_config

    draft = DFlash2DraftModel(_tiny_dflash2_config())
    optimizer = torch.optim.AdamW(draft.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    before = [p.detach().clone() for p in draft.parameters()]
    epoch = scheduler.last_epoch
    backend = object.__new__(DFlash2TrainerBackend)
    training = dict(dflash2_ce_loss_alpha=0, dflash2_selector_loss_weight=0)
    backend.config = NS(rollout=NS(drafter=NS(training=training)))
    with pytest.raises(ValueError, match="at least one"):
        backend.build_model()
    with pytest.raises(ValueError, match="at least one"):
        DFlash2TrainingModel(draft, ce_loss_alpha=0, selector_loss_weight=0)
    assert not optimizer.state and scheduler.last_epoch == epoch
    assert all(
        torch.equal(p, old) for p, old in zip(draft.parameters(), before, strict=True)
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"dflash2_ce_loss_alpha": 1},
        {"dflash2_lk_loss_alpha": 1},
        {"dflash2_per_position_loss_weight": "vat"},
        {"dflash2_selector_loss_weight": 1, "dflash2_selector_loss_type": "tv"},
        {"dflash2_selector_loss_weight": 1},
    ],
)
def test_dflash2_single_objective_still_builds(fields):
    from tests.unit.test_dflash2_tv_loss import _build_selector_model

    training = {"dflash2_ce_loss_alpha": 0, "dflash2_selector_loss_weight": 0, **fields}
    _, model = _build_selector_model(training)
    assert model.ce_loss_alpha == training["dflash2_ce_loss_alpha"]
    assert model.selector_loss_weight == training["dflash2_selector_loss_weight"]


def test_tv_count_override_preserves_non_tv_capture():
    from verl_speco.integration.oldlogprob_layer_ids import (
        resolve_oldlogprob_aux_layer_ids,
    )

    training = dict(domino_num_target_layers=5, dflash_num_target_layers=3)
    drafter = dict(speculative_algorithm="DFLASH", training=training)

    def resolve():
        return resolve_oldlogprob_aux_layer_ids(drafter, target_num_hidden_layers=16)

    legacy = [1, 4, 7, 10, 13]
    assert resolve() == legacy
    training["dflash_tv_loss_alpha"] = 1
    assert resolve() == [1, 7, 13]
    drafter["speculative_algorithm"] = "DOMINO"
    assert resolve() == legacy


@pytest.mark.parametrize(
    "algorithm,field,value",
    [
        ("DFLASH", "dflash_tv_loss_alpha", 1),
        ("DFLASH2", "dflash2_tv_loss_alpha", 1),
        ("DFLASH2", "dflash2_selector_loss_type", "tv"),
    ],
)
@pytest.mark.parametrize("nested", [False, True])
def test_sft_tv_rejects_idle_worker_before_init(
    algorithm, field, value, nested, monkeypatch
):
    from omegaconf import OmegaConf
    from verl_speco.integration.oldlogprob_layer_ids import validate_online_accumulation

    training = {
        field: value,
        "gradient_accumulation_steps": 1,
        "execution_strategy": "sync" if nested else "rollout_idle_worker",
    }
    if nested:
        training["scheduler"] = {"execution": {"strategy": "rollout_idle_worker"}}
    drafter = dict(speculative_algorithm=algorithm, training=training)
    config = OmegaConf.create(
        dict(
            rollout=dict(drafter=drafter),
            speco=dict(sft_specific=dict(enable_drafter_training=True)),
        )
    )
    trainer = _sft_trainer_class()
    monkeypatch.setattr(
        trainer.__bases__[0],
        "__init__",
        lambda *a, **kw: pytest.fail("started SFT before validation"),
    )
    with pytest.raises(
        ValueError, match="SFT TV requires scheduler.execution.strategy=sync"
    ):
        trainer(config=config)
    validate_online_accumulation(drafter)
    training["scheduler"] = {"execution": {"strategy": "sync"}}
    validate_online_accumulation(drafter, force_sync=True)
    training["scheduler"]["execution"]["strategy"] = "rollout_idle_worker"
    training.pop(field)
    validate_online_accumulation(drafter, force_sync=True)


def test_tv_capture_ignores_save_ids_and_invalid_fc_for_non_tv(tmp_path):
    import torch
    from safetensors.torch import save_file
    from verl_speco.integration.oldlogprob_layer_ids import (
        capture_model_configs,
        resolve_oldlogprob_aux_layer_ids,
    )

    output = tmp_path / "output"
    output.mkdir()
    (output / "config.json").write_text('{"target_layer_ids":[1,4,7,10,13]}')
    (tmp_path / "config.json").write_text('{"target_hidden_size":16}')
    training = dict(dflash2_num_target_layers=3, dflash2_tv_loss_alpha=1)
    drafter = dict(
        model_path=str(tmp_path),
        checkpoint_path=str(output),
        speculative_algorithm="DFLASH2",
        training=training,
    )

    def ids():
        return resolve_oldlogprob_aux_layer_ids(
            drafter,
            target_num_hidden_layers=16,
            model_configs=capture_model_configs(drafter),
        )

    assert ids() == [1, 7, 13]
    save_file({"fc.weight": torch.zeros(16, 47)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="fc.weight"):
        ids()
    training["dflash2_tv_loss_alpha"] = 0
    assert ids() == [1, 4, 7, 10, 13]


@pytest.mark.parametrize(
    "vat_args,valid",
    [
        (["vat={kd_weight:0.5,accept_head_weight:0,self_cov_weight:0}"], True),
        (["vat={accept_head_weight:0.5}"], True),
        (["vat={kd_weight:0,accept_head_weight:0,self_cov_weight:0}"], False),
        (["vat={kd_weight:0,accept_head_weight:0}", "vat.self_cov_weight=0.5"], True),
        (["vat.kd_weight=0.5", "vat={kd_weight:0,accept_head_weight:0}"], False),
        (["vat={kd_weight:0,accept_head_weight:0}", "vat.kd_weight=null"], True),
    ],
    ids=["group", "partial", "zero", "group-first", "scalar-first", "null-kd"],
)
def test_non_tv_vat_group_matches_consumer(vat_args, valid):
    from verl_speco.standalone_tq_training_launcher import (
        build_pipeline_commands,
        resolve_pipeline_config,
    )
    from verl_speco.standalone_ray_runtime import compose_runtime_config
    from verl_speco.integration.oldlogprob_layer_ids import validate_standalone_dflash

    key = "actor_rollout_ref.rollout.drafter."
    args = [
        "data.train_files=/data/train.jsonl",
        "actor_rollout_ref.model.path=Qwen/Qwen3-8B",
        key + "model_path=/models/draft",
        key + "speculative_algorithm=DFLASH2",
        key + "training.max_steps=10",
    ]
    args.extend(
        key + "training." + s
        for s in [
            "dflash2_ce_loss_alpha=0",
            "dflash2_per_position_loss_weight=vat",
            *vat_args,
        ]
    )

    def build():
        return build_pipeline_commands(
            resolve_pipeline_config(args, environ={}),
            args,
            ray_address="127.0.0.1:6379",
            env={},
        )

    if valid:
        overrides = build().consumer_overrides
    else:
        with pytest.raises(ValueError, match="selector CE"):
            build()
        overrides = args
    training = compose_runtime_config(
        overrides
    ).actor_rollout_ref.rollout.drafter.training
    assert (
        training.dflash2_tv_loss_alpha == 0
        and training.dflash2_selector_loss_type == "ce"
    )
    if valid:
        validate_standalone_dflash("DFLASH2", training, scheduled=True)
    else:
        with pytest.raises(ValueError, match="selector CE"):
            validate_standalone_dflash("DFLASH2", training, scheduled=True)


def _ppo_schedule(algorithm, training):
    from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer

    drafter = NS(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm=algorithm,
        training=training,
    )
    driver = object.__new__(SpecoRayPPOTrainer)
    driver.config = NS(actor_rollout_ref=NS(rollout=NS(drafter=drafter)))
    return driver._speco_drafter_schedule_config()


@pytest.mark.parametrize(
    "algorithm,loss",
    [
        ("DFLASH", {"dflash_tv_loss_alpha": 1}),
        ("DFLASH2", {"dflash2_tv_loss_alpha": 1}),
        ("DFLASH2", {"dflash2_selector_loss_type": "tv"}),
    ],
    ids=["dflash", "dflash2", "selector"],
)
@pytest.mark.parametrize(
    "case", ["mixed", "allow_cross_step", "old_only", "full_batch"]
)
def test_ppo_tv_buffer_uses_current_head(algorithm, loss, case):
    from verl_speco.trainer.data_buffer import DataBuffer

    training = dict(
        use_data_buffer=True,
        collect_hidden_states_from_old_logprob=True,
        sample_last_n_steps=20,
        allow_cross_step_hidden=case == "allow_cross_step",
        require_full_batch=case == "full_batch",
        **loss,
    )
    schedule = _ppo_schedule(algorithm, training)
    assert training["sample_last_n_steps"] == 20

    trainer = _trainer(algorithm, training)
    trainer.batch_size = 2
    trainer.use_data_buffer = True
    trainer.data_buffer = DataBuffer(store_hidden_states=False)
    for step in (4, 5):
        trainer.increment_rl_step(step)
        if step == 4 or case != "old_only":
            trainer.data_buffer.add_batch({"target_version": step})
    status = trainer.get_training_data_status(
        sample_last_n_steps=schedule.sample_last_n_steps,
        require_full_batch=schedule.require_full_batch,
    )
    assert status["min_sample_step"] == status["max_sample_step"] == 5
    assert status["trainable_samples"] == int(case != "old_only")
    assert status["trainable_batches"] == int(case in {"mixed", "allow_cross_step"})


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"dflash2_tv_loss_alpha": 0}, id="ce"),
        pytest.param({"dflash2_tv_loss_alpha": 0, "dflash2_lk_loss_alpha": 1}, id="lk"),
        pytest.param(
            {
                "dflash2_tv_loss_alpha": 0,
                "dflash2_selector_loss_type": "tv",
                "dflash2_selector_loss_weight": 0,
            },
            id="disabled-selector",
        ),
        pytest.param({"execution_strategy": "rollout_idle_worker"}, id="bubble"),
        pytest.param(
            {
                "collect_hidden_states_from_old_logprob": False,
                "collect_hidden_states_from_vllm": True,
            },
            id="vllm",
        ),
        pytest.param(
            {"collect_hidden_states_from_old_logprob": False}, id="other-source"
        ),
        pytest.param({"mode": "collect_only"}, id="collect-only"),
        pytest.param({"use_data_buffer": False}, id="no-buffer"),
    ],
)
def test_ppo_preserves_other_replay_windows(overrides):
    training = dict(
        use_data_buffer=True,
        collect_hidden_states_from_old_logprob=True,
        sample_last_n_steps=7,
        dflash2_tv_loss_alpha=1,
    )
    training.update(overrides)
    assert _ppo_schedule("DFLASH2", training).sample_last_n_steps == 7


@pytest.mark.parametrize("mode", ["sync", "colocate_async", "separate_async"])
@pytest.mark.parametrize("buffer", [False, True], ids=["direct", "buffer"])
@pytest.mark.parametrize(
    "algorithm,loss",
    [
        pytest.param("DFLASH", {"dflash_tv_loss_alpha": 1}, id="dflash"),
        pytest.param("DFLASH2", {"dflash2_tv_loss_alpha": 1}, id="dflash2"),
        pytest.param("DFLASH2", {"dflash2_selector_loss_type": "tv"}, id="selector"),
    ],
)
def test_v1_tv_requires_one_actor_update(mode, buffer, algorithm, loss):
    from verl_speco.trainer.v1.speco_mixin import SpecoV1Mixin

    class Harness(SpecoV1Mixin):
        def _speco_install_v1_standalone_publish_worker(self):
            pytest.fail("TV head mismatch must be rejected before worker setup")

    trainer = Harness()
    trainer.config = _v1_capture_config(mode, algorithm, loss)
    training = trainer.config.actor_rollout_ref.rollout.drafter.training
    training.use_data_buffer = buffer
    training.sample_last_n_steps = 0
    training.gradient_accumulation_steps = 1
    trainer._speco_validate_v1_training_config(trainer.config)
    trainer.config.trainer.v1[mode].parameter_sync_step = 2
    with pytest.raises(
        ValueError, match=rf"trainer\.v1\.{mode}\.parameter_sync_step=1"
    ):
        trainer._setup()


def _v1_capture_config(mode, algorithm, loss):
    from omegaconf import OmegaConf

    drafter = dict(
        enable=True,
        enable_drafter_training=True,
        speculative_algorithm=algorithm,
        training={"collect_hidden_states_from_old_logprob": True, **loss},
    )
    return OmegaConf.create(
        dict(
            actor_rollout_ref=dict(rollout=dict(name="vllm", drafter=drafter)),
            trainer=dict(v1={"trainer_mode": mode, mode: {"parameter_sync_step": 1}}),
            algorithm={},
        )
    )


@pytest.mark.parametrize("mode", ["sync", "colocate_async", "separate_async"])
@pytest.mark.parametrize(
    "algorithm,settings",
    [
        pytest.param("DFLASH", {}, id="ce"),
        pytest.param("DFLASH2", {"dflash2_lk_loss_alpha": 1}, id="lk"),
        pytest.param(
            "DFLASH2",
            {"dflash2_selector_loss_type": "tv", "dflash2_selector_loss_weight": 0},
            id="disabled",
        ),
        pytest.param("EAGLE3", {"dflash_tv_loss_alpha": 1}, id="other"),
        pytest.param(
            "DFLASH2",
            {"mode": "collect_only", "dflash2_tv_loss_alpha": 1},
            id="collect",
        ),
    ],
)
def test_v1_tv_preserves_local_updates(mode, algorithm, settings):
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    config = _v1_capture_config(mode, algorithm, settings)
    config.trainer.v1[mode].parameter_sync_step = 2
    validate_v1_training_config(config)


def test_v1_tv_preserves_versioned_rollout():
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    config = _v1_capture_config("sync", "DFLASH2", {"dflash2_tv_loss_alpha": 1})
    config.trainer.v1.sync.parameter_sync_step = 2
    training = config.actor_rollout_ref.rollout.drafter.training
    training.collect_hidden_states_from_old_logprob = False
    training.collect_hidden_states_from_vllm = True
    validate_v1_training_config(config)
