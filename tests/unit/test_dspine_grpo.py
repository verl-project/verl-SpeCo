# Copyright 2026 The verl-SpeCo contributors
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
"""Exercise the overrides used by the DSpine GRPO recipe."""

from pathlib import Path
import runpy
import shlex
import sys
from types import SimpleNamespace

import pytest

from verl_speco.dspine_config import validate_dspine_grpo

omegaconf = pytest.importorskip("omegaconf")
OmegaConf = omegaconf.OmegaConf
ROOT = Path(__file__).resolve().parents[2]
RECIPE = runpy.run_path(str(ROOT / "examples/dspine/grpo.py"))
DRAFT = "actor_rollout_ref.rollout.drafter"


def arguments(arm, steps=None, *, smoke=False):
    return RECIPE["arguments"](
        arm,
        steps=steps,
        smoke=smoke,
        model="/qwen",
        draft=None if arm == "target" else "/dspine",
        train="/data/train.parquet",
        test="/data/test.parquet",
        output="/output/" + arm,
    )


def config(arm, steps=None, *, smoke=False):
    common, specific = arguments(arm, steps, smoke=smoke)
    cfg = OmegaConf.load(ROOT / "verl_speco/config/speco_base.yaml")
    return OmegaConf.merge(
        cfg, OmegaConf.from_dotlist([a.lstrip("+") for a in common + specific])
    )


@pytest.mark.parametrize(
    "steps,smoke,count,interval,frequency",
    [
        (None, True, 2, 1, -1),
        (None, False, 100, 5, 20),
        (20, False, 20, 5, 20),
        (45, False, 45, 5, 20),
    ],
)
def test_matched_grpo_runs(steps, smoke, count, interval, frequency):
    shared, _ = arguments("target", steps, smoke=smoke)
    for arm in ("target", "fixed", "cotrain"):
        common, extra = arguments(arm, steps, smoke=smoke)
        assert common == shared
        keys = [arg.lstrip("+").split("=", 1)[0] for arg in common + extra]
        assert len(set(keys)) == len(keys)
        cfg = config(arm, steps, smoke=smoke)
        actor = cfg.actor_rollout_ref.actor
        r = cfg.actor_rollout_ref.rollout
        assert cfg.trainer.total_training_steps == count
        assert cfg.trainer.save_freq == cfg.trainer.test_freq == frequency
        assert not cfg.trainer.val_before_train and not cfg.trainer.use_v1
        assert cfg.trainer.resume_mode == "disable"
        assert cfg.trainer.n_gpus_per_node == 4 and r.tensor_model_parallel_size == 1
        assert cfg.data.train_batch_size == 32 and r.n == 5
        assert cfg.data.seed == actor.data_loader_seed == actor.fsdp_config.seed == 42
        assert (
            cfg.data.max_prompt_length,
            cfg.data.max_response_length,
            r.max_model_len,
        ) == (512, 8192, 8704)
        assert r.max_num_batched_tokens == 16384 and r.max_num_seqs == 4
        assert r.gpu_memory_utilization == 0.4 and r.temperature == r.top_p == 1
        assert r.val_kwargs.n == 1 and not r.val_kwargs.do_sample
        assert r.val_kwargs.temperature == 0.0
        assert actor.optim.lr == 1e-6 and actor.ppo_mini_batch_size == 16
        assert actor.use_kl_loss and actor.kl_loss_coef == 0.001
        assert actor.use_dynamic_bsz and actor.ppo_max_token_len_per_gpu == 8704
        assert r.drafter.enable == (arm != "target")
        assert r.drafter.enable_drafter_training == (arm == "cotrain")
        if arm != "target":
            validate_dspine_grpo(cfg)
            assert r.drafter.model_path == "/dspine"
        if arm == "cotrain":
            t = r.drafter.training
            assert not t.resume_trainer_state_from_checkpoint
            assert t.get("dspine_bridge_only", False) is False
            assert t.lr == 1e-5 and t.lr_warmup_steps == 0
            assert t.dflash_num_anchors == 32 and t.dspine_anchor_chunk == 0
            assert (
                t.dflash_max_window
                == t.hidden_state_window_tokens_per_sample
                == t.hidden_state_window_min_rows
                == 512
            )
            assert t.training_interval_steps == t.collect_interval_steps == interval
            assert t.step == 20 and t.batch_size_per_gpu == 4
            assert t.dspine_schedule_steps == 400 and t.publish_interval_steps == 1
            assert not t.publish_async and not t.use_data_buffer


def test_step_budget_changes_only_grpo_length():
    for arm in ("target", "fixed", "cotrain"):
        full, extra = arguments(arm)
        prefix, short_extra = arguments(arm, 20)
        assert extra == short_extra
        assert set(full) ^ set(prefix) == {
            "trainer.total_training_steps=100",
            "trainer.total_training_steps=20",
        }


def test_online_resume_override_keeps_standalone_default():
    base = OmegaConf.load(ROOT / "verl_speco/config/speco_base.yaml")
    assert "dspine_bridge_only" not in base.actor_rollout_ref.rollout.drafter.training
    assert (
        base.actor_rollout_ref.rollout.drafter.training.resume_trainer_state_from_checkpoint
        is True
    )
    assert not config(
        "cotrain"
    ).actor_rollout_ref.rollout.drafter.training.resume_trainer_state_from_checkpoint


@pytest.mark.parametrize("anchors,chunk", [(2, None), (8, 0), (32, 32), (64, None)])
def test_single_forward_anchor_counts(anchors, chunk):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.dflash_num_anchors = anchors
    training.dspine_anchor_chunk = chunk
    validate_dspine_grpo(cfg)


@pytest.mark.parametrize("batch,updates,interval", [(1, 1, 1), (4, 20, 1), (4, 20, 5)])
def test_train_only_on_current_collection_step(batch, updates, interval):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.batch_size_per_gpu = batch
    training.step = updates
    training.collect_interval_steps = training.training_interval_steps = interval
    validate_dspine_grpo(cfg)
    training.collect_interval_steps += 1
    with pytest.raises(ValueError, match="collect_interval_steps"):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("trainer.use_v1", True),
        ("trainer.resume_mode", "auto"),
        ("trainer.total_training_steps", 4),
        (f"{DRAFT}.training.resume_trainer_state_from_checkpoint", True),
        ("trainer.nnodes", 2),
        ("trainer.nnodes", True),
        ("speco.runtime.weight_update_mode", "native"),
        ("speco.runtime.weight_update_mode", "auto"),
        ("actor_rollout_ref.rollout.tensor_model_parallel_size", 2),
        ("actor_rollout_ref.rollout.enforce_eager", False),
        (f"{DRAFT}.training.dspine_bridge_only", True),
        (f"{DRAFT}.training.hidden_state_window_tokens_per_sample", 0),
        (f"{DRAFT}.training.hidden_state_window_tokens_per_sample", True),
        (f"{DRAFT}.training.hidden_state_window_tokens_per_sample", 1.5),
        (f"{DRAFT}.training.dflash_num_anchors", 0),
        (f"{DRAFT}.training.dflash_num_anchors", True),
        (f"{DRAFT}.training.dflash_num_anchors", 1.0),
        (f"{DRAFT}.training.dspine_anchor_chunk", False),
        (f"{DRAFT}.training.dspine_anchor_chunk", 1),
        (f"{DRAFT}.training.dspine_anchor_chunk", -1),
        (f"{DRAFT}.training.fsdp_shard_size", 1),
        (f"{DRAFT}.training.batch_size_per_gpu", 0),
        (f"{DRAFT}.training.step", 0),
        (f"{DRAFT}.training.collect_interval_steps", True),
        (f"{DRAFT}.training.training_interval_steps", True),
        (f"{DRAFT}.training.training_interval_steps", 0),
        (f"{DRAFT}.training.publish_interval_steps", 5),
        (f"{DRAFT}.training.step", True),
        (f"{DRAFT}.training.step", 1.0),
        (f"{DRAFT}.training.publish_async", 0),
        (f"{DRAFT}.training.batch_size_per_gpu", 1.0),
        (f"{DRAFT}.training.dflash_block_size", 16.0),
        (f"{DRAFT}.training.gradient_accumulation_steps", True),
        (f"{DRAFT}.training.dspine_schedule_steps", None),
        (f"{DRAFT}.training.dspine_schedule_steps", 0),
        (f"{DRAFT}.training.dspine_schedule_steps", True),
        (f"{DRAFT}.training.dspine_schedule_steps", 2.5),
        (f"{DRAFT}.training.gradient_accumulation_steps", 2),
        (f"{DRAFT}.training.adaptive_schedule.enable", True),
        (f"{DRAFT}.training.publish_param_name_patterns", ["bridge"]),
        (f"{DRAFT}.training.publish_dtype", "fp32"),
        (f"{DRAFT}.training.dflash_loss_mode", "restricted_ce"),
        ("algorithm.adv_estimator", "gae"),
        ("actor_rollout_ref.model.lora.rank", 4),
        ("actor_rollout_ref.actor.strategy", "fsdp"),
        ("actor_rollout_ref.rollout.name", "sglang"),
        (f"{DRAFT}.training.publish_async", True),
        (f"{DRAFT}.training.collect_hidden_states_from_old_logprob", False),
        (f"{DRAFT}.training.scheduler.execution.strategy", "rollout_idle_worker"),
        (f"{DRAFT}.training.draft_update_flush_before", False),
        (f"{DRAFT}.training.target_lm_head_row_restricted_sync", True),
        (f"{DRAFT}.training.use_data_buffer", True),
        (f"{DRAFT}.training.drafter_opd.enable", True),
        (f"{DRAFT}.training.specopd.enable", True),
        (f"{DRAFT}.training.publish_trainable_only_export", True),
    ],
)
def test_reject_incompatible_run_before_ray(key, value):
    cfg = config("cotrain")
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match="DSpine"):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize("bypass", [True, 1, "false"])
def test_only_online_dspine_requires_old_logprob_forward(bypass):
    cfg = config("cotrain")
    cfg.algorithm.rollout_correction = {"bypass_mode": bypass}
    with pytest.raises(ValueError, match="algorithm.rollout_correction.bypass_mode"):
        validate_dspine_grpo(cfg)
    fixed = config("fixed")
    fixed.algorithm.rollout_correction = {"bypass_mode": True}
    validate_dspine_grpo(fixed)


@pytest.mark.parametrize("correction", [None, {}, {"bypass_mode": False}])
def test_old_logprob_forward_enabled(correction):
    cfg = config("cotrain")
    cfg.algorithm.rollout_correction = correction
    validate_dspine_grpo(cfg)


@pytest.mark.parametrize("mode", [None, False, "off", "opd", "specopd", "rar"])
def test_rollout_feedback_with_null_legacy_defaults(mode):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.drafter_opd.enable = training.specopd.enable = None
    training.rollout_feedback = {"mode": mode, "capture": True}
    if mode in ("opd", "specopd", "rar"):
        with pytest.raises(ValueError, match="rollout_feedback.mode=off"):
            validate_dspine_grpo(cfg)
    else:
        validate_dspine_grpo(cfg)


def test_shared_feedback_resolver_propagates_conflicts(monkeypatch):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.rollout_feedback = {"mode": "off"}
    training.specopd.enable = True

    def resolve(value):
        assert value is training
        raise ValueError("Conflicting specopd.enable and rollout_feedback.mode")

    monkeypatch.setitem(
        sys.modules,
        "verl_speco.rollout_feedback_config",
        SimpleNamespace(resolve_rollout_feedback_config=resolve),
    )
    with pytest.raises(ValueError, match="Conflicting specopd.enable"):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize(
    "path",
    [
        "actor_rollout_ref",
        "actor_rollout_ref.rollout",
        DRAFT,
        f"{DRAFT}.rollout",
        "trainer",
        "algorithm",
        "actor_rollout_ref.model",
        "actor_rollout_ref.actor",
        "speco.runtime",
        f"{DRAFT}.training",
    ],
)
def test_missing_section_reports_full_path(path):
    cfg = config("cotrain")
    parent, _, key = path.rpartition(".")
    section = OmegaConf.select(cfg, parent) if parent else cfg
    del section[key]
    with pytest.raises(ValueError, match="DSpine requires") as exc:
        validate_dspine_grpo(cfg)
    assert path in str(exc.value)


@pytest.mark.parametrize("invalid", [None, "???", 1, []])
def test_invalid_drafter_section_reports_full_path(invalid):
    cfg = config("cotrain")
    cfg.actor_rollout_ref.rollout.drafter = invalid
    with pytest.raises(ValueError, match="DSpine requires") as exc:
        validate_dspine_grpo(cfg)
    assert DRAFT in str(exc.value)


def test_missing_drafter_in_plain_dict():
    with pytest.raises(ValueError, match="DSpine requires") as exc:
        validate_dspine_grpo({"actor_rollout_ref": {"rollout": {}}})
    assert DRAFT in str(exc.value)


@pytest.mark.parametrize("arm", ["fixed", "cotrain"])
@pytest.mark.parametrize(
    "section", ["training", "training.drafter_opd", "training.specopd"]
)
def test_null_parent_reports_full_path(arm, section):
    cfg = config(arm)
    path = f"{DRAFT}.{section}"
    OmegaConf.update(cfg, path, None)
    with pytest.raises(ValueError) as exc:
        validate_dspine_grpo(cfg)
    assert path in str(exc.value)


def test_fixed_does_not_require_training_but_rejects_v1_only():
    cfg = config("fixed")
    del cfg.actor_rollout_ref.rollout.drafter.training
    del cfg.actor_rollout_ref.actor
    validate_dspine_grpo(cfg)
    with pytest.raises(ValueError, match="legacy"):
        validate_dspine_grpo(cfg, v1_only=True)


@pytest.mark.parametrize("arm", ["fixed", "cotrain"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("actor_rollout_ref.rollout.tensor_model_parallel_size", True),
        ("actor_rollout_ref.rollout.enforce_eager", "false"),
        ("actor_rollout_ref.model.lora_rank", 4),
        (f"{DRAFT}.enable_drafter_training", 0),
        (f"{DRAFT}.rollout.spec_verify_tokens", 15.0),
        (f"{DRAFT}.rollout.spec_steps", 2),
    ],
)
def test_both_paths_reject_incompatible_rollout(arm, key, value):
    cfg = config(arm)
    OmegaConf.update(cfg, key, value)
    with pytest.raises(ValueError, match="DSpine"):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize("steps", [True, 20.0, 0, -1, 4])
def test_reject_invalid_online_length(steps):
    with pytest.raises(ValueError, match="steps"):
        arguments("cotrain", steps)


@pytest.mark.parametrize(
    "arm,flags,steps",
    [
        ("cotrain", ["--smoke"], 2),
        ("target", ["--steps", "20"], 20),
        ("fixed", [], 100),
    ],
)
def test_cli_dry_run(monkeypatch, capsys, arm, flags, steps):
    args = [
        "grpo.py",
        arm,
        "--model",
        "/actor",
        "--train",
        "/train",
        "--test",
        "/test",
        "--output",
        "/out",
        "--dry-run",
    ]
    if arm != "target":
        args += ["--draft", "/draft"]
    monkeypatch.setattr(sys, "argv", args + flags)
    RECIPE["main"]()
    command = shlex.split(capsys.readouterr().out)
    assert command[:3] == [sys.executable, "-m", "verl_speco.main"]
    assert f"trainer.total_training_steps={steps}" in command
    assert "actor_rollout_ref.rollout.max_num_batched_tokens=16384" in command
    assert "trainer.use_v1=false" in command


def test_smoke_and_steps_are_exclusive(monkeypatch):
    args = [
        "grpo.py",
        "cotrain",
        "--model",
        "/actor",
        "--draft",
        "/draft",
        "--train",
        "/train",
        "--test",
        "/test",
        "--output",
        "/out",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--smoke", "--steps", "20"])
    with pytest.raises(SystemExit) as exc:
        RECIPE["main"]()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "key,value",
    [("collect_hidden_states_from_old_logprob", True), ("publish_interval_steps", 1)],
)
def test_fixed_rejects_online_training_options(key, value):
    cfg = config("fixed")
    OmegaConf.update(cfg, f"{DRAFT}.training.{key}", value)
    with pytest.raises(ValueError, match=key):
        validate_dspine_grpo(cfg)


def test_online_shm_cannot_be_disabled_in_driver_or_ray(monkeypatch):
    name = "VERL_SPECO_VLLM_DRAFT_UPDATE_USE_SHM"
    cfg = config("cotrain")
    monkeypatch.setenv(name, " OFF ")
    with pytest.raises(ValueError, match=name):
        validate_dspine_grpo(cfg)
    validate_dspine_grpo(config("fixed"))
    monkeypatch.setenv(name, "yes")
    validate_dspine_grpo(cfg)
    OmegaConf.update(
        cfg, f"ray_kwargs.ray_init.runtime_env.env_vars.{name}", "0", force_add=True
    )
    with pytest.raises(ValueError, match=name):
        validate_dspine_grpo(cfg)


@pytest.mark.parametrize("timeout", [None, 1, 300, 0, -1, False, 2.5, 301])
def test_online_ack_timeout_respects_socket_limit(timeout):
    cfg = config("cotrain")
    training = cfg.actor_rollout_ref.rollout.drafter.training
    training.draft_update_shm_ack_timeout_s = timeout
    if timeout in (None, 1, 300):
        validate_dspine_grpo(cfg)
    else:
        with pytest.raises(ValueError, match="draft_update_shm_ack_timeout_s"):
            validate_dspine_grpo(cfg)


def test_runtime_preflight_does_not_import_npu_plugin(monkeypatch, tmp_path):
    from importlib import invalidate_caches
    from types import SimpleNamespace

    from verl_speco import dspine_config

    spec = SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr(
        dspine_config, "util", SimpleNamespace(find_spec=lambda _: spec)
    )
    monkeypatch.setattr(dspine_config.metadata, "version", lambda _: "0.11.2")
    with pytest.raises(ValueError, match="pause/resume"):
        dspine_config.validate_dspine_runtime(online=True)
    for package, name in (("models", "dspine"), ("spec_decode", "dspine_proposer")):
        with pytest.raises(RuntimeError, match=f"vllm_ascend.{package}.{name}"):
            dspine_config.validate_dspine_runtime(online=False)
        (tmp_path / package).mkdir()
        (tmp_path / package / f"{name}.py").write_text("raise AssertionError")
        invalidate_caches()
    dspine_config.validate_dspine_runtime(online=False)
    monkeypatch.setattr(dspine_config.metadata, "version", lambda _: "0.12.0")
    dspine_config.validate_dspine_runtime(online=True)
    monkeypatch.setattr(dspine_config.metadata, "version", lambda _: "unknown")
    with pytest.raises(RuntimeError, match="vLLM"):
        dspine_config.validate_dspine_runtime(online=True)


def test_worker_requires_both_dspine_loader_methods(monkeypatch):
    from verl_speco.integration.ascend_dspine_update import ascend_dspine_types

    class Draft:
        pass

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.models.dspine",
        SimpleNamespace(DSpineQwen3ForCausalLM=Draft),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.spec_decode.dspine_proposer",
        SimpleNamespace(AscendDSpineProposer=object),
    )
    for method in ("load_weights", "build_dspine_serial_tables"):
        with pytest.raises(TypeError, match=method):
            ascend_dspine_types()
        setattr(Draft, method, lambda self: None)
    assert ascend_dspine_types() == (Draft, object)
