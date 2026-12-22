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
"""Focused unit tests for basic Target-to-Drafter embedding synchronization."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from verl_speco.integration.rollout_publish import export_actor_embedding_weight
from verl_speco.specopd_config import validate_specopd_config
from verl_speco.trainer.base_trainer import DrafterBaseTrainer
from verl_speco.trainer.speco_ray_trainer import SpecoRayPPOTrainer
from verl_speco.trainer.target_embedding_sync import (
    TargetEmbeddingSyncConfig,
    _find_embedding_fsdp1_wrapper,
    actor_uses_lora,
    aggregate_embedding_sync_metrics,
    apply_target_embedding_weight,
    extract_actor_embedding_weight,
    parse_target_embedding_sync_config,
    plan_embedding_sync,
    validate_target_embedding_sync_actor_compatibility,
)
from verl_speco.utils.embedding_keys import (
    initialize_draft_embeddings,
    loaded_embedding_from_loading_info,
    should_preserve_checkpoint_embedding,
)
from verl_speco.workers.speco_worker import SpecoWorker


class _ToyDrafter(nn.Module):
    def __init__(self, vocab: int = 8, dim: int = 4, *, with_d2t: bool = False):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.embed_tokens.weight.requires_grad_(False)
        self.proj = nn.Linear(dim, dim, bias=False)
        if with_d2t:
            self.register_buffer("d2t", torch.zeros(vocab, dtype=torch.long))
            self.register_buffer("t2d", torch.zeros(vocab, dtype=torch.bool))


def test_config_planning_and_compatibility_guards():
    default = parse_target_embedding_sync_config({})
    assert default == TargetEmbeddingSyncConfig(enabled=False, interval=1)
    assert not default.should_sync(1)

    cfg = parse_target_embedding_sync_config(
        {"sync_target_embeddings": True, "sync_target_embeddings_interval": 3}
    )
    assert cfg.should_sync(None)
    assert not cfg.should_sync(0)
    assert not cfg.should_sync(2)
    assert cfg.should_sync(3)

    with pytest.raises(ValueError, match="sync_target_embeddings must be bool"):
        parse_target_embedding_sync_config({"sync_target_embeddings": "true"})
    with pytest.raises(ValueError, match="sync_target_embeddings_interval"):
        parse_target_embedding_sync_config({"sync_target_embeddings_interval": 0})
    with pytest.raises(ValueError, match="sync_target_embeddings_interval"):
        parse_target_embedding_sync_config({"sync_target_embeddings_interval": True})

    # Planning gates: disabled / frozen / not_launched / duplicate / interval / ready
    assert plan_embedding_sync(default, global_step=1).reason == "disabled"
    assert (
        plan_embedding_sync(cfg, global_step=3, drafter_frozen=True).reason == "frozen"
    )
    assert (
        plan_embedding_sync(cfg, global_step=3, launch=False).reason == "not_launched"
    )
    assert (
        plan_embedding_sync(cfg, global_step=3, last_synced_step=3).reason
        == "duplicate_step"
    )
    assert plan_embedding_sync(cfg, global_step=2).reason == "interval_gated"
    ready = plan_embedding_sync(cfg, global_step=3)
    assert ready.should_run and ready.reason == "ready"

    # LoRA detection (int, numeric string, adapter path, rejecting bool)
    assert actor_uses_lora({"model": {"lora_rank": 8}})
    assert actor_uses_lora({"actor_rollout_ref": {"model": {"lora_rank": "16"}}})
    assert actor_uses_lora({"model": {"lora_adapter_path": "/tmp/adapter"}})
    assert not actor_uses_lora({"model": {"lora_rank": False}})

    def _base_cfg(**overrides):
        base = {
            "trainer": {"use_v1": False},
            "actor_rollout_ref": {
                "model": {"lora_rank": 0, "lora_adapter_path": None},
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "sample_last_n_steps": 0,
                            "scheduler": {"execution": {"strategy": "sync"}},
                        }
                    }
                },
            },
        }
        return OmegaConf.merge(OmegaConf.create(base), OmegaConf.create(overrides))

    validate_target_embedding_sync_actor_compatibility(_base_cfg())

    with pytest.raises(ValueError, match="LoRA"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(actor_rollout_ref={"model": {"lora_rank": 8}})
        )
    with pytest.raises(ValueError, match="DSpark history replay"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {
                        "drafter": {
                            "speculative_algorithm": "DSPARK",
                            "training": {
                                "mode": "online",
                                "use_data_buffer": True,
                                "collect_hidden_states_from_old_logprob": True,
                                "sample_last_n_steps": 2,
                            },
                        }
                    }
                }
            )
        )
    with pytest.raises(ValueError, match="rollout_idle_worker"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {
                        "drafter": {
                            "training": {
                                "scheduler": {
                                    "execution": {"strategy": "rollout_idle_worker"}
                                }
                            }
                        }
                    }
                }
            )
        )
    # Legacy execution_strategy alias + offline mode + vLLM replay + string parameter_sync_step
    legacy_bubble_cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "execution_strategy": "rollout_idle_worker",
                        }
                    }
                }
            }
        }
    )
    with pytest.raises(ValueError, match="rollout_idle_worker"):
        validate_target_embedding_sync_actor_compatibility(legacy_bubble_cfg)
    with pytest.raises(ValueError, match="mode='online'"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {"drafter": {"training": {"mode": "offline"}}}
                }
            )
        )
    with pytest.raises(ValueError, match="multi-version vLLM rollout replay"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                actor_rollout_ref={
                    "rollout": {
                        "drafter": {
                            "training": {
                                "collect_hidden_states_from_vllm": True,
                                "use_data_buffer": True,
                            }
                        }
                    }
                }
            )
        )
    with pytest.raises(ValueError, match="V1 async"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                trainer={"use_v1": True, "v1": {"trainer_mode": "separate_async"}}
            )
        )
    with pytest.raises(ValueError, match="parameter_sync_step"):
        validate_target_embedding_sync_actor_compatibility(
            _base_cfg(
                trainer={
                    "use_v1": True,
                    "v1": {
                        "trainer_mode": "sync",
                        "sync": {"parameter_sync_step": "2"},
                    },
                }
            )
        )
    # V1 entry-point validator rejects unsupported embedding-sync combos fail-fast
    from verl_speco.trainer.v1.training_config import validate_v1_training_config

    v1_bad_cfg = OmegaConf.create(
        {
            "trainer": {
                "use_v1": True,
                "v1": {"trainer_mode": "sync", "sync": {"parameter_sync_step": 2}},
            },
            "algorithm": {"rollout_correction": {"bypass_mode": False}},
            "actor_rollout_ref": {
                "model": {"lora_rank": 0, "lora_adapter_path": None},
                "rollout": {
                    "name": "vllm",
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "training": {
                            "sync_target_embeddings": True,
                            "collect_hidden_states_from_old_logprob": True,
                            "collect_hidden_states_from_sgl": False,
                        },
                    },
                },
            },
        }
    )
    with pytest.raises(ValueError, match="parameter_sync_step"):
        validate_v1_training_config(v1_bad_cfg)
    # SpecOPD rejects sync_target_embeddings=True
    specopd_cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"lora_rank": 0, "lora_adapter_path": None},
                "rollout": {
                    "drafter": {
                        "enable": True,
                        "enable_drafter_training": True,
                        "speculative_algorithm": "DSPARK",
                        "training": {
                            "specopd": {"enable": True},
                            "sync_target_embeddings": True,
                            "target_lm_head_row_restricted_sync": False,
                            "collect_hidden_states_from_sgl": False,
                            "collect_hidden_states_from_old_logprob": False,
                        },
                    }
                },
            }
        }
    )
    with pytest.raises(ValueError, match="sync_target_embeddings"):
        validate_specopd_config(specopd_cfg)


def test_disabled_default_is_strict_zero_overhead_noop(monkeypatch):
    parse_calls = 0
    actor_calls = 0
    worker_calls = 0
    orig_parse = parse_target_embedding_sync_config

    def counted_parse(cfg):
        nonlocal parse_calls
        parse_calls += 1
        return orig_parse(cfg)

    monkeypatch.setattr(
        "verl_speco.trainer.target_embedding_sync.parse_target_embedding_sync_config",
        counted_parse,
    )

    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"drafter": {"training": {"sync_target_embeddings": False}}}
            }
        }
    )
    driver.global_steps = 1
    driver._speco_drafter_training_config = (
        lambda: driver.config.actor_rollout_ref.rollout.drafter.training
    )

    def fail_actor(_name):
        nonlocal actor_calls
        actor_calls += 1
        raise AssertionError("actor export must not be called when disabled")

    def fail_worker(*_a, **_kw):
        nonlocal worker_calls
        worker_calls += 1
        raise AssertionError("worker RPC must not be called when disabled")

    driver._speco_actor_rollout_method = fail_actor
    driver.speco_sync_target_embeddings_weight = fail_worker

    for _ in range(5):
        assert driver._speco_target_embedding_sync_enabled() is False
        assert driver._speco_sync_target_embeddings_weight() == {}

    assert parse_calls == 1
    assert actor_calls == 0
    assert worker_calls == 0

    # Trainer-side apply is also a pure no-op when nothing is staged.
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.model = _ToyDrafter()
    trainer._pending_target_embedding_weight = None
    assert trainer._apply_pending_target_embedding_weight() is None
    assert trainer.pop_target_embedding_sync_metrics() == {}


def test_fsdp1_multimodal_never_selects_non_text_embedding(monkeypatch):
    """Regression for P2-3: FSDP1 wrapper discovery must select text embed_tokens,
    never an earlier vision/positional nn.Embedding."""
    summoned: list[tuple[object, bool]] = []

    class _FakeFSDP(nn.Module):
        def __init__(self, inner: nn.Module, *, is_root: bool):
            super().__init__()
            self._fsdp_wrapped_module = inner
            self._is_root = is_root

        @classmethod
        @contextmanager
        def summon_full_params(cls, module, writeback=False, recurse=True):
            summoned.append((module, recurse))
            yield

    monkeypatch.setattr(torch.distributed.fsdp, "FullyShardedDataParallel", _FakeFSDP)

    class _TextBackbone(nn.Module):
        def __init__(self, embed_mod: nn.Module):
            super().__init__()
            self.embed_tokens = embed_mod

    class _MultimodalModel(nn.Module):
        def __init__(self, *, expose_getter: bool, wrap_text_embed: bool):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(16, 4), is_root=False)
            with torch.no_grad():
                self.vision_pos_embed._fsdp_wrapped_module.weight.fill_(99.0)
            text_emb = nn.Embedding(12, 4)
            with torch.no_grad():
                text_emb.weight.copy_(torch.arange(48, dtype=torch.float32).view(12, 4))
            self._text_emb_wrapped = (
                _FakeFSDP(text_emb, is_root=False) if wrap_text_embed else text_emb
            )
            self.model = _TextBackbone(self._text_emb_wrapped)
            self._expose_getter = expose_getter

        def get_input_embeddings(self):
            if not self._expose_getter:
                raise NotImplementedError
            return self.model.embed_tokens

    # 1) With get_input_embeddings() AND front-loaded vision_pos_embed FSDP unit
    vlm_getter = _MultimodalModel(expose_getter=True, wrap_text_embed=True)
    root_getter = _FakeFSDP(vlm_getter, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_getter)
    assert unit is vlm_getter.model.embed_tokens
    assert unit is not vlm_getter.vision_pos_embed
    assert recurse is False
    summoned.clear()
    _, extracted = extract_actor_embedding_weight(root_getter, rank=0)
    assert summoned == [(vlm_getter.model.embed_tokens, False)]
    torch.testing.assert_close(
        extracted, torch.arange(48, dtype=torch.float32).view(12, 4)
    )

    # 2) Without get_input_embeddings() — canonical path still skips vision_pos_embed
    vlm_path = _MultimodalModel(expose_getter=False, wrap_text_embed=True)
    root_path = _FakeFSDP(vlm_path, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_path)
    assert unit is vlm_path.model.embed_tokens
    assert unit is not vlm_path.vision_pos_embed
    assert recurse is False

    # 3) Text embed_tokens owned directly by root (unwrapped), vision_pos_embed wrapped:
    #    must select (root, False) to avoid materializing child transformer FSDP units,
    #    and NEVER select vision_pos_embed!
    vlm_root_owned = _MultimodalModel(expose_getter=True, wrap_text_embed=False)
    root_owned = _FakeFSDP(vlm_root_owned, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_owned)
    assert unit is root_owned and recurse is False

    # 4) Custom text embedding name (wte) + decoy aux.embed_tokens: get_input_embeddings() wins
    class _CustomGPTVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(16, 4), is_root=False)
            self.aux = nn.Module()
            self.aux.embed_tokens = nn.Embedding(16, 4)
            self.wte = _FakeFSDP(nn.Embedding(10, 4), is_root=False)
            with torch.no_grad():
                self.wte._fsdp_wrapped_module.weight.fill_(3.5)

        def get_input_embeddings(self):
            return self.wte

    gpt_vlm = _CustomGPTVLM()
    root_gpt = _FakeFSDP(gpt_vlm, is_root=True)
    unit, recurse = _find_embedding_fsdp1_wrapper(root_gpt)
    assert unit is gpt_vlm.wte and recurse is False
    _, extracted_wte = extract_actor_embedding_weight(root_gpt, rank=0)
    torch.testing.assert_close(extracted_wte, torch.full((10, 4), 3.5))
    # Unwrapped multimodal with TWO *.embed_tokens + get_input_embeddings(): must resolve unambiguously
    gpt_plain = _CustomGPTVLM()
    gpt_plain.wte = nn.Embedding(10, 4)
    with torch.no_grad():
        gpt_plain.wte.weight.fill_(4.25)
    resolved_name, resolved_w = extract_actor_embedding_weight(gpt_plain, rank=0)
    assert resolved_name == "wte.weight"
    torch.testing.assert_close(resolved_w, torch.full((10, 4), 4.25))

    # 5) Vision-only module (no text embed_tokens, no get_input_embeddings): must fail loudly
    class _VisionOnly(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_pos_embed = _FakeFSDP(nn.Embedding(16, 4), is_root=False)

    root_vision = _FakeFSDP(_VisionOnly(), is_root=True)
    assert _find_embedding_fsdp1_wrapper(root_vision) == (root_vision, True)
    with pytest.raises(ValueError, match="embed_tokens.weight"):
        extract_actor_embedding_weight(root_vision, rank=0)

    # 6) Uninitialized root (_is_root=False): must return (root, True)
    uninit_root = _FakeFSDP(vlm_getter, is_root=False)
    assert _find_embedding_fsdp1_wrapper(uninit_root) == (uninit_root, True)


def test_full_vocab_padded_d2t_reduced_vocab_and_resize_contracts():
    # 1) Full vocab exact sync + frozen guarantee
    drafter = _ToyDrafter(vocab=8, dim=4)
    src_full = torch.arange(32, dtype=torch.float32).view(8, 4)
    res = apply_target_embedding_weight(drafter, src_full, global_step=1)
    assert res["applied"] is True and res["padded_rows"] == 0
    assert drafter.embed_tokens.weight.requires_grad is False
    torch.testing.assert_close(drafter.embed_tokens.weight, src_full)

    # 2) Trainable-embedding backend rejected fail-fast
    with pytest.raises(ValueError, match="trains_draft_embeddings"):
        apply_target_embedding_weight(drafter, src_full, trains_draft_embeddings=True)

    # 3) TP-padded drafter vocab preserves trailing padding rows
    padded = _ToyDrafter(vocab=10, dim=4)
    with torch.no_grad():
        padded.embed_tokens.weight[8:].fill_(-5.0)
    res_pad = apply_target_embedding_weight(padded, src_full, global_step=2)
    assert res_pad["padded_rows"] == 2
    torch.testing.assert_close(padded.embed_tokens.weight[:8], src_full)
    torch.testing.assert_close(padded.embed_tokens.weight[8:], torch.full((2, 4), -5.0))

    # 4) Reduced draft vocab with non-monotonic d2t permutation + t2d consistency
    reduced = _ToyDrafter(vocab=4, dim=4)
    target_ids = torch.tensor([7, 2, 5, 0], dtype=torch.long)
    d2t = target_ids - torch.arange(4, dtype=torch.long)
    t2d = torch.zeros(8, dtype=torch.bool)
    t2d[target_ids] = True
    reduced.register_buffer("d2t", d2t)
    reduced.register_buffer("t2d", t2d)
    apply_target_embedding_weight(reduced, src_full, global_step=3)
    torch.testing.assert_close(reduced.embed_tokens.weight, src_full[target_ids])
    assert reduced.embed_tokens.weight.requires_grad is False

    # 5) t2d-only without d2t fails fast
    t2d_only = _ToyDrafter(vocab=4, dim=4)
    t2d_only.register_buffer("t2d", t2d)
    with pytest.raises(ValueError, match="without d2t"):
        apply_target_embedding_weight(t2d_only, src_full)

    # 6) Duplicate / out-of-range d2t fails fast
    bad_d2t = _ToyDrafter(vocab=4, dim=4)
    bad_d2t.register_buffer("d2t", torch.tensor([1, 0, -1, 0], dtype=torch.long))
    with pytest.raises(ValueError, match="duplicate"):
        apply_target_embedding_weight(bad_d2t, src_full)

    # 7) Unsharded in-place resize (no d2t/t2d) preserves nn.Embedding identity & rejects tied weight
    small = _ToyDrafter(vocab=4, dim=4)
    emb_obj = small.embed_tokens
    res_resize = apply_target_embedding_weight(small, src_full, global_step=4)
    assert small.embed_tokens is emb_obj
    assert res_resize["resized_from_rows"] == 4
    torch.testing.assert_close(small.embed_tokens.weight, src_full)

    tied = _ToyDrafter(vocab=4, dim=4)
    tied.lm_head = nn.Linear(4, 4, bias=False)
    tied.lm_head.weight = tied.embed_tokens.weight
    with pytest.raises(RuntimeError, match="tied embedding"):
        apply_target_embedding_weight(tied, src_full)


def test_unified_backend_embedding_helper_and_checkpoint_preservation(tmp_path: Path):
    assert loaded_embedding_from_loading_info({"missing_keys": ["fc.weight"]}) is True
    assert (
        loaded_embedding_from_loading_info({"missing_keys": ["embed_tokens.weight"]})
        is False
    )
    assert (
        loaded_embedding_from_loading_info(
            {"mismatched_keys": [("model.embed_tokens.weight", (8, 4), (10, 4))]}
        )
        is False
    )

    ext_dir = tmp_path / "external_ckpt"
    ext_dir.mkdir()
    speco_dir = tmp_path / "speco_ckpt"
    speco_dir.mkdir()
    (speco_dir / "metadata.json").write_text(json.dumps({"step": 3}), encoding="utf-8")

    # External checkpoint without metadata.json re-seeds from target and freezes
    assert not should_preserve_checkpoint_embedding(
        str(ext_dir), loaded_from_checkpoint=True
    )
    assert should_preserve_checkpoint_embedding(
        str(speco_dir), loaded_from_checkpoint=True
    )

    class _MockDraft:
        def __init__(self):
            self.loaded_paths: list[str] = []
            self.frozen = False

        def load_embedding(self, path: str):
            self.loaded_paths.append(path)

        def freeze_embedding(self):
            self.frozen = True

    # Frozen backend resuming SpeCo checkpoint preserves synced embedding & freezes
    b_speco = SimpleNamespace(trains_draft_embeddings=False)
    m_speco = _MockDraft()
    assert (
        initialize_draft_embeddings(
            b_speco,
            m_speco,
            target_model_path="/target",
            spec_model_path=str(speco_dir),
            loaded_from_checkpoint=True,
        )
        is True
    )
    assert b_speco._embedding_loaded_from_checkpoint_preserved is True
    assert m_speco.loaded_paths == [] and m_speco.frozen is True

    # Frozen backend loading external checkpoint re-seeds from target & freezes
    b_ext = SimpleNamespace(trains_draft_embeddings=False)
    m_ext = _MockDraft()
    assert (
        initialize_draft_embeddings(
            b_ext,
            m_ext,
            target_model_path="/target",
            spec_model_path=str(ext_dir),
            loaded_from_checkpoint=True,
        )
        is False
    )
    assert m_ext.loaded_paths == ["/target"] and m_ext.frozen is True

    # Trainable backend (P-EAGLE) preserves fine-tuned embedding & does NOT freeze
    b_peagle = SimpleNamespace(trains_draft_embeddings=True)
    m_peagle = _MockDraft()
    assert (
        initialize_draft_embeddings(
            b_peagle,
            m_peagle,
            target_model_path="/target",
            spec_model_path=str(ext_dir),
            loaded_from_checkpoint=True,
        )
        is True
    )
    assert m_peagle.loaded_paths == [] and m_peagle.frozen is False

    # _is_frozen_publish_param excludes embed_tokens for frozen drafters, allows P-EAGLE
    tr_frozen = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    tr_frozen.backend = SimpleNamespace(
        trains_draft_embeddings=False, model_type="dflash"
    )
    tr_frozen._frozen_param_names = {"model.embed_tokens.weight"}
    assert tr_frozen._is_frozen_publish_param("embed_tokens.weight") is True
    assert tr_frozen._is_frozen_publish_param("model.embed_tokens.weight") is True
    assert tr_frozen._is_frozen_publish_param("fc.weight") is False

    tr_peagle = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    tr_peagle.backend = SimpleNamespace(
        trains_draft_embeddings=True, model_type="peagle"
    )
    tr_peagle._frozen_param_names = set()
    assert tr_peagle._is_frozen_publish_param("model.embed_tokens.weight") is False


def test_worker_rpc_driver_sync_dedup_cold_start_and_metrics():
    # Aggregation deduplicates per worker_id, ignores non-owning skips, counts failures
    agg = aggregate_embedding_sync_metrics(
        [
            {
                "worker_id": "0",
                "accepted": True,
                "applied": True,
                "l2_diff": 2.0,
                "max_abs_diff": 0.5,
                "global_step": 4,
            },
            {"worker_id": "0", "accepted": False, "applied": False, "reason": "stale"},
            {
                "worker_id": "1",
                "accepted": False,
                "applied": False,
                "reason": "not_in_training_group",
            },
        ],
        expected_workers=("0",),
    )
    assert agg["drafter/embed_synced"] == 1
    assert agg["drafter/embed_sync_n_acked"] == 1
    assert agg["drafter/embed_sync_n_failed"] == 0
    assert agg["drafter/embed_sync_applied_version"] == 4

    partial = aggregate_embedding_sync_metrics(
        [{"worker_id": "0", "accepted": True, "applied": True}],
        expected_workers=("0", "1"),
    )
    assert partial["drafter/embed_synced"] == 0
    assert partial["drafter/embed_sync_n_failed"] == 1

    # Cold-start staging (model is None) -> apply on activation -> pop metrics once
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.backend = SimpleNamespace(trains_draft_embeddings=False)
    trainer.model = None
    trainer._pending_target_embedding_weight = None
    trainer._pending_target_embedding_weight_step = None
    trainer._applied_target_embedding_weight_step = None
    trainer._has_ever_applied_target_embedding = False
    trainer._last_target_embedding_sync_metrics = {}

    w1 = torch.ones((6, 4), dtype=torch.float32) * 2.0
    stage_res = trainer.sync_target_embeddings_weight(w1, global_step=2)
    assert stage_res["accepted"] is True and stage_res["pending"] is True

    # Cold-start build keeps pending (clear_pending=False); rebuild clears pending
    trainer._reset_target_embedding_apply_markers(clear_pending=False)
    assert trainer._pending_target_embedding_weight is not None
    trainer.model = _ToyDrafter(vocab=6, dim=4)
    apply_res = trainer._apply_pending_target_embedding_weight(
        record_for_training_rpc=True
    )
    assert apply_res is not None and apply_res["applied"] is True
    assert trainer._applied_target_embedding_weight_step == 2
    torch.testing.assert_close(trainer.model.embed_tokens.weight, w1)
    popped = trainer.pop_target_embedding_sync_metrics()
    assert popped["drafter/embed_applied"] == 1
    assert popped["drafter/embed_sync_applied_version"] == 2
    assert trainer.pop_target_embedding_sync_metrics() == {}

    # Checkpoint trainer_state restoration
    trainer._reset_target_embedding_apply_markers(
        checkpoint_trainer_state={"applied_target_embedding_weight_step": 7},
        clear_pending=True,
    )
    assert trainer._applied_target_embedding_weight_step == 7
    assert trainer._has_ever_applied_target_embedding is True

    # Worker RPC routes payload and respects target_worker_ids
    worker = SpecoWorker.__new__(SpecoWorker)
    worker._rank = 0
    worker.replica_rank = 0
    worker.enable_drafter = True
    worker.in_drafter_train_group = True
    worker.is_drafter_group_leader = True
    worker.trainer = trainer
    skip_ack = worker.sync_target_embeddings_weight(
        {"weight": w1, "target_worker_ids": ("1",)}, global_step=3
    )
    assert skip_ack["reason"] == "not_target_worker"
    ok_ack = worker.sync_target_embeddings_weight(
        {"weight": w1 * 3.0, "name": "model.embed_tokens.weight"}, global_step=3
    )
    assert ok_ack["accepted"] is True and ok_ack["applied"] is True
    torch.testing.assert_close(trainer.model.embed_tokens.weight, w1 * 3.0)

    # Driver synchronous dedup + interval=2
    driver = SpecoRayPPOTrainer.__new__(SpecoRayPPOTrainer)
    driver.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "drafter": {
                        "training": {
                            "sync_target_embeddings": True,
                            "sync_target_embeddings_interval": 2,
                        }
                    }
                }
            }
        }
    )
    driver._speco_drafter_training_config = (
        lambda: driver.config.actor_rollout_ref.rollout.drafter.training
    )
    driver._ray_get_if_needed = lambda x: x
    driver._first_non_null = lambda seq: next((i for i in seq if i is not None), None)
    export_calls = 0

    def fake_export():
        nonlocal export_calls
        export_calls += 1
        return [{"name": "model.embed_tokens.weight", "weight": w1 * 4.0}]

    driver._speco_actor_rollout_method = lambda _name: fake_export
    driver.speco_sync_target_embeddings_weight = lambda payload, global_step=None: [
        worker.sync_target_embeddings_weight(payload, global_step=global_step)
    ]
    driver.global_steps = 1
    assert driver._speco_sync_target_embeddings_weight()["drafter/embed_skipped"] == 1
    driver.global_steps = 2
    assert driver._speco_sync_target_embeddings_weight()["drafter/embed_synced"] == 1
    # Same step dedup: no second export
    dup = driver._speco_sync_target_embeddings_weight()
    assert dup["drafter/embed_sync_skipped_duplicate"] == 1
    assert export_calls == 1
    # Replay of older target version fails closed
    driver.global_steps = 4
    old_plan = SimpleNamespace(
        launch=True, target_worker_ids=None, required_target_version=2
    )
    with pytest.raises(ValueError, match="replaying older target versions"):
        driver._speco_sync_target_embeddings_weight(old_plan)
    # Empty actor export records failure (not silent skip)
    driver._speco_actor_rollout_method = lambda _name: lambda: [None]
    empty_res = driver._speco_sync_target_embeddings_weight()
    assert empty_res["drafter/embed_sync_n_failed"] == 1
    assert empty_res["drafter/embed_skipped"] == 0


def test_export_actor_embedding_weight_strategies(monkeypatch):
    # 1) Non-actor worker returns None
    assert export_actor_embedding_weight(SimpleNamespace(_is_actor=False)) is None

    # 2) Megatron engine path: rank 0 extracts embed_tokens, rank 1 drains PP generator
    emb = torch.ones((6, 4), dtype=torch.float32) * 5.0
    drained = False

    def make_gen():
        nonlocal drained
        yield ("lm_head.weight", torch.zeros((6, 4)))
        yield ("model.embed_tokens.weight", emb)
        drained = True

    megatron_cfg = OmegaConf.create({"actor": {"strategy": "megatron"}})
    worker_r0 = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=megatron_cfg,
        actor=SimpleNamespace(
            engine=SimpleNamespace(
                get_per_tensor_param=lambda **_kw: (make_gen(), None)
            )
        ),
    )
    snap0 = export_actor_embedding_weight(worker_r0)
    assert snap0 is not None and snap0["export_strategy"] == "engine_full_param"
    torch.testing.assert_close(snap0["weight"], emb)

    drained = False
    worker_r1 = SimpleNamespace(
        _is_actor=True,
        rank=1,
        config=megatron_cfg,
        actor=SimpleNamespace(
            engine=SimpleNamespace(
                get_per_tensor_param=lambda **_kw: (make_gen(), None)
            )
        ),
    )
    assert export_actor_embedding_weight(worker_r1) is None
    assert drained is True

    # 3) VeOmni direct path restores CPU offload in finally
    events: list[str] = []
    fake_veomni = SimpleNamespace(
        load_veomni_model_to_gpu=lambda _m: events.append("load"),
        offload_veomni_model_to_cpu=lambda _m: events.append("offload"),
    )
    monkeypatch.setitem(sys.modules, "verl.workers.engine.veomni.utils", fake_veomni)
    veomni_mod = _ToyDrafter(vocab=6, dim=4)
    veomni_worker = SimpleNamespace(
        _is_actor=True,
        rank=0,
        config=OmegaConf.create({"actor": {"strategy": "veomni"}}),
        actor=SimpleNamespace(
            engine=SimpleNamespace(module=veomni_mod, _is_offload_param=True)
        ),
    )
    veomni_snap = export_actor_embedding_weight(veomni_worker)
    assert veomni_snap is not None and veomni_snap["export_strategy"] == "veomni_direct"
    assert events == ["load", "offload"]
