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
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from omegaconf import OmegaConf  # noqa: E402

from verl_speco.trainer.base_trainer import DrafterBaseTrainer  # noqa: E402


def _trainer(
    actor_fsdp=None, training=None, actor_strategy="fsdp2"
) -> DrafterBaseTrainer:
    trainer = DrafterBaseTrainer.__new__(DrafterBaseTrainer)
    trainer.config = SimpleNamespace(
        actor=OmegaConf.create(
            {"fsdp_config": actor_fsdp or {}, "strategy": actor_strategy}
        ),
        rollout=SimpleNamespace(
            drafter=SimpleNamespace(training=OmegaConf.create(training or {}))
        ),
    )
    return trainer


def _fake_mesh(world_size: int = 4):
    return SimpleNamespace(
        size=lambda: world_size,
        mesh=torch.arange(world_size, dtype=torch.int64).reshape(1, world_size),
        device_type="cpu",
    )


def test_shard_size_from_actor_fsdp_config() -> None:
    trainer = _trainer(actor_fsdp={"fsdp_shard_size": 2})
    assert trainer._resolve_fsdp_shard_size() == 2


def test_shard_size_falls_back_to_drafter_training() -> None:
    trainer = _trainer(
        actor_fsdp={"fsdp_shard_size": None}, training={"fsdp_shard_size": 1}
    )
    assert trainer._resolve_fsdp_shard_size() == 1


def test_shard_size_defaults_to_none() -> None:
    assert _trainer()._resolve_fsdp_shard_size() is None
    assert (
        _trainer(actor_fsdp={"fsdp_shard_size": -1})._resolve_fsdp_shard_size() is None
    )


def test_standalone_default_replicates_but_preserves_explicit() -> None:
    from verl_speco.trainer.draft_training_loop import (
        _apply_standalone_fsdp_shard_default,
    )

    unset = OmegaConf.create(
        {"rollout": {"drafter": {"training": {"fsdp_shard_size": None}}}}
    )
    _apply_standalone_fsdp_shard_default(unset)
    assert unset.rollout.drafter.training.fsdp_shard_size == 1

    explicit = OmegaConf.create(
        {"rollout": {"drafter": {"training": {"fsdp_shard_size": 4}}}}
    )
    _apply_standalone_fsdp_shard_default(explicit)
    assert explicit.rollout.drafter.training.fsdp_shard_size == 4


def test_unset_or_full_shard_keeps_mesh() -> None:
    mesh = _fake_mesh(4)
    assert (
        _trainer(training={"fsdp_shard_size": None})._shard_sized_fsdp_mesh(mesh)
        is mesh
    )
    assert (
        _trainer(training={"fsdp_shard_size": 4})._shard_sized_fsdp_mesh(mesh) is mesh
    )


def test_non_divisible_shard_size_raises() -> None:
    trainer = _trainer(training={"fsdp_shard_size": 3})
    with pytest.raises(ValueError, match="must divide"):
        trainer._shard_sized_fsdp_mesh(_fake_mesh(4))


def test_matching_shard_size_reuses_training_process_groups() -> None:
    mesh = SimpleNamespace(
        size=lambda dim=None: 16 if dim is None else 4,
        mesh_dim_names=("dp", "sp"),
    )
    trainer = _trainer(training={"fsdp_shard_size": 4})
    assert trainer._shard_sized_fsdp_mesh(mesh) is mesh


def test_ddp_full_training_group_spans_full_mesh() -> None:
    sentinel = object()
    mesh = _fake_mesh(8)
    mesh.get_group = lambda: sentinel
    trainer = _trainer()
    trainer.training_device_mesh = mesh
    trainer.training_process_group = object()
    trainer.training_group_world_size = 4

    assert trainer._full_training_group() is sentinel
    assert trainer._full_training_world_size() == 8


def test_ddp_full_training_group_without_mesh() -> None:
    group = object()
    trainer = _trainer()
    trainer.training_device_mesh = None
    trainer.training_process_group = group
    trainer.training_group_world_size = 2

    assert trainer._full_training_group() is group
    assert trainer._full_training_world_size() == 2


def test_ddp_state_dict_avoids_fsdp2_helper(monkeypatch) -> None:
    import verl_speco.trainer.base_trainer as base_trainer

    trainer = _trainer()
    # Online DDP still has a non-null mesh; it must not be routed through FSDP2.
    trainer.training_device_mesh = object()
    inner = torch.nn.Linear(4, 4)
    trainer.model = SimpleNamespace(module=inner)
    monkeypatch.setattr(trainer, "_is_ddp_wrapped", lambda: True)

    def _fail(*args, **kwargs):
        raise AssertionError("DDP must not use get_fsdp_full_state_dict")

    monkeypatch.setattr(base_trainer, "get_fsdp_full_state_dict", _fail)

    full_state = trainer._get_full_model_state_dict()
    assert set(full_state) == set(inner.state_dict())
    assert set(trainer._get_full_export_state_dict()) == set(inner.state_dict())


def test_ddp_build_moves_model_before_wrapping_with_non_null_mesh(monkeypatch) -> None:
    import verl_speco.trainer.base_trainer as base_trainer

    trainer = _trainer(training={"strategy": "ddp"})
    trainer.config.rollout.drafter = OmegaConf.create({"training": {"strategy": "ddp"}})
    trainer.rollout_dp_rank = 0
    trainer._pending_target_lm_head_weight = None
    trainer.fsdp_device_mesh = object()
    trainer.runtime_device = torch.device("cpu")
    trainer.pad_token_id = 0
    model = torch.nn.Linear(2, 2)
    calls = []

    def move_to_device(device):
        calls.append(("move", device))
        return model

    def wrap_ddp(raw_model, **kwargs):
        assert raw_model is model
        calls.append(("wrap", kwargs["process_group"]))
        return raw_model

    group = object()
    trainer.backend = SimpleNamespace(
        model_type="dspark",
        build_model=lambda: (model, SimpleNamespace(pad_token_id=0)),
        setup_optimizer=lambda *args: object(),
        setup_scheduler=lambda *args: None,
    )
    monkeypatch.setattr(model, "to", move_to_device)
    monkeypatch.setattr(base_trainer.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(
        base_trainer.torch.nn.parallel, "DistributedDataParallel", wrap_ddp
    )
    monkeypatch.setattr(trainer, "_full_training_group", lambda: group)
    monkeypatch.setattr(trainer, "_full_training_world_size", lambda: 2)
    monkeypatch.setattr(
        trainer,
        "_prepare_training_config",
        lambda config: OmegaConf.create(
            {"resume_trainer_state_from_checkpoint": False}
        ),
    )
    monkeypatch.setattr(trainer, "_apply_pending_target_lm_head_weight", lambda: None)

    trainer._build_draft_model()

    assert calls == [("move", trainer.runtime_device), ("wrap", group)]
    assert trainer.model is model


def test_ddp_config_helpers_and_validation() -> None:
    from verl_speco.trainer.base_trainer import normalize_ddp_comm_dtype

    default_trainer = _trainer(training={"strategy": "ddp"})
    assert default_trainer._drafter_ddp_gradient_as_bucket_view() is True
    assert default_trainer._drafter_ddp_bucket_cap_mb() is None
    assert default_trainer._drafter_ddp_comm_dtype() == "fp32"

    custom = _trainer(
        training={
            "strategy": "ddp",
            "ddp_gradient_as_bucket_view": False,
            "ddp_bucket_cap_mb": 128,
            "ddp_comm_dtype": "BFloat16",
        }
    )
    assert custom._drafter_ddp_gradient_as_bucket_view() is False
    assert custom._drafter_ddp_bucket_cap_mb() == pytest.approx(128.0)
    assert custom._drafter_ddp_comm_dtype() == "bf16"

    assert normalize_ddp_comm_dtype(None) == "fp32"
    assert normalize_ddp_comm_dtype("float32") == "fp32"
    assert normalize_ddp_comm_dtype(" bf16 ") == "bf16"

    for bad_view in ("false", 1, 0):
        with pytest.raises(ValueError, match="ddp_gradient_as_bucket_view"):
            _trainer(
                training={"ddp_gradient_as_bucket_view": bad_view}
            )._drafter_ddp_gradient_as_bucket_view()

    for bad_cap in (0, -16, True, "128", float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ddp_bucket_cap_mb"):
            _trainer(
                training={"ddp_bucket_cap_mb": bad_cap}
            )._drafter_ddp_bucket_cap_mb()

    for bad_dtype in ("fp16", "int8", 16):
        with pytest.raises(ValueError, match="ddp_comm_dtype"):
            normalize_ddp_comm_dtype(bad_dtype)


@pytest.fixture
def ddp_build(monkeypatch):
    import verl_speco.trainer.base_trainer as base_trainer

    def _prepare_build(
        training_cfg: dict,
        *,
        world_size: int = 2,
        device="cpu",
        param_dtype=torch.float32,
    ):
        trainer = _trainer(training=training_cfg)
        trainer.config.rollout.drafter = OmegaConf.create({"training": training_cfg})
        trainer.rollout_dp_rank = 0
        trainer._pending_target_lm_head_weight = None
        trainer.fsdp_device_mesh = object()
        trainer.runtime_device = torch.device(device)
        trainer.pad_token_id = 0
        model = torch.nn.Linear(2, 2, dtype=param_dtype)
        if device != "cpu":
            monkeypatch.setattr(model, "to", lambda _device: model)
        wrap_ddp = Mock()
        group = object()
        trainer.backend = SimpleNamespace(
            model_type="dspark",
            build_model=lambda: (model, SimpleNamespace(pad_token_id=0)),
            setup_optimizer=lambda *args: object(),
            setup_scheduler=lambda *args: None,
        )
        monkeypatch.setattr(base_trainer.dist, "is_initialized", lambda: True)
        monkeypatch.setattr(
            base_trainer.torch.nn.parallel, "DistributedDataParallel", wrap_ddp
        )
        monkeypatch.setattr(trainer, "_full_training_group", lambda: group)
        monkeypatch.setattr(trainer, "_full_training_world_size", lambda: world_size)
        monkeypatch.setattr(
            trainer,
            "_prepare_training_config",
            lambda config: OmegaConf.create(
                {"resume_trainer_state_from_checkpoint": False}
            ),
        )
        monkeypatch.setattr(
            trainer, "_apply_pending_target_lm_head_weight", lambda: None
        )

        return trainer, model, wrap_ddp, group

    return _prepare_build


def test_ddp_build_passes_bucket_options_and_bf16_comm_hook(ddp_build) -> None:
    from verl_speco.trainer.base_trainer import ddp_bf16_allreduce_comm_hook

    trainer, model, wrap, _ = ddp_build({"strategy": "ddp"})
    trainer._build_draft_model()
    assert wrap.call_args.args == (model,)
    assert wrap.call_args.kwargs["gradient_as_bucket_view"] is True
    assert "bucket_cap_mb" not in wrap.call_args.kwargs
    wrap.return_value.register_comm_hook.assert_not_called()

    trainer, model, wrap, group = ddp_build(
        {
            "strategy": "ddp",
            "ddp_gradient_as_bucket_view": False,
            "ddp_bucket_cap_mb": 128,
            "ddp_comm_dtype": "bf16",
        }
    )
    trainer._build_draft_model()
    assert wrap.call_args.args == (model,)
    assert wrap.call_args.kwargs["gradient_as_bucket_view"] is False
    assert wrap.call_args.kwargs["bucket_cap_mb"] == pytest.approx(128.0)
    wrap.return_value.register_comm_hook.assert_called_once_with(
        state=group, hook=ddp_bf16_allreduce_comm_hook
    )

    # Invalid DDP config fails fast even when world_size == 1.
    trainer, _, _, _ = ddp_build(
        {"strategy": "ddp", "ddp_comm_dtype": "fp8"}, world_size=1
    )
    with pytest.raises(ValueError, match="ddp_comm_dtype"):
        trainer._build_draft_model()


@pytest.mark.parametrize(
    "backend, device, nccl_version, supported",
    [
        ("nccl", "cuda", (2, 9, 6), False),
        ("nccl", "cuda", None, False),
        ("nccl", "cuda", (), False),
        ("nccl", "cuda", (2, 10, 0), True),
        ("cuda:nccl,cpu:gloo", "cuda", (2, 9, 6), False),
        ("cuda:nccl,cpu:gloo", "cpu", (2, 9, 6), True),
        ("cuda:nccl,cpu:gloo", "xpu", (2, 9, 6), False),
        ("hccl", "cpu", None, True),
        ("gloo", "cpu", None, True),
        ("gloo", "cuda", None, True),
        ("xccl", "xpu", None, True),
        (None, "cuda", (2, 9, 6), False),
    ],
)
def test_ddp_bf16_hook_backend_guard(
    ddp_build, monkeypatch, backend, device, nccl_version, supported
) -> None:
    import verl_speco.trainer.base_trainer as base_trainer

    trainer, _, wrap, group = ddp_build(
        {"strategy": "ddp", "ddp_comm_dtype": "bf16"}, device=device
    )
    monkeypatch.setattr(base_trainer.dist, "get_backend", lambda _group: backend)
    monkeypatch.setattr(base_trainer.dist, "is_available", lambda: True)
    monkeypatch.setattr(
        base_trainer.dist, "is_nccl_available", lambda: nccl_version is not None
    )
    monkeypatch.setattr(
        base_trainer.dist, "all_reduce", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(torch.version, "cuda", "12.4")
    version = Mock(return_value=nccl_version)
    monkeypatch.setattr(torch.cuda.nccl, "version", version)

    if supported:
        trainer._build_draft_model()
        wrap.return_value.register_comm_hook.assert_called_once_with(
            state=group, hook=base_trainer.ddp_bf16_allreduce_comm_hook
        )
    else:
        with pytest.raises(TypeError, match=r"ddp_comm_dtype='bf16'.*NCCL >= 2\.10"):
            trainer._build_draft_model()
        wrap.assert_not_called()
        wrap.return_value.register_comm_hook.assert_not_called()
    if nccl_version is None or (supported and device == "cpu"):
        version.assert_not_called()


def test_ddp_bf16_nccl_requires_cuda_or_hip(monkeypatch) -> None:
    import verl_speco.trainer.base_trainer as base_trainer

    monkeypatch.setattr(base_trainer.dist, "get_backend", lambda _group: "nccl")
    monkeypatch.setattr(base_trainer.dist, "is_available", lambda: True)
    monkeypatch.setattr(base_trainer.dist, "is_nccl_available", lambda: True)
    monkeypatch.setattr(torch.cuda.nccl, "version", lambda: (2, 10, 0))
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(TypeError, match="CUDA=None, HIP=None"):
        base_trainer._validate_ddp_bf16_comm_hook_support(object())
    monkeypatch.setattr(torch.version, "hip", "6.0")
    base_trainer._validate_ddp_bf16_comm_hook_support(object())


def test_ddp_backend_falls_back_to_device_metadata(monkeypatch) -> None:
    import verl_speco.trainer.base_trainer as base_trainer

    monkeypatch.setattr(base_trainer.dist, "get_backend", Mock(side_effect=ValueError))
    device = torch.device("cuda")
    group = SimpleNamespace(
        _get_backend=Mock(return_value=SimpleNamespace(name=lambda: "gloo"))
    )
    assert base_trainer._resolve_ddp_group_backend(group, device) == "gloo"
    group._get_backend.assert_called_once_with(device)


def test_ddp_bf16_hook_rejects_trainable_fp16_before_wrapping(ddp_build) -> None:
    trainer, _, wrap, _ = ddp_build(
        {"strategy": "ddp", "ddp_comm_dtype": "bf16"}, param_dtype=torch.float16
    )
    with pytest.raises(
        ValueError, match="trainable FP16.*fp16 -> bf16 -> fp16.*ddp_comm_dtype='fp32'"
    ):
        trainer._build_draft_model()
    wrap.assert_not_called()
    wrap.return_value.register_comm_hook.assert_not_called()


def test_ddp_bf16_hook_ignores_frozen_fp16(ddp_build, caplog) -> None:
    from verl_speco.trainer.base_trainer import ddp_bf16_allreduce_comm_hook

    trainer, model, wrap, group = ddp_build(
        {"strategy": "ddp", "ddp_comm_dtype": "bf16"}
    )
    model.bias = torch.nn.Parameter(model.bias.half(), requires_grad=False)
    trainer._build_draft_model()
    wrap.return_value.register_comm_hook.assert_called_once_with(
        state=group, hook=ddp_bf16_allreduce_comm_hook
    )
    assert "non-fp32 trainable param" not in caplog.text


def test_ddp_bf16_hook_warns_for_trainable_bf16(ddp_build, caplog) -> None:
    import logging

    import verl_speco.trainer.base_trainer as base_trainer

    trainer, _, wrap, group = ddp_build(
        {"strategy": "ddp", "ddp_comm_dtype": "bf16"}, param_dtype=torch.bfloat16
    )
    with caplog.at_level(logging.WARNING, logger=base_trainer.logger.name):
        trainer._build_draft_model()
    wrap.return_value.register_comm_hook.assert_called_once_with(
        state=group, hook=base_trainer.ddp_bf16_allreduce_comm_hook
    )
    assert "non-fp32 trainable param" in caplog.text
    assert "no bandwidth savings" in caplog.text
    assert "no FP32 accumulation benefit from no_sync()" in caplog.text


def test_full_state_dict_uses_fsdp_when_distributed(monkeypatch) -> None:
    import verl_speco.trainer.base_trainer as base_trainer

    sentinel = {"weight": torch.zeros(1)}
    calls = []

    def _fake_fsdp(model, offload_to_cpu=True, rank0_only=True):
        calls.append((model, offload_to_cpu, rank0_only))
        return sentinel

    monkeypatch.setattr(base_trainer, "get_fsdp_full_state_dict", _fake_fsdp)
    monkeypatch.setattr(base_trainer.dist, "is_initialized", lambda: True)

    trainer = _trainer()
    trainer.training_device_mesh = object()
    trainer.model = torch.nn.Linear(2, 2)

    assert trainer._get_full_model_state_dict() is sentinel
    assert calls and calls[0][1:] == (True, True)


def test_drafter_strategy_prefers_drafter_specific_setting() -> None:
    trainer = _trainer(actor_strategy="fsdp2", training={"strategy": "ddp"})
    assert trainer._drafter_strategy() == "ddp"


def test_drafter_strategy_falls_back_to_actor_strategy() -> None:
    assert (
        _trainer(
            actor_strategy="veomni", training={"strategy": None}
        )._drafter_strategy()
        == "veomni"
    )
    assert _trainer(actor_strategy="fsdp2")._drafter_strategy() == "fsdp2"


def test_resolve_drafter_strategy_prefers_training() -> None:
    from verl_speco.trainer.base_trainer import resolve_drafter_strategy

    explicit = OmegaConf.create(
        {
            "actor": {"strategy": "fsdp2"},
            "rollout": {"drafter": {"training": {"strategy": "ddp"}}},
        }
    )
    assert resolve_drafter_strategy(explicit) == "ddp"

    inherited = OmegaConf.create(
        {
            "actor": {"strategy": "fsdp2"},
            "rollout": {"drafter": {"training": {}}},
        }
    )
    assert resolve_drafter_strategy(inherited) == "fsdp2"


def test_shard_size_prefers_drafter_over_actor() -> None:
    trainer = _trainer(
        actor_fsdp={"fsdp_shard_size": 2},
        training={"strategy": "fsdp2", "fsdp_shard_size": 4},
    )
    assert trainer._resolve_fsdp_shard_size() == 4


def test_npu_veomni_helpers_follow_drafter_strategy(monkeypatch) -> None:
    # A drafter using fsdp2/ddp must not inherit an actor-side veomni path.
    import verl_speco.trainer.base_trainer as base_trainer

    monkeypatch.setattr(base_trainer, "device_name", "npu")

    def _npu_trainer(strategy):
        trainer = _trainer(actor_strategy="veomni", training={"strategy": strategy})
        trainer.backend = SimpleNamespace(model_type="dspark")
        trainer.training_device_mesh = object()
        trainer.dp_group_world_size = 2
        trainer.park_hccl_after_drafter_training = True
        return trainer

    ddp = _npu_trainer("ddp")
    assert ddp._drafter_strategy() == "ddp"
    assert not ddp._use_flattened_drafter_fsdp_mesh()
    assert not ddp._use_blocking_npu_optimizer_offload()
    assert not ddp._should_park_drafter_hccl()

    veomni = _npu_trainer("veomni")
    assert veomni._use_flattened_drafter_fsdp_mesh()
    assert veomni._use_blocking_npu_optimizer_offload()
    assert veomni._should_park_drafter_hccl()
