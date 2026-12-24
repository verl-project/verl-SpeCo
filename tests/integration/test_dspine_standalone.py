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
"""File-store training, exact resume and BF16 model reload with a tiny Qwen3 target."""

import json
from contextlib import closing
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verl")
from hydra import compose, initialize_config_dir
from safetensors.torch import load_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save
from transformers import Qwen3Config, Qwen3ForCausalLM

from examples.dspine.check_features import check_sample
from tests.unit.test_dspine_model import _training_wrapper, make_tiny_draft
from verl_speco.models.dspine import DSpineConfig, DSpineDraftModel
from verl_speco.models.dspine.__main__ import capture_layer_ids
from verl_speco.models.dspine.checkpoint import (
    check_resume_source,
    dspine_runtime_state,
    export_dspine_checkpoint,
    load_dspine_checkpoint,
)
from verl_speco.trainer.draft_training_loop import run_standalone_draft_training
from verl_speco.trainer.feature_store import (
    DraftReplaySample,
    VllmSafetensorsFeatureStore,
)
from verl_speco.trainer.standalone_resume import model_cache_content_sha256
from verl_speco.trainer.target_feature_replay import (
    FeatureContract,
    dspine_target_content_sha256,
    dspine_target_fingerprint,
    feature_from_vllm_payload,
)


@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize(
    "store,source",
    [
        ("tq", "online"),
        ("ray_reference", "online"),
        ("tq", "saved_hidden"),
        ("ray_reference", "saved_hidden"),
        ("vllm_safetensors", "saved_hidden"),
    ],
)
def test_unsupported_sources_fail_before_distributed_init(
    monkeypatch, store, source, accumulation
):
    import asyncio
    from omegaconf import OmegaConf
    from verl_speco.trainer import draft_training_loop as loop

    drafter = {
        "speculative_algorithm": "DSPINE",
        "training": {
            "feature_store": {"type": store},
            "gradient_accumulation_steps": accumulation,
        },
    }
    cfg = OmegaConf.create({
        "actor_rollout_ref": {"rollout": {"drafter": drafter}},
        "speco": {"draft_training": {"data_source": source}},
    })
    monkeypatch.setattr(loop, "_init_distributed", lambda: pytest.fail("too late"))
    with pytest.raises(ValueError, match="DSpine.*vllm_safetensors"):
        asyncio.run(loop._run_standalone_draft_training_async(cfg, scheduled_commands=object()))


def _write_training_inputs(root, *, portable=False):
    torch.manual_seed(743)
    target = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=24,
            hidden_size=12,
            num_attention_heads=3,
            num_key_value_heads=1,
            head_dim=4,
            num_hidden_layers=5,
            intermediate_size=20,
            max_position_embeddings=64,
        )
    ).eval()
    target.save_pretrained(root / "target")
    draft = _training_wrapper(make_tiny_draft()).draft_model
    draft.save_pretrained(
        root / "initial", state_dict=dspine_runtime_state(draft.state_dict())
    )
    contract = FeatureContract(
        "DSPINE",
        [1, 3],
        "dflash_aux_plus_last",
        torch.bfloat16,
        str(root / "target"),
        None,
        "unit",
        target_config_sha256=dspine_target_fingerprint(root / "target"),
        target_model_cache_sha256=(
            model_cache_content_sha256(root / "target")
            if portable
            else dspine_target_content_sha256(root / "target")
        ),
        target_num_hidden_layers=5,
        vllm_aux_hidden_state_layer_ids=[2, 4],
    )
    # vLLM exports the last residual before HF's final RMSNorm.
    residuals = []

    def capture_last(_module, _args, output):
        residuals.append(output[0] if isinstance(output, tuple) else output)

    tolerances = SimpleNamespace(device="cpu", min_cosine=0.99, max_relative_l2=0.10)
    with (
        closing(VllmSafetensorsFeatureStore(root / "features")) as store,
        torch.no_grad(),
    ):
        for index in range(9):
            length = 5 + index % 4
            ids = torch.randint(0, 22, (length,))
            positions = torch.arange(length)
            request = DraftReplaySample(
                input_ids=ids,
                loss_mask=(positions > 0).float(),
                attention_mask=torch.ones_like(ids),
                position_ids=positions,
                feature_positions=positions,
                draft_position_ids=positions,
                algorithm="DSPINE",
                metadata={"sample_id": str(index)},
            )
            with target.model.layers[-1].register_forward_hook(capture_last):
                output = target.model(
                    ids[None], output_hidden_states=True, use_cache=False
                )
            hidden = torch.stack(
                [
                    output.hidden_states[2][0],
                    output.hidden_states[4][0],
                    residuals.pop()[0],
                ],
                dim=1,
            )
            sample = feature_from_vllm_payload(
                {"token_ids": ids, "hidden_states": hidden},
                request,
                contract,
                final_norm=target.model.norm,
            )
            (key,) = store.write_many([sample])
            if index < 2:
                check_sample(store.read(key), request, target.model, [1, 3], tolerances)


def _train(root, run, source, steps, horizon=100, *, target, portable):
    drafter = "actor_rollout_ref.rollout.drafter"
    training = f"{drafter}.training"
    config_dir = Path(__file__).resolve().parents[2] / "verl_speco/config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(
            config_name="draft_trainer",
            overrides=[
                f"actor_rollout_ref.model.path={target}",
                *(
                    [
                        f"{training}.target_model_cache_content_identity=true",
                        f"{training}.target_model_logical_id=tiny-qwen3",
                    ]
                    if portable
                    else []
                ),
                f"{drafter}.model_path={source}",
                f"{drafter}.checkpoint_path={root / run}",
                f"{drafter}.speculative_algorithm=DSPINE",
                f"{training}.strategy=ddp",
                f"{training}.dflash_block_size=4",
                f"{training}.dflash_num_anchors=2",
                f"{training}.dspine_schedule_steps={horizon}",
                f"{training}.deterministic_step_rng=true",
                f"{training}.gradient_accumulation_steps=2",
                f"{training}.batch_size_per_gpu=2",
                f"{training}.max_steps={steps}",
                f"{training}.save_interval_steps=1",
                f"{training}.feature_store.type=vllm_safetensors",
                f"{training}.feature_store.path={root / 'features'}",
                f"{training}.feature_store.shuffle=false",
                f"{training}.feature_store.on_error=raise",
                "trainer.logger=[]",
            ],
        )
    assert run_standalone_draft_training(cfg)["optimizer_steps_total"] == steps


def _optimizer_state(checkpoint, output):
    manifest = json.loads((checkpoint / "metadata.json").read_text())["optimizer"]
    dcp_to_torch_save(checkpoint / manifest["path"], output)
    return torch.load(output, weights_only=True)


@pytest.mark.parametrize("portable", [False, True], ids=["default", "full-cache"])
def test_file_training_resume_and_bf16_reload(tmp_path, monkeypatch, portable):
    from verl.utils import device
    from verl_speco.trainer import base_trainer, draft_training_loop

    # Pin verl's device plugin to CPU. The model, optimizer, loader and checkpoint path are real.
    for module in (base_trainer, draft_training_loop, device):
        monkeypatch.setattr(module, "get_torch_device", lambda: torch.cpu)
    for module in (draft_training_loop, device):
        monkeypatch.setattr(module, "get_device_name", lambda: "cpu")
    for module in (base_trainer, device):
        monkeypatch.setattr(module, "get_device_id", lambda: 0)
    monkeypatch.setattr(base_trainer, "device_name", "cpu")
    root = tmp_path.resolve()
    _write_training_inputs(root, portable=portable)
    target = root / "target"
    assert capture_layer_ids(target, root / "initial") == [2, 4, 5]
    train = partial(_train, root, target=target, portable=portable)
    train("continuous", root / "initial", 2)
    train("restart", root / "initial", 1)
    # The original mount no longer exists, even for the saved feature rows.
    target = target.rename(root / "new-mount")
    train = partial(_train, root, target=target, portable=portable)
    first_step = root / "restart/draft_step_1"
    interrupted = root / "restart/draft_step_2"
    interrupted.mkdir()
    (interrupted / "metadata.json").write_text('{"step": 2, "complete": false}')
    check_resume_source(root / "restart", first_step)
    with pytest.raises(ValueError, match="training plan changed"):
        train("restart", first_step, 2, horizon=200)
    train("restart", first_step, 2)

    direct, resumed = (
        root / name / "draft_step_2" for name in ("continuous", "restart")
    )
    weights = load_file(resumed / "model.safetensors")
    torch.testing.assert_close(
        load_file(direct / "model.safetensors"), weights, rtol=0, atol=0
    )
    direct_state, resumed_state = (
        json.loads((path / "metadata.json").read_text())["trainer_state"]
        for path in (direct, resumed)
    )
    assert direct_state == resumed_state
    cursors = [
        json.loads((path / "standalone_resume.json").read_text())["data_progress"]
        for path in (direct, resumed)
    ]
    assert cursors[0] == cursors[1]
    assert cursors[1]["batch_index"] == 4
    direct_optimizer = _optimizer_state(direct, root / "direct.pt")
    resumed_optimizer = _optimizer_state(resumed, root / "resumed.pt")
    # The manifest includes string-valued parameter names along with tensors.
    direct_leaves, direct_tree = torch.utils._pytree.tree_flatten(direct_optimizer)
    resumed_leaves, resumed_tree = torch.utils._pytree.tree_flatten(resumed_optimizer)
    assert direct_tree == resumed_tree
    for left, right in zip(direct_leaves, resumed_leaves, strict=True):
        if torch.is_tensor(left):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        else:
            assert left == right

    serving = root / "serving"
    export_dspine_checkpoint(resumed, serving)
    fresh = DSpineDraftModel(DSpineConfig.from_pretrained(serving))
    load_dspine_checkpoint(fresh, serving)
    torch.testing.assert_close(
        fresh.fc.weight,
        weights["fc.weight"].bfloat16().to(fresh.fc.weight.dtype),
        rtol=0,
        atol=0,
    )
