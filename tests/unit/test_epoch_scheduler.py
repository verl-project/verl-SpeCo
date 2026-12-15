# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
import pytest


def test_shared_training_loop_uses_completed_epoch_progress_for_saving():
    import ast
    from pathlib import Path

    from verl_speco.trainer.scheduler.epoch_scheduler import epoch_checkpoint_due

    source = (
        Path(__file__).resolve().parents[2]
        / "verl_speco/trainer/draft_training_loop.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    condition = next(
        node.test
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "epoch_checkpoint_due"
            for n in ast.walk(node.test)
        )
    )
    code = compile(ast.Expression(condition), str(source), "eval")
    context = {
        "save_interval": 0,
        "optimizer_step": 7,
        "save_interval_epochs": 1,
        "epoch_checkpoint_due": epoch_checkpoint_due,
        "epoch_progress": {"epoch": 1, "epoch_batch": 3, "epoch_batches": 4},
    }
    assert not eval(code, context)
    context["epoch_progress"]["epoch_batch"] = 4
    assert eval(code, context)
    context["save_interval_epochs"] = 0
    assert not eval(code, context)
    context.update(save_interval=7, epoch_progress=None)
    assert eval(code, context)


@pytest.mark.parametrize("interval", [1, -1, True])
def test_epoch_checkpoint_configuration_rejected_outside_epoch_mode(interval):
    from omegaconf import OmegaConf

    from verl_speco.trainer.scheduler.epoch_pipeline import configure_epoch_pipeline

    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"drafter": {"training": {"save_interval_epochs": interval}}}
            }
        }
    )
    with pytest.raises(ValueError, match="save_interval_epochs"):
        configure_epoch_pipeline(None, config, [])
