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


def test_final_checkpoint_uses_completed_epoch_name_even_between_intervals():
    import ast
    from pathlib import Path

    from verl_speco.trainer.scheduler.epoch_scheduler import epoch_checkpoint_due

    path = Path(__file__).resolve().parents[2] / "verl_speco/trainer/draft_training_loop.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    keywords = [
        keyword.value for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_save_standalone_checkpoint_across_ranks"
        for keyword in node.keywords if keyword.arg == "epoch"
    ]
    assert len(keywords) == 2
    keywords.sort(key=lambda value: value.lineno)
    for index, value in enumerate(keywords):
        code = compile(ast.Expression(value), str(path), "eval")
        context = {"save_interval_epochs": 2, "epoch_checkpoint_due": epoch_checkpoint_due,
                   "epoch_progress": {"epoch": 1, "epoch_batch": 4, "epoch_batches": 4}}
        assert eval(code, context) == (None if index == 0 else 1)
        context["epoch_progress"]["epoch"] = 2
        assert eval(code, context) == 2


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


def test_step_and_epoch_checkpoint_intervals_cannot_both_be_enabled():
    from omegaconf import OmegaConf
    from verl_speco.trainer.scheduler.epoch_pipeline import configure_epoch_pipeline

    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"drafter": {"training": {
        "num_epochs": 2, "save_interval_epochs": 1, "save_interval_steps": 100,
    }}}}})
    with pytest.raises(ValueError, match="save_interval_epochs and save_interval_steps"):
        configure_epoch_pipeline(None, config, [])
