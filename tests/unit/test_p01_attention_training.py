# SPDX-License-Identifier: Apache-2.0
"""Exercise actual scratch construction, training, saving and resumed updates."""

from tools.validate_draft_attention_training import run


def test_local_teacher_training_matrix(tmp_path):
    report = run(tmp_path / "training", steps=8)
    assert len(report["cases"]) == 12
    assert report["speculators_imports"] == []
    assert {case["algorithm"] for case in report["cases"]} == {"dflash", "dspark"}
    for case in report["cases"]:
        assert case["loss"][-1] < case["loss"][0]
        assert case["resume_next_step_exact"]
        assert case["reload_logits_max_error"] == 0.0
        assert not case["runtime_export"]["inference_verified"]
