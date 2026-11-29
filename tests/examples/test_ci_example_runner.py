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

import functools
import os
import shlex
import subprocess
import shutil
import tempfile
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
RUNNER = ROOT / "ci" / "run_example_test.sh"


@pytest.mark.parametrize("missing", [False, True])
def test_npu_model_preparation_stages_complete_pinned_snapshots(tmp_path, missing):
    from ci.prepare_npu_models import complete, prepare
    source = tmp_path / "cached"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"weights")
    pinned = tmp_path / "models--deepseek-ai--dspark_qwen3_8b_block7" / "snapshots" / ("a" * 40)
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        return str(source)
    staged = prepare(pinned if missing else source, tmp_path / "staged", download=download)
    assert complete(staged) and not (staged / "model.safetensors").is_symlink()
    assert (staged / "model.safetensors").read_bytes() == b"weights"
    assert bool(calls) is missing
    if missing:
        assert calls[0]["revision"] == "a" * 40
        assert calls[0]["repo_id"] == "deepseek-ai/dspark_qwen3_8b_block7"
    (staged / "model.safetensors").write_bytes(b"")
    assert not complete(staged)
    with pytest.raises(ValueError, match="Missing or incomplete local model"):
        prepare(staged, tmp_path / "invalid", download=download)


@pytest.mark.parametrize("status,attempts", [(503, 3), (429, 3), (401, 1), (404, 1)])
def test_npu_model_download_retries_only_transient_http_errors(monkeypatch, status, attempts):
    from types import SimpleNamespace

    from ci.prepare_npu_models import _download_snapshot

    error = RuntimeError("download failed")
    error.response = SimpleNamespace(status_code=status)
    calls, delays = [], []
    monkeypatch.setattr("ci.prepare_npu_models.time.sleep", delays.append)

    def download(**options):
        calls.append(options)
        raise error

    with pytest.raises(RuntimeError, match="download failed"):
        _download_snapshot(download, repo_id="org/model", revision="a" * 40)
    assert len(calls) == attempts
    assert delays == ([15, 30] if attempts == 3 else [])
    if attempts == 3:
        calls.clear()

        def recovered(**options):
            calls.append(options)
            if len(calls) == 1:
                raise error
            return "snapshot"

        assert _download_snapshot(recovered, repo_id="org/model", revision="a" * 40) == "snapshot"
        assert len(calls) == 2


def test_npu_download_uses_metadata_and_pins_all_file_requests(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from ci.prepare_npu_models import _fetch_snapshot

    revision = "a" * 40
    filenames = ["nested/tokenizer.json", "config.json", "model.safetensors"]
    info = SimpleNamespace(sha=revision, siblings=[SimpleNamespace(rfilename=name) for name in filenames])
    metadata_calls, file_calls = [], []

    def model_info(repo_id, **options):
        metadata_calls.append((repo_id, options))
        return info

    def download(**options):
        file_calls.append(options)
        return str(tmp_path / options["filename"])

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=model_info), hf_hub_download=download,
    ))
    assert _fetch_snapshot("org/model", revision) == tmp_path
    assert metadata_calls == [("org/model", {"revision": revision})]
    assert {call["filename"] for call in file_calls} == set(filenames)
    assert all(call["revision"] == revision and call["repo_id"] == "org/model" for call in file_calls)
    info.sha = "b" * 40
    with pytest.raises(ValueError, match="requested revision"):
        _fetch_snapshot("org/model", revision)
    assert len(file_calls) == len(filenames)


def _workflow(name: str) -> dict:
    path = WORKFLOWS / name
    assert path.is_file(), f"missing workflow: {name}"
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _workflow_source(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


@functools.lru_cache(maxsize=None)
def _require_working_bash() -> str:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    probe = subprocess.run([bash, "--version"], capture_output=True)
    if probe.returncode != 0:
        pytest.skip("bash is present but not usable in this environment")
    return bash


def _bash_path(path: Path, bash: str) -> str:
    if os.name != "nt":
        return str(path)
    if "system32" in bash.lower():
        drive = path.drive.rstrip(":").lower()
        rest = path.relative_to(path.anchor).as_posix()
        return f"/mnt/{drive}/{rest}"
    return path.as_posix()


@functools.lru_cache(maxsize=None)
def _runner_script() -> str:
    return "\n".join(RUNNER.read_text(encoding="utf-8").splitlines()) + "\n"


def test_ci_layers_match_required_shape() -> None:
    rollout_workflows = {
        "npu_vllm_unit_tests.yml",
    }
    expected = rollout_workflows | {
        "cpu_unit_tests.yml",
        "gpu_drafter_training_smoke.yml",
        "examples_e2e_manual.yml",
        "pr_e2e_comments.yml",
    }

    assert expected <= {path.name for path in WORKFLOWS.glob("*.yml")}
    assert "pull_request" in _workflow("cpu_unit_tests.yml")["on"]

    manual_hardware_workflows = {
        "gpu_drafter_training_smoke.yml",
        "examples_e2e_manual.yml",
    }
    for workflow_name in manual_hardware_workflows:
        triggers = _workflow(workflow_name)["on"]
        assert set(triggers) == {"workflow_dispatch"}

    npu_vllm_triggers = _workflow("npu_vllm_unit_tests.yml")["on"]
    assert set(npu_vllm_triggers) == {
        "pull_request",
        "push",
        "workflow_dispatch",
    }


def test_cpu_unit_workflow_is_lightweight_pr_gate() -> None:
    source = _workflow_source("cpu_unit_tests.yml")

    assert "PYTHONPATH:" in source
    assert "VERL_SPECO_UPSTREAM_ROOT:" in source
    assert "REQUIRED_VERL.txt" in source
    assert "pip install -e ." not in source
    assert "uv pip install --system -e ." not in source
    assert "python -m compileall verl_speco" in source
    assert 'find examples -type f -name "*.sh"' in source
    assert "xargs -0 -r bash -n" in source
    assert "tests/compat" in source
    assert "tests/config" in source
    assert "tests/examples" in source
    assert "tests/integration" in source
    unit_job = _workflow("cpu_unit_tests.yml")["jobs"]["unit-tests"]
    unit_run = next(
        step["run"] for step in unit_job["steps"] if "pytest" in step.get("run", "")
    )
    assert "tests/unit" in shlex.split(unit_run)
    assert "tests/integration" in shlex.split(unit_run)
    assert not any(arg.startswith("tests/unit/") for arg in shlex.split(unit_run))
    assert "requirements-unit.txt" in source
    assert "tests/ci" not in source


def test_torch_unit_dependencies_include_v1_stateful_dataloader() -> None:
    requirements = (ROOT / "ci" / "requirements-unit.txt").read_text()
    assert {
        "torchdata",
        "codetiming",
        "orjson",
        "einops",
        "cachetools",
        "fastapi",
        "uvicorn",
    } <= set(requirements.splitlines())


def test_v1_contracts_retain_a_torch_cpu_gate_after_upstream_ci_reorganization() -> (
    None
):
    steps = _workflow("cpu_unit_tests.yml")["jobs"]["unit-tests"]["steps"]
    assert any("ci/requirements-unit.txt" in step.get("run", "") for step in steps)
    assert any("tests/v1" in step.get("run", "") for step in steps)


def test_gpu_and_npu_workflows_run_examples_on_self_hosted_runners() -> None:
    for workflow_name, accelerator, backend, expected_drafters in (
        (
            "npu_vllm_unit_tests.yml",
            "npu",
            "vllm",
            {"eagle3", "dflash", "dspark"},
        ),
    ):
        source = _workflow_source(workflow_name)
        workflow = _workflow(workflow_name)
        assert "ci/run_example_test.sh" in source
        assert f"bash ci/run_example_test.sh {accelerator} {backend}" in source
        if workflow_name == "npu_vllm_unit_tests.yml":
            assert "SPECO_DEFAULT_MODEL_ROOT" not in source
            assert "SPECO_DEFAULT_DATA_ROOT" not in source
            assert "/root/.cache/huggingface/hub" in source
            assert "dapo-math-17k.parquet" in source
            assert "aime-2024.parquet" in source
        else:
            assert "SPECO_DEFAULT_MODEL_ROOT" in source
            assert "SPECO_DEFAULT_DATA_ROOT" in source
            assert "/home/runner/models" in source
            assert "/home/runner/models/hf_data" in source
        assert "SPECO_TARGET_MODEL" in source
        assert "SPECO_EAGLE3_DRAFT_MODEL" in source
        assert "SPECO_DFLASH_DRAFT_MODEL" in source
        if backend == "vllm" and accelerator == "npu":
            assert "SPECO_DSPARK_DRAFT_MODEL" in source
            assert {
                entry["drafter"]
                for entry in workflow["jobs"]["example"]["strategy"]["matrix"][
                    "include"
                ]
            } == expected_drafters
            assert {
                (entry["drafter"], entry["enable_training"])
                for entry in workflow["jobs"]["example"]["strategy"]["matrix"][
                    "include"
                ]
            } == {
                ("eagle3", "true"),
                ("dflash", "true"),
                ("dspark", "true"),
            }
            assert {
                (entry["drafter"], entry["disable_eagle3_torch_compile"])
                for entry in workflow["jobs"]["example"]["strategy"]["matrix"][
                    "include"
                ]
            } == {
                ("eagle3", "true"),
                ("dflash", "false"),
                ("dspark", "false"),
            }
            assert workflow["jobs"]["example"]["container"]["image"] == (
                "swr.cn-north-4.myhuaweicloud.com/"
                "mindspeed/verl0.8.0_vllm_910b_speco:v1"
            )
            assert (
                workflow["jobs"]["example"]["container"]["options"] == "--shm-size 16g"
            )
            assert "repository: verl-project/verl" in source
            assert "ref: release/v0.8.0" in source
            assert "python -m pip install --no-deps -e upstream-verl" in source
            assert "python -m pip install --no-deps -e ." in source
            assert "expected verl 0.8.0 base version" in source
            assert "verl_speco imported from" in source
            assert workflow["jobs"]["example"]["env"]["HF_ENDPOINT"] == (
                "https://hf-mirror.com"
            )
            assert (
                workflow["jobs"]["example"]["env"]["HF_HUB_ENABLE_HF_TRANSFER"] == "0"
            )
            assert "find /root/.cache/huggingface/hub" in source
            assert "Verify model paths" in source
            assert "Missing target model directory" in source
            assert (
                "SPECO_DEFAULT_ACCELERATOR_COUNT: ${{ vars.SPECO_ACCELERATOR_COUNT || '8' }}"
                in source
            )
            assert (
                "SPECO_TOTAL_TRAINING_STEPS: ${{ vars.SPECO_TOTAL_TRAINING_STEPS }}"
                in source
            )
            assert (
                "SPECO_MAX_RESPONSE_LENGTH: ${{ vars.SPECO_MAX_RESPONSE_LENGTH }}"
                in source
            )
            assert (
                "SPECO_TRAIN_BATCH_SIZE: ${{ vars.SPECO_TRAIN_BATCH_SIZE }}" in source
            )
            assert (
                "SPECO_TRAIN_MAX_SAMPLES: ${{ vars.SPECO_TRAIN_MAX_SAMPLES }}" in source
            )
            assert "SPECO_VAL_MAX_SAMPLES: ${{ vars.SPECO_VAL_MAX_SAMPLES }}" in source
            assert (
                "SPECO_PPO_MINI_BATCH_SIZE: ${{ vars.SPECO_PPO_MINI_BATCH_SIZE }}"
                in source
            )
            assert "matrix.enable_training" in source
            assert "SPECO_EAGLE3_DISABLE_TORCH_COMPILE" in source
        assert "SPECO_ACCELERATOR_COUNT" in source
        assert "SPECO_TENSOR_PARALLEL_SIZE" in source
        assert "SPECO_SEQUENCE_PARALLEL_SIZE" in source
        assert "SPECO_ENABLE_TRAINING" in source
        assert "SPECO_EXTRA_HYDRA_ARGS" in source
        for drafter in expected_drafters:
            assert drafter in source
        for job in workflow["jobs"].values():
            labels = set(job["runs-on"])
            if accelerator == "npu":
                assert labels == {"linux-aarch64-a2-8"}
            else:
                assert "self-hosted" in labels
                assert "gpu" in labels

        if accelerator == "npu":
            assert "linux-aarch64-a2-8" in source
            assert "linux-aarch64-a2-4" not in source


def test_gpu_drafter_training_smoke_covers_standalone_backends() -> None:
    workflow_name = "gpu_drafter_training_smoke.yml"
    source = _workflow_source(workflow_name)
    workflow = _workflow(workflow_name)
    matrix = workflow["jobs"]["smoke"]["strategy"]["matrix"]["include"]

    assert {
        (entry["name"], entry["script"], entry["algorithm"]) for entry in matrix
    } == {
        (
            "EAGLE-1",
            "tests/special_standalone/eagle1_gpu_smoke.py",
            "EAGLE1",
        ),
        (
            "EAGLE-2",
            "tests/special_standalone/eagle1_gpu_smoke.py",
            "EAGLE2",
        ),
        (
            "Domino",
            "tests/special_standalone/domino_gpu_smoke.py",
            "",
        ),
        (
            "P-EAGLE",
            "tests/special_standalone/peagle_gpu_smoke.py",
            "",
        ),
    }
    for entry in matrix:
        assert (ROOT / entry["script"]).is_file()

    assert set(workflow["jobs"]["smoke"]["runs-on"]) == {
        "self-hosted",
        "linux",
        "x64",
        "gpu",
    }
    assert "SPECO_TRAINING_SMOKE_TARGET_MODEL" in source
    assert "SPECO_TRAINING_SMOKE_STEPS" in source
    assert "SPECO_TRAINING_SMOKE_LR" in source
    assert "python -m pip install --no-deps -e ." in source


def test_example_runner_shell_syntax_is_valid() -> None:
    bash = _require_working_bash()
    subprocess.run(
        [bash, "-n", "-s"], input=_runner_script().encode("utf-8"), check=True
    )


def test_example_runner_covers_gpu_and_npu_backend_matrix() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "gpu/vllm/eagle3" in source
    assert "gpu/vllm/dflash" in source
    assert "gpu/vllm/dspark" in source
    assert "gpu/sglang/eagle3" in source
    assert "gpu/sglang/dflash" in source
    assert "npu/vllm/eagle3" in source
    assert "npu/vllm/dflash" in source
    assert "npu/vllm/dspark" in source
    assert "npu/sglang/eagle3" in source
    assert "npu/sglang/dflash" in source
    assert "examples/run_qwen3-8b_drafter_eagle3_vllm.sh" in source
    assert "examples/run_qwen3-8b_drafter_eagle3_sglang.sh" in source
    assert "examples/run_qwen3-8b_drafter_eagle3_vllm_npu.sh" in source
    assert "examples/run_qwen3-8b_drafter_eagle3_sglang_npu.sh" in source
    assert "examples/run_qwen3-8b_drafter_dflash_vllm.sh" in source
    assert "examples/run_qwen3-8b_drafter_dflash_vllm_npu.sh" in source
    assert "examples/run_qwen3-8b_drafter_dflash_sglang.sh" in source
    assert "examples/run_qwen3-8b_drafter_dspark_vllm.sh" in source
    assert "examples/run_qwen3-8b_drafter_dspark_vllm_npu.sh" in source
    assert "gpu/vllm/peagle" in source
    assert "gpu/vllm/domino" in source
    assert "examples/run_qwen3-8b_drafter_domino_peagle_separate_training.sh" in source
    # P-EAGLE attends through torch flex_attention, which the NPU runtime does
    # not provide, so the separate-training lane stays GPU-only.
    assert "npu/vllm/peagle" not in source
    assert "npu/vllm/domino" not in source


def test_example_runner_exposes_required_hydra_overrides() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "SPECO_TARGET_MODEL" in source
    assert "SPECO_TRAIN_FILE" in source
    assert "SPECO_TEST_FILE" in source
    assert "SPECO_ACCELERATOR_COUNT" in source
    assert "SPECO_TENSOR_PARALLEL_SIZE" in source
    assert "SPECO_SEQUENCE_PARALLEL_SIZE" in source
    assert "SPECO_ENABLE_TRAINING" in source
    assert "SPECO_HIDDEN_STATE_WINDOW_MIN_ROWS" in source
    assert "SPECO_HIDDEN_STATE_WINDOW_TOKENS_PER_SAMPLE" in source
    assert "SPECO_SPEC_STEPS" in source
    assert "SPECO_SPEC_TOPK" in source
    assert "SPECO_SPEC_VERIFY_TOKENS" in source
    assert "SPECO_DFLASH_NUM_ANCHORS" in source
    assert "SPECO_DFLASH_MAX_WINDOW" in source
    assert "SPECO_DSPARK_DRAFT_MODEL" in source
    assert "SPECO_DSPARK_NUM_ANCHORS" in source
    assert "SPECO_DSPARK_MAX_WINDOW" in source
    assert "SPECO_TOTAL_TRAINING_STEPS" in source
    assert "SPECO_TRAIN_MAX_SAMPLES" in source
    assert "SPECO_VAL_MAX_SAMPLES" in source
    assert "SPECO_DATALOADER_NUM_WORKERS" in source
    assert "SPECO_EXTRA_HYDRA_ARGS" in source


def test_example_runner_dry_run_covers_npu_dspark() -> None:
    stdout = _dry_run("dspark", platform="npu")

    assert "example=examples/run_qwen3-8b_drafter_dspark_vllm_npu.sh" in stdout
    assert "draft_algorithm=DSPARK" in stdout
    assert "actor_rollout_ref.rollout.drafter.speculative_algorithm=DSPARK" in stdout
    assert "actor_rollout_ref.rollout.drafter.training.dspark_block_size=7" in stdout
    assert "actor_rollout_ref.rollout.drafter.rollout.spec_verify_tokens=7" in stdout


def test_npu_workflow_uses_container_independent_result_paths() -> None:
    workflow = _workflow("npu_vllm_unit_tests.yml")
    steps = {step["name"]: step for step in workflow["jobs"]["example"]["steps"]}
    result = "outputs/npu-ci/${{ matrix.drafter }}/result.json"
    assert steps["Run example script"]["env"]["SPECO_CI_RESULT_PATH"] == result
    # Absolute github.workspace paths differ between the host and job container;
    # the runner's container hook only rewrites the first path in a multiline value.
    assert steps["Upload CI result"]["with"]["path"].splitlines() == [
        result,
        result + ".log",
        result + ".timing.json",
        "outputs/npu-ci/${{ matrix.drafter }}/diagnostics/",
    ]
    assert 'output="outputs/npu-ci/' in steps["Collect runtime diagnostics"]["run"]


@pytest.mark.parametrize("drafter", ["eagle3", "dflash", "dspark"])
def test_npu_workflow_default_topology_and_configured_device_count(drafter) -> None:
    workflow = _workflow("npu_vllm_unit_tests.yml")
    count = workflow["on"]["workflow_dispatch"]["inputs"]["accelerator_count"][
        "default"
    ]
    assert count == "8"
    matrix = workflow["jobs"]["example"]["strategy"]["matrix"]["include"]
    case = next(entry for entry in matrix if entry["drafter"] == drafter)
    assert "tensor_parallel_size" not in case
    assert workflow["env"]["SPECO_DEFAULT_TENSOR_PARALLEL_SIZE"] == (
        "${{ vars.SPECO_TENSOR_PARALLEL_SIZE || '2' }}"
    )
    run_env = next(
        step["env"] for step in workflow["jobs"]["example"]["steps"]
        if step["name"] == "Run example script"
    )
    assert run_env["SPECO_TENSOR_PARALLEL_SIZE"] == (
        "${{ inputs.tensor_parallel_size || env.SPECO_DEFAULT_TENSOR_PARALLEL_SIZE }}"
    )
    profile = run_env["SPECO_EXTRA_HYDRA_ARGS"].splitlines()
    assert profile.pop() == "${{ inputs.extra_hydra_args || vars.SPECO_EXTRA_HYDRA_ARGS }}"
    tensor_parallel_size = "2"
    stdout = _dry_run(
        drafter,
        platform="npu",
        accelerator_count=count,
        tensor_parallel_size=tensor_parallel_size,
        extra_hydra_args="\n".join(profile),
    )
    assert "actor_rollout_ref.rollout.drafter.vllm.draft_tensor_parallel_size=2" in stdout
    assert "actor_rollout_ref.rollout.gpu_memory_utilization=0.55" in stdout
    assert "actor_rollout_ref.rollout.max_num_seqs=8" in stdout
    assert "actor_rollout_ref.rollout.max_num_batched_tokens=2048" in stdout
    assert "max_cudagraph_capture_size=64" in stdout
    assert "trainer.n_gpus_per_node=8" in stdout
    assert f"actor_rollout_ref.rollout.tensor_model_parallel_size={tensor_parallel_size}" in stdout
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7" in stdout
    configured = _dry_run(drafter, platform="npu", accelerator_count="4")
    assert "trainer.n_gpus_per_node=4" in configured
    assert "ASCEND_RT_VISIBLE_DEVICES=0,1,2,3" in configured


def test_npu_smoke_bounds_dataset_filter_workers_and_preserves_overrides():
    stdout = _dry_run("dspark", platform="npu")
    assert "data.filter_overlong_prompts_workers=1" in stdout
    configured = _dry_run(
        "dspark",
        platform="npu",
        ci_variables='{"SPECO_FILTER_OVERLONG_PROMPTS_WORKERS":"3"}',
    )
    assert "data.filter_overlong_prompts_workers=3" in configured


def test_example_runner_dry_run_omits_ulysses_overrides_for_npu_megatron() -> None:
    stdout = _dry_run("megatron-eagle3", platform="npu", accelerator_count="8")

    assert (
        "example=examples/run_qwen3-4b_actor_megatron_drafter_eagle3_vllm_npu.sh"
        in stdout
    )
    assert "draft_algorithm=EAGLE3" in stdout
    assert "ulysses_sequence_parallel_size" not in stdout


@functools.lru_cache(maxsize=None)
def _dry_run(
    drafter: str,
    platform: str = "gpu",
    backend: str = "vllm",
    accelerator_count: str = "1",
    extra_hydra_args: str | None = None,
    ci_variables: str | None = None,
    tensor_parallel_size: str = "1",
) -> str:
    """Dump the Hydra overrides the runner would pass, without launching a job."""
    bash = _require_working_bash()
    env = {
        "SPECO_DRY_RUN": "true",
        "SPECO_TARGET_MODEL": "/models/target",
        "SPECO_EAGLE3_DRAFT_MODEL": "/models/eagle3",
        "SPECO_DFLASH_DRAFT_MODEL": "/models/dflash",
        "SPECO_DSPARK_DRAFT_MODEL": "/models/dspark",
        "SPECO_TRAIN_FILE": "/data/train.parquet",
        "SPECO_TEST_FILE": "/data/test.parquet",
        "SPECO_CKPT_DIR": "/tmp/speco",
        "SPECO_ACCELERATOR_COUNT": accelerator_count,
        "SPECO_TENSOR_PARALLEL_SIZE": tensor_parallel_size,
    }
    if extra_hydra_args is not None:
        env["SPECO_EXTRA_HYDRA_ARGS"] = extra_hydra_args
    if ci_variables is not None:
        env["SPECO_CI_VARIABLES_JSON"] = ci_variables
    script = "".join(
        f"export {name}={shlex.quote(value)}\n" for name, value in env.items()
    )
    script += _runner_script()

    # Run from a file rather than piping the script into `bash -s`: the runner
    # exits early in dry-run mode, and on a script this size that races the
    # writer filling the stdin pipe and can deadlock.
    with tempfile.TemporaryDirectory() as tmp:
        entry = Path(tmp) / "dry_run.sh"
        entry.write_text(script, encoding="utf-8", newline="\n")
        result = subprocess.run(
            [bash, _bash_path(entry, bash), platform, backend, drafter],
            cwd=ROOT,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
        )
    return result.stdout.decode("utf-8", errors="replace")


def _sections(stdout: str) -> tuple[str, str]:
    """Split the dry-run dump into its collect and offline-train override blocks."""
    marker = "Hydra train overrides:"
    assert marker in stdout, stdout
    collect, _, train = stdout.partition(marker)
    _, _, collect = collect.partition("Hydra overrides:")
    return collect, train


@pytest.mark.parametrize(
    ("drafter", "collect_algorithm", "shrunk_key"),
    (
        ("peagle", "EAGLE3", "training.peagle_num_depths=2"),
        ("domino", "DFLASH", "training.domino_block_size=4"),
    ),
)
def test_example_runner_dry_run_covers_separate_training_stages(
    drafter: str, collect_algorithm: str, shrunk_key: str
) -> None:
    stdout = _dry_run(drafter)

    assert (
        "example=examples/run_qwen3-8b_drafter_domino_peagle_separate_training.sh"
        in stdout
    )
    assert "separate_training=true" in stdout
    # Stage 1 rolls out under the engine-servable algorithm whose hidden-state
    # layout this drafter consumes, not under the drafter's own algorithm.
    assert f"draft_algorithm={collect_algorithm}" in stdout

    collect, train = _sections(stdout)

    feature_store = (
        "actor_rollout_ref.rollout.drafter.training.feature_store.path="
        f"/tmp/speco/{drafter}_features"
    )
    assert (
        "actor_rollout_ref.rollout.drafter.speculative_algorithm="
        f"{collect_algorithm}" in collect
    )
    assert feature_store in collect

    # Stage 2 reads that same store through the standalone offline trainer.
    assert feature_store in train
    assert (
        f"actor_rollout_ref.rollout.drafter.model_path=/tmp/speco/{drafter}_draft_init"
        in train
    )
    assert (
        "actor_rollout_ref.rollout.drafter.checkpoint_path="
        f"/tmp/speco/{drafter}_draft_ckpts" in train
    )
    assert "actor_rollout_ref.rollout.drafter.training.max_steps=1" in train
    assert shrunk_key in train

    # The standalone launcher takes the first matching override, so the device
    # count has to reach the example through the environment instead.
    assert "speco.draft_training.num_gpus_per_node" not in train
    assert "DRAFT_TRAIN_GPUS_PER_NODE" in _runner_script()


def test_example_runner_dry_run_keeps_algorithm_knobs_out_of_the_other_lane() -> None:
    peagle = _sections(_dry_run("peagle"))[1]
    domino = _sections(_dry_run("domino"))[1]

    assert "domino_" not in peagle
    assert "peagle_" not in domino


def test_example_runner_dry_run_keeps_extra_hydra_args_on_the_collect_stage() -> None:
    collect, train = _sections(_dry_run("peagle", extra_hydra_args="trainer.nnodes=1"))

    assert "trainer.nnodes=1" in collect
    # Stage 2 is a different entrypoint with a different config tree.
    assert "trainer.nnodes=1" not in train


def test_example_runner_skips_the_offline_stage_without_training() -> None:
    source = _runner_script()

    assert 'if [[ "${enable_training}" == "true" ]]; then' in source
    assert "skipping the offline train stage" in source
    assert 'rm -rf "${feature_store_dir}"' in source


def test_separate_training_example_takes_its_device_count_from_the_env() -> None:
    example = (
        ROOT / "examples" / "run_qwen3-8b_drafter_domino_peagle_separate_training.sh"
    ).read_text(encoding="utf-8")

    assert "draft_train_gpus_per_node=${DRAFT_TRAIN_GPUS_PER_NODE:-8}" in example


def test_megatron_example_uses_shared_manual_workflow() -> None:
    workflow = _workflow("examples_e2e_manual.yml")
    assert set(workflow["on"]) == {"workflow_dispatch"}
    options = workflow["on"]["workflow_dispatch"]["inputs"]["example"]["options"]
    assert "examples/run_qwen3-4b_actor_megatron_drafter_eagle3_vllm_npu.sh" in options


def test_npu_examples_run_without_smoke_dependency() -> None:
    workflow = _workflow("npu_vllm_unit_tests.yml")
    assert set(workflow["jobs"]) == {"example"}
    assert "needs" not in workflow["jobs"]["example"]
    entries = workflow["jobs"]["example"]["strategy"]["matrix"]["include"]
    assert {entry["drafter"] for entry in entries} == {"eagle3", "dflash", "dspark"}
    for event in ("pull_request", "push"):
        paths = workflow["on"][event]["paths"]
        assert "ci/**" not in paths
        assert "ci/run_example_test.sh" in paths
        assert "ci/check_result.py" in paths


@pytest.mark.parametrize("platform", ["gpu", "npu"])
def test_online_log_capture_preserves_failure_and_timing(platform: str) -> None:
    import json

    bash = _require_working_bash()
    tail = (
        "  export SPECO_CI_RESULT_PATH"
        + _runner_script().split("else\n  export SPECO_CI_RESULT_PATH")[-1]
    )
    tail = tail.rsplit("\nfi", 1)[0]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        example = root / "failure.sh"
        example.write_text(
            "echo stdout\necho stderr >&2\nexit 7\n", encoding="utf-8", newline="\n"
        )
        result = root / "evidence.json"
        script = root / "run.sh"
        script.write_text(
            f"set -euo pipefail\nplatform={platform}\noverrides=()\n"
            + "example="
            + shlex.quote(_bash_path(example, bash))
            + "\n"
            + "SPECO_CI_RESULT_PATH="
            + shlex.quote(_bash_path(result, bash))
            + "\n"
            + tail,
            encoding="utf-8",
            newline="\n",
        )
        process = subprocess.run([bash, _bash_path(script, bash)], capture_output=True)
        assert process.returncode == 7
        assert "stdout" in Path(str(result) + ".log").read_text()
        assert "stderr" in Path(str(result) + ".log").read_text()
        timing = json.loads(Path(str(result) + ".timing.json").read_text())
        assert timing["exit_code"] == 7
        assert timing["elapsed_seconds"] >= 0


@pytest.mark.parametrize(
    "initial,overrides,expected",
    [
        ("true", ["False"], "false"),
        ("false", ["True"], "true"),
        ("true", ["False", "True", "False"], "false"),
    ],
)
def test_result_check_uses_final_hydra_training_mode(initial, overrides, expected):
    bash = _require_working_bash()
    mode_logic = _runner_script().split("# Match the mode actually passed to Hydra")[1]
    mode_logic = mode_logic[mode_logic.index("for override") :].split(
        'if [[ "${SPECO_DRY_RUN'
    )[0]
    arguments = [
        "actor_rollout_ref.rollout.drafter.enable_drafter_training=" + value
        for value in overrides
    ]
    script = (
        "enable_training="
        + initial
        + "\noverrides=("
        + " ".join(map(shlex.quote, arguments))
        + ")\n"
    )
    script += mode_logic + '\nprintf "%s" "$enable_training"\n'
    result = subprocess.run(
        [bash, "-s"], input=script.encode("utf-8"), capture_output=True, check=True
    )
    assert result.stdout.decode("utf-8") == expected


def test_automatic_runner_reads_algorithm_variables_from_github():
    import json

    stdout = _dry_run(
        "dspark",
        platform="npu",
        ci_variables=json.dumps(
            {
                "SPECO_DSPARK_SPEC_STEPS": "2",
                "SPECO_DRAFT_TENSOR_PARALLEL_SIZE": "2",
            }
        ),
    )
    assert "drafter.rollout.spec_steps=2" in stdout
    assert "drafter.vllm.draft_tensor_parallel_size=2" in stdout


@pytest.mark.parametrize("algorithm", ["domino", "peagle"])
def test_manual_separate_example_passes_configured_paths_to_both_stages(
    algorithm, tmp_path
):
    from ci.run_manual_example import prepare

    bash = _require_working_bash()
    example = "examples/run_qwen3-8b_drafter_domino_peagle_separate_training.sh"
    settings = {
        "DRAFT_ALGO": algorithm,
        "RUN_STAGE": "both",
        "MODEL_PATH": "/models/target",
        "TRAIN_FILE": "/data/train",
        "TEST_FILE": "/data/test",
        "COLLECT_DRAFTER_PATH": "/models/collect",
        "DRAFT_INIT_PATH": "/models/initial",
    }
    env, args, online = prepare(example, settings, "", tmp_path)
    assert not online and not args
    script = "python3() { printf '%s\\n' \"$@\"; }; export -f python3\n"
    script += "".join(
        f"export {key}={shlex.quote(env[key])}\n"
        for key in (*settings, "CKPTS_DIR", "FEATURE_STORE_DIR", "DRAFT_CKPTS_DIR")
    )
    script += "bash " + shlex.quote(_bash_path(ROOT / example, bash)) + "\n"
    result = subprocess.run(
        [bash, "-s"], input=script.encode("utf-8"), capture_output=True, check=True
    )
    arguments = result.stdout.decode("utf-8").splitlines()
    assert "verl_speco.main" in arguments
    assert "verl_speco.draft_train_launcher" in arguments
    assert "actor_rollout_ref.rollout.drafter.model_path=/models/collect" in arguments
    assert "actor_rollout_ref.rollout.drafter.model_path=/models/initial" in arguments
    assert not any("/path/" in arg for arg in arguments)
