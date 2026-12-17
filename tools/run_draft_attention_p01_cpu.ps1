# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python = "3.11",
    [string]$Upstream = $env:VERL_SPECO_UPSTREAM_ROOT,
    [string]$Out = ".pytest_cache/p01-$(Get-Date -Format yyyyMMdd-HHmmss)"
)
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    New-Item -ItemType Directory -Path $Out -ErrorAction Stop | Out-Null
    $env:OMP_NUM_THREADS = "1"
    $env:HF_HUB_OFFLINE = "1"
    $env:UV_CACHE_DIR = Join-Path $PWD ".pytest_cache/uv"
    if ($Upstream) {
        $env:VERL_SPECO_UPSTREAM_ROOT = $Upstream
        $env:PYTHONPATH = "$Upstream;$PWD;$env:PYTHONPATH"
    }
    $runner = @("run", "--no-project", "--python", $Python, "python", "-m")
    & uv @runner pytest -q --tb=short tests/unit/draft_attention tests/unit/test_p01_attention_training.py tests/unit/test_p17_mla_cpu.py tests/unit/test_p21_mla_reference.py tests/unit/test_mla_cpu_distributed.py tests/unit/test_draft_training_loop.py tests/unit/test_standalone_layer_ids.py tests/unit/test_standalone_workflows.py tests/unit/test_dflash_flex_attention.py tests/unit/test_dspark_confidence_detach.py tests/unit/test_dspark_hidden_layout.py tests/unit/test_dspark_window_sampling.py tests/unit/test_mamba_block.py tests/unit/test_compare_dspark_attention.py "--junitxml=$Out/tests.xml"
    if ($LASTEXITCODE -ne 0) { throw "P0/P1 tests failed" }
    & uv @runner tools.validate_draft_attention_training --out "$Out/training"
    if ($LASTEXITCODE -ne 0) { throw "Standalone backend training validation failed" }
    Write-Output (Join-Path $Out "training/summary.json")
} finally {
    Pop-Location
}
