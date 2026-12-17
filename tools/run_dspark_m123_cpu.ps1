# SPDX-License-Identifier: Apache-2.0
param(
    [string]$Python = "3.11",
    [string]$Upstream = $env:VERL_SPECO_UPSTREAM_ROOT,
    [string]$Out = ".pytest_cache/m123-$(Get-Date -Format yyyyMMdd-HHmmss)"
)
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $env:OMP_NUM_THREADS = "1"
    $env:UV_CACHE_DIR = Join-Path $PWD ".pytest_cache/uv"
    if ($Upstream) {
        $env:VERL_SPECO_UPSTREAM_ROOT = $Upstream
        $env:PYTHONPATH = "$Upstream;$PWD;$env:PYTHONPATH"
    }
    $runner = @("run", "--no-project", "--python", $Python, "python", "-m")
    & uv @runner pytest -q --tb=short tests/unit/test_mamba_block.py tests/unit/test_compare_dspark_attention.py tests/unit/draft_attention tests/unit/test_p17_mla_cpu.py tests/unit/test_mla_cpu_distributed.py tests/unit/test_dspark_window_sampling.py
    if ($LASTEXITCODE -ne 0) { throw "CPU/Gloo tests failed" }
    & uv @runner tools.compare_dspark_attention --synthetic --out $Out
    if ($LASTEXITCODE -ne 0) { throw "Synthetic comparison failed" }
    Write-Output (Join-Path $Out "comparison.json")
} finally {
    Pop-Location
}
