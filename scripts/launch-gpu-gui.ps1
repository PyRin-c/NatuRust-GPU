# 1-command launcher for NatuRust-GPU Interactive RTX 5080 GUI
# Usage (when VRAM is free):
#   .\scripts\launch-gpu-gui.ps1
#   .\scripts\launch-gpu-gui.ps1 -Port 8765

param(
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$ExePath = Join-Path $RepoRoot "target\release\examples\gpu_gui.exe"

if (-not (Test-Path $ExePath)) {
    Write-Host "Release binary not found yet; building gpu_gui..." -ForegroundColor Yellow
    Push-Location $RepoRoot
    try {
        cargo build --release -p naturust-gpu --example gpu_gui
    } finally {
        Pop-Location
    }
}

Write-Host "=== Current GPU VRAM status ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.used,memory.free,memory.total --format=csv

Write-Host "`nLaunching NatuRust-GPU GUI at http://127.0.0.1:$Port/ ..." -ForegroundColor Green
& $ExePath --adult --port $Port --open
