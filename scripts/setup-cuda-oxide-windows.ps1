# Setup & diagnostic script for NVIDIA/cuda-rust (cuda-oxide) on Windows x64.
# Run from PowerShell (with internet access):
#   .\scripts\setup-cuda-oxide-windows.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== 1. Checking GPU & CUDA Toolkit ===" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv
Write-Host "Current CUDA_PATH = $env:CUDA_PATH"
if ($env:CUDA_PATH -notmatch "v13\.") {
    Write-Warning "NVIDIA/cuda-rust (cuda-oxide) currently targets CUDA Toolkit 13.0+."
    Write-Host "Install CUDA Toolkit 13.x from https://developer.nvidia.com/cuda-downloads and set `$env:CUDA_PATH."
}

Write-Host "`n=== 2. Checking LLVM / libclang & vcpkg libffi ===" -ForegroundColor Cyan
$llvmCandidates = @(
    $env:LIBCLANG_PATH,
    "C:\Program Files\LLVM\bin",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\Llvm\x64\bin"
) | Where-Object { $_ -and (Test-Path (Join-Path $_ "libclang.dll")) }
if ($llvmCandidates.Count -eq 0) {
    Write-Warning "libclang.dll not found. Install LLVM (Clang 21+): winget install LLVM.LLVM"
} else {
    Write-Host "Found libclang.dll at: $($llvmCandidates[0])"
}

if (-not (Get-Command vcpkg -ErrorAction SilentlyContinue)) {
    Write-Warning "vcpkg not in PATH. Install vcpkg and run: vcpkg install libffi:x64-windows"
}

Write-Host "`n=== 3. Installing pinned Rust 1.99.1 + compiler components ===" -ForegroundColor Cyan
rustup toolchain install 1.99.1
rustup component add rust-src rustc-dev llvm-tools rustfmt clippy --toolchain 1.99.1

Write-Host "`n=== 4. Installing cargo-oxide from https://github.com/NVIDIA/cuda-rust ===" -ForegroundColor Cyan
cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git cargo-oxide

Write-Host "`n=== 5. Running cargo oxide setup & doctor ===" -ForegroundColor Cyan
cargo oxide setup
cargo oxide doctor

Write-Host "`nDone! Run the pure-Rust CUDA kernel benchmark with:" -ForegroundColor Green
Write-Host "  cd crates\naturust-cuda-oxide"
Write-Host "  cargo oxide run --release -- --adult --people 10000 --frames 60"
