# naturust-cuda-oxide

Pure-Rust SIMT GPU backend for **NatuRust-GPU** (3rd-generation fork: [NatuPy](https://github.com/mino-minomushi/NatuPy) → [NatuRust](https://github.com/takurot/NatuRust) → [NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU)), powered by NVIDIA's official [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) (`cuda-oxide`).

All physics equations are shared directly from `naturust_gpu::kernel_core` and compiled from pure Rust `#[cuda_module]` / `#[kernel]` functions to GPU PTX without CUDA C/C++.

## Requirements (Windows x64)
- CUDA Toolkit 13.0+ (Driver R580+)
- LLVM / Clang 21+ (`libclang.dll`) and `vcpkg` `libffi:x64-windows`
- Pinned Rust toolchain in `rust-toolchain.toml` (`1.99.1` with `rust-src`, `rustc-dev`, `llvm-tools`)
- `cargo-oxide` installed via `..\..\scripts\setup-cuda-oxide-windows.ps1`

## Run
```powershell
cd crates\naturust-cuda-oxide
cargo oxide run --release -- --adult --people 10000 --frames 60
```

Adult bodies only (`--adult` required). MIT License.
