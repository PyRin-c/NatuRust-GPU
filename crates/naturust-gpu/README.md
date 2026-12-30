# naturust-gpu

GPU-accelerated batch physics and sparse `VertexMap` evaluation for **NatuRust-GPU** (a 3rd-generation fork: [NatuPy](https://github.com/mino-minomushi/NatuPy) → [NatuRust](https://github.com/takurot/NatuRust) → [NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU)).

- **Zero external crate dependencies** (uses `nvcc` + CUDA Driver API and `glslc` + Vulkan 1.3/1.4 Compute directly)
- **Full IEEE 754 `f64` precision** across all 36 `(Volume, Condition)` cases (including `743.54 mL`, `400_bra` `Readout400`, 196-feature `History`, dynamic `tune()`, `reset_all()`, and `VertexMap`)
- **Backends**: `Backend::Cuda`, `Backend::Vulkan`, `Backend::Cpu` (`kernel_core`), and `Backend::Auto`
- **Examples**:
  - `cargo run --release -p naturust-gpu --example gpu_crowd -- --adult --backend all --people 10000 --frames 60`
  - `cargo run --release -p naturust-gpu --example gpu_gui -- --adult --port 8765 --open`

See [README.gpu.ja.md](../../README.gpu.ja.md) and [docs/RUST.ja.md](../../docs/RUST.ja.md) for full details. Adult bodies only (`adult = true` required). MIT License.
