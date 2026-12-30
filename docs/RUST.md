# How to use NatuRust-GPU

[日本語](RUST.ja.md) · [Back to the README](../README.md) · [GPU Guide (Japanese)](../README.gpu.ja.md)

This repository ([PyRin-c/NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU)) is a **3rd-generation fork (GPU-accelerated edition)**:
**NatuPy (るー) → NatuRust (takurot) → NatuRust-GPU (PyRin-c)**.
The core CPU `naturust` crate keeps the exact same equations, coefficients, and accuracy as NatuPy/NatuRust, and adds
GPU parallel compute crates `naturust-gpu` (CUDA / Vulkan Compute `f64`) and `naturust-cuda-oxide` (`NVIDIA/cuda-rust`).

1. [What changes and what does not](#1-what-changes-and-what-does-not)
2. [Install](#2-install)
3. [Python](#3-python)
4. [Rust](#4-rust)
5. [Command line](#5-command-line)
6. [Crowd demos](#6-crowd-demos)
7. [Speed](#7-speed)
8. [Differences from natupy](#8-differences-from-natupy)
9. [GPU backends](#9-gpu-backends)

## 1. What changes and what does not

- **Accuracy against FEM is unchanged.** The results agree with `natupy` within 1e-9 mm
  (`crates/naturust-py/tests/test_model_reference.py`), and
  `python tools/with_naturust.py validation/validate.py --check` reproduces `validation/results.csv`. The limits in the
  [README](../README.md#limits) all still apply.
- **Experimental (0.1.0).** The model was compared with FEM, not with measurements on people.
- **Adult bodies only.** Every entry point requires it: `adult=True` in Python, `true` in Rust, `--adult` on the command
  line.
- **Not published.** Nothing is on crates.io or PyPI. Install from this repository as shown below.
- **macOS is not in CI.** CI tests Linux and Windows. GitHub's macOS runners are not available at the moment (issue #34).
  macOS was checked by hand on an Apple M2.

## 2. Install

You need Rust 1.85 or later (<https://rustup.rs>) and, for the Python package, Python 3.9 or later.

```bash
git clone https://github.com/PyRin-c/NatuRust-GPU
cd NatuRust-GPU
python3 -m venv .venv
. .venv/bin/activate
pip install "./crates/naturust-py[numpy]"
```

The last line compiles the Rust code and installs the Python package `naturust`. NumPy is needed only for `run()` and
`VertexMap`. Without `[numpy]`, everything else works.

## 3. Python

### Replace natupy

`naturust` has every name of `natupy`, with the same meaning. Change the import, and the code in
[USAGE.md](USAGE.md) runs as before:

```python
import naturust as natupy

model = natupy.SwayModel(400, "sports", adult=True, side="L")
moved = model.step(1 / 60, natupy.AT_REST, arm=0.0)
print(moved["N3"])
```

To run an existing script unchanged, start it through `tools/with_naturust.py`:

```bash
python tools/with_naturust.py examples/character.py
```

### Many frames at once: `run()`

`run(dt, drives, arms=None)` takes an `(N, 9)` array and returns an `(N, 19, 3)` array in metres, in the order of
`POINTS`. The values and the state afterwards are the same as calling `step()` N times.

```python
import numpy as np
from naturust import AT_REST, SwayModel

drives = np.tile(AT_REST, (600, 1))            # (N, 9): 10 s of standing still
drives[60:66, 1] -= 20.0                       # a short jolt upwards after 1 s
model = SwayModel(400, "bra", adult=True)
out = model.run(1 / 60, drives)                # (N, 19, 3), metres
print(out.shape, f"{1000 * out[:, 14, 1].min():.1f} mm")   # 14 = "N3", the tip
```

### Mesh vertices: `VertexMap`

`VertexMap` spreads the displacement of the 19 points over any number of vertices. It does what `vertex_weights()` in
`examples/character.py` does. Build one per side, once, from the vertices and the tip in the rest pose (world metres,
body facing +z, y up). `size` is the height of the character divided by 1.70 m.

```python
from naturust import AT_REST, SwayModel, VertexMap

model = SwayModel(400, "bra", adult=True)
tip = (0.095, 1.13, 0.12)                      # left tip in the rest pose, world metres
vertices = [tip, (0.095, 1.19, 0.09), (0.06, 1.32, 0.03)]
vmap = VertexMap(vertices, tip, model.rest, size=1.60 / 1.70)
print(len(vmap), vmap.weights(0)["N3"])
moved = model.step(1 / 60, AT_REST)
offsets = vmap.apply(moved)                    # (3, 3): add to the skinned vertices
print(offsets.shape)
```

`apply(displacement, rotation=None)` also takes one frame of `run()`. Pass the chest rotation of the frame to get the
offsets in world axes. Vertices farther than `reach` (5 cm by default, in model units) from every point get 0.
When `size` is not 1, divide the thorax positions by `size` before `drive_from_poses`, as `examples/character.py` does.

The vertex map makes the surface between the points smooth. It does not make the model more accurate, and it adds no
motion between the 19 points that the model does not have.

## 4. Rust

Add the library from this repository:

```toml
[dependencies]
naturust = { git = "https://github.com/PyRin-c/NatuRust-GPU" }
# For GPU batch compute:
naturust-gpu = { git = "https://github.com/PyRin-c/NatuRust-GPU" }
```

```rust
use naturust::{Condition, Drive, Options, Point, Points, Side, SwayModel, Volume};

fn main() -> Result<(), naturust::Error> {
    let options = Options { side: Side::Left, ..Options::default() };
    let mut model = SwayModel::new(Volume::Ml400, Condition::Sports, true, options)?;

    let moved = model.step(1.0 / 60.0, &Drive::AT_REST, 0.0)?;
    println!("{:?}", moved[Point::N3]); // metres, thorax frame: (left, up, forward)

    let mut jolt = Drive::AT_REST;
    jolt.specific_force[1] -= 20.0;
    let drives = vec![jolt; 6];
    let arms = vec![0.0; drives.len()];
    let mut out = vec![Points::from([[0.0; 3]; 19]); drives.len()];
    model.run(1.0 / 60.0, &drives, &arms, &mut out)?;
    println!("{:.1} mm", 1000.0 * out[5][Point::N3][1]);
    Ok(())
}
```

- The third argument of `SwayModel::new` is the adult confirmation. `false` returns `Error::NotAdult`.
- `step` and `run` do not allocate. `run` gives bit for bit the same result as calling `step` in a loop, and checks all
  input before it changes anything.
- `drive_from_poses`, `arm_swing`, `VertexMap` and `VertexMapOptions` work as in Python.
- `SwayModel` and `VertexMap` are `Send + Sync`. The library starts no threads. Give each thread its own models.

The full API and its rules are in [SPEC.md](SPEC.md) (chapter 5, in Japanese).

## 5. Command line

The Rust program `naturust` reads and writes the same CSV as `natupy`:

```bash
cargo build --release -p naturust-cli
target/release/naturust validation/run_unseen.csv --volume 400 --condition bra --adult -o out.csv
```

`cargo install --path crates/naturust-cli` puts `naturust` in `~/.cargo/bin`. Errors print `naturust: <reason>` and
exit with code 2. The Python package has the same command as a module: `python -m naturust` takes the arguments of
`python -m natupy`.

## 6. Crowd demos

One person is two models, left and right. People do not touch or affect each other.

**See the difference.** The same crowd is computed by `natupy` and by `naturust`, both on one thread, and played side
by side in one HTML file (`crowd.html`, no network access):

```bash
python tools/crowd_demo.py --adult
```

Options: `--people 200`, `--frames 60`, `-o crowd.html`. It stops with exit code 1 if the two differ by 1e-9 mm or more.
The playback is capped at 60 fps, so the visible gap is smaller than the gap in computing time.

**Find the limit.** `crowd.rs` times the crowd in Rust only:

```bash
cargo run --release -p naturust --example crowd -- --adult
cargo run --release -p naturust --example crowd -- --adult --find-max --threads 8
```

Options: `--people 1000`, `--threads 1`, `--frames 120`. `--find-max` searches for the largest crowd whose median frame
fits in 16.7 ms. The result is an estimate: it changes from run to run.

## 7. Speed

Measured on 30 December 2026 on an Apple M2 (8 cores), macOS 27.2, rustc 1.92.0, Python 3.11.2, release builds, with
other programs running (load average about 2.5).

| | NatuPy | NatuRust |
|---|---|---|
| One step, 400 mL `none`, 60 Hz | 663 µs | 2.95 µs from Rust (225 times faster), 5.33 µs with `step()` from Python, 3.24 µs per frame with `run()` |
| One person (two models) per frame, in the crowd | 1.36 ms | 6.19 µs (about 220 times faster) |
| People in one 60 fps frame (16.7 ms) | about 12 | about 2,560 on 1 thread; 8,960 to 11,264 in three runs on 8 threads |
| `VertexMap::apply`, 10,000 vertices, with rotation | | 108 µs |

- One step: median of 7 runs over 160 inputs of `synthetic()`, from `tools/bench_ratio.py`. The Rust time is criterion's
  median.
- Crowd: NatuPy from `tools/crowd_demo.py --adult` (200 people, 60 frames, median 272 ms per frame). NatuRust from
  `crowd.rs` with 1,000 people on 1 thread (median 6.19 ms per frame). The crowd cycles through all 36 sizes and
  conditions.
- In the same demo, `naturust`'s `step()` called from Python took 2.53 ms per frame for the 200 people.

To measure on your machine, use Python 3.11, the version that SPEC.md 8.3 compares with. `tools/bench_ratio.py`
exits with code 1 on any other version:

```bash
cargo bench -p naturust-bench --bench perf
python tools/bench_ratio.py --reference
```

## 8. Differences from natupy

The results are the same. These differ on purpose ([SPEC.md](SPEC.md), chapter 9, in Japanese):

- A `dt` over 3600 s is an error.
- Bad poses (non-finite values, an undefined rotation axis, a bad `fps`) raise `ValueError`. `natupy` returns NaN or
  zeros for some of them and raises `ZeroDivisionError` for others.
- `softness` and `damping` are read-only. Change them with `tune()`. `rest` returns a new dictionary each time.
- `copy.copy` returns an independent model. Pickling and subclassing are not supported.
- The Rust command line accepts a BOM on standard input, rejects abbreviated options such as `--vol`, and exits with
  code 2 when it cannot open the output.

## 9. GPU backends

This 3rd-generation fork adds `naturust-gpu` (zero external crates) for batched GPU stepping and `GpuVertexMap`, plus
`crates/naturust-cuda-oxide` for NVIDIA's official [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) (`cuda-oxide`):

- **`Backend::Cuda`** (`feature = "cuda"`): AOT `f64` PTX compiled by `nvcc` at build time, executed via the CUDA Driver API (CUDA 12.8+)
- **`Backend::Vulkan`** (`feature = "vulkan"`): AOT `f64` SPIR-V (`GL_ARB_gpu_shader_fp64`) compiled by `glslc` at build time, executed via Native Vulkan 1.3/1.4 Compute (requires a `shaderFloat64`-capable GPU)
- **`Backend::Cpu`**: pure-Rust `kernel_core` reference (bit-for-bit identical to `SwayModel`)
- **`crates/naturust-cuda-oxide`**: pure-Rust SIMT `#[cuda_module]` / `#[kernel]` sharing `naturust_gpu::kernel_core`

```rust
use naturust::{Condition, Drive, Options, Points, Side, Volume};
use naturust_gpu::{Backend, GpuBatch, ModelSpec};

let specs = vec![
    ModelSpec::new(Volume::Ml400, Condition::Bra, Options { side: Side::Left, ..Default::default() }),
    ModelSpec::new(Volume::Ml400, Condition::Bra, Options { side: Side::Right, ..Default::default() }),
];
let mut batch = GpuBatch::new(Backend::Auto, &specs, true)?;
let drives = vec![Drive::AT_REST; specs.len()];
let arms = vec![0.0; specs.len()];
let mut out = vec![Points::default(); specs.len()];
batch.step(1.0 / 60.0, &drives, &arms, &mut out)?;
```

See **[README.gpu.ja.md](../README.gpu.ja.md)** for full GPU build instructions, RTX 5080 benchmarks, the interactive
verification GUI (`.\scripts\launch-gpu-gui.ps1`), and `cuda-oxide` Windows setup.
