# naturust (Python)

The NatuPy breast sway model for adult 3D characters, computed in Rust. A drop-in for `natupy`:
`import naturust as natupy` runs the same code with the same results (within 1e-9 mm), so the accuracy against FEM is
unchanged. It adds `SwayModel.run()`, which computes many frames at once from NumPy arrays, and `VertexMap`, which
spreads the displacement of the 19 points over mesh vertices.

- Experimental. The model was compared with FEM, not with measurements on people.
- Adult bodies only: `SwayModel` requires `adult=True`.
- Not published on PyPI. From a clone of the repository, with Rust 1.85 or later:

```bash
pip install "./crates/naturust-py[numpy]"
```

NumPy is needed only for `run()` and `VertexMap`.

Usage and measured speed: [docs/RUST.md](https://github.com/takurot/NatuRust/blob/main/docs/RUST.md). License: MIT.
