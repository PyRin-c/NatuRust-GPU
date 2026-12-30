# naturust

The NatuPy breast sway model for adult 3D characters, computed in Rust. Give it the motion of the thorax, and it returns
the displacement of 19 points on the breast surface. `VertexMap` spreads that displacement over mesh vertices.

- Same equations and coefficients as NatuPy 0.1.0. The results agree within 1e-9 mm, so the accuracy against FEM is
  unchanged. `VertexMap` makes the surface smooth but adds no accuracy and no detail between the 19 points.
- Experimental. The model was compared with FEM, not with measurements on people.
- Adult bodies only: `SwayModel::new` returns `Error::NotAdult` unless its `adult` argument is `true`.
- Not published on crates.io. Depend on the repository:

```toml
[dependencies]
naturust = { git = "https://github.com/takurot/NatuRust" }
```

Usage, an example, and measured speed: [docs/RUST.md](https://github.com/takurot/NatuRust/blob/main/docs/RUST.md).
The API contract is chapter 5 of [docs/SPEC.md](https://github.com/takurot/NatuRust/blob/main/docs/SPEC.md) (in Japanese).

License: MIT. See `LICENSE` and `THIRD_PARTY_NOTICES.md`.
