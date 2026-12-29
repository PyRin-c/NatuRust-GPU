//! Helpers shared by the model. Sums run left to right from 0.0, as docs/SPEC.md 4.1 requires.
#![cfg_attr(not(test), allow(dead_code))]

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y)
}

pub(crate) fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Smooth limiter: `x` for small `x`, +-1 for large `x`.
pub(crate) fn saturate(x: f64) -> f64 {
    x / (1.0 + x * x).sqrt()
}

/// Smooth `max(x, 0)` with corner width `w`.
pub(crate) fn hinge(x: f64, w: f64) -> f64 {
    0.5 * (x + (x * x + w * w).sqrt())
}

pub(crate) fn hinge_slope(x: f64, w: f64) -> f64 {
    0.5 * (1.0 + x / (x * x + w * w).sqrt())
}

/// First-order lag, exact for an input that is linear from `u0` to `u1` during `dt`.
pub(crate) fn lag<const N: usize>(
    y: &[f64; N],
    u0: &[f64; N],
    u1: &[f64; N],
    dt: f64,
    tau: f64,
) -> [f64; N] {
    let q = dt / tau;
    let e = (-q).exp();
    let m = -(-q).exp_m1() / q;
    std::array::from_fn(|i| e * y[i] + (m - e) * u0[i] + (1.0 - m) * u1[i])
}

#[cfg(test)]
mod tests;
