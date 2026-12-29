//! Helpers shared by the model. Sums run left to right from 0.0, as docs/SPEC.md 4.1 requires.
#![cfg_attr(not(test), allow(dead_code))]

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    0.0
}

pub(crate) fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [0.0; 3]
}

/// Smooth limiter: `x` for small `x`, +-1 for large `x`.
pub(crate) fn saturate(x: f64) -> f64 {
    0.0
}

/// Smooth `max(x, 0)` with corner width `w`.
pub(crate) fn hinge(x: f64, w: f64) -> f64 {
    0.0
}

pub(crate) fn hinge_slope(x: f64, w: f64) -> f64 {
    0.0
}

/// First-order lag, exact for an input that is linear from `u0` to `u1` during `dt`.
pub(crate) fn lag<const N: usize>(y: &[f64; N], u0: &[f64; N], u1: &[f64; N], dt: f64, tau: f64) -> [f64; N] {
    [0.0; N]
}

#[cfg(test)]
mod tests;
