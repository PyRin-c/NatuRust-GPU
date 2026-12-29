//! Five coupled oscillators with twelve one-sided straps, stepped semi-implicitly.
//! The operation order follows `_Dynamics` in src/natupy/model.py (docs/SPEC.md 4.1, 4.3).
#![cfg_attr(not(test), allow(dead_code))]

use crate::coefficients;

pub(crate) const DOF: usize = 5;
const MAX_STEP: f64 = 0.002;

struct Strap {
    direction: [f64; DOF],
    slack: f64,
    damping: f64,
    preload: f64,
}

pub(crate) struct Dynamics {
    c: &'static coefficients::Dynamics,
    stiffness: [[f64; DOF]; DOF],
    damping: [[f64; DOF]; DOF],
    straps: [Strap; 12],
    z: [f64; DOF],
    v: [f64; DOF],
}

/// Number of substeps for a step of `dt` seconds.
pub(crate) fn substeps(dt: f64) -> usize {
    1
}

impl Dynamics {
    /// Standing still, with the given softness and damping.
    pub(crate) fn new(c: &'static coefficients::Dynamics, softness: f64, damping: f64) -> Self {
        Dynamics {
            c,
            stiffness: c.stiffness,
            damping: c.damping,
            straps: std::array::from_fn(|i| Strap {
                direction: c.straps[i].direction,
                slack: c.straps[i].slack,
                damping: c.straps[i].damping,
                preload: 0.0,
            }),
            z: [0.0; DOF],
            v: [0.0; DOF],
        }
    }

    /// Divide the stiffness of tissue and straps by `softness`, and scale all damping.
    pub(crate) fn tune(&mut self, softness: f64, damping: f64) {}

    /// Advance by `dt`, with the drive and arm linear from `drive0`, `arm0` to `drive1`, `arm1`.
    pub(crate) fn step(&mut self, dt: f64, drive0: &[f64; 9], drive1: &[f64; 9], arm0: f64, arm1: f64) {}

    pub(crate) fn z(&self) -> &[f64; DOF] {
        &self.z
    }

    pub(crate) fn v(&self) -> &[f64; DOF] {
        &self.v
    }
}

#[cfg(test)]
mod tests;
