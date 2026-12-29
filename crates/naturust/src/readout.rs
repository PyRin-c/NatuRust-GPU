//! The 57 output values read from the dynamics state, as in `SwayModel._read` (docs/SPEC.md 4.4).
use crate::coefficients::{self, OUTPUTS};
use crate::dynamics::DOF;
use crate::math::dot;

const MAX_FEATURES: usize = 31;

/// `t` limited smoothly to about `limit`.
fn bend(t: f64, limit: f64) -> f64 {
    let r = t / limit;
    t / (1.0 + r * r).sqrt()
}

/// Displacement of the 19 points in metres, `[3 * point + axis]`.
/// Only the first `c.features` features are used: 21 for 743.54 mL, 31 for the others.
pub(crate) fn read(
    c: &coefficients::Readout,
    z: &[f64; DOF],
    v: &[f64; DOF],
    force: &[f64; 3],
    p: f64,
) -> [f64; OUTPUTS] {
    let mut f = [0.0; MAX_FEATURES];
    f[..DOF].copy_from_slice(z);
    f[DOF] = p;
    let bent = z.map(|t| bend(t, c.bend_limit));
    let mut n = DOF + 1;
    for i in 0..DOF {
        for j in i..DOF {
            f[n] = bent[i] * bent[j];
            n += 1;
        }
    }
    if c.features == MAX_FEATURES {
        f[n] = p * p.abs();
        f[n + 1] = p * p;
        n += 2;
        for t in v {
            f[n] = bend(*t, 0.9);
            n += 1;
        }
        for t in force {
            f[n] = bend(*t, 23.0);
            n += 1;
        }
    }
    debug_assert_eq!(n, c.features);
    let mut out = [0.0; OUTPUTS];
    for (point, d) in out.chunks_exact_mut(3).enumerate() {
        for (axis, x) in d.iter_mut().enumerate() {
            let o = 3 * point + axis;
            *x = (0..n).fold(0.0, |sum, j| sum + f[j] * c.weights[j * OUTPUTS + o]);
        }
        let size = dot(d, d).sqrt();
        let cap = c.limit[point];
        if size > cap {
            // Smooth safety limit, never more than 1.5 * cap.
            let scale = cap + 0.5 * cap * (1.0 - (-(size - cap) / (0.5 * cap)).exp());
            for t in d.iter_mut() {
                *t = *t * scale / size;
            }
        }
    }
    out
}
