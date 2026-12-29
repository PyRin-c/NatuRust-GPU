//! Extra output terms that exist only for 400 mL with a bra, as in `_Readout400Bra`
//! (docs/SPEC.md 4.6).
use crate::coefficients::{self, OUTPUTS};
use crate::dynamics::DOF;
use crate::math::{dot, lag, saturate};
use crate::GRAVITY;

const ENERGY_LAG: f64 = 0.13;
const MEMORY_FEATURES: usize = 26;
const STATE_FEATURES: usize = 28;

type Inputs = [f64; 7];

#[derive(Clone)]
struct State {
    last_x: Inputs,
    last_energy: f64,
    energy: f64,
    lags: [Inputs; 3],
}

#[derive(Clone)]
pub(crate) struct Readout400 {
    c: &'static coefficients::Readout400,
    state: Option<State>,
}

/// `max(0.0, x)` as Python evaluates it: NaN gives 0.0.
fn positive(x: f64) -> f64 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

/// `0.001 * dot(features, weights[output])` added to each output.
fn add_weighted<const N: usize>(out: &mut [f64; OUTPUTS], weights: &[f64], f: &[f64; N]) {
    for (o, t) in out.iter_mut().enumerate() {
        let sum = (0..N).fold(0.0, |sum, j| sum + f[j] * weights[j * OUTPUTS + o]);
        *t += 0.001 * sum;
    }
}

impl Readout400 {
    pub(crate) fn new(c: &'static coefficients::Readout400) -> Self {
        Readout400 { c, state: None }
    }

    /// `xyz` with the extra terms applied. The first call starts as if its input had always been there.
    pub(crate) fn step(
        &mut self,
        dt: f64,
        d: &[f64; 9],
        p: f64,
        z: &[f64; DOF],
        v: &[f64; DOF],
        xyz: &[f64; OUTPUTS],
    ) -> [f64; OUTPUTS] {
        let c = self.c;
        let x: Inputs = [
            p,
            d[0],
            d[1] + GRAVITY,
            d[2],
            d[6] * 0.1,
            d[7] * 0.1,
            d[8] * 0.1,
        ];
        let energy = dot(&x[1..], &x[1..]) + c.arm_weight * p * p;
        let state = match &self.state {
            None => State {
                last_x: x,
                last_energy: energy,
                energy,
                lags: [x; 3],
            },
            Some(s) => State {
                last_x: x,
                last_energy: energy,
                energy: lag(&[s.energy], &[s.last_energy], &[energy], dt, ENERGY_LAG)[0],
                lags: std::array::from_fn(|i| lag(&s.lags[i], &s.last_x, &x, dt, c.tau[i])),
            },
        };
        let q = state.energy;
        let [a, b, lag3] = state.lags;

        // 1. Arm swing and slow inputs, faded out for vigorous motion.
        let gate = 1.0 / (1.0 + positive(q) / (c.level * c.level));
        let arm = [a[0], b[0], lag3[0], p - a[0]];
        let mut f = [0.0; MEMORY_FEATURES];
        f[..4].copy_from_slice(&arm);
        for (i, s) in state.lags.iter().enumerate() {
            f[4 + i] = s[0] * s[0].abs();
            f[7 + i] = s[0] * s[0];
        }
        for (i, t) in arm.iter().enumerate() {
            f[10 + i] = gate * t;
        }
        for (i, t) in a[1..].iter().chain(&b[1..]).enumerate() {
            f[14 + i] = gate * t * 0.1;
        }
        let mut out = *xyz;
        add_weighted(&mut out, &c.memory_weights, &f);

        // 2. For gentle motion the vertical response becomes a scaled copy of the base model.
        let r = positive(q) / (c.vertical_level * c.vertical_level);
        let weight = 1.0 / (1.0 + r * r);
        for (i, slope) in c.vertical.iter().enumerate() {
            let k = 3 * i + 1;
            out[k] += weight * ((1.0 + slope) * xyz[k] - out[k]);
        }

        // 3. State-dependent terms.
        let mut f = [0.0; STATE_FEATURES];
        for i in 0..DOF {
            f[i] = saturate(z[i] / 0.009);
            f[DOF + i] = saturate(v[i] / 0.28);
        }
        f[10..16].copy_from_slice(&[p, a[0], b[0], lag3[0], p.abs() * p, p * p]);
        for (i, t) in a[1..].iter().chain(&b[1..]).enumerate() {
            f[16 + i] = 0.1 * t;
        }
        add_weighted(&mut out, &c.state_weights, &f);

        let s = q / 16.0;
        let ratio = 1.0 - c.vertical_soften / (1.0 + s * s);
        for t in out.iter_mut().skip(1).step_by(3) {
            *t *= ratio;
        }
        self.state = Some(state);
        out
    }
}
