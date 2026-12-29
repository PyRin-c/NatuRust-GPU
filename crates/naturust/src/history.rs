//! 49 input features passed through three single lags and one triple lag, as in `_History`
//! (docs/SPEC.md 4.5).
use crate::math::{lag, saturate};
use crate::GRAVITY;

pub(crate) const FEATURES: usize = 49;
const LAGS: [f64; 3] = [0.018, 0.075, 0.24];
const CASCADE: f64 = 0.030;

type Features = [f64; FEATURES];

#[derive(Clone)]
struct Lagged {
    last: Features,
    single: [Features; 3],
    triple: [Features; 3],
}

#[derive(Clone, Default)]
pub(crate) struct History(Option<Lagged>);

fn features(d: &[f64; 9], p: f64) -> Features {
    let (a, b, c) = (
        saturate(d[0] / 5.0),
        saturate((d[1] + GRAVITY) / 5.0),
        saturate(d[2] / 5.0),
    );
    let [u, v, w] = [d[3], d[4], d[5]].map(|t| saturate(t / 2.5));
    let [x, y, z] = [d[6], d[7], d[8]].map(|t| saturate(t / 25.0));
    [
        a,
        b,
        c,
        p,
        p * p.abs(),
        p * p,
        b * b.abs(),
        a * a,
        c * c,
        b * p,
        u,
        v,
        w,
        x,
        y,
        z,
        v * v,
        v * w,
        u * v,
        u * u,
        w * w,
        y * y,
        y * v,
        v * p,
        y * p,
        u * p,
        w * p,
        v * a,
        v * b,
        v * c,
        y * a,
        y * b,
        y * c,
        v.abs() * v,
        y.abs() * y,
        y * z,
        v * z,
        y * w,
        x * v,
        v * v * v,
        v * v * y,
        y * y * v,
        b * b,
        b * c,
        a * c,
        a * b,
        p * a,
        p * c,
        p * y * y,
    ]
}

impl History {
    /// The 196 lagged features after this input. The first call starts as if its input had always been there.
    pub(crate) fn step(&mut self, dt: f64, d: &[f64; 9], p: f64) -> [f64; 4 * FEATURES] {
        let f = features(d, p);
        let state = match &self.0 {
            None => Lagged {
                last: f,
                single: [f; 3],
                triple: [f; 3],
            },
            Some(s) => {
                let single = std::array::from_fn(|i| lag(&s.single[i], &s.last, &f, dt, LAGS[i]));
                let mut triple = s.triple;
                let (mut before, mut now) = (s.last, f);
                for stage in &mut triple {
                    let new = lag(stage, &before, &now, dt, CASCADE);
                    (before, now) = (*stage, new);
                    *stage = new;
                }
                Lagged {
                    last: f,
                    single,
                    triple,
                }
            }
        };
        let mut out = [0.0; 4 * FEATURES];
        for (chunk, lagged) in out
            .chunks_exact_mut(FEATURES)
            .zip(state.single.iter().chain(&state.triple[2..]))
        {
            chunk.copy_from_slice(lagged);
        }
        self.0 = Some(state);
        out
    }
}
