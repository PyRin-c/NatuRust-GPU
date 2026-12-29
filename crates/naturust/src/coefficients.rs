// Used by the model from T4 on.
#![cfg_attr(not(test), allow(dead_code))]

use std::sync::OnceLock;

use crate::{Condition, Point, Volume};

pub(crate) const OUTPUTS: usize = 57;

pub(crate) struct Strap {
    pub direction: [f64; 5],
    pub slack: f64,
    pub damping: f64,
}

pub(crate) struct Dynamics {
    pub center: [f64; 3],
    pub force: [[f64; 3]; 5],
    pub spin: [[f64; 3]; 5],
    pub spin_squared: [[f64; 6]; 5],
    pub arm: [f64; 5],
    pub stiffness: [[f64; 5]; 5],
    pub damping: [[f64; 5]; 5],
    pub straps: [Strap; 12],
    pub corner: f64,
    pub stop_radius: f64,
    pub stop_stiffness: f64,
}

pub(crate) struct Readout {
    pub bend_limit: f64,
    pub rest: [[f64; 3]; 19],
    pub limit: [f64; 19],
    pub features: usize,
    /// Column order: `[feature * OUTPUTS + output]`.
    pub weights: Box<[f64]>,
}

pub(crate) struct History {
    pub cap_mm: f64,
    pub weights: Box<[f64]>,
}

pub(crate) struct Readout400 {
    pub tau: [f64; 3],
    pub level: f64,
    pub arm_weight: f64,
    pub memory_weights: Box<[f64]>,
    pub vertical: [f64; 19],
    pub vertical_level: f64,
    pub state_weights: Box<[f64]>,
    pub vertical_soften: f64,
}

pub(crate) struct Coefficients {
    pub dynamics: Dynamics,
    pub readout: Readout,
    pub history: History,
    pub readout400: Option<Readout400>,
}

static BINARY: &[u8] = include_bytes!("../data/coefficients.bin");
const HEADER: usize = 12;
const CASES: usize = VOLUMES * CONDITIONS;
const VOLUMES: usize = Volume::ALL.len();
const CONDITIONS: usize = Condition::ALL.len();
const POINTS: usize = Point::ALL.len();
const HISTORY_FEATURES: usize = 196;
const MEMORY_FEATURES: usize = 26;
const STATE_FEATURES: usize = 28;

/// Coefficients of one case, decoded from the embedded file on first use and shared afterwards.
pub(crate) fn coefficients(volume: Volume, condition: Condition) -> &'static Coefficients {
    static DECODED: [OnceLock<Coefficients>; CASES] = [const { OnceLock::new() }; CASES];
    let index = volume as usize * CONDITIONS + condition as usize;
    DECODED[index].get_or_init(|| decode(volume, condition))
}

fn features(volume: Volume) -> usize {
    if volume == Volume::Ml743_54 {
        21
    } else {
        31
    }
}

fn has_readout400(volume: Volume, condition: Condition) -> bool {
    (volume, condition) == (Volume::Ml400, Condition::Bra)
}

/// Number of `f64` values that one case occupies in the file.
fn case_len(volume: Volume, condition: Condition) -> usize {
    let dynamics = 3 + 15 + 15 + 30 + 5 + 25 + 25 + 12 * 7 + 3;
    let readout = 1 + POINTS * 3 + POINTS + OUTPUTS * features(volume);
    let history = 1 + OUTPUTS * HISTORY_FEATURES;
    let readout400 = if has_readout400(volume, condition) {
        3 + 2 + OUTPUTS * MEMORY_FEATURES + POINTS + 1 + OUTPUTS * STATE_FEATURES + 1
    } else {
        0
    };
    dynamics + readout + history + readout400
}

fn decode(volume: Volume, condition: Condition) -> Coefficients {
    let word = |at: usize| u32::from_le_bytes(BINARY[at..at + 4].try_into().expect("4 bytes"));
    assert_eq!(&BINARY[..4], b"NATR", "coefficients.bin: bad magic");
    assert_eq!(
        (word(4), word(8)),
        (1, CASES as u32),
        "coefficients.bin: bad header"
    );
    let offset: usize = Volume::ALL
        .iter()
        .flat_map(|&v| Condition::ALL.map(|c| (v, c)))
        .take_while(|&case| case != (volume, condition))
        .map(|(v, c)| case_len(v, c))
        .sum();
    let start = HEADER + 8 * offset;
    let mut r = Reader(&BINARY[start..start + 8 * case_len(volume, condition)]);
    let coefficients = Coefficients {
        dynamics: Dynamics {
            center: r.array(),
            force: r.rows(),
            spin: r.rows(),
            spin_squared: r.rows(),
            arm: r.array(),
            stiffness: r.rows(),
            damping: r.rows(),
            straps: std::array::from_fn(|_| Strap {
                direction: r.array(),
                slack: r.number(),
                damping: r.number(),
            }),
            corner: r.number(),
            stop_radius: r.number(),
            stop_stiffness: r.number(),
        },
        readout: Readout {
            bend_limit: r.number(),
            rest: r.rows(),
            limit: r.array(),
            features: features(volume),
            weights: r.columns(features(volume)),
        },
        history: History {
            cap_mm: r.number(),
            weights: r.columns(HISTORY_FEATURES),
        },
        readout400: has_readout400(volume, condition).then(|| Readout400 {
            tau: r.array(),
            level: r.number(),
            arm_weight: r.number(),
            memory_weights: r.columns(MEMORY_FEATURES),
            vertical: r.array(),
            vertical_level: r.number(),
            state_weights: r.columns(STATE_FEATURES),
            vertical_soften: r.number(),
        }),
    };
    assert!(r.0.is_empty(), "coefficients.bin: case length mismatch");
    coefficients
}

/// Reads little-endian `f64` values in file order.
struct Reader(&'static [u8]);

impl Reader {
    fn number(&mut self) -> f64 {
        let (head, rest) = self.0.split_at(8);
        self.0 = rest;
        f64::from_le_bytes(head.try_into().expect("8 bytes"))
    }

    fn array<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.number())
    }

    fn rows<const R: usize, const C: usize>(&mut self) -> [[f64; C]; R] {
        std::array::from_fn(|_| self.array())
    }

    /// A weight matrix to the 57 outputs, kept in column order: `[feature * OUTPUTS + output]`.
    fn columns(&mut self, features: usize) -> Box<[f64]> {
        (0..OUTPUTS * features).map(|_| self.number()).collect()
    }
}

#[cfg(test)]
mod tests;
