// Used by the model from T5 on.
#![cfg_attr(not(test), allow(dead_code))]

use std::sync::OnceLock;

use crate::{Condition, Volume};

pub(crate) const OUTPUTS: usize = 57;

#[derive(Default)]
pub(crate) struct Strap {
    pub direction: [f64; 5],
    pub slack: f64,
    pub damping: f64,
}

#[derive(Default)]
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

#[derive(Default)]
pub(crate) struct Readout {
    pub bend_limit: f64,
    pub rest: [[f64; 3]; 19],
    pub limit: [f64; 19],
    pub features: usize,
    pub weights: Box<[f64]>,
}

#[derive(Default)]
pub(crate) struct History {
    pub cap_mm: f64,
    pub weights: Box<[f64]>,
}

#[derive(Default)]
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

#[derive(Default)]
pub(crate) struct Coefficients {
    pub dynamics: Dynamics,
    pub readout: Readout,
    pub history: History,
    pub readout400: Option<Readout400>,
}

pub(crate) fn coefficients(_volume: Volume, _condition: Condition) -> &'static Coefficients {
    static EMPTY: OnceLock<Coefficients> = OnceLock::new();
    EMPTY.get_or_init(Coefficients::default)
}

#[cfg(test)]
mod tests;
