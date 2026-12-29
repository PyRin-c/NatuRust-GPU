#![forbid(unsafe_code)]

mod coefficients;
mod dynamics;
mod error;
mod history;
mod math;
mod model;
mod readout;
mod readout400;
mod types;

pub use error::Error;
pub use model::SwayModel;
pub use types::{
    Condition, Drive, Options, Point, Points, Side, Volume, DAMPING_RANGE, GRAVITY, MAX_VOLUME_ML,
    SOFTNESS_RANGE, VOLUMES_ML,
};
