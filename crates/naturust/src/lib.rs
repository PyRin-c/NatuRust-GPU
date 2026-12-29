#![forbid(unsafe_code)]

mod coefficients;
mod error;
mod types;

pub use error::Error;
pub use types::{
    Condition, Drive, Options, Point, Points, Side, Volume, DAMPING_RANGE, GRAVITY, MAX_VOLUME_ML,
    SOFTNESS_RANGE, VOLUMES_ML,
};
