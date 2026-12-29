#![forbid(unsafe_code)]

mod coefficients;
mod drive;
mod error;
mod types;

pub use drive::{arm_swing, drive_from_poses};
pub use error::Error;
pub use types::{
    Condition, Drive, Options, Point, Points, Side, Volume, DAMPING_RANGE, GRAVITY, MAX_VOLUME_ML,
    SOFTNESS_RANGE, VOLUMES_ML,
};
