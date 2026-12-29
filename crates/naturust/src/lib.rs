#![forbid(unsafe_code)]

mod coefficients;
mod drive;
mod dynamics;
mod error;
mod math;
mod types;
mod vertex_map;

pub use drive::{arm_swing, drive_from_poses};
pub use error::Error;
pub use types::{
    Condition, Drive, Options, Point, Points, Side, Volume, DAMPING_RANGE, GRAVITY, MAX_VOLUME_ML,
    SOFTNESS_RANGE, VOLUMES_ML,
};
pub use vertex_map::{VertexMap, VertexMapOptions};
