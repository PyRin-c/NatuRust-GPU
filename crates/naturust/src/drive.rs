use crate::{Drive, Error};

pub fn arm_swing(_left_deg: f64, _right_deg: f64) -> f64 {
    0.0
}

pub fn drive_from_poses(
    _positions: &[[f64; 3]],
    _rotations: &[[[f64; 3]; 3]],
    _fps: f64,
    _looped: bool,
) -> Result<Vec<Drive>, Error> {
    Ok(Vec::new())
}
