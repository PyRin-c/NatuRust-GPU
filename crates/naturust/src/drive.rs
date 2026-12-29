//! Turn an animated thorax into the input of the sway model.

use crate::{Drive, Error, GRAVITY};

type Vec3 = [f64; 3];
type Rotation = [[f64; 3]; 3];

/// Difference between the two upper arms, in degrees, that counts as an arm input of 1.
const ARM_SWING_DEG: f64 = 62.0;
/// Frames added before and after a loop so that its ends see periodic neighbours.
const LOOP_PAD: usize = 12;

/// Arm input from the upper-arm angles seen from the thorax (degrees, hanging = 0, forward = +).
///
/// The result is clamped to -1..=1. A NaN difference gives 1.0, like the reference.
pub fn arm_swing(left_deg: f64, right_deg: f64) -> f64 {
    let x = (left_deg - right_deg) / ARM_SWING_DEG;
    let upper = if x < 1.0 { x } else { 1.0 };
    if upper > -1.0 {
        upper
    } else {
        -1.0
    }
}

/// Returns one [`Drive`] per frame.
///
/// `positions` are world positions of the thorax origin (m, y up). Divide them by the body's
/// `size` first when it is not 1. `rotations` are indexed `[row][column]`; the columns are the
/// body's left, up and forward axes in the world. With `looped`, the frame after the last is
/// the first again.
///
/// Accelerations are second derivatives, so smooth captured data before calling this.
pub fn drive_from_poses(
    positions: &[Vec3],
    rotations: &[Rotation],
    fps: f64,
    looped: bool,
) -> Result<Vec<Drive>, Error> {
    let n = positions.len();
    if n < 3 || n != rotations.len() {
        return Err(Error::InvalidPoses {
            reason: "need at least 3 frames and as many rotations as positions",
        });
    }
    let all_finite = positions.iter().flatten().all(|x| x.is_finite())
        && rotations.iter().flatten().flatten().all(|x| x.is_finite());
    if !all_finite {
        return Err(Error::InvalidPoses {
            reason: "positions and rotations must be finite",
        });
    }
    if !(fps > 0.0 && fps.is_finite()) {
        return Err(Error::InvalidPoses {
            reason: "fps must be positive and finite",
        });
    }
    let h = 1.0 / fps;
    let h2 = h * h;
    if h2 == 0.0 || !h2.is_finite() {
        return Err(Error::InvalidPoses {
            reason: "(1 / fps)^2 must be nonzero and finite",
        });
    }
    if !looped {
        return open_drives(positions, rotations, h);
    }
    let index: Vec<usize> = (0..n + 2 * LOOP_PAD)
        .map(|k| (k + n * LOOP_PAD - LOOP_PAD) % n)
        .collect();
    let p: Vec<Vec3> = index.iter().map(|&i| positions[i]).collect();
    let r: Vec<Rotation> = index.iter().map(|&i| rotations[i]).collect();
    let full = open_drives(&p, &r, h)?;
    Ok(full[LOOP_PAD..LOOP_PAD + n].to_vec())
}

fn open_drives(positions: &[Vec3], rotations: &[Rotation], h: f64) -> Result<Vec<Drive>, Error> {
    let axis_values = |i: usize| -> Vec<f64> { positions.iter().map(|p| p[i]).collect() };
    let acc: [Vec<f64>; 3] = [0, 1, 2].map(|i| spline_second_derivative(&axis_values(i), h));
    let turn = rotations
        .windows(2)
        .map(|w| rotation_vector(&relative(&w[0], &w[1])).map(|v| v.map(|x| x / h)))
        .collect::<Result<Vec<Vec3>, Error>>()?;

    let last = turn.len() - 1;
    let omega = |i: usize| -> Vec3 {
        if i == 0 {
            turn[0]
        } else if i > last {
            turn[last]
        } else {
            [0, 1, 2].map(|k| (turn[i - 1][k] + turn[i][k]) / 2.0)
        }
    };
    let alpha = |i: usize| -> Vec3 {
        let j = i.clamp(1, last);
        [0, 1, 2].map(|k| (turn[j][k] - turn[j - 1][k]) / h)
    };

    Ok(rotations
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let world = [-acc[0][i], -acc[1][i] - GRAVITY, -acc[2][i]];
            Drive {
                specific_force: [0, 1, 2].map(|c| (0..3).fold(0.0, |s, j| s + r[j][c] * world[j])),
                angular_velocity: omega(i),
                angular_acceleration: alpha(i),
            }
        })
        .collect())
}

/// `a^T b`: the rotation from frame `a` to frame `b`, seen from the body.
fn relative(a: &Rotation, b: &Rotation) -> Rotation {
    [0, 1, 2].map(|i| [0, 1, 2].map(|j| (0..3).fold(0.0, |s, k| s + a[k][i] * b[k][j])))
}

fn rotation_vector(r: &Rotation) -> Result<Vec3, Error> {
    let axis = [r[2][1] - r[1][2], r[0][2] - r[2][0], r[1][0] - r[0][1]];
    let sine = axis.iter().fold(0.0, |s, t| s + t * t).sqrt() / 2.0;
    let angle = sine.atan2((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0);
    let k = if angle < 1e-6 {
        0.5
    } else if sine == 0.0 && angle >= 1e-6 {
        return Err(Error::InvalidPoses {
            reason: "the rotation axis between adjacent frames is undefined",
        });
    } else {
        angle / (2.0 * sine)
    };
    Ok(axis.map(|t| k * t))
}

/// Second derivatives of the cubic spline through `y`; the end frames repeat their neighbours.
fn spline_second_derivative(y: &[f64], h: f64) -> Vec<f64> {
    let n = y.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    for i in 1..n - 1 {
        let m = 4.0 - c[i - 1];
        c[i] = 1.0 / m;
        d[i] = (6.0 * (y[i + 1] - 2.0 * y[i] + y[i - 1]) / (h * h) - d[i - 1]) / m;
    }
    let mut s = vec![0.0; n];
    for i in (1..n - 1).rev() {
        s[i] = d[i] - c[i] * s[i + 1];
    }
    s[0] = s[1];
    s[n - 1] = s[n - 2];
    s
}
