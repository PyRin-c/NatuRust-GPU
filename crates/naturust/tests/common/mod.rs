#![allow(dead_code)]
use std::f64::consts::PI;

use naturust::{Condition, Drive, Options, Points, Side, SwayModel, Volume, GRAVITY};

pub const DT: f64 = 1.0 / 120.0;
pub const STEPS: usize = 160;

pub fn cases() -> impl Iterator<Item = (Volume, Condition)> {
    Volume::ALL
        .into_iter()
        .flat_map(|v| Condition::ALL.map(|c| (v, c)))
}

pub fn model(volume: Volume, condition: Condition, options: Options) -> SwayModel {
    SwayModel::new(volume, condition, true, options).expect("valid model")
}

pub fn left(volume: Volume, condition: Condition) -> SwayModel {
    model(volume, condition, Options::default())
}

pub fn right(volume: Volume, condition: Condition) -> SwayModel {
    let options = Options {
        side: Side::Right,
        ..Options::default()
    };
    model(volume, condition, options)
}

pub fn drive(d: [f64; 9]) -> Drive {
    Drive {
        specific_force: [d[0], d[1], d[2]],
        angular_velocity: [d[3], d[4], d[5]],
        angular_acceleration: [d[6], d[7], d[8]],
    }
}

/// `synthetic()` from tests/motion.py.
pub fn synthetic(t: f64) -> (Drive, f64) {
    let s = |hz: f64, phase: f64| (2.0 * PI * hz * t + phase).sin();
    let r = if t / 0.3 < 1.0 { t / 0.3 } else { 1.0 };
    let ramp = r * r;
    let d = [
        3.0 * s(1.4, 0.0),
        9.0 * s(2.8, 0.4),
        4.0 * s(2.8, 1.1),
        0.8 * s(2.8, 0.0),
        2.2 * s(1.4, 0.7),
        0.7 * s(1.4, 2.0),
        14.0 * s(2.8, 1.6),
        19.0 * s(1.4, 2.2),
        6.0 * s(1.4, 3.5),
    ];
    let mut d = d.map(|x| ramp * x);
    d[1] -= GRAVITY;
    (drive(d), ramp * 0.9 * s(1.4, 0.2))
}

/// The input of `test_violent_input_stays_bounded` at step `i`.
pub fn violent(i: usize) -> (Drive, f64) {
    let s = if i / 6 % 2 == 1 { 1.0 } else { -1.0 };
    let d = [
        60.0 * s,
        -9.8 + 80.0 * s,
        60.0 * s,
        12.0 * s,
        12.0,
        -12.0 * s,
        300.0 * s,
        300.0,
        300.0 * s,
    ];
    (drive(d), s)
}

/// The drive and arm swing of the mirror image across the body's midplane.
pub fn mirror_input(drive: &Drive, arm: f64) -> (Drive, f64) {
    let [f, w, a] = [
        drive.specific_force,
        drive.angular_velocity,
        drive.angular_acceleration,
    ];
    let mirrored = Drive {
        specific_force: [-f[0], f[1], f[2]],
        angular_velocity: [w[0], -w[1], -w[2]],
        angular_acceleration: [a[0], -a[1], -a[2]],
    };
    (mirrored, -arm)
}

pub fn mirror_points(points: &Points) -> Points {
    Points::from(points.as_array().map(|[x, y, z]| [-x, y, z]))
}

pub fn max_abs(points: &Points) -> f64 {
    points
        .as_array()
        .iter()
        .flatten()
        .fold(0.0, |m: f64, x| m.max(x.abs()))
}
