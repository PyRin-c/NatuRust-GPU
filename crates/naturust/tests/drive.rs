use std::f64::consts::PI;

use naturust::{arm_swing, drive_from_poses, Drive, Error};

type Rotation = [[f64; 3]; 3];

const IDENTITY: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn yaw(a: f64) -> Rotation {
    [
        [a.cos(), 0.0, a.sin()],
        [0.0, 1.0, 0.0],
        [-a.sin(), 0.0, a.cos()],
    ]
}

fn flat(d: &Drive) -> [f64; 9] {
    let [f, w, a] = [d.specific_force, d.angular_velocity, d.angular_acceleration];
    [f[0], f[1], f[2], w[0], w[1], w[2], a[0], a[1], a[2]]
}

fn assert_close(actual: &Drive, expected: [f64; 9], tol: f64) {
    let got = flat(actual);
    for (g, e) in got.iter().zip(expected) {
        assert!((g - e).abs() <= tol, "got {got:?}, expected {expected:?}");
    }
}

fn assert_invalid(result: Result<Vec<Drive>, Error>) {
    match result {
        Err(Error::InvalidPoses { .. }) => {}
        other => panic!("expected InvalidPoses, got {other:?}"),
    }
}

#[test]
fn arm_swing_divides_the_difference_by_62_and_clamps() {
    assert_eq!(arm_swing(31.0, -31.0), 1.0);
    assert_eq!(arm_swing(-31.0, 31.0), -1.0);
    assert_eq!(arm_swing(90.0, -90.0), 1.0);
    assert_eq!(arm_swing(-90.0, 90.0), -1.0);
    assert_eq!(arm_swing(5.0, 5.0), 0.0);
    assert_eq!(arm_swing(15.5, 0.0), 0.25);
}

#[test]
fn arm_swing_of_nan_is_one_like_the_reference() {
    assert_eq!(arm_swing(f64::NAN, 0.0), 1.0);
    assert_eq!(arm_swing(0.0, f64::NAN), 1.0);
    assert_eq!(arm_swing(f64::INFINITY, f64::INFINITY), 1.0);
    assert_eq!(arm_swing(f64::INFINITY, 0.0), 1.0);
    assert_eq!(arm_swing(f64::NEG_INFINITY, 0.0), -1.0);
}

#[test]
fn poses_at_rest() {
    let drives = drive_from_poses(&[[0.0, 1.2, 0.0]; 5], &[yaw(0.0); 5], 60.0, false).unwrap();
    assert_eq!(drives.len(), 5);
    for d in &drives {
        assert_close(d, flat(&Drive::AT_REST), 1e-12);
    }
}

#[test]
fn poses_in_a_loop_match_the_exact_derivatives() {
    let n = 60;
    let w = 2.0 * PI;
    let t = |i: usize| w * i as f64 / n as f64;
    let positions: Vec<[f64; 3]> = (0..n).map(|i| [0.0, 0.05 * t(i).cos(), 0.0]).collect();
    let rotations: Vec<Rotation> = (0..n).map(|i| yaw(0.3 * t(i).sin())).collect();
    let drives = drive_from_poses(&positions, &rotations, n as f64, true).unwrap();
    assert_eq!(drives.len(), n);
    for (i, d) in drives.iter().enumerate() {
        let t = t(i);
        let exact = [
            0.0,
            0.05 * w * w * t.cos() - 9.80665,
            0.0,
            0.0,
            0.3 * w * t.cos(),
            0.0,
            0.0,
            -0.3 * w * w * t.sin(),
            0.0,
        ];
        assert_close(d, exact, 0.05);
    }
}

#[test]
fn poses_without_a_loop_turning_at_a_constant_rate() {
    let fps = 30.0;
    let rate = 0.6;
    let rotations: Vec<Rotation> = (0..8).map(|i| yaw(rate * i as f64 / fps)).collect();
    let drives = drive_from_poses(&[[0.1, 1.0, -0.2]; 8], &rotations, fps, false).unwrap();
    assert_eq!(drives.len(), 8);
    for d in &drives {
        assert_close(d, [0.0, -9.80665, 0.0, 0.0, rate, 0.0, 0.0, 0.0, 0.0], 1e-9);
    }
}

#[test]
fn a_short_loop_extends_periodically_by_12_frames() {
    let n = 5;
    let positions: Vec<[f64; 3]> = (0..n)
        .map(|i| {
            [
                0.01 * i as f64,
                1.0 + 0.02 * (i * i) as f64,
                -0.03 * i as f64,
            ]
        })
        .collect();
    let rotations: Vec<Rotation> = (0..n).map(|i| yaw(0.1 * (i as f64).sin())).collect();
    let looped = drive_from_poses(&positions, &rotations, 50.0, true).unwrap();

    let index: Vec<usize> = (0..n + 24).map(|k| (k + n * 3 - 12) % n).collect();
    let ext_p: Vec<[f64; 3]> = index.iter().map(|&i| positions[i]).collect();
    let ext_r: Vec<Rotation> = index.iter().map(|&i| rotations[i]).collect();
    let full = drive_from_poses(&ext_p, &ext_r, 50.0, false).unwrap();

    assert_eq!(looped, full[12..12 + n].to_vec());
    let open = drive_from_poses(&positions, &rotations, 50.0, false).unwrap();
    assert_ne!(looped, open);
}

#[test]
fn a_loop_of_three_frames_at_rest() {
    let drives = drive_from_poses(&[[0.0, 1.2, 0.0]; 3], &[IDENTITY; 3], 24.0, true).unwrap();
    assert_eq!(drives.len(), 3);
    for d in &drives {
        assert_close(d, flat(&Drive::AT_REST), 1e-12);
    }
}

#[test]
fn rejects_fewer_than_three_frames() {
    for looped in [false, true] {
        assert_invalid(drive_from_poses(
            &[[0.0; 3]; 2],
            &[IDENTITY; 2],
            60.0,
            looped,
        ));
        assert_invalid(drive_from_poses(&[], &[], 60.0, looped));
    }
}

#[test]
fn rejects_a_different_number_of_rotations() {
    assert_invalid(drive_from_poses(
        &[[0.0; 3]; 4],
        &[IDENTITY; 5],
        60.0,
        false,
    ));
}

#[test]
fn rejects_non_finite_positions_and_rotations() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut positions = [[0.0; 3]; 4];
        positions[2][1] = bad;
        assert_invalid(drive_from_poses(&positions, &[IDENTITY; 4], 60.0, false));

        let mut rotations = [IDENTITY; 4];
        rotations[3][2][0] = bad;
        assert_invalid(drive_from_poses(&[[0.0; 3]; 4], &rotations, 60.0, true));
    }
}

#[test]
fn rejects_fps_that_is_not_positive_and_finite() {
    for fps in [0.0, -0.0, -60.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_invalid(drive_from_poses(&[[0.0; 3]; 4], &[IDENTITY; 4], fps, false));
    }
}

#[test]
fn rejects_fps_whose_squared_step_is_zero_or_infinite() {
    for fps in [1e200, 1e-200, f64::MIN_POSITIVE] {
        assert_invalid(drive_from_poses(&[[0.0; 3]; 4], &[IDENTITY; 4], fps, false));
    }
}

#[test]
fn rejects_a_half_turn_between_frames() {
    let half_turn = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]];
    let rotations = [IDENTITY, IDENTITY, half_turn, half_turn];
    assert_invalid(drive_from_poses(&[[0.0; 3]; 4], &rotations, 60.0, false));
}

#[test]
fn rejects_a_zero_matrix() {
    let rotations = [IDENTITY, [[0.0; 3]; 3], IDENTITY];
    assert_invalid(drive_from_poses(&[[0.0; 3]; 3], &rotations, 60.0, false));
}
