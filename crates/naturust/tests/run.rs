mod common;

use common::{cases, left, model, right, synthetic, DT};
use naturust::{Condition, Drive, Error, Options, Points, Side, SwayModel, Volume};

fn bits(points: &Points) -> [[u64; 3]; 19] {
    points.as_array().map(|p| p.map(f64::to_bits))
}

fn inputs(frames: std::ops::Range<usize>) -> (Vec<Drive>, Vec<f64>) {
    frames.map(|i| synthetic(i as f64 * DT)).unzip()
}

fn run(model: &mut SwayModel, frames: std::ops::Range<usize>) -> Vec<Points> {
    let (drives, arms) = inputs(frames);
    let mut out = vec![Points::default(); drives.len()];
    model.run(DT, &drives, &arms, &mut out).expect("valid run");
    out
}

fn step(model: &mut SwayModel, frames: std::ops::Range<usize>) -> Vec<Points> {
    frames
        .map(|i| {
            let (drive, arm) = synthetic(i as f64 * DT);
            model.step(DT, &drive, arm).expect("valid step")
        })
        .collect()
}

fn models(volume: Volume, condition: Condition) -> [SwayModel; 2] {
    [left(volume, condition), right(volume, condition)]
}

#[test]
fn run_matches_repeated_step_bit_for_bit() {
    for (volume, condition) in cases() {
        for (mut a, mut b) in models(volume, condition)
            .into_iter()
            .zip(models(volume, condition))
        {
            let side = a.side();
            let expected = step(&mut a, 0..121);
            let mut got = run(&mut b, 0..60);
            got.extend(run(&mut b, 60..120));
            got.extend(step(&mut b, 120..121));
            for (i, (e, g)) in expected.iter().zip(&got).enumerate() {
                assert_eq!(
                    bits(g),
                    bits(e),
                    "{volume:?} {condition:?} {side:?} frame {i}"
                );
            }
        }
    }
}

#[test]
fn run_continues_from_earlier_steps() {
    let mut a = left(Volume::Ml400, Condition::Bra);
    let mut b = a.clone();
    let expected = step(&mut a, 0..90);
    let mut got = step(&mut b, 0..30);
    got.extend(run(&mut b, 30..90));
    for (i, (e, g)) in expected.iter().zip(&got).enumerate() {
        assert_eq!(bits(g), bits(e), "frame {i}");
    }
}

#[test]
fn empty_run_changes_nothing() {
    let mut a = left(Volume::Ml400, Condition::None);
    let mut b = a.clone();
    step(&mut a, 0..10);
    step(&mut b, 0..10);
    b.run(DT, &[], &[], &mut []).unwrap();
    assert_eq!(
        bits(&step(&mut b, 10..11)[0]),
        bits(&step(&mut a, 10..11)[0])
    );
}

#[test]
fn empty_run_still_rejects_a_bad_dt() {
    for dt in [0.0, f64::NAN, 3600.5] {
        assert!(matches!(
            rejected(dt, &[], &[], 0),
            Error::InvalidStep { frame: None, .. }
        ));
    }
}

/// Runs a warmed-up model on broken input and checks that neither its state nor `out` moved.
fn rejected(dt: f64, drives: &[Drive], arms: &[f64], out_len: usize) -> Error {
    let options = Options {
        side: Side::Right,
        ..Options::default()
    };
    let mut a = model(Volume::Ml400, Condition::Bra, options);
    step(&mut a, 0..10);
    let mut b = a.clone();
    let sentinel = Points::from([[42.0; 3]; 19]);
    let mut out = vec![sentinel; out_len];
    let err = a.run(dt, drives, arms, &mut out).unwrap_err();
    assert!(out.iter().all(|p| *p == sentinel), "out was written");
    assert_eq!(
        bits(&step(&mut a, 10..11)[0]),
        bits(&step(&mut b, 10..11)[0]),
        "state changed"
    );
    err
}

#[test]
fn invalid_frame_is_reported_and_changes_nothing() {
    let (drives, arms) = inputs(10..30);
    let n = drives.len();

    let mut nan = drives.clone();
    nan[7].angular_velocity[1] = f64::NAN;
    assert!(matches!(
        rejected(DT, &nan, &arms, n),
        Error::InvalidStep { frame: Some(7), .. }
    ));

    let mut infinite = arms.clone();
    infinite[12] = f64::INFINITY;
    assert!(matches!(
        rejected(DT, &drives, &infinite, n),
        Error::InvalidStep {
            frame: Some(12),
            ..
        }
    ));

    let mut wide = arms.clone();
    wide[5] = 1.5;
    wide[9] = f64::NAN;
    assert_eq!(
        rejected(DT, &drives, &wide, n),
        Error::ArmOutOfRange {
            frame: Some(5),
            value: 1.5
        }
    );

    for dt in [0.0, -DT, f64::NAN, 3600.5] {
        assert!(matches!(
            rejected(dt, &drives, &arms, n),
            Error::InvalidStep { frame: Some(0), .. }
        ));
    }
}

#[test]
fn length_mismatch_is_reported_and_changes_nothing() {
    let (drives, arms) = inputs(10..30);
    let n = drives.len();
    assert_eq!(
        rejected(DT, &drives, &arms[..n - 1], n),
        Error::LengthMismatch {
            expected: n,
            actual: n - 1
        }
    );
    assert_eq!(
        rejected(DT, &drives, &arms, n + 1),
        Error::LengthMismatch {
            expected: n,
            actual: n + 1
        }
    );
}
