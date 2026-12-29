mod common;

use common::{
    cases, drive, left, max_abs, mirror_input, mirror_points, model, right, synthetic, violent, DT,
};
use naturust::{Condition, Drive, Error, Options, Point, Points, Side, SwayModel, Volume};

fn run(model: &mut SwayModel, steps: usize) -> Vec<Points> {
    (0..steps)
        .map(|i| {
            let (drive, arm) = synthetic(i as f64 * DT);
            model.step(DT, &drive, arm).expect("valid step")
        })
        .collect()
}

#[test]
fn standing_still_does_not_move() {
    for (volume, condition) in cases() {
        let mut model = left(volume, condition);
        let mut moved = Points::default();
        for _ in 0..30 {
            moved = model.step(1.0 / 60.0, &Drive::AT_REST, 0.0).unwrap();
        }
        assert!(max_abs(&moved) < 1e-9, "{volume:?} {condition:?}");
    }
}

#[test]
fn first_step_starts_from_its_own_input() {
    let (drive, arm) = synthetic(0.7);
    let mut a = left(Volume::Ml400, Condition::None);
    let mut b = left(Volume::Ml400, Condition::None);
    a.step(DT, &Drive::AT_REST, 0.0).unwrap();
    let after_rest = a.step(DT, &drive, arm).unwrap();
    let first = b.step(DT, &drive, arm).unwrap();
    assert_ne!(first, after_rest);
    assert_ne!(max_abs(&first), 0.0);
}

#[test]
fn right_is_the_mirror_image_of_left() {
    for (volume, condition) in cases() {
        let (mut l, mut r) = (left(volume, condition), right(volume, condition));
        assert_eq!(
            *r.rest(),
            mirror_points(l.rest()),
            "{volume:?} {condition:?}"
        );
        for i in 0..60 {
            let (drive, arm) = synthetic(i as f64 * DT);
            let (mirrored, mirrored_arm) = mirror_input(&drive, arm);
            let a = l.step(DT, &drive, arm).unwrap();
            let b = r.step(DT, &mirrored, mirrored_arm).unwrap();
            assert_eq!(b, mirror_points(&a), "{volume:?} {condition:?} step {i}");
        }
    }
}

#[test]
fn rest_is_the_standing_shape_and_positions_add_to_it() {
    let model = left(Volume::Ml400, Condition::Bra);
    let rest = *model.rest();
    assert!(rest.as_array().iter().flatten().all(|x| x.is_finite()));
    assert!(
        rest[Point::N3][2] > rest[Point::T1][2],
        "the tip is in front"
    );
    let displacement = Points::from(std::array::from_fn(|i| [i as f64, 0.5, -1.0]));
    let moved = model.positions(&displacement);
    for (point, p) in moved.iter() {
        let (r, d) = (rest[point], displacement[point]);
        assert_eq!(*p, [r[0] + d[0], r[1] + d[1], r[2] + d[2]]);
    }
}

#[test]
fn violent_input_stays_bounded() {
    let options = Options {
        softness: 2.0,
        damping: 0.25,
        ..Options::default()
    };
    for (volume, condition) in cases() {
        let mut model = model(volume, condition, options);
        for i in 0..120 {
            let (drive, arm) = violent(i);
            let moved = model.step(1.0 / 60.0, &drive, arm).unwrap();
            let all = moved.as_array().iter().flatten();
            assert!(
                all.clone().all(|x| x.is_finite()) && max_abs(&moved) < 0.3,
                "{volume:?} {condition:?} step {i}"
            );
        }
    }
}

#[test]
fn reset_repeats_the_same_motion() {
    let mut model = left(Volume::Ml200, Condition::Bra);
    let first = run(&mut model, 40);
    model.reset();
    assert_eq!(run(&mut model, 40), first);
}

#[test]
fn huge_input_does_not_panic_and_reset_recovers() {
    let mut model = left(Volume::Ml400, Condition::Bra);
    let mut fresh = left(Volume::Ml400, Condition::Bra);
    run(&mut model, 10);
    for i in 0..5 {
        let x = if i % 2 == 0 { 1e200 } else { -1e200 };
        let moved = model.step(DT, &drive([x; 9]), 1.0);
        assert!(moved.is_ok(), "a finite input is valid: {moved:?}");
    }
    model.reset();
    assert_eq!(run(&mut model, 20), run(&mut fresh, 20));
}

#[test]
fn only_adults() {
    for options in [
        Options::default(),
        Options {
            side: Side::Right,
            ..Options::default()
        },
    ] {
        let made = SwayModel::new(Volume::Ml400, Condition::None, false, options);
        assert_eq!(made.err(), Some(Error::NotAdult));
    }
}

#[test]
fn new_rejects_softness_and_damping_out_of_range() {
    let bad = [
        ("softness", 0.9),
        ("softness", 2.1),
        ("softness", f64::NAN),
        ("damping", 0.2),
        ("damping", 1.1),
        ("damping", f64::NAN),
    ];
    for (name, value) in bad {
        let mut options = Options::default();
        match name {
            "softness" => options.softness = value,
            _ => options.damping = value,
        }
        let err = SwayModel::new(Volume::Ml400, Condition::None, true, options).unwrap_err();
        assert!(
            matches!(err, Error::OutOfRange { name: n, value: v } if n == name && v.to_bits() == value.to_bits()),
            "{name} = {value}: {err:?}"
        );
    }
    for (softness, damping) in [(1.0, 0.25), (2.0, 1.0)] {
        let options = Options {
            softness,
            damping,
            ..Options::default()
        };
        assert!(SwayModel::new(Volume::Ml400, Condition::None, true, options).is_ok());
    }
}

fn assert_rejected(model: &mut SwayModel, dt: f64, drive: &Drive, arm: f64) -> Error {
    let before = model.clone();
    let err = model.step(dt, drive, arm).unwrap_err();
    let mut unchanged = before;
    let (next, next_arm) = synthetic(0.5);
    assert_eq!(
        model.step(DT, &next, next_arm),
        unchanged.step(DT, &next, next_arm),
        "state changed after {err:?}"
    );
    err
}

#[test]
fn step_rejects_invalid_input_without_changing_state() {
    let mut model = left(Volume::Ml400, Condition::Bra);
    run(&mut model, 30);
    let (good, arm) = synthetic(0.3);
    for dt in [0.0, -DT, f64::NAN, f64::INFINITY, 3600.000001, 1e9] {
        let err = assert_rejected(&mut model, dt, &good, arm);
        assert!(
            matches!(err, Error::InvalidStep { frame: None, .. }),
            "dt = {dt}: {err:?}"
        );
    }
    for k in 0..9 {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut d = [0.0; 9];
            d[k] = x;
            let err = assert_rejected(&mut model, DT, &drive(d), arm);
            assert!(
                matches!(err, Error::InvalidStep { frame: None, .. }),
                "drive[{k}] = {x}: {err:?}"
            );
        }
    }
    for p in [f64::NAN, f64::INFINITY] {
        let err = assert_rejected(&mut model, DT, &good, p);
        assert!(
            matches!(err, Error::InvalidStep { frame: None, .. }),
            "arm = {p}: {err:?}"
        );
    }
    for p in [1.5, -1.00002] {
        let err = assert_rejected(&mut model, DT, &good, p);
        assert_eq!(
            err,
            Error::ArmOutOfRange {
                frame: None,
                value: p
            }
        );
    }
    assert!(model.step(DT, &good, 1.00001).is_ok());
    assert!(model.step(DT, &good, -1.00001).is_ok());
}

#[test]
fn step_rejects_invalid_input_on_the_first_call_too() {
    let mut model = right(Volume::Ml743_54, Condition::Sports);
    let (good, arm) = synthetic(0.3);
    assert_rejected(&mut model, 0.0, &good, arm);
    assert_rejected(&mut model, DT, &good, 2.0);
}

#[test]
fn tune_keeps_both_values_when_either_is_out_of_range() {
    let mut model = left(Volume::Ml400, Condition::None);
    for (softness, damping) in [
        (Some(1.5), Some(1.1)),
        (Some(0.5), Some(0.5)),
        (Some(f64::NAN), None),
        (None, Some(f64::NAN)),
    ] {
        let err = model.tune(softness, damping).unwrap_err();
        assert!(matches!(err, Error::OutOfRange { .. }), "{err:?}");
        assert_eq!((model.softness(), model.damping()), (1.0, 1.0));
    }
    model.tune(Some(1.5), None).unwrap();
    model.tune(None, Some(0.5)).unwrap();
    assert_eq!((model.softness(), model.damping()), (1.5, 0.5));
}

#[test]
fn rejected_tune_does_not_change_the_motion() {
    let mut a = left(Volume::Ml400, Condition::None);
    let mut b = left(Volume::Ml400, Condition::None);
    run(&mut a, 30);
    run(&mut b, 30);
    assert!(b.tune(Some(1.8), Some(0.1)).is_err());
    assert_eq!(run(&mut a, 30), run(&mut b, 30));
}

fn tip_range(softness: f64, damping: f64) -> f64 {
    let options = Options {
        softness,
        damping,
        ..Options::default()
    };
    let mut model = model(Volume::Ml400, Condition::Bra, options);
    let y: Vec<f64> = run(&mut model, 480)[240..]
        .iter()
        .map(|p| p[Point::N3][1])
        .collect();
    y.iter().fold(f64::MIN, |m, &x| m.max(x)) - y.iter().fold(f64::MAX, |m, &x| m.min(x))
}

#[test]
fn softness_and_damping_strengthen_the_sway() {
    let standard = tip_range(1.0, 1.0);
    assert!(standard < tip_range(1.3, 1.0) && tip_range(1.3, 1.0) < tip_range(2.0, 1.0));
    assert!(standard < tip_range(1.0, 0.5) && tip_range(1.0, 0.5) < tip_range(1.0, 0.25));
}

#[test]
fn tuning_during_motion_does_not_jump_and_survives_reset() {
    let mut a = left(Volume::Ml400, Condition::None);
    let mut b = left(Volume::Ml400, Condition::None);
    run(&mut a, 60);
    run(&mut b, 60);
    b.tune(Some(2.0), None).unwrap();
    b.tune(None, Some(0.25)).unwrap();
    assert_eq!((b.softness(), b.damping()), (2.0, 0.25));
    let (drive, arm) = synthetic(60.0 * DT);
    let x = a.step(1e-4, &drive, arm).unwrap();
    let y = b.step(1e-4, &drive, arm).unwrap();
    let jump = x
        .as_array()
        .iter()
        .flatten()
        .zip(y.as_array().iter().flatten());
    assert!(jump.fold(0.0, |m: f64, (u, v)| m.max((u - v).abs())) < 1e-4);
    b.reset();
    let options = Options {
        softness: 2.0,
        damping: 0.25,
        ..Options::default()
    };
    let mut c = model(Volume::Ml400, Condition::None, options);
    assert_eq!(run(&mut b, 20), run(&mut c, 20));
}

#[test]
fn clones_do_not_share_state() {
    fn shareable<T: Clone + Send + Sync>() {}
    shareable::<SwayModel>();
    let mut a = left(Volume::Ml400, Condition::Bra);
    run(&mut a, 20);
    let mut b = a.clone();
    let (drive, arm) = violent(3);
    a.step(DT, &drive, arm).unwrap();
    let mut fresh = left(Volume::Ml400, Condition::Bra);
    run(&mut fresh, 20);
    assert_eq!(run(&mut b, 10), run(&mut fresh, 10));
}

#[test]
fn reports_what_it_was_made_with() {
    let options = Options {
        side: Side::Right,
        softness: 1.25,
        damping: 0.75,
    };
    let model = model(Volume::Ml534_21, Condition::Bikini, options);
    assert_eq!(model.volume(), Volume::Ml534_21);
    assert_eq!(model.condition(), Condition::Bikini);
    assert_eq!(model.side(), Side::Right);
    assert_eq!((model.softness(), model.damping()), (1.25, 0.75));
}
