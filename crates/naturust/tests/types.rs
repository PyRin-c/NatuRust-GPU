use naturust::{
    Condition, Drive, Error, Options, Point, Points, Side, Volume, DAMPING_RANGE, GRAVITY,
    MAX_VOLUME_ML, SOFTNESS_RANGE, VOLUMES_ML,
};

// Copied from src/natupy/model.py.
const REF_VOLUMES_ML: [f64; 9] = [
    100.0, 200.0, 300.0, 400.0, 534.21, 635.07, 743.54, 859.93, 984.55,
];
const REF_CONDITIONS: [&str; 4] = ["none", "bra", "sports", "bikini"];
const REF_POINTS: [&str; 19] = [
    "T1", "T2", "U1", "U2", "U3", "U4", "U5", "M1", "M2", "M3", "M4", "M5", "N1", "N2", "N3", "N4",
    "N5", "B2", "B3",
];
const REF_AT_REST: [f64; 9] = [0.0, -9.80665, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

#[test]
fn constants_match_reference() {
    assert_eq!(GRAVITY, 9.80665);
    assert_eq!(VOLUMES_ML, REF_VOLUMES_ML);
    assert_eq!(MAX_VOLUME_ML, 984.55);
    assert_eq!(SOFTNESS_RANGE, 1.0..=2.0);
    assert_eq!(DAMPING_RANGE, 0.25..=1.0);
}

#[test]
fn volumes_follow_volumes_ml_in_order() {
    let ml: Vec<f64> = Volume::ALL.iter().map(|v| v.ml()).collect();
    assert_eq!(ml, REF_VOLUMES_ML);
}

#[test]
fn volume_accepts_exactly_listed_values() {
    for (v, ml) in Volume::ALL.into_iter().zip(VOLUMES_ML) {
        assert_eq!(Volume::try_from(ml), Ok(v));
    }
}

#[test]
fn volume_rejects_unlisted_values() {
    for ml in [500.0, 534.2, 534.210_000_000_1, 0.0, -100.0, f64::INFINITY] {
        assert_eq!(Volume::try_from(ml), Err(Error::UnknownVolume(ml)));
    }
    assert!(matches!(
        Volume::try_from(f64::NAN),
        Err(Error::UnknownVolume(x)) if x.is_nan()
    ));
}

#[test]
fn conditions_follow_reference_names_in_order() {
    let names: Vec<&str> = Condition::ALL.iter().map(|c| c.name()).collect();
    assert_eq!(names, REF_CONDITIONS);
    for c in Condition::ALL {
        assert_eq!(c.to_string(), c.name());
    }
}

#[test]
fn condition_parses_english_and_japanese_names() {
    let cases = [
        ("none", Condition::None),
        ("bra", Condition::Bra),
        ("sports", Condition::Sports),
        ("bikini", Condition::Bikini),
        ("なし", Condition::None),
        ("ブラ", Condition::Bra),
        ("スポブラ", Condition::Sports),
        ("ビキニ", Condition::Bikini),
    ];
    for (s, c) in cases {
        assert_eq!(s.parse::<Condition>(), Ok(c), "{s}");
    }
}

#[test]
fn condition_rejects_unknown_names() {
    for s in ["corset", "", "None", "BRA", " bra"] {
        assert_eq!(
            s.parse::<Condition>(),
            Err(Error::UnknownCondition(s.to_string()))
        );
    }
}

#[test]
fn points_follow_reference_names_in_order() {
    let names: Vec<&str> = Point::ALL.iter().map(|p| p.name()).collect();
    assert_eq!(names, REF_POINTS);
    assert_eq!(Point::ALL[0], Point::T1);
    assert_eq!(Point::ALL[18], Point::B3);
}

#[test]
fn drive_at_rest_matches_reference() {
    let d = Drive::AT_REST;
    let flat: Vec<f64> = d
        .specific_force
        .iter()
        .chain(&d.angular_velocity)
        .chain(&d.angular_acceleration)
        .copied()
        .collect();
    assert_eq!(flat, REF_AT_REST);
}

#[test]
fn points_index_by_point_in_reference_order() {
    let mut raw = [[0.0; 3]; 19];
    for (i, row) in raw.iter_mut().enumerate() {
        *row = [i as f64, 10.0 * i as f64, -(i as f64)];
    }
    let points = Points::from(raw);
    assert_eq!(points.as_array(), &raw);
    for (i, p) in Point::ALL.into_iter().enumerate() {
        assert_eq!(points[p], raw[i]);
    }
    let pairs: Vec<(Point, [f64; 3])> = points.iter().map(|(p, x)| (p, *x)).collect();
    let expected: Vec<(Point, [f64; 3])> = Point::ALL.into_iter().zip(raw).collect();
    assert_eq!(pairs, expected);
}

#[test]
fn options_default_is_left_unit_softness_and_damping() {
    let o = Options::default();
    assert_eq!(o.side, Side::Left);
    assert_eq!(o.softness, 1.0);
    assert_eq!(o.damping, 1.0);
}

#[test]
fn error_implements_std_error_with_messages() {
    fn assert_std_error<E: std::error::Error + Send + Sync + 'static>() {}
    assert_std_error::<Error>();

    let cases = [
        (Error::NotAdult, "adult"),
        (Error::UnknownVolume(500.0), "500"),
        (Error::UnknownCondition("corset".into()), "corset"),
        (
            Error::OutOfRange {
                name: "softness",
                value: 3.0,
            },
            "softness",
        ),
        (
            Error::InvalidStep {
                frame: Some(7),
                reason: "dt must be positive",
            },
            "frame 7",
        ),
        (
            Error::ArmOutOfRange {
                frame: None,
                value: 2.0,
            },
            "arm",
        ),
        (
            Error::LengthMismatch {
                expected: 3,
                actual: 2,
            },
            "3",
        ),
        (Error::InvalidVertexMap { reason: "size" }, "size"),
        (Error::InvalidPoses { reason: "fps" }, "fps"),
    ];
    for (e, needle) in cases {
        let msg = e.to_string();
        assert!(msg.contains(needle), "{msg:?} lacks {needle:?}");
    }
}
