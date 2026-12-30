//! N1: the 36 cases of tests/golden.json, recorded from the reference implementation.
mod common;

use std::collections::HashMap;

use common::{cases, left, synthetic, DT, STEPS};
use naturust::Point;

const TOLERANCE_MM: f64 = 1e-6;

fn golden() -> HashMap<String, Vec<Vec<f64>>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden.json");
    let text: String = std::fs::read_to_string(path)
        .expect("tests/golden.json")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let parts: Vec<&str> = text.split('"').collect();
    parts[1..]
        .chunks(2)
        .map(|pair| {
            let body = pair[1]
                .trim_start_matches(":[[")
                .trim_end_matches(['}', ','])
                .trim_end_matches("]]");
            let rows = body
                .split("],[")
                .map(|row| row.split(',').map(|x| x.parse().expect("number")).collect())
                .collect();
            (pair[0].to_string(), rows)
        })
        .collect()
}

#[test]
fn matches_the_recorded_reference_output() {
    let golden = golden();
    assert_eq!(golden.len(), 36);
    for (volume, condition) in cases() {
        let mut model = left(volume, condition);
        let mut rows = Vec::new();
        for i in 0..STEPS {
            let (drive, arm) = synthetic(i as f64 * DT);
            let moved = model.step(DT, &drive, arm).expect("valid step");
            if i % 20 == 19 {
                rows.push(moved.as_array().map(|p| p.map(|x| 1000.0 * x)));
            }
        }
        let key = format!("{}_{}", volume.ml(), condition);
        let expected = &golden[&key];
        assert_eq!(expected.len(), rows.len(), "{key}");
        for (i, (row, reference)) in rows.iter().zip(expected).enumerate() {
            assert_frame_matches(row, reference, &key, i * 20 + 20);
        }
    }
}

fn assert_frame_matches(row: &[[f64; 3]; 19], reference: &[f64], case: &str, frame: usize) {
    assert_eq!(reference.len(), row.len() * 3, "{case}, frame {frame}");
    for (i, (a, b)) in row.iter().flatten().zip(reference).enumerate() {
        let point = Point::ALL[i / 3].name();
        let axis = ["x", "y", "z"][i % 3];
        assert!(
            a.is_finite() && b.is_finite(),
            "{case}, frame {frame}, {point} {axis}: {a} or {b} is not finite"
        );
        assert!(
            (a - b).abs() < TOLERANCE_MM,
            "{case}, frame {frame}, {point} {axis}: {a} mm vs {b} mm"
        );
    }
}

#[test]
fn rejects_nonfinite_components_after_finite_values() {
    let row = [[0.0; 3]; 19];
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut reference = [0.0; 57];
        reference[56] = value;
        assert!(
            std::panic::catch_unwind(|| assert_frame_matches(&row, &reference, "test", 20))
                .is_err()
        );

        let mut actual = row;
        actual[18][2] = value;
        assert!(
            std::panic::catch_unwind(|| assert_frame_matches(&actual, &[0.0; 57], "test", 20))
                .is_err()
        );
    }
}

#[test]
#[should_panic(expected = "test, frame 20")]
fn rejects_a_missing_component() {
    assert_frame_matches(&[[0.0; 3]; 19], &[0.0; 56], "test", 20);
}
