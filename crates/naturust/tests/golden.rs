//! N1: the 36 cases of tests/golden.json, recorded from the reference implementation.
mod common;

use std::collections::HashMap;

use common::{cases, left, synthetic, DT, STEPS};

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
        assert!(expected.iter().all(|e| e.len() == 57), "{key}");
        let worst = rows
            .iter()
            .zip(expected)
            .flat_map(|(row, e)| row.iter().flatten().zip(e).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        assert!(worst < TOLERANCE_MM, "{key}: off by {worst} mm");
    }
}
