//! Replays the motions that tools/dump_dynamics.py recorded from natupy on Python 3.11.
use std::path::{Path, PathBuf};

use super::{substeps, Dynamics, DOF, MAX_STEP};
use crate::coefficients::coefficients;
use crate::{Condition, Volume};

const Z_TOLERANCE: f64 = 1e-12;
const V_TOLERANCE: f64 = 1e-10;
const REQUIRED: [&str; 4] = ["100_none", "400_bra", "743.54_sports", "984.55_bra"];

/// Set `NATURUST_DYNAMICS_DIR` to compare with another dump, for example all 36 cases.
fn fixture_dir() -> PathBuf {
    std::env::var_os("NATURUST_DYNAMICS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/dynamics"),
        PathBuf::from,
    )
}

fn fixtures() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(fixture_dir())
        .expect("fixture directory")
        .map(|entry| entry.expect("directory entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "txt"))
        .collect();
    paths.sort();
    paths
}

fn case(path: &Path) -> (Volume, Condition) {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .expect("file name");
    let (volume, condition) = stem.split_once('_').expect("<volume>_<condition>");
    (
        Volume::try_from(volume.parse::<f64>().expect("volume")).expect("known volume"),
        condition.parse().expect("known condition"),
    )
}

fn numbers<const N: usize>(fields: &[&str]) -> [f64; N] {
    assert_eq!(fields.len(), N, "field count");
    std::array::from_fn(|i| fields[i].parse().expect("number"))
}

#[derive(Default)]
struct Replay {
    steps: usize,
    max_z: f64,
    max_v: f64,
    beyond_stop: usize,
    sensitive_dt: usize,
}

fn replay(path: &Path) -> Replay {
    let (volume, condition) = case(path);
    let c = &coefficients(volume, condition).dynamics;
    let text = std::fs::read_to_string(path).expect("fixture");
    let mut dynamics = None;
    let mut last = None;
    let mut result = Replay::default();
    for (line, fields) in text
        .lines()
        .map(|l| l.split(' ').collect::<Vec<_>>())
        .enumerate()
    {
        let at = format!("{}:{}", path.display(), line + 1);
        match fields[0] {
            "reset" => {
                let [softness, damping] = numbers(&fields[1..]);
                dynamics = Some(Dynamics::new(c, softness, damping));
                last = None;
            }
            "tune" => {
                let [softness, damping] = numbers(&fields[1..]);
                dynamics.as_mut().expect(&at).tune(softness, damping);
            }
            "first" => {
                let values: [f64; 10] = numbers(&fields[1..]);
                last = Some((numbers::<9>(&fields[1..10]), values[9]));
            }
            "step" => {
                let values: [f64; 22] = numbers(&fields[1..]);
                let (dt, arm, n) = (values[0], values[10], values[11]);
                let drive: [f64; 9] = numbers(&fields[2..11]);
                let (drive0, arm0) = last.expect(&at);
                assert_eq!(substeps(dt) as f64, n, "{at}: substeps for dt = {dt:?}");
                if (dt / MAX_STEP).ceil() != n {
                    result.sensitive_dt += 1;
                }
                let dynamics = dynamics.as_mut().expect(&at);
                dynamics.step(dt, &drive0, &drive, arm0, arm);
                for k in 0..DOF {
                    let (z, v) = (values[12 + k], values[17 + k]);
                    let (dz, dv) = ((dynamics.z()[k] - z).abs(), (dynamics.v()[k] - v).abs());
                    assert!(
                        dz < Z_TOLERANCE,
                        "{at}: z[{k}] = {:?}, want {z:?}",
                        dynamics.z()[k]
                    );
                    assert!(
                        dv < V_TOLERANCE,
                        "{at}: v[{k}] = {:?}, want {v:?}",
                        dynamics.v()[k]
                    );
                    result.max_z = result.max_z.max(dz);
                    result.max_v = result.max_v.max(dv);
                }
                let size = values[12..17].iter().map(|z| z * z).sum::<f64>().sqrt();
                if size > c.stop_radius {
                    result.beyond_stop += 1;
                }
                result.steps += 1;
                last = Some((drive, arm));
            }
            other => panic!("{at}: unknown event {other:?}"),
        }
    }
    result
}

#[test]
fn z_and_v_match_the_reference_implementation() {
    let paths = fixtures();
    let stems: Vec<_> = paths
        .iter()
        .filter_map(|p| p.file_stem()?.to_str())
        .collect();
    for required in REQUIRED {
        assert!(stems.contains(&required), "missing fixture {required}");
    }
    let (mut max_z, mut max_v, mut beyond_stop) = (0.0f64, 0.0f64, 0);
    for path in &paths {
        let replay = replay(path);
        assert!(replay.steps > 0, "{}: no steps", path.display());
        assert!(
            replay.sensitive_dt > 0,
            "{}: no dt where - 1e-9 matters",
            path.display()
        );
        max_z = max_z.max(replay.max_z);
        max_v = max_v.max(replay.max_v);
        beyond_stop += replay.beyond_stop;
    }
    assert!(beyond_stop > 0, "no step ends beyond stop.radius");
    eprintln!(
        "{} cases, max |dz| = {max_z:e}, max |dv| = {max_v:e}, {beyond_stop} steps beyond stop",
        paths.len()
    );
}

#[test]
fn substeps_follow_the_reference_near_multiples_of_2_ms() {
    assert_eq!(substeps(1e-6), 1);
    assert_eq!(substeps(0.002), 1);
    assert_eq!(substeps(0.004), 2);
    assert_eq!(substeps(0.004000001), 3);
    assert_eq!(substeps(1.0 / 60.0), 9);
    // 10.05 - 10.04 = 0.010000000000001563: without the 1e-9 this gives 6.
    assert_eq!(substeps(1005.0 / 100.0 - 1004.0 / 100.0), 5);
}
