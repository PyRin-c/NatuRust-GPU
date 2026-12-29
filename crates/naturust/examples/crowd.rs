//! How many people fit in one 60 fps frame on this machine.
//!
//! ```text
//! cargo run --release -p naturust --example crowd -- --adult [--people 1000] [--threads 1] [--frames 120]
//! cargo run --release -p naturust --example crowd -- --adult --find-max [--threads 1] [--frames 120]
//! ```

#[path = "support/crowd.rs"]
mod crowd;

use std::ffi::OsString;
use std::process::ExitCode;
use std::time::Instant;

use crowd::{Crowd, PersonFrame};

const FRAME_BUDGET_MS: f64 = 16.7;
const USAGE: &str = "usage: crowd --adult [--people N | --find-max] [--threads N] [--frames N]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    People(usize),
    FindMax,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Args {
    mode: Mode,
    threads: usize,
    frames: usize,
}

fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Args, String> {
    let mut args = args.into_iter().map(|a| a.to_string_lossy().into_owned());
    let (mut adult, mut find_max) = (false, false);
    let (mut people, mut threads, mut frames) = (None, 1, 120);
    while let Some(arg) = args.next() {
        let mut value = |min: usize| -> Result<usize, String> {
            let text = args.next().ok_or(format!("{arg} needs a value"))?;
            match text.parse::<usize>() {
                Ok(n) if n >= min => Ok(n),
                _ => Err(format!(
                    "{arg} must be an integer of at least {min}, got {text:?}"
                )),
            }
        };
        match arg.as_str() {
            "--adult" => adult = true,
            "--find-max" => find_max = true,
            "--people" => people = Some(value(1)?),
            "--threads" => threads = value(1)?,
            "--frames" => frames = value(2)?,
            _ => return Err(format!("unknown argument {arg:?}\n{USAGE}")),
        }
    }
    if !adult {
        return Err(format!("--adult is required\n{USAGE}"));
    }
    let mode = match (find_max, people) {
        (true, Some(_)) => return Err("--find-max cannot be used with --people".into()),
        (true, None) => Mode::FindMax,
        (false, people) => Mode::People(people.unwrap_or(1000)),
    };
    Ok(Args {
        mode,
        threads,
        frames,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Stats {
    median_ms: f64,
    p95_ms: f64,
}

/// Median and nearest-rank 95th percentile. `frame_ms` must not be empty.
fn stats(frame_ms: &[f64]) -> Stats {
    let mut sorted = frame_ms.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median_ms = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let rank = (0.95 * n as f64).ceil() as usize;
    Stats {
        median_ms,
        p95_ms: sorted[rank.max(1) - 1],
    }
}

/// Times `frames` frames of `people` people. The first frame does not advance the dynamics,
/// so it is left out of the statistics.
fn measure(people: usize, threads: usize, frames: usize) -> Stats {
    let mut crowd = Crowd::new(people);
    let mut out = vec![PersonFrame::default(); crowd.len()];
    let frame_ms: Vec<f64> = (0..frames)
        .map(|_| {
            let start = Instant::now();
            crowd.step(threads, &mut out);
            std::hint::black_box(&out);
            start.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    stats(&frame_ms[1..])
}

/// The largest crowd whose median frame fits in `budget_ms`, found by doubling and then
/// bisecting until the bracket is within 5%. Returns 0 when one person does not fit.
fn find_max(budget_ms: f64, mut median_ms: impl FnMut(usize) -> f64) -> usize {
    let mut fits = |n: usize| median_ms(n) <= budget_ms;
    if !fits(1) {
        return 0;
    }
    let (mut lo, mut hi) = (1, 2);
    while fits(hi) {
        lo = hi;
        hi *= 2;
    }
    while hi - lo > 1 && (hi - lo) as f64 > 0.05 * lo as f64 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn main() -> ExitCode {
    let args = match parse(std::env::args_os().skip(1)) {
        Ok(args) => args,
        Err(reason) => {
            eprintln!("crowd: {reason}");
            return ExitCode::from(2);
        }
    };
    let (threads, frames) = (args.threads, args.frames);
    match args.mode {
        Mode::People(people) => {
            let s = measure(people, threads, frames);
            println!(
                "{people} people, {threads} threads, {} timed frames",
                frames - 1
            );
            println!(
                "median {:.3} ms, p95 {:.3} ms, {:.3} us per person",
                s.median_ms,
                s.p95_ms,
                s.median_ms * 1e3 / people as f64
            );
        }
        Mode::FindMax => {
            let people = find_max(FRAME_BUDGET_MS, |people| {
                let s = measure(people, threads, frames);
                println!("{people:>8} people: median {:.3} ms", s.median_ms);
                s.median_ms
            });
            println!(
                "about {people} people fit in {FRAME_BUDGET_MS} ms per frame on {threads} threads \
                 (an estimate: timings vary from run to run)"
            );
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::crowd::{case, worker_ranges};
    use super::*;
    use naturust::{arm_swing, drive_from_poses, Condition, Options, SwayModel, Volume};

    fn args(s: &str) -> Result<Args, String> {
        parse(s.split_whitespace().map(OsString::from))
    }

    fn run(people: usize, threads: usize, frames: usize) -> Vec<Vec<PersonFrame>> {
        let mut crowd = Crowd::new(people);
        (0..frames)
            .map(|_| {
                let mut out = vec![PersonFrame::default(); people];
                crowd.step(threads, &mut out);
                std::hint::black_box(&out);
                out
            })
            .collect()
    }

    fn bits(frame: &PersonFrame) -> Vec<u64> {
        frame
            .iter()
            .flat_map(|p| p.as_array().iter().flatten().map(|x| x.to_bits()))
            .collect()
    }

    #[test]
    fn displacement_is_bitwise_identical_on_1_and_4_threads() {
        let one = run(41, 1, 6);
        let four = run(41, 4, 6);
        let moving = one
            .iter()
            .flatten()
            .flat_map(|p| p.iter().flat_map(|s| s.as_array().iter().flatten()))
            .any(|&x| x != 0.0);
        assert!(moving, "the crowd never moved");
        for (f, (a, b)) in one.iter().zip(&four).enumerate() {
            for (i, (pa, pb)) in a.iter().zip(b).enumerate() {
                assert_eq!(bits(pa), bits(pb), "frame {f}, person {i}");
            }
        }
    }

    #[test]
    fn people_cycle_through_the_36_cases_volume_first() {
        assert_eq!(case(0), (Volume::Ml100, Condition::None));
        assert_eq!(case(3), (Volume::Ml100, Condition::Bikini));
        assert_eq!(case(4), (Volume::Ml200, Condition::None));
        assert_eq!(case(35), (Volume::Ml984_55, Condition::Bikini));
        assert_eq!(case(36), case(0));
    }

    #[test]
    fn person_i_plays_loop_entry_i_plus_f() {
        // Person 72 has person 0's case and loop phase; person 36 has the case but not the phase.
        let frames = run(73, 2, 4);
        for (f, frame) in frames.iter().enumerate() {
            assert_eq!(bits(&frame[0]), bits(&frame[72]), "frame {f}");
        }
        assert_ne!(bits(&frames[3][0]), bits(&frames[3][36]));
    }

    #[test]
    fn the_loop_advances_one_entry_per_frame_and_wraps() {
        // examples/bounce.py written out again, so the crowd is checked against it.
        let phase = |i: usize| 2.0 * std::f64::consts::PI * 2.5 * i as f64 / 60.0;
        let (positions, rotations): (Vec<_>, Vec<_>) = (0..24)
            .map(|i| {
                let yaw = 0.10 * phase(i).sin();
                (
                    [0.0, 1.19 + 0.04 * phase(i).cos(), 0.0],
                    [
                        [yaw.cos(), 0.0, yaw.sin()],
                        [0.0, 1.0, 0.0],
                        [-yaw.sin(), 0.0, yaw.cos()],
                    ],
                )
            })
            .unzip();
        let drives = drive_from_poses(&positions, &rotations, 60.0, true).unwrap();
        let mut left =
            SwayModel::new(Volume::Ml100, Condition::None, true, Options::default()).unwrap();
        for (f, frame) in run(1, 1, 26).iter().enumerate() {
            let deg = 20.0 * phase(f % 24).sin();
            let expected = left.step(1.0 / 60.0, &drives[f % 24], arm_swing(deg, -deg));
            assert_eq!(frame[0][0], expected.unwrap(), "frame {f}");
        }
    }

    #[test]
    fn defaults_need_only_adult() {
        assert_eq!(
            args("--adult"),
            Ok(Args {
                mode: Mode::People(1000),
                threads: 1,
                frames: 120
            })
        );
        assert_eq!(
            args("--threads 4 --adult --find-max --frames 30"),
            Ok(Args {
                mode: Mode::FindMax,
                threads: 4,
                frames: 30
            })
        );
        assert_eq!(
            args("--adult --people 7").map(|a| a.mode),
            Ok(Mode::People(7))
        );
    }

    #[test]
    fn bad_arguments_are_rejected() {
        for bad in [
            "",
            "--people 10",
            "--adult --people 0",
            "--adult --threads 0",
            "--adult --frames 1",
            "--adult --people",
            "--adult --people 1_0",
            "--adult --people -3",
            "--adult --people 2.5",
            "--adult --find-max --people 10",
            "--adult --people 10 --find-max",
            "--adult --fast",
            "--adult extra",
        ] {
            assert!(args(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn stats_are_median_and_nearest_rank_p95() {
        let ms: Vec<f64> = (1..=20).rev().map(f64::from).collect();
        assert_eq!(
            stats(&ms),
            Stats {
                median_ms: 10.5,
                p95_ms: 19.0
            }
        );
        assert_eq!(stats(&[3.0]).median_ms, 3.0);
    }

    #[test]
    fn find_max_lands_within_5_percent_below_the_limit() {
        let per_person_ms = 0.0067;
        let limit = (16.7 / per_person_ms) as usize;
        let found = find_max(16.7, |n| n as f64 * per_person_ms);
        assert!(found <= limit, "{found} people take over 16.7 ms");
        assert!(
            found as f64 >= limit as f64 / 1.05,
            "{found} is not within 5% of {limit}"
        );
    }

    #[test]
    fn find_max_is_zero_when_nobody_fits() {
        assert_eq!(find_max(16.7, |_| 20.0), 0);
        assert_eq!(find_max(16.7, |n| if n == 1 { 1.0 } else { 20.0 }), 1);
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_argument_is_an_error_not_a_panic() {
        use std::os::unix::ffi::OsStringExt;
        let bad = OsString::from_vec(b"\xff".to_vec());
        let argv = ["--adult".into(), "--people".into(), bad];
        assert!(parse(argv).is_err());
    }

    #[test]
    fn every_requested_thread_gets_people_when_there_are_enough() {
        let spans = |people, threads| -> Vec<(usize, usize)> {
            let ranges = worker_ranges(people, threads);
            ranges.into_iter().map(|r| (r.start, r.end)).collect()
        };
        assert_eq!(spans(9, 4), [(0, 3), (3, 5), (5, 7), (7, 9)]);
        assert_eq!(spans(2, 4), [(0, 1), (1, 2)]);
        assert_eq!(spans(8, 1), [(0, 8)]);
    }
}
