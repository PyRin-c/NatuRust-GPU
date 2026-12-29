//! How many people fit in one 60 fps frame on this machine.
//!
//! ```text
//! cargo run --release -p naturust --example crowd -- --adult [--people 1000] [--threads 1] [--frames 120]
//! cargo run --release -p naturust --example crowd -- --adult --find-max [--threads 1] [--frames 120]
//! ```

#[path = "support/crowd.rs"]
mod crowd;

use std::process::ExitCode;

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

fn parse(_args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    Ok(Args {
        mode: Mode::People(1000),
        threads: 1,
        frames: 120,
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Stats {
    median_ms: f64,
    p95_ms: f64,
}

fn stats(_frame_ms: &[f64]) -> Stats {
    Stats {
        median_ms: 0.0,
        p95_ms: 0.0,
    }
}

fn find_max(_budget_ms: f64, _median_ms: impl FnMut(usize) -> f64) -> usize {
    0
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)) {
        Ok(_) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("crowd: {reason}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::crowd::{case, Crowd, PersonFrame};
    use super::*;
    use naturust::{Condition, Volume};

    fn args(s: &str) -> Result<Args, String> {
        parse(s.split_whitespace().map(String::from))
    }

    fn run(people: usize, threads: usize, frames: usize) -> Vec<Vec<PersonFrame>> {
        let mut crowd = Crowd::new(people);
        (0..frames)
            .map(|_| {
                let mut out = vec![PersonFrame::default(); people];
                crowd.step(threads, &mut out);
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
        assert_eq!(args("--adult --people 7").map(|a| a.mode), Ok(Mode::People(7)));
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
        assert!(found as f64 >= limit as f64 / 1.05, "{found} is not within 5% of {limit}");
    }

    #[test]
    fn find_max_is_zero_when_nobody_fits() {
        assert_eq!(find_max(16.7, |_| 20.0), 0);
        assert_eq!(find_max(16.7, |n| if n == 1 { 1.0 } else { 20.0 }), 1);
    }
}
