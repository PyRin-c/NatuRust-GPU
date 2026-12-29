//! The crowd of SPEC 11.1, shared by `examples/crowd.rs` and the crowd benchmark.
//!
//! Each person is a left and a right `SwayModel`. Person `i` gets case `i % 36` and, in frame
//! `f`, entry `(i + f) % 24` of the looping bounce of `examples/bounce.py`.

use std::f64::consts::PI;
use std::ops::Range;
use std::thread;

use naturust::{
    arm_swing, drive_from_poses, Condition, Drive, Options, Points, Side, SwayModel, Volume,
};

const FPS: f64 = 60.0;
pub const DT: f64 = 1.0 / FPS;
const HZ: f64 = 2.5;
const LOOP_FRAMES: usize = 24;

/// One person's left and right displacement in one frame.
pub type PersonFrame = [Points; 2];

/// The volume and condition of person `person`.
pub fn case(person: usize) -> (Volume, Condition) {
    let k = person % (Volume::ALL.len() * Condition::ALL.len());
    (
        Volume::ALL[k / Condition::ALL.len()],
        Condition::ALL[k % Condition::ALL.len()],
    )
}

struct Bounce {
    drives: Vec<Drive>,
    arms: Vec<f64>,
}

impl Bounce {
    fn new() -> Bounce {
        let phase = |i: usize| 2.0 * PI * HZ * i as f64 / FPS;
        let (positions, rotations): (Vec<_>, Vec<_>) = (0..LOOP_FRAMES)
            .map(|i| {
                let a = phase(i);
                let (sin, cos) = (0.10 * a.sin()).sin_cos();
                (
                    [0.0, 1.19 + 0.04 * a.cos(), 0.0],
                    [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]],
                )
            })
            .unzip();
        let drives = drive_from_poses(&positions, &rotations, FPS, true)
            .expect("the bounce loop is a valid pose sequence");
        let arms = (0..LOOP_FRAMES)
            .map(|i| {
                let deg = 20.0 * phase(i).sin();
                arm_swing(deg, -deg)
            })
            .collect();
        Bounce { drives, arms }
    }
}

/// How `people` people are split between `threads` workers: contiguous, sizes differing by at
/// most one, and no empty worker.
pub fn worker_ranges(people: usize, threads: usize) -> Vec<Range<usize>> {
    let workers = threads.clamp(1, people.max(1));
    let (size, extra) = (people / workers, people % workers);
    let mut start = 0;
    (0..workers)
        .map(|k| {
            let end = start + size + usize::from(k < extra);
            let range = start..end;
            start = end;
            range
        })
        .collect()
}

pub struct Crowd {
    people: Vec<[SwayModel; 2]>,
    bounce: Bounce,
    frame: usize,
}

impl Crowd {
    pub fn new(people: usize) -> Crowd {
        let model = |person, side| {
            let (volume, condition) = case(person);
            let options = Options {
                side,
                ..Options::default()
            };
            SwayModel::new(volume, condition, true, options).expect("every listed case builds")
        };
        Crowd {
            people: (0..people)
                .map(|i| [model(i, Side::Left), model(i, Side::Right)])
                .collect(),
            bounce: Bounce::new(),
            frame: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.people.len()
    }

    /// Advances everyone by one frame on `threads` threads and writes person `i` to `out[i]`.
    ///
    /// Panics if `out` does not hold one entry per person.
    pub fn step(&mut self, threads: usize, out: &mut [PersonFrame]) {
        assert_eq!(out.len(), self.people.len(), "one output per person");
        let (bounce, frame) = (&self.bounce, self.frame);
        let ranges = worker_ranges(self.people.len(), threads);
        if ranges.len() == 1 {
            step_people(bounce, frame, 0, &mut self.people, out);
        } else {
            thread::scope(|scope| {
                let (mut people, mut out) = (self.people.as_mut_slice(), out);
                for range in ranges {
                    let (mine, rest) = people.split_at_mut(range.len());
                    let (mine_out, rest_out) = out.split_at_mut(range.len());
                    (people, out) = (rest, rest_out);
                    scope.spawn(move || step_people(bounce, frame, range.start, mine, mine_out));
                }
            });
        }
        self.frame += 1;
    }
}

fn step_people(
    bounce: &Bounce,
    frame: usize,
    first: usize,
    people: &mut [[SwayModel; 2]],
    out: &mut [PersonFrame],
) {
    for (i, (models, out)) in people.iter_mut().zip(out).enumerate() {
        let entry = (first + i + frame) % LOOP_FRAMES;
        let (drive, arm) = (&bounce.drives[entry], bounce.arms[entry]);
        for (model, out) in models.iter_mut().zip(out) {
            *out = model
                .step(DT, drive, arm)
                .expect("the bounce loop is a valid input");
        }
    }
}
