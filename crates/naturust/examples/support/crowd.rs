//! The crowd of SPEC 11.1, shared by `examples/crowd.rs` and the crowd benchmark.
//!
//! Each person is a left and a right `SwayModel`. Person `i` gets case `i % 36` and, in frame
//! `f`, entry `(i + f) % 24` of the looping bounce of `examples/bounce.py`.

use naturust::{Condition, Drive, Points, SwayModel, Volume};

pub const DT: f64 = 1.0 / 60.0;

/// One person's left and right displacement in one frame.
pub type PersonFrame = [Points; 2];

/// The volume and condition of person `person`.
pub fn case(_person: usize) -> (Volume, Condition) {
    (Volume::Ml100, Condition::None)
}

pub struct Crowd {
    people: Vec<[SwayModel; 2]>,
    _drives: Vec<Drive>,
}

impl Crowd {
    pub fn new(_people: usize) -> Crowd {
        Crowd {
            people: Vec::new(),
            _drives: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.people.len()
    }

    /// Advances everyone by one frame on `threads` threads and writes person `i` to `out[i]`.
    pub fn step(&mut self, _threads: usize, _out: &mut [PersonFrame]) {}
}
