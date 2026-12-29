use std::fmt;

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    NotAdult,
    UnknownVolume(f64),
    UnknownCondition(String),
    OutOfRange {
        name: &'static str,
        value: f64,
    },
    InvalidStep {
        frame: Option<usize>,
        reason: &'static str,
    },
    ArmOutOfRange {
        frame: Option<usize>,
        value: f64,
    },
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    InvalidVertexMap {
        reason: &'static str,
    },
    InvalidPoses {
        reason: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Ok(())
    }
}

impl std::error::Error for Error {}
