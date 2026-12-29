use std::fmt;

/// Why an input was rejected.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The caller did not confirm that the body is an adult.
    NotAdult,
    UnknownVolume(f64),
    UnknownCondition(String),
    /// `softness` or `damping` is outside its range or NaN.
    OutOfRange {
        name: &'static str,
        value: f64,
    },
    /// `frame` is the first invalid frame of a `run`, `None` for a single `step`.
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

fn at_frame(f: &mut fmt::Formatter<'_>, frame: Option<usize>) -> fmt::Result {
    match frame {
        Some(i) => write!(f, " at frame {i}"),
        None => Ok(()),
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotAdult => {
                f.write_str("this model is for adult bodies only; pass adult = true to confirm")
            }
            Error::UnknownVolume(ml) => write!(
                f,
                "volume must be one of {:?} mL (one breast): {ml}",
                crate::VOLUMES_ML
            ),
            Error::UnknownCondition(s) => write!(
                f,
                "condition must be one of none, bra, sports, bikini: {s:?}"
            ),
            Error::OutOfRange { name, value } => {
                write!(f, "{name} is out of range: {value}")
            }
            Error::InvalidStep { frame, reason } => {
                write!(f, "invalid step input")?;
                at_frame(f, *frame)?;
                write!(f, ": {reason}")
            }
            Error::ArmOutOfRange { frame, value } => {
                write!(f, "arm must be within -1 to 1")?;
                at_frame(f, *frame)?;
                write!(f, ": {value}")
            }
            Error::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Error::InvalidVertexMap { reason } => write!(f, "invalid vertex map: {reason}"),
            Error::InvalidPoses { reason } => write!(f, "invalid poses: {reason}"),
        }
    }
}

impl std::error::Error for Error {}
