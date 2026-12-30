use std::fmt;

/// Errors produced by GPU initialization, validation, or execution.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum GpuError {
    /// Core `naturust` validation error (e.g. `NotAdult`, out-of-range tuning, bad `dt` or `arm`).
    Model(naturust::Error),
    /// Requested backend is not compiled in or no compatible device was found.
    BackendUnavailable {
        backend: &'static str,
        reason: String,
    },
    /// Low-level CUDA Driver API error (`CUresult`).
    Cuda {
        call: &'static str,
        code: i32,
    },
    /// Low-level Vulkan API error (`VkResult`).
    Vulkan {
        call: &'static str,
        code: i32,
    },
    /// Slice length mismatch on batch step or vertex-map apply.
    LengthMismatch {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Index out of range (e.g. model index in `tune` or `reset`).
    IndexOutOfRange {
        index: usize,
        len: usize,
    },
}

impl From<naturust::Error> for GpuError {
    fn from(e: naturust::Error) -> Self {
        GpuError::Model(e)
    }
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Model(e) => write!(f, "{e}"),
            GpuError::BackendUnavailable { backend, reason } => {
                write!(f, "{backend} backend unavailable: {reason}")
            }
            GpuError::Cuda { call, code } => write!(f, "CUDA call `{call}` failed with code {code}"),
            GpuError::Vulkan { call, code } => {
                write!(f, "Vulkan call `{call}` failed with VkResult {code}")
            }
            GpuError::LengthMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what} length mismatch: expected {expected}, got {actual}"),
            GpuError::IndexOutOfRange { index, len } => {
                write!(f, "model index {index} out of range for batch of length {len}")
            }
        }
    }
}

impl std::error::Error for GpuError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GpuError::Model(e) => Some(e),
            _ => None,
        }
    }
}
