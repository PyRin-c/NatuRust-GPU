//! Flat `#[repr(C)]` GPU data structures shared verbatim across CPU parity tests,
//! CUDA (`nvcc` PTX), Vulkan Compute (`std430` GLSL/SPIR-V), and `NVIDIA/cuda-rust` (`cuda-oxide`).
//!
//! Every struct uses only `u32` (in even counts before `f64` fields) and `f64` so that
//! Rust `#[repr(C)]`, CUDA C, and GLSL `std430` agree on every field offset with zero padding ambiguity.

use naturust::{Condition, Drive, Options, Points, Side, Volume};

pub const CASES: usize = 36;
pub const DOF: usize = 5;
pub const STRAPS: usize = 12;
pub const POINTS: usize = 19;
pub const OUTPUTS: usize = 57;
pub const MAX_READOUT_FEATURES: usize = 31;
pub const HISTORY_BASE_FEATURES: usize = 49;
pub const HISTORY_TOTAL_FEATURES: usize = 4 * HISTORY_BASE_FEATURES; // 196
pub const R400_MEMORY_FEATURES: usize = 26;
pub const R400_STATE_FEATURES: usize = 28;

pub const FLAG_IS_743_54: u32 = 1 << 0;
pub const FLAG_HAS_READOUT400: u32 = 1 << 1;

/// Configuration for one breast model instance in a GPU batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelSpec {
    pub volume: Volume,
    pub condition: Condition,
    pub options: Options,
}

impl ModelSpec {
    pub fn new(volume: Volume, condition: Condition, options: Options) -> Self {
        Self {
            volume,
            condition,
            options,
        }
    }

    #[inline]
    pub fn case_id(self) -> u32 {
        (self.volume as usize * Condition::ALL.len() + self.condition as usize) as u32
    }
}

/// Read-only coefficients for one `(Volume, Condition)` case (105,400 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone)]
pub struct GpuCaseCoeffs {
    pub flags: u32,
    pub readout_features: u32,

    pub center: [f64; 3],
    pub corner: f64,
    pub stop_radius: f64,
    pub stop_stiffness: f64,

    /// `[k * 3 + i]` for `k in 0..5, i in 0..3`.
    pub force: [f64; 15],
    /// `[k * 3 + i]` for `k in 0..5, i in 0..3`.
    pub spin: [f64; 15],
    /// `[k * 6 + j]` for `k in 0..5, j in 0..6`.
    pub spin_squared: [f64; 30],
    pub arm: [f64; 5],
    /// `[k * 5 + j]` for `k in 0..5, j in 0..5`.
    pub stiffness: [f64; 25],
    /// `[k * 5 + j]` for `k in 0..5, j in 0..5`.
    pub damping: [f64; 25],
    /// `[s * 5 + k]` for `s in 0..12, k in 0..5`.
    pub strap_dir: [f64; 60],
    pub strap_slack: [f64; 12],
    pub strap_damping: [f64; 12],

    pub bend_limit: f64,
    pub readout_limit: [f64; 19],
    /// Column order `[feature * 57 + output]`, padded to `31 * 57`.
    pub readout_weights: [f64; MAX_READOUT_FEATURES * OUTPUTS],

    pub history_cap_mm: f64,
    /// Column order `[feature * 57 + output]` for `196 * 57`.
    pub history_weights: [f64; HISTORY_TOTAL_FEATURES * OUTPUTS],
}

/// Read-only coefficients for the `400 mL + Bra` extra readout (24,832 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone)]
pub struct GpuReadout400Coeffs {
    pub tau: [f64; 3],
    pub level: f64,
    pub arm_weight: f64,
    pub vertical_level: f64,
    pub vertical_soften: f64,
    pub vertical: [f64; 19],
    /// Column order `[feature * 57 + output]` for `26 * 57`.
    pub memory_weights: [f64; R400_MEMORY_FEATURES * OUTPUTS],
    /// Column order `[feature * 57 + output]` for `28 * 57`.
    pub state_weights: [f64; R400_STATE_FEATURES * OUTPUTS],
}

/// Mutable per-model simulation state residing in GPU memory (3,208 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuModelState {
    pub case_id: u32,
    pub side: u32, // 0 = Left, 1 = Right
    pub has_last: u32,
    pub has_history: u32,
    pub has_r400: u32,
    pub _pad: u32,

    pub softness: f64,
    pub damping: f64,

    pub z: [f64; DOF],
    pub v: [f64; DOF],
    pub force: [f64; 3],
    pub last_d: [f64; 9],
    pub last_p: f64,

    pub hist_last: [f64; HISTORY_BASE_FEATURES],
    pub hist_single: [f64; 3 * HISTORY_BASE_FEATURES],
    pub hist_triple: [f64; 3 * HISTORY_BASE_FEATURES],

    pub r400_last_x: [f64; 7],
    pub r400_last_energy: f64,
    pub r400_energy: f64,
    pub r400_lags: [f64; 21],
}

impl GpuModelState {
    pub fn from_spec(spec: ModelSpec) -> Self {
        Self {
            case_id: spec.case_id(),
            side: match spec.options.side {
                Side::Left => 0,
                Side::Right => 1,
            },
            has_last: 0,
            has_history: 0,
            has_r400: 0,
            _pad: 0,
            softness: spec.options.softness,
            damping: spec.options.damping,
            z: [0.0; DOF],
            v: [0.0; DOF],
            force: [0.0; 3],
            last_d: [0.0; 9],
            last_p: 0.0,
            hist_last: [0.0; HISTORY_BASE_FEATURES],
            hist_single: [0.0; 3 * HISTORY_BASE_FEATURES],
            hist_triple: [0.0; 3 * HISTORY_BASE_FEATURES],
            r400_last_x: [0.0; 7],
            r400_last_energy: 0.0,
            r400_energy: 0.0,
            r400_lags: [0.0; 21],
        }
    }

    pub fn reset_in_place(&mut self) {
        self.has_last = 0;
        self.has_history = 0;
        self.has_r400 = 0;
        self.z = [0.0; DOF];
        self.v = [0.0; DOF];
        self.force = [0.0; 3];
        self.last_d = [0.0; 9];
        self.last_p = 0.0;
        self.hist_last = [0.0; HISTORY_BASE_FEATURES];
        self.hist_single = [0.0; 3 * HISTORY_BASE_FEATURES];
        self.hist_triple = [0.0; 3 * HISTORY_BASE_FEATURES];
        self.r400_last_x = [0.0; 7];
        self.r400_last_energy = 0.0;
        self.r400_energy = 0.0;
        self.r400_lags = [0.0; 21];
    }
}

/// Per-model step input (80 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuStepInput {
    pub d: [f64; 9],
    pub arm: f64,
}

impl GpuStepInput {
    #[inline]
    pub fn from_drive(drive: &Drive, arm: f64) -> Self {
        let f = drive.specific_force;
        let w = drive.angular_velocity;
        let a = drive.angular_acceleration;
        Self {
            d: [f[0], f[1], f[2], w[0], w[1], w[2], a[0], a[1], a[2]],
            arm,
        }
    }
}

/// Per-model step output: 19 points × `[x, y, z]` in metres (456 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuStepOutput {
    pub points: [f64; OUTPUTS],
}

impl Default for GpuStepOutput {
    fn default() -> Self {
        Self {
            points: [0.0; OUTPUTS],
        }
    }
}

impl GpuStepOutput {
    #[inline]
    pub fn to_points(&self) -> Points {
        Points::from(core::array::from_fn(|i| {
            [
                self.points[3 * i],
                self.points[3 * i + 1],
                self.points[3 * i + 2],
            ]
        }))
    }
}

/// Push-constant / uniform block for `step_models` dispatch (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuStepParams {
    pub dt: f64,
    pub model_count: u32,
    pub _pad: u32,
}

/// Push-constant / uniform block for `apply_vertex_map` dispatch (96 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GpuVertexMapParams {
    pub size: f64,
    /// Row-major 3×3 rotation matrix.
    pub rotation: [f64; 9],
    pub vertex_count: u32,
    pub has_rotation: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Convert any slice of `#[repr(C)]` POD values to raw bytes for GPU upload.
#[inline]
pub(crate) fn as_bytes<T>(slice: &[T]) -> &[u8] {
    let byte_len = core::mem::size_of_val(slice);
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), byte_len) }
}

/// Convert a mutable slice of `#[repr(C)]` POD values to raw bytes for GPU download.
#[inline]
pub(crate) fn as_bytes_mut<T>(slice: &mut [T]) -> &mut [u8] {
    let byte_len = core::mem::size_of_val(slice);
    unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<u8>(), byte_len) }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn gpu_struct_sizes_and_alignment_match_std430_and_cuda() {
        assert_eq!(align_of::<GpuCaseCoeffs>(), 8);
        assert_eq!(offset_of!(GpuCaseCoeffs, center), 8);
        assert_eq!(size_of::<GpuCaseCoeffs>() % 8, 0);

        assert_eq!(align_of::<GpuReadout400Coeffs>(), 8);
        assert_eq!(size_of::<GpuReadout400Coeffs>() % 8, 0);

        assert_eq!(align_of::<GpuModelState>(), 8);
        assert_eq!(offset_of!(GpuModelState, softness), 24);
        assert_eq!(size_of::<GpuModelState>(), 3208);

        assert_eq!(size_of::<GpuStepInput>(), 80);
        assert_eq!(size_of::<GpuStepOutput>(), 456);
        assert_eq!(size_of::<GpuStepParams>(), 16);
        assert_eq!(size_of::<GpuVertexMapParams>(), 96);
    }
}
