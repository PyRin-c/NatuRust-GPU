//! GPU-accelerated batch physics for [`naturust`].
//!
//! Provides a unified batch simulator (`GpuBatch`) and sparse mesh skinning (`GpuVertexMap`)
//! backed by:
//! - **CUDA** (`Backend::Cuda`, feature `cuda`): Native CUDA Driver API + `nvcc` AOT `f64` PTX kernels
//! - **Vulkan Compute** (`Backend::Vulkan`, feature `vulkan`): Native Vulkan 1.4 Compute + `glslc` SPIR-V `f64` shaders
//! - **CPU Reference** (`Backend::Cpu`): Exact pure-Rust reference running [`kernel_core`] (also shared with `crates/naturust-cuda-oxide` for `NVIDIA/cuda-rust`)

pub mod coeffs;
pub mod error;
pub mod kernel_core;
pub mod layout;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "vulkan")]
pub mod vulkan;

use naturust::{Drive, Error as ModelError, Points, VertexMap, DAMPING_RANGE, SOFTNESS_RANGE};

pub use error::GpuError;
pub use layout::{
    GpuCaseCoeffs, GpuModelState, GpuReadout400Coeffs, GpuStepInput, GpuStepOutput, GpuStepParams,
    GpuVertexMapParams, ModelSpec,
};

const MAX_DT: f64 = 3600.0;
const MAX_ARM: f64 = 1.00001;

/// Execution backend for [`GpuBatch`] and [`GpuVertexMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Backend {
    /// Automatically pick the fastest available GPU backend (`Cuda` -> `Vulkan` -> `Cpu`).
    Auto,
    /// NVIDIA CUDA Driver API (`f64` PTX).
    Cuda,
    /// Native Vulkan Compute (`f64` SPIR-V).
    Vulkan,
    /// Pure-Rust CPU reference (`kernel_core`).
    Cpu,
}

/// Information about the active compute device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub backend: Backend,
    pub name: String,
}

pub(crate) fn validate_specs(specs: &[ModelSpec], adult: bool) -> Result<(), GpuError> {
    if !adult {
        return Err(GpuError::Model(ModelError::NotAdult));
    }
    for spec in specs {
        validate_tuning(spec.options.softness, spec.options.damping)?;
    }
    Ok(())
}

pub(crate) fn validate_tuning(softness: f64, damping: f64) -> Result<(), GpuError> {
    for (name, value, range) in [
        ("softness", softness, SOFTNESS_RANGE),
        ("damping", damping, DAMPING_RANGE),
    ] {
        if !range.contains(&value) {
            return Err(GpuError::Model(ModelError::OutOfRange { name, value }));
        }
    }
    Ok(())
}

pub(crate) fn validate_step_inputs(
    dt: f64,
    inputs: &[GpuStepInput],
    expected_len: usize,
) -> Result<(), GpuError> {
    if inputs.len() != expected_len {
        return Err(GpuError::LengthMismatch {
            what: "inputs",
            expected: expected_len,
            actual: inputs.len(),
        });
    }
    if !(dt > 0.0 && dt.is_finite()) {
        return Err(GpuError::Model(ModelError::InvalidStep {
            frame: None,
            reason: "dt must be positive and finite",
        }));
    }
    if dt > MAX_DT {
        return Err(GpuError::Model(ModelError::InvalidStep {
            frame: None,
            reason: "dt must be at most 3600 s",
        }));
    }
    for (i, inp) in inputs.iter().enumerate() {
        if !(inp.arm.is_finite() && inp.d.iter().all(|x| x.is_finite())) {
            return Err(GpuError::Model(ModelError::InvalidStep {
                frame: Some(i),
                reason: "drive and arm must be finite",
            }));
        }
        if inp.arm.abs() > MAX_ARM {
            return Err(GpuError::Model(ModelError::ArmOutOfRange {
                frame: Some(i),
                value: inp.arm,
            }));
        }
    }
    Ok(())
}

/// Lists all backends available on the current machine.
pub fn available_backends() -> Vec<DeviceInfo> {
    let mut list = Vec::new();
    #[cfg(feature = "cuda")]
    if let Ok(name) = cuda::probe_device_name() {
        list.push(DeviceInfo {
            backend: Backend::Cuda,
            name,
        });
    }
    #[cfg(feature = "vulkan")]
    if let Ok(name) = vulkan::probe_device_name() {
        list.push(DeviceInfo {
            backend: Backend::Vulkan,
            name,
        });
    }
    list.push(DeviceInfo {
        backend: Backend::Cpu,
        name: "CPU (pure-Rust kernel_core)".to_string(),
    });
    list
}

enum BatchImpl {
    Cpu {
        states: Vec<GpuModelState>,
    },
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaBatch),
    #[cfg(feature = "vulkan")]
    Vulkan(vulkan::VulkanBatch),
}

/// Batched simulator stepping `N` independent adult breast models in parallel on GPU or CPU.
pub struct GpuBatch {
    info: DeviceInfo,
    len: usize,
    inner: BatchImpl,
    scratch_in: Vec<GpuStepInput>,
    scratch_out: Vec<GpuStepOutput>,
}

impl GpuBatch {
    /// Create a batch simulator for `specs`.
    ///
    /// `adult` must be `true`: the model describes, and may only be attached to, adult bodies.
    pub fn new(backend: Backend, specs: &[ModelSpec], adult: bool) -> Result<Self, GpuError> {
        validate_specs(specs, adult)?;
        let initial_states: Vec<GpuModelState> =
            specs.iter().copied().map(GpuModelState::from_spec).collect();
        let len = initial_states.len();

        let (info, inner) = match backend {
            Backend::Auto => Self::init_auto(&initial_states),
            Backend::Cuda => Self::init_cuda(&initial_states)?,
            Backend::Vulkan => Self::init_vulkan(&initial_states)?,
            Backend::Cpu => (
                DeviceInfo {
                    backend: Backend::Cpu,
                    name: "CPU (pure-Rust kernel_core)".to_string(),
                },
                BatchImpl::Cpu {
                    states: initial_states,
                },
            ),
        };

        Ok(Self {
            info,
            len,
            inner,
            scratch_in: vec![GpuStepInput::default(); len],
            scratch_out: vec![GpuStepOutput::default(); len],
        })
    }

    fn init_auto(initial_states: &[GpuModelState]) -> (DeviceInfo, BatchImpl) {
        #[cfg(feature = "cuda")]
        if let Ok(pair) = Self::init_cuda(initial_states) {
            return pair;
        }
        #[cfg(feature = "vulkan")]
        if let Ok(pair) = Self::init_vulkan(initial_states) {
            return pair;
        }
        (
            DeviceInfo {
                backend: Backend::Cpu,
                name: "CPU (pure-Rust kernel_core)".to_string(),
            },
            BatchImpl::Cpu {
                states: initial_states.to_vec(),
            },
        )
    }

    #[cfg(feature = "cuda")]
    fn init_cuda(initial_states: &[GpuModelState]) -> Result<(DeviceInfo, BatchImpl), GpuError> {
        let batch = cuda::CudaBatch::new(initial_states)?;
        let info = DeviceInfo {
            backend: Backend::Cuda,
            name: batch.device_name().to_string(),
        };
        Ok((info, BatchImpl::Cuda(batch)))
    }

    #[cfg(not(feature = "cuda"))]
    fn init_cuda(_: &[GpuModelState]) -> Result<(DeviceInfo, BatchImpl), GpuError> {
        Err(GpuError::BackendUnavailable {
            backend: "cuda",
            reason: "compiled without `cuda` feature".into(),
        })
    }

    #[cfg(feature = "vulkan")]
    fn init_vulkan(initial_states: &[GpuModelState]) -> Result<(DeviceInfo, BatchImpl), GpuError> {
        let batch = vulkan::VulkanBatch::new(initial_states)?;
        let info = DeviceInfo {
            backend: Backend::Vulkan,
            name: batch.device_name().to_string(),
        };
        Ok((info, BatchImpl::Vulkan(batch)))
    }

    #[cfg(not(feature = "vulkan"))]
    fn init_vulkan(_: &[GpuModelState]) -> Result<(DeviceInfo, BatchImpl), GpuError> {
        Err(GpuError::BackendUnavailable {
            backend: "vulkan",
            reason: "compiled without `vulkan` feature".into(),
        })
    }

    pub fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Advance all models in the batch by `dt` seconds using raw [`GpuStepInput`] buffers.
    ///
    /// Zero per-call heap allocations. Validates all inputs before mutating device state.
    pub fn step_raw(
        &mut self,
        dt: f64,
        inputs: &[GpuStepInput],
        outputs: &mut [GpuStepOutput],
    ) -> Result<(), GpuError> {
        validate_step_inputs(dt, inputs, self.len)?;
        if outputs.len() != self.len {
            return Err(GpuError::LengthMismatch {
                what: "outputs",
                expected: self.len,
                actual: outputs.len(),
            });
        }
        if self.len == 0 {
            return Ok(());
        }
        match &mut self.inner {
            BatchImpl::Cpu { states } => {
                let tables = coeffs::packed_coefficients();
                for ((state, input), out) in
                    states.iter_mut().zip(inputs.iter()).zip(outputs.iter_mut())
                {
                    kernel_core::step_one_model(
                        &tables.cases,
                        &tables.readout400,
                        state,
                        input,
                        dt,
                        out,
                    );
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            BatchImpl::Cuda(b) => b.step(dt, inputs, outputs),
            #[cfg(feature = "vulkan")]
            BatchImpl::Vulkan(b) => b.step(dt, inputs, outputs),
        }
    }

    /// Advance all models by `dt` seconds from idiomatic `naturust` [`Drive`] and `arm` slices.
    pub fn step(
        &mut self,
        dt: f64,
        drives: &[Drive],
        arms: &[f64],
        out: &mut [Points],
    ) -> Result<(), GpuError> {
        if drives.len() != self.len {
            return Err(GpuError::LengthMismatch {
                what: "drives",
                expected: self.len,
                actual: drives.len(),
            });
        }
        if arms.len() != self.len {
            return Err(GpuError::LengthMismatch {
                what: "arms",
                expected: self.len,
                actual: arms.len(),
            });
        }
        if out.len() != self.len {
            return Err(GpuError::LengthMismatch {
                what: "out",
                expected: self.len,
                actual: out.len(),
            });
        }
        for ((slot, drive), &arm) in self.scratch_in.iter_mut().zip(drives).zip(arms) {
            *slot = GpuStepInput::from_drive(drive, arm);
        }
        // Temporarily take scratch buffers to satisfy borrow checker with zero allocations.
        let inputs = std::mem::take(&mut self.scratch_in);
        let mut outputs = std::mem::take(&mut self.scratch_out);
        let res = self.step_raw(dt, &inputs, &mut outputs);
        if res.is_ok() {
            for (dst, src) in out.iter_mut().zip(&outputs) {
                *dst = src.to_points();
            }
        }
        self.scratch_in = inputs;
        self.scratch_out = outputs;
        res
    }

    /// Reset all models in the batch back to standing still, keeping softness and damping.
    pub fn reset_all(&mut self) -> Result<(), GpuError> {
        if self.len == 0 {
            return Ok(());
        }
        match &mut self.inner {
            BatchImpl::Cpu { states } => {
                for s in states {
                    s.reset_in_place();
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            BatchImpl::Cuda(b) => b.reset_all(),
            #[cfg(feature = "vulkan")]
            BatchImpl::Vulkan(b) => b.reset_all(),
        }
    }

    /// Update `softness` and/or `damping` for a single model in the batch.
    pub fn tune(
        &mut self,
        index: usize,
        softness: Option<f64>,
        damping: Option<f64>,
    ) -> Result<(), GpuError> {
        if index >= self.len {
            return Err(GpuError::IndexOutOfRange {
                index,
                len: self.len,
            });
        }
        if let Some(s) = softness {
            validate_tuning(s, 1.0)?;
        }
        if let Some(d) = damping {
            validate_tuning(1.0, d)?;
        }
        match &mut self.inner {
            BatchImpl::Cpu { states } => {
                if let Some(s) = softness {
                    states[index].softness = s;
                }
                if let Some(d) = damping {
                    states[index].damping = d;
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            BatchImpl::Cuda(b) => b.tune(index, softness, damping),
            #[cfg(feature = "vulkan")]
            BatchImpl::Vulkan(b) => b.tune(index, softness, damping),
        }
    }
}

/// Extracted CSR sparse representation of a [`naturust::VertexMap`].
pub struct CsrVertexMap {
    pub size: f64,
    pub vertex_count: usize,
    pub starts: Vec<u32>,
    pub point_indices: Vec<u32>,
    pub weights: Vec<f64>,
}

impl CsrVertexMap {
    pub fn from_vertex_map(map: &VertexMap) -> Self {
        let vertex_count = map.len();
        let mut starts = Vec::with_capacity(vertex_count + 1);
        let mut point_indices = Vec::new();
        let mut weights = Vec::new();
        starts.push(0);
        for v in 0..vertex_count {
            for (pt, w) in map.weights(v) {
                point_indices.push(pt as u32);
                weights.push(w);
            }
            starts.push(weights.len() as u32);
        }
        Self {
            size: map.size(),
            vertex_count,
            starts,
            point_indices,
            weights,
        }
    }
}

enum VertexMapImpl {
    Cpu(CsrVertexMap),
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaVertexMap),
    #[cfg(feature = "vulkan")]
    Vulkan(vulkan::VulkanVertexMap),
}

/// GPU-accelerated sparse [`VertexMap`] evaluator spreading 19 control points over mesh vertices.
pub struct GpuVertexMap {
    info: DeviceInfo,
    len: usize,
    inner: VertexMapImpl,
}

impl GpuVertexMap {
    pub fn new(backend: Backend, map: &VertexMap) -> Result<Self, GpuError> {
        let csr = CsrVertexMap::from_vertex_map(map);
        let len = csr.vertex_count;
        let (info, inner) = match backend {
            Backend::Auto => Self::init_auto(csr),
            Backend::Cuda => Self::init_cuda(&csr)?,
            Backend::Vulkan => Self::init_vulkan(&csr)?,
            Backend::Cpu => (
                DeviceInfo {
                    backend: Backend::Cpu,
                    name: "CPU (pure-Rust kernel_core)".to_string(),
                },
                VertexMapImpl::Cpu(csr),
            ),
        };
        Ok(Self { info, len, inner })
    }

    fn init_auto(csr: CsrVertexMap) -> (DeviceInfo, VertexMapImpl) {
        #[cfg(feature = "cuda")]
        if let Ok(pair) = Self::init_cuda(&csr) {
            return pair;
        }
        #[cfg(feature = "vulkan")]
        if let Ok(pair) = Self::init_vulkan(&csr) {
            return pair;
        }
        (
            DeviceInfo {
                backend: Backend::Cpu,
                name: "CPU (pure-Rust kernel_core)".to_string(),
            },
            VertexMapImpl::Cpu(csr),
        )
    }

    #[cfg(feature = "cuda")]
    fn init_cuda(csr: &CsrVertexMap) -> Result<(DeviceInfo, VertexMapImpl), GpuError> {
        let m = cuda::CudaVertexMap::new(csr)?;
        let info = DeviceInfo {
            backend: Backend::Cuda,
            name: m.device_name().to_string(),
        };
        Ok((info, VertexMapImpl::Cuda(m)))
    }

    #[cfg(not(feature = "cuda"))]
    fn init_cuda(_: &CsrVertexMap) -> Result<(DeviceInfo, VertexMapImpl), GpuError> {
        Err(GpuError::BackendUnavailable {
            backend: "cuda",
            reason: "compiled without `cuda` feature".into(),
        })
    }

    #[cfg(feature = "vulkan")]
    fn init_vulkan(csr: &CsrVertexMap) -> Result<(DeviceInfo, VertexMapImpl), GpuError> {
        let m = vulkan::VulkanVertexMap::new(csr)?;
        let info = DeviceInfo {
            backend: Backend::Vulkan,
            name: m.device_name().to_string(),
        };
        Ok((info, VertexMapImpl::Vulkan(m)))
    }

    #[cfg(not(feature = "vulkan"))]
    fn init_vulkan(_: &CsrVertexMap) -> Result<(DeviceInfo, VertexMapImpl), GpuError> {
        Err(GpuError::BackendUnavailable {
            backend: "vulkan",
            reason: "compiled without `vulkan` feature".into(),
        })
    }

    pub fn device_info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn apply(
        &mut self,
        displacement: &Points,
        rotation: Option<&[[f64; 3]; 3]>,
        out: &mut [[f64; 3]],
    ) -> Result<(), GpuError> {
        if out.len() != self.len {
            return Err(GpuError::LengthMismatch {
                what: "out",
                expected: self.len,
                actual: out.len(),
            });
        }
        if self.len == 0 {
            return Ok(());
        }
        let mut flat = [0.0f64; 57];
        for (i, p) in displacement.as_array().iter().enumerate() {
            flat[3 * i] = p[0];
            flat[3 * i + 1] = p[1];
            flat[3 * i + 2] = p[2];
        }
        let flat_rot = rotation.map(|r| {
            [
                r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2],
            ]
        });
        match &mut self.inner {
            VertexMapImpl::Cpu(csr) => {
                for (v, slot) in out.iter_mut().enumerate() {
                    *slot = kernel_core::apply_vertex_one(
                        &csr.starts,
                        &csr.point_indices,
                        &csr.weights,
                        &flat,
                        csr.size,
                        flat_rot.as_ref(),
                        v,
                    );
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            VertexMapImpl::Cuda(m) => m.apply(&flat, flat_rot.as_ref(), out),
            #[cfg(feature = "vulkan")]
            VertexMapImpl::Vulkan(m) => m.apply(&flat, flat_rot.as_ref(), out),
        }
    }
}
