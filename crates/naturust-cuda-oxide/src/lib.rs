//! Pure-Rust SIMT CUDA backend for NatuRust using NVIDIA's official `NVIDIA/cuda-rust` (`cuda-oxide`).
//!
//! All physics math is shared directly with [`naturust_gpu::kernel_core`] — zero CUDA C/C++ code.
//! Build and run this crate via `cargo oxide run --release -- --adult --people 10000`.

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig};
use cuda_device::{cuda_module, kernel, thread, DisjointSlice};

use naturust::{Drive, Error as ModelError, Points, VertexMap, DAMPING_RANGE, SOFTNESS_RANGE};
use naturust_gpu::coeffs::packed_coefficients;
use naturust_gpu::kernel_core::{apply_vertex_one, step_one_model};
use naturust_gpu::layout::{
    GpuCaseCoeffs, GpuModelState, GpuReadout400Coeffs, GpuStepInput, GpuStepOutput, ModelSpec,
};
use naturust_gpu::CsrVertexMap;

const BLOCK_SIZE: u32 = 128;

#[cuda_module]
pub mod kernels {
    use super::*;

    /// Advance `model_count` independent NatuRust breast models by `dt` seconds in parallel.
    #[kernel]
    pub fn step_models(
        cases: &[GpuCaseCoeffs],
        r400: &[GpuReadout400Coeffs],
        mut states: DisjointSlice<GpuModelState>,
        inputs: &[GpuStepInput],
        mut outputs: DisjointSlice<GpuStepOutput>,
        dt: f64,
        model_count: u32,
    ) {
        let idx = thread::index_1d();
        let i = idx.get();
        if (i as u32) >= model_count {
            return;
        }
        if let (Some(st), Some(out)) = (states.get_mut(idx), outputs.get_mut(idx)) {
            step_one_model(cases, &r400[0], st, &inputs[i], dt, out);
        }
    }

    /// Reset all model states back to standing still (preserving softness and damping).
    #[kernel]
    pub fn reset_models(mut states: DisjointSlice<GpuModelState>, model_count: u32) {
        let idx = thread::index_1d();
        let i = idx.get();
        if (i as u32) >= model_count {
            return;
        }
        if let Some(st) = states.get_mut(idx) {
            st.reset_in_place();
        }
    }

    /// Spread 19-point displacements across mesh vertices using CSR weights.
    #[kernel]
    pub fn apply_vertex_map(
        starts: &[u32],
        point_indices: &[u32],
        weights: &[f64],
        displacement: &[f64],
        rotation: &[f64],
        mut out_xyz: DisjointSlice<[f64; 3]>,
        size: f64,
        has_rotation: u32,
        vertex_count: u32,
    ) {
        let idx = thread::index_1d();
        let v = idx.get();
        if (v as u32) >= vertex_count {
            return;
        }
        if let Some(slot) = out_xyz.get_mut(idx) {
            let mut disp = [0.0f64; 57];
            for k in 0..57 {
                disp[k] = displacement[k];
            }
            let rot_arr = if has_rotation != 0 {
                let mut r = [0.0f64; 9];
                for k in 0..9 {
                    r[k] = rotation[k];
                }
                Some(r)
            } else {
                None
            };
            *slot = apply_vertex_one(
                starts,
                point_indices,
                weights,
                &disp,
                size,
                rot_arr.as_ref(),
                v,
            );
        }
    }
}

/// Host handle for running a batch of adult NatuRust models on `NVIDIA/cuda-rust` (`cuda-oxide`).
pub struct CudaOxideBatch {
    _ctx: CudaContext,
    model_count: usize,
    d_cases: DeviceBuffer<GpuCaseCoeffs>,
    d_r400: DeviceBuffer<GpuReadout400Coeffs>,
    d_states: DeviceBuffer<GpuModelState>,
    d_inputs: DeviceBuffer<GpuStepInput>,
    d_outputs: DeviceBuffer<GpuStepOutput>,
    scratch_in: Vec<GpuStepInput>,
    scratch_out: Vec<GpuStepOutput>,
}

impl CudaOxideBatch {
    pub fn new(
        device_ordinal: usize,
        specs: &[ModelSpec],
        adult: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !adult {
            return Err(Box::new(ModelError::NotAdult));
        }
        for s in specs {
            if !SOFTNESS_RANGE.contains(&s.options.softness) {
                return Err(Box::new(ModelError::OutOfRange {
                    name: "softness",
                    value: s.options.softness,
                }));
            }
            if !DAMPING_RANGE.contains(&s.options.damping) {
                return Err(Box::new(ModelError::OutOfRange {
                    name: "damping",
                    value: s.options.damping,
                }));
            }
        }

        let ctx = CudaContext::new(device_ordinal)?;
        let tables = packed_coefficients();
        let initial: Vec<GpuModelState> = specs
            .iter()
            .copied()
            .map(GpuModelState::from_spec)
            .collect();
        let n = initial.len();

        let d_cases = DeviceBuffer::from_slice(&ctx, &tables.cases)?;
        let d_r400 = DeviceBuffer::from_slice(&ctx, std::slice::from_ref(&tables.readout400))?;
        let d_states = DeviceBuffer::from_slice(&ctx, &initial)?;
        let d_inputs = DeviceBuffer::zeros(&ctx, n.max(1))?;
        let d_outputs = DeviceBuffer::zeros(&ctx, n.max(1))?;

        Ok(Self {
            _ctx: ctx,
            model_count: n,
            d_cases,
            d_r400,
            d_states,
            d_inputs,
            d_outputs,
            scratch_in: vec![GpuStepInput::default(); n],
            scratch_out: vec![GpuStepOutput::default(); n],
        })
    }

    pub fn step_raw(
        &mut self,
        dt: f64,
        inputs: &[GpuStepInput],
        outputs: &mut [GpuStepOutput],
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(inputs.len(), self.model_count);
        assert_eq!(outputs.len(), self.model_count);
        if self.model_count == 0 {
            return Ok(());
        }
        self.d_inputs.copy_from_host(inputs)?;
        let grid_x = (self.model_count as u32).div_ceil(BLOCK_SIZE);
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            kernels::step_models(
                &cfg,
                &self.d_cases,
                &self.d_r400,
                &mut self.d_states,
                &self.d_inputs,
                &mut self.d_outputs,
                dt,
                self.model_count as u32,
            )?;
        }
        self.d_outputs.copy_to_host(outputs)?;
        Ok(())
    }

    pub fn step(
        &mut self,
        dt: f64,
        drives: &[Drive],
        arms: &[f64],
        out: &mut [Points],
    ) -> Result<(), Box<dyn std::error::Error>> {
        for ((slot, d), &a) in self.scratch_in.iter_mut().zip(drives).zip(arms) {
            *slot = GpuStepInput::from_drive(d, a);
        }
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

    pub fn reset_all(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if self.model_count == 0 {
            return Ok(());
        }
        let grid_x = (self.model_count as u32).div_ceil(BLOCK_SIZE);
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            kernels::reset_models(&cfg, &mut self.d_states, self.model_count as u32)?;
        }
        Ok(())
    }
}

/// Host handle for sparse `VertexMap` evaluation on `NVIDIA/cuda-rust` (`cuda-oxide`).
pub struct CudaOxideVertexMap {
    _ctx: CudaContext,
    size: f64,
    vertex_count: usize,
    d_starts: DeviceBuffer<u32>,
    d_indices: DeviceBuffer<u32>,
    d_weights: DeviceBuffer<f64>,
    d_disp: DeviceBuffer<f64>,
    d_rot: DeviceBuffer<f64>,
    d_out: DeviceBuffer<[f64; 3]>,
}

impl CudaOxideVertexMap {
    pub fn new(device_ordinal: usize, map: &VertexMap) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = CudaContext::new(device_ordinal)?;
        let csr = CsrVertexMap::from_vertex_map(map);
        let d_starts = DeviceBuffer::from_slice(&ctx, &csr.starts)?;
        let d_indices = DeviceBuffer::from_slice(&ctx, &csr.point_indices)?;
        let d_weights = DeviceBuffer::from_slice(&ctx, &csr.weights)?;
        let d_disp = DeviceBuffer::zeros(&ctx, 57)?;
        let d_rot = DeviceBuffer::zeros(&ctx, 9)?;
        let d_out = DeviceBuffer::zeros(&ctx, csr.vertex_count.max(1))?;
        Ok(Self {
            _ctx: ctx,
            size: csr.size,
            vertex_count: csr.vertex_count,
            d_starts,
            d_indices,
            d_weights,
            d_disp,
            d_rot,
            d_out,
        })
    }

    pub fn apply(
        &mut self,
        displacement: &Points,
        rotation: Option<&[[f64; 3]; 3]>,
        out: &mut [[f64; 3]],
    ) -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(out.len(), self.vertex_count);
        if self.vertex_count == 0 {
            return Ok(());
        }
        let mut flat = [0.0f64; 57];
        for (i, p) in displacement.as_array().iter().enumerate() {
            flat[3 * i] = p[0];
            flat[3 * i + 1] = p[1];
            flat[3 * i + 2] = p[2];
        }
        self.d_disp.copy_from_host(&flat)?;
        let has_rot = if let Some(r) = rotation {
            let flat_r = [
                r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2],
            ];
            self.d_rot.copy_from_host(&flat_r)?;
            1u32
        } else {
            0u32
        };
        let grid_x = (self.vertex_count as u32).div_ceil(BLOCK_SIZE);
        let cfg = LaunchConfig {
            grid_dim: (grid_x, 1, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            kernels::apply_vertex_map(
                &cfg,
                &self.d_starts,
                &self.d_indices,
                &self.d_weights,
                &self.d_disp,
                &self.d_rot,
                &mut self.d_out,
                self.size,
                has_rot,
                self.vertex_count as u32,
            )?;
        }
        self.d_out.copy_to_host(out)?;
        Ok(())
    }
}
