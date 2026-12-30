//! Native CUDA Driver API backend executing `f64` AOT-compiled PTX kernels.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;

use crate::coeffs::packed_coefficients;
use crate::error::GpuError;
use crate::layout::{as_bytes, as_bytes_mut, GpuModelState, GpuStepInput, GpuStepOutput};
use crate::CsrVertexMap;

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
type CUstream = *mut c_void;
type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const BLOCK_SIZE: u32 = 128;

static PTX_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/naturust_kernels.ptx"));

extern "system" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
    fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: CUdevice) -> CUresult;
    fn cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult;
    fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleUnload(module: CUmodule) -> CUresult;
    fn cuModuleGetFunction(hfunc: *mut CUfunction, hmod: CUmodule, name: *const c_char)
        -> CUresult;
    fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, byte_count: usize) -> CUresult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, byte_count: usize) -> CUresult;
    fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        hstream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
}

#[inline]
fn check(call: &'static str, res: CUresult) -> Result<(), GpuError> {
    if res == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::Cuda { call, code: res })
    }
}

/// Probe device 0's name if CUDA is available.
pub fn probe_device_name() -> Result<String, GpuError> {
    unsafe {
        check("cuInit", cuInit(0))?;
        let mut count: c_int = 0;
        check("cuDeviceGetCount", cuDeviceGetCount(&mut count))?;
        if count <= 0 {
            return Err(GpuError::BackendUnavailable {
                backend: "cuda",
                reason: "no CUDA devices detected".into(),
            });
        }
        let mut dev: CUdevice = 0;
        check("cuDeviceGet", cuDeviceGet(&mut dev, 0))?;
        let mut buf = [0u8; 256];
        check(
            "cuDeviceGetName",
            cuDeviceGetName(buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int, dev),
        )?;
        let name = CStr::from_ptr(buf.as_ptr().cast::<c_char>())
            .to_string_lossy()
            .into_owned();
        Ok(name)
    }
}

struct DeviceBuf {
    ptr: CUdeviceptr,
    bytes: usize,
}

impl DeviceBuf {
    fn alloc(bytes: usize) -> Result<Self, GpuError> {
        let alloc_bytes = bytes.max(8);
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            check("cuMemAlloc_v2", cuMemAlloc_v2(&mut ptr, alloc_bytes))?;
        }
        Ok(Self {
            ptr,
            bytes: alloc_bytes,
        })
    }

    fn from_bytes(data: &[u8]) -> Result<Self, GpuError> {
        let buf = Self::alloc(data.len())?;
        if !data.is_empty() {
            buf.upload(data)?;
        }
        Ok(buf)
    }

    fn upload(&self, data: &[u8]) -> Result<(), GpuError> {
        debug_assert!(data.len() <= self.bytes);
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            check(
                "cuMemcpyHtoD_v2",
                cuMemcpyHtoD_v2(self.ptr, data.as_ptr().cast::<c_void>(), data.len()),
            )
        }
    }

    fn download(&self, dst: &mut [u8]) -> Result<(), GpuError> {
        debug_assert!(dst.len() <= self.bytes);
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            check(
                "cuMemcpyDtoH_v2",
                cuMemcpyDtoH_v2(dst.as_mut_ptr().cast::<c_void>(), self.ptr, dst.len()),
            )
        }
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = cuMemFree_v2(self.ptr);
            }
        }
    }
}

struct CudaContextHandle {
    device: CUdevice,
    ctx: CUcontext,
    module: CUmodule,
    device_name: String,
}

impl CudaContextHandle {
    fn new() -> Result<Self, GpuError> {
        unsafe {
            check("cuInit", cuInit(0))?;
            let mut count: c_int = 0;
            check("cuDeviceGetCount", cuDeviceGetCount(&mut count))?;
            if count <= 0 {
                return Err(GpuError::BackendUnavailable {
                    backend: "cuda",
                    reason: "no CUDA devices detected".into(),
                });
            }
            let mut device: CUdevice = 0;
            check("cuDeviceGet", cuDeviceGet(&mut device, 0))?;
            let mut name_buf = [0u8; 256];
            check(
                "cuDeviceGetName",
                cuDeviceGetName(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as c_int,
                    device,
                ),
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr().cast::<c_char>())
                .to_string_lossy()
                .into_owned();

            let mut ctx: CUcontext = ptr::null_mut();
            check(
                "cuDevicePrimaryCtxRetain",
                cuDevicePrimaryCtxRetain(&mut ctx, device),
            )?;
            check("cuCtxSetCurrent", cuCtxSetCurrent(ctx))?;

            // cuModuleLoadData expects a null-terminated PTX string.
            let mut ptx_z = Vec::with_capacity(PTX_BYTES.len() + 1);
            ptx_z.extend_from_slice(PTX_BYTES);
            ptx_z.push(0);
            let mut module: CUmodule = ptr::null_mut();
            let res = cuModuleLoadData(&mut module, ptx_z.as_ptr().cast::<c_void>());
            if res != CUDA_SUCCESS {
                let _ = cuDevicePrimaryCtxRelease_v2(device);
                return Err(GpuError::Cuda {
                    call: "cuModuleLoadData",
                    code: res,
                });
            }

            Ok(Self {
                device,
                ctx,
                module,
                device_name,
            })
        }
    }

    fn make_current(&self) -> Result<(), GpuError> {
        unsafe { check("cuCtxSetCurrent", cuCtxSetCurrent(self.ctx)) }
    }

    fn get_fn(&self, name: &str) -> Result<CUfunction, GpuError> {
        let cname = CString::new(name).expect("kernel name without NUL");
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            check(
                "cuModuleGetFunction",
                cuModuleGetFunction(&mut func, self.module, cname.as_ptr()),
            )?;
        }
        Ok(func)
    }
}

impl Drop for CudaContextHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = cuCtxSetCurrent(self.ctx);
            if !self.module.is_null() {
                let _ = cuModuleUnload(self.module);
            }
            let _ = cuDevicePrimaryCtxRelease_v2(self.device);
        }
    }
}

/// CUDA-backed batched model simulator.
pub struct CudaBatch {
    ctx: CudaContextHandle,
    step_fn: CUfunction,
    reset_fn: CUfunction,
    tune_fn: CUfunction,
    model_count: u32,
    d_cases: DeviceBuf,
    d_r400: DeviceBuf,
    d_states: DeviceBuf,
    d_inputs: DeviceBuf,
    d_outputs: DeviceBuf,
}

impl CudaBatch {
    pub fn new(initial_states: &[GpuModelState]) -> Result<Self, GpuError> {
        let ctx = CudaContextHandle::new()?;
        let step_fn = ctx.get_fn("step_models_kernel")?;
        let reset_fn = ctx.get_fn("reset_models_kernel")?;
        let tune_fn = ctx.get_fn("tune_model_kernel")?;

        let tables = packed_coefficients();
        let d_cases = DeviceBuf::from_bytes(as_bytes(&tables.cases))?;
        let d_r400 = DeviceBuf::from_bytes(as_bytes(std::slice::from_ref(&tables.readout400)))?;
        let d_states = DeviceBuf::from_bytes(as_bytes(initial_states))?;
        let d_inputs = DeviceBuf::alloc(initial_states.len() * std::mem::size_of::<GpuStepInput>())?;
        let d_outputs =
            DeviceBuf::alloc(initial_states.len() * std::mem::size_of::<GpuStepOutput>())?;

        Ok(Self {
            ctx,
            step_fn,
            reset_fn,
            tune_fn,
            model_count: initial_states.len() as u32,
            d_cases,
            d_r400,
            d_states,
            d_inputs,
            d_outputs,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    pub fn step(
        &mut self,
        dt: f64,
        inputs: &[GpuStepInput],
        outputs: &mut [GpuStepOutput],
    ) -> Result<(), GpuError> {
        self.ctx.make_current()?;
        self.d_inputs.upload(as_bytes(inputs))?;

        let mut p_cases = self.d_cases.ptr;
        let mut p_r400 = self.d_r400.ptr;
        let mut p_states = self.d_states.ptr;
        let mut p_inputs = self.d_inputs.ptr;
        let mut p_outputs = self.d_outputs.ptr;
        let mut dt_val = dt;
        let mut count_val = self.model_count;

        let mut params: [*mut c_void; 7] = [
            (&mut p_cases as *mut CUdeviceptr).cast(),
            (&mut p_r400 as *mut CUdeviceptr).cast(),
            (&mut p_states as *mut CUdeviceptr).cast(),
            (&mut p_inputs as *mut CUdeviceptr).cast(),
            (&mut p_outputs as *mut CUdeviceptr).cast(),
            (&mut dt_val as *mut f64).cast(),
            (&mut count_val as *mut u32).cast(),
        ];

        let grid_x = self.model_count.div_ceil(BLOCK_SIZE);
        unsafe {
            check(
                "cuLaunchKernel(step_models_kernel)",
                cuLaunchKernel(
                    self.step_fn,
                    grid_x,
                    1,
                    1,
                    BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )?;
            check("cuCtxSynchronize", cuCtxSynchronize())?;
        }
        self.d_outputs.download(as_bytes_mut(outputs))
    }

    pub fn reset_all(&mut self) -> Result<(), GpuError> {
        self.ctx.make_current()?;
        let mut p_states = self.d_states.ptr;
        let mut count_val = self.model_count;
        let mut params: [*mut c_void; 2] = [
            (&mut p_states as *mut CUdeviceptr).cast(),
            (&mut count_val as *mut u32).cast(),
        ];
        let grid_x = self.model_count.div_ceil(BLOCK_SIZE);
        unsafe {
            check(
                "cuLaunchKernel(reset_models_kernel)",
                cuLaunchKernel(
                    self.reset_fn,
                    grid_x,
                    1,
                    1,
                    BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )?;
            check("cuCtxSynchronize", cuCtxSynchronize())
        }
    }

    pub fn tune(
        &mut self,
        index: usize,
        softness: Option<f64>,
        damping: Option<f64>,
    ) -> Result<(), GpuError> {
        self.ctx.make_current()?;
        let mut p_states = self.d_states.ptr;
        let mut idx_val = index as u32;
        let mut set_soft: u32 = u32::from(softness.is_some());
        let mut soft_val = softness.unwrap_or(1.0);
        let mut set_damp: u32 = u32::from(damping.is_some());
        let mut damp_val = damping.unwrap_or(1.0);
        let mut params: [*mut c_void; 6] = [
            (&mut p_states as *mut CUdeviceptr).cast(),
            (&mut idx_val as *mut u32).cast(),
            (&mut set_soft as *mut u32).cast(),
            (&mut soft_val as *mut f64).cast(),
            (&mut set_damp as *mut u32).cast(),
            (&mut damp_val as *mut f64).cast(),
        ];
        unsafe {
            check(
                "cuLaunchKernel(tune_model_kernel)",
                cuLaunchKernel(
                    self.tune_fn,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )?;
            check("cuCtxSynchronize", cuCtxSynchronize())
        }
    }
}

/// CUDA-backed sparse `VertexMap` evaluator.
pub struct CudaVertexMap {
    ctx: CudaContextHandle,
    apply_fn: CUfunction,
    size: f64,
    vertex_count: u32,
    d_starts: DeviceBuf,
    d_point_indices: DeviceBuf,
    d_weights: DeviceBuf,
    d_disp: DeviceBuf,
    d_rot: DeviceBuf,
    d_out: DeviceBuf,
}

impl CudaVertexMap {
    pub fn new(csr: &CsrVertexMap) -> Result<Self, GpuError> {
        let ctx = CudaContextHandle::new()?;
        let apply_fn = ctx.get_fn("apply_vertex_map_kernel")?;
        let d_starts = DeviceBuf::from_bytes(as_bytes(&csr.starts))?;
        let d_point_indices = DeviceBuf::from_bytes(as_bytes(&csr.point_indices))?;
        let d_weights = DeviceBuf::from_bytes(as_bytes(&csr.weights))?;
        let d_disp = DeviceBuf::alloc(57 * std::mem::size_of::<f64>())?;
        let d_rot = DeviceBuf::alloc(9 * std::mem::size_of::<f64>())?;
        let d_out = DeviceBuf::alloc(csr.vertex_count * 3 * std::mem::size_of::<f64>())?;

        Ok(Self {
            ctx,
            apply_fn,
            size: csr.size,
            vertex_count: csr.vertex_count as u32,
            d_starts,
            d_point_indices,
            d_weights,
            d_disp,
            d_rot,
            d_out,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.device_name
    }

    pub fn apply(
        &mut self,
        displacement: &[f64; 57],
        rotation: Option<&[f64; 9]>,
        out: &mut [[f64; 3]],
    ) -> Result<(), GpuError> {
        self.ctx.make_current()?;
        self.d_disp.upload(as_bytes(displacement))?;
        let mut has_rot: u32 = 0;
        if let Some(rot) = rotation {
            self.d_rot.upload(as_bytes(rot))?;
            has_rot = 1;
        }

        let mut p_starts = self.d_starts.ptr;
        let mut p_indices = self.d_point_indices.ptr;
        let mut p_weights = self.d_weights.ptr;
        let mut p_disp = self.d_disp.ptr;
        let mut size_val = self.size;
        let mut p_rot = self.d_rot.ptr;
        let mut vcount = self.vertex_count;
        let mut p_out = self.d_out.ptr;

        let mut params: [*mut c_void; 9] = [
            (&mut p_starts as *mut CUdeviceptr).cast(),
            (&mut p_indices as *mut CUdeviceptr).cast(),
            (&mut p_weights as *mut CUdeviceptr).cast(),
            (&mut p_disp as *mut CUdeviceptr).cast(),
            (&mut size_val as *mut f64).cast(),
            (&mut p_rot as *mut CUdeviceptr).cast(),
            (&mut has_rot as *mut u32).cast(),
            (&mut vcount as *mut u32).cast(),
            (&mut p_out as *mut CUdeviceptr).cast(),
        ];

        let grid_x = self.vertex_count.div_ceil(BLOCK_SIZE);
        unsafe {
            check(
                "cuLaunchKernel(apply_vertex_map_kernel)",
                cuLaunchKernel(
                    self.apply_fn,
                    grid_x,
                    1,
                    1,
                    BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )?;
            check("cuCtxSynchronize", cuCtxSynchronize())?;
        }
        self.d_out.download(as_bytes_mut(out))
    }
}
