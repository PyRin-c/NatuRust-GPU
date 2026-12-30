//! Native Vulkan 1.3/1.4 Compute backend executing `f64` SPIR-V shaders (zero external crates).
//!
//! Selects the best compute-capable device with `shaderFloat64 == VK_TRUE` (preferring discrete GPUs).

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use crate::coeffs::packed_coefficients;
use crate::error::GpuError;
use crate::layout::{as_bytes, as_bytes_mut, GpuModelState, GpuStepInput, GpuStepOutput};
use crate::CsrVertexMap;

const WORKGROUP_SIZE: u32 = 128;

static STEP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/step_models.spv"));
static VMAP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vertex_map.spv"));

// ---------------------------------------------------------------------------
// Minimal Vulkan 1.3 FFI bindings (exact C ABI matching vulkan_core.h)
// ---------------------------------------------------------------------------

type VkResult = i32;
type VkFlags = u32;
type VkBool32 = u32;
type VkDeviceSize = u64;
type VkStructureType = u32;

// Dispatchable handles (pointers on 64-bit)
type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;

// Non-dispatchable handles (always uint64_t on 64-bit platforms)
type VkDeviceMemory = u64;
type VkBuffer = u64;
type VkShaderModule = u64;
type VkPipeline = u64;
type VkPipelineLayout = u64;
type VkPipelineCache = u64;
type VkDescriptorSetLayout = u64;
type VkDescriptorPool = u64;
type VkDescriptorSet = u64;
type VkCommandPool = u64;
type VkFence = u64;
type VkSemaphore = u64;

const VK_SUCCESS: VkResult = 0;
const VK_TRUE: VkBool32 = 1;
const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: VkStructureType = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: VkStructureType = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: VkStructureType = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: VkStructureType = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: VkStructureType = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: VkStructureType = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: VkStructureType = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: VkStructureType = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: VkStructureType = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: VkStructureType = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: VkStructureType = 46;

const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;

const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;

const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;

const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;

const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_TRANSFER_BIT: VkFlags = 0x0000_1000;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;
const VK_ACCESS_TRANSFER_READ_BIT: VkFlags = 0x0000_0800;
const VK_ACCESS_TRANSFER_WRITE_BIT: VkFlags = 0x0000_1000;

const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}

#[repr(C)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: VkExtent3D,
}

/// Exact 55-field `VkPhysicalDeviceFeatures` (all `VkBool32`).
/// Field 48 (`shaderFloat64`) is at index 48.
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceFeatures {
    fields: [VkBool32; 55],
}

impl Default for VkPhysicalDeviceFeatures {
    fn default() -> Self {
        Self { fields: [0; 55] }
    }
}

const FEATURE_SHADER_FLOAT64: usize = 48;

/// Prefix of `VkPhysicalDeviceProperties` (exact layout up through `deviceName`, padded to full struct size >= 824 bytes).
#[repr(C)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    // VkPhysicalDeviceLimits + VkPhysicalDeviceSparseProperties (opaque padding, >= 544 bytes; 1024 is plenty).
    _rest: [u64; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
    _pad: u32,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    _pad: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
    _pad: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
    _pad: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: VkFlags,
    p_immutable_samplers: *const u64,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
    _pad: u32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    descriptor_pool: VkDescriptorPool,
    descriptor_set_count: u32,
    p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorBufferInfo {
    buffer: VkBuffer,
    offset: VkDeviceSize,
    range: VkDeviceSize,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: VkStructureType,
    p_next: *const c_void,
    dst_set: VkDescriptorSet,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const u64,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkBufferCopy {
    src_offset: VkDeviceSize,
    dst_offset: VkDeviceSize,
    size: VkDeviceSize,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: VkStructureType,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const VkSemaphore,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const VkSemaphore,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: VkStructureType,
    p_next: *const c_void,
    flags: VkFlags,
}

extern "system" {
    fn vkCreateInstance(
        p_create_info: *const VkInstanceCreateInfo,
        p_allocator: *const c_void,
        p_instance: *mut VkInstance,
    ) -> VkResult;
    fn vkDestroyInstance(instance: VkInstance, p_allocator: *const c_void);
    fn vkEnumeratePhysicalDevices(
        instance: VkInstance,
        p_count: *mut u32,
        p_devices: *mut VkPhysicalDevice,
    ) -> VkResult;
    fn vkGetPhysicalDeviceProperties(
        physical_device: VkPhysicalDevice,
        p_properties: *mut VkPhysicalDeviceProperties,
    );
    fn vkGetPhysicalDeviceFeatures(
        physical_device: VkPhysicalDevice,
        p_features: *mut VkPhysicalDeviceFeatures,
    );
    fn vkGetPhysicalDeviceMemoryProperties(
        physical_device: VkPhysicalDevice,
        p_memory_properties: *mut VkPhysicalDeviceMemoryProperties,
    );
    fn vkGetPhysicalDeviceQueueFamilyProperties(
        physical_device: VkPhysicalDevice,
        p_count: *mut u32,
        p_props: *mut VkQueueFamilyProperties,
    );
    fn vkCreateDevice(
        physical_device: VkPhysicalDevice,
        p_create_info: *const VkDeviceCreateInfo,
        p_allocator: *const c_void,
        p_device: *mut VkDevice,
    ) -> VkResult;
    fn vkDestroyDevice(device: VkDevice, p_allocator: *const c_void);
    fn vkGetDeviceQueue(
        device: VkDevice,
        queue_family_index: u32,
        queue_index: u32,
        p_queue: *mut VkQueue,
    );
    fn vkCreateBuffer(
        device: VkDevice,
        p_create_info: *const VkBufferCreateInfo,
        p_allocator: *const c_void,
        p_buffer: *mut VkBuffer,
    ) -> VkResult;
    fn vkDestroyBuffer(device: VkDevice, buffer: VkBuffer, p_allocator: *const c_void);
    fn vkGetBufferMemoryRequirements(
        device: VkDevice,
        buffer: VkBuffer,
        p_reqs: *mut VkMemoryRequirements,
    );
    fn vkAllocateMemory(
        device: VkDevice,
        p_allocate_info: *const VkMemoryAllocateInfo,
        p_allocator: *const c_void,
        p_memory: *mut VkDeviceMemory,
    ) -> VkResult;
    fn vkFreeMemory(device: VkDevice, memory: VkDeviceMemory, p_allocator: *const c_void);
    fn vkBindBufferMemory(
        device: VkDevice,
        buffer: VkBuffer,
        memory: VkDeviceMemory,
        memory_offset: VkDeviceSize,
    ) -> VkResult;
    fn vkMapMemory(
        device: VkDevice,
        memory: VkDeviceMemory,
        offset: VkDeviceSize,
        size: VkDeviceSize,
        flags: VkFlags,
        pp_data: *mut *mut c_void,
    ) -> VkResult;
    fn vkUnmapMemory(device: VkDevice, memory: VkDeviceMemory);
    fn vkCreateShaderModule(
        device: VkDevice,
        p_create_info: *const VkShaderModuleCreateInfo,
        p_allocator: *const c_void,
        p_module: *mut VkShaderModule,
    ) -> VkResult;
    fn vkDestroyShaderModule(
        device: VkDevice,
        shader_module: VkShaderModule,
        p_allocator: *const c_void,
    );
    fn vkCreateDescriptorSetLayout(
        device: VkDevice,
        p_create_info: *const VkDescriptorSetLayoutCreateInfo,
        p_allocator: *const c_void,
        p_set_layout: *mut VkDescriptorSetLayout,
    ) -> VkResult;
    fn vkDestroyDescriptorSetLayout(
        device: VkDevice,
        set_layout: VkDescriptorSetLayout,
        p_allocator: *const c_void,
    );
    fn vkCreatePipelineLayout(
        device: VkDevice,
        p_create_info: *const VkPipelineLayoutCreateInfo,
        p_allocator: *const c_void,
        p_pipeline_layout: *mut VkPipelineLayout,
    ) -> VkResult;
    fn vkDestroyPipelineLayout(
        device: VkDevice,
        pipeline_layout: VkPipelineLayout,
        p_allocator: *const c_void,
    );
    fn vkCreateComputePipelines(
        device: VkDevice,
        pipeline_cache: VkPipelineCache,
        create_info_count: u32,
        p_create_infos: *const VkComputePipelineCreateInfo,
        p_allocator: *const c_void,
        p_pipelines: *mut VkPipeline,
    ) -> VkResult;
    fn vkDestroyPipeline(device: VkDevice, pipeline: VkPipeline, p_allocator: *const c_void);
    fn vkCreateDescriptorPool(
        device: VkDevice,
        p_create_info: *const VkDescriptorPoolCreateInfo,
        p_allocator: *const c_void,
        p_descriptor_pool: *mut VkDescriptorPool,
    ) -> VkResult;
    fn vkDestroyDescriptorPool(
        device: VkDevice,
        descriptor_pool: VkDescriptorPool,
        p_allocator: *const c_void,
    );
    fn vkAllocateDescriptorSets(
        device: VkDevice,
        p_allocate_info: *const VkDescriptorSetAllocateInfo,
        p_descriptor_sets: *mut VkDescriptorSet,
    ) -> VkResult;
    fn vkUpdateDescriptorSets(
        device: VkDevice,
        descriptor_write_count: u32,
        p_descriptor_writes: *const VkWriteDescriptorSet,
        descriptor_copy_count: u32,
        p_descriptor_copies: *const c_void,
    );
    fn vkCreateCommandPool(
        device: VkDevice,
        p_create_info: *const VkCommandPoolCreateInfo,
        p_allocator: *const c_void,
        p_command_pool: *mut VkCommandPool,
    ) -> VkResult;
    fn vkDestroyCommandPool(
        device: VkDevice,
        command_pool: VkCommandPool,
        p_allocator: *const c_void,
    );
    fn vkAllocateCommandBuffers(
        device: VkDevice,
        p_allocate_info: *const VkCommandBufferAllocateInfo,
        p_command_buffers: *mut VkCommandBuffer,
    ) -> VkResult;
    fn vkResetCommandBuffer(command_buffer: VkCommandBuffer, flags: VkFlags) -> VkResult;
    fn vkBeginCommandBuffer(
        command_buffer: VkCommandBuffer,
        p_begin_info: *const VkCommandBufferBeginInfo,
    ) -> VkResult;
    fn vkEndCommandBuffer(command_buffer: VkCommandBuffer) -> VkResult;
    fn vkCmdBindPipeline(
        command_buffer: VkCommandBuffer,
        pipeline_bind_point: u32,
        pipeline: VkPipeline,
    );
    fn vkCmdBindDescriptorSets(
        command_buffer: VkCommandBuffer,
        pipeline_bind_point: u32,
        layout: VkPipelineLayout,
        first_set: u32,
        descriptor_set_count: u32,
        p_descriptor_sets: *const VkDescriptorSet,
        dynamic_offset_count: u32,
        p_dynamic_offsets: *const u32,
    );
    fn vkCmdPushConstants(
        command_buffer: VkCommandBuffer,
        layout: VkPipelineLayout,
        stage_flags: VkFlags,
        offset: u32,
        size: u32,
        p_values: *const c_void,
    );
    fn vkCmdDispatch(
        command_buffer: VkCommandBuffer,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    );
    fn vkCmdCopyBuffer(
        command_buffer: VkCommandBuffer,
        src_buffer: VkBuffer,
        dst_buffer: VkBuffer,
        region_count: u32,
        p_regions: *const VkBufferCopy,
    );
    fn vkCmdPipelineBarrier(
        command_buffer: VkCommandBuffer,
        src_stage_mask: VkFlags,
        dst_stage_mask: VkFlags,
        dependency_flags: VkFlags,
        memory_barrier_count: u32,
        p_memory_barriers: *const VkMemoryBarrier,
        buffer_memory_barrier_count: u32,
        p_buffer_memory_barriers: *const c_void,
        image_memory_barrier_count: u32,
        p_image_memory_barriers: *const c_void,
    );
    fn vkCreateFence(
        device: VkDevice,
        p_create_info: *const VkFenceCreateInfo,
        p_allocator: *const c_void,
        p_fence: *mut VkFence,
    ) -> VkResult;
    fn vkDestroyFence(device: VkDevice, fence: VkFence, p_allocator: *const c_void);
    fn vkResetFences(device: VkDevice, fence_count: u32, p_fences: *const VkFence) -> VkResult;
    fn vkWaitForFences(
        device: VkDevice,
        fence_count: u32,
        p_fences: *const VkFence,
        wait_all: VkBool32,
        timeout: u64,
    ) -> VkResult;
    fn vkQueueSubmit(
        queue: VkQueue,
        submit_count: u32,
        p_submits: *const VkSubmitInfo,
        fence: VkFence,
    ) -> VkResult;
    fn vkDeviceWaitIdle(device: VkDevice) -> VkResult;
}

#[inline]
fn vk_check(call: &'static str, res: VkResult) -> Result<(), GpuError> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        Err(GpuError::Vulkan { call, code: res })
    }
}

// ---------------------------------------------------------------------------
// Vulkan device & memory helpers
// ---------------------------------------------------------------------------

struct SelectedDevice {
    physical: VkPhysicalDevice,
    queue_family: u32,
    name: String,
    mem_props: VkPhysicalDeviceMemoryProperties,
}

fn create_instance() -> Result<VkInstance, GpuError> {
    let app_name = b"naturust-gpu\0";
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr().cast(),
        application_version: vk_make_api_version(0, 0, 1, 0),
        p_engine_name: app_name.as_ptr().cast(),
        engine_version: vk_make_api_version(0, 0, 1, 0),
        api_version: vk_make_api_version(0, 1, 3, 0),
    };
    let ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };
    let mut instance: VkInstance = ptr::null_mut();
    unsafe {
        vk_check("vkCreateInstance", vkCreateInstance(&ci, ptr::null(), &mut instance))?;
    }
    Ok(instance)
}

fn pick_physical_device(instance: VkInstance) -> Result<SelectedDevice, GpuError> {
    unsafe {
        let mut count = 0u32;
        vk_check(
            "vkEnumeratePhysicalDevices(count)",
            vkEnumeratePhysicalDevices(instance, &mut count, ptr::null_mut()),
        )?;
        if count == 0 {
            return Err(GpuError::BackendUnavailable {
                backend: "vulkan",
                reason: "no Vulkan physical devices found".into(),
            });
        }
        let mut devs = vec![ptr::null_mut(); count as usize];
        vk_check(
            "vkEnumeratePhysicalDevices",
            vkEnumeratePhysicalDevices(instance, &mut count, devs.as_mut_ptr()),
        )?;

        let mut best: Option<(i32, SelectedDevice)> = None;
        for phys in devs {
            let mut features = VkPhysicalDeviceFeatures::default();
            vkGetPhysicalDeviceFeatures(phys, &mut features);
            if features.fields[FEATURE_SHADER_FLOAT64] != VK_TRUE {
                continue;
            }
            let mut qcount = 0u32;
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &mut qcount, ptr::null_mut());
            let mut qprops: Vec<VkQueueFamilyProperties> = (0..qcount)
                .map(|_| VkQueueFamilyProperties {
                    queue_flags: 0,
                    queue_count: 0,
                    timestamp_valid_bits: 0,
                    min_image_transfer_granularity: VkExtent3D {
                        width: 0,
                        height: 0,
                        depth: 0,
                    },
                })
                .collect();
            vkGetPhysicalDeviceQueueFamilyProperties(phys, &mut qcount, qprops.as_mut_ptr());
            let Some((q_idx, _)) = qprops
                .iter()
                .enumerate()
                .find(|(_, p)| p.queue_count > 0 && (p.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };

            let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
            vkGetPhysicalDeviceProperties(phys, &mut props);
            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let mut mem_props: VkPhysicalDeviceMemoryProperties = std::mem::zeroed();
            vkGetPhysicalDeviceMemoryProperties(phys, &mut mem_props);

            let score = if props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU {
                100
            } else {
                10
            };
            if best.as_ref().map_or(true, |(s, _)| score > *s) {
                best = Some((
                    score,
                    SelectedDevice {
                        physical: phys,
                        queue_family: q_idx as u32,
                        name,
                        mem_props,
                    },
                ));
            }
        }

        best.map(|(_, d)| d).ok_or_else(|| GpuError::BackendUnavailable {
            backend: "vulkan",
            reason: "no Vulkan compute device with shaderFloat64 support found".into(),
        })
    }
}

/// Probe the preferred `shaderFloat64`-capable Vulkan device name.
pub fn probe_device_name() -> Result<String, GpuError> {
    let instance = create_instance()?;
    let res = pick_physical_device(instance).map(|d| d.name);
    unsafe {
        vkDestroyInstance(instance, ptr::null());
    }
    res
}

struct VkContext {
    instance: VkInstance,
    device: VkDevice,
    queue: VkQueue,
    cmd_pool: VkCommandPool,
    cmd_buf: VkCommandBuffer,
    fence: VkFence,
    mem_props: VkPhysicalDeviceMemoryProperties,
    device_name: String,
}

impl VkContext {
    fn new() -> Result<Self, GpuError> {
        let instance = create_instance()?;
        let selected = match pick_physical_device(instance) {
            Ok(s) => s,
            Err(e) => {
                unsafe { vkDestroyInstance(instance, ptr::null()) };
                return Err(e);
            }
        };

        let priority = 1.0f32;
        let qci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: selected.queue_family,
            queue_count: 1,
            p_queue_priorities: &priority,
        };
        let mut enabled_features = VkPhysicalDeviceFeatures::default();
        enabled_features.fields[FEATURE_SHADER_FLOAT64] = VK_TRUE;

        let dci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &qci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: &enabled_features,
        };

        let mut device: VkDevice = ptr::null_mut();
        unsafe {
            if let Err(e) = vk_check(
                "vkCreateDevice",
                vkCreateDevice(selected.physical, &dci, ptr::null(), &mut device),
            ) {
                vkDestroyInstance(instance, ptr::null());
                return Err(e);
            }
            let mut queue: VkQueue = ptr::null_mut();
            vkGetDeviceQueue(device, selected.queue_family, 0, &mut queue);

            let cpci = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: selected.queue_family,
            };
            let mut cmd_pool: VkCommandPool = 0;
            vk_check(
                "vkCreateCommandPool",
                vkCreateCommandPool(device, &cpci, ptr::null(), &mut cmd_pool),
            )?;

            let cbai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
            vk_check(
                "vkAllocateCommandBuffers",
                vkAllocateCommandBuffers(device, &cbai, &mut cmd_buf),
            )?;

            let fci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
            };
            let mut fence: VkFence = 0;
            vk_check("vkCreateFence", vkCreateFence(device, &fci, ptr::null(), &mut fence))?;

            Ok(Self {
                instance,
                device,
                queue,
                cmd_pool,
                cmd_buf,
                fence,
                mem_props: selected.mem_props,
                device_name: selected.name,
            })
        }
    }

    fn find_memory_type(&self, type_bits: u32, required: VkFlags) -> Result<u32, GpuError> {
        for i in 0..self.mem_props.memory_type_count {
            if (type_bits & (1u32 << i)) != 0
                && (self.mem_props.memory_types[i as usize].property_flags & required) == required
            {
                return Ok(i);
            }
        }
        Err(GpuError::BackendUnavailable {
            backend: "vulkan",
            reason: format!("no suitable Vulkan memory type for flags 0x{required:x}"),
        })
    }

    fn create_buffer(
        &self,
        size: usize,
        usage: VkFlags,
        mem_flags: VkFlags,
    ) -> Result<VkBuf, GpuError> {
        let alloc_size = size.max(16) as VkDeviceSize;
        let bci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_size,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let mut memory: VkDeviceMemory = 0;
        unsafe {
            vk_check(
                "vkCreateBuffer",
                vkCreateBuffer(self.device, &bci, ptr::null(), &mut buffer),
            )?;
            let mut reqs: VkMemoryRequirements = std::mem::zeroed();
            vkGetBufferMemoryRequirements(self.device, buffer, &mut reqs);
            let mem_type = self.find_memory_type(reqs.memory_type_bits, mem_flags)?;
            let mai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: ptr::null(),
                allocation_size: reqs.size,
                memory_type_index: mem_type,
                _pad: 0,
            };
            if let Err(e) = vk_check(
                "vkAllocateMemory",
                vkAllocateMemory(self.device, &mai, ptr::null(), &mut memory),
            ) {
                vkDestroyBuffer(self.device, buffer, ptr::null());
                return Err(e);
            }
            if let Err(e) = vk_check(
                "vkBindBufferMemory",
                vkBindBufferMemory(self.device, buffer, memory, 0),
            ) {
                vkFreeMemory(self.device, memory, ptr::null());
                vkDestroyBuffer(self.device, buffer, ptr::null());
                return Err(e);
            }

            let mut mapped: *mut u8 = ptr::null_mut();
            if (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0 {
                let mut raw: *mut c_void = ptr::null_mut();
                vk_check(
                    "vkMapMemory",
                    vkMapMemory(self.device, memory, 0, VK_WHOLE_SIZE, 0, &mut raw),
                )?;
                mapped = raw.cast::<u8>();
            }

            Ok(VkBuf {
                device: self.device,
                buffer,
                memory,
                size: alloc_size,
                mapped,
            })
        }
    }

    fn upload_device_local(&self, data: &[u8]) -> Result<VkBuf, GpuError> {
        let staging = self.create_buffer(
            data.len(),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        staging.write(data);
        let dst = self.create_buffer(
            data.len(),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        if !data.is_empty() {
            self.submit_commands(|cmd| unsafe {
                let region = VkBufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: data.len() as VkDeviceSize,
                };
                vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &region);
            })?;
        }
        Ok(dst)
    }

    fn submit_commands(&self, record: impl FnOnce(VkCommandBuffer)) -> Result<(), GpuError> {
        unsafe {
            vk_check("vkResetCommandBuffer", vkResetCommandBuffer(self.cmd_buf, 0))?;
            let begin = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: ptr::null(),
            };
            vk_check("vkBeginCommandBuffer", vkBeginCommandBuffer(self.cmd_buf, &begin))?;
            record(self.cmd_buf);
            vk_check("vkEndCommandBuffer", vkEndCommandBuffer(self.cmd_buf))?;

            vk_check("vkResetFences", vkResetFences(self.device, 1, &self.fence))?;
            let submit = VkSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                p_next: ptr::null(),
                wait_semaphore_count: 0,
                p_wait_semaphores: ptr::null(),
                p_wait_dst_stage_mask: ptr::null(),
                command_buffer_count: 1,
                p_command_buffers: &self.cmd_buf,
                signal_semaphore_count: 0,
                p_signal_semaphores: ptr::null(),
            };
            vk_check("vkQueueSubmit", vkQueueSubmit(self.queue, 1, &submit, self.fence))?;
            vk_check(
                "vkWaitForFences",
                vkWaitForFences(self.device, 1, &self.fence, VK_TRUE, u64::MAX),
            )
        }
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = vkDeviceWaitIdle(self.device);
            if self.fence != 0 {
                vkDestroyFence(self.device, self.fence, ptr::null());
            }
            if self.cmd_pool != 0 {
                vkDestroyCommandPool(self.device, self.cmd_pool, ptr::null());
            }
            if !self.device.is_null() {
                vkDestroyDevice(self.device, ptr::null());
            }
            if !self.instance.is_null() {
                vkDestroyInstance(self.instance, ptr::null());
            }
        }
    }
}

struct VkBuf {
    device: VkDevice,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    size: VkDeviceSize,
    mapped: *mut u8,
}

impl VkBuf {
    fn write(&self, data: &[u8]) {
        debug_assert!(!self.mapped.is_null());
        debug_assert!(data.len() as u64 <= self.size);
        if !data.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr(), self.mapped, data.len());
            }
        }
    }

    fn read(&self, dst: &mut [u8]) {
        debug_assert!(!self.mapped.is_null());
        debug_assert!(dst.len() as u64 <= self.size);
        if !dst.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(self.mapped, dst.as_mut_ptr(), dst.len());
            }
        }
    }
}

impl Drop for VkBuf {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                vkUnmapMemory(self.device, self.memory);
            }
            if self.buffer != 0 {
                vkDestroyBuffer(self.device, self.buffer, ptr::null());
            }
            if self.memory != 0 {
                vkFreeMemory(self.device, self.memory, ptr::null());
            }
        }
    }
}

struct ComputePipeline {
    device: VkDevice,
    set_layout: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    desc_pool: VkDescriptorPool,
    desc_set: VkDescriptorSet,
}

impl ComputePipeline {
    fn new(
        device: VkDevice,
        spv_bytes: &[u8],
        push_constant_size: u32,
        buffers: &[VkBuffer],
    ) -> Result<Self, GpuError> {
        assert_eq!(spv_bytes.len() % 4, 0, "SPIR-V length must be a multiple of 4");
        let words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        unsafe {
            let smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: spv_bytes.len(),
                p_code: words.as_ptr(),
            };
            let mut shader_module: VkShaderModule = 0;
            vk_check(
                "vkCreateShaderModule",
                vkCreateShaderModule(device, &smci, ptr::null(), &mut shader_module),
            )?;

            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..buffers.len() as u32)
                .map(|b| VkDescriptorSetLayoutBinding {
                    binding: b,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                })
                .collect();
            let dslci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: bindings.len() as u32,
                p_bindings: bindings.as_ptr(),
            };
            let mut set_layout: VkDescriptorSetLayout = 0;
            vk_check(
                "vkCreateDescriptorSetLayout",
                vkCreateDescriptorSetLayout(device, &dslci, ptr::null(), &mut set_layout),
            )?;

            let pcr = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: push_constant_size,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &set_layout,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut layout: VkPipelineLayout = 0;
            vk_check(
                "vkCreatePipelineLayout",
                vkCreatePipelineLayout(device, &plci, ptr::null(), &mut layout),
            )?;

            let entry = b"main\0";
            let cpci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: shader_module,
                    p_name: entry.as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
                _pad: 0,
            };
            let mut pipeline: VkPipeline = 0;
            let pipe_res = vkCreateComputePipelines(device, 0, 1, &cpci, ptr::null(), &mut pipeline);
            vkDestroyShaderModule(device, shader_module, ptr::null());
            vk_check("vkCreateComputePipelines", pipe_res)?;

            let pool_size = VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: buffers.len() as u32,
            };
            let dpci = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 1,
                p_pool_sizes: &pool_size,
            };
            let mut desc_pool: VkDescriptorPool = 0;
            vk_check(
                "vkCreateDescriptorPool",
                vkCreateDescriptorPool(device, &dpci, ptr::null(), &mut desc_pool),
            )?;

            let dsai = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: &set_layout,
            };
            let mut desc_set: VkDescriptorSet = 0;
            vk_check(
                "vkAllocateDescriptorSets",
                vkAllocateDescriptorSets(device, &dsai, &mut desc_set),
            )?;

            let buf_infos: Vec<VkDescriptorBufferInfo> = buffers
                .iter()
                .map(|&buffer| VkDescriptorBufferInfo {
                    buffer,
                    offset: 0,
                    range: VK_WHOLE_SIZE,
                })
                .collect();
            let writes: Vec<VkWriteDescriptorSet> = buf_infos
                .iter()
                .enumerate()
                .map(|(i, info)| VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: desc_set,
                    dst_binding: i as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: info,
                    p_texel_buffer_view: ptr::null(),
                })
                .collect();
            vkUpdateDescriptorSets(device, writes.len() as u32, writes.as_ptr(), 0, ptr::null());

            Ok(Self {
                device,
                set_layout,
                layout,
                pipeline,
                desc_pool,
                desc_set,
            })
        }
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        unsafe {
            let _ = vkDeviceWaitIdle(self.device);
            if self.desc_pool != 0 {
                vkDestroyDescriptorPool(self.device, self.desc_pool, ptr::null());
            }
            if self.pipeline != 0 {
                vkDestroyPipeline(self.device, self.pipeline, ptr::null());
            }
            if self.layout != 0 {
                vkDestroyPipelineLayout(self.device, self.layout, ptr::null());
            }
            if self.set_layout != 0 {
                vkDestroyDescriptorSetLayout(self.device, self.set_layout, ptr::null());
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StepPushConstants {
    dt: f64,
    tune_softness: f64,
    tune_damping: f64,
    model_count: u32,
    mode: u32,
    tune_index: u32,
    tune_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VertexMapPushConstants {
    size: f64,
    rotation: [f64; 9],
    vertex_count: u32,
    has_rotation: u32,
    _pad0: u32,
    _pad1: u32,
}

// ---------------------------------------------------------------------------
// Public VulkanBatch & VulkanVertexMap
// ---------------------------------------------------------------------------

/// Native Vulkan 1.3/1.4 Compute `f64` batched simulator.
///
/// Field drop order matters: pipelines and buffers drop BEFORE `ctx` (`VkDevice`).
pub struct VulkanBatch {
    pipeline: ComputePipeline,
    _b_cases: VkBuf,
    _b_r400: VkBuf,
    _b_states: VkBuf,
    b_inputs_dev: VkBuf,
    b_outputs_dev: VkBuf,
    b_inputs_stage: VkBuf,
    b_outputs_stage: VkBuf,
    model_count: u32,
    in_bytes: usize,
    out_bytes: usize,
    ctx: VkContext,
}

impl VulkanBatch {
    pub fn new(initial_states: &[GpuModelState]) -> Result<Self, GpuError> {
        let ctx = VkContext::new()?;
        let tables = packed_coefficients();

        let b_cases = ctx.upload_device_local(as_bytes(&tables.cases))?;
        let b_r400 = ctx.upload_device_local(as_bytes(std::slice::from_ref(&tables.readout400)))?;
        let b_states = ctx.upload_device_local(as_bytes(initial_states))?;

        let in_bytes = initial_states.len() * std::mem::size_of::<GpuStepInput>();
        let out_bytes = initial_states.len() * std::mem::size_of::<GpuStepOutput>();

        let b_inputs_dev = ctx.create_buffer(
            in_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        let b_outputs_dev = ctx.create_buffer(
            out_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        let b_inputs_stage = ctx.create_buffer(
            in_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let b_outputs_stage = ctx.create_buffer(
            out_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let pipeline = ComputePipeline::new(
            ctx.device,
            STEP_SPV,
            std::mem::size_of::<StepPushConstants>() as u32,
            &[
                b_cases.buffer,
                b_r400.buffer,
                b_states.buffer,
                b_inputs_dev.buffer,
                b_outputs_dev.buffer,
            ],
        )?;

        Ok(Self {
            pipeline,
            _b_cases: b_cases,
            _b_r400: b_r400,
            _b_states: b_states,
            b_inputs_dev,
            b_outputs_dev,
            b_inputs_stage,
            b_outputs_stage,
            model_count: initial_states.len() as u32,
            in_bytes,
            out_bytes,
            ctx,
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
        self.b_inputs_stage.write(as_bytes(inputs));

        let pc = StepPushConstants {
            dt,
            tune_softness: 1.0,
            tune_damping: 1.0,
            model_count: self.model_count,
            mode: 0,
            tune_index: 0,
            tune_flags: 0,
        };
        let groups = self.model_count.div_ceil(WORKGROUP_SIZE);
        let in_bytes = self.in_bytes as VkDeviceSize;
        let out_bytes = self.out_bytes as VkDeviceSize;

        self.ctx.submit_commands(|cmd| unsafe {
            let copy_in = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: in_bytes,
            };
            vkCmdCopyBuffer(cmd, self.b_inputs_stage.buffer, self.b_inputs_dev.buffer, 1, &copy_in);

            let b1 = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_SHADER_READ_BIT,
            };
            vkCmdPipelineBarrier(
                cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0,
                1,
                &b1,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline.pipeline);
            vkCmdBindDescriptorSets(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipeline.layout,
                0,
                1,
                &self.pipeline.desc_set,
                0,
                ptr::null(),
            );
            vkCmdPushConstants(
                cmd,
                self.pipeline.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<StepPushConstants>() as u32,
                (&pc as *const StepPushConstants).cast(),
            );
            vkCmdDispatch(cmd, groups, 1, 1);

            let b2 = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
            };
            vkCmdPipelineBarrier(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &b2,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );

            let copy_out = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: out_bytes,
            };
            vkCmdCopyBuffer(
                cmd,
                self.b_outputs_dev.buffer,
                self.b_outputs_stage.buffer,
                1,
                &copy_out,
            );
        })?;

        self.b_outputs_stage.read(as_bytes_mut(outputs));
        Ok(())
    }

    pub fn reset_all(&mut self) -> Result<(), GpuError> {
        let pc = StepPushConstants {
            dt: 0.0,
            tune_softness: 1.0,
            tune_damping: 1.0,
            model_count: self.model_count,
            mode: 1,
            tune_index: 0,
            tune_flags: 0,
        };
        let groups = self.model_count.div_ceil(WORKGROUP_SIZE);
        self.ctx.submit_commands(|cmd| unsafe {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline.pipeline);
            vkCmdBindDescriptorSets(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipeline.layout,
                0,
                1,
                &self.pipeline.desc_set,
                0,
                ptr::null(),
            );
            vkCmdPushConstants(
                cmd,
                self.pipeline.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<StepPushConstants>() as u32,
                (&pc as *const StepPushConstants).cast(),
            );
            vkCmdDispatch(cmd, groups, 1, 1);
        })
    }

    pub fn tune(
        &mut self,
        index: usize,
        softness: Option<f64>,
        damping: Option<f64>,
    ) -> Result<(), GpuError> {
        let mut flags = 0u32;
        if softness.is_some() {
            flags |= 1;
        }
        if damping.is_some() {
            flags |= 2;
        }
        let pc = StepPushConstants {
            dt: 0.0,
            tune_softness: softness.unwrap_or(1.0),
            tune_damping: damping.unwrap_or(1.0),
            model_count: self.model_count,
            mode: 2,
            tune_index: index as u32,
            tune_flags: flags,
        };
        self.ctx.submit_commands(|cmd| unsafe {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline.pipeline);
            vkCmdBindDescriptorSets(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipeline.layout,
                0,
                1,
                &self.pipeline.desc_set,
                0,
                ptr::null(),
            );
            vkCmdPushConstants(
                cmd,
                self.pipeline.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<StepPushConstants>() as u32,
                (&pc as *const StepPushConstants).cast(),
            );
            vkCmdDispatch(cmd, 1, 1, 1);
        })
    }
}

/// Native Vulkan 1.3/1.4 Compute `f64` sparse `VertexMap` evaluator.
pub struct VulkanVertexMap {
    pipeline: ComputePipeline,
    _b_starts: VkBuf,
    _b_indices: VkBuf,
    _b_weights: VkBuf,
    b_disp: VkBuf,
    b_out_dev: VkBuf,
    b_out_stage: VkBuf,
    size: f64,
    vertex_count: u32,
    out_bytes: usize,
    ctx: VkContext,
}

impl VulkanVertexMap {
    pub fn new(csr: &CsrVertexMap) -> Result<Self, GpuError> {
        let ctx = VkContext::new()?;
        let b_starts = ctx.upload_device_local(as_bytes(&csr.starts))?;
        let b_indices = ctx.upload_device_local(as_bytes(&csr.point_indices))?;
        let b_weights = ctx.upload_device_local(as_bytes(&csr.weights))?;
        let b_disp = ctx.create_buffer(
            57 * std::mem::size_of::<f64>(),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;
        let out_bytes = csr.vertex_count * 3 * std::mem::size_of::<f64>();
        let b_out_dev = ctx.create_buffer(
            out_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        )?;
        let b_out_stage = ctx.create_buffer(
            out_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        )?;

        let pipeline = ComputePipeline::new(
            ctx.device,
            VMAP_SPV,
            std::mem::size_of::<VertexMapPushConstants>() as u32,
            &[
                b_starts.buffer,
                b_indices.buffer,
                b_weights.buffer,
                b_disp.buffer,
                b_out_dev.buffer,
            ],
        )?;

        Ok(Self {
            pipeline,
            _b_starts: b_starts,
            _b_indices: b_indices,
            _b_weights: b_weights,
            b_disp,
            b_out_dev,
            b_out_stage,
            size: csr.size,
            vertex_count: csr.vertex_count as u32,
            out_bytes,
            ctx,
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
        self.b_disp.write(as_bytes(displacement));
        let pc = VertexMapPushConstants {
            size: self.size,
            rotation: rotation.copied().unwrap_or([0.0; 9]),
            vertex_count: self.vertex_count,
            has_rotation: u32::from(rotation.is_some()),
            _pad0: 0,
            _pad1: 0,
        };
        let groups = self.vertex_count.div_ceil(WORKGROUP_SIZE);
        let out_bytes = self.out_bytes as VkDeviceSize;

        self.ctx.submit_commands(|cmd| unsafe {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, self.pipeline.pipeline);
            vkCmdBindDescriptorSets(
                cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                self.pipeline.layout,
                0,
                1,
                &self.pipeline.desc_set,
                0,
                ptr::null(),
            );
            vkCmdPushConstants(
                cmd,
                self.pipeline.layout,
                VK_SHADER_STAGE_COMPUTE_BIT,
                0,
                std::mem::size_of::<VertexMapPushConstants>() as u32,
                (&pc as *const VertexMapPushConstants).cast(),
            );
            vkCmdDispatch(cmd, groups, 1, 1);

            let barrier = VkMemoryBarrier {
                s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                p_next: ptr::null(),
                src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                dst_access_mask: VK_ACCESS_TRANSFER_READ_BIT,
            };
            vkCmdPipelineBarrier(
                cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                0,
                1,
                &barrier,
                0,
                ptr::null(),
                0,
                ptr::null(),
            );

            let copy_out = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: out_bytes,
            };
            vkCmdCopyBuffer(
                cmd,
                self.b_out_dev.buffer,
                self.b_out_stage.buffer,
                1,
                &copy_out,
            );
        })?;

        self.b_out_stage.read(as_bytes_mut(out));
        Ok(())
    }
}
