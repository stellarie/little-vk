//! Raw C ABI bindings to `include/vkhost.h`.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

#[repr(C)]
pub struct vkh_ctx {
    _private: [u8; 0],
}

#[repr(C)]
pub struct vkh_buf {
    _private: [u8; 0],
}

#[repr(C)]
pub struct vkh_pipe {
    _private: [u8; 0],
}

#[repr(C)]
pub struct vkh_cmd {
    _private: [u8; 0],
}

pub const VKH_MAX_BUFS: usize = 12;
pub const VKH_MAX_PUSH: usize = 128;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct vkh_info {
    pub name: [c_char; 256],
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_shared_mem: u32,
    pub max_wg_invocations: u32,
    pub min_storage_offset_align: u32,
    pub timestamp_valid_bits: u32,
    pub queue_family: u32,
    pub queue_family_count: u32,
    pub has_int_dot: u32,
    pub dot4_accelerated: u32,
    pub has_fp16: u32,
    pub has_int8: u32,
    pub has_coopmat: u32,
    pub coopmat_count: u32,
    pub shader_engines: u32,
    pub shader_arrays_per_engine: u32,
    pub cu_per_array: u32,
    pub simd_per_cu: u32,
    pub wave_per_simd: u32,
    pub active_cu: u32,
    pub heap_device_local: u64,
    pub heap_host: u64,
    pub max_alloc: u64,
    pub timestamp_period_ns: f64,
}

impl Default for vkh_info {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

extern "C" {
    pub fn vkh_last_error() -> *const c_char;

    pub fn vkh_create(device_index: c_int, queue_mode: c_int, layers_off: c_int) -> *mut vkh_ctx;
    pub fn vkh_destroy(ctx: *mut vkh_ctx);
    pub fn vkh_get_info(ctx: *mut vkh_ctx, out: *mut vkh_info) -> c_int;
    pub fn vkh_get_coopmat(ctx: *mut vkh_ctx, out: *mut u32, max_entries: c_int) -> c_int;

    pub fn vkh_buf_create(ctx: *mut vkh_ctx, bytes: u64, host_visible: c_int) -> *mut vkh_buf;
    pub fn vkh_buf_destroy(ctx: *mut vkh_ctx, buf: *mut vkh_buf);
    pub fn vkh_buf_size(buf: *const vkh_buf) -> u64;
    pub fn vkh_buf_map(buf: *mut vkh_buf) -> *mut c_void;
    pub fn vkh_buf_write(
        ctx: *mut vkh_ctx,
        buf: *mut vkh_buf,
        off: u64,
        src: *const c_void,
        bytes: u64,
    ) -> c_int;
    pub fn vkh_buf_read(
        ctx: *mut vkh_ctx,
        buf: *mut vkh_buf,
        off: u64,
        dst: *mut c_void,
        bytes: u64,
    ) -> c_int;
    pub fn vkh_buf_fill(
        ctx: *mut vkh_ctx,
        buf: *mut vkh_buf,
        off: u64,
        bytes: u64,
        value: u32,
    ) -> c_int;

    pub fn vkh_pipe_create(
        ctx: *mut vkh_ctx,
        spv: *const c_void,
        spv_bytes: usize,
        n_bufs: c_int,
        push_bytes: c_int,
        required_subgroup: c_int,
    ) -> *mut vkh_pipe;
    pub fn vkh_pipe_destroy(ctx: *mut vkh_ctx, pipe: *mut vkh_pipe);

    pub fn vkh_cmd_create(ctx: *mut vkh_ctx) -> *mut vkh_cmd;
    pub fn vkh_cmd_destroy(ctx: *mut vkh_ctx, cmd: *mut vkh_cmd);
    pub fn vkh_cmd_begin(cmd: *mut vkh_cmd, simultaneous: c_int) -> c_int;
    pub fn vkh_cmd_dispatch(
        cmd: *mut vkh_cmd,
        pipe: *mut vkh_pipe,
        bufs: *const *mut vkh_buf,
        offsets: *const u64,
        push: *const c_void,
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> c_int;
    pub fn vkh_cmd_dispatch_n(
        cmd: *mut vkh_cmd,
        pipe: *mut vkh_pipe,
        bufs: *const *mut vkh_buf,
        offsets: *const u64,
        push: *const c_void,
        gx: u32,
        gy: u32,
        gz: u32,
        count: c_int,
        barrier: c_int,
    ) -> c_int;
    pub fn vkh_cmd_barrier(cmd: *mut vkh_cmd) -> c_int;
    pub fn vkh_cmd_copy_to_host(
        cmd: *mut vkh_cmd,
        src: *mut vkh_buf,
        src_off: u64,
        dst: *mut vkh_buf,
        dst_off: u64,
        bytes: u64,
    ) -> c_int;
    pub fn vkh_cmd_end(cmd: *mut vkh_cmd) -> c_int;
    pub fn vkh_cmd_dispatch_count(cmd: *const vkh_cmd) -> c_int;

    pub fn vkh_cmd_submit(ctx: *mut vkh_ctx, cmd: *mut vkh_cmd, wait: c_int) -> c_int;
    pub fn vkh_wait_idle(ctx: *mut vkh_ctx) -> c_int;
    pub fn vkh_cmd_gpu_us(ctx: *mut vkh_ctx, cmd: *mut vkh_cmd) -> f64;

    pub fn vkh_bench_submit(
        ctx: *mut vkh_ctx,
        cmd: *mut vkh_cmd,
        iters: c_int,
        mode: c_int,
        rb: *mut vkh_buf,
        readback_bytes: u64,
        per_iter_us: *mut f64,
        wall_s: *mut f64,
        cpu_s: *mut f64,
    ) -> c_int;

    pub fn vkh_now_s() -> f64;
    pub fn vkh_process_cpu_s() -> f64;
}
