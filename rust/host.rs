//! Safe RAII wrappers over `vkhost.h` with static VRAM byte accounting and structured logging.

use std::ffi::{c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ffi;
use crate::log::{json_str, log_event};

pub fn last_error() -> String {
    unsafe {
        let p = ffi::vkh_last_error();
        if p.is_null() {
            "unknown vkhost error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_shared_mem: u32,
    pub max_wg_invocations: u32,
    pub has_int_dot: bool,
    pub dot4_accelerated: bool,
    pub has_fp16: bool,
    pub has_int8: bool,
    pub has_coopmat: bool,
    pub active_cu: u32,
    pub heap_device_local: u64,
    pub heap_host: u64,
    pub max_alloc: u64,
    pub timestamp_period_ns: f64,
}

impl From<ffi::vkh_info> for DeviceInfo {
    fn from(raw: ffi::vkh_info) -> Self {
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()).to_string_lossy().into_owned() };
        Self {
            name,
            api_version: raw.api_version,
            driver_version: raw.driver_version,
            vendor_id: raw.vendor_id,
            device_id: raw.device_id,
            subgroup_size: raw.subgroup_size,
            min_subgroup_size: raw.min_subgroup_size,
            max_subgroup_size: raw.max_subgroup_size,
            max_shared_mem: raw.max_shared_mem,
            max_wg_invocations: raw.max_wg_invocations,
            has_int_dot: raw.has_int_dot != 0,
            dot4_accelerated: raw.dot4_accelerated != 0,
            has_fp16: raw.has_fp16 != 0,
            has_int8: raw.has_int8 != 0,
            has_coopmat: raw.has_coopmat != 0,
            active_cu: raw.active_cu,
            heap_device_local: raw.heap_device_local,
            heap_host: raw.heap_host,
            max_alloc: raw.max_alloc,
            timestamp_period_ns: raw.timestamp_period_ns,
        }
    }
}

pub struct VkCtx {
    raw: *mut ffi::vkh_ctx,
    device_bytes: AtomicU64,
    host_bytes: AtomicU64,
    peak_device_bytes: AtomicU64,
}

impl VkCtx {
    pub fn new(device_index: i32, queue_mode: i32, layers_off: bool) -> Result<Self, String> {
        let raw = unsafe { ffi::vkh_create(device_index, queue_mode, layers_off as i32) };
        if raw.is_null() {
            return Err(last_error());
        }
        let ctx = Self {
            raw,
            device_bytes: AtomicU64::new(0),
            host_bytes: AtomicU64::new(0),
            peak_device_bytes: AtomicU64::new(0),
        };
        if let Ok(info) = ctx.info() {
            log_event(
                "device_info",
                &[
                    ("name", json_str(&info.name)),
                    ("vendor_id", format!("{}", info.vendor_id)),
                    ("subgroup_size", format!("{}", info.subgroup_size)),
                    ("min_subgroup", format!("{}", info.min_subgroup_size)),
                    ("max_subgroup", format!("{}", info.max_subgroup_size)),
                    ("max_shared_mem", format!("{}", info.max_shared_mem)),
                    ("has_fp16", format!("{}", info.has_fp16)),
                    ("has_int8", format!("{}", info.has_int8)),
                    ("dot4_accel", format!("{}", info.dot4_accelerated)),
                    ("heap_device_local_mb", format!("{:.1}", info.heap_device_local as f64 / (1024.0 * 1024.0))),
                    ("active_cu", format!("{}", info.active_cu)),
                ],
            );
        }
        Ok(ctx)
    }

    pub fn raw(&self) -> *mut ffi::vkh_ctx {
        self.raw
    }

    pub fn info(&self) -> Result<DeviceInfo, String> {
        let mut raw = ffi::vkh_info::default();
        let rc = unsafe { ffi::vkh_get_info(self.raw, &mut raw) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(DeviceInfo::from(raw))
    }

    pub fn device_bytes(&self) -> u64 {
        self.device_bytes.load(Ordering::Relaxed)
    }

    pub fn peak_device_bytes(&self) -> u64 {
        self.peak_device_bytes.load(Ordering::Relaxed)
    }

    pub fn host_bytes(&self) -> u64 {
        self.host_bytes.load(Ordering::Relaxed)
    }

    pub fn alloc(&self, bytes: u64, host_visible: bool, label: &str) -> Result<VkBuf<'_>, String> {
        let alloc_bytes = bytes.max(4);
        let raw = unsafe { ffi::vkh_buf_create(self.raw, alloc_bytes, host_visible as i32) };
        if raw.is_null() {
            return Err(format!("vkh_buf_create({}, host={}): {}", alloc_bytes, host_visible, last_error()));
        }
        if host_visible {
            self.host_bytes.fetch_add(alloc_bytes, Ordering::Relaxed);
        } else {
            let cur = self.device_bytes.fetch_add(alloc_bytes, Ordering::Relaxed) + alloc_bytes;
            self.peak_device_bytes.fetch_max(cur, Ordering::Relaxed);
        }
        log_event(
            "vram_alloc",
            &[
                ("label", json_str(label)),
                ("bytes", format!("{}", alloc_bytes)),
                ("host_visible", format!("{}", host_visible)),
                ("live_device_bytes", format!("{}", self.device_bytes())),
            ],
        );
        Ok(VkBuf {
            ctx: self,
            raw,
            bytes: alloc_bytes,
            host_visible,
        })
    }

    pub fn alloc_zeros(&self, bytes: u64, label: &str) -> Result<VkBuf<'_>, String> {
        let buf = self.alloc(bytes, false, label)?;
        buf.fill(0)?;
        Ok(buf)
    }

    pub fn alloc_slice<T: Copy>(&self, data: &[T], label: &str) -> Result<VkBuf<'_>, String> {
        let bytes = std::mem::size_of_val(data) as u64;
        let buf = self.alloc(bytes, false, label)?;
        if bytes > 0 {
            buf.write_slice(0, data)?;
        }
        Ok(buf)
    }

    pub fn pipe(
        &self,
        spv: &[u8],
        n_bufs: i32,
        push_bytes: i32,
        required_subgroup: i32,
    ) -> Result<VkPipe<'_>, String> {
        let raw = unsafe {
            ffi::vkh_pipe_create(
                self.raw,
                spv.as_ptr() as *const c_void,
                spv.len(),
                n_bufs,
                push_bytes,
                required_subgroup,
            )
        };
        if raw.is_null() {
            return Err(last_error());
        }
        Ok(VkPipe { ctx: self, raw })
    }

    pub fn cmd(&self) -> Result<VkCmd<'_>, String> {
        let raw = unsafe { ffi::vkh_cmd_create(self.raw) };
        if raw.is_null() {
            return Err(last_error());
        }
        Ok(VkCmd { ctx: self, raw })
    }

    pub fn wait_idle(&self) -> Result<(), String> {
        let rc = unsafe { ffi::vkh_wait_idle(self.raw) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }
}

impl Drop for VkCtx {
    fn drop(&mut self) {
        unsafe { ffi::vkh_destroy(self.raw) };
    }
}

pub struct VkBuf<'a> {
    ctx: &'a VkCtx,
    raw: *mut ffi::vkh_buf,
    bytes: u64,
    host_visible: bool,
}

impl<'a> VkBuf<'a> {
    pub fn raw(&self) -> *mut ffi::vkh_buf {
        self.raw
    }

    pub fn nbytes(&self) -> u64 {
        self.bytes
    }

    pub fn write_slice<T: Copy>(&self, off: u64, src: &[T]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(src) as u64;
        let rc = unsafe {
            ffi::vkh_buf_write(self.ctx.raw, self.raw, off, src.as_ptr() as *const c_void, bytes)
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn read_vec<T: Copy + Default>(&self, off: u64, count: usize) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); count];
        let bytes = std::mem::size_of_val(out.as_slice()) as u64;
        let rc = unsafe {
            ffi::vkh_buf_read(self.ctx.raw, self.raw, off, out.as_mut_ptr() as *mut c_void, bytes)
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(out)
    }

    pub fn fill(&self, value: u32) -> Result<(), String> {
        let rc = unsafe { ffi::vkh_buf_fill(self.ctx.raw, self.raw, 0, self.bytes, value) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }
}

impl Drop for VkBuf<'_> {
    fn drop(&mut self) {
        unsafe { ffi::vkh_buf_destroy(self.ctx.raw, self.raw) };
        if self.host_visible {
            self.ctx.host_bytes.fetch_sub(self.bytes, Ordering::Relaxed);
        } else {
            self.ctx.device_bytes.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }
}

pub struct VkPipe<'a> {
    ctx: &'a VkCtx,
    raw: *mut ffi::vkh_pipe,
}

impl<'a> VkPipe<'a> {
    pub fn raw(&self) -> *mut ffi::vkh_pipe {
        self.raw
    }
}

impl Drop for VkPipe<'_> {
    fn drop(&mut self) {
        unsafe { ffi::vkh_pipe_destroy(self.ctx.raw, self.raw) };
    }
}

pub struct VkCmd<'a> {
    ctx: &'a VkCtx,
    raw: *mut ffi::vkh_cmd,
}

impl<'a> VkCmd<'a> {
    pub fn raw(&self) -> *mut ffi::vkh_cmd {
        self.raw
    }

    pub fn begin(&self, simultaneous: bool) -> Result<(), String> {
        let rc = unsafe { ffi::vkh_cmd_begin(self.raw, simultaneous as i32) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn dispatch<P: Copy>(
        &self,
        pipe: &VkPipe<'_>,
        bufs: &[&VkBuf<'_>],
        offsets: Option<&[u64]>,
        push: Option<&P>,
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<(), String> {
        let mut raw_bufs = [ptr::null_mut(); ffi::VKH_MAX_BUFS];
        for (i, b) in bufs.iter().enumerate() {
            raw_bufs[i] = b.raw();
        }
        let off_ptr = offsets.map_or(ptr::null(), |o| o.as_ptr());
        let push_ptr = push.map_or(ptr::null(), |p| p as *const P as *const c_void);
        let rc = unsafe {
            ffi::vkh_cmd_dispatch(self.raw, pipe.raw(), raw_bufs.as_ptr(), off_ptr, push_ptr, gx, gy, gz)
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn barrier(&self) -> Result<(), String> {
        let rc = unsafe { ffi::vkh_cmd_barrier(self.raw) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn copy_to_host(
        &self,
        src: &VkBuf<'_>,
        src_off: u64,
        dst: &VkBuf<'_>,
        dst_off: u64,
        bytes: u64,
    ) -> Result<(), String> {
        let rc = unsafe {
            ffi::vkh_cmd_copy_to_host(self.raw, src.raw(), src_off, dst.raw(), dst_off, bytes)
        };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn end(&self) -> Result<(), String> {
        let rc = unsafe { ffi::vkh_cmd_end(self.raw) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn submit(&self, wait: bool) -> Result<(), String> {
        let rc = unsafe { ffi::vkh_cmd_submit(self.ctx.raw, self.raw, wait as i32) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(())
    }

    pub fn gpu_us(&self) -> f64 {
        unsafe { ffi::vkh_cmd_gpu_us(self.ctx.raw, self.raw) }
    }
}

impl Drop for VkCmd<'_> {
    fn drop(&mut self) {
        unsafe { ffi::vkh_cmd_destroy(self.ctx.raw, self.raw) };
    }
}
