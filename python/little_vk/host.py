"""Thin ctypes layer over liblittle_vk (.dll on Windows, .so elsewhere).

Hot loops (launch-cost probes) run inside the library so Python call overhead stays
out of the numbers. Everything else records and submits from Python.
"""
from __future__ import annotations

import ctypes as C
import os
import struct
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build_dir() -> Path:
    return Path(os.environ.get("LITTLE_VK_BUILD", ROOT / "build"))


def lib_name() -> str:
    return "liblittle_vk.dll" if sys.platform == "win32" else "liblittle_vk.so"


class VkError(RuntimeError):
    pass


# attn_decode keeps scores in shared float sc[512].
ATTN_MAX_KV = 512

# Shaders whose shared arrays assume 32 or more lanes per subgroup. The
# argmax reduction holds one slot per subgroup of its 1024 invocations (32 slots).
MIN_SUBGROUP = {
    "attn_decode": 32,
    "argmax": 32,
    "rmsnorm_q": 32,
    "quant_rows": 32,
    "quant_rows_t2": 32,
    "gemv_q": 32,
}


def check_kv_len(length: int) -> int:
    """attn_decode reads sc[l] for l < L, so L outside 1..ATTN_MAX_KV reads or writes out of bounds."""
    if not 1 <= int(length) <= ATTN_MAX_KV:
        raise ValueError(f"attn_decode KV length {length} outside 1..{ATTN_MAX_KV}")
    return int(length)


def _check_push(pipe: "Pipe", push: bytes | None) -> None:
    if pipe.name == "attn_decode" and push:
        check_kv_len(struct.unpack_from("<I", push, 0)[0])


class _Info(C.Structure):
    _fields_ = [
        ("name", C.c_char * 256),
        ("api_version", C.c_uint32), ("driver_version", C.c_uint32),
        ("vendor_id", C.c_uint32), ("device_id", C.c_uint32),
        ("subgroup_size", C.c_uint32), ("min_subgroup_size", C.c_uint32),
        ("max_subgroup_size", C.c_uint32), ("max_shared_mem", C.c_uint32),
        ("max_wg_invocations", C.c_uint32), ("min_storage_offset_align", C.c_uint32),
        ("timestamp_valid_bits", C.c_uint32), ("queue_family", C.c_uint32),
        ("queue_family_count", C.c_uint32), ("has_int_dot", C.c_uint32),
        ("dot4_accelerated", C.c_uint32), ("has_fp16", C.c_uint32),
        ("has_int8", C.c_uint32), ("has_coopmat", C.c_uint32),
        ("coopmat_count", C.c_uint32), ("shader_engines", C.c_uint32),
        ("shader_arrays_per_engine", C.c_uint32), ("cu_per_array", C.c_uint32),
        ("simd_per_cu", C.c_uint32), ("wave_per_simd", C.c_uint32),
        ("active_cu", C.c_uint32), ("heap_device_local", C.c_uint64),
        ("heap_host", C.c_uint64), ("max_alloc", C.c_uint64),
        ("timestamp_period_ns", C.c_double),
    ]


_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    path = build_dir() / lib_name()
    if not path.exists():
        raise VkError(f"{path} missing: run cmake --build vulkan/build")
    lib = C.CDLL(str(path))
    vp, u64, u32, i32, dbl = C.c_void_p, C.c_uint64, C.c_uint32, C.c_int, C.c_double
    pdbl = C.POINTER(C.c_double)

    def sig(name, res, *args):
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = list(args)

    sig("vkh_last_error", C.c_char_p)
    sig("vkh_create", vp, i32, i32, i32)
    sig("vkh_destroy", None, vp)
    sig("vkh_get_info", i32, vp, C.POINTER(_Info))
    sig("vkh_get_coopmat", i32, vp, C.POINTER(u32), i32)
    sig("vkh_buf_create", vp, vp, u64, i32)
    sig("vkh_buf_destroy", None, vp, vp)
    sig("vkh_buf_size", u64, vp)
    sig("vkh_buf_map", vp, vp)
    sig("vkh_buf_write", i32, vp, vp, u64, vp, u64)
    sig("vkh_buf_read", i32, vp, vp, u64, vp, u64)
    sig("vkh_buf_fill", i32, vp, vp, u64, u64, u32)
    sig("vkh_pipe_create", vp, vp, vp, C.c_size_t, i32, i32, i32)
    sig("vkh_pipe_destroy", None, vp, vp)
    sig("vkh_cmd_create", vp, vp)
    sig("vkh_cmd_destroy", None, vp, vp)
    sig("vkh_cmd_begin", i32, vp, i32)
    sig("vkh_cmd_dispatch", i32, vp, vp, vp, vp, vp, u32, u32, u32)
    sig("vkh_cmd_dispatch_n", i32, vp, vp, vp, vp, vp, u32, u32, u32, i32, i32)
    sig("vkh_cmd_barrier", i32, vp)
    sig("vkh_cmd_copy_to_host", i32, vp, vp, u64, vp, u64, u64)
    sig("vkh_cmd_copy_buf", i32, vp, vp, u64, vp, u64, u64)
    sig("vkh_cmd_fill_buf", i32, vp, vp, u64, u64, u32)
    sig("vkh_cmd_transfer_barrier", i32, vp, i32)
    sig("vkh_cmd_end", i32, vp)
    sig("vkh_cmd_dispatch_count", i32, vp)
    sig("vkh_cmd_submit", i32, vp, vp, i32)
    sig("vkh_wait_idle", i32, vp)
    sig("vkh_cmd_gpu_us", dbl, vp, vp)
    sig("vkh_bench_submit", i32, vp, vp, i32, i32, vp, u64, pdbl, pdbl, pdbl)
    sig("vkh_bench_submit_list", i32, vp, C.POINTER(vp), i32, i32, i32, pdbl, pdbl)
    sig("vkh_now_s", dbl)
    sig("vkh_process_cpu_s", dbl)
    _lib = lib
    return lib


def _err(lib, what: str) -> VkError:
    msg = lib.vkh_last_error()
    return VkError(f"{what}: {msg.decode() if msg else 'unknown'}")


def _manifest() -> dict[str, dict]:
    out = {}
    for line in (ROOT / "shaders" / "variants.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = line.split("|")
        out[f[0]] = {
            "src": f[1], "n_bufs": int(f[2]), "push": int(f[3]),
            "defs": f[4].split() if len(f) > 4 else [],
        }
    return out


MANIFEST = _manifest()


class Buf:
    def __init__(self, ctx: "Ctx", nbytes: int, host: bool = False):
        self.ctx = ctx
        self.nbytes = int(nbytes)
        self.host = host
        lib = ctx.lib
        self.ptr = lib.vkh_buf_create(ctx.ptr, self.nbytes, 1 if host else 0)
        if not self.ptr:
            raise _err(lib, f"buffer({nbytes})")

    def write(self, arr: np.ndarray, offset: int = 0) -> "Buf":
        a = np.ascontiguousarray(arr)
        lib = self.ctx.lib
        if lib.vkh_buf_write(self.ctx.ptr, self.ptr, offset, a.ctypes.data, a.nbytes):
            raise _err(lib, "buf_write")
        return self

    def read(self, dtype, count: int, offset: int = 0) -> np.ndarray:
        dt = np.dtype(dtype)
        out = np.empty(count, dtype=dt)
        lib = self.ctx.lib
        if lib.vkh_buf_read(self.ctx.ptr, self.ptr, offset, out.ctypes.data, out.nbytes):
            raise _err(lib, "buf_read")
        return out

    def fill(self, value: int = 0) -> None:
        lib = self.ctx.lib
        if lib.vkh_buf_fill(self.ctx.ptr, self.ptr, 0, self.nbytes & ~3, value):
            raise _err(lib, "buf_fill")

    def close(self) -> None:
        if self.ptr:
            self.ctx.lib.vkh_buf_destroy(self.ctx.ptr, self.ptr)
            self.ptr = None


class Pipe:
    def __init__(self, ctx: "Ctx", name: str, subgroup: int = 0):
        meta = MANIFEST[name]
        spv = (build_dir() / "shaders" / f"{name}.spv").read_bytes()
        self.ctx, self.name, self.subgroup = ctx, name, subgroup
        self.n_bufs, self.push_bytes = meta["n_bufs"], meta["push"]
        buf = C.create_string_buffer(spv, len(spv))
        lib = ctx.lib
        self.ptr = lib.vkh_pipe_create(ctx.ptr, buf, len(spv), self.n_bufs, self.push_bytes, subgroup)
        if not self.ptr:
            raise _err(lib, f"pipeline {name}")

    def close(self) -> None:
        if self.ptr:
            self.ctx.lib.vkh_pipe_destroy(self.ctx.ptr, self.ptr)
            self.ptr = None


def _bufs_arg(pipe: Pipe, bufs, offsets):
    if len(bufs) != pipe.n_bufs:
        raise VkError(f"{pipe.name}: expects {pipe.n_bufs} buffers, got {len(bufs)}")
    arr = (C.c_void_p * len(bufs))(*[b.ptr for b in bufs])
    off = None
    if offsets is not None:
        off = (C.c_uint64 * len(bufs))(*offsets)
    return arr, off


class Cmd:
    def __init__(self, ctx: "Ctx"):
        self.ctx = ctx
        self.ptr = ctx.lib.vkh_cmd_create(ctx.ptr)
        if not self.ptr:
            raise _err(ctx.lib, "cmd_create")

    def begin(self, simultaneous: bool = False) -> "Cmd":
        if self.ctx.lib.vkh_cmd_begin(self.ptr, 1 if simultaneous else 0):
            raise _err(self.ctx.lib, "cmd_begin")
        return self

    def dispatch(self, pipe: Pipe, bufs, push: bytes | None, grid, offsets=None) -> "Cmd":
        arr, off = _bufs_arg(pipe, bufs, offsets)
        if len(push or b"") != pipe.push_bytes:
            raise VkError(f"{pipe.name}: push is {len(push or b'')} bytes, expected {pipe.push_bytes}")
        _check_push(pipe, push)
        pb = C.create_string_buffer(push, len(push)) if push else None
        gx, gy, gz = (list(grid) + [1, 1])[:3]
        if self.ctx.lib.vkh_cmd_dispatch(self.ptr, pipe.ptr, arr, off, pb, gx, gy, gz):
            raise _err(self.ctx.lib, f"dispatch {pipe.name}")
        return self

    def dispatch_n(self, pipe: Pipe, bufs, push: bytes | None, grid, count: int,
                   barrier: bool = True, offsets=None) -> "Cmd":
        arr, off = _bufs_arg(pipe, bufs, offsets)
        if len(push or b"") != pipe.push_bytes:
            raise VkError(f"{pipe.name}: push is {len(push or b'')} bytes, expected {pipe.push_bytes}")
        _check_push(pipe, push)
        pb = C.create_string_buffer(push, len(push)) if push else None
        gx, gy, gz = (list(grid) + [1, 1])[:3]
        if self.ctx.lib.vkh_cmd_dispatch_n(self.ptr, pipe.ptr, arr, off, pb, gx, gy, gz,
                                           count, 1 if barrier else 0):
            raise _err(self.ctx.lib, f"dispatch_n {pipe.name}")
        return self

    def barrier(self) -> "Cmd":
        self.ctx.lib.vkh_cmd_barrier(self.ptr)
        return self

    def copy_to_host(self, src: Buf, dst: Buf, nbytes: int, src_off: int = 0, dst_off: int = 0) -> "Cmd":
        if self.ctx.lib.vkh_cmd_copy_to_host(self.ptr, src.ptr, src_off, dst.ptr, dst_off, nbytes):
            raise _err(self.ctx.lib, "copy_to_host")
        return self

    def copy_buf(self, src: Buf, dst: Buf, nbytes: int, src_off: int = 0, dst_off: int = 0) -> "Cmd":
        if self.ctx.lib.vkh_cmd_copy_buf(self.ptr, src.ptr, src_off, dst.ptr, dst_off, nbytes):
            raise _err(self.ctx.lib, "copy_buf")
        return self

    def fill_buf(self, dst: Buf, value: int = 0, nbytes: int | None = None, offset: int = 0) -> "Cmd":
        size = (dst.nbytes - offset) & ~3 if nbytes is None else nbytes
        if self.ctx.lib.vkh_cmd_fill_buf(self.ptr, dst.ptr, offset, size, value):
            raise _err(self.ctx.lib, "fill_buf")
        return self

    def transfer_barrier(self, after: bool = False) -> "Cmd":
        if self.ctx.lib.vkh_cmd_transfer_barrier(self.ptr, 1 if after else 0):
            raise _err(self.ctx.lib, "transfer_barrier")
        return self

    def end(self) -> "Cmd":
        if self.ctx.lib.vkh_cmd_end(self.ptr):
            raise _err(self.ctx.lib, "cmd_end")
        return self

    @property
    def n_dispatch(self) -> int:
        return self.ctx.lib.vkh_cmd_dispatch_count(self.ptr)

    def submit(self, wait: bool = True) -> "Cmd":
        if self.ctx.lib.vkh_cmd_submit(self.ctx.ptr, self.ptr, 1 if wait else 0):
            raise _err(self.ctx.lib, "submit")
        return self

    def gpu_us(self) -> float:
        v = self.ctx.lib.vkh_cmd_gpu_us(self.ctx.ptr, self.ptr)
        if v < 0:
            raise _err(self.ctx.lib, "gpu_us")
        return v

    def close(self) -> None:
        if self.ptr:
            self.ctx.lib.vkh_cmd_destroy(self.ctx.ptr, self.ptr)
            self.ptr = None


class Ctx:
    def __init__(self, device: int = -1, queue_mode: int = 0, layers_off: bool = True):
        self.lib = _load()
        self.ptr = self.lib.vkh_create(device, queue_mode, 1 if layers_off else 0)
        if not self.ptr:
            raise _err(self.lib, "vkh_create")
        self._pipes: dict[tuple[str, int], Pipe] = {}
        self._owned: list = []
        raw = _Info()
        self.lib.vkh_get_info(self.ptr, C.byref(raw))
        self.info = {n: (getattr(raw, n).decode() if n == "name" else getattr(raw, n))
                     for n, _ in _Info._fields_}

    def buffer(self, nbytes: int, host: bool = False) -> Buf:
        b = Buf(self, max(int(nbytes), 16), host)
        self._owned.append(b)
        return b

    def upload(self, arr: np.ndarray) -> Buf:
        a = np.ascontiguousarray(arr)
        b = self.buffer(a.nbytes)
        b.write(a)
        return b

    def zeros(self, nbytes: int) -> Buf:
        b = self.buffer(nbytes)
        b.fill(0)
        return b

    def pipe(self, name: str, subgroup: int = 0) -> Pipe:
        floor = MIN_SUBGROUP.get(name, 0)
        if floor:
            if subgroup and subgroup < floor:
                raise VkError(f"{name} needs subgroup size >= {floor}, got {subgroup}")
            # Never keep the driver default: it may be smaller than the shader assumes.
            if self.info["min_subgroup_size"] and self.info["max_subgroup_size"]:
                subgroup = subgroup or max(floor, self.info["min_subgroup_size"])
            elif self.info["subgroup_size"] < floor:
                raise VkError(
                    f"{name} needs subgroup size >= {floor}, device subgroup_size is {self.info['subgroup_size']}"
                )
        key = (name, subgroup)
        if key not in self._pipes:
            self._pipes[key] = Pipe(self, name, subgroup)
        return self._pipes[key]

    def cmd(self) -> Cmd:
        c = Cmd(self)
        self._owned.append(c)
        return c

    def coopmat(self) -> list[tuple]:
        arr = (C.c_uint32 * (8 * 64))()
        n = self.lib.vkh_get_coopmat(self.ptr, arr, 64)
        return [tuple(arr[i * 8:(i + 1) * 8]) for i in range(n)]

    @contextmanager
    def scope(self):
        """Free every buffer and command buffer created inside the block."""
        n0 = len(self._owned)
        try:
            yield
        finally:
            self.lib.vkh_wait_idle(self.ptr)
            for o in reversed(self._owned[n0:]):
                o.close()
            del self._owned[n0:]

    def wait_idle(self) -> None:
        if self.lib.vkh_wait_idle(self.ptr):
            raise _err(self.lib, "wait_idle")

    def bench_submit(self, cmd: Cmd, iters: int, mode: int, readback: Buf | None = None,
                     readback_bytes: int = 0, per_iter: bool = False):
        """Returns (wall_s, cpu_s, per_iter_us or None). See vkh_bench_submit."""
        wall = C.c_double()
        cpu = C.c_double()
        arr = None
        pi = None
        if per_iter and mode != 0:
            arr = np.zeros(iters, dtype=np.float64)
            pi = arr.ctypes.data_as(C.POINTER(C.c_double))
        rb = readback.ptr if readback is not None else None
        if self.lib.vkh_bench_submit(self.ptr, cmd.ptr, iters, mode, rb, readback_bytes, pi,
                                     C.byref(wall), C.byref(cpu)):
            raise _err(self.lib, "bench_submit")
        return wall.value, cpu.value, arr

    def bench_submit_list(self, cmds: list[Cmd], repeats: int, sync_each: bool):
        wall = C.c_double()
        cpu = C.c_double()
        arr = (C.c_void_p * len(cmds))(*[c.ptr for c in cmds])
        if self.lib.vkh_bench_submit_list(self.ptr, arr, len(cmds), repeats, 1 if sync_each else 0,
                                          C.byref(wall), C.byref(cpu)):
            raise _err(self.lib, "bench_submit_list")
        return wall.value, cpu.value

    def now(self) -> float:
        return self.lib.vkh_now_s()

    def cpu_now(self) -> float:
        """Process CPU seconds from a fine clock, not scheduler ticks.

        Linux reads CLOCK_PROCESS_CPUTIME_ID. Windows converts process cycle time
        at the calibrated TSC rate.
        """
        return self.lib.vkh_process_cpu_s()

    def close(self) -> None:
        if not self.ptr:
            return
        self.lib.vkh_wait_idle(self.ptr)
        for c in reversed(self._owned):
            c.close()
        for p in self._pipes.values():
            p.close()
        self.lib.vkh_destroy(self.ptr)
        self.ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def push(fmt: str, *vals) -> bytes:
    """Pack push-constant values little-endian."""
    return struct.pack("<" + fmt, *vals)
