"""Linear layers for training: forward and backward GEMMs on device weights, fp32.

With X[M,K], W[N,K], and dY[M,N]:

    Y  = X @ W.T    gemm_f32_*     (gemm_fp.comp)
    dX = dY @ W     gemm_bw_dx_*   (gemm_bw.comp)
    dW = dY.T @ X   gemm_bw_dw_*   (gemm_bw.comp)

Operands come from the host and results go back to it. A weight stays on the
device until the caller sets it again. Activation buffers grow on demand and
are reused across calls.
"""
from __future__ import annotations

import time

import numpy as np

from . import pack as pk
from .host import Buf, Ctx, push
from .kernels import ceil_div, tile_name

DEFAULT_TILES = {"fwd": (64, 64, 8), "dx": (64, 64, 8), "dw": (64, 64, 8)}
TIMER_KEYS = ("upload_s", "readback_s", "fwd_s", "dx_s", "dw_s", "prep_s")
# gemm_fp.comp reads K in steps of BK = 16 without a bounds check.
K_ALIGN = 16


class DeviceWeight:
    """A float32 [n, k] weight on the device, stored with row pitch kp."""

    def __init__(self, ctx: Ctx, n: int, k: int):
        self.ctx, self.n, self.k = ctx, int(n), int(k)
        self.kp = pk.pad_to(self.k, K_ALIGN)
        self.buf: Buf = ctx.buffer(self.n * self.kp * 4)
        self.buf.fill(0)

    def set(self, w: np.ndarray) -> None:
        if w.shape != (self.n, self.k):
            raise ValueError(f"weight is {w.shape}, expected {(self.n, self.k)}")
        w = np.asarray(w, dtype=np.float32)
        if self.kp != self.k:
            w = pk.pad_cols(w, self.kp)
        self.buf.write(w)


class _Slot:
    """A device buffer and its host-visible mirror. Grows, never shrinks."""

    def __init__(self, ctx: Ctx, mirror: bool):
        self.ctx, self.mirror = ctx, mirror
        self.dev = self.host = None
        self.nbytes = 0

    def need(self, nbytes: int) -> None:
        if nbytes <= self.nbytes:
            return
        self.close()
        self.nbytes = int(nbytes)
        self.dev = self.ctx.buffer(self.nbytes)
        if self.mirror:
            self.host = self.ctx.buffer(self.nbytes, host=True)

    def close(self) -> None:
        # ctx.close() frees what it owns, so drop closed buffers from its list.
        for b in (self.dev, self.host):
            if b is not None:
                b.close()
                self.ctx._owned.remove(b)
        self.dev = self.host = None
        self.nbytes = 0


class TrainGemm:
    """Forward and backward GEMMs of ``y = x @ w.T`` for host float32 arrays.

    ``tiles`` maps "fwd", "dx", and "dw" to (BM, BN, TM); missing kinds use
    ``DEFAULT_TILES``. ``split_submits`` runs dX and dW in separate submits,
    so ``dx_s`` and ``dw_s`` time one kernel each. Otherwise one submit runs
    both, ``dx_s`` holds its time, and ``dw_s`` stays zero.
    """

    def __init__(self, ctx: Ctx, tiles=None, split_submits: bool = False):
        self.ctx = ctx
        self.tiles = dict(DEFAULT_TILES)
        if tiles:
            unknown = set(tiles) - set(DEFAULT_TILES)
            if unknown:
                raise ValueError(f"unknown tile kinds {sorted(unknown)}")
            self.tiles.update({kind: tuple(t) for kind, t in tiles.items()})
        self.split_submits = bool(split_submits)
        self.pipes = {
            "fwd": ctx.pipe(f"gemm_f32_{tile_name(self.tiles['fwd'])}"),
            "dx": ctx.pipe(f"gemm_bw_dx_{tile_name(self.tiles['dx'])}"),
            "dw": ctx.pipe(f"gemm_bw_dw_{tile_name(self.tiles['dw'])}"),
        }
        self._x = _Slot(ctx, False)
        self._dy = _Slot(ctx, False)
        self._y = _Slot(ctx, True)
        self._dx = _Slot(ctx, True)
        self._dw = _Slot(ctx, True)
        self._dummy = ctx.buffer(256)
        self._cmds = [ctx.cmd(), ctx.cmd()]
        self.timers = dict.fromkeys(TIMER_KEYS, 0.0)

    def reset_timers(self) -> None:
        for key in TIMER_KEYS:
            self.timers[key] = 0.0

    def weight(self, n: int, k: int) -> DeviceWeight:
        return DeviceWeight(self.ctx, n, k)

    # -- host operands ------------------------------------------------------
    def _check(self, w: DeviceWeight, a: np.ndarray, cols: int, what: str) -> np.ndarray:
        a = np.asarray(a)
        if a.dtype != np.float32 or a.ndim != 2 or a.shape[1] != cols:
            raise ValueError(f"{what} must be float32 [m, {cols}], got {a.dtype} {a.shape}")
        return a

    def _upload_x(self, w: DeviceWeight, x: np.ndarray) -> None:
        t0 = time.perf_counter()
        xp = pk.pad_cols(x, w.kp) if w.kp != w.k else np.ascontiguousarray(x)
        t1 = time.perf_counter()
        self._x.need(xp.nbytes)
        self._x.dev.write(xp)
        t2 = time.perf_counter()
        self.timers["prep_s"] += t1 - t0
        self.timers["upload_s"] += t2 - t1

    def _readback(self, slot: _Slot, shape) -> np.ndarray:
        t0 = time.perf_counter()
        out = np.empty(shape, dtype=np.float32)
        if out.size:
            out.reshape(-1)[:] = slot.host.read(np.float32, out.size)
        self.timers["readback_s"] += time.perf_counter() - t0
        return out

    # -- recording ----------------------------------------------------------
    def _record_bw(self, cmd, kind: str, w: DeviceWeight, m: int, ldd4: int) -> None:
        bm, bn, _ = self.tiles[kind]
        if kind == "dx":
            rows, red, bsrc, ldb4, out = m, w.n, w.buf, w.kp // 4, self._dx
        else:
            rows, red, bsrc, ldb4, out = w.n, m, self._x.dev, w.kp // 4, self._dw
        cols = w.k
        pc = push("IIIIIIII", rows, cols, red, ceil_div(red, 16), ldd4, ldb4, cols, 0)
        cmd.dispatch(self.pipes[kind], [self._dy.dev, bsrc, out.dev], pc,
                     (ceil_div(cols, bn), ceil_div(rows, bm)))
        cmd.copy_to_host(out.dev, out.host, rows * cols * 4)

    # -- public calls ---------------------------------------------------------
    def forward(self, w: DeviceWeight, x: np.ndarray) -> np.ndarray:
        x = self._check(w, x, w.k, "x")
        m, n = x.shape[0], w.n
        if m == 0:
            return np.zeros((0, n), dtype=np.float32)
        self._upload_x(w, x)
        self._y.need(m * n * 4)
        t0 = time.perf_counter()
        bm, bn, _ = self.tiles["fwd"]
        kp = w.kp
        cmd = self._cmds[0].begin()
        cmd.dispatch(self.pipes["fwd"], [w.buf, self._x.dev, self._y.dev, self._dummy, self._dummy, self._dummy],
                     push("IIIIIIII", n, m, kp // 16, kp // 4, kp // 4, n, 0, 0),
                     (ceil_div(n, bn), ceil_div(m, bm)))
        cmd.copy_to_host(self._y.dev, self._y.host, m * n * 4)
        cmd.end().submit()
        self.timers["fwd_s"] += time.perf_counter() - t0
        return self._readback(self._y, (m, n))

    def backward(self, w: DeviceWeight, x: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = self._check(w, x, w.k, "x")
        dy = self._check(w, dy, w.n, "dy")
        m, n, k = x.shape[0], w.n, w.k
        if dy.shape[0] != m:
            raise ValueError(f"x has {m} rows, dy has {dy.shape[0]}")
        if m == 0:
            return np.zeros((0, k), dtype=np.float32), np.zeros((n, k), dtype=np.float32)
        self._upload_x(w, x)
        t0 = time.perf_counter()
        ldd = pk.pad_to(n, 4)
        dyp = pk.pad_cols(dy, ldd) if ldd != n else np.ascontiguousarray(dy)
        t1 = time.perf_counter()
        self._dy.need(dyp.nbytes)
        self._dy.dev.write(dyp)
        t2 = time.perf_counter()
        self.timers["prep_s"] += t1 - t0
        self.timers["upload_s"] += t2 - t1
        self._dx.need(m * k * 4)
        self._dw.need(n * k * 4)
        if self.split_submits:
            for kind, cmd in zip(("dx", "dw"), self._cmds):
                t0 = time.perf_counter()
                cmd.begin()
                self._record_bw(cmd, kind, w, m, ldd // 4)
                cmd.end().submit()
                self.timers[f"{kind}_s"] += time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            cmd = self._cmds[0].begin()
            self._record_bw(cmd, "dx", w, m, ldd // 4)
            self._record_bw(cmd, "dw", w, m, ldd // 4)
            cmd.end().submit()
            self.timers["dx_s"] += time.perf_counter() - t0
        return self._readback(self._dx, (m, k)), self._readback(self._dw, (n, k))

    def close(self) -> None:
        for s in (self._x, self._dy, self._y, self._dx, self._dw):
            s.close()
