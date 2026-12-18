"""Host-side wrappers: weights on the GPU, buffer layouts, and dispatch recording.

Y[M,N] = X[M,K] @ W[N,K]^T in four weight formats: f32, f16, q8, t2.
Wrappers keep the numpy view of the weights the GPU sees (`deq`), so tests
compare against exactly the same numbers.
"""
from __future__ import annotations

import numpy as np

from . import pack as pk
from .host import Ctx, push

F32, F16, Q8, T2 = "f32", "f16", "q8", "t2"
FORMATS = (F32, F16, Q8, T2)
K_ALIGN = {F32: 32, F16: 32, Q8: 32, T2: 128}
QUANT_FORMATS = (Q8, T2)
GEMM_TILES = [(16, 64, 4), (32, 32, 4), (32, 64, 4), (64, 64, 4), (64, 64, 8), (128, 64, 8), (64, 128, 8)]
MOE_TILES = [(16, 64, 4), (32, 64, 4), (64, 64, 4), (64, 64, 8)]
POOL_ALIGN = 256


def kpad(fmt: str, k: int) -> int:
    return pk.pad_to(k, K_ALIGN[fmt])


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def tile_name(t) -> str:
    return f"b{t[0]}x{t[1]}_t{t[2]}"


class Weights:
    """A stack of E matrices [E,N,K] in one format, optionally repeated `pool` times.

    Pool copies are placed at aligned offsets so a benchmark can cycle through
    them and defeat the 32 MB Infinity Cache.
    """

    def __init__(self, ctx: Ctx, fmt: str, w: np.ndarray, pool: int = 1):
        if w.ndim == 2:
            w = w[None]
        self.fmt, self.e, self.n, self.k = fmt, w.shape[0], w.shape[1], w.shape[2]
        self.kp = kpad(fmt, self.k)
        self.pool = pool
        scales = None
        if fmt == F32:
            data = pk.pad_cols(w.astype(np.float32), self.kp)
            self.deq = data[:, :, : self.k].copy()
        elif fmt == F16:
            data = pk.pad_cols(w.astype(np.float16), self.kp)
            self.deq = data[:, :, : self.k].astype(np.float32)
        else:
            datas, scs, deqs = [], [], []
            for e in range(self.e):
                if fmt == Q8:
                    q, sc = pk.quant_q8(w[e])
                    datas.append(pk.q8_words(q))
                    deqs.append(pk.dequant_q8(q, sc)[:, : self.k])
                    self.q = getattr(self, "q", []) + [q]
                else:
                    codes, sc = pk.quant_t2(w[e])
                    datas.append(pk.pack_t2(codes))
                    deqs.append(pk.dequant_t2(codes, sc)[:, : self.k])
                    self.codes = getattr(self, "codes", []) + [codes]
                scs.append(sc)
            data = np.stack(datas)
            scales = np.stack(scs)
            self.deq = np.stack(deqs)
            self.scale_f16 = scales
        flat = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
        self.w_stride = pk.pad_to(flat.nbytes, POOL_ALIGN)
        buf = np.zeros(self.w_stride * pool, dtype=np.uint8)
        for p in range(pool):
            buf[p * self.w_stride: p * self.w_stride + flat.nbytes] = flat
        self.w = ctx.upload(buf)
        self.w_bytes = flat.nbytes
        self.s = None
        self.s_stride = 0
        self.s_bytes = 0
        if scales is not None:
            sflat = np.ascontiguousarray(scales).reshape(-1).view(np.uint8)
            self.s_stride = pk.pad_to(sflat.nbytes, POOL_ALIGN)
            sbuf = np.zeros(self.s_stride * pool, dtype=np.uint8)
            for p in range(pool):
                sbuf[p * self.s_stride: p * self.s_stride + sflat.nbytes] = sflat
            self.s = ctx.upload(sbuf)
            self.s_bytes = sflat.nbytes
        else:
            self.s = ctx.zeros(256)
        # Rows of one expert in W units, for the per-expert stride push constants.
        self.row_bytes = self.w_bytes // (self.e * self.n)

    @property
    def nbytes_one(self) -> int:
        return self.w_bytes + self.s_bytes


class Dense:
    """One dense layer Y = X W^T, fp32 in and out. M tokens, fixed variant."""

    def __init__(self, ctx: Ctx, fmt: str, w: np.ndarray, m: int, variant: str = "auto",
                 subgroup: int = 0, pool: int = 1, res: bool = False, weights: Weights | None = None,
                 x_buf=None, y_buf=None, res_buf=None, xq_bufs=None):
        self.ctx, self.fmt, self.m = ctx, fmt, m
        self.W = weights or Weights(ctx, fmt, w, pool)
        self.n, self.k, self.kp = self.W.n, self.W.k, self.W.kp
        self.ldy = pk.pad_to(self.n, 4)
        self.res = res
        self.subgroup = subgroup
        self.pool = self.W.pool
        self.dummy = ctx.zeros(256)
        self.x = x_buf or ctx.zeros(max(m, 1) * self.kp * 4)
        self.y = y_buf or ctx.zeros(max(m, 1) * self.ldy * 4)
        self.r = res_buf or self.dummy
        self.nbx = ceil_div(self.kp, 128)
        if fmt in QUANT_FORMATS:
            if xq_bufs is not None:
                self.xq, self.xs, self.xsum = xq_bufs
            else:
                self.xq = ctx.zeros(max(m, 1) * self.kp)
                self.xs = ctx.zeros(max(m, 1) * 4)
                self.xsum = ctx.zeros(max(m, 1) * self.nbx * 4)
        self._run_cmd = None
        self.set_variant(variant)

    # -- variant selection ------------------------------------------------
    def set_variant(self, variant: str) -> None:
        m, fmt = self.m, self.fmt
        if variant == "auto":
            if m <= 16:
                mt = next(c for c in (1, 2, 4, 8, 16) if c >= m)
                variant = self.default_gemv(mt)
            else:
                variant = f"gemm_{fmt}_{tile_name((64, 64, 4))}"
        self.variant = variant
        self.pipe = self.ctx.pipe(variant, self.subgroup)
        self.kind = "gemv" if "gemv" in variant else "gemm"
        if self.res and self.kind != "gemv":
            raise ValueError("residual epilogue exists for gemv variants only")
        self.qpipe = None
        if self.fmt in QUANT_FORMATS:
            self.qpipe = self.ctx.pipe("quant_rows", 0)

    def default_gemv(self, mt: int) -> str:
        fmt, res = self.fmt, "_res" if self.res else ""
        if fmt in (F32, F16):
            return f"gemv_{fmt}_m{mt}_r{2 if mt <= 4 else 1}{res}"
        lpr = 8 if fmt == Q8 else 2
        return f"gemvq_{fmt}_m{mt}_l{lpr}{res}"

    def variants(self) -> list[str]:
        """Candidate variants for autotuning at this M."""
        from .host import MANIFEST
        fmt, m = self.fmt, self.m
        out = []
        for name in MANIFEST:
            gemv = name.startswith((f"gemv_{fmt}_m", f"gemvq_{fmt}_m"))
            if self.res:
                if gemv and name.endswith("_res"):
                    out.append(name)
                continue
            if name.endswith("_res"):
                continue
            if gemv:
                mt = int(name.split("_m")[1].split("_")[0])
                if mt <= max(1, 2 * m) and ceil_div(m, mt) <= 4:
                    out.append(name)
            elif name.startswith(f"gemm_{fmt}_b") and m >= 8:
                out.append(name)
        return out

    # -- recording --------------------------------------------------------
    def _w_offsets(self, copy: int):
        return copy * self.W.w_stride, copy * self.W.s_stride

    def record(self, cmd, copy: int = 0, barrier: bool = True, quant: bool = True) -> None:
        ctx, m = self.ctx, self.m
        wo, so = self._w_offsets(copy % self.pool)
        fmt = self.fmt
        if fmt in QUANT_FORMATS and quant:
            cmd.dispatch(self.qpipe, [self.x, self.dummy, self.xq, self.xs, self.xsum],
                         push("IIII", self.kp, self.k, self.kp, 0), (m,))
            cmd.barrier()
        n, kp = self.n, self.kp
        if self.kind == "gemv":
            name = self.variant
            mt = int(name.split("_m")[1].split("_")[0])
            if fmt in (F32, F16):
                nr = int(name.split("_r")[1].split("_")[0])
                grid = (ceil_div(n, nr), ceil_div(m, mt))
                cmd.dispatch(self.pipe, [self.W.w, self.x, self.y, self.r],
                             push("IIII", n, m, kp // 4, self.ldy), grid, offsets=[wo, 0, 0, 0])
            else:
                lpr = int(name.split("_l")[1].split("_")[0])
                rows = 64 // lpr
                nb = kp // (32 if fmt == Q8 else 128)
                grid = (ceil_div(n, rows), ceil_div(m, mt))
                cmd.dispatch(self.pipe, [self.W.w, self.W.s, self.xq, self.xs, self.xsum, self.y, self.r],
                             push("IIII", n, m, nb, self.ldy), grid, offsets=[wo, so, 0, 0, 0, 0, 0])
        else:
            bm, bn = [int(v) for v in self.variant.split("_b")[1].split("_")[0].split("x")]
            grid = (ceil_div(n, bn), ceil_div(m, bm))
            if fmt in (F32, F16):
                cmd.dispatch(self.pipe,
                             [self.W.w, self.x, self.y, self.dummy, self.dummy, self.dummy],
                             push("IIIIIIII", n, m, kp // 16, kp // 4, kp // 4, self.ldy, 0, 0), grid,
                             offsets=[wo, 0, 0, 0, 0, 0])
            elif fmt == Q8:
                cmd.dispatch(self.pipe,
                             [self.W.w, self.W.s, self.xq, self.xs, self.y, self.dummy, self.dummy, self.dummy],
                             push("IIIIIIII", n, m, kp // 32, self.ldy, 0, 0, 0, 0), grid,
                             offsets=[wo, so, 0, 0, 0, 0, 0, 0])
            else:
                cmd.dispatch(self.pipe,
                             [self.W.w, self.W.s, self.xq, self.xs, self.y, self.dummy, self.dummy,
                              self.dummy, self.xsum],
                             push("IIIIIIII", n, m, kp // 128, self.ldy, 0, 0, 0, 0), grid,
                             offsets=[wo, so, 0, 0, 0, 0, 0, 0, 0])
        if barrier:
            cmd.barrier()

    # -- one-shot run -------------------------------------------------------
    def set_x(self, x: np.ndarray) -> None:
        xp = pk.pad_cols(x.astype(np.float32), self.kp)
        self.x.write(xp)

    def run(self, x: np.ndarray) -> np.ndarray:
        self.set_x(x)
        if self._run_cmd is None:
            self._run_cmd = self.ctx.cmd()
        cmd = self._run_cmd.begin()
        self.record(cmd)
        cmd.end().submit()
        out = self.y.read(np.float32, self.m * self.ldy).reshape(self.m, self.ldy)
        return out[:, : self.n]

    # -- accounting -----------------------------------------------------------
    @property
    def flops(self) -> float:
        return 2.0 * self.m * self.n * self.k

    def bytes_min(self) -> float:
        """Weights once, activations in, outputs out."""
        return self.W.nbytes_one + self.m * self.kp * 4 + self.m * self.n * 4

    def reference(self, x: np.ndarray):
        """(exact answer for the weights the GPU holds, kernel-accurate answer or None)."""
        fmt = self.fmt
        exact = pk.ref_gemm(x, self.W.deq[0])
        xp = pk.pad_cols(x.astype(np.float32), self.kp)
        if fmt == Q8:
            return exact, pk.ref_q8(xp, self.W.q[0], self.W.scale_f16[0])
        if fmt == T2:
            return exact, pk.ref_t2(xp, self.W.codes[0], self.W.scale_f16[0])
        return exact, exact


def check_tolerance(fmt: str) -> tuple[float, float]:
    """(rtol vs the kernel-accurate reference, rms-relative error vs the exact answer)."""
    return {F32: (2e-4, 2e-4), F16: (2e-4, 2e-4), Q8: (5e-4, 0.03), T2: (5e-4, 0.03)}[fmt]


def rms_rel_err(a: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a.astype(np.float64) - ref) ** 2)) / (np.sqrt(np.mean(ref.astype(np.float64) ** 2)) + 1e-30))
