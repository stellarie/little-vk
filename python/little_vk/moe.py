"""Grouped (segmented) MoE FFN on the GPU: tokens sorted by expert, one grid for all experts.

Per layer, in dispatches:
  fp formats: g1 (gather + gate/up GEMM), g2 (swiglu on load + down GEMM + gate weight), combine.
  q8, t2:     quant, g1, swiglu+quant, g2, combine.
A shared expert adds its own chain through the same kernels with one expert.
`loop` mode issues the same kernels one expert at a time, the way an
unfused engine would, to measure what grouping buys.

A config names the kernel family and tile: "b32x64_t4" is the tiled GEMM
(BM x BN, thread rows TM); "m4_r2" and "m4_l8" are grouped GEMV with MT rows
per tile and NR rows (fp) or LPR lanes per row (q) per workgroup.
"""
from __future__ import annotations

import numpy as np

from . import pack as pk
from .host import Ctx, push
from .kernels import F16, F32, MOE_TILES, Q8, QUANT_FORMATS, T2, Weights, ceil_div, tile_name


def moe_configs(fmt: str, rows_per_expert_max: int) -> list[str]:
    """Candidate kernel configs for a given worst-case rows per expert."""
    out = [tile_name(t) for t in MOE_TILES]
    ps = (1, 2) if fmt in (F32, F16) else ((4, 8) if fmt == Q8 else (2, 4))
    letter = "r" if fmt in (F32, F16) else "l"
    for mt in (1, 2, 4, 8, 16):
        if mt <= max(1, 2 * rows_per_expert_max):
            out += [f"m{mt}_{letter}{p}" for p in ps]
    return out


def cfg_rows(cfg: str) -> int:
    return int(cfg[1:].split("x")[0]) if cfg.startswith("b") else int(cfg[1:].split("_")[0])


class MoeLayer:
    def __init__(self, ctx: Ctx, fmt: str, wg: np.ndarray, wu: np.ndarray, wd: np.ndarray, t: int,
                 topk: int, shared=None, tile="b32x64_t4", subgroup: int = 0, pool: int = 1):
        self.ctx, self.fmt, self.t, self.topk = ctx, fmt, t, topk
        self.cfg = tile_name(tile) if isinstance(tile, tuple) else tile
        self.kind = "gemm" if self.cfg.startswith("b") else "gemv"
        self.bm = cfg_rows(self.cfg)
        self.subgroup = subgroup
        e, f, h = wg.shape
        self.e, self.f, self.h = e, f, h
        if f % 32 or h % 4:
            raise ValueError("expert FFN width must be a multiple of 32")
        self.W1 = Weights(ctx, fmt, np.concatenate([wg, wu], axis=1), pool)  # [E, 2F, H]
        self.W2 = Weights(ctx, fmt, wd, pool)                                 # [E, H, F]
        self.kp1, self.kp2 = self.W1.kp, self.W2.kp
        self.ldgu = pk.pad_to(2 * f, 4)
        self.ldy2 = pk.pad_to(h, 4)
        self.ldo = pk.pad_to(h, 4)
        self.pool = pool
        r = t * topk
        self.r = r
        self.max_tiles = ceil_div(r, self.bm) + e
        c = ctx
        self.dummy = c.zeros(256)
        self.x = c.zeros(t * self.kp1 * 4)
        self.rowmap = c.zeros(max(r, 1) * 4)
        self.rw = c.zeros(max(r, 1) * 4)
        self.pos = c.zeros(max(r, 1) * 4)
        self.tiles = c.zeros(self.max_tiles * 16)
        self.gu = c.zeros(max(r, 1) * self.ldgu * 4)
        self.y2 = c.zeros(max(r, 1) * self.ldy2 * 4)
        self.out = c.zeros(t * self.ldo * 4)
        if fmt in QUANT_FORMATS:
            self.xq1 = c.zeros(t * self.kp1)
            self.xs1 = c.zeros(t * 4)
            self.xsum1 = c.zeros(t * ceil_div(self.kp1, 128) * 4)
            self.xq2 = c.zeros(max(r, 1) * self.kp2)
            self.xs2 = c.zeros(max(r, 1) * 4)
            self.xsum2 = c.zeros(max(r, 1) * ceil_div(self.kp2, 128) * 4)
        self.shared = None
        if shared is not None:
            self._init_shared(shared, pool)
        self.tile_table = np.zeros((0, 4), dtype=np.int32)
        self.counts = np.zeros(e, dtype=np.int32)

    def _init_shared(self, shared, pool):
        c, t = self.ctx, self.t
        sg, su, sd = shared
        s = {}
        s["W1"] = Weights(c, self.fmt, np.concatenate([sg, su], axis=0)[None], pool)
        s["W2"] = Weights(c, self.fmt, sd[None], pool)
        bm = self.bm
        ntiles = ceil_div(t, bm)
        tiles = np.array([(0, i * bm, min(bm, t - i * bm), 0) for i in range(ntiles)], dtype=np.int32)
        s["tiles"] = c.upload(tiles)
        s["ntiles"] = ntiles
        s["rowmap"] = c.upload(np.arange(t, dtype=np.int32))
        s["rw"] = c.upload(np.ones(t, dtype=np.float32))
        s["gu"] = c.zeros(t * self.ldgu * 4)
        s["out"] = c.zeros(t * self.ldy2 * 4)
        if self.fmt in QUANT_FORMATS:
            s["xq2"] = c.zeros(t * self.kp2)
            s["xs2"] = c.zeros(t * 4)
            s["xsum2"] = c.zeros(t * ceil_div(self.kp2, 128) * 4)
        self.shared = s

    # -- routing ---------------------------------------------------------------
    def set_routing(self, idx: np.ndarray, gw: np.ndarray) -> None:
        rowmap, rweight, pos, counts, tiles = pk.route_sort(idx, gw, self.e, self.bm)
        self.rowmap.write(rowmap)
        self.rw.write(rweight)
        self.pos.write(pos)
        self.tiles.write(tiles)
        self.tile_table = tiles
        self.counts = counts

    def set_x(self, x: np.ndarray) -> None:
        self.x.write(pk.pad_cols(x.astype(np.float32), self.kp1))

    # -- recording -------------------------------------------------------------
    def _p(self, stage: str):
        prefix = "moe" if self.kind == "gemm" else "moegv"
        return self.ctx.pipe(f"{prefix}_{stage}_{self.fmt}_{self.cfg}", self.subgroup)

    def _grid_x(self, n: int) -> int:
        if self.kind == "gemm":
            return ceil_div(n, int(self.cfg.split("x")[1].split("_")[0]))
        p = int(self.cfg.split("_")[1][1:])
        if self.fmt in (F32, F16):
            return ceil_div(n, p)
        return ceil_div(n, 64 // p)

    def _chain(self, cmd, W1, W2, tiles_buf, tile_off, ntiles, rowmap, rw, gu, y2, xq2, xs2, xsum2,
               xq1, xs1, xsum1, ldy2, w_copy, rows_total):
        """g1, swiglu (+quant), g2 for the tiles in [tile_off, tile_off + ntiles)."""
        fmt, f, h = self.fmt, self.f, self.h
        n1, n2 = 2 * f, h
        wo1, so1 = w_copy * W1.w_stride, w_copy * W1.s_stride
        wo2, so2 = w_copy * W2.w_stride, w_copy * W2.s_stride
        toff = tile_off * 16
        g1, g2 = self._p("g1"), self._p("g2")
        grid1 = (self._grid_x(n1), ntiles)
        grid2 = (self._grid_x(n2), ntiles)
        d = self.dummy
        if fmt in (F32, F16):
            if self.kind == "gemm":
                p1 = push("IIIIIIII", n1, 0, self.kp1 // 16, self.kp1 // 4, self.kp1 // 4, self.ldgu,
                          n1 * self.kp1 // 4, 0)
                p2 = push("IIIIIIII", n2, 0, self.kp2 // 16, self.ldgu // 4, self.kp2 // 4, ldy2,
                          n2 * self.kp2 // 4, f // 4)
            else:
                p1 = push("IIIIII", n1, 0, self.kp1 // 4, self.ldgu, self.kp1 // 4, 0)
                p2 = push("IIIIII", n2, 0, self.kp2 // 4, ldy2, self.ldgu // 4, f // 4)
            cmd.dispatch(g1, [W1.w, self.x, gu, rowmap, tiles_buf, d], p1, grid1,
                         offsets=[wo1, 0, 0, 0, toff, 0])
            cmd.barrier()
            cmd.dispatch(g2, [W2.w, gu, y2, d, tiles_buf, rw], p2, grid2, offsets=[wo2, 0, 0, 0, toff, 0])
        else:
            nb1 = self.kp1 // (32 if fmt == Q8 else 128)
            nb2 = self.kp2 // (32 if fmt == Q8 else 128)
            if self.kind == "gemm":
                extra1 = [xsum1] if fmt == T2 else []
                extra2 = [xsum2] if fmt == T2 else []
                b1 = [W1.w, W1.s, xq1, xs1, gu, rowmap, tiles_buf, d] + extra1
                o1 = [wo1, so1, 0, 0, 0, 0, toff, 0] + [0] * len(extra1)
                b2 = [W2.w, W2.s, xq2, xs2, y2, d, tiles_buf, rw] + extra2
                o2 = [wo2, so2, 0, 0, 0, 0, toff, 0] + [0] * len(extra2)
                p1 = push("IIIIIIII", n1, 0, nb1, self.ldgu, n1, 0, 0, 0)
                p2 = push("IIIIIIII", n2, 0, nb2, ldy2, n2, 0, 0, 0)
            else:
                b1 = [W1.w, W1.s, xq1, xs1, xsum1, gu, rowmap, tiles_buf, d]
                o1 = [wo1, so1, 0, 0, 0, 0, 0, toff, 0]
                b2 = [W2.w, W2.s, xq2, xs2, xsum2, y2, d, tiles_buf, rw]
                o2 = [wo2, so2, 0, 0, 0, 0, 0, toff, 0]
                p1 = push("IIII", n1, 0, nb1, self.ldgu)
                p2 = push("IIII", n2, 0, nb2, ldy2)
            cmd.dispatch(g1, b1, p1, grid1, offsets=o1)
            cmd.barrier()
            cmd.dispatch(self.ctx.pipe("quant_rows_swiglu", 0), [gu, d, xq2, xs2, xsum2],
                         push("IIII", self.kp2, f, self.ldgu, f), (rows_total,))
            cmd.barrier()
            cmd.dispatch(g2, b2, p2, grid2, offsets=o2)

    def _quant_x(self, cmd):
        if self.fmt in QUANT_FORMATS:
            cmd.dispatch(self.ctx.pipe("quant_rows", 0), [self.x, self.dummy, self.xq1, self.xs1, self.xsum1],
                         push("IIII", self.kp1, self.h, self.kp1, 0), (self.t,))
            cmd.barrier()

    def record(self, cmd, mode: str = "grouped", copy: int = 0) -> None:
        copy %= self.pool
        self._quant_x(cmd)
        xq1 = getattr(self, "xq1", self.dummy)
        xs1 = getattr(self, "xs1", self.dummy)
        xsum1 = getattr(self, "xsum1", self.dummy)
        xq2 = getattr(self, "xq2", self.dummy)
        xs2 = getattr(self, "xs2", self.dummy)
        xsum2 = getattr(self, "xsum2", self.dummy)
        n_all = len(self.tile_table)
        if mode == "grouped":
            self._chain(cmd, self.W1, self.W2, self.tiles, 0, n_all, self.rowmap, self.rw, self.gu, self.y2,
                        xq2, xs2, xsum2, xq1, xs1, xsum1, self.ldy2, copy, self.r)
        else:
            # One chain per active expert. The sort-by-expert layout is kept, only the dispatch is split.
            if self.fmt in QUANT_FORMATS:
                raise NotImplementedError("loop mode is measured for fp formats only")
            by_expert: dict[int, list[int]] = {}
            for i, tl in enumerate(self.tile_table):
                by_expert.setdefault(int(tl[0]), []).append(i)
            for ex in sorted(by_expert):
                ids = by_expert[ex]
                self._chain(cmd, self.W1, self.W2, self.tiles, ids[0], len(ids), self.rowmap, self.rw,
                            self.gu, self.y2, xq2, xs2, xsum2, xq1, xs1, xsum1, self.ldy2, copy, self.r)
                cmd.barrier()
        cmd.barrier()
        if self.shared is not None:
            s = self.shared
            self._chain(cmd, s["W1"], s["W2"], s["tiles"], 0, s["ntiles"], s["rowmap"], s["rw"], s["gu"],
                        s["out"], s.get("xq2", self.dummy), s.get("xs2", self.dummy), s.get("xsum2", self.dummy),
                        xq1, xs1, xsum1, self.ldy2, copy, self.t)
            cmd.barrier()
            name = "moe_combine_shared"
            sh = s["out"]
        else:
            name = "moe_combine"
            sh = self.dummy
        cmd.dispatch(self.ctx.pipe(name, 0), [self.y2, self.pos, sh, self.out],
                     push("IIIII", self.t, self.h, self.topk, self.ldy2, self.ldo),
                     (ceil_div(self.h, 64), self.t))

    def run(self, x: np.ndarray, idx: np.ndarray, gw: np.ndarray, mode: str = "grouped") -> np.ndarray:
        self.set_x(x)
        self.set_routing(idx, gw)
        cmd = self.ctx.cmd().begin()
        self.record(cmd, mode)
        cmd.end().submit()
        out = self.out.read(np.float32, self.t * self.ldo).reshape(self.t, self.ldo)
        return out[:, : self.h]

    # -- accounting -----------------------------------------------------------------
    def flops(self, with_shared: bool = True) -> float:
        per_row = 2.0 * 3 * self.f * self.h
        rows = self.t * self.topk + (self.t if (with_shared and self.shared is not None) else 0)
        return per_row * rows

    def weight_bytes_touched(self) -> float:
        active = int((self.counts > 0).sum())
        per_expert = (self.W1.nbytes_one + self.W2.nbytes_one) / self.e
        b = active * per_expert
        if self.shared is not None:
            b += self.shared["W1"].nbytes_one + self.shared["W2"].nbytes_one
        return b

    def reference(self, x, idx, gw):
        shared = None
        if self.shared is not None:
            f = self.f
            w1 = self.shared["W1"].deq[0]
            shared = (w1[:f], w1[f:], self.shared["W2"].deq[0])
        w1 = self.W1.deq
        return pk.ref_moe(x, w1[:, : self.f], w1[:, self.f:], self.W2.deq, idx, gw, shared)
