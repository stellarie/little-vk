"""Recorders for the training ops that gemm_fp.comp and gemm_bw.comp do not cover.

`record(cmd, op, bufs, dims)` checks the dimensions, builds the push constants and the
dispatch grid, and adds one dispatch to `cmd`. Tensors are float32 and row-major with a
row pitch in floats. A caller puts a barrier between two dependent records.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Callable

from .host import push
from .kernels import ceil_div

# Vulkan guarantees 65535 workgroups per grid dimension.
MAX_GRID = 65535
# attn_train.comp keeps one head in private arrays of HD_MAX floats.
ATTN_MAX_HD = 128
# Rows of the stacked scores that one workgroup of attn_rows.comp takes.
ATTN_ROWS_PER_GROUP = 8
SUMSQ_MAX_GROUPS = 64


class _Dims(dict):
    """The dimensions of one record call. A check that fails names the op and the dimension."""

    def __init__(self, op: str, dims: dict):
        super().__init__(dims)
        self.op = op

    def __missing__(self, key):
        raise ValueError(f"{self.op}: dimension {key!r} is missing")

    def need(self, ok: bool, key: str, why: str) -> None:
        if not ok:
            raise ValueError(f"{self.op}: {key}={self[key]} {why}")

    def pos(self, key: str) -> int:
        v = self[key]
        self.need(isinstance(v, Integral) and v > 0, key, "must be a positive integer")
        return int(v)

    def at_least(self, key: str, low: int) -> int:
        v = self.pos(key)
        self.need(v >= low, key, f"must be at least {low}")
        return v

    def fit(self, key: str, groups: int) -> int:
        self.need(groups <= MAX_GRID, key, f"needs {groups} workgroups, the limit is {MAX_GRID}")
        return groups


@dataclass(frozen=True)
class Op:
    pipe: str
    n_bufs: int
    build: Callable[[_Dims], tuple[bytes, tuple]]
    alias: int = 0  # unused trailing bindings, bound to the last buffer


def _embed_rows(d):
    m, h = d.fit("M", d.pos("M")), d.pos("H")
    d.at_least("ldemb", h)
    d.at_least("ldx", h)
    return push("III", h, d["ldemb"], d["ldx"]), (ceil_div(h, 64), m)


def _embed_scatter(d):
    v, k = d.fit("V", d.pos("V")), d.pos("K")
    d.at_least("ldx", k)
    d.at_least("lde", k)
    return push("III", k, d["ldx"], d["lde"]), (ceil_div(k, 64), v)


def _row_norm(d):
    """The grid and the vec4 row length that rmsnorm.comp and rmsnorm_bw.comp DX share."""
    m, k = d.fit("M", d.pos("M")), d.pos("K")
    d.need(k % 4 == 0, "K", "must be a multiple of 4")
    return m, k // 4


def _rmsnorm(d):
    m, kq = _row_norm(d)
    return push("IfII", kq, d["eps"], kq, 0), (m,)


def _rmsnorm_bw_dx(d):
    m, kq = _row_norm(d)
    return push("If", kq, d["eps"]), (m,)


def _rmsnorm_bw_dg(d):
    m, k = d.pos("M"), d.pos("K")
    return push("II", m, k), (d.fit("K", ceil_div(k, 32)),)


def _rope(d):
    m, t = d.fit("M", d.pos("M")), d.pos("T")
    heads, hd = d.pos("heads"), d.pos("hd")
    d.need(hd % 2 == 0, "hd", "must be even")
    d.at_least("ld", heads * hd)
    pairs = heads * hd // 2
    return push("IIII", d["ld"], hd, t, pairs), (ceil_div(pairs, 64), m)


def _attn(d):
    """The push constants of attn_train.comp and its row count. A sequence is T consecutive rows."""
    m, t, h, hd = d.pos("M"), d.pos("T"), d.pos("H"), d.pos("hd")
    d.need(m % t == 0, "M", f"must be a multiple of T={t}")
    d.need(hd <= ATTN_MAX_HD, "hd", f"must be at most {ATTN_MAX_HD}")
    d.at_least("ld", (h + 2) * hd)
    d.at_least("ldy", h * hd)
    return push("IIIIIIf", m, t, h, hd, d["ld"], d["ldy"], hd ** -0.5), m


def _attn_by_head(d):
    pc, m = _attn(d)
    t, h = d["T"], d["H"]
    return pc, (d.fit("T", ceil_div(t, 64)), d.fit("H", h), d.fit("M", m // t))


def _attn_by_row(d):
    pc, m = _attn(d)
    t = d["T"]
    return pc, (d.fit("T", ceil_div(t, 32)), d.fit("M", m // t))


def _attn_rows(d):
    """The push constants and grid of attn_rows.comp. One workgroup takes ATTN_ROWS_PER_GROUP of the M * H stacked rows."""
    m, t, h, hd = d.pos("M"), d.pos("T"), d.pos("H"), d.pos("hd")
    d.need(m % t == 0, "M", f"must be a multiple of T={t}")
    d.at_least("ldp", t)
    blk = d.pos("blk")
    groups = ceil_div(m * h, ATTN_ROWS_PER_GROUP)
    wide = min(groups, MAX_GRID)
    return push("IIIIIf", m, t, h, d["ldp"], blk, hd ** -0.5), (wide, d.fit("M", ceil_div(groups, wide)))


def _copy_cols(d):
    m, k = d.fit("M", d.pos("M")), d.pos("K")
    d.at_least("lds", k)
    d.at_least("ldd", k)
    return push("III", k, d["lds"], d["ldd"]), (ceil_div(k, 64), m)


def _swiglu_shape(d):
    """gu holds the gate in columns 0..F-1 and the up projection in F..2F-1."""
    m, f = d.fit("M", d.pos("M")), d.pos("F")
    d.at_least("lda", 2 * f)
    d.at_least("ldo", f)
    return m, f


def _swiglu(d):
    m, f = _swiglu_shape(d)
    return push("IIIII", f, f, d["lda"], f, d["ldo"]), (ceil_div(f, 64), m)


def _swiglu_bw(d):
    m, f = _swiglu_shape(d)
    return push("III", f, d["lda"], d["ldo"]), (ceil_div(f, 64), m)


def _softmax_ce(d):
    m, v = d.fit("M", d.pos("M")), d.pos("V")
    d.at_least("ldl", v)
    valid_v = int(d.get("valid_v", 0))
    scale = float(d.get("scale", 1.0 / m))
    return push("IIfI", v, d["ldl"], scale, valid_v), (m,)


def _axpy(d):
    n = d.pos("n")
    return push("If", n, d["a"]), (d.fit("n", ceil_div(n, 256)),)


def _scale(d):
    n = d.pos("n")
    return push("If", n, d["a"]), (min(ceil_div(n, 256), MAX_GRID),)


def sumsq_groups(n: int) -> int:
    """The number of partial sums that sumsq writes for n elements."""
    return min(SUMSQ_MAX_GROUPS, ceil_div(n, 256))


def _sumsq(d):
    n = d.pos("n")
    return push("I", n), (sumsq_groups(n),)


def _adamw(d):
    """lr, wd, c1 and b1, b2 fold into the constants adamw.comp needs, in float64."""
    n = d.pos("n")
    d.need(d["c1"] > 0 and d["c2"] > 0, "c1", "and c2 must be positive")
    decay, step = 1.0 - d["lr"] * d["wd"], d["lr"] / d["c1"]
    pc = push("I" + "f" * 9, n, decay, step, d["scale"], d["b1"], 1.0 - d["b1"], d["b2"], 1.0 - d["b2"],
              d["c2"], d["eps"])
    return pc, (d.fit("n", ceil_div(n, 256)),)


def _f32_to_f16(d):
    n = d.pos("n")
    return push("I", n), (min(ceil_div(n, 256), 65535),)


OPS = {
    "embed_rows": Op("embed_rows", 3, _embed_rows),
    "rmsnorm": Op("rmsnorm", 3, _rmsnorm, alias=3),
    "rmsnorm_res": Op("rmsnorm_res", 4, _rmsnorm),
    "rope": Op("rope", 3, _rope),
    "attn_fwd": Op("attn_fwd", 3, _attn_by_head),
    "attn_softmax": Op("attn_softmax", 1, _attn_rows),
    "attn_softmax_bw": Op("attn_softmax_bw", 2, _attn_rows),
    "copy_cols": Op("copy_cols", 2, _copy_cols),
    "swiglu": Op("act_swiglu", 2, _swiglu),
    "swiglu_f16": Op("act_swiglu_f16", 2, _swiglu),
    "softmax_ce": Op("softmax_ce", 3, _softmax_ce),
    "softmax_ce_f16": Op("softmax_ce_f16", 3, _softmax_ce),
    "embed_scatter": Op("embed_scatter", 4, _embed_scatter),
    "rmsnorm_bw_dx": Op("rmsnorm_bw_dx", 5, _rmsnorm_bw_dx),
    "rmsnorm_bw_dg": Op("rmsnorm_bw_dg", 4, _rmsnorm_bw_dg),
    "rope_inv": Op("rope_inv", 3, _rope),
    "attn_bw_row": Op("attn_bw_row", 5, _attn_by_head),
    "attn_bw_col": Op("attn_bw_col", 5, _attn_by_row),
    "swiglu_bw": Op("act_swiglu_bw", 3, _swiglu_bw),
    "swiglu_bw_f16": Op("act_swiglu_bw_f16", 3, _swiglu_bw),
    "axpy": Op("axpy", 2, _axpy),
    "scale": Op("scale", 1, _scale),
    "sumsq": Op("sumsq", 2, _sumsq),
    "adamw": Op("adamw", 4, _adamw),
    "f32_to_f16": Op("f32_to_f16", 2, _f32_to_f16),
}


def record(cmd, op: str, bufs, dims: dict) -> None:
    if op not in OPS:
        raise ValueError(f"unknown op {op!r}")
    spec = OPS[op]
    if len(bufs) != spec.n_bufs:
        raise ValueError(f"{op}: expects {spec.n_bufs} buffers, got {len(bufs)}")
    pc, grid = spec.build(_Dims(op, dims))
    cmd.dispatch(cmd.ctx.pipe(spec.pipe), [*bufs, *bufs[-1:] * spec.alias], pc, grid)
