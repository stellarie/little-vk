"""A device-resident training step for the dense decoder of train/model.py, fp32.

One command buffer, recorded once, holds the whole forward and backward. A step writes the
token ids and the sorted occurrence index, submits, and reads the row losses. Activations
and gradients stay on the device. Weights are torch's [out, in], which is the W[N, K] of the
GEMM kernels, and the head ties to the embedding: logits = norm(x) @ embed.T.

A block runs in this order, and the backward replays it in reverse:

    h1 = norm(x); qkv = rope(h1 @ Wqkv.T); y = attn(qkv); mid = x + y @ Wout.T
    h2 = norm(mid); gu = h2 @ Wgu.T; out = mid + swiglu(gu) @ Wdown.T
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .host import Buf, Ctx, push
from .kernels import ceil_div, tile_name
from .trainops import record

TILE = (64, 64, 8)
# gemm_f32 reads K in steps of 16 without a bounds check (PK_F16 bounds-checks K4), and vec4 loads need 4.
ALIGN = 16
MAX_HEAD_DIM = 128
# The positive normal float32 range. A push constant outside it overflows struct.pack or flushes to 0.
F32_MIN, F32_MAX = (float(x) for x in (np.finfo(np.float32).tiny, np.finfo(np.float32).max))
ATTN_MODES = ("auto", "gemm", "fused")
# The most device memory that the GEMM attention may add before "auto" picks the fused kernels.
ATTN_BUDGET_BYTES = 2 * 1024 ** 3
# GEMM tiles of the attention products: forward kernel, gemm_bw_dx and gemm_bw_dw.
ATTN_TILES = {"nt": (64, 64, 8), "dx": (64, 64, 8), "dw": (32, 32, 4)}
# gemm_bw_dx reads whole BN-wide tiles of W past a head, so qkv needs this much padding at its end.
QKV_PAD = 128
# gemm_bw_dw reads whole BM-wide tiles of dS past a block of columns, so each score buffer needs padding.
SCORE_PAD = 64
# Tokens per block of the GEMM attention. A block reads only the keys up to its own end, which halves
# the work on the masked half of the scores. A multiple of 4, so the column offsets keep 16-byte alignment.
ATTN_BLOCK = 64
MAX_GRID = 65535


@dataclass(frozen=True)
class Dims:
    """The fields of train/model.py Config that the dense decoder reads. One KV head serves every query head."""
    vocab_size: int
    hidden: int
    n_layers: int
    n_heads: int
    ffn: int
    ctx: int
    rope_theta: float
    eps: float
    n_loops: int = 1
    n_prelude: int = 0
    n_coda: int = 0
    loop_inject: bool = False
    loop_norm: bool = False
    loop_bptt: int = 0
    valid_vocab: int = 0
    fp16: bool = False

    @property
    def effective_layers(self) -> int:
        return self.n_prelude + (self.n_layers - self.n_prelude - self.n_coda) * self.n_loops + self.n_coda


class Saved(NamedTuple):
    """What the backward of one block reads. `lse` belongs to the fused attention, `p` and `qp` to the GEMM one."""
    h1: Buf
    qkv: Buf
    y: Buf
    mid: Buf
    h2: Buf
    gu: Buf
    act: Buf
    lse: Buf | None = None
    p: Buf | None = None
    qp: Buf | None = None


def _validate(d: Dims, batch: int, seq: int) -> None:
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(what)

    for name, v in (("eps", d.eps), ("rope_theta", d.rope_theta)):
        need(F32_MIN <= v <= F32_MAX, f"{name}={v!r} must be a number in {F32_MIN:.3g}..{F32_MAX:.3g}")
    need(batch >= 1, f"batch={batch} must be at least 1")
    need(1 <= seq <= d.ctx, f"seq={seq} must be in 1..ctx={d.ctx}")
    need(d.n_layers >= 1, f"n_layers={d.n_layers} must be at least 1")
    need(d.n_loops >= 1, f"n_loops={d.n_loops} must be at least 1")
    need(d.n_prelude >= 0, f"n_prelude={d.n_prelude} must be at least 0")
    need(d.n_coda >= 0, f"n_coda={d.n_coda} must be at least 0")
    need(d.loop_bptt >= 0, f"loop_bptt={d.loop_bptt} must be at least 0")
    if d.n_loops > 1:
        need(d.n_prelude + d.n_coda < d.n_layers,
             f"n_prelude ({d.n_prelude}) + n_coda ({d.n_coda}) must be < n_layers ({d.n_layers}) when n_loops > 1")
    need(d.n_heads >= 1 and d.hidden % d.n_heads == 0, f"n_heads={d.n_heads} must divide hidden={d.hidden}")
    hd = d.hidden // d.n_heads
    need(hd % 2 == 0 and 2 <= hd <= MAX_HEAD_DIM, f"head_dim={hd} must be even and in 2..{MAX_HEAD_DIM}")
    for name, v in (("hidden", d.hidden), ("ffn", d.ffn), ("qkv width", d.hidden + 2 * hd)):
        need(v > 0 and v % ALIGN == 0, f"{name}={v} must be a positive multiple of {ALIGN}")
    need(d.vocab_size > 0 and d.vocab_size % 4 == 0, f"vocab_size={d.vocab_size} must be a positive multiple of 4")
    need(0 <= d.valid_vocab <= d.vocab_size, f"valid_vocab={d.valid_vocab} must be in 0..vocab_size={d.vocab_size}")


def _shapes(d: Dims) -> dict[str, tuple]:
    h, hd = d.hidden, d.hidden // d.n_heads
    shapes = {"embed.weight": (d.vocab_size, h)}
    for i in range(d.n_layers):
        n = f"blocks.{i}."
        shapes |= {n + "n1.weight": (h,), n + "attn.qkv.weight": (h + 2 * hd, h), n + "attn.out.weight": (h, h),
                   n + "n2.weight": (h,), n + "mlp.gate_up.weight": (2 * d.ffn, h),
                   n + "mlp.down.weight": (h, d.ffn)}
    if d.loop_norm:
        shapes["loop_norm.weight"] = (h,)
    return shapes | {"norm.weight": (h,)}


def _score_pitch(seq: int) -> int:
    """Row pitch in floats of the score matrices: the GEMM kernels read them in vec4."""
    return ceil_div(seq, 4) * 4


def _schedule(d: Dims) -> list[tuple[int, int, int, bool]]:
    """Return (step_idx, block_idx, loop_idx, is_core_start) in execution order."""
    p, core_end = d.n_prelude, d.n_layers - d.n_coda
    out: list[tuple[int, int, int, bool]] = []
    step = 0
    for b in range(p):
        out.append((step, b, 0, False))
        step += 1
    for r in range(d.n_loops):
        for idx, b in enumerate(range(p, core_end)):
            out.append((step, b, r, idx == 0))
            step += 1
    for b in range(core_end, d.n_layers):
        out.append((step, b, 0, False))
        step += 1
    return out


def _attn_floats(mode: str, d: Dims, batch: int, seq: int) -> int:
    """Floats that an attention path allocates beyond what both paths share."""
    bptt_start = max(0, d.n_loops - d.loop_bptt) if d.loop_bptt > 0 else 0
    n_core = d.n_layers - d.n_prelude - d.n_coda
    n_saved = d.effective_layers - bptt_start * n_core + (1 if bptt_start > 0 else 0)
    m, nh = batch * seq, d.n_heads
    if mode == "fused":
        return (n_saved + 1) * m * nh  # lse of each saved slot, and c
    scores = m * nh * _score_pitch(seq) + SCORE_PAD
    # Per saved slot: the probabilities, the packed q and the qkv padding. Shared: dS and the packed dq.
    return n_saved * (scores + m * d.hidden + QKV_PAD) + scores + m * d.hidden


def _gemm_blocker(ctx: Ctx, d: Dims, batch: int, seq: int) -> str | None:
    """Why the GEMM attention cannot run here, or None."""
    hd = d.hidden // d.n_heads
    if hd % 16:
        return f"head_dim={hd} must be a multiple of 16"
    # Every buffer offset of a dispatch is a multiple of 16 bytes.
    if 16 % ctx.info["min_storage_offset_align"]:
        return f"the device needs storage offsets aligned to {ctx.info['min_storage_offset_align']} bytes"
    if ATTN_BLOCK % 4:
        return f"ATTN_BLOCK={ATTN_BLOCK} must be a multiple of 4"
    if ATTN_TILES["dx"][1] > QKV_PAD or ATTN_TILES["dw"][0] > SCORE_PAD:
        return "an ATTN_TILES tile reads further than QKV_PAD and SCORE_PAD cover"
    scores = 4 * (batch * seq * d.n_heads * _score_pitch(seq) + SCORE_PAD)
    if scores > ctx.info["max_alloc"]:
        return f"the scores take {scores} bytes, the device allows {ctx.info['max_alloc']} per buffer"
    rows = min(ATTN_BLOCK, seq) * d.n_heads
    if ceil_div(rows, min(b[0] for b in ATTN_TILES.values())) > MAX_GRID:
        return f"ATTN_BLOCK * n_heads={rows} needs more than {MAX_GRID} workgroups"
    return None


def _resolve_attn(ctx: Ctx, d: Dims, batch: int, seq: int, attn: str) -> str:
    if attn not in ATTN_MODES:
        raise ValueError(f"attn={attn!r} must be one of {ATTN_MODES}")
    if attn in ("auto", "fused"):
        return "fused"
    blocker = _gemm_blocker(ctx, d, batch, seq)
    if blocker:
        raise ValueError(f"attn='gemm': {blocker}")
    return "gemm"


class _Probe:
    """Stands in for a Ctx and its command buffer while a step records once to check its dimensions.

    It holds no device object. A dispatch grid of more than MAX_GRID workgroups in one dimension raises
    ValueError, as an op recorder does. `largest` is the size of the biggest buffer that it was asked for.
    A pipeline is its name.
    """

    def __init__(self):
        self.ctx, self.largest = self, 0

    def buffer(self, nbytes: int, host: bool = False) -> None:
        self.largest = max(self.largest, nbytes)

    def upload(self, arr: np.ndarray) -> None:
        self.buffer(arr.nbytes)

    def pipe(self, name: str) -> str:
        return name

    def cmd(self) -> "_Probe":
        return self

    def begin(self) -> "_Probe":
        return self

    def barrier(self) -> "_Probe":
        return self

    def transfer_barrier(self, after: bool = False) -> "_Probe":
        return self

    def end(self) -> "_Probe":
        return self

    def dispatch(self, pipe: str, bufs, push: bytes, grid, offsets=None) -> "_Probe":
        if max(grid) > MAX_GRID:
            raise ValueError(f"{pipe}: the grid {tuple(grid)} needs more than {MAX_GRID} workgroups in one dimension")
        return self


class TrainStep:
    """`loss(tokens)` runs the step and leaves every parameter gradient in `grads`.

    `params` and `grads` map the torch state_dict names to float32 device buffers of `shapes`.
    The loss is the mean over the batch * seq rows. `cmd` is the recorded command buffer. Dimensions
    that the op recorders or a dispatch grid reject (65535 workgroups per dimension), and any buffer
    over `ctx.info["max_alloc"]` bytes, raise ValueError before any buffer is allocated.

    `attn` picks the causal attention: "fused" runs LDS-tiled FlashAttention (attn_train.comp),
    which keeps only the log-sum-exp. "gemm" runs it through the tiled GEMM kernels, with one row
    pass for the softmax and one for its backward, and keeps the probabilities of every block.
    "auto" selects "fused" by default. `self.attn` is the path in use and `attn_bytes` the device
    bytes it allocates beyond the shared buffers.
    """

    def __init__(self, ctx: Ctx, dims: Dims, batch: int, seq: int, attn: str = "auto"):
        _validate(dims, batch, seq)
        self.attn = _resolve_attn(ctx, dims, batch, seq, attn)
        self.attn_bytes = 4 * _attn_floats(self.attn, dims, batch, seq)
        self.dims, self.batch, self.seq = dims, batch, seq
        self.bptt_start = max(0, dims.n_loops - dims.loop_bptt) if dims.loop_bptt > 0 else 0
        self.fp16 = bool(dims.fp16 and ctx.info.get("has_fp16", 0))
        self.m = batch * seq
        self.shapes = _shapes(dims)
        # The first pass records into a probe, so a dimension that an op recorder or a dispatch grid rejects,
        # or a buffer over the device limit, raises ValueError before the device holds any buffer.
        probe = self.ctx = _Probe()
        self._build()
        if probe.largest > ctx.info["max_alloc"]:
            raise ValueError(f"a buffer of {probe.largest} bytes is over the limit of "
                             f"{ctx.info['max_alloc']} bytes per buffer")
        self.ctx = ctx
        self.cmd, self.eval_cmd = self._build()

    def _build(self):
        self.params = {n: self._floats(*s) for n, s in self.shapes.items()}
        self.grads = {n: self._floats(*s) for n, s in self.shapes.items()}
        self._alloc()
        return self._record(), self._record_eval()

    def _floats(self, *shape: int) -> Buf:
        return self.ctx.buffer(4 * math.prod(shape))

    def _f16(self, *shape: int) -> Buf:
        return self.ctx.buffer(2 * math.prod(shape))

    def _w(self, name: str) -> Buf:
        return self.params[name]

    def _alloc(self) -> None:
        d, m = self.dims, self.m
        hd = d.hidden // d.n_heads
        # int32 ids take as many bytes as float32. Host-visible so loss() needs only 1 sync submit.
        self.tok, self.tgt, self.rows, self.ofs = (self.ctx.buffer(4 * n, host=True)
                                                   for n in (m, m, m, d.vocab_size + 1))
        self.row_loss = self.ctx.buffer(4 * m, host=True)
        ang = np.arange(self.seq)[:, None] * d.rope_theta ** (-np.arange(0, hd, 2) / hd)[None, :]
        self.cos, self.sin = (self.ctx.upload(f(ang).astype(np.float32)) for f in (np.cos, np.sin))
        self.dummy = self.ctx.buffer(256)
        # xs[i] is the input of step i, and xs[-1] feeds the final norm.
        eff = d.effective_layers
        self.xs = [self._floats(m, d.hidden) for _ in range(eff + 1)]
        gemm = self.attn == "gemm"
        scores = m * d.n_heads * _score_pitch(self.seq) + SCORE_PAD

        def make_saved() -> Saved:
            mlp_buf = self._f16 if self.fp16 else self._floats
            return Saved(self._floats(m, d.hidden),
                         self._floats(m * (d.hidden + 2 * hd) + (QKV_PAD if gemm else 0)),
                         self._floats(m, d.hidden), self._floats(m, d.hidden), self._floats(m, d.hidden),
                         mlp_buf(m, 2 * d.ffn), mlp_buf(m, d.ffn),
                         *((None, self._floats(scores), self._floats(m, d.hidden)) if gemm
                           else (self._floats(m, d.n_heads), None, None)))

        if self.bptt_start > 0:
            p_end, core_end = d.n_prelude, d.n_layers - d.n_coda
            scratch = make_saved()
            self.saved = [scratch if (p_end <= b < core_end and r < self.bptt_start) else make_saved()
                          for _, b, r, _ in _schedule(d)]
        else:
            self.saved = [make_saved() for _ in range(eff)]
        self.hf = self._floats(m, d.hidden)
        self.logits = self.ctx.buffer(2 * m * d.vocab_size) if self.fp16 else self._floats(m, d.vocab_size)
        # Gradient scratch, shared by every block. `dh` holds one gradient at a time: barriers order its uses.
        self.dres, self.dmid, self.dh = (self._floats(m, d.hidden) for _ in range(3))
        mlp_buf = self._f16 if self.fp16 else self._floats
        self.dact, self.dgu = mlp_buf(m, d.ffn), mlp_buf(m, 2 * d.ffn)
        self.dqkv = self._floats(m, d.hidden + 2 * hd)
        self.rinv = self._floats(m)
        if d.n_loops > 1:
            self.dg_tmp = self._floats(d.hidden)
            self.de = self._floats(m, d.hidden) if d.loop_inject else None
        else:
            self.dg_tmp = self.de = None
        if d.loop_norm and d.n_loops > 1:
            scratch_ln = self._floats(m, d.hidden) if self.bptt_start > 1 else None
            self.loop_x = {r: (scratch_ln if r < self.bptt_start else self._floats(m, d.hidden))
                           for r in range(1, d.n_loops)}
            self.zeros_h = None
        elif d.loop_norm:
            self.loop_x = {}
            self.zeros_h = self.ctx.upload(np.zeros(d.hidden, dtype=np.float32))
        else:
            self.loop_x = {}
            self.zeros_h = None
        # dS of the GEMM attention, and its dq before it moves into dqkv. The fused path needs c.
        self.ds, self.dq = (self._floats(scores), self._floats(m, d.hidden)) if gemm else (None, None)
        self.c = None if gemm else self._floats(m, d.n_heads)

    def _op(self, cmd, op: str, bufs, barrier: bool = True, **dims) -> None:
        record(cmd, op, bufs, dims)
        if barrier:
            cmd.barrier()

    def _fwd(self, cmd, w: Buf, x: Buf, y: Buf, n: int, k: int, barrier: bool = True,
             f16out: bool = False, f16a: bool = False) -> None:
        """y[m, n] = x[m, k] @ w[n, k].T"""
        if f16a and f16out:
            raise ValueError("f16a=True is not supported with f16out=True")
        bm, bn, _ = TILE
        bk = 32 if self.fp16 else 16
        if self.fp16:
            if f16out:
                pipe_name = f"gemm_fp_pkf16_f16out_{tile_name(TILE)}"
            elif f16a:
                pipe_name = f"gemm_fp_pkf16_f16a_{tile_name(TILE)}"
            else:
                pipe_name = f"gemm_fp_pkf16_{tile_name(TILE)}"
        else:
            pipe_name = f"gemm_f32_{tile_name(TILE)}"
        pipe = self.ctx.pipe(pipe_name)
        cmd.dispatch(pipe, [w, x, y, *[self.dummy] * 3],
                     push("IIIIIIII", n, self.m, ceil_div(k, bk), k // 4, k // 4, n, k // 4 if self.fp16 else 0, 0),
                     (ceil_div(n, bn), ceil_div(self.m, bm)))
        if barrier:
            cmd.barrier()

    def _dx(self, cmd, dy: Buf, w: Buf, dx: Buf, n: int, k: int, barrier: bool = True,
            f16dy: bool = False, f16out: bool = False, scale: float = 1.0) -> None:
        """dx[m, k] = dy[m, n] @ w[n, k]"""
        if f16dy and f16out:
            raise ValueError("f16dy=True is not supported with f16out=True")
        bm, bn, _ = TILE
        bk = 32 if self.fp16 else 16
        if f16dy:
            pipe = self.ctx.pipe(f"gemm_bw_dx_pkf16_f16dy_{tile_name(TILE)}")
            pc = push("IIIIIIIf", self.m, k, n, ceil_div(n, bk), n // 4, k // 4, k, scale)
        elif f16out:
            pipe = self.ctx.pipe(f"gemm_bw_dx_pkf16_f16out_{tile_name(TILE)}")
            pc = push("IIIIIIIf", self.m, k, n, ceil_div(n, bk), n // 4, k // 4, k, scale)
        else:
            pipe = self.ctx.pipe(f"gemm_bw_dx_pkf16_{tile_name(TILE)}" if self.fp16 else f"gemm_bw_dx_{tile_name(TILE)}")
            pc = push("IIIIIIII", self.m, k, n, ceil_div(n, bk), n // 4, k // 4, k, 0)
        cmd.dispatch(pipe, [dy, w, dx], pc, (ceil_div(k, bn), ceil_div(self.m, bm)))
        if barrier:
            cmd.barrier()

    def _dw(self, cmd, dy: Buf, x: Buf, dw: Buf, n: int, k: int, barrier: bool = True, accum: bool = False,
            f16dy: bool = False, f16b: bool = False, scale: float = 1.0) -> None:
        """dw[n, k] = dy[m, n].T @ x[m, k] (or += when accum=True)."""
        if f16dy and f16b:
            raise ValueError("f16dy=True is not supported with f16b=True")
        bm, bn, _ = TILE
        bk = 32 if self.fp16 else 16
        suffix = "_accum" if accum else ""
        if f16dy:
            pipe = self.ctx.pipe(f"gemm_bw_dw{suffix}_pkf16_f16dy_{tile_name(TILE)}")
            pc = push("IIIIIIIf", n, k, self.m, ceil_div(self.m, bk), n // 4, k // 4, k, scale)
        elif f16b:
            pipe = self.ctx.pipe(f"gemm_bw_dw{suffix}_pkf16_f16b_{tile_name(TILE)}")
            pc = push("IIIIIIII", n, k, self.m, ceil_div(self.m, bk), n // 4, k // 4, k, 0)
        else:
            fmt = "_pkf16" if self.fp16 else ""
            pipe = self.ctx.pipe(f"gemm_bw_dw{suffix}{fmt}_{tile_name(TILE)}")
            pc = push("IIIIIIII", n, k, self.m, ceil_div(self.m, bk), n // 4, k // 4, k, 0)
        cmd.dispatch(pipe, [dy, x, dw], pc, (ceil_div(k, bn), ceil_div(n, bm)))
        if barrier:
            cmd.barrier()

    def _nt(self, cmd, w: Buf, x: Buf, y: Buf, offs, rows: int, n: int, k: int, ldx: int, ldw: int, ldy: int) -> None:
        """y[rows, n] = x[rows, k] @ w[n, k].T on views that start `offs` floats into (w, x, y). No barrier."""
        bm, bn, _ = ATTN_TILES["nt"]
        bk = 32 if self.fp16 else 16
        pipe = self.ctx.pipe(f"gemm_fp_pkf16_{tile_name(ATTN_TILES['nt'])}" if self.fp16
                             else f"gemm_f32_{tile_name(ATTN_TILES['nt'])}")
        cmd.dispatch(pipe, [w, x, y, *[self.dummy] * 3],
                     push("IIIIIIII", n, rows, ceil_div(k, bk), ldx // 4, ldw // 4, ldy, k // 4 if self.fp16 else 0, 0),
                     (ceil_div(n, bn), ceil_div(rows, bm)), offsets=[4 * o for o in (*offs, 0, 0, 0)])

    def _nx(self, cmd, dy: Buf, w: Buf, dx: Buf, offs, rows: int, cols: int, red: int, lddy: int, ldw: int,
            ldx: int) -> None:
        """dx[rows, cols] = dy[rows, red] @ w[red, cols] on views that start `offs` floats into (dy, w, dx)."""
        bm, bn, _ = ATTN_TILES["dx"]
        bk = 32 if self.fp16 else 16
        pipe = self.ctx.pipe(f"gemm_bw_dx_pkf16_{tile_name(ATTN_TILES['dx'])}" if self.fp16
                             else f"gemm_bw_dx_{tile_name(ATTN_TILES['dx'])}")
        cmd.dispatch(pipe, [dy, w, dx],
                     push("IIIIIIII", rows, cols, red, ceil_div(red, bk), lddy // 4, ldw // 4, ldx, 0),
                     (ceil_div(cols, bn), ceil_div(rows, bm)), offsets=[4 * o for o in offs])

    def _nw(self, cmd, dy: Buf, x: Buf, dw: Buf, offs, rows: int, cols: int, red: int, lddy: int, ldx: int,
            ldw: int) -> None:
        """dw[rows, cols] = dy[red, rows].T @ x[red, cols] on views that start `offs` floats into (dy, x, dw)."""
        bm, bn, _ = ATTN_TILES["dw"]
        bk = 32 if self.fp16 else 16
        pipe = self.ctx.pipe(f"gemm_bw_dw_pkf16_{tile_name(ATTN_TILES['dw'])}" if self.fp16
                             else f"gemm_bw_dw_{tile_name(ATTN_TILES['dw'])}")
        cmd.dispatch(pipe, [dy, x, dw],
                     push("IIIIIIII", rows, cols, red, ceil_div(red, bk), lddy // 4, ldx // 4, ldw, 0),
                     (ceil_div(cols, bn), ceil_div(rows, bm)), offsets=[4 * o for o in offs])

    def _attn_blocks(self):
        """Yields (sequence, first token, end token) of each block of ATTN_BLOCK tokens.

        The GEMM attention stacks the T * H score rows (t, head) of a sequence, token by token. q, dq, y and
        dy are [M, H * hd], which is [M * H, hd] read as stacked rows, so a token range is a row range.
        The k and v of qkv are columns of it, which a product reads through an offset. Offsets are in floats.
        """
        t = self.seq
        for b in range(self.batch):
            for c0 in range(0, t, ATTN_BLOCK):
                yield b, c0, min(c0 + ATTN_BLOCK, t)

    def _attn_fwd_gemm(self, cmd, a: Saved) -> None:
        d, t = self.dims, self.seq
        nh, h = d.n_heads, d.hidden
        hd, pitch, ldp = h // nh, h + 2 * (h // nh), _score_pitch(t)
        kcol, vcol = h, h + hd
        self._op(cmd, "copy_cols", [a.qkv, a.qp], M=self.m, K=h, lds=pitch, ldd=h)
        for b, c0, c1 in self._attn_blocks():
            tok, row = b * t, (b * t + c0) * nh
            self._nt(cmd, a.qkv, a.qp, a.p, (tok * pitch + kcol, (tok + c0) * h, row * ldp),
                     (c1 - c0) * nh, c1, hd, hd, pitch, ldp)
        cmd.barrier()
        self._op(cmd, "attn_softmax", [a.p], M=self.m, T=t, H=nh, hd=hd, ldp=ldp, blk=ATTN_BLOCK)
        for b, c0, c1 in self._attn_blocks():
            tok, row = b * t, (b * t + c0) * nh
            self._nx(cmd, a.p, a.qkv, a.y, (row * ldp, tok * pitch + vcol, (tok + c0) * h),
                     (c1 - c0) * nh, hd, c1, ldp, pitch, hd)
        cmd.barrier()

    def _attn_bw_gemm(self, cmd, a: Saved, dy: Buf, dqkv: Buf) -> None:
        """dy is [M, H * hd]. Writes every column of dqkv."""
        d, t = self.dims, self.seq
        nh, h = d.n_heads, d.hidden
        hd, pitch, ldp = h // nh, h + 2 * (h // nh), _score_pitch(t)
        kcol, vcol = h, h + hd
        for b, c0, c1 in self._attn_blocks():
            tok, row = b * t, (b * t + c0) * nh
            self._nt(cmd, a.qkv, dy, self.ds, (tok * pitch + vcol, (tok + c0) * h, row * ldp),
                     (c1 - c0) * nh, c1, hd, hd, pitch, ldp)
        cmd.barrier()
        self._op(cmd, "attn_softmax_bw", [a.p, self.ds], M=self.m, T=t, H=nh, hd=hd, ldp=ldp, blk=ATTN_BLOCK)
        for b, c0, c1 in self._attn_blocks():
            tok, row = b * t, (b * t + c0) * nh
            self._nx(cmd, self.ds, a.qkv, self.dq, (row * ldp, tok * pitch + kcol, (tok + c0) * h),
                     (c1 - c0) * nh, hd, c1, ldp, pitch, hd)
            # dK and dV of the keys c0..c1 take every later stacked row. The sum over the heads is the
            # reduction over those rows, which hold all heads of each token.
            self._nw(cmd, self.ds, a.qp, dqkv, (row * ldp + c0, (tok + c0) * h, (tok + c0) * pitch + kcol),
                     c1 - c0, hd, (t - c0) * nh, ldp, hd, pitch)
            self._nw(cmd, a.p, dy, dqkv, (row * ldp + c0, (tok + c0) * h, (tok + c0) * pitch + vcol),
                     c1 - c0, hd, (t - c0) * nh, ldp, hd, pitch)
        cmd.barrier()
        self._op(cmd, "copy_cols", [self.dq, dqkv], M=self.m, K=h, lds=h, ldd=pitch)

    def _record_forward(self, cmd) -> None:
        d, m, t = self.dims, self.m, self.seq
        h, f, v, nh = d.hidden, d.ffn, d.vocab_size, d.n_heads
        hd = h // nh
        q = h + 2 * hd
        p, xs = self.params, self.xs
        norm_dims = {"M": m, "K": h, "eps": d.eps}
        attn_dims = {"M": m, "T": t, "H": nh, "hd": hd, "ld": q, "ldy": h}
        rope_dims = {"M": m, "T": t, "heads": nh + 1, "hd": hd, "ld": q}
        flat = {"n": m * h, "a": 1.0}

        sched = _schedule(d)
        self._op(cmd, "embed_rows", [p["embed.weight"], self.tok, xs[0]], M=m, H=h, ldemb=h, ldx=h)
        pending_res: Buf | None = None
        for step_idx, block_idx, loop_idx, is_core_start in sched:
            a, n = self.saved[step_idx], f"blocks.{block_idx}."
            if d.loop_norm and is_core_start and loop_idx > 0:
                if pending_res is not None:
                    self._op(cmd, "axpy", [pending_res, xs[step_idx]], **flat)
                if d.loop_inject:
                    self._op(cmd, "axpy", [xs[d.n_prelude], xs[step_idx]], **flat)
                self._op(cmd, "copy_cols", [xs[step_idx], self.loop_x[loop_idx]], M=m, K=h, lds=h, ldd=h)
                self._op(cmd, "rmsnorm", [self.loop_x[loop_idx], p["loop_norm.weight"], xs[step_idx]], **norm_dims)
                self._op(cmd, "rmsnorm", [xs[step_idx], p[n + "n1.weight"], a.h1], **norm_dims)
            elif d.loop_inject and is_core_start and loop_idx > 0:
                if pending_res is not None:
                    self._op(cmd, "axpy", [pending_res, xs[step_idx]], **flat)
                self._op(cmd, "rmsnorm_res", [xs[d.n_prelude], xs[step_idx], p[n + "n1.weight"], a.h1], **norm_dims)
            elif pending_res is not None:
                self._op(cmd, "rmsnorm_res", [pending_res, xs[step_idx], p[n + "n1.weight"], a.h1], **norm_dims)
            else:
                self._op(cmd, "rmsnorm", [xs[step_idx], p[n + "n1.weight"], a.h1], **norm_dims)
            self._fwd(cmd, self._w(n + "attn.qkv.weight"), a.h1, a.qkv, q, h)
            self._op(cmd, "rope", [a.qkv, self.cos, self.sin], **rope_dims)
            if self.attn == "gemm":
                self._attn_fwd_gemm(cmd, a)
            else:
                self._op(cmd, "attn_fwd", [a.qkv, a.y, a.lse], **attn_dims)
            self._fwd(cmd, self._w(n + "attn.out.weight"), a.y, a.mid, h, h)
            self._op(cmd, "rmsnorm_res", [xs[step_idx], a.mid, p[n + "n2.weight"], a.h2], **norm_dims)
            self._fwd(cmd, self._w(n + "mlp.gate_up.weight"), a.h2, a.gu, 2 * f, h, f16out=self.fp16)
            self._op(cmd, "swiglu_f16" if self.fp16 else "swiglu", [a.gu, a.act], M=m, F=f, lda=2 * f, ldo=f)
            self._fwd(cmd, self._w(n + "mlp.down.weight"), a.act, xs[step_idx + 1], h, f, f16a=self.fp16)
            pending_res = a.mid
        self._op(cmd, "rmsnorm_res", [pending_res, xs[-1], p["norm.weight"], self.hf], **norm_dims)
        self._fwd(cmd, self._w("embed.weight"), self.hf, self.logits, v, h, f16out=self.fp16)
        self._op(cmd, "softmax_ce_f16" if self.fp16 else "softmax_ce", [self.logits, self.tgt, self.row_loss],
                 M=m, V=v, ldl=v, valid_v=d.valid_vocab, scale=1.0 if self.fp16 else 1.0 / m)

    def _record_eval(self):
        cmd = self.ctx.cmd().begin()
        self._record_forward(cmd)
        cmd.transfer_barrier(after=True)
        return cmd.end()

    def _record(self):
        d, m, t = self.dims, self.m, self.seq
        h, f, v, nh = d.hidden, d.ffn, d.vocab_size, d.n_heads
        hd = h // nh
        q = h + 2 * hd
        p, g, xs, cmd = self.params, self.grads, self.xs, self.ctx.cmd().begin()
        norm_dims = {"M": m, "K": h, "eps": d.eps}
        attn_dims = {"M": m, "T": t, "H": nh, "hd": hd, "ld": q, "ldy": h}
        rope_dims = {"M": m, "T": t, "heads": nh + 1, "hd": hd, "ld": q}
        flat = {"n": m * h, "a": 1.0}

        sched = _schedule(d)
        self._record_forward(cmd)

        # The logits now hold dlogits. The head's dW starts the embedding gradient.
        # In fp16, activation gradients stay unscaled (O(1)) through backward to avoid FP16 subnormal underflow;
        # parameter gradients are scaled by 1/m once at the end of the step.
        self._dw(cmd, self.logits, self.hf, g["embed.weight"], v, h, barrier=False, f16dy=self.fp16, scale=1.0)
        self._dx(cmd, self.logits, self._w("embed.weight"), self.dh, v, h, f16dy=self.fp16, scale=1.0)
        self._op(cmd, "rmsnorm_bw_dx", [xs[-1], p["norm.weight"], self.dh, self.dres, self.rinv], **norm_dims)
        self._op(cmd, "rmsnorm_bw_dg", [xs[-1], self.dh, self.rinv, g["norm.weight"]], M=m, K=h)
        p_end, core_end = d.n_prelude, d.n_layers - d.n_coda
        bptt_start = self.bptt_start
        seen_blocks: set[int] = set()
        for step_idx, block_idx, loop_idx, is_core_start in reversed(sched):
            if p_end <= block_idx < core_end and loop_idx < bptt_start:
                continue
            if bptt_start > 0 and block_idx < p_end and not d.loop_inject:
                continue
            a, n = self.saved[step_idx], f"blocks.{block_idx}."
            acc = block_idx in seen_blocks
            seen_blocks.add(block_idx)

            def dw(dy, x, name, out_dim, in_dim):
                self._dw(cmd, dy, x, g[name], out_dim, in_dim, barrier=False, accum=acc)

            def dg(x, dh_buf, name):
                if not acc:
                    self._op(cmd, "rmsnorm_bw_dg", [x, dh_buf, self.rinv, g[name]], barrier=False, M=m, K=h)
                else:
                    self._op(cmd, "rmsnorm_bw_dg", [x, dh_buf, self.rinv, self.dg_tmp], barrier=True, M=m, K=h)
                    self._op(cmd, "axpy", [self.dg_tmp, g[name]], barrier=False, n=h, a=1.0)

            # dres is the gradient of this block's output, dmid of the mid residual.
            self._dw(cmd, self.dres, a.act, g[n + "mlp.down.weight"], h, f, barrier=False, accum=acc, f16b=self.fp16)
            self._dx(cmd, self.dres, self._w(n + "mlp.down.weight"), self.dact, h, f, f16out=self.fp16)
            self._op(cmd, "swiglu_bw_f16" if self.fp16 else "swiglu_bw", [a.gu, self.dact, self.dgu],
                     M=m, F=f, lda=2 * f, ldo=f)
            self._dw(cmd, self.dgu, a.h2, g[n + "mlp.gate_up.weight"], 2 * f, h, barrier=False, accum=acc,
                     f16dy=self.fp16)
            self._dx(cmd, self.dgu, self._w(n + "mlp.gate_up.weight"), self.dh, 2 * f, h,
                     f16dy=self.fp16)
            self._op(cmd, "rmsnorm_bw_dx", [a.mid, p[n + "n2.weight"], self.dh, self.dmid, self.rinv], **norm_dims)
            dg(a.mid, self.dh, n + "n2.weight")
            self._op(cmd, "axpy", [self.dres, self.dmid], **flat)

            dw(self.dmid, a.y, n + "attn.out.weight", h, h)
            self._dx(cmd, self.dmid, self._w(n + "attn.out.weight"), self.dh, h, h)
            if self.attn == "gemm":
                self._attn_bw_gemm(cmd, a, self.dh, self.dqkv)
            else:
                self._op(cmd, "attn_bw_row", [a.qkv, self.dh, a.lse, self.c, self.dqkv], **attn_dims)
                self._op(cmd, "attn_bw_col", [a.qkv, self.dh, a.lse, self.c, self.dqkv], **attn_dims)
            self._op(cmd, "rope_inv", [self.dqkv, self.cos, self.sin], **rope_dims)
            dw(self.dqkv, a.h1, n + "attn.qkv.weight", q, h)
            self._dx(cmd, self.dqkv, self._w(n + "attn.qkv.weight"), self.dh, q, h)
            self._op(cmd, "rmsnorm_bw_dx", [xs[step_idx], p[n + "n1.weight"], self.dh, self.dres, self.rinv], **norm_dims)
            dg(xs[step_idx], self.dh, n + "n1.weight")
            self._op(cmd, "axpy", [self.dmid, self.dres], **flat)
            if d.loop_norm and is_core_start and loop_idx > 0:
                self._op(cmd, "rmsnorm_bw_dx",
                         [self.loop_x[loop_idx], p["loop_norm.weight"], self.dres, self.dh, self.rinv], **norm_dims)
                if loop_idx == d.n_loops - 1:
                    self._op(cmd, "rmsnorm_bw_dg",
                             [self.loop_x[loop_idx], self.dres, self.rinv, g["loop_norm.weight"]], M=m, K=h)
                else:
                    self._op(cmd, "rmsnorm_bw_dg",
                             [self.loop_x[loop_idx], self.dres, self.rinv, self.dg_tmp], M=m, K=h)
                    self._op(cmd, "axpy", [self.dg_tmp, g["loop_norm.weight"]], n=h, a=1.0)
                self._op(cmd, "copy_cols", [self.dh, self.dres], M=m, K=h, lds=h, ldd=h)
            if d.loop_inject and is_core_start:
                if loop_idx > 0:
                    if loop_idx == d.n_loops - 1:
                        self._op(cmd, "copy_cols", [self.dres, self.de], M=m, K=h, lds=h, ldd=h)
                    else:
                        self._op(cmd, "axpy", [self.dres, self.de], **flat)
                    if bptt_start > 0 and loop_idx == bptt_start:
                        self._op(cmd, "copy_cols", [self.de, self.dres], M=m, K=h, lds=h, ldd=h)
                elif d.n_loops > 1:
                    self._op(cmd, "axpy", [self.de, self.dres], **flat)
        if self.zeros_h is not None:
            self._op(cmd, "copy_cols", [self.zeros_h, g["loop_norm.weight"]], barrier=False, M=1, K=h, lds=h, ldd=h)
        if bptt_start == 0 or d.loop_inject:
            self._op(cmd, "embed_scatter", [self.dres, self.rows, self.ofs, g["embed.weight"]],
                     barrier=False, V=v, K=h, ldx=h, lde=h)
        if self.fp16:
            cmd.barrier()
            inv_m = 1.0 / m
            for name, shape in self.shapes.items():
                self._op(cmd, "scale", [g[name]], barrier=False, n=math.prod(shape), a=inv_m)
        cmd.transfer_barrier(after=True)
        return cmd.end()

    def set_params(self, params: dict[str, np.ndarray]) -> None:
        missing, extra = self.shapes.keys() - params.keys(), params.keys() - self.shapes.keys()
        if missing or extra:
            raise ValueError(f"parameters differ from the model: missing {sorted(missing)}, extra {sorted(extra)}")
        for name, w in params.items():
            if np.shape(w) != self.shapes[name]:
                raise ValueError(f"{name} is {np.shape(w)}, expected {self.shapes[name]}")
        for name, w in params.items():
            self.params[name].write(np.asarray(w, dtype=np.float32))

    def get_params(self) -> dict[str, np.ndarray]:
        return {n: self.params[n].read(np.float32, math.prod(s)).reshape(s) for n, s in self.shapes.items()}

    def _prepare_inputs(self, tokens: np.ndarray, targets: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        tokens = np.asarray(tokens)
        v = self.dims.vocab_size
        if targets is None:
            if tokens.shape != (self.batch, self.seq + 1) or tokens.dtype.kind not in "iu":
                raise ValueError(f"tokens must be an int array of shape {(self.batch, self.seq + 1)}, "
                                 f"got {tokens.dtype} {tokens.shape}")
            if tokens.min() < 0 or tokens.max() >= v:
                raise ValueError(f"token ids must be in 0..{v - 1}")
            return tokens[:, :-1].reshape(-1).astype(np.int32), tokens[:, 1:].reshape(-1).astype(np.int32)
        targets = np.asarray(targets)
        if tokens.shape != (self.batch, self.seq) or tokens.dtype.kind not in "iu":
            raise ValueError(f"tokens must be an int array of shape {(self.batch, self.seq)}, "
                             f"got {tokens.dtype} {tokens.shape}")
        if targets.shape != (self.batch, self.seq) or targets.dtype.kind not in "iu":
            raise ValueError(f"targets must be an int array of shape {(self.batch, self.seq)}, "
                             f"got {targets.dtype} {targets.shape}")
        if tokens.min() < 0 or tokens.max() >= v:
            raise ValueError(f"token ids must be in 0..{v - 1}")
        if targets.max() >= v:
            raise ValueError(f"target ids must be < {v}")
        return tokens.reshape(-1).astype(np.int32), targets.reshape(-1).astype(np.int32)

    def loss(self, tokens: np.ndarray, targets: np.ndarray | None = None, *, return_sum: bool = False) -> float:
        """Run forward + backward.

        When ``targets`` is None, ``tokens`` is int [batch, seq + 1] (inputs ``[:, :-1]``, targets ``[:, 1:]``).
        When ``targets`` is given, ``tokens`` and ``targets`` are int [batch, seq]; negative target entries
        are ignored (zero loss and zero gradient).
        """
        inp, tgt = self._prepare_inputs(tokens, targets)
        v = self.dims.vocab_size
        ofs = np.concatenate([[0], np.cumsum(np.bincount(inp, minlength=v))])
        self.tok.write(inp)
        self.tgt.write(tgt)
        self.rows.write(np.argsort(inp, kind="stable").astype(np.int32))
        self.ofs.write(ofs.astype(np.int32))
        self.cmd.submit()
        losses = self.row_loss.read(np.float32, self.m).astype(np.float64)
        return float(losses.sum() if return_sum else losses.mean())

    def eval_loss(self, tokens: np.ndarray, targets: np.ndarray | None = None, *,
                  return_sum: bool = False) -> float | tuple[float, int]:
        """Run forward + cross-entropy only (no backward pass, no gradient writes).

        Matches ``loss()`` input semantics. Returns ``(sum_nll, count)`` when ``return_sum=True``,
        else the mean loss over non-ignored (``tgt >= 0``) positions.
        """
        inp, tgt = self._prepare_inputs(tokens, targets)
        self.tok.write(inp)
        self.tgt.write(tgt)
        self.eval_cmd.submit()
        losses = self.row_loss.read(np.float32, self.m).astype(np.float64)
        total = float(losses.sum())
        count = int((tgt >= 0).sum())
        return (total, count) if return_sum else total / max(1, count)
