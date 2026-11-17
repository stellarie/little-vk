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
# gemm_fp.comp reads K in steps of 16 without a bounds check, and the vec4 loads need 4.
ALIGN = 16
MAX_HEAD_DIM = 128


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


class Saved(NamedTuple):
    """What the backward of one block reads."""
    h1: Buf
    qkv: Buf
    lse: Buf
    y: Buf
    mid: Buf
    h2: Buf
    gu: Buf
    act: Buf


def _validate(d: Dims, batch: int, seq: int) -> None:
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(what)

    need(batch >= 1, f"batch={batch} must be at least 1")
    need(1 <= seq <= d.ctx, f"seq={seq} must be in 1..ctx={d.ctx}")
    need(d.n_layers >= 1, f"n_layers={d.n_layers} must be at least 1")
    need(d.n_heads >= 1 and d.hidden % d.n_heads == 0, f"n_heads={d.n_heads} must divide hidden={d.hidden}")
    hd = d.hidden // d.n_heads
    need(hd % 2 == 0 and 2 <= hd <= MAX_HEAD_DIM, f"head_dim={hd} must be even and in 2..{MAX_HEAD_DIM}")
    for name, v in (("hidden", d.hidden), ("ffn", d.ffn), ("vocab_size", d.vocab_size),
                    ("qkv width", d.hidden + 2 * hd)):
        need(v > 0 and v % ALIGN == 0, f"{name}={v} must be a positive multiple of {ALIGN}")


def _shapes(d: Dims) -> dict[str, tuple]:
    h, hd = d.hidden, d.hidden // d.n_heads
    shapes = {"embed.weight": (d.vocab_size, h)}
    for i in range(d.n_layers):
        n = f"blocks.{i}."
        shapes |= {n + "n1.weight": (h,), n + "attn.qkv.weight": (h + 2 * hd, h), n + "attn.out.weight": (h, h),
                   n + "n2.weight": (h,), n + "mlp.gate_up.weight": (2 * d.ffn, h),
                   n + "mlp.down.weight": (h, d.ffn)}
    return shapes | {"norm.weight": (h,)}


class TrainStep:
    """`loss(tokens)` runs the step and leaves every parameter gradient in `grads`.

    `params` and `grads` map the torch state_dict names to float32 device buffers of `shapes`.
    The loss is the mean over the batch * seq rows. `cmd` is the recorded command buffer.
    """

    def __init__(self, ctx: Ctx, dims: Dims, batch: int, seq: int):
        _validate(dims, batch, seq)
        self.ctx, self.dims, self.batch, self.seq = ctx, dims, batch, seq
        self.m = batch * seq
        self.shapes = _shapes(dims)
        self.params = {n: self._floats(*s) for n, s in self.shapes.items()}
        self.grads = {n: self._floats(*s) for n, s in self.shapes.items()}
        self._alloc()
        self.cmd = self._record()

    def _floats(self, *shape: int) -> Buf:
        return self.ctx.buffer(4 * math.prod(shape))

    def _alloc(self) -> None:
        d, m = self.dims, self.m
        hd = d.hidden // d.n_heads
        # int32 ids take as many bytes as float32.
        self.tok, self.tgt, self.rows, self.ofs = (self._floats(n) for n in (m, m, m, d.vocab_size + 1))
        self.row_loss = self._floats(m)
        ang = np.arange(self.seq)[:, None] * d.rope_theta ** (-np.arange(0, hd, 2) / hd)[None, :]
        self.cos, self.sin = (self.ctx.upload(f(ang).astype(np.float32)) for f in (np.cos, np.sin))
        self.dummy = self.ctx.buffer(256)
        # xs[i] is the input of block i, and xs[-1] feeds the final norm.
        self.xs = [self._floats(m, d.hidden) for _ in range(d.n_layers + 1)]
        self.saved = [Saved(self._floats(m, d.hidden), self._floats(m, d.hidden + 2 * hd), self._floats(m, d.n_heads),
                            self._floats(m, d.hidden), self._floats(m, d.hidden), self._floats(m, d.hidden),
                            self._floats(m, 2 * d.ffn), self._floats(m, d.ffn))
                      for _ in range(d.n_layers)]
        self.hf = self._floats(m, d.hidden)
        self.logits = self._floats(m, d.vocab_size)
        # Gradient scratch, shared by every block. `dh` holds one gradient at a time: barriers order its uses.
        self.dres, self.dmid, self.dh = (self._floats(m, d.hidden) for _ in range(3))
        self.dact, self.dgu = self._floats(m, d.ffn), self._floats(m, 2 * d.ffn)
        self.dqkv = self._floats(m, d.hidden + 2 * hd)
        self.rinv, self.c = self._floats(m), self._floats(m, d.n_heads)

    def _op(self, cmd, op: str, bufs, **dims) -> None:
        record(cmd, op, bufs, dims)
        cmd.barrier()

    def _fwd(self, cmd, w: Buf, x: Buf, y: Buf, n: int, k: int) -> None:
        """y[m, n] = x[m, k] @ w[n, k].T"""
        bm, bn, _ = TILE
        cmd.dispatch(self.ctx.pipe(f"gemm_f32_{tile_name(TILE)}"), [w, x, y, *[self.dummy] * 3],
                     push("IIIIIIII", n, self.m, k // 16, k // 4, k // 4, n, 0, 0),
                     (ceil_div(n, bn), ceil_div(self.m, bm)))
        cmd.barrier()

    def _dx(self, cmd, dy: Buf, w: Buf, dx: Buf, n: int, k: int) -> None:
        """dx[m, k] = dy[m, n] @ w[n, k]"""
        bm, bn, _ = TILE
        cmd.dispatch(self.ctx.pipe(f"gemm_bw_dx_{tile_name(TILE)}"), [dy, w, dx],
                     push("IIIIIIII", self.m, k, n, ceil_div(n, 16), n // 4, k // 4, k, 0),
                     (ceil_div(k, bn), ceil_div(self.m, bm)))
        cmd.barrier()

    def _dw(self, cmd, dy: Buf, x: Buf, dw: Buf, n: int, k: int) -> None:
        """dw[n, k] = dy[m, n].T @ x[m, k]. Writes dw, does not add."""
        bm, bn, _ = TILE
        cmd.dispatch(self.ctx.pipe(f"gemm_bw_dw_{tile_name(TILE)}"), [dy, x, dw],
                     push("IIIIIIII", n, k, self.m, ceil_div(self.m, 16), n // 4, k // 4, k, 0),
                     (ceil_div(k, bn), ceil_div(n, bm)))
        cmd.barrier()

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

        self._op(cmd, "embed_rows", [p["embed.weight"], self.tok, xs[0]], M=m, H=h, ldemb=h, ldx=h)
        for i, a in enumerate(self.saved):
            n = f"blocks.{i}."
            self._op(cmd, "rmsnorm", [xs[i], p[n + "n1.weight"], a.h1], **norm_dims)
            self._fwd(cmd, p[n + "attn.qkv.weight"], a.h1, a.qkv, q, h)
            self._op(cmd, "rope", [a.qkv, self.cos, self.sin], **rope_dims)
            self._op(cmd, "attn_fwd", [a.qkv, a.y, a.lse], **attn_dims)
            self._fwd(cmd, p[n + "attn.out.weight"], a.y, a.mid, h, h)
            self._op(cmd, "axpy", [xs[i], a.mid], **flat)
            self._op(cmd, "rmsnorm", [a.mid, p[n + "n2.weight"], a.h2], **norm_dims)
            self._fwd(cmd, p[n + "mlp.gate_up.weight"], a.h2, a.gu, 2 * f, h)
            self._op(cmd, "swiglu", [a.gu, a.act], M=m, F=f, lda=2 * f, ldo=f)
            self._fwd(cmd, p[n + "mlp.down.weight"], a.act, xs[i + 1], h, f)
            self._op(cmd, "axpy", [a.mid, xs[i + 1]], **flat)
        self._op(cmd, "rmsnorm", [xs[-1], p["norm.weight"], self.hf], **norm_dims)
        self._fwd(cmd, p["embed.weight"], self.hf, self.logits, v, h)
        self._op(cmd, "softmax_ce", [self.logits, self.tgt, self.row_loss], M=m, V=v, ldl=v)

        # The logits now hold dlogits. The head's dW starts the embedding gradient.
        self._dw(cmd, self.logits, self.hf, g["embed.weight"], v, h)
        self._dx(cmd, self.logits, p["embed.weight"], self.dh, v, h)
        self._op(cmd, "rmsnorm_bw_dx", [xs[-1], p["norm.weight"], self.dh, self.dres, self.rinv], **norm_dims)
        self._op(cmd, "rmsnorm_bw_dg", [xs[-1], self.dh, self.rinv, g["norm.weight"]], M=m, K=h)
        for i in reversed(range(d.n_layers)):
            a, n = self.saved[i], f"blocks.{i}."
            # dres is the gradient of this block's output, dmid of the mid residual.
            self._dw(cmd, self.dres, a.act, g[n + "mlp.down.weight"], h, f)
            self._dx(cmd, self.dres, p[n + "mlp.down.weight"], self.dact, h, f)
            self._op(cmd, "swiglu_bw", [a.gu, self.dact, self.dgu], M=m, F=f, lda=2 * f, ldo=f)
            self._dw(cmd, self.dgu, a.h2, g[n + "mlp.gate_up.weight"], 2 * f, h)
            self._dx(cmd, self.dgu, p[n + "mlp.gate_up.weight"], self.dh, 2 * f, h)
            self._op(cmd, "rmsnorm_bw_dx", [a.mid, p[n + "n2.weight"], self.dh, self.dmid, self.rinv], **norm_dims)
            self._op(cmd, "rmsnorm_bw_dg", [a.mid, self.dh, self.rinv, g[n + "n2.weight"]], M=m, K=h)
            self._op(cmd, "axpy", [self.dres, self.dmid], **flat)

            self._dw(cmd, self.dmid, a.y, g[n + "attn.out.weight"], h, h)
            self._dx(cmd, self.dmid, p[n + "attn.out.weight"], self.dh, h, h)
            self._op(cmd, "attn_bw_row", [a.qkv, self.dh, a.lse, self.c, self.dqkv], **attn_dims)
            self._op(cmd, "attn_bw_col", [a.qkv, self.dh, a.lse, self.c, self.dqkv], **attn_dims)
            self._op(cmd, "rope_inv", [self.dqkv, self.cos, self.sin], **rope_dims)
            self._dw(cmd, self.dqkv, a.h1, g[n + "attn.qkv.weight"], q, h)
            self._dx(cmd, self.dqkv, p[n + "attn.qkv.weight"], self.dh, q, h)
            self._op(cmd, "rmsnorm_bw_dx", [xs[i], p[n + "n1.weight"], self.dh, self.dres, self.rinv], **norm_dims)
            self._op(cmd, "rmsnorm_bw_dg", [xs[i], self.dh, self.rinv, g[n + "n1.weight"]], M=m, K=h)
            self._op(cmd, "axpy", [self.dmid, self.dres], **flat)
        self._op(cmd, "embed_scatter", [self.dres, self.rows, self.ofs, g["embed.weight"]], V=v, K=h, ldx=h, lde=h)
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

    def loss(self, tokens: np.ndarray) -> float:
        """tokens is int [batch, seq + 1]: the inputs are tokens[:, :-1] and the targets tokens[:, 1:]."""
        tokens = np.asarray(tokens)
        if tokens.shape != (self.batch, self.seq + 1) or tokens.dtype.kind not in "iu":
            raise ValueError(f"tokens must be an int array of shape {(self.batch, self.seq + 1)}, "
                             f"got {tokens.dtype} {tokens.shape}")
        v = self.dims.vocab_size
        # The shaders do not check ids.
        if tokens.min() < 0 or tokens.max() >= v:
            raise ValueError(f"token ids must be in 0..{v - 1}")
        inp, tgt = tokens[:, :-1].reshape(-1).astype(np.int32), tokens[:, 1:].reshape(-1).astype(np.int32)
        ofs = np.concatenate([[0], np.cumsum(np.bincount(inp, minlength=v))])
        self.tok.write(inp)
        self.tgt.write(tgt)
        self.rows.write(np.argsort(inp, kind="stable").astype(np.int32))
        self.ofs.write(ofs.astype(np.int32))
        self.cmd.submit()
        return float(self.row_loss.read(np.float32, self.m).astype(np.float64).mean())
