"""Batch-1 decode of an littlest-shaped stack, recorded as GPU dispatches.

One token step, per layer:
  rmsnorm, qkv GEMV, attention over a static KV cache, o-proj GEMV (+residual),
  rmsnorm, gate/up GEMV, swiglu, down GEMV (+residual).
After the layers: final rmsnorm, lm-head GEMV, argmax. The next step starts
with an embedding gather that reads the argmax result, so a recorded token
step needs no host input.

For q8 and t2 the activation quantization is fused into rmsnorm, with one
extra quantize dispatch after attention and a fused swiglu-quantize.

Simplifications, stated so the numbers are not over-read: no RoPE, a static
KV cache of kv_len positions that does not grow, and random weights.
"""
from __future__ import annotations

import numpy as np

from . import pack as pk
from .host import Ctx, check_kv_len, push
from .kernels import F16, F32, QUANT_FORMATS, Q8, T2, Dense, ceil_div, kpad

EPS = 1e-5


class DecodeNet:
    def __init__(self, ctx: Ctx, fmt: str, layers: int = 6, hidden: int = 256, heads: int = 8,
                 ffn: int = 683, vocab: int = 8192, kv_len: int = 128, seed: int = 7,
                 cfg: dict | None = None):
        check_kv_len(kv_len)
        self.ctx, self.fmt, self.layers = ctx, fmt, layers
        self.hidden, self.heads, self.ffn, self.vocab, self.kv_len = hidden, heads, ffn, vocab, kv_len
        assert hidden == heads * 32
        rng = np.random.default_rng(seed)
        self.rng = rng
        cfg = cfg or {}
        q = fmt in QUANT_FORMATS
        self.q = q
        d = self.dummy = ctx.zeros(256)

        def w(n, k, scale=None):
            return (rng.standard_normal((n, k)) * (scale or 1.0 / np.sqrt(k))).astype(np.float32)

        self.emb = w(vocab, hidden, 0.5)
        self.h = ctx.zeros(hidden * 4)
        self.tok = ctx.upload(np.array([5], dtype=np.int32))
        self.tok_host = ctx.buffer(16, host=True)
        kp_h = kpad(fmt, hidden)
        kp_f = kpad(fmt, ffn)
        self.kp_h, self.kp_f = kp_h, kp_f
        # Normalized activations: fp32 for f32/f16, int8 plus scales for q8/t2.
        self.xn = ctx.zeros(kp_h * 4)
        self.xq1 = (ctx.zeros(kp_h), ctx.zeros(4), ctx.zeros(ceil_div(kp_h, 128) * 4))
        self.ao = ctx.zeros(kp_h * 4)
        self.xq_ao = (ctx.zeros(kp_h), ctx.zeros(4), ctx.zeros(ceil_div(kp_h, 128) * 4))
        self.act = ctx.zeros(kp_f * 4)
        self.xq_act = (ctx.zeros(kp_f), ctx.zeros(4), ctx.zeros(ceil_div(kp_f, 128) * 4))
        self.qkv_y = ctx.zeros(pk.pad_to(3 * hidden, 4) * 4)
        self.gu = ctx.zeros(pk.pad_to(2 * ffn, 4) * 4)
        self.logits = ctx.zeros(vocab * 4)
        self.g = []  # rmsnorm gains: (g1, g2) per layer, then final
        self.gains = []
        self.blocks = []
        self.kc, self.vc = [], []
        for _ in range(layers):
            gs = [rng.uniform(0.8, 1.2, hidden).astype(np.float32) for _ in range(2)]
            self.gains.append(gs)
            self.g.append([ctx.upload(a) for a in gs])
            kcache = (rng.standard_normal((kv_len, hidden)) * 0.8).astype(np.float32)
            vcache = (rng.standard_normal((kv_len, hidden)) * 0.8).astype(np.float32)
            self.kc.append(ctx.upload(kcache))
            self.vc.append(ctx.upload(vcache))
            self.blocks.append({"kc": kcache, "vc": vcache})
        self.gf = rng.uniform(0.8, 1.2, hidden).astype(np.float32)
        self.gf_buf = ctx.upload(self.gf)

        def dense(role, n, k, x_buf, y_buf, res=False, xq=None):
            variant, sg = cfg.get(role, ("auto", 0))
            return Dense(ctx, fmt, w(n, k), 1, variant=variant, subgroup=sg, res=res, x_buf=x_buf,
                         y_buf=y_buf, res_buf=y_buf if res else None, xq_bufs=xq)

        self.ops_w = []
        for _ in range(layers):
            blk = {
                "qkv": dense("qkv", 3 * hidden, hidden, self.xn, self.qkv_y, xq=self.xq1),
                "o": dense("o", hidden, hidden, self.ao, self.h, res=True, xq=self.xq_ao),
                "up": dense("up", 2 * ffn, hidden, self.xn, self.gu, xq=self.xq1),
                "down": dense("down", hidden, ffn, self.act, self.h, res=True, xq=self.xq_act),
            }
            self.ops_w.append(blk)
        self.lm = dense("lm", vocab, hidden, self.xn, self.logits, xq=self.xq1)
        self.cfg = cfg
        self.build_ops()

    # -- ops: each is (layer, name, fn). fn(cmd) emits one barrier then dispatch(es) ----------
    def _rms(self, gbuf):
        ctx, kq, kpq = self.ctx, self.hidden // 4, self.kp_h // 4
        if self.q:
            pipe = ctx.pipe("rmsnorm_q")
            xq, xs, xsum = self.xq1
            bufs = [self.h, gbuf, self.dummy, xq, xs, xsum]
        else:
            pipe = ctx.pipe("rmsnorm")
            bufs = [self.h, gbuf, self.xn, self.dummy, self.dummy, self.dummy]
        pc = push("IfII", kq, EPS, kpq, 0)

        def fn(cmd):
            cmd.barrier()
            cmd.dispatch(pipe, bufs, pc, (1,))
        return fn

    def _dense(self, op: Dense):
        def fn(cmd):
            cmd.barrier()
            op.record(cmd, 0, barrier=False, quant=False)
        return fn

    def _attn(self, layer):
        pipe = self.ctx.pipe("attn_decode")
        pc = push("IIfI", self.kv_len, self.heads, 1.0 / np.sqrt(32.0), 0)
        bufs = [self.qkv_y, self.kc[layer], self.vc[layer], self.ao]

        def fn(cmd):
            cmd.barrier()
            cmd.dispatch(pipe, bufs, pc, (self.heads,))
        return fn

    def _quant(self, src, dst, kp, kvalid, name="quant_rows", lda=None, up_off=0):
        pipe = self.ctx.pipe(name)
        xq, xs, xsum = dst
        pc = push("IIII", kp, kvalid, lda or kp, up_off)

        def fn(cmd):
            cmd.barrier()
            cmd.dispatch(pipe, [src, self.dummy, xq, xs, xsum], pc, (1,))
        return fn

    def _swiglu(self):
        pipe = self.ctx.pipe("act_swiglu")
        ldgu = pk.pad_to(2 * self.ffn, 4)
        pc = push("IIIII", self.ffn, self.kp_f, ldgu, self.ffn, self.kp_f)

        def fn(cmd):
            cmd.barrier()
            cmd.dispatch(pipe, [self.gu, self.act], pc, (ceil_div(self.kp_f, 64), 1))
        return fn

    def build_ops(self):
        ctx = self.ctx
        ops = []
        pe = ctx.pipe("embed_gather")
        pc_e = push("II", self.hidden, self.hidden)

        def embed(cmd):
            cmd.barrier()
            cmd.dispatch(pe, [self.emb_buf, self.tok, self.h], pc_e, (ceil_div(self.hidden, 64),))
        self.emb_buf = ctx.upload(self.emb)
        ops.append((-1, "embed", embed))
        ldgu = pk.pad_to(2 * self.ffn, 4)
        for l in range(self.layers):
            b = self.ops_w[l]
            ops.append((l, "rms1", self._rms(self.g[l][0])))
            ops.append((l, "qkv", self._dense(b["qkv"])))
            ops.append((l, "attn", self._attn(l)))
            if self.q:
                ops.append((l, "quant_ao", self._quant(self.ao, self.xq_ao, self.kp_h, self.hidden)))
            ops.append((l, "o_proj", self._dense(b["o"])))
            ops.append((l, "rms2", self._rms(self.g[l][1])))
            ops.append((l, "gate_up", self._dense(b["up"])))
            if self.q:
                ops.append((l, "swiglu_quant", self._quant(self.gu, self.xq_act, self.kp_f, self.ffn,
                                                           "quant_rows_swiglu", ldgu, self.ffn)))
            else:
                ops.append((l, "swiglu", self._swiglu()))
            ops.append((l, "down", self._dense(b["down"])))
        self.gf_dev = self.gf_buf
        ops.append((self.layers, "rms_final", self._rms(self.gf_dev)))
        ops.append((self.layers, "lm_head", self._dense(self.lm)))
        pa = ctx.pipe("argmax")
        pc_a = push("I", self.vocab)

        def argmax(cmd):
            cmd.barrier()
            cmd.dispatch(pa, [self.logits, self.tok], pc_a, (1,))
        ops.append((self.layers, "argmax", argmax))
        self.ops = ops

    # -- command buffers ----------------------------------------------------------------------------
    def _cmd(self, ops, readback=False, simultaneous=False):
        cmd = self.ctx.cmd().begin(simultaneous)
        for _, _, fn in ops:
            fn(cmd)
        if readback:
            cmd.copy_to_host(self.tok, self.tok_host, 4)
        cmd.end()
        return cmd

    def token_cmd(self, tokens: int = 1, readback: bool = True, simultaneous: bool = False):
        """One command buffer that decodes `tokens` steps back to back."""
        cmd = self.ctx.cmd().begin(simultaneous)
        for _ in range(tokens):
            for _, _, fn in self.ops:
                fn(cmd)
        if readback:
            cmd.copy_to_host(self.tok, self.tok_host, 4)
        cmd.end()
        return cmd

    def op_cmds(self, simultaneous: bool = False):
        """One command buffer per op: the eager, one-launch-per-op pattern."""
        return [self._cmd([op], simultaneous=simultaneous) for op in self.ops]

    def layer_cmds(self, simultaneous: bool = False):
        """One command buffer per layer, plus embed and head groups."""
        groups: dict[int, list] = {}
        for op in self.ops:
            groups.setdefault(op[0], []).append(op)
        return [self._cmd(groups[k], simultaneous=simultaneous) for k in sorted(groups)]

    @property
    def n_ops(self) -> int:
        return len(self.ops)

    def n_dispatches(self) -> int:
        cmd = self.token_cmd(1, readback=False)
        return cmd.n_dispatch

    # -- state and reference ------------------------------------------------------------------------
    def reset(self, token: int = 5):
        self.tok.write(np.array([token], dtype=np.int32))

    def reference(self, token: int):
        """numpy fp32 step on the weights the GPU holds. Returns (logits, next token)."""
        def rms(x, g):
            return x / np.sqrt(np.mean(x.astype(np.float64) ** 2) + EPS) * g

        x = self.emb[token].astype(np.float64)
        for l in range(self.layers):
            b = self.ops_w[l]
            g1, g2 = self.gains[l]
            qkv = b["qkv"].W.deq[0].astype(np.float64) @ rms(x, g1)
            q = qkv[: self.hidden].reshape(self.heads, 32)
            kc = self.blocks[l]["kc"].reshape(self.kv_len, self.heads, 32).astype(np.float64)
            vc = self.blocks[l]["vc"].reshape(self.kv_len, self.heads, 32).astype(np.float64)
            ao = np.zeros((self.heads, 32))
            for hh in range(self.heads):
                s = kc[:, hh] @ q[hh] / np.sqrt(32.0)
                p = np.exp(s - s.max())
                p /= p.sum()
                ao[hh] = p @ vc[:, hh]
            x = x + b["o"].W.deq[0].astype(np.float64) @ ao.reshape(-1)
            gu = b["up"].W.deq[0].astype(np.float64) @ rms(x, g2)
            act = pk.silu(gu[: self.ffn]) * gu[self.ffn: 2 * self.ffn]
            x = x + b["down"].W.deq[0].astype(np.float64) @ act
        logits = self.lm.W.deq[0].astype(np.float64) @ rms(x, self.gf)
        return logits.astype(np.float32), int(np.argmax(logits))

    def run_once(self, token: int):
        """Run one step on the GPU. Returns (logits, next token)."""
        self.reset(token)
        cmd = self.token_cmd(1, readback=False)
        cmd.submit()
        logits = self.logits.read(np.float32, self.vocab)
        nxt = int(self.tok.read(np.int32, 1)[0])
        return logits, nxt
