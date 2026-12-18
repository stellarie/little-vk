"""Training ops (little_vk.trainops) against float64 numpy references.

C1.1: the device output matches the reference. C1.2: nothing outside the logical shape is
written. C1.3: each reference backward is the derivative of its forward. Every op runs on
shape classes: aligned, last tile partial, one row, T = 1, and a larger T.
"""
from functools import partial
from typing import NamedTuple

import numpy as np
import pytest

import ref_ops as ref
from little_vk import trainops
from little_vk.kernels import rms_rel_err

BOUND = 1e-5
FD_STEP = 1e-6
FD_BOUND = 1e-6
# Filler for padding and for outputs: an op that writes outside its shape changes it.
SENT = np.float32(-7.5)


class Slot(NamedTuple):
    """One device buffer. An output has the reference in `want` for the `region` of `init`."""
    init: np.ndarray
    want: np.ndarray | None = None
    region: tuple | None = None
    reduce: bool = False


def framed(a, shape, dtype=np.float32):
    full = np.full(shape, SENT, dtype)
    full[tuple(slice(0, n) for n in a.shape)] = a
    return full


def inp(a, shape=None, dtype=np.float32):
    return Slot(framed(a, shape or a.shape, dtype))


def out(want, shape, start=None, region=None, reduce=False):
    """An output inside a larger buffer. `start` is the logical content of an in-place buffer."""
    init = np.full(shape, SENT, np.float32) if start is None else framed(start, shape)
    return Slot(init, want, region or tuple(slice(0, n) for n in want.shape), reduce)


def run_op(ctx, op, dims, slots):
    with ctx.scope():
        bufs = [ctx.upload(s.init) for s in slots]
        cmd = ctx.cmd().begin()
        trainops.record(cmd, op, bufs, dims)
        cmd.end().submit()
        return [b.read(s.init.dtype, s.init.size).reshape(s.init.shape) for b, s in zip(bufs, slots)]


def rel_err(got, want):
    if not np.any(want):  # an all-zero reference has no scale: compare against unit
        return float(np.abs(got).max())
    return rms_rel_err(got, want)


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def axpy_case(rng, n):
    x, y = f32(rng.standard_normal(n)), f32(rng.standard_normal(n))
    want = ref.axpy(0.37, x.astype(np.float64), y.astype(np.float64))
    return {"n": n, "a": 0.37}, [inp(x, (n + 5,)), out(want, (n + 5,), start=y)]


def embed_rows_case(rng, m, h, v, pad):
    emb = f32(rng.standard_normal((v, h)))
    tok = rng.integers(0, v, m).astype(np.int32)
    want = ref.embed_rows(emb.astype(np.float64), tok)
    dims = {"M": m, "H": h, "ldemb": h + pad, "ldx": h + pad}
    return dims, [inp(emb, (v, h + pad)), inp(tok, dtype=np.int32), out(want, (m + 2, h + pad))]


def embed_scatter_case(rng, m, k, v, pad, used):
    """`used` token ids repeat over m rows. rows and ofs are the host's sorted index."""
    dx, de = f32(rng.standard_normal((m, k))), f32(rng.standard_normal((v, k)))
    tok = rng.integers(0, used, m)
    rows = np.argsort(tok, kind="stable").astype(np.int32)
    ofs = np.concatenate([[0], np.cumsum(np.bincount(tok, minlength=v))]).astype(np.int32)
    want = ref.embed_scatter(de.astype(np.float64), dx.astype(np.float64), tok)
    dims = {"V": v, "K": k, "ldx": k + pad, "lde": k + pad}
    return dims, [inp(dx, (m, k + pad)), inp(rows, dtype=np.int32), inp(ofs, dtype=np.int32),
                  out(want, (v + 2, k + pad), start=de)]


EPS = 1e-5


def rmsnorm_case(rng, m, k):
    x, g = f32(rng.standard_normal((m, k))), f32(1 + 0.3 * rng.standard_normal(k))
    want = ref.rmsnorm(x.astype(np.float64), g.astype(np.float64), EPS)
    return {"M": m, "K": k, "eps": EPS}, [inp(x), inp(g), out(want, (m + 2, k))]


def rmsnorm_res_case(rng, m, k):
    x, res = f32(rng.standard_normal((m, k))), f32(rng.standard_normal((m, k)))
    g = f32(1 + 0.3 * rng.standard_normal(k))
    want_res = x.astype(np.float64) + res.astype(np.float64)
    want_out = ref.rmsnorm(want_res, g.astype(np.float64), EPS)
    return {"M": m, "K": k, "eps": EPS}, [inp(x), out(want_res, (m + 2, k), start=res), inp(g), out(want_out, (m + 2, k))]


def rmsnorm_bw_dx_case(rng, m, k):
    x, dy = f32(rng.standard_normal((m, k))), f32(rng.standard_normal((m, k)))
    g = f32(1 + 0.3 * rng.standard_normal(k))
    x64 = x.astype(np.float64)
    dx, _ = ref.rmsnorm_bw(x64, g.astype(np.float64), dy.astype(np.float64), EPS)
    return {"M": m, "K": k, "eps": EPS}, [inp(x), inp(g), inp(dy), out(dx, (m + 2, k)),
                                          out(ref.rmsnorm_rinv(x64, EPS), (m + 3,))]


def rmsnorm_bw_dg_case(rng, m, k):
    x, dy = f32(rng.standard_normal((m, k))), f32(rng.standard_normal((m, k)))
    x64 = x.astype(np.float64)
    r = f32(ref.rmsnorm_rinv(x64, EPS))
    _, dg = ref.rmsnorm_bw(x64, np.ones(k), dy.astype(np.float64), EPS)
    return {"M": m, "K": k}, [inp(x), inp(dy), inp(r), out(dg, (k + 3,))]


def rope_tables(t, hd):
    ang = np.arange(t)[:, None] * 10000.0 ** (-np.arange(0, hd, 2) / hd)[None, :]
    return f32(np.cos(ang)), f32(np.sin(ang))


def rope_case(rng, b, t, h, hd, pad, inverse=False):
    """q has h heads and k one head, so h + 1 heads rotate and v stays."""
    m, width = b * t, (h + 2) * hd
    qkv = f32(rng.standard_normal((m, width)))
    cos, sin = rope_tables(t, hd)
    want = ref.rope(qkv.astype(np.float64), cos.astype(np.float64), sin.astype(np.float64), h + 1, hd, inverse)
    dims = {"M": m, "T": t, "heads": h + 1, "hd": hd, "ld": width + pad}
    return dims, [out(want[:, :(h + 1) * hd], (m + 2, width + pad), start=qkv), inp(cos), inp(sin)]


def attn_inputs(rng, b, t, h, hd, pad):
    m = b * t
    qkv, dy = f32(rng.standard_normal((m, (h + 2) * hd))), f32(rng.standard_normal((m, h * hd)))
    dims = {"M": m, "T": t, "H": h, "hd": hd, "ld": (h + 2) * hd + pad, "ldy": h * hd + pad}
    return m, qkv, dy, dims


def attn_fwd_case(rng, b, t, h, hd, pad):
    m, qkv, _, dims = attn_inputs(rng, b, t, h, hd, pad)
    y, lse = ref.attn(qkv.astype(np.float64), t, h, hd)
    return dims, [inp(qkv, (m, dims["ld"])), out(y, (m + 2, dims["ldy"])), out(lse, (m + 2, h))]


def attn_bw_case(rng, b, t, h, hd, pad, part):
    """The row pass writes c and the q columns of dqkv; the column pass writes the k and v columns."""
    m, qkv, dy, dims = attn_inputs(rng, b, t, h, hd, pad)
    qkv64 = qkv.astype(np.float64)
    lse = f32(ref.attn(qkv64, t, h, hd)[1])
    dqkv, c = ref.attn_bw(qkv64, dy.astype(np.float64), t, h, hd)
    ins = [inp(qkv, (m, dims["ld"])), inp(dy, (m, dims["ldy"])), inp(lse)]
    if part == "row":
        return dims, ins + [out(c, (m + 2, h)), out(dqkv[:, :h * hd], (m + 2, dims["ld"]))]
    cols = (slice(0, m), slice(h * hd, (h + 2) * hd))
    return dims, ins + [inp(f32(c)), out(dqkv[:, h * hd:], (m + 2, dims["ld"]), region=cols)]


def attn_softmax_case(rng, b, t, h, hd, pad, blk=None):
    """The scores of stacked rows m * h + head become probabilities in place. Entries past the diagonal
    and inside the row's block of blk tokens become 0, the others stay."""
    m, blk = b * t, blk or t
    s = f32(3 * rng.standard_normal((m * h, t)))
    want = ref.attn_softmax(s.astype(np.float64), t, h, hd, blk)
    dims = {"M": m, "T": t, "H": h, "hd": hd, "ldp": t + pad, "blk": blk}
    return dims, [out(want, (m * h + 2, t + pad), start=s)]


def attn_softmax_bw_case(rng, b, t, h, hd, pad, blk=None):
    m, blk = b * t, blk or t
    p = f32(ref.attn_softmax(3 * rng.standard_normal((m * h, t)), t, h, hd, t))
    g = f32(rng.standard_normal((m * h, t)))
    want = ref.attn_softmax_bw(p.astype(np.float64), g.astype(np.float64), t, h, hd, blk)
    dims = {"M": m, "T": t, "H": h, "hd": hd, "ldp": t + pad, "blk": blk}
    return dims, [inp(p, (m * h, t + pad)), out(want, (m * h + 2, t + pad), start=g)]


def copy_cols_case(rng, m, k, spad, dpad):
    src = f32(rng.standard_normal((m, k + spad)))
    return {"M": m, "K": k, "lds": k + spad, "ldd": k + dpad}, [
        inp(src), out(ref.copy_cols(src, k), (m + 2, k + dpad))]


def swiglu_case(rng, m, f, pad, backward=False):
    gu = f32(2 * rng.standard_normal((m, 2 * f)))
    dout = f32(rng.standard_normal((m, f)))
    dims = {"M": m, "F": f, "lda": 2 * f + pad, "ldo": f + pad}
    ins = [inp(gu, (m, 2 * f + pad))]
    if backward:
        want = ref.swiglu_bw(gu.astype(np.float64), dout.astype(np.float64), f)
        return dims, ins + [inp(dout, (m, f + pad)), out(want, (m + 2, 2 * f + pad))]
    return dims, ins + [out(ref.swiglu(gu.astype(np.float64), f), (m + 2, f + pad))]


def softmax_ce_case(rng, m, v, pad):
    logits = f32(3 * rng.standard_normal((m, v)))
    tgt = rng.integers(0, v, m).astype(np.int32)
    loss, dlogits = ref.softmax_ce(logits.astype(np.float64), tgt)
    return {"M": m, "V": v, "ldl": v + pad}, [out(dlogits, (m + 2, v + pad), start=logits),
                                              inp(tgt, dtype=np.int32), out(loss, (m + 3,))]


def sumsq_case(rng, n):
    """The host adds the partial sums, so the device sum of the partials is the reference."""
    x = f32(rng.standard_normal(n))
    groups = trainops.sumsq_groups(n)
    want = np.array(ref.sumsq(x.astype(np.float64)))
    return {"n": n}, [inp(x, (n + 5,)), out(want, (groups + 3,), region=(slice(0, groups),), reduce=True)]


def adamw_case(rng, n, wd, b2):
    """The state of step 3 with clip scale 0.7; wd = 0 is the group without decay."""
    p, g = f32(0.05 * rng.standard_normal(n)), f32(0.01 * rng.standard_normal(n))
    m, v = f32(0.01 * rng.standard_normal(n)), f32(1e-4 * rng.random(n))
    hyper = {"lr": 1e-3, "wd": wd, "scale": 0.7, "b1": 0.9, "b2": b2, "c1": 1 - 0.9 ** 3, "c2": 1 - b2 ** 3,
             "eps": 1e-8}
    want = ref.adamw(*(a.astype(np.float64) for a in (p, g, m, v)), **hyper)
    shape = (n + 5,)
    return {"n": n, **hyper}, [out(want[0], shape, start=p), inp(g, shape), out(want[1], shape, start=m),
                               out(want[2], shape, start=v)]


ROPE_CLASSES = {
    "aligned": dict(b=2, t=16, h=4, hd=32, pad=0), "partial": dict(b=2, t=5, h=3, hd=8, pad=3),
    "one_row": dict(b=1, t=1, h=2, hd=4, pad=0), "t1": dict(b=3, t=1, h=2, hd=16, pad=2),
    "large_t": dict(b=1, t=300, h=2, hd=16, pad=0)}

ATTN_CLASSES = {
    "aligned": dict(b=2, t=16, h=4, hd=32, pad=0), "partial": dict(b=2, t=37, h=3, hd=12, pad=3),
    "one_row": dict(b=1, t=1, h=1, hd=8, pad=0), "t1": dict(b=3, t=1, h=2, hd=16, pad=2),
    "large_t": dict(b=1, t=300, h=2, hd=16, pad=0), "widest_head": dict(b=1, t=8, h=2, hd=128, pad=0)}

# blk is the block of tokens whose rows end at the block boundary: a row writes up to there, not to T.
ROWS_CLASSES = ATTN_CLASSES | {
    "blocked": dict(b=2, t=37, h=3, hd=12, pad=3, blk=8), "block_of_one": dict(b=1, t=9, h=2, hd=8, pad=0, blk=1),
    "block_past_t": dict(b=2, t=5, h=2, hd=8, pad=1, blk=64),
    "large_blocked": dict(b=1, t=300, h=2, hd=16, pad=0, blk=64)}

SWIGLU_CLASSES = {
    "aligned": dict(m=8, f=128, pad=0), "partial": dict(m=5, f=100, pad=3), "one_row": dict(m=1, f=33, pad=0),
    "large": dict(m=300, f=170, pad=4)}

# (op, builder, {shape class: builder arguments}). The T = 1 and larger-T classes apply to
# the ops that see a sequence; the other ops get a larger row count instead.
CASES = [
    ("axpy", axpy_case, {"aligned": dict(n=1024), "partial": dict(n=1000), "one_row": dict(n=1),
                         "large": dict(n=100003)}),
    ("embed_rows", embed_rows_case, {
        "aligned": dict(m=16, h=64, v=100, pad=0), "partial": dict(m=7, h=100, v=50, pad=3),
        "one_row": dict(m=1, h=33, v=10, pad=0), "large": dict(m=300, h=130, v=400, pad=6)}),
    ("embed_scatter", embed_scatter_case, {
        "aligned": dict(m=64, k=64, v=100, pad=0, used=20), "partial": dict(m=33, k=100, v=40, pad=3, used=9),
        "one_row": dict(m=1, k=33, v=10, pad=0, used=10), "large": dict(m=700, k=130, v=300, pad=6, used=50),
        "all_same": dict(m=50, k=64, v=10, pad=0, used=1)}),
    ("rmsnorm", rmsnorm_case, {
        "aligned": dict(m=8, k=256), "partial": dict(m=5, k=300), "one_row": dict(m=1, k=36),
        "large": dict(m=300, k=1028)}),
    ("rmsnorm_res", rmsnorm_res_case, {
        "aligned": dict(m=8, k=256), "partial": dict(m=5, k=300), "one_row": dict(m=1, k=36),
        "large": dict(m=300, k=1028)}),
    ("rmsnorm_bw_dx", rmsnorm_bw_dx_case, {
        "aligned": dict(m=8, k=256), "partial": dict(m=5, k=300), "one_row": dict(m=1, k=36),
        "large": dict(m=300, k=1028)}),
    ("rmsnorm_bw_dg", rmsnorm_bw_dg_case, {
        "aligned": dict(m=64, k=64), "partial": dict(m=37, k=35), "one_row": dict(m=1, k=36),
        "large": dict(m=2000, k=100)}),
    ("rope", rope_case, ROPE_CLASSES),
    ("rope_inv", partial(rope_case, inverse=True), ROPE_CLASSES),
    ("attn_fwd", attn_fwd_case, ATTN_CLASSES),
    ("attn_bw_row", partial(attn_bw_case, part="row"), ATTN_CLASSES),
    ("attn_bw_col", partial(attn_bw_case, part="col"), ATTN_CLASSES),
    ("attn_softmax", attn_softmax_case, ROWS_CLASSES),
    ("attn_softmax_bw", attn_softmax_bw_case, ROWS_CLASSES),
    ("copy_cols", copy_cols_case, {
        "aligned": dict(m=8, k=64, spad=32, dpad=0), "partial": dict(m=5, k=100, spad=3, dpad=7),
        "one_row": dict(m=1, k=33, spad=0, dpad=0), "large": dict(m=300, k=130, spad=64, dpad=0)}),
    ("swiglu", swiglu_case, SWIGLU_CLASSES),
    ("swiglu_bw", partial(swiglu_case, backward=True), SWIGLU_CLASSES),
    ("softmax_ce", softmax_ce_case, {
        "aligned": dict(m=8, v=128, pad=0), "partial": dict(m=5, v=100, pad=3), "one_row": dict(m=1, v=33, pad=0),
        "large": dict(m=40, v=1000, pad=2), "wide_vocab": dict(m=4, v=8192, pad=0)}),
    ("sumsq", sumsq_case, {"aligned": dict(n=1024), "partial": dict(n=1000), "one_row": dict(n=1),
                           "large": dict(n=1000003)}),
    ("adamw", adamw_case, {
        "aligned": dict(n=1024, wd=0.1, b2=0.95), "partial": dict(n=1000, wd=0.0, b2=0.95),
        "one_row": dict(n=1, wd=0.1, b2=0.95), "large": dict(n=100003, wd=0.1, b2=0.999)}),
]
PARAMS = [pytest.param(op, build, args, id=f"{op}-{cls}")
          for op, build, classes in CASES for cls, args in classes.items()]


def finite_difference(f, x, w):
    """Central differences of L(x) = sum(w * f(x)) in every element of x."""
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        up, dn = x.copy(), x.copy()
        up[i] += FD_STEP
        dn[i] -= FD_STEP
        g[i] = (np.sum(w * f(up)) - np.sum(w * f(dn))) / (2 * FD_STEP)
    return g


def assert_grad(got, want, what):
    err = np.sqrt(np.mean((got - want) ** 2)) / np.sqrt(np.mean(want ** 2))
    assert err <= FD_BOUND, f"{what} rms relative error {err:.2e}"


def test_c1_3_reference_matches_finite_difference():
    rng = np.random.default_rng(20261117)
    m, k = 6, 8
    x, g, dy = rng.standard_normal((m, k)), rng.standard_normal(k), rng.standard_normal((m, k))
    dx, dg = ref.rmsnorm_bw(x, g, dy, 1e-5)
    assert_grad(dx, finite_difference(lambda a: ref.rmsnorm(a, g, 1e-5), x, dy), "rmsnorm dx")
    assert_grad(dg, finite_difference(lambda a: ref.rmsnorm(x, a, 1e-5), g, dy), "rmsnorm dg")

    hd, heads, t = 4, 3, 5
    cos, sin = rng.standard_normal((t, hd // 2)), rng.standard_normal((t, hd // 2))
    cos, sin = np.cos(cos), np.sin(sin)
    x, dy = rng.standard_normal((10, 16)), rng.standard_normal((10, 16))
    dx = ref.rope(dy, cos, sin, heads, hd, inverse=True)
    assert_grad(dx, finite_difference(lambda a: ref.rope(a, cos, sin, heads, hd), x, dy), "rope dx")

    b, t, h, hd = 2, 5, 3, 4
    qkv, dy = rng.standard_normal((b * t, (h + 2) * hd)), rng.standard_normal((b * t, h * hd))
    dqkv, _ = ref.attn_bw(qkv, dy, t, h, hd)
    assert_grad(dqkv, finite_difference(lambda a: ref.attn(a, t, h, hd)[0], qkv, dy), "attn dqkv")

    f = 5
    gu, dout = rng.standard_normal((m, 2 * f)), rng.standard_normal((m, f))
    assert_grad(ref.swiglu_bw(gu, dout, f), finite_difference(lambda a: ref.swiglu(a, f), gu, dout), "swiglu dgu")

    logits, tgt = rng.standard_normal((m, k)), rng.integers(0, k, m)
    dlogits = ref.softmax_ce(logits, tgt)[1]
    assert_grad(dlogits, finite_difference(lambda a: ref.softmax_ce(a, tgt)[0].mean(keepdims=True), logits,
                                           np.ones(1)), "softmax_ce dlogits")

    emb, tok, dx = rng.standard_normal((7, k)), np.array([3, 1, 3, 3, 0, 6]), rng.standard_normal((m, k))
    de = ref.embed_scatter(np.zeros_like(emb), dx, tok)
    assert_grad(de, finite_difference(lambda a: ref.embed_rows(a, tok), emb, dx), "embed de")


def test_gemm_attention_decomposition_matches_fused_reference():
    """The matrix products and row passes of the GEMM attention give ref.attn and ref.attn_bw. A block of
    blk tokens uses only the keys up to its end, the head sum of dK and dV is the reduction over the stacked
    rows (t, head), and the products never read an entry that the row passes leave alone (they are NaN)."""
    rng = np.random.default_rng(20261117)
    b, t, h, hd, blk = 2, 11, 3, 4, 4
    m = b * t
    qkv, dy = rng.standard_normal((m, (h + 2) * hd)), rng.standard_normal((m, h * hd))
    want_y, _ = ref.attn(qkv, t, h, hd)
    want_dqkv, _ = ref.attn_bw(qkv, dy, t, h, hd)
    qp, k, v = (qkv[:, :h * hd].reshape(b, t * h, hd), qkv[:, h * hd:(h + 1) * hd].reshape(b, t, hd),
                qkv[:, (h + 1) * hd:].reshape(b, t, hd))
    dyp = dy.reshape(b, t * h, hd)
    y, dq, dk, dv = (np.zeros((b, t * h, hd)), np.zeros((b, t * h, hd)), np.zeros((b, t, hd)), np.zeros((b, t, hd)))
    for i in range(b):
        s, g = np.full((t * h, t), np.nan), np.full((t * h, t), np.nan)
        blocks = [(c0 * h, min(c0 + blk, t) * h, min(c0 + blk, t)) for c0 in range(0, t, blk)]
        for r0, r1, end in blocks:
            s[r0:r1, :end] = qp[i, r0:r1] @ k[i, :end].T
        p = ref.attn_softmax(s, t, h, hd, blk)
        for r0, r1, end in blocks:
            y[i, r0:r1] = p[r0:r1, :end] @ v[i, :end]
            g[r0:r1, :end] = dyp[i, r0:r1] @ v[i, :end].T
        ds = ref.attn_softmax_bw(p, g, t, h, hd, blk)
        for r0, r1, end in blocks:
            dq[i, r0:r1] = ds[r0:r1, :end] @ k[i, :end]
            dk[i, r0 // h:end] = ds[r0:, r0 // h:end].T @ qp[i, r0:]
            dv[i, r0 // h:end] = p[r0:, r0 // h:end].T @ dyp[i, r0:]
    np.testing.assert_allclose(y.reshape(m, h * hd), want_y, atol=1e-12)
    got = np.concatenate([dq.reshape(m, h * hd), dk.reshape(m, hd), dv.reshape(m, hd)], axis=1)
    np.testing.assert_allclose(got, want_dqkv, atol=1e-12)


BAD_REQUESTS = [
    ("gelu", {}, "unknown op 'gelu'"),
    ("rmsnorm", {"M": 4, "K": 6, "eps": EPS}, "rmsnorm: K=6"),
    ("rmsnorm_res", {"M": 4, "K": 6, "eps": EPS}, "rmsnorm_res: K=6"),
    ("rmsnorm_bw_dx", {"M": 4, "K": 7, "eps": EPS}, "rmsnorm_bw_dx: K=7"),
    ("rope", {"M": 4, "T": 4, "heads": 2, "hd": 5, "ld": 40}, "rope: hd=5"),
    ("rope", {"M": 4, "T": 4, "heads": 2, "hd": 8, "ld": 15}, "rope: ld=15"),
    ("attn_fwd", {"M": 6, "T": 4, "H": 2, "hd": 8, "ld": 32, "ldy": 16}, "attn_fwd: M=6"),
    ("attn_bw_col", {"M": 8, "T": 4, "H": 2, "hd": 130, "ld": 600, "ldy": 300}, "attn_bw_col: hd=130"),
    ("attn_softmax", {"M": 6, "T": 4, "H": 2, "hd": 8, "ldp": 4, "blk": 4}, "attn_softmax: M=6"),
    ("attn_softmax", {"M": 8, "T": 4, "H": 2, "hd": 8, "ldp": 3, "blk": 4}, "attn_softmax: ldp=3"),
    ("attn_softmax", {"M": 8, "T": 4, "H": 2, "hd": 8, "ldp": 4, "blk": 0}, "attn_softmax: blk=0"),
    ("attn_softmax_bw", {"M": 8, "T": 4, "H": 2, "hd": 0, "ldp": 4, "blk": 4}, "attn_softmax_bw: hd=0"),
    ("copy_cols", {"M": 4, "K": 16, "lds": 8, "ldd": 16}, "copy_cols: lds=8"),
    ("swiglu", {"M": 4, "lda": 16, "ldo": 8}, "swiglu: dimension 'F'"),
    ("softmax_ce", {"M": 70000, "V": 8, "ldl": 8}, "softmax_ce: M=70000"),
    ("axpy", {"n": 0, "a": 1.0}, "axpy: n=0"),
    ("embed_scatter", {"V": 4, "K": 16, "ldx": 8, "lde": 16}, "embed_scatter: ldx=8"),
]


@pytest.mark.parametrize("op,dims,message", BAD_REQUESTS, ids=[f"{r[0]}-{i}" for i, r in enumerate(BAD_REQUESTS)])
def test_sc3_given_bad_op_when_record_then_value_error(op, dims, message):
    """The check runs before any device call, so a missing command buffer proves nothing was recorded."""
    bufs = [None] * trainops.OPS[op].n_bufs if op in trainops.OPS else []
    with pytest.raises(ValueError, match=message):
        trainops.record(None, op, bufs, dims)


def test_given_wrong_buffer_count_when_record_then_value_error():
    with pytest.raises(ValueError, match="axpy.*2 buffers"):
        trainops.record(None, "axpy", [None] * 3, {"n": 4, "a": 1.0})


@pytest.mark.parametrize("op,build,args", PARAMS)
def test_sc1_c1_1_op_matches_reference(ctx, rng, op, build, args):
    dims, slots = build(rng, **args)
    got = run_op(ctx, op, dims, slots)
    for i, (s, g) in enumerate(zip(slots, got)):
        if s.want is not None:
            g = g[s.region].sum(dtype=np.float64) if s.reduce else g[s.region]
            err = rel_err(g, s.want)
            assert err <= BOUND, f"{op} buffer {i}: rms relative error {err:.2e}"


@pytest.mark.parametrize("op,build,args", PARAMS)
def test_sc2_c1_2_padding_stays_unwritten(ctx, rng, op, build, args):
    dims, slots = build(rng, **args)
    got = run_op(ctx, op, dims, slots)
    for i, (s, g) in enumerate(zip(slots, got)):
        outside = np.ones(s.init.shape, bool)
        if s.want is not None:
            outside[s.region] = False
        np.testing.assert_array_equal(g[outside], s.init[outside], err_msg=f"{op} buffer {i}")


@pytest.mark.parametrize("n", [1, 255, 256, 1029])
def test_f32_to_f16_matches_numpy(ctx, rng, n):
    assert ctx.info["has_fp16"]
    x = f32(rng.standard_normal(n))
    pad = 7
    sent16 = np.float16(-7.5)
    init_y = np.full(n + pad, sent16, dtype=np.float16)
    with ctx.scope():
        bx = ctx.upload(x)
        by = ctx.upload(init_y)
        cmd = ctx.cmd().begin()
        trainops.record(cmd, "f32_to_f16", [bx, by], {"n": n})
        cmd.end().submit()
        got = by.read(np.float16, n + pad)
    want = x.astype(np.float16)
    ulp_diff = np.abs(got[:n].view(np.int16).astype(np.int32) - want.view(np.int16).astype(np.int32))
    assert int(ulp_diff.max()) <= 1
    np.testing.assert_array_equal(got[n:], init_y[n:])


def test_fp16_gemm_variants_match_fp32(ctx, rng):
    from little_vk.host import push
    from little_vk.kernels import ceil_div, tile_name

    assert ctx.info["has_fp16"]
    m, n, k = 64, 96, 80
    tile = (64, 64, 8)
    bm, bn, _ = tile
    tname = tile_name(tile)
    x = f32(rng.standard_normal((m, k)))
    w = f32(rng.standard_normal((n, k)))
    dy = f32(rng.standard_normal((m, n)))

    with ctx.scope():
        bx, bw, bdy = ctx.upload(x), ctx.upload(w), ctx.upload(dy)
        bx16 = ctx.buffer(2 * x.size)
        bw16 = ctx.buffer(2 * w.size)
        bdy16 = ctx.buffer(2 * dy.size)
        dummy = ctx.buffer(256)
        y32, y16 = ctx.buffer(4 * m * n), ctx.buffer(4 * m * n)
        dx32, dx16 = ctx.buffer(4 * m * k), ctx.buffer(4 * m * k)
        dw32, dw16 = ctx.buffer(4 * n * k), ctx.buffer(4 * n * k)

        cmd = ctx.cmd().begin()
        trainops.record(cmd, "f32_to_f16", [bx, bx16], {"n": x.size})
        trainops.record(cmd, "f32_to_f16", [bw, bw16], {"n": w.size})
        trainops.record(cmd, "f32_to_f16", [bdy, bdy16], {"n": dy.size})
        cmd.barrier()

        pc_fwd = push("IIIIIIII", n, m, k // 16, k // 4, k // 4, n, 0, 0)
        g_fwd = (ceil_div(n, bn), ceil_div(m, bm))
        cmd.dispatch(ctx.pipe(f"gemm_f32_{tname}"), [bw, bx, y32, dummy, dummy, dummy], pc_fwd, g_fwd)
        cmd.dispatch(ctx.pipe(f"gemm_fp_f16_{tname}"), [bw16, bx16, y16, dummy, dummy, dummy], pc_fwd, g_fwd)

        pc_dx = push("IIIIIIII", m, k, n, ceil_div(n, 16), n // 4, k // 4, k, 0)
        g_dx = (ceil_div(k, bn), ceil_div(m, bm))
        cmd.dispatch(ctx.pipe(f"gemm_bw_dx_{tname}"), [bdy, bw, dx32], pc_dx, g_dx)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dx_f16_{tname}"), [bdy16, bw16, dx16], pc_dx, g_dx)

        pc_dw = push("IIIIIIII", n, k, m, ceil_div(m, 16), n // 4, k // 4, k, 0)
        g_dw = (ceil_div(k, bn), ceil_div(n, bm))
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_{tname}"), [bdy, bx, dw32], pc_dw, g_dw)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_f16_{tname}"), [bdy16, bx16, dw16], pc_dw, g_dw)
        cmd.end().submit()

        got_y32 = y32.read(np.float32, m * n).reshape(m, n)
        got_y16 = y16.read(np.float32, m * n).reshape(m, n)
        got_dx32 = dx32.read(np.float32, m * k).reshape(m, k)
        got_dx16 = dx16.read(np.float32, m * k).reshape(m, k)
        got_dw32 = dw32.read(np.float32, n * k).reshape(n, k)
        got_dw16 = dw16.read(np.float32, n * k).reshape(n, k)

    assert rel_err(got_y16, got_y32) <= 2e-3
    assert rel_err(got_dx16, got_dx32) <= 2e-3
    assert rel_err(got_dw16, got_dw32) <= 2e-3


def test_pkf16_gemm_variants_match_fp32(ctx, rng):
    """DeepGEMM-style packed f16vec2 GEMM reads FP32 buffers directly and matches FP32 across kloop > 1."""
    from little_vk.host import push
    from little_vk.kernels import ceil_div, tile_name

    assert ctx.info["has_fp16"]
    m, n, k = 70, 96, 80
    tile = (64, 64, 8)
    bm, bn, _ = tile
    tname = tile_name(tile)
    x = f32(rng.standard_normal((m, k)))
    w = f32(rng.standard_normal((n, k)))
    dy = f32(rng.standard_normal((m, n)))
    init_dw = f32(rng.standard_normal((n, k)))

    with ctx.scope():
        bx, bw, bdy = ctx.upload(x), ctx.upload(w), ctx.upload(dy)
        dummy = ctx.buffer(256)
        y32, ypk = ctx.buffer(4 * m * n), ctx.buffer(4 * m * n)
        dx32, dxpk = ctx.buffer(4 * m * k), ctx.buffer(4 * m * k)
        dw32, dwpk = ctx.buffer(4 * n * k), ctx.buffer(4 * n * k)
        dwa32, dwapk = ctx.upload(init_dw), ctx.upload(init_dw)

        cmd = ctx.cmd().begin()
        pc_fwd = push("IIIIIIII", n, m, k // 16, k // 4, k // 4, n, 0, 0)
        pc_fwd_pk = push("IIIIIIII", n, m, ceil_div(k, 32), k // 4, k // 4, n, k // 4, 0)
        g_fwd = (ceil_div(n, bn), ceil_div(m, bm))
        cmd.dispatch(ctx.pipe(f"gemm_f32_{tname}"), [bw, bx, y32, dummy, dummy, dummy], pc_fwd, g_fwd)
        cmd.dispatch(ctx.pipe(f"gemm_fp_pkf16_{tname}"), [bw, bx, ypk, dummy, dummy, dummy], pc_fwd_pk, g_fwd)

        pc_dx = push("IIIIIIII", m, k, n, ceil_div(n, 16), n // 4, k // 4, k, 0)
        pc_dx_pk = push("IIIIIIII", m, k, n, ceil_div(n, 32), n // 4, k // 4, k, 0)
        g_dx = (ceil_div(k, bn), ceil_div(m, bm))
        cmd.dispatch(ctx.pipe(f"gemm_bw_dx_{tname}"), [bdy, bw, dx32], pc_dx, g_dx)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dx_pkf16_{tname}"), [bdy, bw, dxpk], pc_dx_pk, g_dx)

        pc_dw = push("IIIIIIII", n, k, m, ceil_div(m, 16), n // 4, k // 4, k, 0)
        pc_dw_pk = push("IIIIIIII", n, k, m, ceil_div(m, 32), n // 4, k // 4, k, 0)
        g_dw = (ceil_div(k, bn), ceil_div(n, bm))
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_{tname}"), [bdy, bx, dw32], pc_dw, g_dw)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_pkf16_{tname}"), [bdy, bx, dwpk], pc_dw_pk, g_dw)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_accum_{tname}"), [bdy, bx, dwa32], pc_dw, g_dw)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_accum_pkf16_{tname}"), [bdy, bx, dwapk], pc_dw_pk, g_dw)
        cmd.end().submit()

        got_y32 = y32.read(np.float32, m * n).reshape(m, n)
        got_ypk = ypk.read(np.float32, m * n).reshape(m, n)
        got_dx32 = dx32.read(np.float32, m * k).reshape(m, k)
        got_dxpk = dxpk.read(np.float32, m * k).reshape(m, k)
        got_dw32 = dw32.read(np.float32, n * k).reshape(n, k)
        got_dwpk = dwpk.read(np.float32, n * k).reshape(n, k)
        got_dwa32 = dwa32.read(np.float32, n * k).reshape(n, k)
        got_dwapk = dwapk.read(np.float32, n * k).reshape(n, k)

    assert rel_err(got_ypk, got_y32) <= 2e-3
    assert rel_err(got_dxpk, got_dx32) <= 2e-3
    assert rel_err(got_dwpk, got_dw32) <= 2e-3
    assert rel_err(got_dwapk, got_dwa32) <= 2e-3


def test_softmax_ce_f16_masked_valid_v_and_padding(ctx, rng):
    """softmax_ce_f16 handles tgt == -1, valid_v > 0, ldl > V, and scale = 1.0."""
    assert ctx.info["has_fp16"]
    m, v, valid_v, pad = 9, 40, 28, 4
    ldl = v + pad
    logits_f32 = f32(2.0 * rng.standard_normal((m, v)))
    logits_f16 = logits_f32.astype(np.float16)
    tgt = rng.integers(0, valid_v, m).astype(np.int32)
    tgt[0] = -1
    tgt[4] = -1

    # Reference in fp64 on the fp16-rounded logits, masked to valid_v and tgt >= 0.
    want_loss = np.zeros(m, dtype=np.float64)
    want_dlogits = np.zeros((m, v), dtype=np.float64)
    for i in range(m):
        if tgt[i] < 0:
            continue
        row = logits_f16[i, :valid_v].astype(np.float64)
        row_m = row - row.max()
        p = np.exp(row_m)
        p /= p.sum()
        want_loss[i] = -np.log(p[tgt[i]])
        p[tgt[i]] -= 1.0
        want_dlogits[i, :valid_v] = p

    sent16 = np.float16(-7.5)
    buf_logits = np.full((m + 2, ldl), sent16, dtype=np.float16)
    buf_logits[:m, :v] = logits_f16
    buf_loss = np.full(m + 3, np.float32(-9.0), dtype=np.float32)

    with ctx.scope():
        bl = ctx.upload(buf_logits)
        bt = ctx.upload(tgt)
        bo = ctx.upload(buf_loss)
        cmd = ctx.cmd().begin()
        trainops.record(cmd, "softmax_ce_f16", [bl, bt, bo],
                        {"M": m, "V": v, "ldl": ldl, "valid_v": valid_v, "scale": 1.0})
        cmd.end().submit()
        got_dlogits = bl.read(np.float16, buf_logits.size).reshape(buf_logits.shape)
        got_loss = bo.read(np.float32, buf_loss.size)

    assert rel_err(got_loss[:m], want_loss) <= 2e-3
    assert got_loss[0] == 0.0 and got_loss[4] == 0.0
    assert rel_err(got_dlogits[:m, :v].astype(np.float64), want_dlogits) <= 5e-3
    np.testing.assert_array_equal(got_dlogits[0, :v], np.zeros(v, dtype=np.float16))
    np.testing.assert_array_equal(got_dlogits[4, :v], np.zeros(v, dtype=np.float16))
    np.testing.assert_array_equal(got_dlogits[:m, valid_v:v], np.zeros((m, v - valid_v), dtype=np.float16))
    np.testing.assert_array_equal(got_dlogits[:m, v:], buf_logits[:m, v:])
    np.testing.assert_array_equal(got_dlogits[m:, :], buf_logits[m:, :])
    np.testing.assert_array_equal(got_loss[m:], buf_loss[m:])


def test_pkf16_f16out_and_f16dy_scaled(ctx, rng):
    """Direct tests for gemm_fp_pkf16_f16out (with non-32-multiple K and dirty stride padding) and
    gemm_bw_{dx,dw}_pkf16_f16dy with non-unit pc.scale."""
    from little_vk.host import push
    from little_vk.kernels import ceil_div, tile_name

    assert ctx.info["has_fp16"]
    m, n, k = 37, 80, 48
    ldx, ldw = 64, 80  # > k, with dirty padding past k to verify wstride4 bounds check
    scale = 1.0 / m
    tile = (64, 64, 8)
    bm, bn, _ = tile
    tname = tile_name(tile)

    x_pad = f32(np.full((m, ldx), np.nan))
    x = f32(rng.standard_normal((m, k)))
    x_pad[:, :k] = x
    w_pad = f32(np.full((n, ldw), np.nan))
    w = f32(rng.standard_normal((n, k)))
    w_pad[:, :k] = w
    dy = f32(rng.standard_normal((m, n)))
    dy16 = dy.astype(np.float16)

    with ctx.scope():
        bx_pad, bw_pad = ctx.upload(x_pad), ctx.upload(w_pad)
        bx, bw, bdy16 = ctx.upload(x), ctx.upload(w), ctx.upload(dy16)
        dummy = ctx.buffer(256)
        y16 = ctx.buffer(2 * m * n)
        dx_out = ctx.buffer(4 * m * k)
        dw_out = ctx.buffer(4 * n * k)

        cmd = ctx.cmd().begin()
        pc_fwd = push("IIIIIIII", n, m, ceil_div(k, 32), ldx // 4, ldw // 4, n, k // 4, 0)
        cmd.dispatch(ctx.pipe(f"gemm_fp_pkf16_f16out_{tname}"), [bw_pad, bx_pad, y16, dummy, dummy, dummy],
                     pc_fwd, (ceil_div(n, bn), ceil_div(m, bm)))

        pc_dx = push("IIIIIIIf", m, k, n, ceil_div(n, 32), n // 4, k // 4, k, scale)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dx_pkf16_f16dy_{tname}"), [bdy16, bw, dx_out],
                     pc_dx, (ceil_div(k, bn), ceil_div(m, bm)))

        pc_dw = push("IIIIIIIf", n, k, m, ceil_div(m, 32), n // 4, k // 4, k, scale)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_pkf16_f16dy_{tname}"), [bdy16, bx, dw_out],
                     pc_dw, (ceil_div(k, bn), ceil_div(n, bm)))
        cmd.end().submit()

        got_y16 = y16.read(np.float16, m * n).reshape(m, n).astype(np.float64)
        got_dx = dx_out.read(np.float32, m * k).reshape(m, k).astype(np.float64)
        got_dw = dw_out.read(np.float32, n * k).reshape(n, k).astype(np.float64)

    want_y = x.astype(np.float64) @ w.astype(np.float64).T
    want_dx = (dy16.astype(np.float64) * scale) @ w.astype(np.float64)
    want_dw = (dy16.astype(np.float64) * scale).T @ x.astype(np.float64)

    assert np.all(np.isfinite(got_y16))
    assert rel_err(got_y16, want_y) <= 5e-3
    assert rel_err(got_dx, want_dx) <= 2e-3
    assert rel_err(got_dw, want_dw) <= 2e-3


def test_fp16_mlp_ops_match_reference(ctx, rng):
    """Direct tests for swiglu_f16, swiglu_bw_f16, gemm_fp_pkf16_f16a, gemm_bw_dx_pkf16_f16out,
    gemm_bw_dw[_accum]_pkf16_f16b, and gemm_bw_dw_accum_pkf16_f16dy."""
    from little_vk.host import push
    from little_vk.kernels import ceil_div, tile_name

    assert ctx.info["has_fp16"]
    m, f, h = 37, 48, 64
    scale_up = float(m)
    scale_dn = 1.0 / m
    tile = (64, 64, 8)
    bm, bn, _ = tile
    tname = tile_name(tile)

    gu = f32(rng.standard_normal((m, 2 * f)))
    gu16 = gu.astype(np.float16)
    dout = f32(rng.standard_normal((m, f)))
    dout16 = dout.astype(np.float16)
    w_down = f32(rng.standard_normal((h, f)))
    dres = f32(rng.standard_normal((m, h)))
    h2 = f32(rng.standard_normal((m, h)))
    dw_init_b = f32(rng.standard_normal((h, f)))
    dw_init_dy = f32(rng.standard_normal((2 * f, h)))

    with ctx.scope():
        b_gu16 = ctx.upload(gu16)
        b_act16 = ctx.buffer(2 * m * f)
        b_dout16 = ctx.upload(dout16)
        b_dgu16 = ctx.buffer(2 * m * 2 * f)
        b_wdown = ctx.upload(w_down)
        b_y = ctx.buffer(4 * m * h)
        b_dres = ctx.upload(dres)
        b_dact16 = ctx.buffer(2 * m * f)
        b_dw_b = ctx.buffer(4 * h * f)
        b_dw_b_acc = ctx.upload(dw_init_b)
        b_h2 = ctx.upload(h2)
        b_dw_dy_acc = ctx.upload(dw_init_dy)
        dummy = ctx.buffer(256)

        cmd = ctx.cmd().begin()
        trainops.record(cmd, "swiglu_f16", [b_gu16, b_act16], {"M": m, "F": f, "lda": 2 * f, "ldo": f})
        cmd.barrier()
        trainops.record(cmd, "swiglu_bw_f16", [b_gu16, b_dout16, b_dgu16], {"M": m, "F": f, "lda": 2 * f, "ldo": f})
        cmd.barrier()

        pc_f16a = push("IIIIIIII", h, m, ceil_div(f, 32), f // 4, f // 4, h, f // 4, 0)
        cmd.dispatch(ctx.pipe(f"gemm_fp_pkf16_f16a_{tname}"), [b_wdown, b_act16, b_y, dummy, dummy, dummy],
                     pc_f16a, (ceil_div(h, bn), ceil_div(m, bm)))

        pc_f16out = push("IIIIIIIf", m, f, h, ceil_div(h, 32), h // 4, f // 4, f, scale_up)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dx_pkf16_f16out_{tname}"), [b_dres, b_wdown, b_dact16],
                     pc_f16out, (ceil_div(f, bn), ceil_div(m, bm)))

        pc_f16b = push("IIIIIIII", h, f, m, ceil_div(m, 32), h // 4, f // 4, f, 0)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_pkf16_f16b_{tname}"), [b_dres, b_act16, b_dw_b],
                     pc_f16b, (ceil_div(f, bn), ceil_div(h, bm)))
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_accum_pkf16_f16b_{tname}"), [b_dres, b_act16, b_dw_b_acc],
                     pc_f16b, (ceil_div(f, bn), ceil_div(h, bm)))

        pc_f16dy_acc = push("IIIIIIIf", 2 * f, h, m, ceil_div(m, 32), (2 * f) // 4, h // 4, h, scale_dn)
        cmd.dispatch(ctx.pipe(f"gemm_bw_dw_accum_pkf16_f16dy_{tname}"), [b_dgu16, b_h2, b_dw_dy_acc],
                     pc_f16dy_acc, (ceil_div(h, bn), ceil_div(2 * f, bm)))
        cmd.end().submit()

        got_act16 = b_act16.read(np.float16, m * f).reshape(m, f).astype(np.float64)
        got_dgu16 = b_dgu16.read(np.float16, m * 2 * f).reshape(m, 2 * f).astype(np.float64)
        got_y = b_y.read(np.float32, m * h).reshape(m, h).astype(np.float64)
        got_dact16 = b_dact16.read(np.float16, m * f).reshape(m, f).astype(np.float64)
        got_dw_b = b_dw_b.read(np.float32, h * f).reshape(h, f).astype(np.float64)
        got_dw_b_acc = b_dw_b_acc.read(np.float32, h * f).reshape(h, f).astype(np.float64)
        got_dw_dy_acc = b_dw_dy_acc.read(np.float32, 2 * f * h).reshape(2 * f, h).astype(np.float64)

    want_act = ref.swiglu(gu16.astype(np.float64), f)
    want_dgu = ref.swiglu_bw(gu16.astype(np.float64), dout16.astype(np.float64), f)
    want_y = got_act16 @ w_down.astype(np.float64).T
    want_dact = (dres.astype(np.float64) @ w_down.astype(np.float64)) * scale_up
    want_dw_b = dres.astype(np.float64).T @ got_act16
    want_dw_b_acc = dw_init_b.astype(np.float64) + want_dw_b
    want_dw_dy_acc = dw_init_dy.astype(np.float64) + (got_dgu16 * scale_dn).T @ h2.astype(np.float64)

    assert rel_err(got_act16, want_act) <= 2e-3
    assert rel_err(got_dgu16, want_dgu) <= 2e-3
    assert rel_err(got_y, want_y) <= 2e-3
    assert rel_err(got_dact16, want_dact) <= 5e-3
    assert rel_err(got_dw_b, want_dw_b) <= 2e-3
    assert rel_err(got_dw_b_acc, want_dw_b_acc) <= 2e-3
    assert rel_err(got_dw_dy_acc, want_dw_dy_acc) <= 2e-3
