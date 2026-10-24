"""Small kernels against numpy: activation quantization, norms, attention, sampling, and the roofline probes."""
import numpy as np
import pytest

from little_vk import pack as pk
from little_vk.host import VkError, push
from little_vk.kernels import ceil_div


def run1(ctx, name, bufs, pc, grid, subgroup=0):
    cmd = ctx.cmd().begin()
    cmd.dispatch(ctx.pipe(name, subgroup), bufs, pc, grid)
    cmd.end().submit()


def test_buffer_roundtrip_and_fill(ctx, rng):
    a = rng.standard_normal(100003).astype(np.float32)
    b = ctx.upload(a)
    np.testing.assert_array_equal(b.read(np.float32, a.size), a)
    np.testing.assert_array_equal(b.read(np.float32, 10, offset=400), a[100:110])
    b.fill(0x3F800000)
    assert np.all(b.read(np.float32, 1000) == 1.0)


@pytest.mark.parametrize("k,kvalid", [(256, 256), (704, 683), (768, 683), (384, 384)])
def test_quant_rows_matches_numpy(ctx, rng, k, kvalid):
    m = 7
    x = np.zeros((m, k), dtype=np.float32)
    x[:, :kvalid] = rng.standard_normal((m, kvalid)).astype(np.float32) * 3
    x[2] = 0.0
    xb = ctx.upload(x)
    nsum = ceil_div(k, 128)
    xq, xs, xsum = ctx.zeros(m * k), ctx.zeros(m * 4), ctx.zeros(m * nsum * 4)
    run1(ctx, "quant_rows", [xb, ctx.zeros(256), xq, xs, xsum], push("IIII", k, kvalid, k, 0), (m,))
    q, s, sums = pk.quant_act(x)
    got_q = xq.read(np.int8, m * k).reshape(m, k)
    # Division and rounding on the GPU can differ from numpy by one step on exact ties.
    assert np.abs(got_q.astype(np.int32) - q.astype(np.int32)).max() <= 1
    assert (got_q != q).mean() < 0.002
    np.testing.assert_allclose(xs.read(np.float32, m), s, rtol=1e-6)
    got_sums = xsum.read(np.int32, m * nsum).reshape(m, nsum)
    padded = np.pad(got_q.astype(np.int32), ((0, 0), (0, nsum * 128 - k)))
    np.testing.assert_array_equal(got_sums, padded.reshape(m, nsum, 128).sum(axis=2))
    assert np.all(got_q[2] == 0) and xs.read(np.float32, m)[2] == 0.0


def test_quant_rows_gather_and_swiglu(ctx, rng):
    t, f = 5, 256
    gu = rng.standard_normal((t, 2 * f)).astype(np.float32)
    h = pk.silu(gu[:, :f]) * gu[:, f:]
    q, s, _ = pk.quant_act(h)
    xq, xs, xsum = ctx.zeros(t * f), ctx.zeros(t * 4), ctx.zeros(t * 8)
    run1(ctx, "quant_rows_swiglu", [ctx.upload(gu), ctx.zeros(256), xq, xs, xsum], push("IIII", f, f, 2 * f, f), (t,))
    got = xq.read(np.int8, t * f).reshape(t, f)
    assert np.abs(got.astype(np.int32) - q).max() <= 1
    np.testing.assert_allclose(xs.read(np.float32, t), s, rtol=1e-4)
    # Gather: output row r quantizes source row rowmap[r].
    rowmap = np.array([3, 0, 0, 4, 1, 2], dtype=np.int32)
    r = len(rowmap)
    xq2, xs2, xsum2 = ctx.zeros(r * f), ctx.zeros(r * 4), ctx.zeros(r * 8)
    x = rng.standard_normal((t, f)).astype(np.float32)
    run1(ctx, "quant_rows_gather", [ctx.upload(x), ctx.upload(rowmap), xq2, xs2, xsum2], push("IIII", f, f, f, 0), (r,))
    q2, s2, _ = pk.quant_act(x[rowmap])
    assert np.abs(xq2.read(np.int8, r * f).reshape(r, f).astype(np.int32) - q2).max() <= 1
    np.testing.assert_allclose(xs2.read(np.float32, r), s2, rtol=1e-6)


@pytest.mark.parametrize("kind", ["fp", "quant"])
@pytest.mark.parametrize("hidden", [256, 384])
def test_rmsnorm(ctx, rng, kind, hidden):
    rows = 3
    x = rng.standard_normal((rows, hidden)).astype(np.float32) * 2
    g = rng.uniform(0.5, 1.5, hidden).astype(np.float32)
    ref = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-5) * g
    d = ctx.zeros(256)
    if kind == "fp":
        o = ctx.zeros(rows * hidden * 4)
        run1(ctx, "rmsnorm", [ctx.upload(x), ctx.upload(g), o, d, d, d], push("IfII", hidden // 4, 1e-5, hidden // 4, 0), (rows,))
        np.testing.assert_allclose(o.read(np.float32, rows * hidden).reshape(rows, hidden), ref, rtol=1e-5, atol=1e-6)
    else:
        xq, xs, xsum = ctx.zeros(rows * hidden), ctx.zeros(rows * 4), ctx.zeros(rows * ceil_div(hidden, 128) * 4)
        run1(ctx, "rmsnorm_q", [ctx.upload(x), ctx.upload(g), d, xq, xs, xsum],
             push("IfII", hidden // 4, 1e-5, hidden // 4, 0), (rows,))
        q, s, _ = pk.quant_act(ref.astype(np.float32))
        got = xq.read(np.int8, rows * hidden).reshape(rows, hidden)
        assert np.abs(got.astype(np.int32) - q).max() <= 1
        np.testing.assert_allclose(xs.read(np.float32, rows), s, rtol=1e-4)


def test_act_swiglu_zero_pads(ctx, rng):
    f, kp = 683, 704
    gu = rng.standard_normal((2, pk.pad_to(2 * f, 4))).astype(np.float32)
    o = ctx.zeros(2 * kp * 4)
    ldgu = gu.shape[1]
    run1(ctx, "act_swiglu", [ctx.upload(gu), o], push("IIIII", f, kp, ldgu, f, kp), (ceil_div(kp, 64), 2))
    got = o.read(np.float32, 2 * kp).reshape(2, kp)
    np.testing.assert_allclose(got[:, :f], pk.silu(gu[:, :f]) * gu[:, f:2 * f], rtol=1e-5, atol=1e-6)
    assert np.all(got[:, f:] == 0.0)


@pytest.mark.parametrize("length", [1, 37, 128, 512])
def test_attention(ctx, rng, length):
    heads = 8
    qkv = rng.standard_normal(3 * heads * 32).astype(np.float32)
    kc = rng.standard_normal((length, heads * 32)).astype(np.float32)
    vc = rng.standard_normal((length, heads * 32)).astype(np.float32)
    o = ctx.zeros(heads * 32 * 4)
    scale = 1.0 / np.sqrt(32.0)
    run1(ctx, "attn_decode", [ctx.upload(qkv), ctx.upload(kc), ctx.upload(vc), o],
         push("IIfI", length, heads, scale, 0), (heads,))
    ref = np.zeros((heads, 32))
    for h in range(heads):
        s = kc.reshape(length, heads, 32)[:, h].astype(np.float64) @ qkv[h * 32:(h + 1) * 32] * scale
        p = np.exp(s - s.max())
        p /= p.sum()
        ref[h] = p @ vc.reshape(length, heads, 32)[:, h]
    np.testing.assert_allclose(o.read(np.float32, heads * 32).reshape(heads, 32), ref, rtol=2e-4, atol=1e-5)


@pytest.mark.parametrize("length", [0, 513, 100000])
def test_attention_rejects_bad_kv_length(ctx, length):
    heads = 8
    bufs = [ctx.zeros(3 * heads * 32 * 4), ctx.zeros(4096), ctx.zeros(4096), ctx.zeros(heads * 32 * 4)]
    pc = push("IIfI", length, heads, 1.0, 0)
    pipe = ctx.pipe("attn_decode")
    for call in (lambda c: c.dispatch(pipe, bufs, pc, (heads,)),
                 lambda c: c.dispatch_n(pipe, bufs, pc, (heads,), 2)):
        cmd = ctx.cmd().begin()
        with pytest.raises(ValueError, match="KV length"):
            call(cmd)
        assert cmd.n_dispatch == 0


def test_decode_net_rejects_bad_kv_length(ctx):
    from little_vk.decode import DecodeNet
    from little_vk.kernels import F32
    for length in (0, 513):
        with pytest.raises(ValueError, match="KV length"):
            DecodeNet(ctx, F32, layers=1, kv_len=length)


@pytest.mark.parametrize("name", ["attn_decode", "argmax"])
def test_subgroup_floor(ctx, name):
    info = ctx.info
    assert info["min_subgroup_size"] <= 32 <= info["max_subgroup_size"]
    assert ctx.pipe(name).subgroup >= 32
    with pytest.raises(VkError, match="subgroup size >= 32"):
        ctx.pipe(name, 16)


def test_unsupported_subgroup_size_fails_at_creation(ctx):
    too_big = 2 * ctx.info["max_subgroup_size"]
    with pytest.raises(VkError, match="outside device range"):
        ctx.pipe("tiny", too_big)
    with pytest.raises(VkError, match="power of two"):
        ctx.pipe("tiny", 48)


def test_embed_gather_and_argmax(ctx, rng):
    v, h = 8192, 256
    emb = rng.standard_normal((v, h)).astype(np.float32)
    tok = ctx.upload(np.array([4321], dtype=np.int32))
    x = ctx.zeros(h * 4)
    run1(ctx, "embed_gather", [ctx.upload(emb), tok, x], push("II", h, h), (ceil_div(h, 64),))
    np.testing.assert_array_equal(x.read(np.float32, h), emb[4321])
    for trial in range(5):
        logits = rng.standard_normal(v).astype(np.float32)
        out = ctx.zeros(16)
        run1(ctx, "argmax", [ctx.upload(logits), out], push("I", v), (1,))
        assert int(out.read(np.int32, 1)[0]) == int(np.argmax(logits))
    tie = np.zeros(v, dtype=np.float32)
    tie[[100, 5000, 7000]] = 3.0
    out = ctx.zeros(16)
    run1(ctx, "argmax", [ctx.upload(tie), out], push("I", v), (1,))
    assert int(out.read(np.int32, 1)[0]) == 100


@pytest.mark.parametrize("shared", [False, True])
def test_moe_combine(ctx, rng, shared):
    t, topk, h, ld = 6, 2, 384, 384
    y2 = rng.standard_normal((t * topk, ld)).astype(np.float32)
    pos = rng.permutation(t * topk).astype(np.int32)
    sh = rng.standard_normal((t, ld)).astype(np.float32)
    out = ctx.zeros(t * ld * 4)
    run1(ctx, "moe_combine_shared" if shared else "moe_combine",
         [ctx.upload(y2), ctx.upload(pos), ctx.upload(sh), out], push("IIIII", t, h, topk, ld, ld), (ceil_div(h, 64), t))
    ref = y2[pos.reshape(t, topk)].sum(axis=1) + (sh if shared else 0)
    np.testing.assert_allclose(out.read(np.float32, t * ld).reshape(t, ld), ref, rtol=1e-5, atol=1e-6)


def test_peak_probes_run_the_loop(ctx):
    """The FMA and dot chains must execute iters times: compare thread 0 with numpy."""
    iters, b, c = 64, 0.9995, 0.0005
    for sg in (0, 64):
        out = ctx.zeros(2048 * 256 * 4)
        run1(ctx, "peak_f32", [out], push("Iffii", iters, b, c, 0, 0), (2048,), sg)
        got = out.read(np.float32, 2048 * 256)
        for gid in (0, 77, 2048 * 256 - 1):
            a = [np.float32(float(gid & 1023) * 1e-4 + i * 1e-3) for i in range(16)]
            for _ in range(iters):
                a = [np.float32(np.float32(x) * np.float32(b) + np.float32(c)) for x in a]
            np.testing.assert_allclose(got[gid], np.float32(sum(a)), rtol=1e-4)
    out = ctx.zeros(2048 * 256 * 4)
    run1(ctx, "peak_i8", [out], push("Iffii", 8, 0, 0, 0x01010101, 0x01010101), (2048,))
    got = out.read(np.float32, 2048 * 256)
    # x[i] = 0x01010101 * (1 + i), y = 0x01010101: dot4 = 4 * (1 + i) each step, 8 steps, plus start gid + i.
    for gid in (0, 5, 4000):
        want = sum((gid + i) + 8 * 4 * (1 + i) for i in range(16))
        assert got[gid] == float(want)
    out = ctx.zeros(2048 * 256 * 4)
    run1(ctx, "peak_f16", [out], push("Iffii", 4, 1.0, 0.0, 0, 0), (2048,))
    got = out.read(np.float32, 2048 * 256)
    assert np.isfinite(got).all() and got[0] > 0


def test_bandwidth_probes_move_data(ctx, rng):
    n = 1 << 16
    src = rng.integers(0, 2**31, size=n * 4).astype(np.uint32)
    s, d = ctx.upload(src), ctx.zeros(n * 16)
    threads = 1 << 12
    run1(ctx, "bw_copy", [s, d], push("III", n, threads, 1), (threads // 256,))
    np.testing.assert_array_equal(d.read(np.uint32, n * 4), src)
    run1(ctx, "bw_write", [s, d], push("III", n, threads, 1), (threads // 256,))
    w = d.read(np.uint32, n * 4).reshape(n, 4)
    np.testing.assert_array_equal(w[:, 0], np.arange(n, dtype=np.uint32))
    out = ctx.zeros(threads * 16)
    run1(ctx, "bw_read", [s, out], push("III", n, threads, 1), (threads // 256,))
    got = out.read(np.uint32, threads * 4).reshape(threads, 4)
    acc = np.zeros((threads, 4), dtype=np.uint32)
    for t in range(threads):
        acc[t] = np.bitwise_xor.reduce(src.reshape(n, 4)[t::threads], axis=0)
    # r = 0 adds 0 at the end of the single pass.
    np.testing.assert_array_equal(got, acc)


def test_launch_probes(ctx):
    tiny = ctx.pipe("tiny")
    buf = ctx.zeros(256)
    cmd = ctx.cmd().begin(simultaneous=True)
    cmd.dispatch(tiny, [buf], None, (1,))
    cmd.end()
    wall, cpu, per = ctx.bench_submit(cmd, 50, 1, per_iter=True)
    assert buf.read(np.uint32, 1)[0] == 50
    assert len(per) == 50 and wall > 0 and cpu >= 0
    ctx.bench_submit(cmd, 50, 0)
    assert buf.read(np.uint32, 1)[0] == 100
