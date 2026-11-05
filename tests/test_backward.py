"""Training GEMMs (little_vk.backward) against float64 numpy.

Y = X W^T, dX = dY W, and dW = dY^T X. The odd shapes put reduction tails
that are not multiples of 4 or 16 on both backward kernels.
"""
import numpy as np
import pytest

from little_vk.backward import TIMER_KEYS, TrainGemm
from little_vk.kernels import GEMM_TILES, rms_rel_err, tile_name

BOUND = 1e-5
# (name, N, K): the nano rows of DENSE in vulkan/bench/shapes.py.
NANO = [("nano.qkv", 768, 256), ("nano.attn_out", 256, 256), ("nano.ffn_up", 1366, 256),
        ("nano.ffn_down", 256, 683), ("nano.lm_head", 8192, 256)]
NANO_ROWS = 2044


def make(rng, m, n, k):
    x = rng.standard_normal((m, k)).astype(np.float32)
    w = (rng.standard_normal((n, k)) * 0.05).astype(np.float32)
    dy = rng.standard_normal((m, n)).astype(np.float32)
    return x, w, dy


def check(g, rng, m, n, k):
    x, w, dy = make(rng, m, n, k)
    dev = g.weight(n, k)
    dev.set(w)
    y = g.forward(dev, x)
    dx, dw = g.backward(dev, x, dy)
    x64, w64, dy64 = x.astype(np.float64), w.astype(np.float64), dy.astype(np.float64)
    for got, want, what in ((y, x64 @ w64.T, "y"), (dx, dy64 @ w64, "dx"), (dw, dy64.T @ x64, "dw")):
        assert got.shape == want.shape and got.dtype == np.float32 and got.flags.c_contiguous, what
        err = rms_rel_err(got, want)
        assert err <= BOUND, f"{what} rms relative error {err:.2e} at m={m} n={n} k={k}"
    dev.buf.close()


@pytest.fixture(scope="module")
def gemm(ctx):
    g = TrainGemm(ctx)
    yield g
    g.close()


@pytest.mark.parametrize("name,n,k", NANO, ids=[s[0] for s in NANO])
def test_littlest_batch_rows(gemm, rng, name, n, k):
    check(gemm, rng, NANO_ROWS, n, k)


@pytest.mark.parametrize("k", [40, 64])
@pytest.mark.parametrize("n", [67, 40])
@pytest.mark.parametrize("m", [1, 37, 517])
def test_odd_shapes(gemm, rng, m, n, k):
    check(gemm, rng, m, n, k)


@pytest.mark.parametrize("tile", GEMM_TILES, ids=tile_name)
def test_every_tile(ctx, rng, tile):
    g = TrainGemm(ctx, tiles={"fwd": tile, "dx": tile, "dw": tile})
    try:
        assert {p.name for p in g.pipes.values()} == {
            f"gemm_f32_{tile_name(tile)}", f"gemm_bw_dx_{tile_name(tile)}", f"gemm_bw_dw_{tile_name(tile)}"}
        check(g, rng, 133, 203, 150)
        check(g, rng, 517, 67, 40)
    finally:
        g.close()


def test_second_set_reaches_the_device(gemm, rng):
    """A stale upload leaves forward and dX on the first weights."""
    x, w, dy = make(rng, 37, 67, 40)
    dev = gemm.weight(67, 40)
    dev.set(w)
    y1 = gemm.forward(dev, x)
    w2 = -2.0 * w
    dev.set(w2)
    y2 = gemm.forward(dev, x)
    dx2, _ = gemm.backward(dev, x, dy)
    assert rms_rel_err(y2, x.astype(np.float64) @ w2.astype(np.float64).T) <= BOUND
    assert rms_rel_err(dx2, dy.astype(np.float64) @ w2.astype(np.float64)) <= BOUND
    assert not np.allclose(y1, y2)
    dev.buf.close()


def test_results_do_not_alias_across_calls(gemm, rng):
    x, w, dy = make(rng, 37, 40, 64)
    dev = gemm.weight(40, 64)
    dev.set(w)
    y = gemm.forward(dev, x)
    dx, dw = gemm.backward(dev, x, dy)
    keep = y.copy(), dx.copy(), dw.copy()
    gemm.forward(dev, -x)
    gemm.backward(dev, -x, -dy)
    for a, b in zip((y, dx, dw), keep):
        np.testing.assert_array_equal(a, b)
    dev.buf.close()


def test_split_submits_match_and_fill_the_timers(ctx, rng):
    x, w, dy = make(rng, 517, 67, 40)
    out = {}
    for split in (False, True):
        g = TrainGemm(ctx, split_submits=split)
        try:
            dev = g.weight(67, 40)
            dev.set(w)
            g.forward(dev, x)
            out[split] = g.backward(dev, x, dy)
            assert set(g.timers) == set(TIMER_KEYS)
            for key in ("upload_s", "readback_s", "fwd_s", "dx_s", "prep_s"):
                assert g.timers[key] > 0, key
            assert (g.timers["dw_s"] > 0) == split
            g.reset_timers()
            assert all(v == 0 for v in g.timers.values())
            dev.buf.close()
        finally:
            g.close()
    for a, b in zip(out[False], out[True]):
        np.testing.assert_array_equal(a, b)


def test_rejects_wrong_shapes(gemm):
    dev = gemm.weight(8, 12)
    with pytest.raises(ValueError):
        dev.set(np.zeros((12, 8), np.float32))
    with pytest.raises(ValueError):
        gemm.forward(dev, np.zeros((3, 8), np.float32))
    with pytest.raises(ValueError):
        gemm.backward(dev, np.zeros((3, 12), np.float32), np.zeros((4, 8), np.float32))
    with pytest.raises(ValueError):
        gemm.forward(dev, np.zeros((3, 12), np.float64))
    dev.buf.close()
