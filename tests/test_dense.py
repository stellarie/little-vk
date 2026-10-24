"""Every dense kernel against a numpy fp32 reference.

Two references per case: the exact fp64 answer for the weights the GPU holds,
and (for q8 and t2) an integer-accurate answer for the same activation
quantization. The kernel must match the second tightly and the first within
the quantization error.
"""
import numpy as np
import pytest

from little_vk import pack as pk
from little_vk.kernels import (F16, F32, FORMATS, Q8, QUANT_FORMATS, T2, Dense, check_tolerance,
                               rms_rel_err)

SHAPES = [(768, 256), (256, 683), (1366, 256), (512, 384), (384, 256), (8192, 256)]


def make(rng, n, k, m):
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.05
    x = rng.standard_normal((m, k)).astype(np.float32)
    return w, x


def assert_close(op, got, x):
    exact, kern = op.reference(x)
    rtol, qerr = check_tolerance(op.fmt)
    scale = np.sqrt(np.mean(kern.astype(np.float64) ** 2))
    np.testing.assert_allclose(got, kern, rtol=rtol, atol=rtol * scale)
    assert rms_rel_err(got, exact) < max(qerr, 1e-6)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 3, 16])
def test_gemv_default(ctx, rng, fmt, n, k, m):
    w, x = make(rng, n, k, m)
    op = Dense(ctx, fmt, w, m)
    assert op.kind == "gemv"
    assert_close(op, op.run(x), x)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("m", [1, 16])
def test_gemv_all_variants(ctx, rng, fmt, m):
    n, k = 1366, 683
    w, x = make(rng, n, k, m)
    op = Dense(ctx, fmt, w, m)
    names = [v for v in op.variants() if "gemv" in v]
    assert names
    for name in names:
        op.set_variant(name)
        assert_close(op, op.run(x), x)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("n,k", [(768, 256), (256, 683), (1366, 256)])
@pytest.mark.parametrize("m", [16, 37, 512])
def test_gemm_all_tiles(ctx, rng, fmt, n, k, m):
    w, x = make(rng, n, k, m)
    op = Dense(ctx, fmt, w, m)
    names = [v for v in op.variants() if v.startswith("gemm_")]
    assert len(names) == 7
    for name in names:
        op.set_variant(name)
        assert_close(op, op.run(x), x)


@pytest.mark.parametrize("fmt", FORMATS)
def test_subgroup_sizes_agree(ctx, rng, fmt):
    w, x = make(rng, 256, 683, 1)
    for sg in (32, 64):
        op = Dense(ctx, fmt, w, 1, subgroup=sg)
        assert_close(op, op.run(x), x)


@pytest.mark.parametrize("fmt", [F32, F16, Q8, T2])
def test_residual_epilogue(ctx, rng, fmt):
    n, k = 256, 683
    w, x = make(rng, n, k, 1)
    res = rng.standard_normal((1, n)).astype(np.float32)
    rbuf = ctx.upload(res)
    op = Dense(ctx, fmt, w, 1, res=True, res_buf=rbuf)
    got = op.run(x)
    _, kern = op.reference(x)
    scale = np.sqrt(np.mean((kern + res) ** 2))
    np.testing.assert_allclose(got, kern + res, rtol=5e-4, atol=5e-4 * scale)


def test_in_place_residual(ctx, rng):
    """Output buffer aliases the residual: the decode path does y = W x + y."""
    n, k = 256, 256
    w, x = make(rng, n, k, 1)
    res = rng.standard_normal((1, n)).astype(np.float32)
    h = ctx.upload(res)
    op = Dense(ctx, F32, w, 1, res=True, res_buf=h, y_buf=h)
    got = op.run(x)
    exact, _ = op.reference(x)
    np.testing.assert_allclose(got, exact + res, rtol=2e-4, atol=1e-4)
    np.testing.assert_allclose(h.read(np.float32, n), (exact + res)[0], rtol=2e-4, atol=1e-4)


def test_q8_no_saturation(ctx):
    """All weights -127 and activations -127: products are positive, sums are large."""
    n, k, m = 64, 704, 4
    w = np.full((n, k), -1.0, dtype=np.float32)
    x = np.full((m, k), -2.0, dtype=np.float32)
    for variant in ("auto", "gemm_q8_b16x64_t4"):
        op = Dense(ctx, Q8, w, m, variant=variant)
        got = op.run(x)
        np.testing.assert_allclose(got, np.full((m, n), 2.0 * k, dtype=np.float32), rtol=1e-3)


def test_q8_int_range_extremes(ctx, rng):
    n, k, m = 96, 512, 8
    w = rng.choice([-1.0, 1.0], size=(n, k)).astype(np.float32)
    x = rng.choice([-3.0, 3.0], size=(m, k)).astype(np.float32)
    op = Dense(ctx, Q8, w, m)
    got = op.run(x)
    np.testing.assert_allclose(got, pk.ref_gemm(x, w), rtol=1e-3, atol=1e-2)


def test_t2_exact_on_ternary(ctx, rng):
    """Weights at plus or minus the block mean survive packing exactly (absmean scale)."""
    n, k, m = 200, 683, 5
    w = rng.choice([-0.25, 0.25], size=(n, k)).astype(np.float32)
    x = rng.standard_normal((m, k)).astype(np.float32)
    op = Dense(ctx, T2, w, m)
    assert np.allclose(op.W.deq[0], w, atol=1e-3)
    got = op.run(x)
    assert rms_rel_err(got, pk.ref_gemm(x, w)) < 0.02


def test_zero_rows_and_padding(ctx, rng):
    n, k, m = 70, 100, 3
    w = rng.standard_normal((n, k)).astype(np.float32)
    x = rng.standard_normal((m, k)).astype(np.float32)
    x[1] = 0.0
    for fmt in FORMATS:
        op = Dense(ctx, fmt, w, m)
        got = op.run(x)
        assert np.all(got[1] == 0.0)
        assert_close(op, got, x)
