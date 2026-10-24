"""Grouped MoE against a per-token numpy loop. Shapes follow little-mini."""
import numpy as np
import pytest

from little_vk.kernels import F16, F32, FORMATS, MOE_TILES, Q8, T2, ceil_div, rms_rel_err
from little_vk.moe import MoeLayer, moe_configs

E, F, H, TOPK = 8, 256, 384, 2


def weights(rng, e=E, f=F, h=H):
    wg = rng.standard_normal((e, f, h)).astype(np.float32) * 0.05
    wu = rng.standard_normal((e, f, h)).astype(np.float32) * 0.05
    wd = rng.standard_normal((e, h, f)).astype(np.float32) * 0.05
    return wg, wu, wd


def routing(rng, t, e=E, topk=TOPK):
    idx = np.stack([rng.choice(e, size=topk, replace=False) for _ in range(t)]).astype(np.int32)
    gw = rng.random((t, topk), dtype=np.float32)
    gw /= gw.sum(axis=1, keepdims=True)
    return idx, gw


def bound(fmt):
    return 3e-4 if fmt in (F32, F16) else 0.06


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("t", [1, 16, 100])
def test_grouped_matches_reference(ctx, rng, fmt, t):
    wg, wu, wd = weights(rng)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx, gw = routing(rng, t)
    layer = MoeLayer(ctx, fmt, wg, wu, wd, t, TOPK, tile=(16, 64, 4))
    got = layer.run(x, idx, gw)
    ref = layer.reference(x, idx, gw)
    assert rms_rel_err(got, ref) < bound(fmt)
    assert np.isfinite(got).all()


@pytest.mark.parametrize("fmt", FORMATS)
def test_shared_expert(ctx, rng, fmt):
    t = 40
    wg, wu, wd = weights(rng)
    sg, su, sd = weights(rng, e=1)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx, gw = routing(rng, t)
    layer = MoeLayer(ctx, fmt, wg, wu, wd, t, TOPK, shared=(sg[0], su[0], sd[0]), tile=(32, 64, 4))
    got = layer.run(x, idx, gw)
    ref = layer.reference(x, idx, gw)
    assert rms_rel_err(got, ref) < bound(fmt)


@pytest.mark.parametrize("tile", MOE_TILES)
@pytest.mark.parametrize("fmt", [F32, Q8, T2])
def test_all_tiles(ctx, rng, fmt, tile):
    t = 70
    wg, wu, wd = weights(rng)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx, gw = routing(rng, t)
    layer = MoeLayer(ctx, fmt, wg, wu, wd, t, TOPK, tile=tile)
    got = layer.run(x, idx, gw)
    assert rms_rel_err(got, layer.reference(x, idx, gw)) < bound(fmt)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("t", [1, 9, 64])
def test_all_configs(ctx, rng, fmt, t):
    """Every grouped GEMM tile and every grouped GEMV config against the reference."""
    wg, wu, wd = weights(rng)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx, gw = routing(rng, t)
    cfgs = moe_configs(fmt, 16)
    assert any(c.startswith("m") for c in cfgs) and any(c.startswith("b") for c in cfgs)
    for cfg in cfgs:
        layer = MoeLayer(ctx, fmt, wg, wu, wd, t, TOPK, tile=cfg)
        got = layer.run(x, idx, gw)
        assert rms_rel_err(got, layer.reference(x, idx, gw)) < bound(fmt), cfg


@pytest.mark.parametrize("fmt", FORMATS)
def test_gemv_config_with_shared_expert(ctx, rng, fmt):
    t = 21
    wg, wu, wd = weights(rng)
    sg, su, sd = weights(rng, e=1)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx, gw = routing(rng, t)
    cfg = "m4_r2" if fmt in (F32, F16) else ("m4_l8" if fmt == Q8 else "m4_l4")
    layer = MoeLayer(ctx, fmt, wg, wu, wd, t, TOPK, shared=(sg[0], su[0], sd[0]), tile=cfg)
    got = layer.run(x, idx, gw)
    assert rms_rel_err(got, layer.reference(x, idx, gw)) < bound(fmt)


@pytest.mark.parametrize("fmt", [F32, F16])
def test_loop_mode_equals_grouped(ctx, rng, fmt):
    t = 33
    wg, wu, wd = weights(rng)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx, gw = routing(rng, t)
    layer = MoeLayer(ctx, fmt, wg, wu, wd, t, TOPK, tile=(16, 64, 4))
    a = layer.run(x, idx, gw, mode="grouped")
    b = layer.run(x, idx, gw, mode="loop")
    np.testing.assert_array_equal(a, b)


def test_idle_experts_are_not_read(ctx, rng):
    """One token routes to two experts: the tile table has two tiles, not eight."""
    wg, wu, wd = weights(rng)
    idx = np.array([[2, 5]], dtype=np.int32)
    gw = np.array([[0.6, 0.4]], dtype=np.float32)
    layer = MoeLayer(ctx, F32, wg, wu, wd, 1, TOPK, tile=(16, 64, 4))
    layer.set_routing(idx, gw)
    assert [int(tl[0]) for tl in layer.tile_table] == [2, 5]
    assert layer.weight_bytes_touched() == 2 * (layer.W1.nbytes_one + layer.W2.nbytes_one) / E


def test_imbalanced_routing(ctx, rng):
    """All tokens pick the same two experts: one expert segment spans many tiles."""
    t = 90
    wg, wu, wd = weights(rng)
    x = rng.standard_normal((t, H)).astype(np.float32)
    idx = np.tile(np.array([[3, 6]], dtype=np.int32), (t, 1))
    gw = np.full((t, 2), 0.5, dtype=np.float32)
    layer = MoeLayer(ctx, F32, wg, wu, wd, t, TOPK, tile=(16, 64, 4))
    got = layer.run(x, idx, gw)
    assert rms_rel_err(got, layer.reference(x, idx, gw)) < 3e-4
    assert len(layer.tile_table) == 2 * ceil_div(t, 16)
