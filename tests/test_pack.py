import numpy as np

from little_vk import pack as pk


def test_t2_pack_roundtrip():
    rng = np.random.default_rng(1)
    codes = rng.integers(0, 3, size=(37, 768)).astype(np.uint8)
    words = pk.pack_t2(codes)
    assert words.shape == (37, 48)
    np.testing.assert_array_equal(pk.unpack_t2(words), codes)


def test_t2_layout_plane_order():
    # Value 16*w + 4*p + b sits at bits 8*b + 2*p of word w.
    codes = np.ones((1, 128), dtype=np.uint8)
    codes[0, 16 * 3 + 4 * 2 + 1] = 2
    words = pk.pack_t2(codes)
    base = int(pk.pack_t2(np.ones((1, 128), dtype=np.uint8))[0, 3])
    assert int(words[0, 3]) == base + (1 << (8 * 1 + 2 * 2))


def test_q8_roundtrip_bound():
    rng = np.random.default_rng(2)
    w = rng.standard_normal((16, 683)).astype(np.float32)
    q, sc = pk.quant_q8(w)
    assert q.shape == (16, 704) and sc.shape == (16, 22)
    assert np.abs(q).max() <= 127
    err = np.abs(pk.dequant_q8(q, sc)[:, :683] - w).max()
    assert err < np.abs(w).max() / 127.0 * 0.6
    assert np.all(pk.dequant_q8(q, sc)[:, 683:] == 0)


def test_q8_words_little_endian():
    q = np.arange(-8, 8, dtype=np.int8).reshape(1, 16)
    words = pk.q8_words(q)
    assert words.shape == (1, 4)
    assert int(words[0, 0]) & 0xFF == (-8) & 0xFF
    assert (int(words[0, 0]) >> 8) & 0xFF == (-7) & 0xFF


def test_route_sort_tables():
    idx = np.array([[2, 5], [5, 1], [2, 1]], dtype=np.int32)
    gw = np.array([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], dtype=np.float32)
    rowmap, rweight, pos, counts, tiles = pk.route_sort(idx, gw, 8, tile=2)
    assert list(counts) == [0, 2, 2, 0, 0, 2, 0, 0]
    assert sorted(rowmap) == [0, 0, 1, 1, 2, 2]
    for t in range(3):
        for j in range(2):
            r = pos[t * 2 + j]
            assert rowmap[r] == t
            assert np.isclose(rweight[r], gw[t, j])
    assert [tuple(tl) for tl in tiles] == [(1, 0, 2, 0), (2, 2, 2, 0), (5, 4, 2, 0)]
