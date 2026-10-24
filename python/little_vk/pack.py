"""Weight formats, host-side packers, and numpy references for the Vulkan kernels.

Convention for every kernel: Y[M,N] = X[M,K] @ W[N,K]^T. X and Y are fp32.
K is zero padded to Kp, a multiple of 32 (fp32, fp16, q8) or 128 (t2).

q8: int8 weights in [-127,127], one fp16 scale per 32 values. Activations are
    quantized per row to int8 with one fp32 scale per row.
t2: ternary weights stored as codes 0,1,2 (value + 1), 2 bits each, one fp16
    scale per 128 values. The kernel computes dot(code, x) - sum(x) per block.
    Layout inside a uint32 word: value 16*w + 4*p + b sits at bits 8*b + 2*p.
    Plane p of a word is then 4 codes in 4 byte lanes, ready for one dot4.
"""
from __future__ import annotations

import numpy as np

Q8_BLOCK = 32
T2_BLOCK = 128


def pad_to(k: int, m: int) -> int:
    return -(-k // m) * m


def pad_cols(a: np.ndarray, kp: int) -> np.ndarray:
    out = np.zeros(a.shape[:-1] + (kp,), dtype=a.dtype)
    out[..., : a.shape[-1]] = a
    return out


# ---- q8 -------------------------------------------------------------------


def quant_q8(w: np.ndarray):
    """w [N,K] fp32 -> (q int8 [N,Kp], scales fp16 [N,Kp/32])."""
    n, k = w.shape
    kp = pad_to(k, Q8_BLOCK)
    wp = pad_cols(w.astype(np.float32), kp).reshape(n, kp // Q8_BLOCK, Q8_BLOCK)
    amax = np.abs(wp).max(axis=2)
    sc = (amax / 127.0).astype(np.float16)
    scf = sc.astype(np.float32)
    safe = np.where(scf > 0, scf, 1.0)
    q = np.clip(np.rint(wp / safe[:, :, None]), -127, 127).astype(np.int8)
    return q.reshape(n, kp), sc


def dequant_q8(q: np.ndarray, sc: np.ndarray) -> np.ndarray:
    n, kp = q.shape
    return (q.reshape(n, kp // Q8_BLOCK, Q8_BLOCK).astype(np.float32)
            * sc.astype(np.float32)[:, :, None]).reshape(n, kp)


def q8_words(q: np.ndarray) -> np.ndarray:
    """int8 [N,Kp] -> int32 [N,Kp/4]; byte b of word j is element 4*j+b."""
    return np.ascontiguousarray(q).view(np.int32)


# ---- t2 -------------------------------------------------------------------


def quant_t2(w: np.ndarray):
    """w [N,K] fp32 -> (codes uint8 [N,Kp] in {0,1,2}, scales fp16 [N,Kp/128]).

    Absmean scale per block, as in BitNet b1.58. Padding gets code 1 (value 0).
    """
    n, k = w.shape
    kp = pad_to(k, T2_BLOCK)
    wp = pad_cols(w.astype(np.float32), kp).reshape(n, kp // T2_BLOCK, T2_BLOCK)
    # Mean over real values only, so zero padding does not shrink the last scale.
    cnt = np.clip(k - np.arange(kp // T2_BLOCK) * T2_BLOCK, 1, T2_BLOCK).astype(np.float32)
    sc = (np.abs(wp).sum(axis=2) / cnt[None, :]).astype(np.float16)
    scf = sc.astype(np.float32)
    safe = np.where(scf > 0, scf, 1.0)
    t = np.clip(np.rint(wp / safe[:, :, None]), -1, 1).astype(np.int8)
    codes = (t + 1).astype(np.uint8)
    # Padding values stay zero weight.
    flat = codes.reshape(n, kp)
    flat[:, k:] = 1
    return flat, sc


def dequant_t2(codes: np.ndarray, sc: np.ndarray) -> np.ndarray:
    n, kp = codes.shape
    t = codes.astype(np.float32) - 1.0
    return (t.reshape(n, kp // T2_BLOCK, T2_BLOCK) * sc.astype(np.float32)[:, :, None]).reshape(n, kp)


def pack_t2(codes: np.ndarray) -> np.ndarray:
    """codes uint8 [N,Kp] -> uint32 [N,Kp/16]."""
    n, kp = codes.shape
    c = codes.reshape(n, kp // 16, 4, 4).astype(np.uint32)  # [N, word, plane, byte]
    words = np.zeros((n, kp // 16), dtype=np.uint32)
    for p in range(4):
        for b in range(4):
            words |= c[:, :, p, b] << np.uint32(8 * b + 2 * p)
    return words


def unpack_t2(words: np.ndarray) -> np.ndarray:
    n, nw = words.shape
    codes = np.zeros((n, nw, 4, 4), dtype=np.uint8)
    for p in range(4):
        for b in range(4):
            codes[:, :, p, b] = (words >> np.uint32(8 * b + 2 * p)) & np.uint32(3)
    return codes.reshape(n, nw * 16)


# ---- activations ------------------------------------------------------------


def quant_act(x: np.ndarray):
    """x [M,Kp] fp32 -> (q int8 [M,Kp], scale fp32 [M], block sums int32 [M,Kp/128])."""
    m, kp = x.shape
    xf = x.astype(np.float32)
    amax = np.abs(xf).max(axis=1)
    inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
    q = np.clip(np.rint(xf * inv[:, None]), -127, 127).astype(np.int8)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    nb = -(-kp // T2_BLOCK)
    qp = pad_cols(q, nb * T2_BLOCK)
    sums = qp.reshape(m, nb, T2_BLOCK).astype(np.int32).sum(axis=2).astype(np.int32)
    return q, scale, sums


# ---- references -------------------------------------------------------------


def ref_gemm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """fp64 accumulation of fp32 inputs: the exact answer to compare against."""
    return (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)


def ref_q8(x: np.ndarray, q: np.ndarray, sc: np.ndarray, xq=None, xs=None) -> np.ndarray:
    """Integer-accurate q8 result for activations quantized the same way as the kernel."""
    if xq is None:
        xq, xs, _ = quant_act(x)
    m, kp = xq.shape
    n = q.shape[0]
    nb = kp // Q8_BLOCK
    ib = np.einsum("mbk,nbk->mnb", xq.reshape(m, nb, Q8_BLOCK).astype(np.int64),
                   q.reshape(n, nb, Q8_BLOCK).astype(np.int64))
    y = (ib.astype(np.float64) * sc.astype(np.float64)[None, :, :]).sum(axis=2)
    return (y * xs.astype(np.float64)[:, None]).astype(np.float32)


def ref_t2(x: np.ndarray, codes: np.ndarray, sc: np.ndarray, xq=None, xs=None) -> np.ndarray:
    if xq is None:
        xq, xs, _ = quant_act(x)
    m, kp = xq.shape
    n = codes.shape[0]
    nb = kp // T2_BLOCK
    t = codes.astype(np.int64) - 1
    ib = np.einsum("mbk,nbk->mnb", xq.reshape(m, nb, T2_BLOCK).astype(np.int64),
                   t.reshape(n, nb, T2_BLOCK))
    y = (ib.astype(np.float64) * sc.astype(np.float64)[None, :, :]).sum(axis=2)
    return (y * xs.astype(np.float64)[:, None]).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def route_sort(idx: np.ndarray, gw: np.ndarray, n_experts: int, tile: int):
    """Sort (token, slot) pairs by expert and build the segment tables.

    idx [T,topk] expert ids, gw [T,topk] gate weights. Returns:
      rowmap  int32 [R]  token of each sorted row
      rweight fp32  [R]  gate weight of each sorted row
      pos     int32 [T*topk]  sorted row of (token, slot)
      counts  int32 [E]
      tiles   int32 [ntiles,4]  (expert, first row, rows in tile, 0)
    Experts with no rows produce no tiles, so their weights are never read.
    """
    t, topk = idx.shape
    flat_e = idx.reshape(-1)
    order = np.argsort(flat_e, kind="stable")
    rowmap = (order // topk).astype(np.int32)
    rweight = gw.reshape(-1)[order].astype(np.float32)
    pos = np.empty(t * topk, dtype=np.int32)
    pos[order] = np.arange(t * topk, dtype=np.int32)
    counts = np.bincount(flat_e, minlength=n_experts).astype(np.int32)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    tiles = []
    for e in range(n_experts):
        for r0 in range(int(starts[e]), int(starts[e + 1]), tile):
            tiles.append((e, r0, min(tile, int(starts[e + 1]) - r0), 0))
    return rowmap, rweight, pos, counts, np.array(tiles, dtype=np.int32).reshape(-1, 4)


def ref_moe(x, wg, wu, wd, idx, gw, shared=None):
    """Reference MoE FFN. x [T,H]; wg/wu [E,F,H]; wd [E,H,F]; idx/gw [T,topk].

    shared is an optional (wg,wu,wd) triple of a dense expert added to every token.
    """
    t = x.shape[0]
    out = np.zeros((t, x.shape[1]), dtype=np.float64)
    xd = x.astype(np.float64)
    for i in range(t):
        for j in range(idx.shape[1]):
            e = int(idx[i, j])
            g = wg[e].astype(np.float64) @ xd[i]
            u = wu[e].astype(np.float64) @ xd[i]
            h = silu(g) * u
            out[i] += float(gw[i, j]) * (wd[e].astype(np.float64) @ h)
        if shared is not None:
            g = shared[0].astype(np.float64) @ xd[i]
            u = shared[1].astype(np.float64) @ xd[i]
            out[i] += shared[2].astype(np.float64) @ (silu(g) * u)
    return out.astype(np.float32)
