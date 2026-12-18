"""float64 numpy forward and backward of the training ops in little_vk.trainops.

Shapes follow train/model.py: rows are tokens (m = b * T + t), one KV head serves every
query head, and RoPE pairs element i of a head with element i + hd / 2.
"""
import numpy as np


def embed_rows(emb, tok):
    return emb[tok]


def embed_scatter(de, dx, tok):
    """Backward of embed_rows: add each dx row into its vocabulary row."""
    out = de.copy()
    np.add.at(out, tok, dx)
    return out


def rmsnorm_rinv(x, eps):
    return 1.0 / np.sqrt(np.mean(x * x, axis=-1) + eps)


def rmsnorm(x, g, eps):
    return x * rmsnorm_rinv(x, eps)[:, None] * g


def rmsnorm_bw(x, g, dy, eps):
    r = rmsnorm_rinv(x, eps)[:, None]
    xhat = x * r
    dxhat = dy * g
    dx = r * (dxhat - xhat * np.mean(dxhat * xhat, axis=-1, keepdims=True))
    return dx, np.sum(dy * xhat, axis=0)


def rope(x, cos, sin, heads, hd, inverse=False):
    """Rotate the first `heads` heads of each row; cos and sin are [T, hd/2]."""
    m, h2 = x.shape[0], hd // 2
    pos = np.arange(m) % cos.shape[0]
    c, s = cos[pos][:, None, :], (-sin if inverse else sin)[pos][:, None, :]
    v = x[:, :heads * hd].reshape(m, heads, hd)
    a, b = v[..., :h2], v[..., h2:]
    out = x.copy()
    out[:, :heads * hd] = np.concatenate([a * c - b * s, b * c + a * s], axis=-1).reshape(m, -1)
    return out


def _split_qkv(qkv, t, h, hd):
    b = qkv.shape[0] // t
    q = qkv[:, :h * hd].reshape(b, t, h, hd)
    k = qkv[:, h * hd:(h + 1) * hd].reshape(b, t, hd)
    v = qkv[:, (h + 1) * hd:(h + 2) * hd].reshape(b, t, hd)
    return q, k, v


def _probs(q, k, t, hd):
    """p[b,h,t,s] and lse[b,h,t] of causal attention."""
    s = np.einsum("bthd,bsd->bhts", q, k) / np.sqrt(hd)
    s = np.where(np.tri(t, dtype=bool), s, -np.inf)
    mx = s.max(axis=-1, keepdims=True)
    lse = mx[..., 0] + np.log(np.exp(s - mx).sum(axis=-1))
    return np.exp(s - lse[..., None]), lse


def attn(qkv, t, h, hd):
    """Returns y [M, h*hd] and lse [M, h]."""
    q, k, v = _split_qkv(qkv, t, h, hd)
    p, lse = _probs(q, k, t, hd)
    y = np.einsum("bhts,bsd->bthd", p, v)
    return y.reshape(qkv.shape[0], h * hd), lse.transpose(0, 2, 1).reshape(-1, h)


def attn_bw(qkv, dy, t, h, hd):
    """Returns dqkv [M, (h+2)*hd] and c [M, h], c[t] = sum_s p[t,s] g[t,s]."""
    q, k, v = _split_qkv(qkv, t, h, hd)
    b = q.shape[0]
    dy4 = dy.reshape(b, t, h, hd)
    p, _ = _probs(q, k, t, hd)
    g = np.einsum("bthd,bsd->bhts", dy4, v)
    c = (p * g).sum(axis=-1)
    ds = p * (g - c[..., None])
    scale = 1.0 / np.sqrt(hd)
    dq = np.einsum("bhts,bsd->bthd", ds, k) * scale
    dk = np.einsum("bhts,bthd->bsd", ds, q) * scale
    dv = np.einsum("bhts,bthd->bsd", p, dy4)
    dqkv = np.concatenate([dq.reshape(b * t, -1), dk.reshape(b * t, hd), dv.reshape(b * t, hd)], axis=1)
    return dqkv, c.transpose(0, 2, 1).reshape(-1, h)


def _row_spans(rows, t, h, blk):
    """For row r = m * h + head of the stacked score matrix: keep[r, s] is True where the row sees key s
    (s <= m % t), and live[r, s] where the row pass writes, up to the end of the row's block of blk tokens."""
    tq = ((np.arange(rows) // h) % t)[:, None]
    s = np.arange(t)[None, :]
    return s <= tq, s < np.minimum(t, (tq // blk + 1) * blk)


def attn_softmax(s, t, h, hd, blk):
    """Probabilities from the raw scores q.k of the stacked matrix s [M*h, t]. Columns past the block stay."""
    keep, live = _row_spans(s.shape[0], t, h, blk)
    x = np.where(keep, s / np.sqrt(hd), -np.inf)
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return np.where(live, e / e.sum(axis=1, keepdims=True), s)


def attn_softmax_bw(p, g, t, h, hd, blk):
    """dS of the stacked matrices p and g = dy.v, scale included. Columns past the block stay."""
    keep, live = _row_spans(p.shape[0], t, h, blk)
    c = np.where(keep, p * g, 0.0).sum(axis=1, keepdims=True)
    return np.where(keep, p * (g - c) / np.sqrt(hd), np.where(live, 0.0, g))


def copy_cols(src, k):
    return src[:, :k].copy()


def swiglu(gu, f):
    g, u = gu[:, :f], gu[:, f:2 * f]
    return g / (1.0 + np.exp(-g)) * u


def swiglu_bw(gu, dout, f):
    g, u = gu[:, :f], gu[:, f:2 * f]
    s = 1.0 / (1.0 + np.exp(-g))
    return np.concatenate([dout * u * s * (1.0 + g * (1.0 - s)), dout * g * s], axis=1)


def axpy(a, x, y):
    return y + a * x


def softmax_ce(logits, tgt):
    """Row losses and d(mean loss)/d logits."""
    m = logits.shape[0]
    mx = logits.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(logits - mx).sum(axis=1))
    d = np.exp(logits - lse[:, None])
    loss = lse - logits[np.arange(m), tgt]
    d[np.arange(m), tgt] -= 1.0
    return loss, d / m


def sumsq(x):
    return float(np.sum(x * x))


def adamw(p, g, m, v, lr, wd, scale, b1, b2, c1, c2, eps):
    """One update of train/optim.py ManualAdamW with the gradient pre-scaled by the clip."""
    g = g * scale
    if wd:
        p = p * (1.0 - lr * wd)
    m = b1 * m + (1.0 - b1) * g
    v = b2 * v + (1.0 - b2) * g * g
    p = p - lr / c1 * m / (np.sqrt(v / c2) + eps)
    return p, m, v
