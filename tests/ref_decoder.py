"""float64 numpy forward and backward of the dense decoder of train/model.py, built from ref_ops.

`d` is any object with the Dims fields of little_vk.trainstep. Parameter names are the torch
state_dict names, weights are [out, in], and the head ties to the embedding.
"""
import numpy as np

import ref_ops as ref


def rope_tables(hd, t, theta):
    ang = np.arange(t)[:, None] * theta ** (-np.arange(0, hd, 2) / hd)[None, :]
    return np.cos(ang), np.sin(ang)


def loss_and_grads(p, tokens, d):
    """tokens is int [b, t + 1]. Returns the mean loss and d loss / d p[name] for every parameter."""
    t = tokens.shape[1] - 1
    inp, tgt = tokens[:, :-1].reshape(-1), tokens[:, 1:].reshape(-1)
    nh, hd, f, eps = d.n_heads, d.hidden // d.n_heads, d.ffn, d.eps
    cos, sin = rope_tables(hd, t, d.rope_theta)

    x = ref.embed_rows(p["embed.weight"], inp)
    saved = []
    for i in range(d.n_layers):
        n = f"blocks.{i}."
        h1 = ref.rmsnorm(x, p[n + "n1.weight"], eps)
        qkv = ref.rope(h1 @ p[n + "attn.qkv.weight"].T, cos, sin, nh + 1, hd)
        y, lse = ref.attn(qkv, t, nh, hd)
        mid = x + y @ p[n + "attn.out.weight"].T
        h2 = ref.rmsnorm(mid, p[n + "n2.weight"], eps)
        gu = h2 @ p[n + "mlp.gate_up.weight"].T
        act = ref.swiglu(gu, f)
        saved.append((x, h1, qkv, y, mid, h2, gu, act))
        x = mid + act @ p[n + "mlp.down.weight"].T
    hf = ref.rmsnorm(x, p["norm.weight"], eps)
    losses, dlogits = ref.softmax_ce(hf @ p["embed.weight"].T, tgt)

    g = {"embed.weight": dlogits.T @ hf}
    dx, g["norm.weight"] = ref.rmsnorm_bw(x, p["norm.weight"], dlogits @ p["embed.weight"], eps)
    for i in reversed(range(d.n_layers)):
        n = f"blocks.{i}."
        xin, h1, qkv, y, mid, h2, gu, act = saved[i]
        g[n + "mlp.down.weight"] = dx.T @ act
        dgu = ref.swiglu_bw(gu, dx @ p[n + "mlp.down.weight"], f)
        g[n + "mlp.gate_up.weight"] = dgu.T @ h2
        dn2, g[n + "n2.weight"] = ref.rmsnorm_bw(mid, p[n + "n2.weight"], dgu @ p[n + "mlp.gate_up.weight"], eps)
        dmid = dx + dn2
        g[n + "attn.out.weight"] = dmid.T @ y
        dqkv, _ = ref.attn_bw(qkv, dmid @ p[n + "attn.out.weight"], t, nh, hd)
        dqkv = ref.rope(dqkv, cos, sin, nh + 1, hd, inverse=True)
        g[n + "attn.qkv.weight"] = dqkv.T @ h1
        dn1, g[n + "n1.weight"] = ref.rmsnorm_bw(xin, p[n + "n1.weight"], dqkv @ p[n + "attn.qkv.weight"], eps)
        dx = dmid + dn1
    g["embed.weight"] = ref.embed_scatter(g["embed.weight"], dx, inp)
    return float(losses.mean()), g
