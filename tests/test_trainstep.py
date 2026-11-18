"""The device training step (little_vk.trainstep) against the float64 decoder of ref_decoder.py.

C2.1: loss and every gradient match the reference. C2.2: a step moves at most 128 KiB each way
between host and device. C2.3: bad dimensions raise before any buffer exists.
"""
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

import ref_decoder
from little_vk import trainstep
from little_vk.host import Buf
from little_vk.kernels import rms_rel_err
from little_vk.trainstep import Dims, TrainStep

BOUND = 1e-4
FD_STEP = 1e-6
FD_BOUND = 1e-6
SMALL = Dims(vocab_size=256, hidden=64, n_layers=2, n_heads=4, ffn=128, ctx=64, rope_theta=10000.0, eps=1e-6)
RUN_F = Dims(vocab_size=8192, hidden=256, n_layers=6, n_heads=8, ffn=1024, ctx=512, rope_theta=10000.0, eps=1e-6)
KIB = 1024


def param_shapes(dims):
    h, hd = dims.hidden, dims.hidden // dims.n_heads
    shapes = {"embed.weight": (dims.vocab_size, h)}
    for i in range(dims.n_layers):
        n = f"blocks.{i}."
        shapes |= {n + "n1.weight": (h,), n + "attn.qkv.weight": (h + 2 * hd, h), n + "attn.out.weight": (h, h),
                   n + "n2.weight": (h,), n + "mlp.gate_up.weight": (2 * dims.ffn, h),
                   n + "mlp.down.weight": (h, dims.ffn)}
    return shapes | {"norm.weight": (h,)}


def make_params(rng, shapes):
    """Matrices scaled by 1/sqrt(fan_in) keep every activation near unit size."""
    out = {}
    for name, shape in shapes.items():
        if name.endswith("n1.weight") or name.endswith("n2.weight") or name == "norm.weight":
            out[name] = 1.0 + 0.2 * rng.standard_normal(shape)
        elif name == "embed.weight":
            out[name] = 0.1 * rng.standard_normal(shape)
        else:
            out[name] = rng.standard_normal(shape) / np.sqrt(shape[1])
    return {k: v.astype(np.float32) for k, v in out.items()}


def make_tokens(rng, dims, batch, seq):
    """Few distinct ids, so a token repeats within the batch."""
    return rng.integers(0, dims.vocab_size // 8, (batch, seq + 1)).astype(np.int32)


def widen(params):
    return {k: v.astype(np.float64) for k, v in params.items()}


@lru_cache(maxsize=None)
def reference(dims, batch, seq):
    """Parameters, tokens and the float64 loss and gradients. The run F reference takes 22 s, so each case runs once."""
    rng = np.random.default_rng(20261021)
    params = make_params(rng, param_shapes(dims))
    tokens = make_tokens(rng, dims, batch, seq)
    want_loss, want = ref_decoder.loss_and_grads(widen(params), tokens, dims)
    return params, tokens, want_loss, want


def check_parity(ctx, dims, batch, seq, attn):
    """Asserts the bound and returns the loss error and the worst gradient error."""
    params, tokens, want_loss, want = reference(dims, batch, seq)
    with ctx.scope():
        step = TrainStep(ctx, dims, batch, seq, attn=attn)
        assert step.attn == attn
        step.set_params(params)
        got_loss = step.loss(tokens)
        loss_err = rms_rel_err(np.array([got_loss]), np.array([want_loss]))
        assert loss_err <= BOUND, f"loss rms relative error {loss_err:.2e}"
        worst = 0.0
        for name, shape in step.shapes.items():
            got = step.grads[name].read(np.float32, int(np.prod(shape))).reshape(shape)
            err = rms_rel_err(got, want[name])
            assert err <= BOUND, f"{name} rms relative error {err:.2e}"
            worst = max(worst, err)
        return loss_err, worst


@pytest.mark.parametrize("attn", ["gemm", "fused"])
@pytest.mark.parametrize("label,dims,batch,seq", [
    ("small", SMALL, 2, 24),
    ("odd_seq", SMALL, 3, 13),
    ("run_f", RUN_F, 8, 512),
])
def test_sc4_c2_1_loss_and_grads_match_reference(ctx, label, dims, batch, seq, attn):
    check_parity(ctx, dims, batch, seq, attn)


@pytest.mark.parametrize("block", [4, 8])
def test_c2_1_gemm_attention_in_small_blocks_matches_reference(ctx, monkeypatch, block):
    """Blocks of 4 and 8 tokens over 13 and 24 tokens: whole blocks, a partial last block, and rows
    whose block ends before T."""
    monkeypatch.setattr(trainstep, "ATTN_BLOCK", block)
    check_parity(ctx, SMALL, 3, 13, "gemm")
    check_parity(ctx, SMALL, 2, 24, "gemm")


def test_attn_auto_picks_gemm_inside_the_budget_and_fused_outside(ctx, monkeypatch):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        assert step.attn == "gemm"
        assert 0 < step.attn_bytes <= trainstep.ATTN_BUDGET_BYTES
        monkeypatch.setattr(trainstep, "ATTN_BUDGET_BYTES", step.attn_bytes - 1)
        assert TrainStep(ctx, SMALL, 2, 8).attn == "fused"
        assert TrainStep(ctx, SMALL, 2, 8, attn="gemm").attn == "gemm"


def test_attn_auto_falls_back_when_the_head_is_not_a_multiple_of_16(ctx):
    narrow = replace(SMALL, n_heads=8)
    with ctx.scope():
        assert TrainStep(ctx, narrow, 2, 8).attn == "fused"
        with pytest.raises(ValueError, match="head_dim"):
            TrainStep(ctx, narrow, 2, 8, attn="gemm")


def test_attn_rejects_an_unknown_mode_before_allocation(ctx):
    owned = len(ctx._owned)
    with pytest.raises(ValueError, match="attn"):
        TrainStep(ctx, SMALL, 2, 8, attn="flash")
    assert len(ctx._owned) == owned


def test_attn_bytes_is_what_the_attention_path_allocates(ctx):
    def device_bytes():
        return sum(b.nbytes for b in ctx._owned if isinstance(b, Buf))

    with ctx.scope():
        base = device_bytes()
        fused = TrainStep(ctx, SMALL, 2, 8, attn="fused")
        after_fused = device_bytes()
        gemm = TrainStep(ctx, SMALL, 2, 8, attn="gemm")
        assert after_fused - base - fused.attn_bytes == device_bytes() - after_fused - gemm.attn_bytes


def test_c2_1_reference_matches_finite_difference(rng):
    """The device test trusts ref_decoder, so its backward is checked against central differences."""
    params = widen(make_params(rng, param_shapes(SMALL)))
    tokens = make_tokens(rng, SMALL, 2, 6)
    _, grads = ref_decoder.loss_and_grads(params, tokens, SMALL)
    for name, p in params.items():
        entries = [tuple(int(rng.integers(0, s)) for s in p.shape) for _ in range(4)]
        if name == "embed.weight":
            # An embedding row that no token touches has a zero gradient, so sample the rows in use.
            entries = [(int(tokens[0, j]), int(rng.integers(0, p.shape[1]))) for j in range(4)]
        for e in entries:
            hi, lo = p.copy(), p.copy()
            hi[e] += FD_STEP
            lo[e] -= FD_STEP
            fd = (ref_decoder.loss_and_grads({**params, name: hi}, tokens, SMALL)[0]
                  - ref_decoder.loss_and_grads({**params, name: lo}, tokens, SMALL)[0]) / (2 * FD_STEP)
            assert abs(fd - grads[name][e]) <= FD_BOUND + 1e-5 * abs(fd), f"{name}{e}: fd {fd}, ref {grads[name][e]}"


def test_sc5_c2_2_host_traffic_bound(ctx, rng, monkeypatch):
    with ctx.scope():
        step = TrainStep(ctx, RUN_F, 8, 512)
        step.set_params(make_params(rng, step.shapes))
        tokens = make_tokens(rng, RUN_F, 8, 512)
        traffic = {"up": 0, "down": 0}
        write, read = Buf.write, Buf.read

        def counted_write(self, arr, offset=0):
            traffic["up"] += np.ascontiguousarray(arr).nbytes
            return write(self, arr, offset)

        def counted_read(self, dtype, count, offset=0):
            traffic["down"] += np.dtype(dtype).itemsize * count
            return read(self, dtype, count, offset)

        monkeypatch.setattr(Buf, "write", counted_write)
        monkeypatch.setattr(Buf, "read", counted_read)
        loss = step.loss(tokens)
        monkeypatch.undo()
        assert np.isfinite(loss)
        assert 0 < traffic["up"] <= 128 * KIB, traffic
        assert 0 < traffic["down"] <= 128 * KIB, traffic


BAD_DIMS = {
    "hidden": (replace(SMALL, hidden=72), 2, 24, "hidden"),
    "ffn": (replace(SMALL, ffn=120), 2, 24, "ffn"),
    "vocab": (replace(SMALL, vocab_size=250), 2, 24, "vocab_size"),
    "qkv_width": (replace(SMALL, hidden=48, n_heads=8), 2, 24, "qkv width"),
    "heads_dividing": (replace(SMALL, n_heads=5), 2, 24, "n_heads"),
    "odd_head_dim": (replace(SMALL, hidden=48, n_heads=16), 2, 24, "head_dim"),
    "wide_head_dim": (replace(SMALL, hidden=512, n_heads=2), 2, 24, "head_dim"),
    "no_layers": (replace(SMALL, n_layers=0), 2, 24, "n_layers"),
    "seq_past_ctx": (SMALL, 2, SMALL.ctx + 1, "seq"),
    "no_batch": (SMALL, 0, 24, "batch"),
    "no_seq": (SMALL, 2, 0, "seq"),
    "negative_eps": (replace(SMALL, eps=-1.0), 2, 24, "eps"),
    "zero_eps": (replace(SMALL, eps=0.0), 2, 24, "eps"),
    "nan_eps": (replace(SMALL, eps=float("nan")), 2, 24, "eps"),
    "eps_over_float32": (replace(SMALL, eps=1e39), 2, 24, "eps"),
    "eps_under_float32": (replace(SMALL, eps=1e-50), 2, 24, "eps"),
    "zero_rope_theta": (replace(SMALL, rope_theta=0.0), 2, 24, "rope_theta"),
    "negative_rope_theta": (replace(SMALL, rope_theta=-1.0), 2, 24, "rope_theta"),
    "inf_rope_theta": (replace(SMALL, rope_theta=float("inf")), 2, 24, "rope_theta"),
    "rope_theta_over_float32": (replace(SMALL, rope_theta=1e39), 2, 24, "rope_theta"),
    "rope_theta_under_float32": (replace(SMALL, rope_theta=1e-50), 2, 24, "rope_theta"),
    # Dims that pass _validate and fail in an op recorder or a dispatch grid: 65535 workgroups per dimension.
    "vocab_past_grid": (replace(SMALL, vocab_size=65552), 2, 24, "embed_scatter"),
    "rows_past_grid": (replace(SMALL, ctx=32776), 2, 32776, "embed_rows"),
    "rows_times_hidden_past_grid": (replace(SMALL, hidden=1024, n_heads=8, ctx=1024), 16, 1024, "axpy"),
    "hidden_past_grid": (replace(SMALL, hidden=2 ** 21, n_heads=2 ** 14), 1, 1, "rmsnorm_bw_dg"),
    "ffn_past_grid": (replace(SMALL, ffn=2 ** 21), 2, 24, "gemm_f32"),
    # Its logits take 17 GB, which is more than any device allows in one buffer. Every grid is inside 65535.
    "logits_past_alloc": (replace(SMALL, vocab_size=65520, ctx=65520), 1, 65520, "per buffer"),
}


@pytest.mark.parametrize("dims,batch,seq,field", BAD_DIMS.values(), ids=BAD_DIMS.keys())
def test_sc6_c2_3_rejects_bad_dims_before_allocation(ctx, monkeypatch, dims, batch, seq, field):
    owned, made = len(ctx._owned), []
    init = Buf.__init__

    def counting_init(self, *args, **kwargs):
        made.append(args)
        init(self, *args, **kwargs)

    monkeypatch.setattr(Buf, "__init__", counting_init)
    with pytest.raises(ValueError, match=field):
        TrainStep(ctx, dims, batch, seq)
    assert not made, f"{len(made)} device buffers were allocated"
    assert len(ctx._owned) == owned


@pytest.mark.parametrize("dims,batch,seq", [
    (replace(SMALL, vocab_size=65520), 1, 8),
    (replace(SMALL, ctx=65535), 1, 65535),
], ids=["vocab_at_grid", "rows_at_grid"])
def test_dims_at_the_grid_limit_are_accepted(ctx, dims, batch, seq):
    with ctx.scope():
        TrainStep(ctx, dims, batch, seq)


def test_params_round_trip_and_reject_bad_input(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        assert step.shapes == param_shapes(SMALL)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        got = step.get_params()
        assert got.keys() == params.keys()
        assert all(np.array_equal(got[k], params[k]) for k in params)
        with pytest.raises(ValueError, match="embed.weight"):
            step.set_params({**params, "embed.weight": params["embed.weight"][:-1]})
        with pytest.raises(ValueError, match="norm.weight"):
            step.set_params({k: v for k, v in params.items() if k != "norm.weight"})
        with pytest.raises(ValueError, match="token"):
            step.loss(np.full((2, 9), SMALL.vocab_size, np.int32))
        with pytest.raises(ValueError, match="tokens"):
            step.loss(np.zeros((2, 8), np.int32))
