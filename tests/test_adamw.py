"""The device optimizer (little_vk.adamw) against a float64 clip and ManualAdamW (train/optim.py:26).

C3.1: after n steps every parameter matches the reference. C3.2: the clip scale is
min(1, clip / (norm + 1e-6)). A3: loss and optimizer step together move at most 128 KiB each way.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
import pytest

import ref_decoder
from little_vk.adamw import DeviceAdamW
from little_vk.host import Buf, Cmd
from little_vk.kernels import rms_rel_err
from little_vk.trainstep import TrainStep
from test_trainstep import RUN_F, SMALL, make_params, make_tokens, param_shapes, widen

BOUND = 1e-4
KIB = 1024
SEED = 20261118
WEIGHT_DECAY = 0.1
BETAS = (0.9, 0.95)
LRS = (3e-3, 2e-3, 1e-3)


class RefAdamW:
    """Clip, then ManualAdamW, in float64. Decay applies to parameters with ndim >= 2."""

    def __init__(self, shapes, weight_decay, betas, eps):
        self.wd, self.betas, self.eps, self.t = weight_decay, betas, eps, 0
        self.m = {n: np.zeros(s) for n, s in shapes.items()}
        self.v = {n: np.zeros(s) for n, s in shapes.items()}

    def step(self, params, grads, lr, clip):
        """Updates `params` in place and returns the gradient norm before the clip."""
        norm = global_norm(grads)
        scale = min(1.0, clip / (norm + 1e-6))
        b1, b2 = self.betas
        self.t += 1
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for n, p in params.items():
            g = grads[n] * scale
            if p.ndim >= 2:
                p *= 1 - lr * self.wd
            self.m[n] = self.m[n] * b1 + (1 - b1) * g
            self.v[n] = self.v[n] * b2 + (1 - b2) * g * g
            p -= lr / c1 * self.m[n] / (np.sqrt(self.v[n] / c2) + self.eps)
        return norm


def global_norm(grads):
    return float(np.sqrt(sum(np.sum(g.astype(np.float64) ** 2) for g in grads.values())))


def worst_error(step, want):
    """The largest relative RMS error over the parameters, after naming any that break the bound."""
    got = step.get_params()
    errs = {n: rms_rel_err(got[n], want[n]) for n in want}
    bad = {n: f"{e:.2e}" for n, e in errs.items() if e > BOUND}
    assert not bad, bad
    return max(errs.values())


@dataclass(frozen=True)
class Case:
    eps: float
    # The clip of each step, as a multiple of that step's gradient norm. Below 1 clips.
    clip_factors: tuple


# A varying scale across steps is what the moments feel: Adam alone cancels one constant scale.
CASES = {
    "clip_active": Case(1e-8, (0.3, 0.6, 3.0)),
    "clip_inactive": Case(1e-8, (2.0, 2.0, 2.0)),
    # With eps near the gradient size the update depends on the scale in step 1 as well.
    "large_eps": Case(1e-3, (0.3, 0.3, 0.3)),
}


def run_steps(ctx, case):
    """Three steps of loss and optimizer on the small decoder. Returns the worst parameter error of each."""
    batch, seq = 2, 24
    rng = np.random.default_rng(SEED)
    params = make_params(rng, param_shapes(SMALL))
    want_p = widen(params)
    ref = RefAdamW(param_shapes(SMALL), WEIGHT_DECAY, BETAS, case.eps)
    errs = []
    with ctx.scope():
        step = TrainStep(ctx, SMALL, batch, seq)
        step.set_params(params)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, case.eps)
        for lr, factor in zip(LRS, case.clip_factors):
            tokens = make_tokens(rng, SMALL, batch, seq)
            step.loss(tokens)
            _, grads = ref_decoder.loss_and_grads(want_p, tokens, SMALL)
            clip = factor * global_norm(grads)
            got_norm = opt.step(lr, clip)
            want_norm = ref.step(want_p, grads, lr, clip)
            assert abs(got_norm - want_norm) <= 1e-5 * want_norm, (got_norm, want_norm)
            errs.append(worst_error(step, want_p))
    return errs


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_sc7_c3_1_three_steps_match_reference(ctx, case):
    run_steps(ctx, case)


def test_c3_1_run_f_three_steps_match_reference(ctx):
    """The reference clips and updates the gradients that the device step produced, not float64 ones.

    Adam divides by sqrt(v), so an entry whose gradient is near eps and far below the tensor RMS
    moves by about lr whatever its size. The float32 gradient error of the step (3e-6 of the RMS) flips
    a few such entries, and the float64 gradient then gives 1.2e-4 on blocks.0.mlp.down.weight after
    one step. That is the step's gradient error and not the optimizer's, and C2.1 bounds it. The
    float64 reference of run F also takes 22 s per gradient.
    """
    batch, seq = 8, 512
    rng = np.random.default_rng(SEED)
    params = make_params(rng, param_shapes(RUN_F))
    want_p = widen(params)
    ref = RefAdamW(param_shapes(RUN_F), WEIGHT_DECAY, BETAS, 1e-8)
    with ctx.scope():
        step = TrainStep(ctx, RUN_F, batch, seq)
        step.set_params(params)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        for lr, factor in zip(LRS, (0.5, 0.5, 4.0)):
            step.loss(make_tokens(rng, RUN_F, batch, seq))
            grads = {n: step.grads[n].read(np.float32, math.prod(s)).reshape(s).astype(np.float64)
                     for n, s in step.shapes.items()}
            clip = factor * global_norm(grads)
            got_norm = opt.step(lr, clip)
            want_norm = ref.step(want_p, grads, lr, clip)
            assert abs(got_norm - want_norm) <= 1e-6 * want_norm, (got_norm, want_norm)
            worst_error(step, want_p)


def written_grads(step, rng, scale):
    """Gives the step gradients of a chosen size and returns them in float64, with no backward pass."""
    grads = {n: scale * rng.standard_normal(s) for n, s in step.shapes.items()}
    for n, g in grads.items():
        step.grads[n].write(g.astype(np.float32))
    return {n: g.astype(np.float32).astype(np.float64) for n, g in grads.items()}


@pytest.mark.parametrize("label,factor", [("above_clip", 0.25), ("below_clip", 4.0)])
def test_sc8_c3_2_clip_scale_matches_reference(ctx, rng, label, factor):
    """eps = 1 keeps the update linear in the gradient, so the scale shows in the parameters."""
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        grads = written_grads(step, rng, 0.05)
        norm = global_norm(grads)
        clip = factor * norm
        assert (norm > clip) == (label == "above_clip")
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1.0)
        assert abs(opt.norm() - norm) <= 1e-6 * norm
        want_p = widen(params)
        want_norm = RefAdamW(step.shapes, WEIGHT_DECAY, BETAS, 1.0).step(want_p, grads, 0.1, clip)
        assert abs(opt.step(0.1, clip) - want_norm) <= 1e-6 * norm
        worst_error(step, want_p)
        for n, g in grads.items():
            assert np.array_equal(step.grads[n].read(np.float32, g.size).reshape(g.shape), g.astype(np.float32))


def test_decay_applies_only_to_matrices(ctx, rng):
    """With zero gradients the moments stay zero, so only the decay changes a parameter."""
    lr, wd = 0.1, 0.5
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        for g in step.grads.values():
            g.fill(0)
        assert DeviceAdamW(step, wd, BETAS, 1e-8).step(lr, 1.0) == 0.0
        got = step.get_params()
        for n, p in params.items():
            if p.ndim >= 2:
                assert rms_rel_err(got[n], p.astype(np.float64) * (1 - lr * wd)) <= 1e-6, n
                assert not np.array_equal(got[n], p), n
            else:
                assert np.array_equal(got[n], p), n


def test_norm_does_not_touch_the_state(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        grads = written_grads(step, rng, 1.0)
        first = opt.norm()
        assert abs(first - global_norm(grads)) <= 1e-6 * first
        assert opt.norm() == first
        assert opt.t == 0
        assert all(np.array_equal(step.get_params()[n], params[n]) for n in params)


def test_moments_start_at_zero_and_take_two_buffers_per_parameter(ctx):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        assert opt.m.keys() == opt.v.keys() == step.params.keys()
        assert opt.nbytes == 2 * sum(b.nbytes for b in step.params.values())
        for buf in (*opt.m.values(), *opt.v.values()):
            assert not buf.read(np.float32, buf.nbytes // 4).any()


def test_step_makes_two_submits_and_no_device_transfer(ctx, rng, monkeypatch):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        step.set_params(make_params(rng, step.shapes))
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        step.loss(make_tokens(rng, SMALL, 2, 8))
        calls = {"submit": 0, "write": 0, "device_read": 0}
        submit, write, read = Cmd.submit, Buf.write, Buf.read

        def counted_submit(self, wait=True):
            calls["submit"] += 1
            return submit(self, wait)

        def counted_write(self, arr, offset=0):
            calls["write"] += 1
            return write(self, arr, offset)

        def counted_read(self, dtype, count, offset=0):
            calls["device_read"] += not self.host
            return read(self, dtype, count, offset)

        monkeypatch.setattr(Cmd, "submit", counted_submit)
        monkeypatch.setattr(Buf, "write", counted_write)
        monkeypatch.setattr(Buf, "read", counted_read)
        opt.step(1e-3, 1.0)
        monkeypatch.undo()
        assert calls == {"submit": 2, "write": 0, "device_read": 0}


def test_a3_loss_and_step_host_traffic_bound(ctx, rng, monkeypatch):
    with ctx.scope():
        step = TrainStep(ctx, RUN_F, 8, 512)
        step.set_params(make_params(rng, step.shapes))
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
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
        norm = opt.step(1e-3, 1.0)
        monkeypatch.undo()
        assert np.isfinite(loss) and np.isfinite(norm)
        assert 0 < traffic["up"] <= 128 * KIB, traffic
        assert 0 < traffic["down"] <= 128 * KIB, traffic


BAD_ARGS = {
    "negative_decay": dict(weight_decay=-0.1),
    "beta1_one": dict(betas=(1.0, 0.95)),
    "beta2_negative": dict(betas=(0.9, -0.1)),
    "beta_count": dict(betas=(0.9,)),
    "zero_eps": dict(eps=0.0),
    "nan_eps": dict(eps=float("nan")),
    "nan_decay": dict(weight_decay=float("nan")),
    "eps_over_float32": dict(eps=1e39),
    "eps_under_float32": dict(eps=1e-50),
}


@pytest.mark.parametrize("bad", BAD_ARGS.values(), ids=BAD_ARGS.keys())
def test_bad_constructor_arguments_raise_value_error(ctx, bad):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        owned = len(ctx._owned)
        with pytest.raises(ValueError):
            DeviceAdamW(step, **{"weight_decay": 0.1, "betas": BETAS, "eps": 1e-8, **bad})
        assert len(ctx._owned) == owned


def test_a_step_that_is_not_a_trainstep_raises_value_error(ctx):
    with pytest.raises(ValueError, match="TrainStep"):
        DeviceAdamW(object(), 0.1, BETAS, 1e-8)


@pytest.mark.parametrize("lr,clip", [(-1e-3, 1.0), (float("nan"), 1.0), (float("inf"), 1.0),
                                     (1e-3, 0.0), (1e-3, -1.0), (1e-3, float("nan")),
                                     # lr is a finite float32 but lr / (1 - beta1) is not.
                                     (1e39, 1.0), (1e38, 1.0)])
def test_bad_step_arguments_raise_value_error_and_leave_the_state(ctx, rng, lr, clip):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        with pytest.raises(ValueError):
            opt.step(lr, clip)
        assert opt.t == 0
        assert all(np.array_equal(step.get_params()[n], params[n]) for n in params)


@pytest.mark.parametrize("weight_decay,lr,ok", [(1e30, 1e10, False), (0.1, 1e37, True)],
                         ids=["decay_factor_over_float32", "update_constants_at_float32"])
def test_the_folded_constants_must_fit_float32(ctx, rng, weight_decay, lr, ok):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, weight_decay, BETAS, 1e-8)
        if ok:
            assert opt.step(lr, 1.0) > 0 and opt.t == 1
            return
        with pytest.raises(ValueError, match="float32"):
            opt.step(lr, 1.0)
        assert opt.t == 0
        assert all(np.array_equal(step.get_params()[n], params[n]) for n in params)


def test_a_non_finite_gradient_stops_the_step_before_any_write(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        written_grads(step, rng, 1.0)
        step.grads["norm.weight"].write(np.full(SMALL.hidden, np.nan, np.float32))
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        with pytest.raises(FloatingPointError):
            opt.step(1e-3, 1.0)
        assert opt.t == 0
        assert all(np.array_equal(step.get_params()[n], params[n]) for n in params)


def moments(opt):
    """The moments of `opt` read from the device, by name."""
    shapes = opt.model.shapes
    return {k: {n: b.read(np.float32, opt.sizes[n]).reshape(shapes[n]) for n, b in getattr(opt, k).items()}
            for k in ("m", "v")}


def same_moments(a, b):
    return all(np.array_equal(a[k][n], b[k][n]) for k in ("m", "v") for n in a[k])


def test_sc12_c6_1_state_round_trip(ctx, rng):
    """After three steps a new optimizer on the same parameters, with the loaded state, steps bit-equally."""
    batch, seq = 2, 8
    with ctx.scope():
        step = TrainStep(ctx, SMALL, batch, seq)
        step.set_params(make_params(rng, step.shapes))
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        for lr in LRS:
            step.loss(make_tokens(rng, SMALL, batch, seq))
            opt.step(lr, 0.5)
        sd = opt.state_dict()
        assert sd.keys() == {"t", "m", "v"} and sd["t"] == 3 and isinstance(sd["t"], int)
        for key in ("m", "v"):
            assert list(sd[key]) == opt.names
            for n, a in sd[key].items():
                assert a.dtype == np.float32 and a.shape == step.shapes[n], (key, n)
        assert any(a.any() for a in sd["m"].values()) and any(a.any() for a in sd["v"].values())

        other = TrainStep(ctx, SMALL, batch, seq)
        other.set_params(step.get_params())
        again = DeviceAdamW(other, WEIGHT_DECAY, BETAS, 1e-8)
        again.load_state_dict(sd)
        assert again.t == opt.t == 3
        assert same_moments(moments(again), moments(opt))

        tokens = make_tokens(rng, SMALL, batch, seq)
        step.loss(tokens)
        other.loss(tokens)
        assert again.step(1e-3, 0.5) == opt.step(1e-3, 0.5)
        got, want = other.get_params(), step.get_params()
        assert all(np.array_equal(got[n], want[n]) for n in want)
        assert again.t == opt.t == 4 and same_moments(moments(again), moments(opt))


def test_state_dict_is_a_copy_of_the_device_state(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        written_grads(step, rng, 1.0)
        opt.step(1e-3, 1.0)
        sd = opt.state_dict()
        for a in (*sd["m"].values(), *sd["v"].values()):
            a[...] = 7.0
        assert not any((b == 7.0).any() for b in moments(opt)["m"].values())


def bad_states():
    def drop(d, name):
        return {n: a for n, a in d.items() if n != name}

    def swap(sd, key, name, value):
        return {**sd, key: {**sd[key], name: value}}

    first = "blocks.0.attn.qkv.weight"
    return {
        "not_a_dict": lambda sd: list(sd),
        "missing_t": lambda sd: drop(sd, "t"),
        "missing_v": lambda sd: drop(sd, "v"),
        "extra_key": lambda sd: {**sd, "kind": "vkstep"},
        "negative_t": lambda sd: {**sd, "t": -1},
        "float_t": lambda sd: {**sd, "t": 2.0},
        "bool_t": lambda sd: {**sd, "t": True},
        "string_t": lambda sd: {**sd, "t": "3"},
        "m_is_a_list": lambda sd: {**sd, "m": list(sd["m"].values())},
        "missing_m_name": lambda sd: {**sd, "m": drop(sd["m"], first)},
        "missing_v_name": lambda sd: {**sd, "v": drop(sd["v"], "norm.weight")},
        "extra_m_name": lambda sd: swap(sd, "m", "blocks.9.extra", np.zeros(4, np.float32)),
        "wrong_m_shape": lambda sd: swap(sd, "m", first, np.zeros(sd["m"][first].size, np.float32)),
        # The first m is valid, so a check made while writing would change it before it finds this.
        "wrong_v_shape": lambda sd: swap(sd, "v", "norm.weight", np.zeros(3, np.float32)),
        "not_numbers": lambda sd: swap(sd, "v", "norm.weight", np.full(sd["v"]["norm.weight"].shape, "a")),
    }


@pytest.mark.parametrize("name", bad_states().keys())
def test_bad_state_raises_value_error_and_writes_nothing(ctx, rng, name):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        written_grads(step, rng, 1.0)
        opt.step(1e-3, 1.0)
        sd = opt.state_dict()
        before, t = moments(opt), opt.t
        fresh = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        # The loaded values differ from the device values, so a partial write shows.
        good = {"t": 5, "m": {n: a + 1 for n, a in sd["m"].items()}, "v": {n: a + 1 for n, a in sd["v"].items()}}
        with pytest.raises(ValueError):
            fresh.load_state_dict(bad_states()[name](good))
        assert fresh.t == 0 and not any(a.any() for k in ("m", "v") for a in moments(fresh)[k].values())
        assert opt.t == t and same_moments(moments(opt), before)


def test_load_accepts_float64_arrays_of_the_right_shape(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        sd = {"t": 0, "m": {n: np.full(s, 0.25) for n, s in step.shapes.items()},
              "v": {n: np.full(s, 0.5) for n, s in step.shapes.items()}}
        opt.load_state_dict(sd)
        got = opt.state_dict()
        assert all((a == 0.25).all() and a.dtype == np.float32 for a in got["m"].values())
        assert all((a == 0.5).all() for a in got["v"].values())


def buffers_of(ctx):
    return [o for o in ctx._owned if isinstance(o, Buf)]


def test_without_accumulate_there_is_no_accumulator_and_no_extra_buffer(ctx):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        before = len(buffers_of(ctx))
        plain = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        plain_buffers = len(buffers_of(ctx)) - before
        acc = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        acc_buffers = len(buffers_of(ctx)) - before - plain_buffers
        assert plain.acc is None and plain.nbytes == 2 * sum(b.nbytes for b in step.params.values())
        assert acc_buffers == plain_buffers + len(step.params)
        assert acc.acc.keys() == step.params.keys()
        assert acc.nbytes == 3 * sum(b.nbytes for b in step.params.values())
        for buf in acc.acc.values():
            assert not buf.read(np.float32, buf.nbytes // 4).any()
        with pytest.raises(ValueError, match="accumulate"):
            plain.accumulate_grads(1.0)


@pytest.mark.parametrize("accumulate", [False, True], ids=["plain", "accumulate"])
def test_a_parameter_past_the_grid_limit_raises_before_any_buffer(ctx, accumulate):
    # embed.weight has 32800 * 512 = 16,793,600 elements: adamw and axpy need 65,600 workgroups for it. The
    # step that TrainStep builds for it is small, because the batch is one sequence of 16 tokens.
    dims = replace(SMALL, vocab_size=32800, hidden=512, n_layers=1, ffn=64, ctx=16)
    with ctx.scope():
        step = TrainStep(ctx, dims, 1, 16)
        before = len(buffers_of(ctx))
        with pytest.raises(ValueError, match=r"embed\.weight.*65535"):
            DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=accumulate)
        assert len(buffers_of(ctx)) == before


@pytest.mark.parametrize("weights", [(0.5, 0.5), (0.25, 0.75), (1 / 3, 1 / 3, 1 / 3), (1.0,)],
                         ids=["halves", "quarters", "thirds", "one"])
def test_accumulated_weights_that_sum_to_one_give_the_plain_step(ctx, rng, weights):
    """The same gradient in every pass: the accumulated mean is the gradient up to float32 rounding."""
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        written_grads(step, rng, 0.05)
        clip = 0.5 * global_norm({n: step.grads[n].read(np.float32, math.prod(s)).astype(np.float64)
                                  for n, s in step.shapes.items()})
        plain = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8)
        want_norm = plain.step(1e-3, clip)
        want = step.get_params()
        step.set_params(params)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        for w in weights:
            opt.accumulate_grads(w)
        assert abs(opt.norm() - want_norm) <= 1e-6 * want_norm
        assert abs(opt.step(1e-3, clip) - want_norm) <= 1e-6 * want_norm
        got = step.get_params()
        assert max(rms_rel_err(got[n], want[n]) for n in want) <= 1e-6
        assert opt.t == 1


def test_accumulated_passes_with_different_gradients_add_by_weight(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        first = written_grads(step, rng, 0.05)
        opt.accumulate_grads(0.25)
        second = written_grads(step, rng, 0.05)
        opt.accumulate_grads(0.75)
        mean = {n: 0.25 * first[n] + 0.75 * second[n] for n in first}
        assert abs(opt.norm() - global_norm(mean)) <= 1e-6 * global_norm(mean)
        want_p = widen(params)
        want_norm = RefAdamW(step.shapes, WEIGHT_DECAY, BETAS, 1e-8).step(want_p, mean, 1e-3, 1.0)
        assert abs(opt.step(1e-3, 1.0) - want_norm) <= 1e-6 * want_norm
        worst_error(step, want_p)


def test_the_step_empties_the_accumulator(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        step.set_params(make_params(rng, step.shapes))
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        written_grads(step, rng, 1.0)
        opt.accumulate_grads(1.0)
        assert any(b.read(np.float32, opt.sizes[n]).any() for n, b in opt.acc.items())
        opt.step(1e-3, 1.0)
        assert all(not b.read(np.float32, opt.sizes[n]).any() for n, b in opt.acc.items())
        before = step.get_params()
        with pytest.raises(ValueError, match="accumulate"):
            opt.step(1e-3, 1.0)
        assert opt.t == 1
        assert all(np.array_equal(step.get_params()[n], before[n]) for n in before)
        # A second cycle starts from zero, so its norm is that of its own gradient alone.
        written_grads(step, rng, 1.0)
        opt.accumulate_grads(1.0)
        norm = opt.norm()
        assert abs(norm - global_norm({n: step.grads[n].read(np.float32, math.prod(s)).astype(np.float64)
                                       for n, s in step.shapes.items()})) <= 1e-6 * norm


def test_step_with_nothing_accumulated_raises_and_changes_nothing(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        with pytest.raises(ValueError, match="accumulate_grads"):
            opt.step(1e-3, 1.0)
        assert opt.t == 0
        assert all(np.array_equal(step.get_params()[n], params[n]) for n in params)


@pytest.mark.parametrize("weight", [0.0, -0.5, float("nan"), float("inf"), "x", 1e39, 1e-50])
def test_bad_accumulate_weight_raises_value_error_and_adds_nothing(ctx, rng, weight):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        with pytest.raises(ValueError):
            opt.accumulate_grads(weight)
        assert all(not b.read(np.float32, opt.sizes[n]).any() for n, b in opt.acc.items())
        with pytest.raises(ValueError, match="accumulate_grads"):
            opt.step(1e-3, 1.0)


def test_a_bad_lr_keeps_the_accumulated_gradients(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        step.set_params(make_params(rng, step.shapes))
        grads = written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        opt.accumulate_grads(1.0)
        with pytest.raises(ValueError):
            opt.step(-1.0, 1.0)
        assert abs(opt.norm() - global_norm(grads)) <= 1e-6 * global_norm(grads)
        opt.step(1e-3, 1.0)
        assert opt.t == 1


def test_a_non_finite_accumulated_gradient_stops_the_step_and_empties_the_accumulator(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        params = make_params(rng, step.shapes)
        step.set_params(params)
        written_grads(step, rng, 1.0)
        step.grads["norm.weight"].write(np.full(SMALL.hidden, np.nan, np.float32))
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        opt.accumulate_grads(1.0)
        with pytest.raises(FloatingPointError):
            opt.step(1e-3, 1.0)
        assert opt.t == 0
        assert all(np.array_equal(step.get_params()[n], params[n]) for n in params)
        assert all(not b.read(np.float32, opt.sizes[n]).any() for n, b in opt.acc.items())
        with pytest.raises(ValueError, match="accumulate_grads"):
            opt.step(1e-3, 1.0)


def test_clear_accumulated_drops_the_pending_gradients(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        opt.accumulate_grads(1.0)
        opt.clear_accumulated()
        assert all(not b.read(np.float32, opt.sizes[n]).any() for n, b in opt.acc.items())
        with pytest.raises(ValueError, match="accumulate_grads"):
            opt.step(1e-3, 1.0)


def test_state_dict_refuses_while_gradients_are_pending(ctx, rng):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        opt.accumulate_grads(1.0)
        with pytest.raises(ValueError, match="accumulated"):
            opt.state_dict()


def test_accumulating_costs_one_submit_a_pass_and_the_step_keeps_its_two(ctx, rng, monkeypatch):
    with ctx.scope():
        step = TrainStep(ctx, SMALL, 2, 8)
        step.set_params(make_params(rng, step.shapes))
        written_grads(step, rng, 1.0)
        opt = DeviceAdamW(step, WEIGHT_DECAY, BETAS, 1e-8, accumulate=True)
        calls = {"submit": 0, "write": 0, "fill": 0, "device_read": 0}
        submit, write, fill, read = Cmd.submit, Buf.write, Buf.fill, Buf.read

        def counted_submit(self, wait=True):
            calls["submit"] += 1
            return submit(self, wait)

        def counted_write(self, arr, offset=0):
            calls["write"] += 1
            return write(self, arr, offset)

        def counted_fill(self, value=0):
            calls["fill"] += 1
            return fill(self, value)

        def counted_read(self, dtype, count, offset=0):
            calls["device_read"] += not self.host
            return read(self, dtype, count, offset)

        monkeypatch.setattr(Cmd, "submit", counted_submit)
        monkeypatch.setattr(Buf, "write", counted_write)
        monkeypatch.setattr(Buf, "fill", counted_fill)
        monkeypatch.setattr(Buf, "read", counted_read)
        opt.accumulate_grads(0.5)
        assert calls == {"submit": 1, "write": 0, "fill": 0, "device_read": 0}
        opt.accumulate_grads(0.5)
        assert calls["submit"] == 2
        opt.step(1e-3, 1.0)
        monkeypatch.undo()
        assert calls == {"submit": 4, "write": 0, "fill": 0, "device_read": 0}
