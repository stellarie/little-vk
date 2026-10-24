"""The recorded nano decode stack against a numpy step, and the submit strategies against each other."""
import numpy as np
import pytest

from little_vk.decode import DecodeNet
from little_vk.kernels import F16, F32, FORMATS, Q8, T2, rms_rel_err


@pytest.mark.parametrize("fmt", FORMATS)
def test_step_matches_reference(ctx, fmt):
    net = DecodeNet(ctx, fmt, layers=3)
    for tok in (5, 1234, 8000):
        logits, nxt = net.run_once(tok)
        ref, ref_next = net.reference(tok)
        assert np.isfinite(logits).all()
        err = rms_rel_err(logits, ref.astype(np.float64))
        cos = float(np.dot(logits, ref) / (np.linalg.norm(logits) * np.linalg.norm(ref)))
        if fmt in (F32, F16):
            assert err < 1e-4
            assert nxt == ref_next
        else:
            # Activation quantization at every projection; error compounds over layers.
            assert err < 0.08 and cos > 0.995
            assert nxt in np.argsort(ref)[-3:]


@pytest.mark.parametrize("fmt", [F32, Q8, T2])
def test_multi_token_cmd_equals_repeated_steps(ctx, fmt):
    net = DecodeNet(ctx, fmt, layers=2)
    net.reset(11)
    toks = []
    for _ in range(4):
        cmd = net.token_cmd(1, readback=False)
        cmd.submit()
        toks.append(int(net.tok.read(np.int32, 1)[0]))
    net.reset(11)
    cmd = net.token_cmd(4, readback=False)
    cmd.submit()
    assert int(net.tok.read(np.int32, 1)[0]) == toks[-1]


@pytest.mark.parametrize("fmt", [F32, Q8])
def test_per_op_and_per_layer_submits_equal_one_submit(ctx, fmt):
    net = DecodeNet(ctx, fmt, layers=2)
    net.reset(21)
    net.token_cmd(1, readback=False).submit()
    want = net.logits.read(np.float32, net.vocab)
    for cmds in (net.op_cmds(), net.layer_cmds()):
        net.reset(21)
        for c in cmds:
            c.submit(wait=False)
        ctx.wait_idle()
        np.testing.assert_array_equal(net.logits.read(np.float32, net.vocab), want)


def test_dispatch_counts(ctx):
    assert DecodeNet(ctx, F32, layers=6).n_dispatches() == 6 * 8 + 4
    assert DecodeNet(ctx, Q8, layers=6).n_dispatches() == 6 * 9 + 4
