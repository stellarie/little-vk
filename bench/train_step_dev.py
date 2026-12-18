"""Step time of the device-resident training step (little_vk.trainstep, little_vk.adamw).

Defaults are the run F config at batch 8 x 512. Parameters and tokens are random, and no file is
read or written. It times TrainStep.loss alone, then loss + clip + AdamW, after --warmup steps
each, counts the host traffic of one full step, sums the device buffers, and prints one JSON line.

    uv run --project vulkan python vulkan/bench/train_step_dev.py [--attn auto|gemm|fused] [--steps 10]

The script does not import little_vk.benchlib, which needs psutil.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))

from little_vk import Buf, Ctx  # noqa: E402
from little_vk.adamw import DeviceAdamW  # noqa: E402
from little_vk.trainstep import ATTN_MODES, Dims, TrainStep  # noqa: E402

SEED = 20261118


def stats(values, scale: float) -> dict:
    v = np.asarray(values, dtype=np.float64) * scale
    med = float(np.median(v))
    return {"median": med, "min": float(v.min()), "max": float(v.max()),
            "spread_pct": float((v.max() - v.min()) / med * 100.0) if med else 0.0}


def count_traffic(fn) -> tuple[int, int]:
    """Bytes that Buf.write sends and Buf.read returns while fn runs."""
    traffic = {"up": 0, "down": 0}
    write, read = Buf.write, Buf.read

    def counted_write(self, arr, offset=0):
        traffic["up"] += np.ascontiguousarray(arr).nbytes
        return write(self, arr, offset)

    def counted_read(self, dtype, count, offset=0):
        traffic["down"] += np.dtype(dtype).itemsize * count
        return read(self, dtype, count, offset)

    Buf.write, Buf.read = counted_write, counted_read
    try:
        fn()
    finally:
        Buf.write, Buf.read = write, read
    return traffic["up"], traffic["down"]


def count_buffers(ctx: Ctx):
    """Sums the sizes of the buffers that ctx.buffer hands out until the returned function is called."""
    sizes = {"device": 0, "host": 0}
    make = ctx.buffer

    def counted(nbytes, host=False):
        buf = make(nbytes, host)
        sizes["host" if host else "device"] += buf.nbytes
        return buf

    ctx.buffer = counted

    def stop() -> dict:
        del ctx.buffer
        return dict(sizes)

    return stop


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=512, help="context length; --seq may not exceed it")
    ap.add_argument("--rope-theta", type=float, default=10000.0)
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=None, help="tokens per sequence; default --ctx")
    ap.add_argument("--attn", choices=ATTN_MODES, default="auto")
    ap.add_argument("--steps", type=int, default=10, help="timed steps per phase")
    ap.add_argument("--warmup", type=int, default=2, help="untimed steps before each phase")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--device", type=int, default=-1, help="Vulkan device index; -1 picks the default")
    args = ap.parse_args()
    if args.steps < 1 or args.warmup < 0:
        ap.error("--steps must be at least 1 and --warmup at least 0")
    seq = args.seq or args.ctx
    dims = Dims(vocab_size=args.vocab, hidden=args.hidden, n_layers=args.layers, n_heads=args.heads,
                ffn=args.ffn, ctx=args.ctx, rope_theta=args.rope_theta, eps=args.eps)
    rng = np.random.default_rng(SEED)

    with Ctx(device=args.device) as ctx:
        stop = count_buffers(ctx)
        try:
            model = TrainStep(ctx, dims, args.batch, seq, attn=args.attn)
            model.set_params({n: (rng.standard_normal(s) * 0.02).astype(np.float32) if len(s) > 1
                              else np.ones(s, np.float32) for n, s in model.shapes.items()})
            opt = DeviceAdamW(model, args.weight_decay)
        finally:
            buffers = stop()
        tokens = rng.integers(0, dims.vocab_size, (args.batch, seq + 1)).astype(np.int32)
        n_tok = args.batch * seq

        for _ in range(args.warmup):
            model.loss(tokens)
        loss_wall, loss_gpu = [], []
        for _ in range(args.steps):
            t0 = time.perf_counter()
            model.loss(tokens)
            loss_wall.append(time.perf_counter() - t0)
            loss_gpu.append(model.cmd.gpu_us() * 1e-6)

        for _ in range(args.warmup):
            model.loss(tokens)
            opt.step(args.lr, args.clip)
        step_wall = []
        loss = norm = float("nan")
        for _ in range(args.steps):
            t0 = time.perf_counter()
            loss = model.loss(tokens)
            norm = opt.step(args.lr, args.clip)
            step_wall.append(time.perf_counter() - t0)

        up, down = count_traffic(lambda: (model.loss(tokens), opt.step(args.lr, args.clip)))
        dispatches = model.cmd.n_dispatch

    step = stats(step_wall, 1.0)
    out = {
        "device": ctx.info["name"],
        "dims": dims.__dict__, "batch": args.batch, "seq": seq, "tokens_per_step": n_tok,
        "attn_requested": args.attn, "attn": model.attn, "attn_bytes": model.attn_bytes,
        "steps": args.steps, "warmup": args.warmup,
        "loss_wall_ms": stats(loss_wall, 1e3), "gpu_ms": stats(loss_gpu, 1e3),
        "step_wall_ms": stats(step_wall, 1e3),
        "step_s": step["median"], "tok_s": n_tok / step["median"],
        "loss_dispatches": dispatches,
        "host_bytes_up": up, "host_bytes_down": down,
        "device_bytes": buffers["device"], "host_buffer_bytes": buffers["host"],
        "last_loss": loss, "last_norm": norm,
    }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
