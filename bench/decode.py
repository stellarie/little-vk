"""Batch-1 decode: does batching dispatches beat the launch bound?

Same nano-shaped token step, submitted six ways:
  per_op_sync       one submit per dispatch, host waits after each (eager execution)
  per_op_pipelined  one submit per dispatch, one wait per token
  per_layer         one submit per layer (+ embed, head), one wait per token
  one_submit        whole token in one recorded command buffer, one wait, 4-byte readback
  one_submit_queued one_submit resubmitted 64 times before the wait (queue depth 64)
  tokens_per_submit 16 or 64 tokens recorded in one command buffer, one wait

Run from the repository root:
    uv run --project vulkan python vulkan/bench/decode.py [--quick]
Writes vulkan/results/decode.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from little_vk import Ctx  # noqa: E402
from little_vk.benchlib import load_snapshot, summarize, write_json  # noqa: E402
from little_vk.decode import DecodeNet  # noqa: E402
from little_vk.kernels import Dense  # noqa: E402
from little_vk.measure import start_sampler, time_amortized, tune_dense  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPEATS = 5


def tune_roles(ctx, fmt, hidden, ffn, vocab):
    """Fastest GEMV config per layer role at M=1."""
    rng = np.random.default_rng(3)
    roles = {"qkv": (3 * hidden, hidden, False), "o": (hidden, hidden, True),
             "up": (2 * ffn, hidden, False), "down": (hidden, ffn, True), "lm": (vocab, hidden, False)}
    cfg = {}
    for role, (n, k, res) in roles.items():
        with ctx.scope():
            w = rng.standard_normal((n, k)).astype(np.float32) * 0.05
            rbuf = ctx.zeros(pad4(n) * 4) if res else None
            op = Dense(ctx, fmt, w, 1, res=res, res_buf=rbuf, y_buf=rbuf)
            v, sg, _ = tune_dense(ctx, op)
            cfg[role] = (v, sg)
    return cfg


def pad4(n):
    return -(-n // 4) * 4


def per_token_stats(ctx, run, tokens_per_run, repeats=REPEATS):
    """run() returns (wall_s, cpu_s). Returns per-token wall and CPU microseconds."""
    walls, cpus = [], []
    run()  # warm
    for _ in range(repeats):
        w, c = run()
        walls.append(w / tokens_per_run * 1e6)
        cpus.append(c / tokens_per_run * 1e6)
    return summarize(walls), summarize(cpus)


def measure_net(ctx, net: DecodeNet, quick: bool) -> dict:
    scale = 4 if quick else 1
    out = {}
    net.reset(5)
    one = net.token_cmd(1, readback=True)
    one.submit()
    one.submit()
    gpu = [one.gpu_us() for _ in range(1)]
    for _ in range(REPEATS):
        one.submit()
        gpu.append(one.gpu_us())
    out["gpu_us_per_token"] = summarize(gpu[1:])
    out["n_dispatch"] = one.n_dispatch

    # Device time of each op alone (barrier included), summed by op name over layers.
    groups: dict[str, float] = {}
    for _, name, fn in net.ops:
        r = time_amortized(ctx, lambda cmd, i, fn=fn: fn(cmd), repeats=3, target_us=800, max_reps=400)
        groups[name] = groups.get(name, 0.0) + r["median"]
    out["op_breakdown_us"] = groups
    out["op_sum_us"] = sum(groups.values())

    ops = net.op_cmds()
    lay = net.layer_cmds()
    ops_s = net.op_cmds(simultaneous=True)
    lay_s = net.layer_cmds(simultaneous=True)
    n = 60 // scale
    out["per_op_sync"] = stats(*per_token_stats(ctx, lambda: ctx.bench_submit_list(ops, n, True), n))
    out["per_op_pipelined"] = stats(*per_token_stats(ctx, lambda: ctx.bench_submit_list(ops_s, n, False), n))
    out["per_layer_sync"] = stats(*per_token_stats(ctx, lambda: ctx.bench_submit_list(lay, n * 4, True), n * 4))
    out["per_layer"] = stats(*per_token_stats(ctx, lambda: ctx.bench_submit_list(lay_s, n * 4, False), n * 4))

    n1 = 400 // scale
    def run_one():
        w, c, _ = ctx.bench_submit(one, n1, 2, net.tok_host, 4)
        return w, c
    out["one_submit"] = stats(*per_token_stats(ctx, run_one, n1))

    queued = net.token_cmd(1, readback=False, simultaneous=True)
    n2 = 1000 // scale
    def run_q():
        w, c, _ = ctx.bench_submit(queued, n2, 0)
        return w, c
    out["one_submit_queued"] = stats(*per_token_stats(ctx, run_q, n2))

    for tpc in (16, 64):
        big = net.token_cmd(tpc, readback=True)
        n3 = max(8, 200 // tpc // scale * 2)
        def run_big(big=big, n3=n3):
            w, c, _ = ctx.bench_submit(big, n3, 2, net.tok_host, 4)
            return w, c
        out[f"tokens_per_submit_{tpc}"] = stats(*per_token_stats(ctx, run_big, n3 * tpc))
        big.submit()
        out[f"tokens_per_submit_{tpc}"]["gpu_us_per_token"] = big.gpu_us() / tpc
    for k, v in out.items():
        if isinstance(v, dict) and "wall_us" in v:
            v["gpu_busy_pct"] = 100.0 * out["gpu_us_per_token"]["median"] / v["wall_us"]
            v["tokens_per_s"] = 1e6 / v["wall_us"]
    return out


def stats(wall, cpu):
    return {"wall_us": wall["median"], "wall_spread_pct": wall["spread_pct"], "wall_min": wall["min"],
            "wall_max": wall["max"], "cpu_us": cpu["median"], "cpu_cores": cpu["median"] / wall["median"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--formats", default="f32,f16,q8,t2")
    ap.add_argument("--out", default=str(RESULTS / "decode.json"))
    args = ap.parse_args()

    models = [("nano-6L", dict(layers=6, ffn=683)), ("probe-like-2L", dict(layers=2, ffn=704))]
    roof = json.loads((RESULTS / "roofline.json").read_text())
    res = {"models": {}, "launch_fit": roof["launch"]["batched_fit"],
           "submit_sync_us": roof["launch"]["submit_sync"]["wall_us_per_submit"]["median"],
           "submit_pipelined_us": roof["launch"]["submit_pipelined"]["wall_us_per_submit"]["median"],
           "loads": []}
    res["loads"].append(("start", load_snapshot()))
    with Ctx() as ctx:
        sampler = start_sampler(ctx)
        res["device"] = ctx.info
        for mname, kw in models:
            for fmt in args.formats.split(","):
                cfg = tune_roles(ctx, fmt, 256, kw["ffn"], 8192)
                with ctx.scope():
                    net = DecodeNet(ctx, fmt, cfg=cfg, **kw)
                    r = measure_net(ctx, net, args.quick)
                    r["cfg"] = {k: list(v) for k, v in cfg.items()}
                    res["models"].setdefault(mname, {})[fmt] = r
                print(f"{mname:14s} {fmt:3s} disp {r['n_dispatch']:3d} gpu {r['gpu_us_per_token']['median']:7.1f} us  "
                      + "  ".join(f"{k}={r[k]['tokens_per_s']:8.0f} tok/s" for k in
                                  ("per_op_sync", "per_op_pipelined", "per_layer", "one_submit",
                                   "one_submit_queued", "tokens_per_submit_16", "tokens_per_submit_64")),
                      flush=True)
            res["loads"].append((mname, load_snapshot(0.3)))
    res["gpu_sampler"] = sampler.stop()
    res["loads"].append(("end", load_snapshot()))
    write_json(args.out, res)
    print("wrote", args.out, res["gpu_sampler"])


if __name__ == "__main__":
    main()
