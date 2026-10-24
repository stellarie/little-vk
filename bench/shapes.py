"""Per-kernel, per-shape benchmark: our Vulkan kernels at littlest and little-mini shapes.

Run from the repository root (after roofline.py):
    uv run --project vulkan python vulkan/bench/shapes.py [--quick] [--only nano.qkv ...]
Writes vulkan/results/shapes.json.

Shapes mirror gemm/bench/cases.py so the CPU and GPU tables line up row for row.
Each row autotunes the kernel variant and the subgroup size, then measures:
  amortized: GPU timestamps over a command buffer of many invocations (no launch cost).
  call:      one invocation per submit and host wait (launch cost included).
Regimes: hot = the same weights every invocation (Infinity Cache resident);
         cold = a 512 MB pool of weight copies, so every read comes from VRAM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from little_vk import Ctx  # noqa: E402
from little_vk.benchlib import load_snapshot, write_json  # noqa: E402
from little_vk.kernels import F16, F32, Dense, ceil_div  # noqa: E402
from little_vk.measure import start_sampler, time_amortized, time_call, tune_dense  # noqa: E402
from little_vk.moe import MoeLayer, moe_configs  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
M_LIST = (1, 16, 512)
COLD_POOL_BYTES = 512 * 2**20
SEED = 20261021

# (name, model, N, K): same list as gemm/bench/cases.py.
DENSE = [
    ("nano.qkv", "nano", 768, 256),
    ("nano.attn_out", "nano", 256, 256),
    ("nano.ffn_up", "nano", 1366, 256),
    ("nano.ffn_down", "nano", 256, 683),
    ("nano.lm_head", "nano", 8192, 256),
    ("mini.qkv", "mini", 1152, 384),
    ("mini.attn_out", "mini", 384, 384),
    ("mini.expert_up", "mini", 512, 384),
    ("mini.expert_down", "mini", 384, 256),
    ("mini.lm_head", "mini", 8192, 384),
]
# (name, E, topk, F, H)
MOE = [("mini.moe_top2_of_8", 8, 2, 256, 384), ("mini.shared_ffn", 1, 1, 256, 384)]
LAYERS = {"nano": 6, "mini": 8}


class Roof:
    def __init__(self, path: Path):
        d = json.loads(path.read_text())
        peaks = d["peaks"]
        self.fp32 = max(p["gops"] for p in peaks if p["kernel"] == "peak_f32")
        self.fp16 = max(p["gops"] for p in peaks if p["kernel"] == "peak_f16v4")
        self.int8 = max(p["gops"] for p in peaks if p["kernel"] == "peak_i8")
        reads = sorted((r["mb"], r["gbs"]) for r in d["bandwidth"] if r["mode"] == "read")
        self.reads = reads
        self.dram = reads[-1][1]
        self.cache_mb = 32.0

    def bw(self, nbytes: float, regime: str) -> tuple[float, str]:
        mb = nbytes / 2**20
        if regime == "cold" or mb > self.cache_mb:
            return self.dram, "VRAM"
        for size, gbs in self.reads:
            if size >= mb:
                return gbs, "cache"
        return self.reads[0][1], "cache"

    def compute(self, fmt: str) -> float:
        return self.fp32 if fmt in (F32, F16) else self.int8


def measure_dense(ctx, roof, name, model, n, k, m, fmt, rng, quick) -> list[dict]:
    rows = []
    w = rng.standard_normal((n, k)).astype(np.float32) * 0.05
    x = rng.standard_normal((m, k)).astype(np.float32)
    flops = 2.0 * m * n * k
    with ctx.scope():
        op = Dense(ctx, fmt, w, m)
        op.set_x(x)
        variant, sg, top = tune_dense(ctx, op)
        op.subgroup = sg
        op.set_variant(variant)
        reps = 3 if quick else 5
        am = time_amortized(ctx, lambda cmd, i: op.record(cmd, i), repeats=reps)
        call = time_call(ctx, lambda cmd, i: op.record(cmd, 0), repeats=reps)
        rows.append(finish(roof, name, model, "dense", fmt, m, "hot", variant, sg, op.flops, op.bytes_min(),
                           am, call, top))
        bytes_one = op.W.nbytes_one
    if m == 1:
        pool = int(min(40000, max(2, ceil_div(COLD_POOL_BYTES, max(bytes_one, 1)))))
        with ctx.scope():
            op = Dense(ctx, fmt, w, m, variant=variant, subgroup=sg, pool=pool)
            op.set_x(x)
            am = time_amortized(ctx, lambda cmd, i: op.record(cmd, i), repeats=reps, min_reps=pool,
                                max_reps=pool, group=1)
            rows.append(finish(roof, name, model, "dense", fmt, m, "cold", variant, sg, op.flops,
                               op.bytes_min(), am, None, top))
            rows[-1]["pool_copies"] = pool
    return rows


def finish(roof, name, model, kind, fmt, m, regime, variant, sg, flops, bytes_min, am, call, top):
    us = am["median"]
    comp = roof.compute(fmt)
    bw, level = roof.bw(bytes_min, regime)
    ai = flops / bytes_min
    mem_roof = ai * bw  # GFLOP/s because bw is GB/s
    rr = min(comp, mem_roof)
    gflops = flops / (us * 1e3)
    row = {
        "kernel": fmt, "shape": name, "model": model, "kind": kind, "m": m, "regime": regime,
        "variant": variant, "subgroup": sg, "flops": flops, "bytes_min": bytes_min,
        "ai_flop_per_byte": ai, "level": level,
        "gpu_us": us, "gpu_us_min": am["min"], "gpu_us_max": am["max"], "spread_pct": am["spread_pct"],
        "gflops": gflops, "gbs": bytes_min / (us * 1e3),
        "compute_roof": comp, "mem_roof": mem_roof, "roof": rr, "bound": "compute" if comp <= mem_roof else "memory",
        "pct_roof": 100.0 * gflops / rr, "pct_compute_peak": 100.0 * gflops / comp,
        "amortized_cpu_cores": am["cpu_cores"], "dispatches": am["n_dispatch"] // am["reps"] if am["reps"] else 0,
        "tuning_top": top,
    }
    if call is not None:
        row.update({
            "call_us": call["median"], "call_spread_pct": call["spread_pct"], "call_p99_us": call["p99_us"],
            "call_cpu_us": call["cpu_us"]["median"],
            "gpu_duty_pct": 100.0 * us / call["median"],
            "cpu_s_per_1k_tok": call["cpu_us"]["median"] * 1e-6 / m * 1000.0,
            "wall_s_per_1k_tok_call": call["median"] * 1e-6 / m * 1000.0,
        })
    row["wall_s_per_1k_tok_amortized"] = us * 1e-6 / m * 1000.0
    return row


def route(t, e, topk, rng):
    """Uniform random top-k, matching gemm/bench/cases.py; fixed pair for the batch-1 case."""
    if t == 1 and e == 8 and topk == 2:
        idx = np.array([[2, 5]], dtype=np.int32)
    elif e == 1:
        idx = np.zeros((t, 1), dtype=np.int32)
    else:
        idx = np.stack([rng.choice(e, size=topk, replace=False) for _ in range(t)]).astype(np.int32)
    gw = rng.random((t, topk), dtype=np.float32)
    gw /= gw.sum(axis=1, keepdims=True)
    return idx, gw


def moe_weights(rng, e, f, h):
    return (rng.standard_normal((e, f, h)).astype(np.float32) * 0.05,
            rng.standard_normal((e, f, h)).astype(np.float32) * 0.05,
            rng.standard_normal((e, h, f)).astype(np.float32) * 0.05)


def measure_moe(ctx, roof, name, e, topk, f, h, m, fmt, rng, quick) -> list[dict]:
    rows = []
    wg, wu, wd = moe_weights(rng, e, f, h)
    x = rng.standard_normal((m, h)).astype(np.float32)
    idx, gw = route(m, e, topk, rng)
    reps = 3 if quick else 5
    best = None
    # Worst-case rows per expert bounds the useful GEMV tile height.
    rows_max = int(np.bincount(idx.reshape(-1), minlength=e).max())
    for tile in moe_configs(fmt, rows_max):
        with ctx.scope():
            layer = MoeLayer(ctx, fmt, wg, wu, wd, m, topk, tile=tile)
            layer.set_x(x)
            layer.set_routing(idx, gw)
            r = time_amortized(ctx, lambda cmd, i: layer.record(cmd, "grouped", i), repeats=3, target_us=1200,
                               max_reps=600)
        if best is None or r["median"] < best[0]:
            best = (r["median"], tile)
    tile = best[1]
    modes = [("grouped", fmt)]
    if fmt in (F32, F16):
        modes.append(("loop", fmt))
    for mode, _ in modes:
        with ctx.scope():
            layer = MoeLayer(ctx, fmt, wg, wu, wd, m, topk, tile=tile)
            layer.set_x(x)
            layer.set_routing(idx, gw)
            am = time_amortized(ctx, lambda cmd, i: layer.record(cmd, mode, i), repeats=reps)
            call = time_call(ctx, lambda cmd, i: layer.record(cmd, mode, 0), repeats=reps)
            flops = layer.flops()
            bytes_min = layer.weight_bytes_touched() + m * layer.kp1 * 4 + m * h * 4
            row = finish(roof, name, "mini", "moe-" + mode, fmt, m, "hot", tile, 0,
                         flops, bytes_min, am, call, [])
            row["active_experts"] = int((layer.counts > 0).sum())
            rows.append(row)
            bytes_one = layer.W1.nbytes_one + layer.W2.nbytes_one
    if m == 1:
        pool = int(min(2048, max(2, ceil_div(COLD_POOL_BYTES, max(bytes_one, 1)))))
        with ctx.scope():
            layer = MoeLayer(ctx, fmt, wg, wu, wd, m, topk, tile=tile, pool=pool)
            layer.set_x(x)
            layer.set_routing(idx, gw)
            am = time_amortized(ctx, lambda cmd, i: layer.record(cmd, "grouped", i), repeats=reps,
                                min_reps=pool, max_reps=pool)
            row = finish(roof, name, "mini", "moe-grouped", fmt, m, "cold", tile, 0,
                         layer.flops(), layer.weight_bytes_touched() + m * layer.kp1 * 4 + m * h * 4, am, None, [])
            row["pool_copies"] = pool
            rows.append(row)
    return rows


def measure_quant_pass(ctx, roof, quick) -> list[dict]:
    """The activation quantization dispatch alone: it is part of every q8 and t2 call."""
    rows = []
    rng = np.random.default_rng(SEED)
    from little_vk.host import push
    for k in (256, 384, 683):
        kp = ceil_div(k, 128) * 128
        for m in M_LIST:
            with ctx.scope():
                x = ctx.upload(rng.standard_normal((m, kp)).astype(np.float32))
                xq = ctx.zeros(m * kp)
                xs = ctx.zeros(m * 4)
                xsum = ctx.zeros(m * (kp // 128) * 4)
                d = ctx.zeros(256)
                pipe = ctx.pipe("quant_rows")

                def rec(cmd, i):
                    cmd.dispatch(pipe, [x, d, xq, xs, xsum], push("IIII", kp, k, kp, 0), (m,))
                    cmd.barrier()
                am = time_amortized(ctx, rec, repeats=3 if quick else 5)
            rows.append({"k": k, "m": m, "gpu_us": am["median"], "spread_pct": am["spread_pct"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="shape names, e.g. nano.qkv mini.moe_top2_of_8")
    ap.add_argument("--formats", default="f32,f16,q8,t2")
    ap.add_argument("--out", default=str(RESULTS / "shapes.json"))
    args = ap.parse_args()

    roof = Roof(RESULTS / "roofline.json")
    fmts = args.formats.split(",")
    rng = np.random.default_rng(SEED)
    out = {"roof": {"fp32_gflops": roof.fp32, "fp16_gflops": roof.fp16, "int8_gops": roof.int8,
                    "dram_gbs": roof.dram, "cache_curve": roof.reads},
           "rows": [], "loads": []}
    out["loads"].append(("start", load_snapshot()))
    with Ctx() as ctx:
        sampler = start_sampler(ctx)
        out["device"] = ctx.info
        for name, model, n, k in DENSE:
            if args.only and name not in args.only:
                continue
            for m in M_LIST:
                for fmt in fmts:
                    rows = measure_dense(ctx, roof, name, model, n, k, m, fmt, rng, args.quick)
                    out["rows"] += rows
                    r = rows[0]
                    print(f"{name:17s} M={m:3d} {fmt:3s} {r['variant']:22s} sg{r['subgroup']:2d} "
                          f"{r['gpu_us']:8.2f} us {r['gflops']:9.1f} GF/s {r['pct_roof']:5.1f}% roof "
                          f"call {r.get('call_us', 0):6.1f} us", flush=True)
            out["loads"].append((name, load_snapshot(0.3)))
        for name, e, topk, f, h in MOE:
            if args.only and name not in args.only:
                continue
            for m in M_LIST:
                for fmt in fmts:
                    rows = measure_moe(ctx, roof, name, e, topk, f, h, m, fmt, rng, args.quick)
                    out["rows"] += rows
                    for r in rows:
                        print(f"{name:17s} M={m:3d} {fmt:3s} {r['kind']:13s} {r['regime']:4s} {r['variant']:12s} "
                              f"{r['gpu_us']:8.2f} us {r['gflops']:9.1f} GF/s call {r.get('call_us', 0):6.1f} us "
                              f"disp {r['dispatches']}", flush=True)
            out["loads"].append((name, load_snapshot(0.3)))
        if not args.only:
            out["quant_pass"] = measure_quant_pass(ctx, roof, args.quick)
    out["gpu_sampler"] = sampler.stop()
    out["loads"].append(("end", load_snapshot()))
    write_json(args.out, out)
    print("wrote", args.out, "rows", len(out["rows"]), "gpu sampler", out["gpu_sampler"])


if __name__ == "__main__":
    main()
