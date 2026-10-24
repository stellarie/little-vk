"""Measure the RX 6600 roofline: peak fp32, fp16, int8 dot, memory bandwidth, and launch cost.

Run from the repository root:
    uv run --project vulkan python vulkan/bench/roofline.py [--quick]
Writes vulkan/results/roofline.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from little_vk import Ctx, push  # noqa: E402
from little_vk.benchlib import CpuMeter, GpuSampler, load_snapshot, summarize, write_json  # noqa: E402
from little_vk.measure import start_sampler  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
REPEATS = 5


def run_cmd(cmd, repeats=REPEATS, warm=2):
    for _ in range(warm):
        cmd.submit()
    out = []
    for _ in range(repeats):
        cmd.submit()
        out.append(cmd.gpu_us())
    return out


# Ops per chain step in the 16-chain convention: fp32 fma 2, fp16 vec2 fma 4,
# fp16 vec4 two fma per step 16, dot4 with accumulate 8.
PEAKS = [
    ("peak_f32", 2, "fp32 FMA"),
    ("peak_f16s", 2, "fp16 scalar FMA"),
    ("peak_f16", 4, "fp16 vec2 FMA"),
    ("peak_f16v4", 16, "fp16 vec4 FMA (16 chains)"),
    ("peak_i8", 8, "int8 dot4 (acc-sat)"),
    ("peak_i8p", 8, "int8 dot4 (plain add)"),
]


def measure_peaks(ctx, subgroup, quick):
    rows = []
    wgs = 2048
    for name, ops, label in PEAKS:
        pipe = ctx.pipe(name, subgroup)
        out = ctx.zeros(wgs * 256 * 4)
        iters = 256
        for _ in range(3):
            pc = push("Iffii", iters, 0.9995, 0.0005, 0x01020304, 0x01010101)
            cmd = ctx.cmd().begin()
            cmd.dispatch_n(pipe, [out], pc, (wgs,), 2)
            cmd.end()
            t = np.median(run_cmd(cmd, 3, 1)) / 2
            if t > 3000:
                break
            iters = int(iters * max(1.5, min(8.0, 4000.0 / max(t, 1.0))))
        pc = push("Iffii", iters, 0.9995, 0.0005, 0x01020304, 0x01010101)
        cmd = ctx.cmd().begin()
        cmd.dispatch_n(pipe, [out], pc, (wgs,), 3)
        cmd.end()
        times = [t / 3 for t in run_cmd(cmd, 3 if quick else REPEATS)]
        flops = wgs * 256 * iters * 16 * ops
        rates = [flops / (t * 1e3) for t in times]
        s = summarize(rates)
        rows.append({"kernel": name, "label": label, "subgroup": subgroup, "iters": iters,
                     "gops": s["median"], "gops_max": s["max"], "spread_pct": s["spread_pct"],
                     "us_per_dispatch": float(np.median(times))})
    return rows


def measure_bw(ctx, quick):
    rows = []
    sizes_mb = [0.25, 1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 512]
    if quick:
        sizes_mb = [1, 8, 32, 512]
    maxb = int(512 * 2**20)
    src = ctx.zeros(maxb)
    dst = ctx.zeros(maxb)
    # Fill with non-trivial data so reads are not all zeros.
    pw = ctx.pipe("bw_write")
    c = ctx.cmd().begin()
    c.dispatch(pw, [src, dst], push("III", maxb // 16, 1 << 19, 1), ((1 << 19) // 256,))
    c.end().submit()

    def one(mode, nbytes, reps):
        pipe = ctx.pipe(f"bw_{mode}")
        n = nbytes // 16
        threads = int(min(max(n // 4, 256), 1 << 19)) // 256 * 256
        pc = push("III", n, threads, reps)
        cmd = ctx.cmd().begin()
        cmd.dispatch_n(pipe, [src, dst], pc, (threads // 256,), 2)
        cmd.end()
        times = [t / 2 for t in run_cmd(cmd, 3 if quick else REPEATS)]
        moved = nbytes * reps * (2 if mode == "copy" else 1)
        rates = [moved / (t * 1e3) for t in times]
        s = summarize(rates)
        return {"mode": mode, "mb": nbytes / 2**20, "reps": reps, "gbs": s["median"],
                "gbs_max": s["max"], "spread_pct": s["spread_pct"]}

    for mb in sizes_mb:
        nbytes = int(mb * 2**20)
        reps = max(1, int(np.ceil(1.0e9 / nbytes)))
        rows.append(one("read", nbytes, reps))
    for mb in ([8, 256] if not quick else [256]):
        nbytes = int(mb * 2**20)
        reps = max(1, int(np.ceil(1.0e9 / nbytes)))
        rows.append(one("copy", nbytes, reps))
        rows.append(one("write", nbytes, reps))
    return rows


def measure_launch(ctx, quick):
    res = {}
    empty = ctx.pipe("empty")
    tiny = ctx.pipe("tiny")
    scratch = ctx.zeros(4096)
    host_rb = ctx.buffer(4096, host=True)
    scale = 1 if not quick else 4

    # GPU-side cost per dispatch inside one command buffer.
    for name, pipe in (("empty", empty), ("tiny", tiny)):
        for barrier in (False, True):
            n = 4000 // scale
            cmd = ctx.cmd().begin()
            cmd.dispatch_n(pipe, [scratch], None, (1,), n, barrier=barrier)
            cmd.end()
            times = [t / n for t in run_cmd(cmd)]
            res[f"gpu_{name}_barrier{int(barrier)}_us"] = summarize(times)
    # 28 workgroups: one per CU. Same cost if the GPU hides the ramp.
    n = 2000 // scale
    cmd = ctx.cmd().begin()
    cmd.dispatch_n(tiny, [scratch], None, (28,), n, barrier=True)
    cmd.end()
    res["gpu_tiny_28wg_barrier1_us"] = summarize([t / n for t in run_cmd(cmd)])

    # Host-side cost of one submit of a one-dispatch command buffer.
    one = ctx.cmd().begin(simultaneous=True)
    one.dispatch(tiny, [scratch], None, (1,))
    one.end()
    one.submit()
    iters = 3000 // scale
    for label, mode, rb in (("submit_pipelined", 0, None), ("submit_sync", 1, None),
                            ("submit_sync_readback4", 2, host_rb)):
        if mode == 2:
            rbcmd = ctx.cmd().begin(simultaneous=True)
            rbcmd.dispatch(tiny, [scratch], None, (1,))
            rbcmd.copy_to_host(scratch, host_rb, 4)
            rbcmd.end()
            use = rbcmd
        else:
            use = one
        walls, cpus, pis = [], [], []
        for _ in range(REPEATS):
            w, c, pi = ctx.bench_submit(use, iters, mode, rb, 4 if mode == 2 else 0, per_iter=(mode != 0))
            walls.append(w / iters * 1e6)
            cpus.append(c / iters * 1e6)
            if pi is not None:
                pis.append(pi)
        entry = {"wall_us_per_submit": summarize(walls), "cpu_us_per_submit": summarize(cpus)}
        if pis:
            allp = np.concatenate(pis)
            entry["p50_us"] = float(np.percentile(allp, 50))
            entry["p99_us"] = float(np.percentile(allp, 99))
        res[label] = entry

    # Cost of K dependent dispatches in one submit, with one host sync.
    ks = [1, 2, 4, 8, 16, 32, 64, 128, 256] if not quick else [1, 16, 128]
    curve = []
    for k in ks:
        cmd = ctx.cmd().begin(simultaneous=True)
        cmd.dispatch_n(tiny, [scratch], None, (1,), k, barrier=True)
        cmd.end()
        cmd.submit()
        walls = []
        for _ in range(REPEATS):
            w, _, _ = ctx.bench_submit(cmd, 400 // scale, 1)
            walls.append(w / (400 // scale) * 1e6)
        curve.append({"k": k, "wall_us": summarize(walls)})
    xs = np.array([c["k"] for c in curve], dtype=float)
    ys = np.array([c["wall_us"]["median"] for c in curve])
    slope, icpt = np.polyfit(xs, ys, 1)
    res["batched_curve"] = curve
    res["batched_fit"] = {"fixed_us": float(icpt), "per_dispatch_us": float(slope)}

    # K separate one-dispatch command buffers: op-at-a-time submission.
    sep = []
    for k in ([1, 8, 32, 64] if not quick else [8, 64]):
        cmds = []
        for _ in range(k):
            cm = ctx.cmd().begin()
            cm.dispatch(tiny, [scratch], None, (1,))
            cm.end()
            cmds.append(cm)
        entry = {"k": k}
        for label, sync_each in (("sync_each", True), ("pipelined", False)):
            walls, cpus = [], []
            reps = max(1, 200 // k) // scale or 1
            ctx.bench_submit_list(cmds, 1, sync_each)
            for _ in range(REPEATS):
                w, c = ctx.bench_submit_list(cmds, reps, sync_each)
                walls.append(w / reps * 1e6)
                cpus.append(c / reps * 1e6)
            entry[label] = {"wall_us_per_round": summarize(walls), "cpu_us_per_round": summarize(cpus)}
        sep.append(entry)
    res["separate_submits"] = sep
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subgroups", default="0,32,64")
    ap.add_argument("--out", default=str(RESULTS / "roofline.json"))
    args = ap.parse_args()

    out = {"load_before": load_snapshot()}
    with Ctx() as ctx:
        sampler = start_sampler(ctx)
        info = ctx.info
        out["device"] = info
        out["coopmat"] = ctx.coopmat()
        print(f"{info['name']}  CU={info['active_cu']}  subgroup {info['min_subgroup_size']}-"
              f"{info['max_subgroup_size']}  timestamp {info['timestamp_period_ns']} ns")
        out["peaks"] = []
        for sg in [int(x) for x in args.subgroups.split(",")]:
            with CpuMeter() as m:
                rows = measure_peaks(ctx, sg, args.quick)
            for r in rows:
                r["cpu_cores_during"] = m.cores
                print(f"  peak sg={sg:2d} {r['label']:24s} {r['gops']:9.1f} G/s "
                      f"(max {r['gops_max']:9.1f}, spread {r['spread_pct']:.1f}%)")
            out["peaks"] += rows
        with CpuMeter() as m:
            out["bandwidth"] = measure_bw(ctx, args.quick)
        out["bandwidth_cpu_cores"] = m.cores
        for r in out["bandwidth"]:
            print(f"  bw {r['mode']:5s} {r['mb']:7.2f} MB  {r['gbs']:7.1f} GB/s (spread {r['spread_pct']:.1f}%)")
        out["launch"] = measure_launch(ctx, args.quick)
        L = out["launch"]
        print("  launch:")
        for k, v in L.items():
            if isinstance(v, dict) and "median" in v:
                print(f"    {k}: {v['median']:.3f} us (spread {v['spread_pct']:.1f}%)")
            elif isinstance(v, dict) and "wall_us_per_submit" in v:
                print(f"    {k}: wall {v['wall_us_per_submit']['median']:.2f} us, "
                      f"cpu {v['cpu_us_per_submit']['median']:.2f} us, p99 {v.get('p99_us', 0):.1f}")
        print(f"    fit: fixed {L['batched_fit']['fixed_us']:.1f} us + "
              f"{L['batched_fit']['per_dispatch_us']:.2f} us per dependent dispatch")
    out["gpu_sampler"] = sampler.stop()
    out["load_after"] = load_snapshot()
    print("load before:", out["load_before"])
    print("load after: ", out["load_after"])
    print("gpu sampler:", out["gpu_sampler"])
    write_json(args.out, out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
