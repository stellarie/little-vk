"""Timing primitives shared by the benchmark scripts.

Two modes, matching the two ways an engine can use a kernel:
  amortized: one command buffer holds many invocations back to back. GPU
             timestamps give kernel time with no launch cost.
  call:      one invocation per submit, waited on the host. Wall time and
             process CPU time per call include the full launch path.
"""
from __future__ import annotations

import math

import numpy as np

from .benchlib import GpuSampler, summarize
from .host import Ctx
from .kernels import Dense

REPEATS = 5


def time_amortized(ctx: Ctx, record, repeats: int = REPEATS, target_us: float = 2500.0,
                   min_reps: int = 8, max_reps: int = 3000, group: int = 1) -> dict:
    """record(cmd, i) appends invocation i. Returns per-invocation GPU microseconds."""
    with ctx.scope():
        probe = ctx.cmd().begin()
        n0 = max(group, 16 // group * group)
        for i in range(n0):
            record(probe, i)
        probe.end()
        probe.submit()
        probe.submit()
        t = max(probe.gpu_us() / n0, 0.05)
        reps = int(min(max_reps, max(min_reps, math.ceil(target_us / t))))
        reps = max(group, reps // group * group)
        cmd = ctx.cmd().begin()
        for i in range(reps):
            record(cmd, i)
        cmd.end()
        cmd.submit()
        cmd.submit()
        samples = []
        c0, w0 = ctx.cpu_now(), ctx.now()
        for _ in range(repeats):
            cmd.submit()
            samples.append(cmd.gpu_us() / reps)
        cpu = ctx.cpu_now() - c0
        wall = ctx.now() - w0
        s = summarize(samples)
        s.update({"reps": reps, "cpu_cores": cpu / wall if wall else 0.0, "n_dispatch": cmd.n_dispatch})
        return s


def time_call(ctx: Ctx, record, calls: int = 300, repeats: int = REPEATS, mode: int = 1) -> dict:
    """One invocation per submit and host wait. Median per-call wall and CPU microseconds."""
    with ctx.scope():
        cmd = ctx.cmd().begin()
        record(cmd, 0)
        cmd.end()
        cmd.submit()
        cmd.submit()
        wall_med, cpu_us, p99 = [], [], []
        for _ in range(repeats):
            w, c, pi = ctx.bench_submit(cmd, calls, mode, per_iter=True)
            wall_med.append(float(np.median(pi)))
            p99.append(float(np.percentile(pi, 99)))
            cpu_us.append(c / calls * 1e6)
        s = summarize(wall_med)
        s["cpu_us"] = summarize(cpu_us)
        s["p99_us"] = float(np.median(p99))
        s["n_dispatch"] = cmd.n_dispatch
        return s


def tune_dense(ctx: Ctx, op: Dense) -> tuple[str, int, list]:
    """Pick the fastest (variant, subgroup). Stage 1: default subgroup. Stage 2: top 3 at 32 and 64."""
    scored = []
    for v in op.variants():
        op.set_variant(v)
        r = time_amortized(ctx, lambda cmd, i: op.record(cmd, i), repeats=3, target_us=1200, max_reps=600)
        scored.append((r["median"], v, 0))
    scored.sort()
    cands = list(scored[:3])
    for _, v, _ in scored[:3]:
        for sg in (32, 64):
            op.subgroup = sg
            op.set_variant(v)
            r = time_amortized(ctx, lambda cmd, i: op.record(cmd, i), repeats=3, target_us=1200, max_reps=600)
            cands.append((r["median"], v, sg))
    cands.sort()
    return cands[0][1], cands[0][2], [(round(t, 3), v, sg) for t, v, sg in cands[:5]]


def start_sampler(ctx: Ctx) -> GpuSampler:
    """Start the GPU engine sampler once this process owns a GPU context.

    typeperf lists only counter instances that already exist, and DRM fdinfo
    lists only the clients a process has open. The context must be created and
    used before sampling starts.
    """
    with ctx.scope():
        tiny, buf = ctx.pipe("tiny"), ctx.zeros(256)
        cmd = ctx.cmd().begin()
        cmd.dispatch(tiny, [buf], None, (1,))
        cmd.end().submit()
    return GpuSampler().start()
