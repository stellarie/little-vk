"""Timing statistics, machine-load snapshots, and GPU engine sampling.

Other workers share this CPU, so every benchmark records the machine load
next to its numbers.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import psutil

PROC = psutil.Process()


def summarize(values) -> dict:
    v = np.asarray(list(values), dtype=np.float64)
    med = float(np.median(v))
    return {
        "median": med, "min": float(v.min()), "max": float(v.max()),
        "spread_pct": float((v.max() - v.min()) / med * 100.0) if med else 0.0,
        "n": int(v.size),
    }


def load_snapshot(interval: float = 0.5) -> dict:
    """System CPU percent and the busiest other processes over a short window."""
    me = os.getpid()
    procs = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            p.cpu_percent(None)
            procs.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    sys_pct = psutil.cpu_percent(interval=interval)
    top = []
    for p in procs:
        try:
            pct = p.cpu_percent(None)
            if p.pid != me and pct >= 3.0:
                top.append((p.name(), round(pct, 1)))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    top.sort(key=lambda t: -t[1])
    return {"system_cpu_pct": sys_pct, "others": top[:5], "logical_cpus": psutil.cpu_count()}


class CpuMeter:
    """Wall and process CPU time of a region. cores = cpu seconds / wall seconds."""

    def __enter__(self):
        t = PROC.cpu_times()
        self.c0 = t.user + t.system
        self.w0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        t = PROC.cpu_times()
        self.cpu = t.user + t.system - self.c0
        self.wall = time.perf_counter() - self.w0

    @property
    def cores(self) -> float:
        return self.cpu / self.wall if self.wall else 0.0


def _drm_engine_ns(pid: int) -> dict[tuple[str, str], int]:
    """Busy nanoseconds per (DRM client, engine) from /proc/<pid>/fdinfo."""
    out: dict[tuple[str, str], int] = {}
    try:
        names = os.listdir(f"/proc/{pid}/fdinfo")
    except OSError:
        return out
    for name in names:
        try:
            lines = Path(f"/proc/{pid}/fdinfo/{name}").read_text().splitlines()
        except OSError:
            continue
        fields = dict(ln.split(":", 1) for ln in lines if ":" in ln)
        client = fields.get("drm-client-id")
        if client is None:
            continue
        for key, val in fields.items():
            if key.startswith("drm-engine-") and not key.startswith("drm-engine-capacity-"):
                try:
                    out[(client.strip(), key[len("drm-engine-"):])] = int(val.split()[0])
                except (ValueError, IndexError):
                    pass
    return out


class GpuSampler:
    """Sample GPU engine utilization of one process from DRM fdinfo, once per second.

    The amdgpu driver reports busy nanoseconds per engine for every DRM client
    that a process holds open. The process must hold its GPU context already.
    """

    def __init__(self, pid: int | None = None):
        self.pid = pid or os.getpid()
        self.samples: list[float] = []
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        prev = _drm_engine_ns(self.pid)
        t_prev = time.perf_counter()
        while not self.stop_event.wait(1.0):
            cur = _drm_engine_ns(self.pid)
            now = time.perf_counter()
            dt_ns = (now - t_prev) * 1e9
            eng: dict[str, float] = {}
            for (client, engine), ns in cur.items():
                if (client, engine) in prev:
                    eng[engine] = eng.get(engine, 0.0) + 100.0 * (ns - prev[(client, engine)]) / dt_ns
            if eng:
                self.samples.append(max(eng.values()))
            prev, t_prev = cur, now

    def stop(self) -> dict:
        """Mean of the busiest engine per sample."""
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3)
        if not self.samples:
            return {"gpu_busy_pct": None, "samples": 0}
        return {"gpu_busy_pct": float(np.mean(self.samples)), "samples": len(self.samples),
                "peak_pct": float(np.max(self.samples))}


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1))
