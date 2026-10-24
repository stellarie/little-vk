"""Timing statistics, machine-load snapshots, and GPU engine sampling.

Other workers share this CPU, so every benchmark records the machine load
next to its numbers.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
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


class GpuSampler:
    """Sample GPU engine utilization of one process with typeperf, once per second."""

    def __init__(self, pid: int | None = None):
        self.pid = pid or os.getpid()
        self.rows: list[list[str]] = []
        self.header: list[str] | None = None
        self.proc = None
        self.thread = None

    def start(self):
        path = rf"\GPU Engine(pid_{self.pid}_*)\Utilization Percentage"
        try:
            self.proc = subprocess.Popen(["typeperf", path, "-si", "1"], stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True)
        except OSError:
            self.proc = None
            return self
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        time.sleep(1.2)
        return self

    def _read(self):
        for row in csv.reader(self.proc.stdout):
            if not row:
                continue
            if self.header is None:
                self.header = row
            else:
                self.rows.append(row)

    def stop(self) -> dict:
        if self.proc is None:
            return {"gpu_busy_pct": None, "samples": 0}
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.thread.join(timeout=2)
        self.proc.stdout.close()
        if not self.header or not self.rows:
            return {"gpu_busy_pct": None, "samples": 0}
        # Busiest engine type per sample (3D, compute, copy), then the mean over samples.
        per_sample = []
        for row in self.rows:
            eng: dict[str, float] = {}
            for i, name in enumerate(self.header[1:], start=1):
                try:
                    val = float(row[i])
                except (ValueError, IndexError):
                    continue
                key = name.split("engtype_")[-1].split(")")[0]
                eng[key] = eng.get(key, 0.0) + val
            per_sample.append(max(eng.values()) if eng else 0.0)
        return {"gpu_busy_pct": float(np.mean(per_sample)), "samples": len(per_sample),
                "peak_pct": float(np.max(per_sample))}


def write_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1))
