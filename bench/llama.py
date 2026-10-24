"""llama-bench reference (research E3): the nano-shaped GGUF on CPU and on Vulkan.

Each configuration runs llama-bench as a child process, for pp512 and tg128 separately.
Per configuration:
  tokens/s  mean and stddev from llama-bench over 5 repetitions
  cores     process CPU time over wall time for one repetition, found by running
            r=5 and r=1 and subtracting, so model load and warm-up cancel
  gpu_pct   busiest GPU engine of the process, from typeperf, on a longer run (Vulkan only)

    uv run --project vulkan python vulkan/bench/llama.py [--quick]
Writes vulkan/results/llama.json. Build the models first with make_gguf.py.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from little_vk.benchlib import GpuSampler, load_snapshot, write_json  # noqa: E402
from little_vk.host import _load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "results" / "models"
CPU_EXE = ROOT / "third_party" / "llama-cpu" / "llama-bench.exe"
VK_EXE = ROOT / "third_party" / "llama-vulkan" / "llama-bench.exe"
TYPES = ["F16", "Q8_0", "Q4_K_M", "TQ2_0"]
TESTS = {"pp512": ["-p", "512", "-n", "0"], "tg128": ["-p", "0", "-n", "128"]}

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenProcess.restype = ctypes.c_void_p
kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
kernel32.QueryProcessCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
kernel32.CloseHandle.argtypes = [ctypes.c_void_p]


def child_env(vulkan: bool) -> dict:
    env = dict(os.environ)
    if vulkan:
        # Same loader settings as the own-kernel benchmarks: no implicit layers.
        env["VK_LOADER_LAYERS_DISABLE"] = "~implicit~"
        env["DISABLE_VULKAN_OBS_CAPTURE"] = "1"
    return env


def run(exe: Path, model: str, ngl: int, threads: int, test: str, reps: int, vulkan: bool,
        sampler: bool = False) -> dict:
    tsc = _load().vkh_tsc_hz()
    cmd = [str(exe), "-m", str(MODELS / f"nano-{model}.gguf"), "-ngl", str(ngl), "-t", str(threads),
           *TESTS[test], "-r", str(reps), "-o", "json"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=child_env(vulkan), cwd=str(ROOT))
    handle = kernel32.OpenProcess(0x1000, 0, proc.pid)
    gs = GpuSampler(proc.pid).start() if sampler else None
    out, err = proc.communicate()
    wall = time.perf_counter() - t0
    cyc = ctypes.c_uint64()
    kernel32.QueryProcessCycleTime(handle, ctypes.byref(cyc))
    kernel32.CloseHandle(handle)
    gpu = gs.stop() if gs else None
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{err[-1500:]}")
    text = out[out.index("["):]
    rec = json.loads(text)[0]
    return {"avg_ts": rec["avg_ts"], "stddev_ts": rec["stddev_ts"], "samples_ts": rec["samples_ts"],
            "wall_s": wall, "cpu_s": cyc.value / tsc, "gpu": gpu, "backends": rec.get("backends"),
            "model_size": rec.get("model_size"), "model_n_params": rec.get("model_n_params")}


def measure(exe, model, ngl, threads, test, vulkan, reps, quick=False):
    """tokens/s from r=5; CPU cost from a long run minus an r=1 run, so load and warm-up cancel."""
    main = run(exe, model, ngl, threads, test, reps, vulkan)
    one = run(exe, model, ngl, threads, test, 1, vulkan)
    tokens = 512 if test == "pp512" else 128
    est_rep = tokens / main["avg_ts"]
    target = 3.0 if (not vulkan or quick) else 10.0
    long_reps = int(min(1000, max(10, target / est_rep)))
    long = run(exe, model, ngl, threads, test, long_reps, vulkan, sampler=vulkan)
    d_wall = (long["wall_s"] - one["wall_s"]) / (long_reps - 1)
    d_cpu = (long["cpu_s"] - one["cpu_s"]) / (long_reps - 1)
    row = {
        "model": model, "backend": "vulkan" if vulkan else "cpu", "threads": threads, "ngl": ngl,
        "test": test, "tokens_per_s": main["avg_ts"], "stddev": main["stddev_ts"],
        "spread_pct": (max(main["samples_ts"]) - min(main["samples_ts"])) / main["avg_ts"] * 100.0,
        "samples": main["samples_ts"], "cores": d_cpu / d_wall if d_wall > 0 else None,
        "cpu_s_per_1k_tok": d_cpu / tokens * 1000.0 if d_cpu > 0 else None,
        "long_reps": long_reps, "long_avg_ts": long["avg_ts"], "long_wall_s": long["wall_s"],
        "rep_wall_s": d_wall, "rep_cpu_s": d_cpu,
        "startup_wall_s": one["wall_s"] - d_wall, "model_size": main["model_size"],
    }
    if long["gpu"]:
        row["gpu_busy_pct"] = long["gpu"]["gpu_busy_pct"]
        row["gpu_samples"] = long["gpu"]["samples"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--types", default=",".join(TYPES))
    ap.add_argument("--threads", default="1,2,4,8,16")
    ap.add_argument("--out", default=str(ROOT / "results" / "llama.json"))
    args = ap.parse_args()
    reps = 5
    res = {"rows": [], "loads": [], "build": subprocess.run([str(VK_EXE), "--version"], capture_output=True,
                                                            text=True).stdout.strip()}
    for model in args.types.split(","):
        for test in TESTS:
            res["loads"].append((f"cpu {model} {test}", load_snapshot(0.3)))
            for t in [int(x) for x in args.threads.split(",")]:
                row = measure(CPU_EXE, model, 0, t, test, False, reps, args.quick)
                res["rows"].append(row)
                print(f"cpu    {model:7s} {test} t={t:2d} {row['tokens_per_s']:9.1f} +- {row['stddev']:6.1f} t/s "
                      f"cores {row['cores'] or 0:4.1f}", flush=True)
            for t in ([1, 8] if model == "F16" else [1]):
                row = measure(VK_EXE, model, 99, t, test, True, reps, args.quick)
                res["rows"].append(row)
                print(f"vulkan {model:7s} {test} t={t:2d} {row['tokens_per_s']:9.1f} +- {row['stddev']:6.1f} t/s "
                      f"cores {row['cores'] or 0:4.1f} gpu {row.get('gpu_busy_pct')}", flush=True)
    res["loads"].append(("end", load_snapshot()))
    write_json(args.out, res)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
