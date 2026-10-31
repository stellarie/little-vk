import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import pytest

from little_vk import benchlib, host
from little_vk.host import _load

BENCH_LLAMA = Path(__file__).resolve().parents[1] / "bench" / "llama.py"


@pytest.mark.parametrize("platform,name", [("win32", "liblittle_vk.dll"), ("linux", "liblittle_vk.so"),
                                           ("darwin", "liblittle_vk.so")])
def test_lib_name_follows_platform(monkeypatch, platform, name):
    monkeypatch.setattr(sys, "platform", platform)
    assert host.lib_name() == name


def test_lib_name_matches_the_built_library():
    assert (host.build_dir() / host.lib_name()).exists()


@pytest.mark.parametrize("platform,cls", [("win32", benchlib.TypeperfGpuSampler),
                                          ("linux", benchlib.DrmGpuSampler)])
def test_gpu_sampler_follows_platform(platform, cls):
    assert benchlib.sampler_class(platform) is cls


def test_typeperf_summary_takes_busiest_engine_type_per_sample():
    header = ["Time",
              r"\h\GPU Engine(pid_1_luid_a_phys_0_eng_0_engtype_3D)\Utilization Percentage",
              r"\h\GPU Engine(pid_1_luid_a_phys_0_eng_1_engtype_3D)\Utilization Percentage",
              r"\h\GPU Engine(pid_1_luid_a_phys_0_eng_2_engtype_Compute)\Utilization Percentage"]
    rows = [["t0", "10", "15", "20"], ["t1", "0", "0", "40"], ["t2", "bad", "5", "1"]]
    out = benchlib.summarize_typeperf(header, rows)
    # Instances of one engine type add up; engine types compete: 25, 40, 5.
    assert out["samples"] == 3
    assert out["gpu_busy_pct"] == pytest.approx((25 + 40 + 5) / 3)
    assert out["peak_pct"] == 40.0
    assert benchlib.summarize_typeperf(header, []) == {"gpu_busy_pct": None, "samples": 0}
    assert benchlib.summarize_typeperf(None, rows) == {"gpu_busy_pct": None, "samples": 0}


def test_cpu_now_resolves_below_a_scheduler_tick(ctx):
    deltas = []
    for _ in range(25):
        c0, t0 = ctx.cpu_now(), time.perf_counter()
        while time.perf_counter() - t0 < 0.002:
            pass
        deltas.append(ctx.cpu_now() - c0)
    # A 15.6 ms tick clock yields only 0 or 15.6 ms steps here.
    assert all(0.0005 < d < 0.012 for d in deltas)
    assert len({round(d, 6) for d in deltas}) > 5


def test_tsc_rate_is_not_exported():
    assert not hasattr(_load(), "vkh_tsc_hz")


def test_child_cpu_meter_counts_child_time_only():
    spec = importlib.util.spec_from_file_location("bench_llama", BENCH_LLAMA)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    spin = "import time\nt=time.perf_counter()\nwhile time.perf_counter()-t<0.6: pass"
    for code, lo, hi in ((spin, 0.45, 1.2), ("pass", 0.0, 0.3)):
        meter = mod.ChildCpu()
        meter.begin()
        # A venv python.exe is a launcher that spawns the real interpreter.
        proc = subprocess.Popen([sys._base_executable, "-c", code])
        meter.attach(proc)
        proc.wait()
        assert lo <= meter.seconds() <= hi
