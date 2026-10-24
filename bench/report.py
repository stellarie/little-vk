"""Render result tables from vulkan/results/*.json into markdown.

    uv run --project vulkan python vulkan/bench/report.py --update vulkan/RESULTS.md
replaces every <!-- BEGIN:name --> ... <!-- END:name --> block.
    uv run --project vulkan python vulkan/bench/report.py --only roofline_peaks
prints one block.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
LABEL = {"f32": "f32", "f16": "f16", "q8": "q8", "t2": "t2"}
M_LIST = (1, 16, 512)
PLANS = {
    "nano": {"dense": [("nano.qkv", 6), ("nano.attn_out", 6), ("nano.ffn_up", 6), ("nano.ffn_down", 6),
                       ("nano.lm_head", 1)], "moe": []},
    "mini": {"dense": [("mini.qkv", 8), ("mini.attn_out", 8), ("mini.lm_head", 1)],
             "moe": [("mini.moe_top2_of_8", 8), ("mini.shared_ffn", 8)]},
}


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def md(headers, rows, right_from=1):
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join("---:" if i >= right_from else "---" for i in range(len(headers))) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def f(v, nd=1):
    if v is None:
        return ""
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.{nd}f}"


# ---------------------------------------------------------------- roofline
def device(rl, **_):
    d = rl["device"]
    cm = rl.get("coopmat", [])
    rows = [
        ("GPU", d["name"]),
        ("Vulkan API / driver", f"1.4.{d['api_version'] & 0xFFF} / driver version {d['driver_version']}"),
        ("Compute units", f"{d['active_cu']} active ({d['shader_engines']} engines x {d['shader_arrays_per_engine']} "
                          f"arrays x {d['cu_per_array']} CU), {d['simd_per_cu']} SIMD per CU, "
                          f"{d['wave_per_simd']} waves per SIMD"),
        ("Subgroup size", f"{d['min_subgroup_size']} to {d['max_subgroup_size']} (default {d['subgroup_size']})"),
        ("Shared memory per workgroup", f"{d['max_shared_mem'] // 1024} KiB"),
        ("Integer dot product", f"feature {bool(d['has_int_dot'])}, 4x8-bit packed signed accelerated "
                                f"{bool(d['dot4_accelerated'])}"),
        ("fp16 / int8 shader types", f"{bool(d['has_fp16'])} / {bool(d['has_int8'])}"),
        ("Cooperative matrix", f"{len(cm)} configs, 16x16x16 (fp16 and int8 inputs); not used by these kernels"),
        ("Device-local heap", f"{d['heap_device_local'] / 2**30:.2f} GiB, max allocation {d['max_alloc'] / 2**30:.0f} GiB"),
        ("Queue family used", f"{d['queue_family']} of {d['queue_family_count']} (dedicated compute)"),
        ("Timestamp period", f"{d['timestamp_period_ns']:.0f} ns"),
    ]
    return md(["Item", "Value"], rows, right_from=9)


def roofline_peaks(rl, **_):
    by = defaultdict(dict)
    labels = {}
    for p in rl["peaks"]:
        by[p["kernel"]][p["subgroup"]] = p
        labels[p["kernel"]] = p["label"]
    rows = []
    for k in ("peak_f32", "peak_f16s", "peak_f16", "peak_f16v4", "peak_i8", "peak_i8p"):
        if k not in by:
            continue
        cells = []
        for sg in (0, 32, 64):
            p = by[k].get(sg)
            cells.append("" if p is None else f"{p['gops'] / 1000:.2f} ({p['spread_pct']:.1f}%)")
        best = max(p["gops"] for p in by[k].values()) / 1000
        rows.append([labels[k], *cells, f"{best:.2f}"])
    return md(["Probe", "default subgroup", "32", "64", "best"], rows, right_from=1) + \
        "\n\nUnits: TFLOP/s for fp rows, TOP/s for int8 rows (1 dot4 = 8 ops). Median of 5, spread in brackets."


def roofline_bw(rl, **_):
    reads = [r for r in rl["bandwidth"] if r["mode"] == "read"]
    rows = [[f"{r['mb']:g}", f"{r['gbs']:.0f}", f"{r['spread_pct']:.1f}"] for r in reads]
    t = md(["Read buffer (MiB)", "GB/s", "spread %"], rows, right_from=0)
    others = [r for r in rl["bandwidth"] if r["mode"] != "read"]
    rows2 = [[r["mode"], f"{r['mb']:g}", f"{r['gbs']:.0f}"] for r in others]
    return t + "\n\n" + md(["Mode", "Buffer (MiB)", "GB/s"], rows2, right_from=1)


def launch(rl, **_):
    L = rl["launch"]

    def s(k):
        return L[k]["median"]
    rows = [
        ["Empty dispatch, no barrier, GPU time", f"{s('gpu_empty_barrier0_us'):.3f} us", ""],
        ["Empty dispatch + barrier, GPU time", f"{s('gpu_empty_barrier1_us'):.3f} us", ""],
        ["1-workgroup write + barrier, GPU time", f"{s('gpu_tiny_barrier1_us'):.3f} us", ""],
        ["28-workgroup write + barrier, GPU time", f"{s('gpu_tiny_28wg_barrier1_us'):.3f} us", ""],
    ]
    for key, label in (("submit_pipelined", "Submit one dispatch, no wait (pipelined)"),
                       ("submit_sync", "Submit + host wait (fence)"),
                       ("submit_sync_readback4", "Submit + wait + 4-byte readback")):
        e = L[key]
        extra = f"p99 {e['p99_us']:.0f} us" if "p99_us" in e else ""
        rows.append([label, f"{e['wall_us_per_submit']['median']:.1f} us", f"CPU {e['cpu_us_per_submit']['median']:.1f} us"
                     + ((", " + extra) if extra else "")])
    fit = L["batched_fit"]
    rows.append(["Fit: K dependent dispatches in one submit + wait", f"{fit['fixed_us']:.1f} us + {fit['per_dispatch_us']:.2f} us x K", ""])
    t = md(["Probe", "Wall or GPU time", "Notes"], rows, right_from=1)
    sep = []
    for e in L["separate_submits"]:
        sep.append([e["k"], f"{e['sync_each']['wall_us_per_round']['median']:.0f}",
                    f"{e['sync_each']['cpu_us_per_round']['median']:.0f}",
                    f"{e['pipelined']['wall_us_per_round']['median']:.0f}",
                    f"{e['pipelined']['cpu_us_per_round']['median']:.0f}"])
    t2 = md(["K separate submits", "sync each: wall us", "CPU us", "no sync: wall us", "CPU us"], sep, right_from=0)
    curve = [[c["k"], f"{c['wall_us']['median']:.1f}", f"{c['wall_us']['spread_pct']:.1f}"] for c in L["batched_curve"]]
    t3 = md(["K dispatches in one submit", "submit + wait wall us", "spread %"], curve, right_from=0)
    return t + "\n\n" + t2 + "\n\n" + t3


# ---------------------------------------------------------------- kernels
def key_rows(sh):
    g = defaultdict(list)
    for r in sh["rows"]:
        g[(r["kind"], r["shape"], r["kernel"], r["m"], r["regime"])].append(r)
    return g


def kernel_table(sh, m, regime="hot", dense_only=True):
    rows = []
    for r in sh["rows"]:
        if r["m"] != m or r["regime"] != regime or not r["kind"] == "dense":
            continue
        rows.append(r)
    out = []
    for r in rows:
        cfg = r["variant"].replace("gemv_", "gv ").replace("gemvq_", "gvq ").replace("gemm_", "gm ")
        sg = f" sg{r['subgroup']}" if r["subgroup"] else ""
        call = f(r.get("call_us")) if "call_us" in r else ""
        cores = f"{r['call_cpu_us'] / r['call_us']:.2f}" if "call_us" in r else ""
        duty = f"{r['gpu_duty_pct']:.0f}" if "gpu_duty_pct" in r else ""
        out.append([r["shape"], r["kernel"], cfg + sg, f(r["gpu_us"], 2), f"{r['spread_pct']:.1f}", f(r["gflops"]),
                    f(r["gbs"]), f"{r['pct_roof']:.0f}", r["bound"][:3], call, cores, duty])
    return md(["shape", "kernel", "config", "GPU us", "spread %", "GFLOP/s", "GB/s", "% roof", "bound",
               "call us", "cores", "GPU duty %"], out, right_from=3)


def kernels_m1(sh, **_):
    return kernel_table(sh, 1)


def kernels_m16(sh, **_):
    return kernel_table(sh, 16)


def kernels_m512(sh, **_):
    return kernel_table(sh, 512)


def kernels_cold(sh, **_):
    rows = []
    hot = {(r["shape"], r["kernel"]): r for r in sh["rows"] if r["kind"] == "dense" and r["m"] == 1 and r["regime"] == "hot"}
    for r in sh["rows"]:
        if r["kind"] != "dense" or r["regime"] != "cold":
            continue
        h = hot[(r["shape"], r["kernel"])]
        rows.append([r["shape"], r["kernel"], f(r["bytes_min"] / 1024, 0), f(h["gpu_us"], 2), f(r["gpu_us"], 2),
                     f"{r['gpu_us'] / h['gpu_us']:.2f}", f(r["gbs"]), f"{r['pct_roof']:.0f}", r.get("pool_copies")])
    return md(["shape", "kernel", "KiB moved", "hot us", "cold us", "cold/hot", "cold GB/s", "% VRAM roof", "pool copies"],
              rows, right_from=2)


def quant_pass(sh, **_):
    q = sh.get("quant_pass") or []
    rows = [[r["k"], r["m"], f(r["gpu_us"], 2), f"{r['spread_pct']:.1f}"] for r in q]
    return md(["K", "M rows", "GPU us", "spread %"], rows, right_from=0)


def answer_roof(sh, **_):
    out = []
    for fmt in ("f32", "f16", "q8", "t2"):
        cells = []
        for m, rg in ((1, "hot"), (1, "cold"), (16, "hot"), (512, "hot")):
            vals = [r["pct_roof"] for r in sh["rows"] if r["kind"] == "dense" and r["kernel"] == fmt and r["m"] == m
                    and r["regime"] == rg]
            cells.append("" if not vals else f"{statistics.median(vals):.0f} ({min(vals):.0f} to {max(vals):.0f})")
        out.append([fmt, *cells])
    return md(["kernel", "M=1 hot", "M=1 cold", "M=16", "M=512"], out, right_from=1)


def answer_peak(sh, **_):
    """Share of the compute peak at M=512: the number that tells how good the tiled GEMM is."""
    out = []
    for fmt in ("f32", "f16", "q8", "t2"):
        vals = [r["pct_compute_peak"] for r in sh["rows"] if r["kind"] == "dense" and r["kernel"] == fmt and r["m"] == 512]
        gf = [r["gflops"] for r in sh["rows"] if r["kind"] == "dense" and r["kernel"] == fmt and r["m"] == 512]
        peak = sh["roof"]["fp32_gflops"] if fmt in ("f32", "f16") else sh["roof"]["int8_gops"]
        out.append([fmt, f"{peak / 1000:.1f}", f"{statistics.median(gf) / 1000:.2f}",
                    f"{max(gf) / 1000:.2f}", f"{statistics.median(vals):.0f}"])
    return md(["kernel", "peak (T/s)", "median M=512 (T/s)", "best M=512 (T/s)", "median % of peak"], out, right_from=1)


def model_cost_rows(sh):
    g = {(r["shape"], r["kernel"], r["m"], r["regime"]): r for r in sh["rows"] if r["kind"] in ("dense", "moe-grouped")}
    out = []
    for model, plan in PLANS.items():
        for phase, m in (("decode", 1), ("prefill", 512)):
            for fmt in ("f32", "f16", "q8", "t2"):
                tot = defaultdict(float)
                ok = True
                for regime in ("hot", "cold"):
                    if regime == "cold" and m != 1:
                        continue
                    for shape, count in plan["dense"] + plan["moe"]:
                        r = g.get((shape, fmt, m, regime))
                        if r is None:
                            ok = False
                            break
                        tot[f"gpu_{regime}"] += count * r["gpu_us"]
                        if regime == "hot":
                            tot["call"] += count * r["call_us"]
                            tot["cpu"] += count * r["call_cpu_us"]
                            tot["disp"] += count * r["dispatches"]
                if not ok:
                    continue
                out.append({"model": model, "phase": phase, "kernel": fmt, "m": m, "gpu_hot_s": tot["gpu_hot"] * 1e-6 / m * 1000,
                            "gpu_cold_s": tot.get("gpu_cold", 0) * 1e-6 / m * 1000 if m == 1 else None,
                            "call_wall_s": tot["call"] * 1e-6 / m * 1000, "call_cpu_s": tot["cpu"] * 1e-6 / m * 1000,
                            "dispatches": tot["disp"]})
    return out


def model_cost(sh, **_):
    rows = []
    for r in model_cost_rows(sh):
        rows.append([r["model"], r["phase"], r["kernel"], f"{r['gpu_hot_s']:.3f}",
                     "" if r["gpu_cold_s"] is None else f"{r['gpu_cold_s']:.3f}",
                     f"{r['call_wall_s']:.3f}", f"{r['call_cpu_s']:.3f}", f"{int(r['dispatches'])}"])
    return md(["model", "phase", "kernel", "GPU-s / 1k tok (hot)", "GPU-s / 1k tok (cold)",
               "wall-s / 1k tok (op by op)", "CPU-s / 1k tok (op by op)", "dispatches per step"], rows, right_from=3) + \
        "\n\nGEMMs only, summed over layers as in `gemm/bench/shapes.py`. 'Op by op' is one submit and one host wait per GEMM. " \
        "GPU-s is device time with launch cost removed. M=1 for decode, M=512 for prefill."


def answer_cost(sh, **_):
    mc = {(r["model"], r["phase"], r["kernel"]): r for r in model_cost_rows(sh)}
    rows = []
    for model in ("nano", "mini"):
        for phase in ("decode", "prefill"):
            cells = []
            for fmt in ("f32", "f16", "q8", "t2"):
                r = mc.get((model, phase, fmt))
                cells.append("" if r is None else f"{r['gpu_hot_s']:.3f}")
            best = min((mc[(model, phase, k)] for k in ("f32", "f16", "q8", "t2") if (model, phase, k) in mc),
                       key=lambda r: r["gpu_hot_s"])
            cells.append(f"{best['kernel']}")
            rows.append([model, phase, *cells])
    return md(["model", "phase", "f32", "f16", "q8", "t2", "cheapest"], rows, right_from=2)


def moe_table(sh, **_):
    rows = []
    for r in sh["rows"]:
        if not r["kind"].startswith("moe"):
            continue
        mode = r["kind"].split("-")[1]
        extra = f"{r['active_experts']} experts" if "active_experts" in r else f"pool {r.get('pool_copies', '')}"
        call = f(r.get("call_us")) if "call_us" in r else ""
        rows.append([r["shape"], r["m"], r["kernel"], mode, r["regime"], r["variant"], r["dispatches"], f(r["gpu_us"], 2),
                     f"{r['spread_pct']:.1f}", f(r["gflops"]), f(r["gbs"]), f"{r['pct_roof']:.0f}", call, extra])
    order = {"mini.moe_top2_of_8": 0, "mini.shared_ffn": 1}
    rows.sort(key=lambda x: (order[x[0]], x[1], x[2], x[3] != "grouped", x[4]))
    return md(["shape", "M", "kernel", "mode", "regime", "config", "dispatches", "GPU us", "spread %", "GFLOP/s",
               "GB/s", "% roof", "call us", "note"], rows, right_from=6)


def moe_grouping_gain(sh, **_):
    g = {(r["shape"], r["kernel"], r["m"], r["kind"]): r for r in sh["rows"] if r["kind"].startswith("moe") and r["regime"] == "hot"}
    rows = []
    for (shape, fmt, m, kind), r in sorted(g.items()):
        if kind != "moe-loop":
            continue
        gr = g[(shape, fmt, m, "moe-grouped")]
        rows.append([shape, m, fmt, f(r["gpu_us"], 2), f(gr["gpu_us"], 2), f"{r['gpu_us'] / gr['gpu_us']:.2f}x",
                     r["dispatches"], gr["dispatches"]])
    return md(["shape", "M", "kernel", "per-expert dispatches us", "grouped us", "grouping gain",
               "dispatches (per-expert)", "dispatches (grouped)"], rows, right_from=1)


# ---------------------------------------------------------------- decode
DECODE_NOTE = ("GPU busy % is the isolated one-token chain time over the wall time per token. "
                "Back-to-back tokens run faster than the isolated chain (warm caches), "
                "so the ratio can pass 100; it is shown as 100+.")


def decode_table(dec, **_):
    rows = []
    for mname, fm in dec["models"].items():
        for fmt, r in fm.items():
            for strat in ("per_op_sync", "per_op_pipelined", "per_layer_sync", "per_layer", "one_submit",
                          "one_submit_queued", "tokens_per_submit_16", "tokens_per_submit_64"):
                s = r[strat]
                rows.append([mname, fmt, strat, r["n_dispatch"], f(s["tokens_per_s"], 0), f(s["wall_us"], 1),
                             f"{s['wall_spread_pct']:.1f}", f(s["cpu_us"], 1), f"{s['cpu_cores']:.2f}",
                             "100+" if s["gpu_busy_pct"] > 100 else f"{s['gpu_busy_pct']:.0f}"])
    return md(["model", "kernel", "submission", "dispatches", "tokens/s", "wall us/token", "spread %", "CPU us/token",
               "cores", "GPU busy %"], rows, right_from=3) + "\n\n" + DECODE_NOTE


def decode_summary(dec, **_):
    rows = []
    for mname, fm in dec["models"].items():
        for fmt, r in fm.items():
            a = r["per_op_sync"]
            b = r["one_submit"]
            c = r["tokens_per_submit_64"]
            rows.append([mname, fmt, r["n_dispatch"], f(a["tokens_per_s"], 0), f(b["tokens_per_s"], 0),
                         f"{b['tokens_per_s'] / a['tokens_per_s']:.1f}x", f(c["tokens_per_s"], 0),
                         f(r["gpu_us_per_token"]["median"], 0), f(a["cpu_us"], 0), f(b["cpu_us"], 0)])
    return md(["model", "kernel", "dispatches", "per-op sync tok/s", "one submit tok/s", "gain", "64 tok/submit tok/s",
              "GPU us/token", "CPU us/token (per-op)", "CPU us/token (one submit)"], rows, right_from=2)


def decode_cfg(dec, **_):
    rows = []
    for mname, fm in dec["models"].items():
        for fmt, r in fm.items():
            c = r["cfg"]
            rows.append([mname, fmt] + [f"{v[0].replace('gemvq_', '').replace('gemv_', '')}" + (f"@{v[1]}" if v[1] else "")
                                         for v in (c["qkv"], c["o"], c["up"], c["down"], c["lm"])])
    return md(["model", "kernel", "qkv", "o (res)", "gate/up", "down (res)", "lm head"], rows, right_from=9)


def decode_breakdown(dec, **_):
    rows = []
    names = None
    for mname, fm in dec["models"].items():
        if mname != "nano-6L":
            continue
        for fmt, r in fm.items():
            b = r.get("op_breakdown_us")
            if not b:
                continue
            names = names or list(b)
            rows.append([fmt, r["n_dispatch"], *[f"{b.get(n, 0):.0f}" for n in names], f"{r['op_sum_us']:.0f}",
                         f"{r['gpu_us_per_token']['median']:.0f}"])
    if not rows:
        return "(missing results)"
    note = "Microseconds per token, summed over the 6 layers. Each op is timed alone, repeated in one command buffer."
    return md(["kernel", "dispatches", *names, "sum of ops alone", "chain (one submit)"], rows, right_from=1) + "\n\n" + note


def train_table(tr, **_):
    rows = []
    for r in tr["rows"]:
        rows.append([r["shape"], r["kernel"], r["variant"] + (f" sg{r['subgroup']}" if r["subgroup"] else ""),
                     f(r["gpu_us"], 1), f"{r['spread_pct']:.1f}", f(r["gflops"]), f(r["gbs"]), f"{r['pct_roof']:.0f}",
                     f"{r['call_cpu_us']:.0f}"])
    return md(["shape", "kernel", "config", "GPU us", "spread %", "GFLOP/s", "GB/s", "% roof", "CPU us per call"],
              rows, right_from=3)


def train_model(tr, **_):
    rows = []
    for r in tr["model_forward"]:
        rows.append([r["model"], r["kernel"], f"{r['forward_us'] / 1000:.2f}", f"{r['gflops'] / 1000:.2f}",
                     f"{r['tokens_per_s_gemm_only_x3']:,.0f}"])
    return md(["model", "kernel", "forward GEMMs, 4096 tokens (ms)", "TFLOP/s", "tokens/s, GEMMs only, 3x forward"],
              rows, right_from=2)


# ---------------------------------------------------------------- llama
def llama_table(ll, **_):
    rows = []
    for r in ll["rows"]:
        be = "Vulkan" if r["backend"] == "vulkan" else "CPU"
        rows.append([r["model"], r["test"], be, r["threads"], f"{r['tokens_per_s']:.0f}", f"{r['stddev']:.0f}",
                     f"{r['spread_pct']:.1f}", "" if r["cores"] is None else f"{r['cores']:.1f}",
                     "" if r["cpu_s_per_1k_tok"] is None else f"{r['cpu_s_per_1k_tok']:.3f}",
                     "" if r.get("gpu_busy_pct") is None else f"{r['gpu_busy_pct']:.0f}"])
    order = {"F16": 0, "Q8_0": 1, "Q4_K_M": 2, "TQ2_0": 3}
    rows.sort(key=lambda x: (x[1], order[x[0]], x[2] != "CPU", x[3]))
    return md(["model", "test", "backend", "threads", "tokens/s", "stddev", "spread %", "cores", "CPU-s / 1k tok",
               "GPU busy %"], rows, right_from=3)


def llama_best(ll, **_):
    rows = []
    for test in ("pp512", "tg128"):
        for model in ("F16", "Q8_0", "Q4_K_M", "TQ2_0"):
            rs = [r for r in ll["rows"] if r["model"] == model and r["test"] == test]
            cpu = [r for r in rs if r["backend"] == "cpu"]
            vk = [r for r in rs if r["backend"] == "vulkan"]
            if not cpu or not vk:
                continue
            bc = max(cpu, key=lambda r: r["tokens_per_s"])
            # Cheapest CPU setting: most tokens per CPU-second.
            cc = min((r for r in cpu if r["cpu_s_per_1k_tok"]), key=lambda r: r["cpu_s_per_1k_tok"])
            bv = max(vk, key=lambda r: r["tokens_per_s"])
            rows.append([test, model, f"{bc['tokens_per_s']:.0f} (t={bc['threads']})",
                         f"{cc['tokens_per_s']:.0f} (t={cc['threads']}, {cc['cpu_s_per_1k_tok']:.3f} CPU-s/1k)",
                         f"{bv['tokens_per_s']:.0f} ({bv['cpu_s_per_1k_tok']:.3f} CPU-s/1k)" if bv["cpu_s_per_1k_tok"] else f"{bv['tokens_per_s']:.0f}",
                         "Vulkan" if bv["tokens_per_s"] > bc["tokens_per_s"] else "CPU"])
    return md(["test", "model", "CPU fastest", "CPU cheapest per token", "Vulkan", "faster device"], rows, right_from=2)


# ---------------------------------------------------------------- conditions
def conditions(rl, sh, dec, ll, **_):
    rows = []
    for name, d in (("roofline", rl), ("shapes", sh), ("decode", dec), ("llama", ll)):
        if d is None:
            continue
        loads = d.get("loads") or [("start", d.get("load_before")), ("end", d.get("load_after"))]
        pcts = [l[1]["system_cpu_pct"] for l in loads if l[1]]
        others = {}
        for _, l in loads:
            for n, p in (l or {}).get("others", []):
                if n != "System Idle Process":
                    others[n] = max(others.get(n, 0), p)
        top = ", ".join(f"{n} {p:.0f}%" for n, p in sorted(others.items(), key=lambda kv: -kv[1])[:4])
        gs = d.get("gpu_sampler")
        rows.append([name, f"{min(pcts):.0f} to {max(pcts):.0f}", len(pcts), top,
                     "" if not gs or gs.get("gpu_busy_pct") is None else f"{gs['gpu_busy_pct']:.0f}"])
    return md(["bench", "system CPU % (min to max)", "snapshots", "busiest other processes (peak % of one core)",
               "own GPU busy % (mean)"], rows, right_from=1)


NAMES = {
    "device": ("rl",), "roofline_peaks": ("rl",), "roofline_bw": ("rl",), "launch": ("rl",),
    "kernels_m1": ("sh",), "kernels_m16": ("sh",), "kernels_m512": ("sh",), "kernels_cold": ("sh",),
    "quant_pass": ("sh",), "answer_roof": ("sh",), "answer_peak": ("sh",), "model_cost": ("sh",),
    "answer_cost": ("sh",), "moe_table": ("sh",), "moe_grouping_gain": ("sh",),
    "decode_table": ("dec",), "decode_summary": ("dec",), "decode_cfg": ("dec",), "decode_breakdown": ("dec",),
    "train_table": ("tr",), "train_model": ("tr",), "llama_table": ("ll",), "llama_best": ("ll",), "conditions": ("rl", "sh", "dec", "ll"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", type=Path)
    ap.add_argument("--only", nargs="*", default=list(NAMES))
    args = ap.parse_args()
    data = {"rl": load("roofline.json"), "sh": load("shapes.json"), "dec": load("decode.json"), "ll": load("llama.json"), "tr": load("train_gemm.json")}
    fns = globals()

    def render(name):
        need = NAMES[name]
        if name != "conditions" and any(data[k] is None for k in need):
            return "(missing results)"
        kw = {k: data[k] for k in ("rl", "sh", "dec", "ll")}
        fn = fns[name]
        if name in ("decode_table", "decode_summary", "decode_cfg", "decode_breakdown"):
            return fn(dec=data["dec"])
        if name in ("train_table", "train_model"):
            return fn(tr=data["tr"])
        if name in ("llama_table", "llama_best"):
            return fn(ll=data["ll"])
        if name == "conditions":
            return fn(rl=kw["rl"], sh=kw["sh"], dec=kw["dec"], ll=kw["ll"])
        if need == ("rl",):
            return fn(data["rl"])
        return fn(data["sh"])

    if args.update:
        text = args.update.read_text(encoding="utf-8")
        for name in args.only:
            pat = re.compile(rf"<!-- BEGIN:{name} -->.*?<!-- END:{name} -->", re.S)
            if not pat.search(text):
                continue
            block = f"<!-- BEGIN:{name} -->\n{render(name)}\n<!-- END:{name} -->"
            text = pat.sub(lambda mo: block, text)
        args.update.write_text(text, encoding="utf-8")
        print("updated", args.update)
        return
    for name in args.only:
        print(f"### {name}\n")
        print(render(name))
        print()


if __name__ == "__main__":
    main()
