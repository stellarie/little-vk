"""Training-sized forward GEMMs: M = 4096 tokens (batch 16 x sequence 256, as in probe/).

Only the forward GEMM Y = X W^T is measured. Backward GEMMs use other operand
layouts and are out of scope for this library (see little-gemm non-goals). A
training step costs about three times the forward GEMM FLOPs, so the table also
gives the GEMM-only token rate under that rule. That rate is an estimate.

    uv run --project vulkan python vulkan/bench/train_gemm.py [--quick]
Writes vulkan/results/train_gemm.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))
from shapes import DENSE, LAYERS, Roof, measure_dense  # noqa: E402

from little_vk import Ctx  # noqa: E402
from little_vk.benchlib import load_snapshot, write_json  # noqa: E402

RESULTS = HERE.parent / "results"
M_TRAIN = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(RESULTS / "train_gemm.json"))
    args = ap.parse_args()
    roof = Roof(RESULTS / "roofline.json")
    rng = np.random.default_rng(20261021)
    out = {"m": M_TRAIN, "rows": [], "loads": [("start", load_snapshot())]}
    with Ctx() as ctx:
        out["device"] = ctx.info
        for name, model, n, k in DENSE:
            if name.endswith(("expert_up", "expert_down")):
                continue
            for fmt in ("f32", "f16"):
                rows = measure_dense(ctx, roof, name, model, n, k, M_TRAIN, fmt, rng, args.quick)
                out["rows"] += rows
                r = rows[0]
                print(f"{name:15s} {fmt} {r['variant']:22s} sg{r['subgroup']:2d} {r['gpu_us']:8.1f} us "
                      f"{r['gflops']:8.1f} GF/s {r['pct_roof']:5.1f}% roof", flush=True)
        # GEMM time of a whole forward pass over 4096 tokens, per model and format.
        plans = {"nano": [("nano.qkv", 6), ("nano.attn_out", 6), ("nano.ffn_up", 6), ("nano.ffn_down", 6),
                          ("nano.lm_head", 1)],
                 "mini": [("mini.qkv", 8), ("mini.attn_out", 8), ("mini.expert_up", 8 * 3), ("mini.expert_down", 8 * 3),
                          ("mini.lm_head", 1)]}
        by = {(r["shape"], r["kernel"]): r for r in out["rows"]}
        out["model_forward"] = []
        for model, plan in plans.items():
            for fmt in ("f32", "f16"):
                try:
                    us = sum(c * by[(s, fmt)]["gpu_us"] for s, c in plan)
                    fl = sum(c * by[(s, fmt)]["flops"] for s, c in plan)
                except KeyError:
                    continue
                out["model_forward"].append({"model": model, "kernel": fmt, "forward_us": us, "flops": fl,
                                             "gflops": fl / us / 1e3,
                                             "tokens_per_s_gemm_only_x3": M_TRAIN / (3 * us * 1e-6)})
    out["loads"].append(("end", load_snapshot()))
    write_json(args.out, out)
    for r in out["model_forward"]:
        print(r)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
