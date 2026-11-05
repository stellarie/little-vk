"""Training step rate of the run F config per linear-layer path, on this host.

One step is batch 8 as 2 micro-batches of 4 x 512 tokens, AdamW, and gradient
clipping at 1.0, as in train/train.py. Tokens are random. The script times
--steps steps after --warmup steps for each --matmul kind, prints tok/s per
kind, and prints the TrainGemm phase profile of the vk run. It writes no files.

    uv run --project train python vulkan/bench/train_step.py [--kinds vk gemm torch] [--split]

--split runs dX and dW in separate submits, so dx_s and dw_s time one kernel each.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train"))
os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")

# vk_autograd preloads the system libdrm before torch, as train.py does.
import vk_autograd  # noqa: E402  # isort: skip
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import gemm_autograd  # noqa: E402
from model import Config, Decoder, set_matmul  # noqa: E402
from optim import ManualAdamW  # noqa: E402

BATCH, MICRO = 8, 4


def run(kind: str, cfg: Config, steps: int, warmup: int, threads: int | None, split: bool) -> dict:
    torch.set_num_threads(threads or gemm_autograd.default_threads(kind))
    torch.manual_seed(0)
    model = Decoder(cfg)
    set_matmul(kind, model)
    if kind == "vk":
        vk_autograd.configure(split_submits=split)
    params = list(model.parameters())
    opt = ManualAdamW(model.param_groups(0.1), 1e-3, betas=(0.9, 0.95))
    g = torch.Generator().manual_seed(1234)
    loss_val = float("nan")
    t0 = 0.0
    for step in range(warmup + steps):
        if step == warmup:
            vk_autograd.reset_timers()
            t0 = time.perf_counter()
        opt.zero_grad()
        total = 0.0
        for _ in range(BATCH // MICRO):
            b = torch.randint(0, cfg.vocab_size, (MICRO, cfg.ctx + 1), generator=g)
            logits = model(b[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), b[:, 1:].reshape(-1)) / (BATCH // MICRO)
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        loss_val = total
    wall = time.perf_counter() - t0
    set_matmul("torch")
    out = {"kind": kind, "threads": torch.get_num_threads(), "steps": steps,
           "step_s": wall / steps, "tok_s": steps * BATCH * cfg.ctx / wall, "last_loss": loss_val}
    if kind == "vk":
        out["split_submits"] = split
        out["profile_s_per_step"] = {k: v / steps for k, v in sorted(vk_autograd.timers().items())}
        vk_autograd.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=["vk", "gemm", "torch"], choices=["vk", "gemm", "torch"])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=None, help="torch threads; default as in train.py")
    ap.add_argument("--split", action="store_true", help="separate dX and dW submits in the vk run")
    args = ap.parse_args()
    cfg = Config()
    if "vk" in args.kinds:
        err = vk_autograd.device_error()
        if err:
            sys.exit(f"no usable Vulkan device: {err}")
    print(json.dumps({"config": cfg.dict(), "batch": BATCH, "micro": MICRO,
                      "tokens_per_step": BATCH * cfg.ctx, "cpu_count": os.cpu_count()}), flush=True)
    for kind in args.kinds:
        print(json.dumps(run(kind, cfg, args.steps, args.warmup, args.threads, args.split)), flush=True)


if __name__ == "__main__":
    main()
