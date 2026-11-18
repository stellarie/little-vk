"""bench/train_step_dev.py runs as a subprocess and prints the JSON line that the README documents.

SC9: one JSON line with the documented fields, and the host traffic that the README formula gives.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from little_vk.trainops import sumsq_groups
from test_trainstep import SMALL, param_shapes

SCRIPT = Path(__file__).resolve().parents[1] / "bench" / "train_step_dev.py"
BATCH, SEQ = 2, 16
FIELDS = ("step_s", "tok_s", "gpu_ms", "host_bytes_up", "host_bytes_down", "device_bytes", "attn", "loss_dispatches")


def run_bench(*extra):
    """The script with the SMALL dims. The child inherits the environment, so it finds the same build."""
    args = ["--vocab", SMALL.vocab_size, "--hidden", SMALL.hidden, "--layers", SMALL.n_layers,
            "--heads", SMALL.n_heads, "--ffn", SMALL.ffn, "--ctx", SMALL.ctx, "--batch", BATCH, "--seq", SEQ,
            "--steps", 2, "--warmup", 1, *extra]
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True,
                          timeout=300)


def test_sc9_bench_prints_one_json_line():
    done = run_bench()
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert len(lines) == 1, done.stdout
    out = json.loads(lines[0])
    assert all(f in out for f in FIELDS), sorted(set(FIELDS) - out.keys())
    n_tok = BATCH * SEQ
    assert out["tokens_per_step"] == n_tok
    assert out["step_s"] > 0
    assert out["tok_s"] == n_tok / out["step_s"]
    assert out["attn"] in ("gemm", "fused")
    assert out["device_bytes"] > 0 and out["loss_dispatches"] > 0
    # Up: inputs, targets and the sorted index at 4 bytes per token each, and the vocabulary + 1 offsets.
    assert out["host_bytes_up"] == 12 * n_tok + 4 * (SMALL.vocab_size + 1)
    # Down: one loss per token, and the partial sums of the squared gradients that the clip reads.
    slots = sum(sumsq_groups(int(np.prod(s))) for s in param_shapes(SMALL).values())
    assert out["host_bytes_down"] == 4 * n_tok + 4 * slots


def test_sc9_bench_with_zero_steps_exits_with_an_error():
    done = run_bench("--steps", 0)
    assert done.returncode != 0
    assert "--steps" in done.stderr
    assert done.stdout == ""
