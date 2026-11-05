"""Mutation check: break one line of a shader, rebuild, and confirm the tests catch it.

Run from the repository root:  python vulkan/tests/mutation_check.py
It edits files in vulkan/shaders/, rebuilds, and restores them. Do not run it next to a benchmark.
The file name has no test_ prefix, so pytest does not collect it.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SH = ROOT / "vulkan" / "shaders"
UV = shutil.which("uv") or "uv"

# (label, shader file, old text, new text, pytest selection)
MUTATIONS = [
    ("t2 plane shift", "gemv_q.comp", "int((u >> 2) & 0x03030303u), xv.y", "int((u >> 3) & 0x03030303u), xv.y",
     "vulkan/tests/test_dense.py -k 't2 and gemv'"),
    ("q8 gemm scale", "gemm_q8.comp", "acc[i][j] += float(s) * ws;", "acc[i][j] += float(s);",
     "vulkan/tests/test_dense.py -k 'q8 and gemm'"),
    ("t2 gemm offset", "gemm_t2.comp", "float(si[i][j] - Xsm[ty * uint(TM) + uint(i)])", "float(si[i][j])",
     "vulkan/tests/test_dense.py -k 't2 and gemm'"),
    ("fp gemm A transpose", "gemm_fp.comp", "As[kq * 4u + 1u][m >> 2][m & 3u] = v.y;",
     "As[kq * 4u + 1u][m >> 2][m & 3u] = v.x;", "vulkan/tests/test_dense.py -k 'f32 and gemm'"),
    ("gemv residual", "gemv_fp.comp", "s += res[row * pc.ldy + n];", "s += 0.0;",
     "vulkan/tests/test_dense.py -k residual"),
    ("moe expert offset", "gemv_fp.comp", "wbase4 = uint(tl.x) * pc.N * pc.k4;", "wbase4 = 0u;",
     "vulkan/tests/test_moe.py -k 'all_configs and f32'"),
    ("moe gate weight", "gemm_fp.comp", "s = rw[row];", "s = 1.0;",
     "vulkan/tests/test_moe.py -k 'matches_reference and f32'"),
    ("xsum cluster", "quant_rows.comp", "subgroupClusteredAdd(s, 32u)", "subgroupClusteredAdd(s, 16u)",
     "vulkan/tests/test_glue.py -k quant_rows"),
    ("attention scale", "attn_decode.comp", "subgroupClusteredAdd(s, 4u) * pc.scale", "subgroupClusteredAdd(s, 4u)",
     "vulkan/tests/test_glue.py -k attention"),
    ("argmax tie", "argmax.comp", "shi[i] < gi", "shi[i] > gi", "vulkan/tests/test_glue.py -k argmax"),
    ("dot operand sign", "gemm_q8.comp", "dotPacked4x8AccSatEXT(xr[i][0].x, w0.x, 0)",
     "dotPacked4x8AccSatEXT(xr[i][0].x, w0.x ^ 0x80, 0)", "vulkan/tests/test_dense.py -k 'q8_no_saturation'"),
    ("bw dx operand transpose", "gemm_bw.comp", "As[rq * 4u + 1u][m >> 2][m & 3u] = v.y;",
     "As[rq * 4u + 1u][m >> 2][m & 3u] = v.x;", "vulkan/tests/test_backward.py -k 'odd_shapes or tile'"),
    ("bw dw operand transpose", "gemm_bw.comp", "As[rr][q] = v;", "As[rr][q] = v.yxzw;",
     "vulkan/tests/test_backward.py -k 'odd_shapes or tile'"),
    ("bw dw tail row", "gemm_bw.comp", "if (m < pc.L && n4 < pc.lda4)", "if (m + 1u < pc.L && n4 < pc.lda4)",
     "vulkan/tests/test_backward.py -k 'odd_shapes or tile'"),
]


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def build():
    r = run(["cmake", "--build", "vulkan/build"])
    if r.returncode:
        print(r.stdout[-1500:], r.stderr[-1500:])
        sys.exit("build failed")


def main() -> int:
    results = []
    for name, fname, old, new, tests in MUTATIONS:
        path = SH / fname
        orig = path.read_text()
        assert old in orig, (name, old)
        path.write_text(orig.replace(old, new, 1))
        try:
            build()
            target, sel = tests.split(" -k ")
            r = run([UV, "run", "--project", "vulkan", "pytest", target, "-q", "-x", "-k", sel.strip("'")])
            results.append((name, r.returncode != 0))
            print(f"{name:24s} {'CAUGHT' if r.returncode else 'MISSED'}", flush=True)
        finally:
            path.write_text(orig)
    build()
    missed = [n for n, caught in results if not caught]
    print("restored and rebuilt; missed:", missed)
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
