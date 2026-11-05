"""Build a random-weight, littlest-shaped Llama GGUF in F16, then quantize it with llama-quantize.

Shape: 6 layers, hidden 256, 8 heads x 32, 1 KV head, FFN 768, vocab 8192, tied embeddings.
The FFN is 768, not 683: K-quants and TQ2_0 need rows that are a multiple of 256, and ggml
cannot store the 683-wide down projection in those types. 768 is the next multiple of 256.
Weights are random, so these files measure speed and nothing else.

    uv run --project vulkan python vulkan/bench/make_gguf.py
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "results" / "models"
if sys.platform == "win32":
    _QUANTIZE_DEFAULT = ROOT / "third_party" / "llama-cpu" / "llama-quantize.exe"
else:
    _QUANTIZE_DEFAULT = ROOT / "third_party" / "llama.cpp" / "build-cpu" / "bin" / "llama-quantize"
QUANTIZE = Path(os.environ.get("LLAMA_QUANTIZE", _QUANTIZE_DEFAULT))

HIDDEN, HEADS, HEAD_DIM, KV_HEADS, FFN, VOCAB, LAYERS, CTX = 256, 8, 32, 1, 768, 8192, 6, 512
TYPES = ["Q8_0", "Q4_K_M", "TQ2_0"]


def build_f16(path: Path, seed: int = 11) -> None:
    import gguf

    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_name("littlest-random")
    w.add_context_length(CTX)
    w.add_embedding_length(HIDDEN)
    w.add_block_count(LAYERS)
    w.add_feed_forward_length(FFN)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_vocab_size(VOCAB)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)

    tokens = [b"<unk>", b"<s>", b"</s>"]
    types = [2, 3, 3]
    for i in range(256):
        tokens.append(f"<0x{i:02X}>".encode())
        types.append(6)
    while len(tokens) < VOCAB:
        tokens.append(f"▁t{len(tokens)}".encode())
        types.append(1)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * VOCAB)
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def mat(out, inp):
        return (rng.standard_normal((out, inp)) / np.sqrt(inp)).astype(np.float16)

    def norm(n):
        return rng.uniform(0.9, 1.1, n).astype(np.float32)

    w.add_tensor("token_embd.weight", (rng.standard_normal((VOCAB, HIDDEN)) * 0.1).astype(np.float16))
    w.add_tensor("output_norm.weight", norm(HIDDEN))
    for i in range(LAYERS):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", norm(HIDDEN))
        w.add_tensor(p + "attn_q.weight", mat(HEADS * HEAD_DIM, HIDDEN))
        w.add_tensor(p + "attn_k.weight", mat(KV_HEADS * HEAD_DIM, HIDDEN))
        w.add_tensor(p + "attn_v.weight", mat(KV_HEADS * HEAD_DIM, HIDDEN))
        w.add_tensor(p + "attn_output.weight", mat(HIDDEN, HEADS * HEAD_DIM))
        w.add_tensor(p + "ffn_norm.weight", norm(HIDDEN))
        w.add_tensor(p + "ffn_gate.weight", mat(FFN, HIDDEN))
        w.add_tensor(p + "ffn_up.weight", mat(FFN, HIDDEN))
        w.add_tensor(p + "ffn_down.weight", mat(HIDDEN, FFN))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    f16 = MODELS / "nano-F16.gguf"
    if not f16.exists():
        build_f16(f16)
    print("built", f16, f16.stat().st_size, "bytes")
    for t in TYPES:
        out = MODELS / f"nano-{t}.gguf"
        if out.exists():
            continue
        r = subprocess.run([str(QUANTIZE), str(f16), str(out), t], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(f"llama-quantize {t} failed")
        print("quantized", out.name, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
