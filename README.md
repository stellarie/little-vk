<div align="center">

# ♡ little-vk ♡

**Vulkan 1.3 compute kernels and a device-resident training step for small language models~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-vk` (≧∀≦)

</div>

> Experimental toolkit. Requires a Vulkan 1.3 driver with subgroup size control and `VK_KHR_push_descriptor`.

## What is this?

`little-vk` runs small language model inference and full decoder training steps on Vulkan 1.3 GPUs.

It combines two small parts:

- **C11 host and shaders (`src/vkhost.c`, `shaders/`).** Loads `libvulkan.so.1` on Linux or `vulkan-1.dll` on Windows at run time. Compiles 27 GLSL compute shaders into 354 SPIR-V binaries listed in `shaders/variants.txt`.
- **Python API (`python/little_vk/`).** Reaches the shared library through `ctypes`. Provides dense and MoE inference (`f32`, `f16`, `q8`, `t2`) plus device-resident training with `TrainStep` and `DeviceAdamW`.

You keep parameters, gradients, activations, and AdamW moments in GPU memory, sending only compact token batches from Python ♡

<p align="center"><img src="docs/architecture.png" alt="Architecture of little-vk showing host callers connecting through the Python API, the C11 ctypes host library, and the Vulkan 1.3 compute runtime to 354 compiled SPIR-V shaders generated from 27 GLSL compute files." width="860"></p>

## Requirements

- C11 compiler and CMake `3.20` or newer.
- Vulkan headers (`find_package(Vulkan)`). On Windows without the Vulkan SDK, CMake falls back to `VK_HEADERS` (default `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`).
- `glslangValidator` or `glslang` on `PATH`.
- A Vulkan `1.3` driver supporting `VK_KHR_push_descriptor`, subgroup size control, `shaderFloat16`, `storageBuffer16BitAccess`, `shaderInt8`, `storageBuffer8BitAccess`, and `shaderIntegerDotProduct` (Mesa RADV works on Linux).
- Python `>=3.12,<3.13` and `uv` (installs `numpy`, `psutil`, `pytest`, and `gguf`).
- **Windows:** MinGW-w64 GCC and Ninja. CMake links with `-static`, so `liblittle_vk.dll` imports Windows system DLLs only.
- **Optional (reference benchmarks only):** `llama.cpp` build `b11756` for `bench/llama.py` and `bench/make_gguf.py`. Tests do not need it.

## Build & Install (｀ω´)ゞ

### 1. Clone the repository

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

The C host (`src/`), shaders (`shaders/`), and Python package (`python/little_vk/`) are ready in place.

### 2. Install system packages (Linux)

On Arch Linux:

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

Your system now has the C compiler, CMake, Vulkan headers, loader, and `glslang`.

### 3. Build the library and shaders

On Linux:

```bash
cmake -S . -B build && cmake --build build -j
```

On Windows (with MinGW-w64 `bin` on `PATH` and Ninja):

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

The build writes `build/liblittle_vk.so` on Linux (or `build/liblittle_vk.dll` on Windows) plus 354 SPIR-V files in `build/shaders/`.

### 4. Sync Python and run tests

```bash
uv run pytest -q tests
```

Run `uv run` on Windows without MinGW `bin` on `PATH` to verify the DLL needs no MinGW runtime.

## Training step

`little_vk.trainstep.TrainStep` records the full forward and backward pass of a dense decoder in one command buffer. The decoder uses tied embedding and head weights, RMSNorm, RoPE, one KV head, and SwiGLU. It also supports looped layers (`n_loops`, `n_prelude`, `n_coda`, `loop_inject`, `loop_norm`, `loop_bptt`), `valid_vocab`, masked targets (`tgt < 0` ignored), and forward-only `eval_loss()`.

- **Optional FP16 mixed precision (`fp16=True`).** Active when the device reports `has_fp16` (`shaderFloat16`). GEMMs use packed FP16 (`PK_F16`, `BK=32` with `K4` bounds checks). Logits, `dlogits`, and MLP activations and gradients (`gu`, `act`, `dact`, `dgu`) use FP16. `softmax_ce_f16` uses **O(1) loss scaling** (`scale=1.0`) to prevent FP16 subnormal underflow, and a final `scale` pass multiplies every parameter gradient by `1/m`.
- **Attention path (`attn`).** `attn="auto"` selects `"fused"` by default: LDS-tiled causal FlashAttention (`attn_train.comp`, FP32 math), storing only per-row log-sum-exp (`lse`). Pass `attn="gemm"` to run tiled GEMM attention, which keeps `T × T` probabilities per saved slot.
- **Submits and host traffic.** One step uses three submits: `loss()`, global L2 norm (`sumsq`), and `adamw`. Each step uploads inputs, targets, sorted row indices, and `vocab_size + 1` offsets (`12` bytes per token plus `4 × (vocab_size + 1)` bytes). It reads `4` bytes per token for `row_loss` plus `sumsq` partial sums, summed in float64 on the host.
- **Gradient accumulation and checkpoints.** `DeviceAdamW(..., accumulate=True)` adds one float32 accumulator per parameter (`30.8 MB` for run F). Call `accumulate_grads(weight)` after each micro-batch (one extra submit per pass); `step()` clears the accumulator in the update submit. `state_dict()` and `load_state_dict()` validate keys, names, shapes, and `t` before writing.

<p align="center"><img src="docs/train-step.png" alt="Device-resident TrainStep and DeviceAdamW cycle across three Vulkan submits, showing batch upload, forward pass, cross-entropy loss with optional FP16 O(1) scaling, backward pass, end-of-step 1/m gradient scaling, optional accumulation, global L2 norm, and clipped AdamW update." width="860"></p>

## Python API

| Module | What it does |
|---|---|
| `little_vk` (`host.py`) | `Ctx`, `Buf`, `Pipe`, `Cmd`, `VkError`, `MANIFEST`, `build_dir()`, and `push()` over `ctypes`. |
| `little_vk.kernels` | `Weights` and `Dense` forward wrappers for `f32`, `f16`, `q8`, and `t2` with optional residual add. |
| `little_vk.pack` | Host-side quantization, packing, and NumPy references for `q8` (block 32) and ternary `t2` (block 128). |
| `little_vk.moe` | `MoeLayer` grouped (segmented) MoE FFN with optional shared expert (`gemm` and `gemv` tiles). |
| `little_vk.decode` | `DecodeNet` batch-1 decode benchmark driver (no RoPE, static KV cache, random weights). |
| `little_vk.backward` | `DeviceWeight` and `TrainGemm` per-linear float32 forward and backward GEMMs (`dX`, `dW`). |
| `little_vk.trainops` | `record()` and `sumsq_groups()` for non-GEMM training dispatches (`rmsnorm`, `rope`, `attn_fwd`, `swiglu`, `softmax_ce`, `adamw`). |
| `little_vk.trainstep` | `Dims` and `TrainStep` device-resident training and evaluation (`loss()`, `eval_loss()`, `set_params()`, `get_params()`). |
| `little_vk.adamw` | `DeviceAdamW` global-norm clipping, AdamW update, gradient accumulation, and `state_dict()` export. |
| `little_vk.measure` | Shared `time_amortized` and per-call timing helpers using GPU timestamps. |
| `little_vk.benchlib` | `GpuSampler` (`typeperf` on Windows, DRM `fdinfo` on Linux) and machine-load snapshots. |

### Worked round trip

```python
import numpy as np
from little_vk import Ctx
from little_vk.adamw import DeviceAdamW
from little_vk.trainstep import Dims, TrainStep

dims = Dims(
    vocab_size=8192, hidden=256, n_layers=6, n_heads=8,
    ffn=1024, ctx=512, rope_theta=10000.0, eps=1e-6, fp16=True,
)
with Ctx() as ctx:
    step = TrainStep(ctx, dims, batch=8, seq=512)
    step.set_params(params)  # float32 arrays matching torch state_dict names
    opt = DeviceAdamW(step, weight_decay=0.1)

    tokens = np.random.randint(0, dims.vocab_size, size=(8, 513), dtype=np.int32)
    loss = step.loss(tokens)          # or step.loss(inp, targets) for masked SFT
    norm = opt.step(lr=1e-3, clip=1.0)
    val_loss = step.eval_loss(tokens) # forward + cross-entropy only
    updated = step.get_params()
```

## Benchmarks

`bench/train_step_dev.py` times `TrainStep` and `DeviceAdamW` with random parameters and tokens. It defaults to the run F shape (vocab `8192`, hidden `256`, `6` layers, `8` heads, FFN `1024`, ctx `512`) at batch `8 × 512`, needs no dataset or `psutil`, and prints one JSON line. It currently benchmarks float32 `Dims`.

```bash
uv run python bench/train_step_dev.py
uv run python bench/train_step_dev.py --attn gemm --steps 5
uv run python bench/train_step_dev.py --batch 16 --seq 512
uv run python bench/train_step_dev.py --seq 1024 --ctx 1024
```

> The table below is a **2026-11-18 baseline** measured on an AMD Radeon RX 6600 (8 GB) under Windows, using float32 **before** the December 2026 LDS-tiled FlashAttention and FP16 updates. In that baseline, `auto` chose `gemm`; current code selects `fused` by default.

Each value is the median of 10 steps after 2 warm-up steps, except `8 × 256` fused (5 steps):

| Batch × sequence | `attn` | `loss()` wall | `loss()` GPU | Full step | tokens/s | Dispatches | `device_bytes` | Host up | Host down |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 512 | gemm | 82.6 ms | 81.6 ms | 85.9 ms | 47,700 | 2,493 | 1.29 GB | 81,924 B | 22,836 B |
| 8 × 512 | fused (pre-LDS) | 1,259 ms | 1,258 ms | 1,260 ms | 3,250 | 183 | 0.79 GB | 81,924 B | 22,836 B |
| 8 × 256 | gemm | 32.9 ms | 32.0 ms | 34.8 ms | 58,900 | 1,341 | 0.59 GB | 57,348 B | 14,644 B |
| 8 × 256 | fused (pre-LDS) | 399 ms | 399 ms | 404 ms | 5,070 | 183 | 0.46 GB | 57,348 B | 14,644 B |
| 16 × 512 | gemm | 161 ms | 160 ms | 163 ms | 50,200 | 4,797 | 2.46 GB | 131,076 B | 39,220 B |
| 8 × 1024 (ctx 1024) | gemm | 190 ms | 188 ms | 192 ms | 42,700 | 4,797 | 3.40 GB | 131,076 B | 39,220 B |

Two repeat runs at `8 × 512` took `86.2 ms` and `84.7 ms`. On 2026-11-17 on the same machine (`8 × 512`), the earlier per-linear path (`TrainGemm`) spent about `640 ms` wall on GEMMs alone, and 8 CPU threads with `little-gemm` took about `226 ms` for all GEMMs.

## Configuration

| Setting | Where | Default |
|---|---|---|
| `LITTLE_VK_BUILD` | environment (`host.py`) | `build` |
| `VK_HEADERS` | CMake cache (Windows fallback) | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `Dims.fp16` | `TrainStep` `Dims` | `False` (requires `has_fp16`) |
| `attn` | `TrainStep(..., attn=...)` | `"auto"` (selects `"fused"`) |
| `accumulate` | `DeviceAdamW(..., accumulate=...)` | `False` |
| `LLAMA_BENCH_CPU` | environment (`bench/llama.py`) | `third_party/llama.cpp/build-cpu/bin/llama-bench` (Win: `third_party/llama-cpu/llama-bench.exe`) |
| `LLAMA_BENCH_VULKAN` | environment (`bench/llama.py`) | `third_party/llama.cpp/build-vulkan/bin/llama-bench` (Win: `third_party/llama-vulkan/llama-bench.exe`) |
| `LLAMA_QUANTIZE` | environment (`bench/make_gguf.py`) | `third_party/llama.cpp/build-cpu/bin/llama-quantize` (Win: `third_party/llama-cpu/llama-quantize.exe`) |
| `HIP_VISIBLE_DEVICES` | environment (`bench/train_step.py`) | `-1` when unset |

## Limits (´ ˘ `)

- **Precision:** Parameters, gradients, `DeviceAdamW` moments, and `attn_train.comp` stay float32. `Dims.fp16=True` falls back to float32 when the device lacks `shaderFloat16`.
- **Decoder shape:** `TrainStep` trains a dense decoder with one KV head only (no MoE or ternary weights). `hidden`, `ffn`, and `qkv` width (`hidden + 2 × head_dim`) must be multiples of `16`. `vocab_size` must be a multiple of `4`. `head_dim` must be even in `2..128`. `seq` must be in `1..ctx`.
- **Workgroup limits:** `TrainStep` checks grids against `65,535` workgroups per dimension before allocating buffers. `batch × seq <= 65,535`, `vocab_size <= 65,532`, `batch × seq × hidden <= 16,776,960`, `hidden <= 2,097,120`, and `ffn <= 2,097,120`.
- **Buffer limits:** `TrainStep` raises `ValueError` before allocation if any single buffer exceeds `ctx.info["max_alloc"]`. `DeviceAdamW` rejects any parameter with more than `16,776,960` elements.
- **GEMM attention:** `attn="gemm"` raises `ValueError` unless `head_dim` is a multiple of `16`, storage offset alignment divides `16`, and each score buffer fits within `max_alloc`.
- **Optimizer state:** `DeviceAdamW.state_dict()` raises `ValueError` while accumulated gradients wait for a step. `load_state_dict()` does not verify finiteness. `step()` raises `FloatingPointError` on a non-finite norm without modifying parameters.
- **Decode & subgroups:** `attn_decode` accepts KV length `1..512`. `attn_decode`, `argmax`, `rmsnorm_q`, `quant_rows`, `quant_rows_t2`, and `gemv_q` require a subgroup size of at least `32`.
- **Benchmark scope:** `DecodeNet` has no RoPE, a static KV cache, and random weights. GPU load sampling uses `typeperf` on Windows and DRM `fdinfo` (`amdgpu`) on Linux; `bench/train_step_dev.py` reports no GPU load.

## Develop

Run the test suite (625 collected tests):

```bash
uv run pytest -q tests
```

Regenerate `shaders/variants.txt` after editing variant tables, then rebuild:

```bash
uv run python shaders/gen_variants.py
```

Other benchmark scripts (run with `uv run python bench/<script>.py --help` for options):

```bash
uv run python bench/roofline.py --quick
uv run python bench/decode.py --quick
uv run python bench/train_gemm.py --quick
```

To run the optional `llama.cpp` reference benchmarks (`b11756`) on Linux:

```bash
git clone --branch b11756 --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu -DGGML_VULKAN=OFF
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-vulkan -DGGML_VULKAN=ON
cmake --build third_party/llama.cpp/build-cpu --target llama-bench llama-quantize -j
cmake --build third_party/llama.cpp/build-vulkan --target llama-bench -j
```

## Related

Part of [little-stack](https://github.com/stellarie/little-stack):

- [little-infer](https://github.com/stellarie/little-infer) — small language model training and serving toolkit (embeds `little-vk` as `vulkan/`).
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU kernels (`f32`, `q8`, `t2`, grouped MoE).
- [little-ocr](https://github.com/stellarie/little-ocr) — pan-CJK ternary OCR reusing `little-gemm` kernels.
- [mimi-chess](https://github.com/stellarie/mimi-chess) — Looped Transformer chess bot trained with the Vulkan backend.

## License

No `LICENSE` file is present in this repository yet. © stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
