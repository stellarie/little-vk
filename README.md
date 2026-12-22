<div align="center">

# ♡ little-vk ♡

**Zero-Python Vulkan 1.3 compute kernels and native Rust driver for small language models~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-vk` (≧∀≦)

</div>

> Experimental toolkit. Requires a Vulkan 1.3 driver with subgroup size control and `VK_KHR_push_descriptor`.

## What is this?

`little-vk` runs small language model inference and device-resident training primitives on Vulkan 1.3 GPUs with zero Python runtime.

It combines two small parts:

- **C11 host and shaders (`include/vkhost.h`, `src/vkhost.c`, `shaders/`).** Loads `libvulkan.so.1` on Linux or `vulkan-1.dll` on Windows at run time. Compiles 40 GLSL compute shaders into 383 SPIR-V binaries listed in `shaders/variants.txt`, including GQA decode/prefill attention with FP16 KV-cache, batched argmax, multi-row `t2` GEMV, and OCR training primitives (`l2norm`, `cosface_kl`, `q8_ste_quant`, `ema_update`, `attn_mha_bidir`, `ocr_tok`).
- **Zero-dependency Rust crate (`little-vk`, `rust/`).** Calls `liblittle_vk` through raw FFI (`rust/ffi.rs`). Provides dense and quantized GEMM (`f32`, `q8`, `t2`), backward GEMM, `DeviceAdamW`, 8-bit 1-moment `DeviceSlimOptim` (`lion_slim.comp`), STE ternary QAT (`t2_qat_quant.comp`), per-loop activation checkpointing (`run_looped_mlp`), and `vk <-> gemm` `t2` weight repacking.

Parameters, gradients, activations, and optimizer state stay in GPU memory while Rust emits structured JSON-lines logs ♡

## Requirements

- C11 compiler and CMake `3.20` or newer.
- Vulkan headers (`find_package(Vulkan)`). On Windows without the Vulkan SDK, CMake falls back to `VK_HEADERS` (default `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`).
- `glslangValidator` or `glslang` on `PATH`.
- A Vulkan `1.3` driver supporting `VK_KHR_push_descriptor`, subgroup size control, `shaderFloat16`, `storageBuffer16BitAccess`, `shaderInt8`, `storageBuffer8BitAccess`, and `shaderIntegerDotProduct` (Mesa RADV works on Linux).
- Rust toolchain (`cargo`, edition `2021`). The crate has zero external Cargo dependencies.
- **Windows:** MinGW-w64 GCC and Ninja. CMake links with `-static`, so `liblittle_vk.dll` imports Windows system DLLs only.

## Build & Install (｀ω´)ゞ

### 1. Clone the repository

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

The C11 host (`include/`, `src/`), GLSL shaders (`shaders/`), and Rust crate (`rust/`, `Cargo.toml`) are ready in place.

### 2. Install system packages (Linux)

On Arch Linux:

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

Your system now has the C compiler, CMake, Vulkan headers, loader, and `glslang`.

### 3. Build the C host library and 383 SPIR-V shaders

On Linux:

```bash
cmake -S . -B build && cmake --build build -j
```

On Windows (with MinGW-w64 `bin` on `PATH` and Ninja):

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

The build writes `build/liblittle_vk.so` on Linux (or `build/liblittle_vk.dll` on Windows) plus 383 SPIR-V files in `build/shaders/`.

### 4. Run the Rust parity test suite

On Linux (`build.rs` embeds `-Wl,-rpath` to `build/`):

```bash
cargo test --test vk_parity
```

On Windows PowerShell (add `build` to `PATH` so `liblittle_vk.dll` is found):

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo test --test vk_parity
```

Cargo runs all 14 parity tests (`vk_parity`) covering buffers, `f32`/`q8`/`t2` GEMMs, backward GEMMs, `DeviceAdamW`, `DeviceSlimOptim`, `t2` STE QAT, loop checkpointing, `t2` repacking, and OCR training kernels (`l2norm`, `cosface_kl`, `q8_ste_quant`, `ema_update`, `attn_mha_bidir`, `ocr_tok`).

## Rust API

| Module | What it does |
|---|---|
| `little_vk::ffi` | Raw C ABI bindings to `include/vkhost.h` (`vkh_init`, `vkh_alloc`, `vkh_pipe`, `vkh_cmd`, `vkh_dispatch`). |
| `little_vk::host` | Safe RAII wrappers (`VkCtx`, `VkBuf`, `VkPipe`, `VkCmd`, `DeviceInfo`) with live and peak VRAM tracking. |
| `little_vk::shaders` | `ShaderLib` loader for `shaders/variants.txt` and lazy SPIR-V pipeline creation. |
| `little_vk::ops` | Push-constant structs and dispatch helpers (`record_gemm_f32`, `record_gemm_q8`, `record_gemm_t2`, `record_t2_qat_quant`, `record_gemm_bw_dx`, `record_gemm_bw_dw`, `record_swiglu`, `record_swiglu_bw`, `record_axpy`, plus `l2norm`, `cosface_kl`, `q8_ste_quant`, `ema_update`, `attn_mha_bidir`, `ocr_tok`). |
| `little_vk::optim` | `DeviceAdamW` (FP32 2-moment AdamW) and `DeviceSlimOptim` (8-bit 1-moment Lion via `lion_slim.comp`) with global L2 norm clipping. |
| `little_vk::trainstep` | `run_looped_mlp` and `LoopRunResult` for per-loop activation checkpointing (`O(1)` inner-loop scratch recomputed during backward). |
| `little_vk::pack` | Host-side `f16` conversion, `q8` (block 32) and ternary `t2` (block 128) quantization, `vk <-> gemm` `t2` repacker (`repack_t2_vk_to_gemm`, `repack_t2_gemm_to_vk`), and CPU reference GEMMs. |
| `little_vk::log` | Structured `[little-vk]` JSON-lines event logger for device info, VRAM allocations, shader loads, and benchmark results. |

### Worked round trip

```rust
use std::path::Path;
use little_vk::host::VkCtx;
use little_vk::ops::record_gemm_f32;
use little_vk::shaders::ShaderLib;

fn main() -> Result<(), String> {
    let ctx = VkCtx::new(-1, 0, true)?;
    let mut shaders = ShaderLib::load(&ctx, Path::new("."))?;

    let (m, n, k) = (64u32, 64u32, 64u32);
    let x = ctx.alloc_slice(&vec![1.0f32; (m * k) as usize], "x")?;
    let w = ctx.alloc_slice(&vec![0.5f32; (n * k) as usize], "w")?;
    let y = ctx.alloc_zeros((m * n * 4) as u64, "y")?;
    let dummy = ctx.alloc_zeros(64, "dummy")?;

    let cmd = ctx.cmd()?;
    cmd.begin(false)?;
    record_gemm_f32(&cmd, &mut shaders, &w, &x, &y, &dummy, m, n, k)?;
    cmd.end()?;
    cmd.submit(true)?;
    let out: Vec<f32> = y.read_vec((m * n) as usize)?;
    println!("y[0] = {}, gpu_us = {:.2}", out[0], cmd.gpu_us());
    Ok(())
}
```

## Benchmarks

`vk_bench` (`rust/bin/vk_bench.rs`) probes the Vulkan device and benchmarks `bw_copy` (64 MB) plus `f32`, `q8`, and `t2` GEMMs (`512 × 1024 × 1024`), printing structured `[little-vk]` JSON lines.

On Linux:

```bash
cargo run --release --bin vk_bench
```

On Windows PowerShell:

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo run --release --bin vk_bench
```

Measured on an AMD Radeon RX 6600 (8 GB, 28 CU) under Windows:

| Kernel | Shape / Size | GPU time | Throughput |
|---|---|---:|---:|
| `bw_copy` | 64 MB (`reps=4`) | 1,130.40 us | 474.94 GB/s |
| `gemm_f32_b64x64_t8` | `512 × 1024 × 1024` | 256.08 us | 4,192.99 GFLOP/s |
| `gemm_q8_b64x64_t8` | `512 × 1024 × 1024` | 196.44 us | 5,466.00 GFLOP/s |
| `gemm_t2_b64x64_t8` | `512 × 1024 × 1024` | 102.20 us | 10,506.28 GFLOP/s |

## Configuration

| Setting | Where | Default |
|---|---|---|
| `VK_HEADERS` | CMake cache (Windows fallback) | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `device_index` | `VkCtx::new(device_index, ...)` | `-1` (auto-select discrete GPU) |
| `enable_timestamps` | `VkCtx::new(..., timestamps)` | `true` for GPU microsecond timing |
| `checkpoint` | `run_looped_mlp(..., checkpoint)` | `true` saves loop-boundary states only |

## Limits (´ ˘ `)

- **Subgroup size:** `attn_decode`, `argmax`, `rmsnorm_q`, `quant_rows`, `quant_rows_t2`, and `gemv_q` require a subgroup size of at least `32`.
- **Windows DLL search path:** `build.rs` sets `-Wl,-rpath` on Linux only; on Windows, place `build/` on `PATH` when running `cargo test` or `cargo run`.
- **Quantization blocks:** `q8` pads `K` to multiples of `32`; ternary `t2` pads `K` to multiples of `128`.
- **Optimizer limits:** `DeviceAdamW` and `DeviceSlimOptim` clip gradients by global L2 norm on the host from `sumsq` partial sums and reject non-finite norms without modifying parameters.

## Develop

Run all 14 native Rust parity tests:

```bash
cargo test --test vk_parity
```

Run the release microbenchmark:

```bash
cargo run --release --bin vk_bench
```

## Related

Part of [little-stack](https://github.com/stellarie/little-stack):

- [little-infer](https://github.com/stellarie/little-infer) — small language model training and serving toolkit (embeds `little-vk` as `vulkan/`).
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU kernels (`f32`, `q8`, `t2`, grouped MoE).
- [little-ocr](https://github.com/stellarie/little-ocr) — pan-CJK ternary OCR reusing `little-gemm` kernels.
- [mimi-chess](https://github.com/stellarie/mimi-chess) — Looped Transformer chess bot trained with the Vulkan backend.

## License

No `LICENSE` file is present in this repository yet. © stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
