<div align="center">

# ♡ little-vk ♡

**零 Python 依赖的 Vulkan 1.3 计算内核与原生 Rust 小型语言模型驱动~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-vk` (≧∀≦)

</div>

> 实验性工具包。需要支持子组大小控制（subgroup size control）和 `VK_KHR_push_descriptor` 的 Vulkan 1.3 驱动。

## 这是什么？

`little-vk` 在 Vulkan 1.3 GPU 上运行小型语言模型推理与设备常驻训练原语，不依赖 Python 运行时。

它由两个精简部分组成：

- **C11 宿主与着色器（`include/vkhost.h`、`src/vkhost.c`、`shaders/`）。** 运行时动态加载 Linux 的 `libvulkan.so.1` 或 Windows 的 `vulkan-1.dll`。按 `shaders/variants.txt` 将 40 个 GLSL 计算着色器编译为 383 个 SPIR-V 二进制文件，涵盖带 FP16 KV 缓存的 GQA 解码/预填充注意力、批量 argmax、多行 `t2` GEMV 与 OCR 训练原语（`l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。
- **零依赖 Rust crate（`little-vk`、`rust/`）。** 通过原生 FFI（`rust/ffi.rs`）调用 `liblittle_vk`。提供稠密与量化 GEMM（`f32`、`q8`、`t2`）、反向 GEMM、`DeviceAdamW`、8-bit 单动量 `DeviceSlimOptim`（`lion_slim.comp`）、STE 三值 QAT（`t2_qat_quant.comp`）、逐循环激活检查点（`run_looped_mlp`）以及 `vk <-> gemm` `t2` 权重重排。

参数、梯度、激活值与优化器状态全部驻留在 GPU 显存中，Rust 端输出结构化 JSON-lines 日志 ♡

## 环境要求

- C11 编译器与 CMake `3.20` 及以上版本。
- Vulkan 头文件（通过 `find_package(Vulkan)` 查找）。在未安装 Vulkan SDK 的 Windows 环境下，CMake 回退到 `VK_HEADERS`（默认 `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`）。
- `PATH` 中的 `glslangValidator` 或 `glslang`。
- 支持 `VK_KHR_push_descriptor`、子组大小控制、`shaderFloat16`、`storageBuffer16BitAccess`、`shaderInt8`、`storageBuffer8BitAccess` 与 `shaderIntegerDotProduct` 的 Vulkan `1.3` 驱动（Linux 下可使用 Mesa RADV）。
- Rust 工具链（`cargo`，edition `2021`）。本 crate 无任何外部 Cargo 依赖。
- **Windows：** MinGW-w64 GCC 与 Ninja。CMake 使用 `-static` 静态链接，`liblittle_vk.dll` 仅依赖 Windows 系统 DLL。

## 构建与安装 (｀ω´)ゞ

### 1. 克隆仓库

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

C11 宿主源码（`include/`、`src/`）、GLSL 着色器（`shaders/`）与 Rust crate（`rust/`、`Cargo.toml`）均已就绪。

### 2. 安装系统包（Linux）

在 Arch Linux 上执行：

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

此时系统已安装 C 编译器、CMake、Vulkan 头文件、加载器与 `glslang`。

### 3. 构建 C 宿主库与 383 个 SPIR-V 着色器

Linux：

```bash
cmake -S . -B build && cmake --build build -j
```

Windows（确保 MinGW-w64 `bin` 目录在 `PATH` 中，并已安装 Ninja）：

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

构建将在 Linux 下生成 `build/liblittle_vk.so`（Windows 下为 `build/liblittle_vk.dll`），并在 `build/shaders/` 中生成 383 个 SPIR-V 文件。

### 4. 运行 Rust 一致性测试集

Linux（`build.rs` 自动嵌入指向 `build/` 的 `-Wl,-rpath`）：

```bash
cargo test --test vk_parity
```

Windows PowerShell（将 `build` 加入 `PATH` 以便加载 `liblittle_vk.dll`）：

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo test --test vk_parity
```

Cargo 将运行全部 14 项一致性测试（`vk_parity`），覆盖缓冲区、`f32`/`q8`/`t2` GEMM、反向 GEMM、`DeviceAdamW`、`DeviceSlimOptim`、`t2` STE QAT、循环检查点、`t2` 重排与 OCR 训练内核（`l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。

## Rust API

| 模块 | 功能说明 |
|---|---|
| `little_vk::ffi` | 对应 `include/vkhost.h` 的原生 C ABI 绑定（`vkh_init`、`vkh_alloc`、`vkh_pipe`、`vkh_cmd`、`vkh_dispatch`）。 |
| `little_vk::host` | 带实时与峰值显存追踪的安全 RAII 封装（`VkCtx`、`VkBuf`、`VkPipe`、`VkCmd`、`DeviceInfo`）。 |
| `little_vk::shaders` | `shaders/variants.txt` 注册表加载器 `ShaderLib` 与按需 SPIR-V 管线创建。 |
| `little_vk::ops` | Push-constant 结构体与调度封装（`record_gemm_f32`、`record_gemm_q8`、`record_gemm_t2`、`record_t2_qat_quant`、`record_gemm_bw_dx`、`record_gemm_bw_dw`、`record_swiglu`、`record_swiglu_bw`、`record_axpy`，以及 `l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。 |
| `little_vk::optim` | 带全局 L2 范数裁剪的 `DeviceAdamW`（FP32 双动量）与 `DeviceSlimOptim`（基于 `lion_slim.comp` 的 8-bit 单动量 Lion）。 |
| `little_vk::trainstep` | 逐循环激活检查点 `run_looped_mlp` 与 `LoopRunResult`（反向传播时在 `O(1)` 暂存缓冲区中重算循环内部激活）。 |
| `little_vk::pack` | 主机端 `f16` 转换、`q8`（块 32）与三值 `t2`（块 128）量化、`vk <-> gemm` `t2` 重排器（`repack_t2_vk_to_gemm`、`repack_t2_gemm_to_vk`）及 CPU 参考 GEMM。 |
| `little_vk::log` | 输出 `[little-vk]` 结构化 JSON-lines 日志，记录设备信息、显存分配、着色器加载与基准结果。 |

### 完整调用示例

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

## 基准测试

`vk_bench`（`rust/bin/vk_bench.rs`）探测 Vulkan 设备并测试 `bw_copy`（64 MB）以及 `f32`、`q8`、`t2` GEMM（`512 × 1024 × 1024`），输出 `[little-vk]` 结构化 JSON 行。

Linux：

```bash
cargo run --release --bin vk_bench
```

Windows PowerShell：

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo run --release --bin vk_bench
```

在 Windows 下的 AMD Radeon RX 6600（8 GB，28 CU）实测数据：

| 内核 | 形状 / 大小 | GPU 耗时 | 吞吐 |
|---|---|---:|---:|
| `bw_copy` | 64 MB（`reps=4`） | 1,130.40 us | 474.94 GB/s |
| `gemm_f32_b64x64_t8` | `512 × 1024 × 1024` | 256.08 us | 4,192.99 GFLOP/s |
| `gemm_q8_b64x64_t8` | `512 × 1024 × 1024` | 196.44 us | 5,466.00 GFLOP/s |
| `gemm_t2_b64x64_t8` | `512 × 1024 × 1024` | 102.20 us | 10,506.28 GFLOP/s |

## 配置项

| 配置项 | 位置 | 默认值 |
|---|---|---|
| `VK_HEADERS` | CMake 缓存（Windows 回退） | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `device_index` | `VkCtx::new(device_index, ...)` | `-1`（自动选择独立 GPU） |
| `enable_timestamps` | `VkCtx::new(..., timestamps)` | `true`（启用 GPU 微秒级计时） |
| `checkpoint` | `run_looped_mlp(..., checkpoint)` | `true`（仅保存循环边界状态） |

## 限制说明 (´ ˘ `)

- **子组大小：** `attn_decode`、`argmax`、`rmsnorm_q`、`quant_rows`、`quant_rows_t2` 与 `gemv_q` 要求子组大小至少为 `32`。
- **Windows DLL 搜索路径：** `build.rs` 仅在 Linux 上设置 `-Wl,-rpath`；在 Windows 上运行 `cargo test` 或 `cargo run` 时需将 `build/` 加入 `PATH`。
- **量化分块：** `q8` 将 `K` 补齐为 `32` 的倍数；三值 `t2` 将 `K` 补齐为 `128` 的倍数。
- **优化器限制：** `DeviceAdamW` 与 `DeviceSlimOptim` 在主机端汇总 `sumsq` 部分和计算全局 L2 范数裁剪，遇到非有限范数时拒绝更新且不修改参数。

## 开发

运行全部 14 项原生 Rust 一致性测试：

```bash
cargo test --test vk_parity
```

运行 Release 模式微基准测试：

```bash
cargo run --release --bin vk_bench
```

## 相关仓库

隶属于 [little-stack](https://github.com/stellarie/little-stack)：

- [little-infer](https://github.com/stellarie/little-infer) — 小型语言模型训练与服务工具包（以 `vulkan/` 嵌入 `little-vk`）。
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU 内核（`f32`、`q8`、`t2`、分组 MoE）。
- [little-ocr](https://github.com/stellarie/little-ocr) — 复用 `little-gemm` 内核的泛 CJK 三值 OCR。
- [mimi-chess](https://github.com/stellarie/mimi-chess) — 基于 Vulkan 后端训练的 Looped Transformer 国际象棋引擎。

## 许可证

本仓库目前尚未包含 `LICENSE` 文件。© stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
