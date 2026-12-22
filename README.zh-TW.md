<div align="center">

# ♡ little-vk ♡

**零 Python 相依的 Vulkan 1.3 運算核心與原生 Rust 小型語言模型驅動~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-vk` (≧∀≦)

</div>

> 實驗性工具組。需要支援子群組大小控制（subgroup size control）與 `VK_KHR_push_descriptor` 的 Vulkan 1.3 驅動程式。

## 這是什麼？

`little-vk` 在 Vulkan 1.3 GPU 上執行小型語言模型推論與裝置常駐訓練原語，不需任何 Python 執行階段。

它由兩個精簡部分組成：

- **C11 主機與著色器（`include/vkhost.h`、`src/vkhost.c`、`shaders/`）。** 於執行階段動態載入 Linux 的 `libvulkan.so.1` 或 Windows 的 `vulkan-1.dll`。依據 `shaders/variants.txt` 將 40 個 GLSL 運算著色器編譯為 383 個 SPIR-V 二進位檔案，涵蓋具 FP16 KV 快取的 GQA 解碼／預填充注意力、批次 argmax、多列 `t2` GEMV 與 OCR 訓練原語（`l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。
- **零相依 Rust crate（`little-vk`、`rust/`）。** 透過原生 FFI（`rust/ffi.rs`）呼叫 `liblittle_vk`。提供稠密與量化 GEMM（`f32`、`q8`、`t2`）、反向 GEMM、`DeviceAdamW`、8-bit 單動量 `DeviceSlimOptim`（`lion_slim.comp`）、STE 三值 QAT（`t2_qat_quant.comp`）、逐迴圈啟動檢查點（`run_looped_mlp`）以及 `vk <-> gemm` `t2` 權重重排。

參數、梯度、啟動值與最佳化器狀態皆常駐於 GPU 視訊記憶體，Rust 端輸出結構化 JSON-lines 日誌 ♡

## 系統需求

- C11 編譯器與 CMake `3.20` 以上版本。
- Vulkan 標頭檔（透過 `find_package(Vulkan)` 尋找）。在未安裝 Vulkan SDK 的 Windows 環境下，CMake 會改用 `VK_HEADERS`（預設為 `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`）。
- 位於 `PATH` 中的 `glslangValidator` 或 `glslang`。
- 支援 `VK_KHR_push_descriptor`、子群組大小控制、`shaderFloat16`、`storageBuffer16BitAccess`、`shaderInt8`、`storageBuffer8BitAccess` 與 `shaderIntegerDotProduct` 的 Vulkan `1.3` 驅動程式（Linux 可使用 Mesa RADV）。
- Rust 工具鏈（`cargo`，edition `2021`）。本 crate 沒有任何外部 Cargo 相依套件。
- **Windows：** MinGW-w64 GCC 與 Ninja。CMake 以 `-static` 靜態連結，`liblittle_vk.dll` 僅相依於 Windows 系統 DLL。

## 建置與安裝 (｀ω´)ゞ

### 1. 複製程式庫

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

C11 主機原始碼（`include/`、`src/`）、GLSL 著色器（`shaders/`）與 Rust crate（`rust/`、`Cargo.toml`）皆已就緒。

### 2. 安裝系統套件（Linux）

在 Arch Linux 上執行：

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

此時系統已具備 C 編譯器、CMake、Vulkan 標頭檔、載入器與 `glslang`。

### 3. 建置 C 主機函式庫與 383 個 SPIR-V 著色器

Linux：

```bash
cmake -S . -B build && cmake --build build -j
```

Windows（請確認 MinGW-w64 `bin` 目錄位於 `PATH` 中，並已安裝 Ninja）：

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

建置會在 Linux 產生 `build/liblittle_vk.so`（Windows 為 `build/liblittle_vk.dll`），並於 `build/shaders/` 產生 383 個 SPIR-V 檔案。

### 4. 執行 Rust 一致性測試套件

Linux（`build.rs` 會自動嵌入指向 `build/` 的 `-Wl,-rpath`）：

```bash
cargo test --test vk_parity
```

Windows PowerShell（將 `build` 加入 `PATH` 以載入 `liblittle_vk.dll`）：

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo test --test vk_parity
```

Cargo 會執行全部 14 項一致性測試（`vk_parity`），涵蓋緩衝區、`f32`/`q8`/`t2` GEMM、反向 GEMM、`DeviceAdamW`、`DeviceSlimOptim`、`t2` STE QAT、迴圈檢查點、`t2` 重排與 OCR 訓練核心（`l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。

## Rust API

| 模組 | 功能說明 |
|---|---|
| `little_vk::ffi` | 對應 `include/vkhost.h` 的原生 C ABI 繫結（`vkh_init`、`vkh_alloc`、`vkh_pipe`、`vkh_cmd`、`vkh_dispatch`）。 |
| `little_vk::host` | 具備即時與峰值視訊記憶體追蹤的安全 RAII 封裝（`VkCtx`、`VkBuf`、`VkPipe`、`VkCmd`、`DeviceInfo`）。 |
| `little_vk::shaders` | `shaders/variants.txt` 登錄表載入器 `ShaderLib` 與按需 SPIR-V 管線建立。 |
| `little_vk::ops` | Push-constant 結構與派送封裝（`record_gemm_f32`、`record_gemm_q8`、`record_gemm_t2`、`record_t2_qat_quant`、`record_gemm_bw_dx`、`record_gemm_bw_dw`、`record_swiglu`、`record_swiglu_bw`、`record_axpy`，以及 `l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。 |
| `little_vk::optim` | 具備全域 L2 範數裁剪的 `DeviceAdamW`（FP32 雙動量）與 `DeviceSlimOptim`（基於 `lion_slim.comp` 的 8-bit 單動量 Lion）。 |
| `little_vk::trainstep` | 逐迴圈啟動檢查點 `run_looped_mlp` 與 `LoopRunResult`（反向傳播時於 `O(1)` 暫存緩衝區重算迴圈內部啟動值）。 |
| `little_vk::pack` | 主機端 `f16` 轉換、`q8`（區塊 32）與三值 `t2`（區塊 128）量化、`vk <-> gemm` `t2` 重排器（`repack_t2_vk_to_gemm`、`repack_t2_gemm_to_vk`）與 CPU 參考 GEMM。 |
| `little_vk::log` | 輸出 `[little-vk]` 結構化 JSON-lines 日誌，記錄裝置資訊、視訊記憶體配置、著色器載入與基準結果。 |

### 完整呼叫範例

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

## 基準測試

`vk_bench`（`rust/bin/vk_bench.rs`）探測 Vulkan 裝置並測試 `bw_copy`（64 MB）以及 `f32`、`q8`、`t2` GEMM（`512 × 1024 × 1024`），輸出 `[little-vk]` 結構化 JSON 行。

Linux：

```bash
cargo run --release --bin vk_bench
```

Windows PowerShell：

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo run --release --bin vk_bench
```

於 Windows 下的 AMD Radeon RX 6600（8 GB，28 CU）實測數據：

| 核心 | 形狀 / 大小 | GPU 耗時 | 吞吐量 |
|---|---|---:|---:|
| `bw_copy` | 64 MB（`reps=4`） | 1,130.40 us | 474.94 GB/s |
| `gemm_f32_b64x64_t8` | `512 × 1024 × 1024` | 256.08 us | 4,192.99 GFLOP/s |
| `gemm_q8_b64x64_t8` | `512 × 1024 × 1024` | 196.44 us | 5,466.00 GFLOP/s |
| `gemm_t2_b64x64_t8` | `512 × 1024 × 1024` | 102.20 us | 10,506.28 GFLOP/s |

## 設定項目

| 設定項目 | 位置 | 預設值 |
|---|---|---|
| `VK_HEADERS` | CMake 快取（Windows 備援） | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `device_index` | `VkCtx::new(device_index, ...)` | `-1`（自動選取獨立 GPU） |
| `enable_timestamps` | `VkCtx::new(..., timestamps)` | `true`（啟用 GPU 微秒計時） |
| `checkpoint` | `run_looped_mlp(..., checkpoint)` | `true`（僅保存迴圈邊界狀態） |

## 限制說明 (´ ˘ `)

- **子群組大小：** `attn_decode`、`argmax`、`rmsnorm_q`、`quant_rows`、`quant_rows_t2` 與 `gemv_q` 要求子群組大小至少為 `32`。
- **Windows DLL 搜尋路徑：** `build.rs` 僅於 Linux 設定 `-Wl,-rpath`；在 Windows 執行 `cargo test` 或 `cargo run` 時請將 `build/` 加入 `PATH`。
- **量化區塊：** `q8` 將 `K` 補齊為 `32` 的倍數；三值 `t2` 將 `K` 補齊為 `128` 的倍數。
- **最佳化器限制：** `DeviceAdamW` 與 `DeviceSlimOptim` 於主機端加總 `sumsq` 部分和計算全域 L2 範數裁剪，遇到非有限範數時會拒絕更新且不變更參數。

## 開發

執行全部 14 項原生 Rust 一致性測試：

```bash
cargo test --test vk_parity
```

執行 Release 模式微基準測試：

```bash
cargo run --release --bin vk_bench
```

## 相關程式庫

屬於 [little-stack](https://github.com/stellarie/little-stack)：

- [little-infer](https://github.com/stellarie/little-infer) — 小型語言模型訓練與服務工具組（以 `vulkan/` 嵌入 `little-vk`）。
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU 核心（`f32`、`q8`、`t2`、分組 MoE）。
- [little-ocr](https://github.com/stellarie/little-ocr) — 共用 `little-gemm` 核心的泛 CJK 三值 OCR。
- [mimi-chess](https://github.com/stellarie/mimi-chess) — 以 Vulkan 後端訓練的 Looped Transformer 西洋棋引擎。

## 授權條款

本程式庫目前尚未包含 `LICENSE` 檔案。© stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
