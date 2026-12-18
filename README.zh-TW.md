<div align="center">

# ♡ little-vk ♡

**專為小型語言模型設計的 Vulkan 1.3 運算核心與裝置常駐訓練步~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-vk` (≧∀≦)

</div>

> 實驗性工具組。需要支援子群組大小控制（subgroup size control）與 `VK_KHR_push_descriptor` 的 Vulkan 1.3 驅動程式。

## 這是什麼？

`little-vk` 在 Vulkan 1.3 GPU 上執行小型語言模型推論與完整的解碼器訓練步。

它由兩個精簡部分組成：

- **C11 主機與著色器（`src/vkhost.c`、`shaders/`）。** 於執行階段動態載入 Linux 的 `libvulkan.so.1` 或 Windows 的 `vulkan-1.dll`。依據 `shaders/variants.txt` 將 27 個 GLSL 運算著色器編譯為 354 個 SPIR-V 二進位檔案。
- **Python API（`python/little_vk/`）。** 透過 `ctypes` 呼叫共享函式庫。提供稠密層與 MoE 推論（`f32`、`f16`、`q8`、`t2`），以及基於 `TrainStep` 與 `DeviceAdamW` 的裝置常駐訓練。

參數、梯度、啟動值與 AdamW 動量皆常駐於 GPU 視訊記憶體，Python 端只需傳送精簡的 token 批次 ♡

<p align="center"><img src="docs/architecture.zh-TW.png" alt="little-vk 架構圖：呈現主程式呼叫端經由 Python API、C11 ctypes 主機函式庫與 Vulkan 1.3 運算執行階段，連接至由 27 個 GLSL 運算檔案編譯產生的 354 個 SPIR-V 著色器。" width="860"></p>

## 系統需求

- C11 編譯器與 CMake `3.20` 以上版本。
- Vulkan 標頭檔（透過 `find_package(Vulkan)` 尋找）。在未安裝 Vulkan SDK 的 Windows 環境下，CMake 會改用 `VK_HEADERS`（預設為 `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`）。
- 位於 `PATH` 中的 `glslangValidator` 或 `glslang`。
- 支援 `VK_KHR_push_descriptor`、子群組大小控制、`shaderFloat16`、`storageBuffer16BitAccess`、`shaderInt8`、`storageBuffer8BitAccess` 與 `shaderIntegerDotProduct` 的 Vulkan `1.3` 驅動程式（Linux 可使用 Mesa RADV）。
- Python `>=3.12,<3.13` 與 `uv`（自動安裝 `numpy`、`psutil`、`pytest` 與 `gguf`）。
- **Windows：** MinGW-w64 GCC 與 Ninja。CMake 以 `-static` 靜態連結，`liblittle_vk.dll` 僅相依於 Windows 系統 DLL。
- **選用（僅供參考基準測試）：** `llama.cpp` 版本 `b11756`（供 `bench/llama.py` 與 `bench/make_gguf.py` 使用）。執行測試無須此套件。

## 建置與安裝 (｀ω´)ゞ

### 1. 複製程式庫

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

C 主機原始碼（`src/`）、著色器（`shaders/`）與 Python 套件（`python/little_vk/`）皆已就緒。

### 2. 安裝系統套件（Linux）

在 Arch Linux 上執行：

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

此時系統已具備 C 編譯器、CMake、Vulkan 標頭檔、載入器與 `glslang`。

### 3. 建置共享函式庫與著色器

Linux：

```bash
cmake -S . -B build && cmake --build build -j
```

Windows（請確認 MinGW-w64 `bin` 目錄位於 `PATH` 中，並已安裝 Ninja）：

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

建置會在 Linux 產生 `build/liblittle_vk.so`（Windows 為 `build/liblittle_vk.dll`），並於 `build/shaders/` 產生 354 個 SPIR-V 檔案。

### 4. 同步 Python 環境並執行測試

```bash
uv run pytest -q tests
```

在 Windows 上，可於未將 MinGW `bin` 加入 `PATH` 的終端機執行 `uv run`，確認 DLL 不需要 MinGW 執行階段。

## 訓練步

`little_vk.trainstep.TrainStep` 將稠密解碼器的完整前向與反向傳播錄製至單一命令緩衝區。該解碼器採用共用詞嵌入與輸出頭權重、RMSNorm、RoPE、單一 KV 頭與 SwiGLU。亦支援迴圈層（`n_loops`、`n_prelude`、`n_coda`、`loop_inject`、`loop_norm`、`loop_bptt`）、`valid_vocab`、遮罩目標（忽略 `tgt < 0`）與僅前向的 `eval_loss()`。

- **選用 FP16 混合精度（`fp16=True`）。** 當裝置回報 `has_fp16`（`shaderFloat16`）時啟用。GEMM 採用打包 FP16（`PK_F16`，`BK=32` 並附 `K4` 邊界檢查）。logits、`dlogits` 與 MLP 啟動值及梯度（`gu`、`act`、`dact`、`dgu`）以 FP16 儲存。`softmax_ce_f16` 採用 **O(1) 損失縮放**（`scale=1.0`）避免反向傳播時發生 FP16 次正規數下溢，並於步末透過一次 `scale` 派送將所有參數梯度乘以 `1/m`。
- **注意力路徑（`attn`）。** `attn="auto"` 預設選擇 `"fused"`，即 LDS 分塊因果 FlashAttention（`attn_train.comp`，FP32 運算），僅保留每列 log-sum-exp（`lse`）。傳入 `attn="gemm"` 可改用分塊 GEMM 注意力，會為每個保存槽保留 `T × T` 機率矩陣。
- **提交次數與主機流量。** 單步執行三次提交：`loss()`、全域 L2 範數（`sumsq`）與 `adamw`。每步上傳輸入、目標、依 token 排序的列索引與 `vocab_size + 1` 個位移量（每 token `12` 位元組，外加 `4 × (vocab_size + 1)` 位元組）；回讀 `row_loss`（每 token `4` 位元組）與 `sumsq` 部分和，於主機端以 float64 加總。
- **梯度累積與檢查點。** `DeviceAdamW(..., accumulate=True)` 會為每個參數額外配置一個 float32 累積緩衝區（run F 為 `30.8 MB`）。每個微批後呼叫 `accumulate_grads(weight)`（每次多 1 次提交）；`step()` 會在更新提交中一併清空累積器。`state_dict()` 與 `load_state_dict()` 會在寫入前完整檢核鍵名、參數名、形狀與 `t`。

<p align="center"><img src="docs/train-step.zh-TW.png" alt="裝置常駐 TrainStep 與 DeviceAdamW 訓練循環圖：呈現三次 Vulkan 提交下的批次上傳、前向傳播、含選用 FP16 O(1) 縮放的交叉熵損失、反向傳播、步末 1/m 梯度縮放、選用梯度累積、全域 L2 範數與裁剪後的 AdamW 更新。" width="860"></p>

## Python API

| 模組 | 功能說明 |
|---|---|
| `little_vk` (`host.py`) | 透過 `ctypes` 封裝的 `Ctx`、`Buf`、`Pipe`、`Cmd`、`VkError`、`MANIFEST`、`build_dir()` 與 `push()`。 |
| `little_vk.kernels` | 支援 `f32`、`f16`、`q8` 與 `t2` 的 `Weights` 與 `Dense` 前向封裝，支援選用殘差相加。 |
| `little_vk.pack` | `q8`（區塊大小 32）與三值 `t2`（區塊大小 128）的主機端量化、打包與 NumPy 參考實作。 |
| `little_vk.moe` | `MoeLayer` 分組（分段）MoE FFN，支援選用共用專家（`gemm` 與 `gemv` 分塊）。 |
| `little_vk.decode` | `DecodeNet` batch-1 解碼基準驅動（無 RoPE、靜態 KV 快取、隨機權重）。 |
| `little_vk.backward` | `DeviceWeight` 與 `TrainGemm` 逐線性層 float32 前向與反向 GEMM（`dX`、`dW`）。 |
| `little_vk.trainops` | 非 GEMM 訓練算子的 `record()` 與 `sumsq_groups()`（`rmsnorm`、`rope`、`attn_fwd`、`swiglu`、`softmax_ce`、`adamw`）。 |
| `little_vk.trainstep` | `Dims` 與 `TrainStep` 裝置常駐訓練與評估介面（`loss()`、`eval_loss()`、`set_params()`、`get_params()`）。 |
| `little_vk.adamw` | `DeviceAdamW` 全域範數裁剪、AdamW 更新、梯度累積與 `state_dict()` 匯出。 |
| `little_vk.measure` | 基於 GPU 時間戳記的 `time_amortized` 與單次呼叫計時輔助函式。 |
| `little_vk.benchlib` | `GpuSampler`（Windows 使用 `typeperf`，Linux 使用 DRM `fdinfo`）與主機負載快照。 |

### 完整呼叫範例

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

## 基準測試

`bench/train_step_dev.py` 以隨機參數與隨機 token 測量 `TrainStep` 與 `DeviceAdamW` 耗時。預設為 run F 規格（詞彙表 `8192`、隱藏層 `256`、`6` 層、`8` 頭、FFN `1024`、上下文 `512`），批次 `8 × 512`。腳本不需要資料集或 `psutil`，輸出單行 JSON；目前預設測試 float32 `Dims`。

```bash
uv run python bench/train_step_dev.py
uv run python bench/train_step_dev.py --attn gemm --steps 5
uv run python bench/train_step_dev.py --batch 16 --seq 512
uv run python bench/train_step_dev.py --seq 1024 --ctx 1024
```

> 下表為 **2026-11-18 基線數據**，於 Windows 下的 AMD Radeon RX 6600（8 GB）以 float32 測得，**早於** 2026 年 12 月的 LDS 分塊 FlashAttention 與 FP16 更新。當時 `auto` 預設選擇 `gemm`；目前程式碼預設選擇 `fused`。

除 `8 × 256` fused（5 步）外，其餘皆為 2 步暖機後 10 步的中位數：

| 批次 × 序列 | `attn` | `loss()` 掛鐘 | `loss()` GPU | 完整步 | tokens/s | 派送數 | `device_bytes` | 主機上傳 | 主機回讀 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 512 | gemm | 82.6 ms | 81.6 ms | 85.9 ms | 47,700 | 2,493 | 1.29 GB | 81,924 B | 22,836 B |
| 8 × 512 | fused (pre-LDS) | 1,259 ms | 1,258 ms | 1,260 ms | 3,250 | 183 | 0.79 GB | 81,924 B | 22,836 B |
| 8 × 256 | gemm | 32.9 ms | 32.0 ms | 34.8 ms | 58,900 | 1,341 | 0.59 GB | 57,348 B | 14,644 B |
| 8 × 256 | fused (pre-LDS) | 399 ms | 399 ms | 404 ms | 5,070 | 183 | 0.46 GB | 57,348 B | 14,644 B |
| 16 × 512 | gemm | 161 ms | 160 ms | 163 ms | 50,200 | 4,797 | 2.46 GB | 131,076 B | 39,220 B |
| 8 × 1024 (ctx 1024) | gemm | 190 ms | 188 ms | 192 ms | 42,700 | 4,797 | 3.40 GB | 131,076 B | 39,220 B |

`8 × 512` 的兩次重測結果為 `86.2 ms` 與 `84.7 ms`。2026-11-17 同機比較中（`8 × 512`），早期逐線性層路徑（`TrainGemm`）僅 GEMM 掛鐘耗時約 `640 ms`，`little-gemm` 於 8 個 CPU 執行緒完成全部 GEMM 約需 `226 ms`。

## 設定項目

| 設定項目 | 位置 | 預設值 |
|---|---|---|
| `LITTLE_VK_BUILD` | 環境變數（`host.py`） | `build` |
| `VK_HEADERS` | CMake 快取（Windows 備援） | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `Dims.fp16` | `TrainStep` `Dims` | `False`（需 `has_fp16`） |
| `attn` | `TrainStep(..., attn=...)` | `"auto"`（選擇 `"fused"`） |
| `accumulate` | `DeviceAdamW(..., accumulate=...)` | `False` |
| `LLAMA_BENCH_CPU` | 環境變數（`bench/llama.py`） | `third_party/llama.cpp/build-cpu/bin/llama-bench`（Win：`third_party/llama-cpu/llama-bench.exe`） |
| `LLAMA_BENCH_VULKAN` | 環境變數（`bench/llama.py`） | `third_party/llama.cpp/build-vulkan/bin/llama-bench`（Win：`third_party/llama-vulkan/llama-bench.exe`） |
| `LLAMA_QUANTIZE` | 環境變數（`bench/make_gguf.py`） | `third_party/llama.cpp/build-cpu/bin/llama-quantize`（Win：`third_party/llama-cpu/llama-quantize.exe`） |
| `HIP_VISIBLE_DEVICES` | 環境變數（`bench/train_step.py`） | 未設定時為 `-1` |

## 限制說明 (´ ˘ `)

- **精度範圍：** 參數、梯度、`DeviceAdamW` 動量與 `attn_train.comp` 皆維持 float32。當裝置缺少 `shaderFloat16` 時，`Dims.fp16=True` 會自動改用 float32。
- **解碼器形狀：** `TrainStep` 僅支援單一 KV 頭稠密解碼器（不支援 MoE 或三值權重）。`hidden`、`ffn` 與 `qkv` 寬度（`hidden + 2 × head_dim`）須為 `16` 的倍數；`vocab_size` 須為 `4` 的倍數；`head_dim` 須為 `2..128` 內的偶數；`seq` 須介於 `1..ctx`。
- **工作群組上限：** `TrainStep` 在配置緩衝區前會依每維 `65,535` 個工作群組檢查網格：`batch × seq <= 65,535`、`vocab_size <= 65,532`、`batch × seq × hidden <= 16,776,960`、`hidden <= 2,097,120`、`ffn <= 2,097,120`。
- **緩衝區上限：** 若單一緩衝區超過 `ctx.info["max_alloc"]`，`TrainStep` 會在配置前拋出 `ValueError`。`DeviceAdamW` 拒絕元素數超過 `16,776,960` 的單一參數。
- **GEMM 注意力：** 使用 `attn="gemm"` 時，須滿足 `head_dim` 為 `16` 的倍數、儲存位移對齊可整除 `16`，且分數緩衝區不超過 `max_alloc`，否則拋出 `ValueError`。
- **最佳化器狀態：** 當尚有未更新的累積梯度時，`DeviceAdamW.state_dict()` 會拋出 `ValueError`。`load_state_dict()` 不檢核數值有限性。若梯度範數非有限值，`step()` 會拋出 `FloatingPointError` 且不變更參數。
- **解碼與子群組：** `attn_decode` 僅接受 `1..512` 的 KV 長度。`attn_decode`、`argmax`、`rmsnorm_q`、`quant_rows`、`quant_rows_t2` 與 `gemv_q` 要求子群組大小至少為 `32`。
- **基準範圍：** `DecodeNet` 僅作基準測試用途（無 RoPE、靜態 KV 快取、隨機權重）。GPU 負載取樣在 Windows 使用 `typeperf`，Linux 使用 DRM `fdinfo`（`amdgpu`）；`bench/train_step_dev.py` 不回報 GPU 負載。

## 開發

執行測試套件（共收集 625 項測試）：

```bash
uv run pytest -q tests
```

修改變體表後重新產生 `shaders/variants.txt`，再重新建置：

```bash
uv run python shaders/gen_variants.py
```

其他基準腳本（可執行 `uv run python bench/<script>.py --help` 檢視選項）：

```bash
uv run python bench/roofline.py --quick
uv run python bench/decode.py --quick
uv run python bench/train_gemm.py --quick
```

在 Linux 上建置選用的 `llama.cpp` 參考基準（`b11756`）：

```bash
git clone --branch b11756 --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu -DGGML_VULKAN=OFF
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-vulkan -DGGML_VULKAN=ON
cmake --build third_party/llama.cpp/build-cpu --target llama-bench llama-quantize -j
cmake --build third_party/llama.cpp/build-vulkan --target llama-bench -j
```

## 相關程式庫

屬於 [little-stack](https://github.com/stellarie/little-stack)：

- [little-infer](https://github.com/stellarie/little-infer) — 小型語言模型訓練與服務工具組（以 `vulkan/` 嵌入 `little-vk`）。
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU 核心（`f32`、`q8`、`t2`、分組 MoE）。
- [little-ocr](https://github.com/stellarie/little-ocr) — 共用 `little-gemm` 核心的泛 CJK 三值 OCR。
- [mimi-chess](https://github.com/stellarie/mimi-chess) — 以 Vulkan 後端訓練的 Looped Transformer 西洋棋引擎。

## 授權條款

本程式庫目前尚未包含 `LICENSE` 檔案。© stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
