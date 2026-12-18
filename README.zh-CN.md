<div align="center">

# ♡ little-vk ♡

**面向小型语言模型的 Vulkan 1.3 计算内核与设备常驻训练步~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-vk` (≧∀≦)

</div>

> 实验性工具包。需要支持子组大小控制（subgroup size control）和 `VK_KHR_push_descriptor` 的 Vulkan 1.3 驱动。

## 这是什么？

`little-vk` 在 Vulkan 1.3 GPU 上运行小型语言模型推理与完整的解码器训练步。

它由两个精简部分组成：

- **C11 宿主与着色器（`src/vkhost.c`、`shaders/`）。** 运行时动态加载 Linux 的 `libvulkan.so.1` 或 Windows 的 `vulkan-1.dll`。按 `shaders/variants.txt` 将 27 个 GLSL 计算着色器编译为 354 个 SPIR-V 二进制文件。
- **Python API（`python/little_vk/`）。** 通过 `ctypes` 调用共享库。提供稠密层与 MoE 推理（`f32`、`f16`、`q8`、`t2`），以及基于 `TrainStep` 和 `DeviceAdamW` 的设备常驻训练。

参数、梯度、激活值与 AdamW 动量全部驻留在 GPU 显存中，Python 端只需发送紧凑的 token 批次 ♡

<p align="center"><img src="docs/architecture.zh-CN.png" alt="little-vk 架构图：展示宿主调用方经由 Python API、C11 ctypes 宿主库与 Vulkan 1.3 计算运行时，连接到由 27 个 GLSL 计算文件编译生成的 354 个 SPIR-V 着色器。" width="860"></p>

## 环境要求

- C11 编译器与 CMake `3.20` 及以上版本。
- Vulkan 头文件（通过 `find_package(Vulkan)` 查找）。在未安装 Vulkan SDK 的 Windows 环境下，CMake 回退到 `VK_HEADERS`（默认 `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`）。
- `PATH` 中的 `glslangValidator` 或 `glslang`。
- 支持 `VK_KHR_push_descriptor`、子组大小控制、`shaderFloat16`、`storageBuffer16BitAccess`、`shaderInt8`、`storageBuffer8BitAccess` 与 `shaderIntegerDotProduct` 的 Vulkan `1.3` 驱动（Linux 下可使用 Mesa RADV）。
- Python `>=3.12,<3.13` 与 `uv`（自动安装 `numpy`、`psutil`、`pytest` 与 `gguf`）。
- **Windows：** MinGW-w64 GCC 与 Ninja。CMake 使用 `-static` 静态链接，`liblittle_vk.dll` 仅依赖 Windows 系统 DLL。
- **可选（仅用于参考基准测试）：** `llama.cpp` 版本 `b11756`（供 `bench/llama.py` 和 `bench/make_gguf.py` 使用）。运行测试无需此依赖。

## 构建与安装 (｀ω´)ゞ

### 1. 克隆仓库

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

C 宿主源码（`src/`）、着色器（`shaders/`）与 Python 包（`python/little_vk/`）均已就绪。

### 2. 安装系统包（Linux）

在 Arch Linux 上执行：

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

此时系统已安装 C 编译器、CMake、Vulkan 头文件、加载器与 `glslang`。

### 3. 构建共享库与着色器

Linux：

```bash
cmake -S . -B build && cmake --build build -j
```

Windows（确保 MinGW-w64 `bin` 目录在 `PATH` 中，并已安装 Ninja）：

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

构建将在 Linux 下生成 `build/liblittle_vk.so`（Windows 下为 `build/liblittle_vk.dll`），并在 `build/shaders/` 中生成 354 个 SPIR-V 文件。

### 4. 同步 Python 环境并运行测试

```bash
uv run pytest -q tests
```

在 Windows 上，可在未将 MinGW `bin` 加入 `PATH` 的终端中运行 `uv run`，验证 DLL 不依赖 MinGW 运行时。

## 训练步

`little_vk.trainstep.TrainStep` 将稠密解码器的完整前向与反向传播录制到单个命令缓冲区中。该解码器采用共享词嵌入与输出头权重、RMSNorm、RoPE、单 KV 头与 SwiGLU。同时支持循环层（`n_loops`、`n_prelude`、`n_coda`、`loop_inject`、`loop_norm`、`loop_bptt`）、`valid_vocab`、掩码目标（忽略 `tgt < 0`）以及仅前向的 `eval_loss()`。

- **可选 FP16 混合精度（`fp16=True`）。** 当设备报告 `has_fp16`（`shaderFloat16`）时生效。GEMM 采用打包 FP16（`PK_F16`，`BK=32` 并带 `K4` 边界检查）。logits、`dlogits` 以及 MLP 激活值与梯度（`gu`、`act`、`dact`、`dgu`）使用 FP16 存储。`softmax_ce_f16` 采用 **O(1) 损失缩放**（`scale=1.0`）防止反向传播中的 FP16 次正规数下溢，并在步末通过一次 `scale` 调度将所有参数梯度乘以 `1/m`。
- **注意力路径（`attn`）。** `attn="auto"` 默认选择 `"fused"`，即基于 LDS 分块的因果 FlashAttention（`attn_train.comp`，FP32 运算），仅保存每行 log-sum-exp（`lse`）。传入 `attn="gemm"` 可改用分块 GEMM 注意力，该路径会为每个保存槽保留 `T × T` 概率矩阵。
- **提交次数与主机流量。** 单步共执行三次提交：`loss()`、全局 L2 范数（`sumsq`）与 `adamw`。每步上传输入、目标、按 token 排序的行索引及 `vocab_size + 1` 个偏移量（每 token `12` 字节，外加 `4 × (vocab_size + 1)` 字节）；回读 `row_loss`（每 token `4` 字节）与 `sumsq` 部分和，并在主机端以 float64 求和。
- **梯度累积与检查点。** `DeviceAdamW(..., accumulate=True)` 为每个参数额外分配一个 float32 累积缓冲区（run F 为 `30.8 MB`）。每个微批后调用 `accumulate_grads(weight)`（每次多 1 次提交）；`step()` 会在更新提交内顺带清空累积器。`state_dict()` 与 `load_state_dict()` 在写入前会完整校验键名、参数名、形状与 `t`。

<p align="center"><img src="docs/train-step.zh-CN.png" alt="设备常驻 TrainStep 与 DeviceAdamW 训练循环图：展示三次 Vulkan 提交下的批次上传、前向传播、带可选 FP16 O(1) 缩放的交叉熵损失、反向传播、步末 1/m 梯度缩放、可选梯度累积、全局 L2 范数与裁剪后的 AdamW 更新。" width="860"></p>

## Python API

| 模块 | 功能说明 |
|---|---|
| `little_vk` (`host.py`) | 基于 `ctypes` 的 `Ctx`、`Buf`、`Pipe`、`Cmd`、`VkError`、`MANIFEST`、`build_dir()` 与 `push()`。 |
| `little_vk.kernels` | 面向 `f32`、`f16`、`q8` 与 `t2` 的 `Weights` 和 `Dense` 前向封装，支持可选残差相加。 |
| `little_vk.pack` | `q8`（块大小 32）与三值 `t2`（块大小 128）的主机端量化、打包与 NumPy 参考实现。 |
| `little_vk.moe` | `MoeLayer` 分组（分段）MoE FFN，支持可选共享专家（`gemm` 与 `gemv` 分块）。 |
| `little_vk.decode` | `DecodeNet` batch-1 解码基准驱动（无 RoPE、静态 KV 缓存、随机权重）。 |
| `little_vk.backward` | `DeviceWeight` 与 `TrainGemm` 逐线性层 float32 前向及反向 GEMM（`dX`、`dW`）。 |
| `little_vk.trainops` | 非 GEMM 训练算子的 `record()` 与 `sumsq_groups()`（`rmsnorm`、`rope`、`attn_fwd`、`swiglu`、`softmax_ce`、`adamw`）。 |
| `little_vk.trainstep` | `Dims` 与 `TrainStep` 设备常驻训练和评估接口（`loss()`、`eval_loss()`、`set_params()`、`get_params()`）。 |
| `little_vk.adamw` | `DeviceAdamW` 全局范数裁剪、AdamW 更新、梯度累积与 `state_dict()` 导出。 |
| `little_vk.measure` | 基于 GPU 时间戳的 `time_amortized` 与单次调用计时辅助函数。 |
| `little_vk.benchlib` | `GpuSampler`（Windows 使用 `typeperf`，Linux 使用 DRM `fdinfo`）与机器负载快照。 |

### 完整调用示例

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

## 基准测试

`bench/train_step_dev.py` 使用随机参数与随机 token 测量 `TrainStep` 和 `DeviceAdamW` 耗时。默认配置为 run F 规格（词表 `8192`、隐藏层 `256`、`6` 层、`8` 头、FFN `1024`、上下文 `512`），批次 `8 × 512`。脚本不依赖数据集或 `psutil`，输出单行 JSON；当前默认测试 float32 `Dims`。

```bash
uv run python bench/train_step_dev.py
uv run python bench/train_step_dev.py --attn gemm --steps 5
uv run python bench/train_step_dev.py --batch 16 --seq 512
uv run python bench/train_step_dev.py --seq 1024 --ctx 1024
```

> 下表为 **2026-11-18 基线数据**，在 Windows 下的 AMD Radeon RX 6600（8 GB）上以 float32 测得，**早于** 2026 年 12 月的 LDS 分块 FlashAttention 与 FP16 更新。当时 `auto` 默认选择 `gemm`；当前代码默认选择 `fused`。

除 `8 × 256` fused（5 步）外，其余均为 2 步预热后 10 步的中位数：

| 批次 × 序列 | `attn` | `loss()` 挂钟 | `loss()` GPU | 完整步 | tokens/s | 调度数 | `device_bytes` | 主机上传 | 主机回读 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 512 | gemm | 82.6 ms | 81.6 ms | 85.9 ms | 47,700 | 2,493 | 1.29 GB | 81,924 B | 22,836 B |
| 8 × 512 | fused (pre-LDS) | 1,259 ms | 1,258 ms | 1,260 ms | 3,250 | 183 | 0.79 GB | 81,924 B | 22,836 B |
| 8 × 256 | gemm | 32.9 ms | 32.0 ms | 34.8 ms | 58,900 | 1,341 | 0.59 GB | 57,348 B | 14,644 B |
| 8 × 256 | fused (pre-LDS) | 399 ms | 399 ms | 404 ms | 5,070 | 183 | 0.46 GB | 57,348 B | 14,644 B |
| 16 × 512 | gemm | 161 ms | 160 ms | 163 ms | 50,200 | 4,797 | 2.46 GB | 131,076 B | 39,220 B |
| 8 × 1024 (ctx 1024) | gemm | 190 ms | 188 ms | 192 ms | 42,700 | 4,797 | 3.40 GB | 131,076 B | 39,220 B |

`8 × 512` 的两次复测结果为 `86.2 ms` 与 `84.7 ms`。2026-11-17 同机对比中（`8 × 512`），早期的逐线性层路径（`TrainGemm`）仅 GEMM 挂钟耗时约 `640 ms`，`little-gemm` 在 8 个 CPU 线程上完成全部 GEMM 约需 `226 ms`。

## 配置项

| 配置项 | 位置 | 默认值 |
|---|---|---|
| `LITTLE_VK_BUILD` | 环境变量（`host.py`） | `build` |
| `VK_HEADERS` | CMake 缓存（Windows 回退） | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `Dims.fp16` | `TrainStep` `Dims` | `False`（需 `has_fp16`） |
| `attn` | `TrainStep(..., attn=...)` | `"auto"`（选择 `"fused"`） |
| `accumulate` | `DeviceAdamW(..., accumulate=...)` | `False` |
| `LLAMA_BENCH_CPU` | 环境变量（`bench/llama.py`） | `third_party/llama.cpp/build-cpu/bin/llama-bench`（Win：`third_party/llama-cpu/llama-bench.exe`） |
| `LLAMA_BENCH_VULKAN` | 环境变量（`bench/llama.py`） | `third_party/llama.cpp/build-vulkan/bin/llama-bench`（Win：`third_party/llama-vulkan/llama-bench.exe`） |
| `LLAMA_QUANTIZE` | 环境变量（`bench/make_gguf.py`） | `third_party/llama.cpp/build-cpu/bin/llama-quantize`（Win：`third_party/llama-cpu/llama-quantize.exe`） |
| `HIP_VISIBLE_DEVICES` | 环境变量（`bench/train_step.py`） | 未设置时为 `-1` |

## 限制说明 (´ ˘ `)

- **精度范围：** 参数、梯度、`DeviceAdamW` 动量与 `attn_train.comp` 均保持 float32。当设备缺少 `shaderFloat16` 时，`Dims.fp16=True` 自动回退为 float32。
- **解码器形状：** `TrainStep` 仅支持单 KV 头稠密解码器（不支持 MoE 或三值权重）。`hidden`、`ffn` 与 `qkv` 宽度（`hidden + 2 × head_dim`）须为 `16` 的倍数；`vocab_size` 须为 `4` 的倍数；`head_dim` 须为 `2..128` 内的偶数；`seq` 须在 `1..ctx` 内。
- **工作组上限：** `TrainStep` 在分配缓冲区前按每维 `65,535` 个工作组校验网格：`batch × seq <= 65,535`、`vocab_size <= 65,532`、`batch × seq × hidden <= 16,776,960`、`hidden <= 2,097,120`、`ffn <= 2,097,120`。
- **缓冲区上限：** 若单个缓冲区超过 `ctx.info["max_alloc"]`，`TrainStep` 会在分配前抛出 `ValueError`。`DeviceAdamW` 拒绝元素数超过 `16,776,960` 的单个参数。
- **GEMM 注意力：** 使用 `attn="gemm"` 时，要求 `head_dim` 为 `16` 的倍数、存储偏移对齐能整除 `16`，且分数缓冲区不超过 `max_alloc`，否则抛出 `ValueError`。
- **优化器状态：** 存在待更新的累积梯度时，`DeviceAdamW.state_dict()` 抛出 `ValueError`。`load_state_dict()` 不校验数值有限性。若梯度范数为非有限值，`step()` 抛出 `FloatingPointError` 且不修改参数。
- **解码与子组：** `attn_decode` 仅接受 `1..512` 的 KV 长度。`attn_decode`、`argmax`、`rmsnorm_q`、`quant_rows`、`quant_rows_t2` 与 `gemv_q` 要求子组大小至少为 `32`。
- **基准范围：** `DecodeNet` 仅用于基准测试（无 RoPE、静态 KV 缓存、随机权重）。GPU 负载采样在 Windows 使用 `typeperf`，Linux 使用 DRM `fdinfo`（`amdgpu`）；`bench/train_step_dev.py` 不报告 GPU 负载。

## 开发

运行测试集（共收集 625 项测试）：

```bash
uv run pytest -q tests
```

修改变体表后重新生成 `shaders/variants.txt`，然后重新构建：

```bash
uv run python shaders/gen_variants.py
```

其他基准脚本（可通过 `uv run python bench/<script>.py --help` 查看选项）：

```bash
uv run python bench/roofline.py --quick
uv run python bench/decode.py --quick
uv run python bench/train_gemm.py --quick
```

在 Linux 上构建可选的 `llama.cpp` 参考基准（`b11756`）：

```bash
git clone --branch b11756 --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu -DGGML_VULKAN=OFF
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-vulkan -DGGML_VULKAN=ON
cmake --build third_party/llama.cpp/build-cpu --target llama-bench llama-quantize -j
cmake --build third_party/llama.cpp/build-vulkan --target llama-bench -j
```

## 相关仓库

隶属于 [little-stack](https://github.com/stellarie/little-stack)：

- [little-infer](https://github.com/stellarie/little-infer) — 小型语言模型训练与服务工具包（以 `vulkan/` 嵌入 `little-vk`）。
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU 内核（`f32`、`q8`、`t2`、分组 MoE）。
- [little-ocr](https://github.com/stellarie/little-ocr) — 复用 `little-gemm` 内核的泛 CJK 三值 OCR。
- [mimi-chess](https://github.com/stellarie/mimi-chess) — 基于 Vulkan 后端训练的 Looped Transformer 国际象棋引擎。

## 许可证

本仓库目前尚未包含 `LICENSE` 文件。© stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
