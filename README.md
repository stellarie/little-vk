# little-vk

Vulkan compute kernels for small language models. A C host, `src/vkhost.c`, loads the Vulkan loader at run time: `libvulkan.so.1` on Linux, `vulkan-1.dll` on Windows. Python reaches it through ctypes. Operating-system calls live in `src/platform_posix.c` and `src/platform_win32.c`; CMake builds one of them.

## Dependencies

On Linux, install these system packages. On Arch Linux:

```sh
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

- A C compiler and CMake 3.20 or newer.
- Vulkan headers. CMake finds them through `find_package(Vulkan)`.
- `glslangValidator` or `glslang` on `PATH`. CMake finds either with `find_program`.
- A Vulkan 1.3 driver with subgroup size control and `VK_KHR_push_descriptor`. Mesa RADV works.
- Python 3.12 and `uv`.

The benchmarks in `bench/llama.py` and `bench/make_gguf.py` also need llama.cpp. The tests do not.

```sh
git clone --branch b11756 --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu -DGGML_VULKAN=OFF
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-vulkan -DGGML_VULKAN=ON
cmake --build third_party/llama.cpp/build-cpu --target llama-bench llama-quantize -j
cmake --build third_party/llama.cpp/build-vulkan --target llama-bench -j
```

Set `LLAMA_BENCH_CPU`, `LLAMA_BENCH_VULKAN`, or `LLAMA_QUANTIZE` to use binaries from another path.

## Build

```sh
cmake -S . -B build
cmake --build build -j
uv run pytest -q tests
```

The build writes `build/liblittle_vk.so` and one SPIR-V file per line of `shaders/variants.txt` in `build/shaders/`. Set `LITTLE_VK_BUILD` to load a build from another directory.

`shaders/gen_variants.py` regenerates `shaders/variants.txt`. Run it after you edit the variant tables, then rebuild.

## Windows

Windows needs MinGW-w64 GCC, CMake, Ninja, `glslang`, and `uv`. The build links the runtime statically, so `liblittle_vk.dll` imports Windows system DLLs only. It loads `vulkan-1.dll` from the GPU driver at run time.

CMake looks for the Vulkan headers with `find_package(Vulkan)`. Without the Vulkan SDK, it uses the `VK_HEADERS` cache path. The default is `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`.

```sh
cmake -S . -B build -G Ninja
cmake --build build
uv run pytest tests -q
```

The build writes `build/liblittle_vk.dll`. Run `uv run` from a shell where the MinGW `bin` directory is not on `PATH` to check that the DLL needs no MinGW runtime.

The benchmarks expect the llama.cpp release archives for Windows x64, build b11756, in `third_party/llama-cpu` (CPU) and `third_party/llama-vulkan` (Vulkan). Set `LLAMA_BENCH_CPU`, `LLAMA_BENCH_VULKAN`, or `LLAMA_QUANTIZE` to use binaries from another path.

## Training step

`little_vk.trainstep.TrainStep` runs the whole forward and backward pass of a dense decoder in one recorded command buffer. The decoder has a tied embedding and output head, RMSNorm, RoPE, attention with one KV head, and a SwiGLU feed-forward block. `little_vk.adamw.DeviceAdamW` clips the gradient norm and applies AdamW on the device. Parameters, gradients, activations, and the AdamW moments stay in device buffers.

```python
from little_vk import Ctx
from little_vk.adamw import DeviceAdamW
from little_vk.trainstep import Dims, TrainStep

with Ctx() as ctx:
    step = TrainStep(ctx, Dims(8192, 256, 6, 8, 1024, 512, 10000.0, 1e-6), batch=8, seq=512)
    step.set_params(params)   # float32 arrays named as in the torch state_dict
    opt = DeviceAdamW(step, weight_decay=0.1)
    loss = step.loss(tokens)  # int array [batch, seq + 1]
    norm = opt.step(lr=1e-3, clip=1.0)
```

Per step the host sends the token ids and reads the losses. It sends the inputs, the targets, and a token-sorted index for the embedding gradient. That is 12 bytes per token, and 4 bytes for each of the vocabulary size plus 1 offsets. It reads one loss per token and the partial sums of the squared gradients, and computes the clip scale from them. A step takes three submits: one for `loss()`, one for the gradient norm, and one for the AdamW update.

`DeviceAdamW.state_dict()` returns the step count `t` and the moments `m` and `v` as float32 arrays, one per parameter. `load_state_dict()` checks the keys, the names, the shapes, and `t` first, then writes them. It raises `ValueError` and changes nothing for a bad state. A new optimizer on the same parameters, with the loaded state, takes bit-equal steps.

`DeviceAdamW(step, ..., accumulate=True)` adds one zero buffer per parameter, the size of the parameters (30.8 MB for run F). Call `step.loss(tokens)` for each pass, then `opt.accumulate_grads(weight)`. Weights that sum to 1 make the accumulator the mean gradient.

`opt.step(lr, clip)` clips and updates from the accumulator. It empties the accumulator in the same submit as the update. A pass costs two submits: `loss()` and `accumulate_grads`. The step keeps its two submits. `step()` raises `ValueError` when no pass added a gradient. With `accumulate=False` the optimizer has no extra buffer and makes no extra submit.

The attention runs through the GEMM kernels (`attn="gemm"`) or through three fused kernels (`attn="fused"`). `attn="auto"` takes the GEMM path when it can run and its buffers fit in 2 GiB. `tests/test_trainstep.py` and `tests/test_adamw.py` check the loss, the gradients, and the optimizer against a float64 reference. They also count the host bytes.

### Benchmark

`bench/train_step_dev.py` times the step with random parameters and random tokens. It needs no dataset and no torch. The defaults are the run F config (vocabulary 8192, hidden 256, 6 layers, 8 heads, FFN 1024, context 512) at batch 8 and sequence 512.

```sh
uv run python bench/train_step_dev.py                    # run F, attn auto
uv run python bench/train_step_dev.py --attn fused --steps 5
uv run python bench/train_step_dev.py --batch 16 --seq 512
uv run python bench/train_step_dev.py --seq 1024 --ctx 1024
```

The script times `--steps` steps (default 10) after `--warmup` steps (default 2), first `loss()` alone, then `loss()`, clip, and AdamW together. It prints one JSON line. Times are in milliseconds with the median, minimum, maximum, and spread of the steps.

| Field | Meaning |
|---|---|
| `attn` | The attention path in use. |
| `loss_wall_ms`, `gpu_ms` | Wall time and GPU time of `loss()`. The GPU time comes from device timestamps of its command buffer. |
| `step_wall_ms`, `step_s`, `tok_s` | Wall time of `loss()`, clip, and AdamW. `step_s` is the median in seconds, `tok_s` is tokens per step divided by `step_s`. |
| `loss_dispatches` | Dispatches in the command buffer of `loss()`. The norm and update command buffers add 38 each for run F. |
| `host_bytes_up`, `host_bytes_down` | Bytes of `Buf.write` and `Buf.read` during one full step, counted by the script. |
| `device_bytes` | The sizes of the device buffers that `TrainStep` and `DeviceAdamW` allocate: parameters, gradients, activations, attention buffers, token buffers, RoPE tables, AdamW moments, and partial sums. It leaves out command buffers, pipelines, the host-visible buffer for the partial sums (`host_buffer_bytes`), and driver overhead. |
| `attn_bytes` | The part of `device_bytes` that only the chosen attention path needs. |

`bench/train_step_dev.py` does not import `little_vk.benchlib`, so it runs without `psutil` and records no machine load.

Measured on 2026-11-18 on an AMD Radeon RX 6600 with 8 GB under Windows. Each number is the median of 10 steps after 2 warm-up steps, except 8 x 256 with fused attention (5 steps). Other work on the machine can change the numbers.

| Batch x sequence | `attn` | `loss()` wall | `loss()` GPU | `loss()` + clip + AdamW | tokens/s | `loss()` dispatches | `device_bytes` | host up | host down |
|---|---|---|---|---|---|---|---|---|---|
| 8 x 512 | gemm (auto) | 82.6 ms | 81.6 ms | 85.9 ms | 47,700 | 2,493 | 1.29 GB | 81,924 B | 22,836 B |
| 8 x 512 | fused | 1,259 ms | 1,258 ms | 1,260 ms | 3,250 | 183 | 0.79 GB | 81,924 B | 22,836 B |
| 8 x 256 | gemm (auto) | 32.9 ms | 32.0 ms | 34.8 ms | 58,900 | 1,341 | 0.59 GB | 57,348 B | 14,644 B |
| 8 x 256 | fused | 399 ms | 399 ms | 404 ms | 5,070 | 183 | 0.46 GB | 57,348 B | 14,644 B |
| 16 x 512 | gemm (auto) | 161 ms | 160 ms | 163 ms | 50,200 | 4,797 | 2.46 GB | 131,076 B | 39,220 B |
| 8 x 1024 (context 1024) | gemm (auto) | 190 ms | 188 ms | 192 ms | 42,700 | 4,797 | 3.40 GB | 131,076 B | 39,220 B |

Two repeat runs of the default config gave 86.2 and 84.7 ms for `loss()`, clip, and AdamW. The host traffic grows with the token count. At 8 x 512 it stays under 128 KiB each way. At 16 x 512 and at 8 x 1024 the upload is 131,076 bytes, 4 bytes above 128 KiB.

For comparison, these numbers come from 2026-11-17 on the same machine, for the run F step at batch 8 x 512. The earlier per-linear path (`little_vk.backward.TrainGemm`) spent about 640 ms wall on the GEMMs alone. All GEMMs of the step take about 226 ms on 8 CPU threads with little-gemm. The device step with GEMM attention takes about 86 ms for the whole step.

## Limits

- `TrainStep` and `DeviceAdamW` compute in float32 only.
- `TrainStep` trains the dense decoder with one KV head only. It has no mixture of experts, no ternary weights, and no other number of KV heads. Hidden size, FFN size, vocabulary size, and the qkv width (hidden size plus twice the head dimension) must be multiples of 16. The head dimension is even and at most 128. The sequence length is at most the context length.
- `TrainStep` raises `ValueError`, before it allocates any buffer, for a dimension that needs more than 65,535 workgroups in one grid dimension. Batch x sequence length is at most 65,535. Vocabulary size is at most 65,520. Batch x sequence length x hidden size is at most 16,776,960. Hidden size and FFN size are at most 2,097,120 each. At hidden size 1024, 16 x 1024 tokens exceed the third limit, so split the batch with `--micro`.
- `TrainStep` also raises `ValueError`, before it allocates any buffer, for a buffer above the device limit (`max_alloc`, 2 GiB on the test GPU). The logits (batch x sequence length x vocabulary size x 4 bytes) are usually the largest.
- `DeviceAdamW` raises `ValueError`, before it allocates any buffer, for a parameter of more than 16,776,960 elements. Vocabulary size x hidden size is usually the parameter that reaches it.
- The GEMM attention keeps the T x T probabilities of every layer. That is 499 MB at 8 x 512 for run F, 998 MB at 16 x 512, and 1.94 GB at 8 x 1024. `attn="auto"` takes the fused kernels in three cases. The GEMM attention buffers need more than 2 GiB. The head dimension is not a multiple of 16. One score buffer exceeds the device allocation limit.
- The fused kernels keep only the log-sum-exp of each row. They run about 15 times slower than the GEMM attention at run F. At 16 x 1024, `auto` picks them, and one step took about 11.7 s.
- `attn="gemm"` raises `ValueError` when the GEMM attention cannot run. It does not apply the 2 GiB budget.
- `DeviceAdamW.state_dict()` raises `ValueError` while accumulated gradients wait for a step. `load_state_dict()` does not check that the values are finite.
- `train/train.py --matmul vkstep` uses the device step for run F only. `--micro` sets the sequences per device pass and defaults to the whole batch. `--resume` works only from a checkpoint that `--matmul vkstep` wrote.
- `attn_decode` accepts a KV length from 1 to 512. The Python wrapper raises `ValueError` before dispatch for any other length.
- `attn_decode` and `argmax` need a subgroup size of 32 or more. `Ctx.pipe` requests it through subgroup size control. Pipeline creation fails with an error when the device cannot provide it.
- The benchmarks that report GPU load take it from typeperf on Windows and from DRM fdinfo on Linux. DRM fdinfo needs the amdgpu driver. `bench/train_step_dev.py` reports no GPU load.

`python/little_vk/decode.py` `DecodeNet` is a benchmark. It has no RoPE, a static KV cache, and random weights.
