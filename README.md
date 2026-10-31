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

## Limits

- `attn_decode` accepts a KV length from 1 to 512. The Python wrapper raises `ValueError` before dispatch for any other length.
- `attn_decode` and `argmax` need a subgroup size of 32 or more. `Ctx.pipe` requests it through subgroup size control. Pipeline creation fails with an error when the device cannot provide it.
- `bench/*.py` GPU load comes from typeperf on Windows and from DRM fdinfo on Linux. DRM fdinfo needs the amdgpu driver.

`python/little_vk/decode.py` `DecodeNet` is a benchmark. It has no RoPE, a static KV cache, and random weights.
