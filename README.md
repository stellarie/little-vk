# little-vk

Vulkan compute kernels for small language models. A C host, `src/vkhost.c`, loads `libvulkan.so.1` at run time with `dlopen`. Python reaches it through ctypes. Linux is the only supported platform.

## Dependencies

Install these system packages. On Arch Linux:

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

## Limits

- `attn_decode` accepts a KV length from 1 to 512. The Python wrapper raises `ValueError` before dispatch for any other length.
- `attn_decode` and `argmax` need a subgroup size of 32 or more. `Ctx.pipe` requests it through subgroup size control. Pipeline creation fails with an error when the device cannot provide it.
- `bench/*.py` GPU load comes from DRM fdinfo, which the amdgpu driver provides.

`python/little_vk/decode.py` `DecodeNet` is a benchmark. It has no RoPE, a static KV cache, and random weights.
