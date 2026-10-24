# little-vk

Vulkan compute kernels for small language models. A C host, `src/vkhost.c`, loads `vulkan-1.dll` at run time. Python reaches it through ctypes.

## Dependencies

Download these archives into `third_party/_downloads/`. Extract each one into its own folder under `third_party/`.

| Folder | Source | Version |
|---|---|---|
| `glslang` | github.com/KhronosGroup/glslang releases | 16.6.0 |
| `vulkan-headers` | github.com/KhronosGroup/Vulkan-Headers tag zip | vulkan-sdk-1.4.309.0 |
| `llama-cpu` | github.com/ggml-org/llama.cpp releases, Windows x64 CPU | b11756 |
| `llama-vulkan` | github.com/ggml-org/llama.cpp releases, Windows x64 Vulkan | b11756 |

The llama.cpp builds are for the comparison benchmarks only.

## Build

```sh
cmake -S . -B build -G Ninja
cmake --build build
uv run pytest tests -q
```

`shaders/gen_variants.py` regenerates `shaders/variants.txt`. Run it after you edit the variant tables, then rebuild.

`python/little_vk/decode.py` `DecodeNet` is a benchmark. It has no RoPE, a static KV cache, and random weights.
