<div align="center">

# ♡ little-vk ♡

**Python 不要の Vulkan 1.3 コンピュートカーネルとネイティブ Rust ドライバ~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-vk` (≧∀≦)

</div>

> 実験的なツールキットです。subgroup size control と `VK_KHR_push_descriptor` に対応した Vulkan 1.3 ドライバが必要です。

## これは何ですか？

`little-vk` は、Python ランタイムなしで Vulkan 1.3 GPU 上の小型言語モデル推論とデバイス常駐学習プリミティブを実行します。

次の 2 つの小さな要素で構成されています。

- **C11 ホストとシェーダー（`include/vkhost.h`、`src/vkhost.c`、`shaders/`）。** 実行時に Linux の `libvulkan.so.1` または Windows の `vulkan-1.dll` を動的に読み込みます。`shaders/variants.txt` に従い、40 個の GLSL コンピュートシェーダーを 383 本の SPIR-V バイナリへコンパイルします（FP16 KV キャッシュ付き GQA デコード・プリフィル注意、バッチ argmax、複数行 `t2` GEMV、OCR 学習プリミティブ `l2norm` / `cosface_kl` / `q8_ste_quant` / `ema_update` / `attn_mha_bidir` / `ocr_tok` を含む）。
- **依存ゼロの Rust クレート（`little-vk`、`rust/`）。** 生の FFI（`rust/ffi.rs`）経由で `liblittle_vk` を呼び出します。密・量子化 GEMM（`f32`、`q8`、`t2`）、逆伝播 GEMM、`DeviceAdamW`、8-bit 1 モーメント `DeviceSlimOptim`（`lion_slim.comp`）、STE 三値 QAT（`t2_qat_quant.comp`）、ループ単位のアクティベーションチェックポイント（`run_looped_mlp`）、`vk <-> gemm` `t2` 重みリパッカーを提供します。

パラメータ、勾配、アクティベーション、オプティマイザ状態はすべて GPU メモリに常駐し、Rust 側は構造化 JSON-lines ログを出力します ♡

## 動作要件

- C11 コンパイラと CMake `3.20` 以降。
- Vulkan ヘッダー（`find_package(Vulkan)` で検出）。Vulkan SDK がない Windows 環境では `VK_HEADERS`（既定値 `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`）を使用します。
- `PATH` 上の `glslangValidator` または `glslang`。
- `VK_KHR_push_descriptor`、subgroup size control、`shaderFloat16`、`storageBuffer16BitAccess`、`shaderInt8`、`storageBuffer8BitAccess`、`shaderIntegerDotProduct` に対応した Vulkan `1.3` ドライバ（Linux では Mesa RADV で動作します）。
- Rust ツールチェーン（`cargo`、edition `2021`）。外部 Cargo 依存関係はありません。
- **Windows:** MinGW-w64 GCC と Ninja。CMake は `-static` で静的リンクするため、`liblittle_vk.dll` は Windows システム DLL のみを参照します。

## ビルドとインストール (｀ω´)ゞ

### 1. リポジトリをクローンする

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

C11 ホスト（`include/`、`src/`）、GLSL シェーダー（`shaders/`）、Rust クレート（`rust/`、`Cargo.toml`）が配置されます。

### 2. システムパッケージをインストールする（Linux）

Arch Linux の例です。

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

C コンパイラ、CMake、Vulkan ヘッダー、ローダー、`glslang` が揃います。

### 3. C ホストライブラリと 383 本の SPIR-V シェーダーをビルドする

Linux:

```bash
cmake -S . -B build && cmake --build build -j
```

Windows（MinGW-w64 の `bin` を `PATH` に追加し、Ninja を導入済みであること）:

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

Linux では `build/liblittle_vk.so`（Windows では `build/liblittle_vk.dll`）と、`build/shaders/` 配下に 383 本の SPIR-V ファイルが生成されます。

### 4. Rust パリティテストを実行する

Linux（`build.rs` が `build/` への `-Wl,-rpath` を埋め込みます）:

```bash
cargo test --test vk_parity
```

Windows PowerShell（`liblittle_vk.dll` を解決するため `build` を `PATH` に追加します）:

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo test --test vk_parity
```

Cargo が全 14 件のパリティテスト（`vk_parity`）を実行し、バッファ、`f32`/`q8`/`t2` GEMM、逆伝播 GEMM、`DeviceAdamW`、`DeviceSlimOptim`、`t2` STE QAT、ループチェックポイント、`t2` リパッキング、OCR 学習カーネル（`l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）を検証します。

## Rust API

| モジュール | 役割 |
|---|---|
| `little_vk::ffi` | `include/vkhost.h` 向けの生 C ABI バインディング（`vkh_init`、`vkh_alloc`、`vkh_pipe`、`vkh_cmd`、`vkh_dispatch`）。 |
| `little_vk::host` | 現在・ピーク VRAM 追跡を備えた安全な RAII ラッパー（`VkCtx`、`VkBuf`、`VkPipe`、`VkCmd`、`DeviceInfo`）。 |
| `little_vk::shaders` | `shaders/variants.txt` ローダー `ShaderLib` と遅延 SPIR-V パイプライン生成。 |
| `little_vk::ops` | Push-constant 構造体とディスパッチ関数（`record_gemm_f32`、`record_gemm_q8`、`record_gemm_t2`、`record_t2_qat_quant`、`record_gemm_bw_dx`、`record_gemm_bw_dw`、`record_swiglu`、`record_swiglu_bw`、`record_axpy`、および `l2norm`、`cosface_kl`、`q8_ste_quant`、`ema_update`、`attn_mha_bidir`、`ocr_tok`）。 |
| `little_vk::optim` | 全体 L2 ノルムクリップ付きの `DeviceAdamW`（FP32 2 モーメント）および `DeviceSlimOptim`（`lion_slim.comp` による 8-bit 1 モーメント Lion）。 |
| `little_vk::trainstep` | ループ単位のアクティベーションチェックポイント `run_looped_mlp` と `LoopRunResult`（逆伝播時に `O(1)` スクラッチバッファでループ内アクティベーションを再計算）。 |
| `little_vk::pack` | ホスト側 `f16` 変換、`q8`（ブロック 32）と三値 `t2`（ブロック 128）の量子化、`vk <-> gemm` `t2` リパッカー（`repack_t2_vk_to_gemm`、`repack_t2_gemm_to_vk`）、CPU 参照 GEMM。 |
| `little_vk::log` | デバイス情報、VRAM 確保、シェーダー読み込み、ベンチマーク結果を出力する `[little-vk]` 構造化 JSON-lines ロガー。 |

### 実行例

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

## ベンチマーク

`vk_bench`（`rust/bin/vk_bench.rs`）は Vulkan デバイスを検出し、`bw_copy`（64 MB）と `f32`・`q8`・`t2` GEMM（`512 × 1024 × 1024`）を計測して `[little-vk]` 構造化 JSON 行を出力します。

Linux:

```bash
cargo run --release --bin vk_bench
```

Windows PowerShell:

```powershell
$env:PATH = "$PWD\build;$env:PATH"; cargo run --release --bin vk_bench
```

Windows 上の AMD Radeon RX 6600（8 GB、28 CU）での実測値です。

| カーネル | 形状 / サイズ | GPU 時間 | スループット |
|---|---|---:|---:|
| `bw_copy` | 64 MB（`reps=4`） | 1,130.40 us | 474.94 GB/s |
| `gemm_f32_b64x64_t8` | `512 × 1024 × 1024` | 256.08 us | 4,192.99 GFLOP/s |
| `gemm_q8_b64x64_t8` | `512 × 1024 × 1024` | 196.44 us | 5,466.00 GFLOP/s |
| `gemm_t2_b64x64_t8` | `512 × 1024 × 1024` | 102.20 us | 10,506.28 GFLOP/s |

## 設定

| 設定 | 指定場所 | 既定値 |
|---|---|---|
| `VK_HEADERS` | CMake キャッシュ（Windows 予備） | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `device_index` | `VkCtx::new(device_index, ...)` | `-1`（ディスクリート GPU を自動選択） |
| `enable_timestamps` | `VkCtx::new(..., timestamps)` | `true`（GPU マイクロ秒計測を有効化） |
| `checkpoint` | `run_looped_mlp(..., checkpoint)` | `true`（ループ境界状態のみ保存） |

## 制限事項 (´ ˘ `)

- **サブグループサイズ:** `attn_decode`、`argmax`、`rmsnorm_q`、`quant_rows`、`quant_rows_t2`、`gemv_q` はサブグループサイズ `32` 以上が必要です。
- **Windows の DLL 検索パス:** `build.rs` が `-Wl,-rpath` を設定するのは Linux のみです。Windows で `cargo test` または `cargo run` を実行する際は `build/` を `PATH` に追加してください。
- **量子化ブロック:** `q8` は `K` を `32` の倍数に、三値 `t2` は `K` を `128` の倍数にパディングします。
- **オプティマイザ制限:** `DeviceAdamW` と `DeviceSlimOptim` は `sumsq` 部分和からホスト側で全体 L2 ノルムクリップを計算し、非有限ノルムの場合はパラメータを変更せずエラーを返します。

## 開発

全 14 件のネイティブ Rust パリティテストを実行します。

```bash
cargo test --test vk_parity
```

リリースビルドのマイクロベンチマークを実行します。

```bash
cargo run --release --bin vk_bench
```

## 関連リポジトリ

[little-stack](https://github.com/stellarie/little-stack) の一部です。

- [little-infer](https://github.com/stellarie/little-infer) — 小型言語モデルの学習・配信ツールキット（`vulkan/` として `little-vk` を組み込み）。
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU カーネル（`f32`、`q8`、`t2`、グループ化 MoE）。
- [little-ocr](https://github.com/stellarie/little-ocr) — `little-gemm` カーネルを再利用する汎 CJK 三値 OCR。
- [mimi-chess](https://github.com/stellarie/mimi-chess) — Vulkan バックエンドで学習された Looped Transformer チェスエンジン。

## ライセンス

このリポジトリにはまだ `LICENSE` ファイルがありません。© stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
