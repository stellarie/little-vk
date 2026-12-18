<div align="center">

# ♡ little-vk ♡

**小型言語モデル向けの Vulkan 1.3 コンピュートカーネルとデバイス常駐学習ステップ~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-vk` (≧∀≦)

</div>

> 実験的なツールキットです。subgroup size control と `VK_KHR_push_descriptor` に対応した Vulkan 1.3 ドライバが必要です。

## これは何ですか？

`little-vk` は、Vulkan 1.3 GPU 上で小型言語モデルの推論とデコーダの学習ステップ全体を実行するライブラリです。

次の 2 つの小さな要素で構成されています。

- **C11 ホストとシェーダー（`src/vkhost.c`、`shaders/`）。** 実行時に Linux の `libvulkan.so.1` または Windows の `vulkan-1.dll` を動的に読み込みます。`shaders/variants.txt` に従い、27 個の GLSL コンピュートシェーダーを 354 本の SPIR-V バイナリへコンパイルします。
- **Python API（`python/little_vk/`）。** `ctypes` 経由で共有ライブラリを呼び出します。密層と MoE の推論（`f32`、`f16`、`q8`、`t2`）に加え、`TrainStep` と `DeviceAdamW` によるデバイス常駐学習を提供します。

パラメータ、勾配、アクティベーション、AdamW モーメントはすべて GPU メモリに保持され、Python からは小さなトークンバッチだけを送ります ♡

<p align="center"><img src="docs/architecture.ja.png" alt="little-vk のアーキテクチャ図。ホスト呼び出し元から Python API、C11 ctypes ホストライブラリ、Vulkan 1.3 コンピュートランタイムを経由し、27 個の GLSL ファイルから生成された 354 本の SPIR-V シェーダーへ接続する構成。" width="860"></p>

## 動作要件

- C11 コンパイラと CMake `3.20` 以降。
- Vulkan ヘッダー（`find_package(Vulkan)` で検出）。Vulkan SDK がない Windows 環境では `VK_HEADERS`（既定値 `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include`）を使用します。
- `PATH` 上の `glslangValidator` または `glslang`。
- `VK_KHR_push_descriptor`、subgroup size control、`shaderFloat16`、`storageBuffer16BitAccess`、`shaderInt8`、`storageBuffer8BitAccess`、`shaderIntegerDotProduct` に対応した Vulkan `1.3` ドライバ（Linux では Mesa RADV で動作します）。
- Python `>=3.12,<3.13` と `uv`（`numpy`、`psutil`、`pytest`、`gguf` を導入します）。
- **Windows:** MinGW-w64 GCC と Ninja。CMake は `-static` で静的リンクするため、`liblittle_vk.dll` は Windows システム DLL のみを参照します。
- **任意（比較ベンチマークのみ）:** `bench/llama.py` と `bench/make_gguf.py` 向けに `llama.cpp` ビルド `b11756`。テスト実行には不要です。

## ビルドとインストール (｀ω´)ゞ

### 1. リポジトリをクローンする

```bash
git clone https://github.com/stellarie/little-vk.git && cd little-vk
```

C ホスト（`src/`）、シェーダー（`shaders/`）、Python パッケージ（`python/little_vk/`）が配置されます。

### 2. システムパッケージをインストールする（Linux）

Arch Linux の例です。

```bash
sudo pacman -S --needed base-devel cmake vulkan-headers vulkan-icd-loader glslang
```

C コンパイラ、CMake、Vulkan ヘッダー、ローダー、`glslang` が揃います。

### 3. ライブラリとシェーダーをビルドする

Linux:

```bash
cmake -S . -B build && cmake --build build -j
```

Windows（MinGW-w64 の `bin` を `PATH` に追加し、Ninja を導入済みであること）:

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

Linux では `build/liblittle_vk.so`（Windows では `build/liblittle_vk.dll`）と、`build/shaders/` 配下に 354 本の SPIR-V ファイルが生成されます。

### 4. Python 環境を同期してテストを実行する

```bash
uv run pytest -q tests
```

Windows では、MinGW の `bin` が `PATH` に含まれないシェルで `uv run` を実行すると、DLL が MinGW ランタイムに依存しないことを確認できます。

## 学習ステップ

`little_vk.trainstep.TrainStep` は、密デコーダの順伝播と逆伝播全体を 1 本のコマンドバッファに記録します。デコーダは重み共有の埋め込み層・出力層、RMSNorm、RoPE、1 KV ヘッド、SwiGLU を備えています。さらにループ層（`n_loops`、`n_prelude`、`n_coda`、`loop_inject`、`loop_norm`、`loop_bptt`）、`valid_vocab`、マスク付きターゲット（`tgt < 0` を無視）、順伝播のみの `eval_loss()` にも対応します。

- **任意の FP16 混合精度（`fp16=True`）。** デバイスが `has_fp16`（`shaderFloat16`）を報告する場合に有効化されます。GEMM はパックド FP16（`PK_F16`、`BK=32`、`K4` 境界チェック付き）を使用します。logits、`dlogits`、MLP のアクティベーションと勾配（`gu`、`act`、`dact`、`dgu`）は FP16 で保持されます。`softmax_ce_f16` は **O(1) 損失スケーリング**（`scale=1.0`）により逆伝播中の FP16 非正規化数アンダーフローを防ぎ、ステップ末尾の `scale` パスで全パラメータ勾配に `1/m` を掛けます。
- **Attention パス（`attn`）。** `attn="auto"` は既定で `"fused"` を選択します。これは LDS タイル化因果 FlashAttention（`attn_train.comp`、FP32 演算）で、行ごとの log-sum-exp（`lse`）のみを保持します。`attn="gemm"` を指定すると、保存スロットごとに `T × T` 確率行列を保持するタイル GEMM Attention を実行します。
- **サブミット数とホスト転送量。** 1 ステップは `loss()`、全体 L2 ノルム（`sumsq`）、`adamw` の 3 回のサブミットです。入力、ターゲット、トークン順にソートした行インデックス、`vocab_size + 1` 個のオフセットを転送します（1 トークンあたり `12` バイト + `4 × (vocab_size + 1)` バイト）。`row_loss`（1 トークンあたり `4` バイト）と `sumsq` の部分和を読み戻し、ホスト側で float64 により合算します。
- **勾配蓄積とチェックポイント。** `DeviceAdamW(..., accumulate=True)` はパラメータごとに float32 の蓄積バッファを 1 つ追加します（run F で `30.8 MB`）。各マイクロバッチ後に `accumulate_grads(weight)` を呼び出し（1 パスあたり追加 1 サブミット）、`step()` は更新サブミット内で蓄積バッファを消去します。`state_dict()` と `load_state_dict()` は書き込み前にキー、名前、形状、`t` を検証します。

<p align="center"><img src="docs/train-step.ja.png" alt="デバイス常駐 TrainStep と DeviceAdamW の学習サイクル図。3 回の Vulkan サブミットにおけるバッチ転送、順伝播、任意の FP16 O(1) スケーリング付き交差エントロピー損失、逆伝播、ステップ末尾の 1/m 勾配スケーリング、任意の勾配蓄積、全体 L2 ノルム、クリップ付き AdamW 更新を示す。" width="860"></p>

## Python API

| モジュール | 役割 |
|---|---|
| `little_vk` (`host.py`) | `ctypes` 経由の `Ctx`、`Buf`、`Pipe`、`Cmd`、`VkError`、`MANIFEST`、`build_dir()`、`push()`。 |
| `little_vk.kernels` | `f32`、`f16`、`q8`、`t2` 向けの `Weights`・`Dense` 順伝播ラッパー（任意の残差加算対応）。 |
| `little_vk.pack` | `q8`（ブロック 32）と三値 `t2`（ブロック 128）のホスト側量子化・パッキング・NumPy 参照実装。 |
| `little_vk.moe` | 任意の共有エキスパートを備えた `MoeLayer` グループ化 MoE FFN（`gemm`・`gemv` タイル）。 |
| `little_vk.decode` | `DecodeNet` batch-1 デコードベンチマーク（RoPE なし、静的 KV キャッシュ、ランダム重み）。 |
| `little_vk.backward` | `DeviceWeight` と `TrainGemm` による線形層単位の float32 順・逆伝播 GEMM（`dX`、`dW`）。 |
| `little_vk.trainops` | 非 GEMM 学習ディスパッチの `record()`・`sumsq_groups()`（`rmsnorm`、`rope`、`attn_fwd`、`swiglu`、`softmax_ce`、`adamw`）。 |
| `little_vk.trainstep` | `Dims` と `TrainStep` のデバイス常駐学習・評価（`loss()`、`eval_loss()`、`set_params()`、`get_params()`）。 |
| `little_vk.adamw` | `DeviceAdamW` の全体ノルムクリップ、AdamW 更新、勾配蓄積、`state_dict()` 出力。 |
| `little_vk.measure` | GPU タイムスタンプを用いた `time_amortized` および呼び出し単位の計測ヘルパー。 |
| `little_vk.benchlib` | `GpuSampler`（Windows は `typeperf`、Linux は DRM `fdinfo`）とマシン負荷スナップショット。 |

### 実行例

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

## ベンチマーク

`bench/train_step_dev.py` はランダムなパラメータとトークンで `TrainStep` と `DeviceAdamW` の所要時間を計測します。既定設定は run F 形状（語彙 `8192`、隠れ層 `256`、`6` 層、`8` ヘッド、FFN `1024`、コンテキスト `512`）、バッチ `8 × 512` です。データセットや `psutil` は不要で、1 行の JSON を出力します。現在は float32 の `Dims` を計測します。

```bash
uv run python bench/train_step_dev.py
uv run python bench/train_step_dev.py --attn gemm --steps 5
uv run python bench/train_step_dev.py --batch 16 --seq 512
uv run python bench/train_step_dev.py --seq 1024 --ctx 1024
```

> 以下の表は **2026-11-18 時点のベースライン**です。Windows 上の AMD Radeon RX 6600（8 GB）にて、2026 年 12 月の LDS タイル化 FlashAttention および FP16 対応**より前**に float32 で計測しました。当時は `auto` が `gemm` を選択していましたが、現在のコードでは `fused` が既定です。

`8 × 256` fused（5 ステップ）を除き、ウォームアップ 2 ステップ後 10 ステップの中央値です。

| バッチ × 系列長 | `attn` | `loss()` 実時間 | `loss()` GPU | 全ステップ | tokens/s | ディスパッチ数 | `device_bytes` | ホスト送信 | ホスト受信 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 × 512 | gemm | 82.6 ms | 81.6 ms | 85.9 ms | 47,700 | 2,493 | 1.29 GB | 81,924 B | 22,836 B |
| 8 × 512 | fused (pre-LDS) | 1,259 ms | 1,258 ms | 1,260 ms | 3,250 | 183 | 0.79 GB | 81,924 B | 22,836 B |
| 8 × 256 | gemm | 32.9 ms | 32.0 ms | 34.8 ms | 58,900 | 1,341 | 0.59 GB | 57,348 B | 14,644 B |
| 8 × 256 | fused (pre-LDS) | 399 ms | 399 ms | 404 ms | 5,070 | 183 | 0.46 GB | 57,348 B | 14,644 B |
| 16 × 512 | gemm | 161 ms | 160 ms | 163 ms | 50,200 | 4,797 | 2.46 GB | 131,076 B | 39,220 B |
| 8 × 1024 (ctx 1024) | gemm | 190 ms | 188 ms | 192 ms | 42,700 | 4,797 | 3.40 GB | 131,076 B | 39,220 B |

`8 × 512` の再計測 2 回は `86.2 ms` と `84.7 ms` でした。2026-11-17 の同一環境比較（`8 × 512`）では、従来の線形層単位パス（`TrainGemm`）は GEMM のみで約 `640 ms`、`little-gemm` の CPU 8 スレッドは全 GEMM で約 `226 ms` でした。

## 設定

| 設定 | 指定場所 | 既定値 |
|---|---|---|
| `LITTLE_VK_BUILD` | 環境変数（`host.py`） | `build` |
| `VK_HEADERS` | CMake キャッシュ（Windows 予備） | `third_party/vulkan-headers/Vulkan-Headers-vulkan-sdk-1.4.309.0/include` |
| `Dims.fp16` | `TrainStep` `Dims` | `False`（`has_fp16` 必須） |
| `attn` | `TrainStep(..., attn=...)` | `"auto"`（`"fused"` を選択） |
| `accumulate` | `DeviceAdamW(..., accumulate=...)` | `False` |
| `LLAMA_BENCH_CPU` | 環境変数（`bench/llama.py`） | `third_party/llama.cpp/build-cpu/bin/llama-bench`（Win: `third_party/llama-cpu/llama-bench.exe`） |
| `LLAMA_BENCH_VULKAN` | 環境変数（`bench/llama.py`） | `third_party/llama.cpp/build-vulkan/bin/llama-bench`（Win: `third_party/llama-vulkan/llama-bench.exe`） |
| `LLAMA_QUANTIZE` | 環境変数（`bench/make_gguf.py`） | `third_party/llama.cpp/build-cpu/bin/llama-quantize`（Win: `third_party/llama-cpu/llama-quantize.exe`） |
| `HIP_VISIBLE_DEVICES` | 環境変数（`bench/train_step.py`） | 未設定時は `-1` |

## 制限事項 (´ ˘ `)

- **精度:** パラメータ、勾配、`DeviceAdamW` モーメント、`attn_train.comp` は float32 のままです。デバイスが `shaderFloat16` を持たない場合、`Dims.fp16=True` は float32 にフォールバックします。
- **デコーダ形状:** `TrainStep` は 1 KV ヘッドの密デコーダ専用です（MoE・三値重みは非対応）。`hidden`、`ffn`、`qkv` 幅（`hidden + 2 × head_dim`）は `16` の倍数、`vocab_size` は `4` の倍数、`head_dim` は `2..128` の偶数、`seq` は `1..ctx` である必要があります。
- **ワークグループ上限:** `TrainStep` はバッファ確保前に各次元 `65,535` ワークグループ以下を検証します。上限は `batch × seq <= 65,535`、`vocab_size <= 65,532`、`batch × seq × hidden <= 16,776,960`、`hidden <= 2,097,120`、`ffn <= 2,097,120` です。
- **バッファ上限:** 単一バッファが `ctx.info["max_alloc"]` を超える場合、`TrainStep` は確保前に `ValueError` を送出します。`DeviceAdamW` は `16,776,960` 要素を超えるパラメータを拒否します。
- **GEMM Attention:** `attn="gemm"` は `head_dim` が `16` の倍数、ストレージオフセット整列が `16` の約数、かつスコアバッファが `max_alloc` 以下でない場合 `ValueError` を送出します。
- **オプティマイザ状態:** 未適用の蓄積勾配がある間、`DeviceAdamW.state_dict()` は `ValueError` を送出します。`load_state_dict()` は有限性を検証しません。ノルムが非有限の場合、`step()` はパラメータを変更せず `FloatingPointError` を送出します。
- **デコードとサブグループ:** `attn_decode` の KV 長は `1..512` です。`attn_decode`、`argmax`、`rmsnorm_q`、`quant_rows`、`quant_rows_t2`、`gemv_q` はサブグループサイズ `32` 以上が必要です。
- **ベンチマーク範囲:** `DecodeNet` はベンチマーク専用です（RoPE なし、静的 KV キャッシュ、ランダム重み）。GPU 負荷は Windows で `typeperf`、Linux で DRM `fdinfo`（`amdgpu`）から取得します。`bench/train_step_dev.py` は GPU 負荷を出力しません。

## 開発

テストスイートを実行します（625 件を検出）。

```bash
uv run pytest -q tests
```

バリアント表を編集した後は `shaders/variants.txt` を再生成して再ビルドしてください。

```bash
uv run python shaders/gen_variants.py
```

その他のベンチマークスクリプトです（オプションは `uv run python bench/<script>.py --help` を参照してください）。

```bash
uv run python bench/roofline.py --quick
uv run python bench/decode.py --quick
uv run python bench/train_gemm.py --quick
```

Linux で任意の `llama.cpp` 比較ベンチマーク（`b11756`）をビルドする手順です。

```bash
git clone --branch b11756 --depth 1 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-cpu -DGGML_VULKAN=OFF
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-vulkan -DGGML_VULKAN=ON
cmake --build third_party/llama.cpp/build-cpu --target llama-bench llama-quantize -j
cmake --build third_party/llama.cpp/build-vulkan --target llama-bench -j
```

## 関連リポジトリ

[little-stack](https://github.com/stellarie/little-stack) の一部です。

- [little-infer](https://github.com/stellarie/little-infer) — 小型言語モデルの学習・配信ツールキット（`vulkan/` として `little-vk` を組み込み）。
- [little-gemm](https://github.com/stellarie/little-gemm) — AVX2 CPU カーネル（`f32`、`q8`、`t2`、グループ化 MoE）。
- [little-ocr](https://github.com/stellarie/little-ocr) — `little-gemm` カーネルを再利用する汎 CJK 三値 OCR。
- [mimi-chess](https://github.com/stellarie/mimi-chess) — Vulkan バックエンドで学習された Looped Transformer チェスエンジン。

## ライセンス

このリポジトリにはまだ `LICENSE` ファイルがありません。© stellarie. Made with ♡ (๑˃ᴗ˂)ﻭ
