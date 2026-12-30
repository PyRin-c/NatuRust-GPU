# NatuRust-GPU

> **プロジェクト系譜（3 次フォーク・GPU 演算対応版）**
> 1. **1 次（原著）**: るーさん（X: [@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru)）による **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（有限変形 FEM 解析をもとにした簡易数式モデル・係数・検証データ・論文）
> 2. **2 次（Rust 移植）**: takurot さんによる **[NatuRust](https://github.com/takurot/NatuRust)**（Rust 移植・CLI・Python バインディング・`VertexMap`）
> 3. **3 次（本リポジトリ・GPU 演算対応版）**: PyRin-c による **[NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU)**（**CUDA / ネイティブ Vulkan Compute / NVIDIA 公式 `cuda-rust` (`cuda-oxide`)** の GPU 並列演算と RTX 5080 検証 GUI を追加）

元の `naturust` クレート（`#![forbid(unsafe_code)]`・外部依存ゼロ）の仕様と精度を保ったまま、1 スレッド = 1 モデル（群衆バッチ）および 1 スレッド = 1 頂点（`VertexMap`）の **IEEE 754 `f64` SIMT 演算**を追加しています。

[メイン README（日本語）](README.ja.md) · [Main README (English)](README.md) · [Rust / GPU リファレンス](docs/RUST.ja.md)

---

## 構成（3 つの GPU バックエンド）

| クレート / バックエンド | 技術 | 精度 | 備考 |
|---|---|---|---|
| `crates/naturust-gpu` (`Backend::Cuda`) | CUDA Driver API + `nvcc` AOT PTX (`kernels/naturust.cu`) | `f64` | **外部クレート依存ゼロ**。CUDA 12.8+ で即ビルド＆実機動作 |
| `crates/naturust-gpu` (`Backend::Vulkan`) | Native Vulkan 1.3/1.4 Compute + `glslc` SPIR-V (`shaders/*.comp`) | `f64` (`GL_ARB_gpu_shader_fp64`) | **外部クレート依存ゼロ**。`shaderFloat64` 対応 GPU を自動選択 |
| `crates/naturust-gpu` (`Backend::Cpu`) | 純 Rust `kernel_core` | `f64`（CPU 版とビット一致） | 参照実装・テスト基準・`cuda-oxide` と数式コアを共有 |
| `crates/naturust-cuda-oxide` | **NVIDIA 公式 [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) (`cuda-oxide`)** | `f64` | CUDA C++ 不使用の純 Rust `#[cuda_module]` / `#[kernel]`（`kernel_core` を直接 GPU コンパイル） |

すべてのバックエンドが `crates/naturust-gpu/src/layout.rs` の共通 `#[repr(C)]` レイアウトと `coefficients.bin`（36 ケースすべて：`743.54 mL` 特例・`400_bra` `Readout400`・196 特徴量 `History`・`softness`/`damping` 動的チューニング・左右ミラーリング・`VertexMap` すべて完全対応）を共有します。

---

## クイックスタート（CUDA / Vulkan）

### 必要環境
- **CUDA バックエンド**: NVIDIA GPU + CUDA Toolkit 12.8+（`CUDA_PATH` / `nvcc`）
- **Vulkan バックエンド**: `shaderFloat64` 対応 GPU + Vulkan SDK 1.3/1.4+（`VULKAN_SDK` / `glslc`）
- **Rust**: 1.85+（Windows は MSVC Build Tools / `vcvars64.bat`）

### テスト（全 36 ケース × 左右 × 動的チューニング × リセット × `VertexMap` の CPU 一致検証）

```powershell
cargo test -p naturust -p naturust-gpu -- --nocapture
```

### インタラクティブ GUI（RTX 5080 並列限界検証・ライブ可視化）

ビルド済みの `gpu_gui.exe` を使うと、ブラウザ上で **CUDA / Vulkan / CPU の切替、同時実行人数（64人〜20万人+）、モーション種別、`softness`/`damping` 調整、リアルタイム VRAM 監視、並列ヒートマップ＋3D 19 点表示、60fps/90fps VR 自動スケーリング計測** をまとめて確認できます（起動時は VRAM 未確保、「VRAM 解放」ボタンでいつでも返却可能）。

```powershell
# 1コマンド起動（ブラウザ自動オープン）
.\scripts\launch-gpu-gui.ps1

# または直接実行
cargo run --release -p naturust-gpu --example gpu_gui -- --adult --port 8765 --open
```

### 群衆ベンチマーク（CUDA / Vulkan / CPU 比較）

```powershell
cargo run --release -p naturust-gpu --example gpu_crowd -- --adult --backend all --people 10000 --frames 60
cargo run --release -p naturust-gpu --example gpu_crowd -- --adult --backend cuda --people 50000 --frames 60
cargo run --release -p naturust-gpu --example gpu_crowd -- --adult --backend vulkan --people 50000 --frames 60
```

片方のバックエンドのみ有効にしたい場合:

```powershell
cargo test -p naturust-gpu --no-default-features --features cuda
cargo test -p naturust-gpu --no-default-features --features vulkan
```

---

## NVIDIA 公式 `cuda-rust` (`cuda-oxide`) でのビルド・実行

`crates/naturust-cuda-oxide` は [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) の `cuda-oxide`（SIMT トラック）を使い、`naturust_gpu::kernel_core` の純 Rust 物理演算をそのまま `#[kernel]` として GPU PTX にコンパイルします。

### Windows での前提環境セットアップ
1. **CUDA Toolkit 13.0+** をインストールし `$env:CUDA_PATH` を設定（ドライバ R580+ 推奨）
2. **LLVM / Clang 21+**（`libclang.dll`）および `vcpkg` の `libffi:x64-windows` を導入
3. 同梱スクリプトを実行してピン留め Rust (`1.99.1`) と `cargo-oxide` を導入:

```powershell
.\scripts\setup-cuda-oxide-windows.ps1
```

4. 純 Rust GPU カーネルをビルド＆実行:

```powershell
cd crates\naturust-cuda-oxide
cargo oxide run --release -- --adult --people 10000 --frames 60
```

---

## Rust API の使用例

```rust
use naturust::{Condition, Drive, Options, Points, Side, Volume};
use naturust_gpu::{Backend, GpuBatch, ModelSpec};

let specs = vec![
    ModelSpec::new(Volume::Ml400, Condition::Bra, Options { side: Side::Left, softness: 1.0, damping: 1.0 }),
    ModelSpec::new(Volume::Ml400, Condition::Bra, Options { side: Side::Right, softness: 1.0, damping: 1.0 }),
];

// Backend::Auto (CUDA -> Vulkan -> CPU) / Backend::Cuda / Backend::Vulkan / Backend::Cpu
let mut batch = GpuBatch::new(Backend::Auto, &specs, true)?;
let drives = vec![Drive::AT_REST; specs.len()];
let arms = vec![0.0; specs.len()];
let mut out = vec![Points::default(); specs.len()];

batch.step(1.0 / 60.0, &drives, &arms, &mut out)?;
```

---

## リポジトリとブランチ運用

本リポジトリは [PyRin-c/NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU) として公開されており、`takurot/NatuRust` を `upstream` とする公式 Fork です。上流 `NatuRust` の更新を取り込む場合は以下を実行します。

```powershell
git fetch upstream
git merge upstream/main
```

---

## 実測ベンチマーク（RTX 5080）

実測環境: **NVIDIA GeForce RTX 5080 (Blackwell / SM 12.0)**、CUDA Toolkit 12.8、Vulkan SDK 1.4.341.1、Windows 11、`--release` ビルド（各フレームにホスト⇔GPU 転送を含む実運用条件）。

| バックエンド | 人数（モデル数） | 中央値 / フレーム | p95 / フレーム | 1 人あたり | 60 fps (16.7 ms) 換算 | CPU 版との最大誤差 |
|---|---:|---:|---:|---:|---:|---:|
| **CUDA (`f64` PTX)** | 10,000 人（20,000） | **5.051 ms** | 5.849 ms | **0.505 µs** | **約 33,000 人** | `1.73e-15 mm` |
| **CUDA (`f64` PTX)** | 50,000 人（100,000） | **23.636 ms** | 27.570 ms | **0.473 µs** | **約 35,300 人** | `3.47e-15 mm` |
| **Vulkan Compute (`f64` SPIR-V)** | 10,000 人（20,000） | **44.357 ms** | 54.429 ms | **4.436 µs** | **約 3,760 人** | `1.30e-15 mm` |
| **Vulkan Compute (`f64` SPIR-V)** | 50,000 人（100,000） | **214.885 ms** | 256.212 ms | **4.298 µs** | **約 3,885 人** | `5.64e-15 mm` |
| **CPU 参照 (1 スレッド)** | 2,000 人（4,000） | 13.010 ms | 15.509 ms | 6.505 µs | 約 2,567 人 | `0.00e0 mm` |

> **補足**: 36 ケース × 左右 × 動的 `tune()` × `reset_all()` × 48 フレーム + `VertexMap`（2,048 頂点・回転あり/なし）の全件パリティテストでも、CUDA は最大誤差 `5.10e-13 mm`、Vulkan は `5.97e-13 mm` で CPU 版 `SwayModel` と高精度一致しています（NatuRust 規定の `1e-9 mm` より 1,500 倍以上高精度）。

---

## ライセンスとクレジット

元のモデル・係数・FEM データ・論文・`NatuRust` の著作権および MIT ライセンスは原著作者（るーさん / `takurot/NatuRust`）に帰属します。本フォークの GPU 拡張コードも同じく [MIT License](LICENSE) です。大人のキャラクターにのみ使用してください（`adult = true` が必須です）。
