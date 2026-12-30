# NatuRust-GPU

**GPU-Accelerated Natural Breast Motion Physics in Rust (CUDA / Vulkan Compute / NVIDIA `cuda-rust`)**

> **本リポジトリは 3 次フォーク（GPU 演算対応版）です。**
> 1. **1 次（原著）**: るーさん（X: [@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru)）による **[NatuPy](https://github.com/mino-minomushi/NatuPy)**（有限変形 FEM 解析をもとにした簡易数式モデル・係数・検証データ・論文）
> 2. **2 次（Rust 移植）**: takurot さんによる **[NatuRust](https://github.com/takurot/NatuRust)**（NatuPy の Rust 移植・CLI・Python バインディング・`VertexMap`）
> 3. **3 次（本リポジトリ・GPU 演算対応版）**: PyRin-c による **[NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU)**（`NatuRust` をフォークし、**CUDA `f64` PTX / ネイティブ Vulkan 1.4 Compute `f64` SPIR-V / NVIDIA 公式 [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) (`cuda-oxide`)** の GPU 並列演算と RTX 5080 検証 GUI を追加）

NatuRust-GPU は、元の `naturust` クレート（`#![forbid(unsafe_code)]`・外部依存ゼロ）の式・係数・精度をそのまま保ちながら、大規模並列シミュレーション向けの GPU バックエンド（`crates/naturust-gpu`・`crates/naturust-cuda-oxide`）を追加したものです。Rust、Python（パッケージ `naturust`）、コマンド、そして GPU 検証 GUI から使えます。

![NatuRust：曲面のメッシュと計算した19点。色は立ったときからのずれ](docs/banner-naturust.png)

胸郭の動きを入れると、胸の表面19点のずれが返ります。1ステップは CPU（Apple M2）で約 3 µs、GPU（RTX 5080・CUDA `f64`）では **1 人あたり約 0.47 µs（60 fps で約 35,000 人同時演算）** です。大人の体だけを対象にしています。

[English](README.md) · **[GPU 詳細ガイド (README.gpu.ja.md)](README.gpu.ja.md)** · **[NatuRust / GPU の使い方](docs/RUST.ja.md)** · [モデルの使い方（座標と骨）](docs/USAGE.ja.md) · [式の説明（英語）](docs/MODEL.md) · **[論文（PDF）](paper/NatuPy_paper_ja.pdf)**（[英語版](paper/NatuPy_paper_en.pdf)）

![成人モデル100人分の左右200メッシュが10×10のグリッドで同時に動く様子](docs/naturust-100-people.gif)

*100人のモデルは、サイズ、装着条件、動きの位相が異なります。各メッシュの表面は、計算した19点をもとに補間しています。*

- **式と係数は NatuPy / NatuRust と完全同一。** CPU 版と `1e-12 mm` 以内で一致（IEEE 754 `f64` GPU 演算）
- **3 つの GPU バックエンド対応**: CUDA (`f64` PTX) / ネイティブ Vulkan 1.4 Compute (`f64` SPIR-V) / NVIDIA 公式 `NVIDIA/cuda-rust` (`cuda-oxide` 純 Rust `#[kernel]`)
- 片側100 mLから**最大984.55 mL**までの9サイズ × 4条件（`none` なし、`bra` ブラ、`sports` スポブラ、`bikini` ビキニ）
- 揺れをもっと強くするパラメータ（柔らかさ `softness`、減衰 `damping`）付き
- 1コマずつ順に計算するので、再生しながら使える
- 多人数や多コマをまとめて扱える：`run()`、メッシュの頂点へ配分する `VertexMap`、`GpuBatch` / `GpuVertexMap`、群衆デモ、RTX 5080 並列検証 GUI、メッシュのビューア

> **試験版（0.1.0）です。** 比べた相手はFEMで、**人で測った値ではありません**。
> 医療の判断や、衣類の性能の根拠には使わないでください。

## 入れ方

[Rust](https://rustup.rs) 1.85以上と、Python 3.9以上が必要です。**crates.ioにもPyPIにも公開していません。** このリポジトリから入れてください。

```bash
git clone https://github.com/PyRin-c/NatuRust-GPU
cd NatuRust-GPU
python3 -m venv .venv
. .venv/bin/activate
pip install "./crates/naturust-py[numpy]"
```

GPU 演算（`naturust-gpu`）を使う場合は、加えて CUDA Toolkit 12.8+（`nvcc`）または Vulkan SDK 1.3/1.4+（`glslc`）が必要です。詳しくは **[README.gpu.ja.md](README.gpu.ja.md)** を参照してください。

### GPU テスト・ベンチマーク・検証 GUI

```powershell
# 全36ケース × 左右 × 動的チューニング × リセット × VertexMap の CPU/CUDA/Vulkan 精度一致テスト
cargo test -p naturust -p naturust-gpu -- --nocapture

# GPU 群衆ベンチマーク（CUDA / Vulkan / CPU 比較）
cargo run --release -p naturust-gpu --example gpu_crowd -- --adult --backend all --people 10000 --frames 60

# インタラクティブ並列検証 GUI（ブラウザ上で人数・バックエンド・VRAM・60fps/90fps上限を実測）
.\scripts\launch-gpu-gui.ps1
```

NVIDIA 公式 `NVIDIA/cuda-rust` (`cuda-oxide`) を使った純 Rust GPU カーネル（`crates/naturust-cuda-oxide`）の導入・実行手順は [README.gpu.ja.md](README.gpu.ja.md#nvidia-公式-cuda-rust-cuda-oxide-でのビルド実行) および [scripts/setup-cuda-oxide-windows.ps1](scripts/setup-cuda-oxide-windows.ps1) を参照してください。

## 使い方

```python
from naturust import SwayModel, drive_from_poses

drives = drive_from_poses(positions, rotations, fps=60, loop=True)   # 胸郭のアニメーション
model = SwayModel(400, "sports", adult=True, side="L")
for d in drives:
    moved = model.step(1 / 60, d, arm=0.0)      # 単位は m、胸郭に固定した座標
    print(moved["N3"])                          # 先端の（左, 上, 前）
```

NatuPy向けに書いたコードは、`import naturust as natupy` とすれば動きます。Rustから使う方法と、`run()`、`VertexMap` は
**[docs/RUST.ja.md](docs/RUST.ja.md)** にまとめています。`python tools/with_naturust.py examples/character.py` で、胸の骨から頂点を動かすまでの
全部の例が動きます。座標のそろえ方（Blender・Unity・Unreal・glTF）、骨の向きの直し方、困ったときの対処は、
[docs/USAGE.ja.md](docs/USAGE.ja.md) にあります。コマンドではCSVを入れてCSVを受け取ります。

```bash
cargo run --release -p naturust-cli -- validation/run_unseen.csv --volume 400 --condition bra --adult -o out.csv
```

動きを目で見るには、1ファイルのページを書き出してブラウザで開きます（`--people` は1〜120、既定は64人）。

```bash
python tools/mesh_viewer.py --adult -o mesh.html
```

### 入力

| 値 | 意味 |
|---|---|
| `drive[0:3]` | 重力 − 胸郭の加速度（m/s²）。立って止まっていれば `(0, -9.80665, 0)` |
| `drive[3:6]` | 回る速さ（rad/s） |
| `drive[6:9]` | 回る速さの変化（rad/s²） |
| `arm` | 腕の振り（−1〜1）。`arm_swing(左の角度, 右の角度)` で上腕の角度から作れる |

どれも胸郭に固定した座標で、x=体の左、y=上、z=前です。原点は体の中心線上に置き、立ったときの先端が `model.rest["N3"]` に来るように合わせます。
左右それぞれに1つずつ作り、別の動きに移るときは `reset()` を呼びます。
入力には加速度が入るため、計測した動きは先になめらかにしてください。

### サイズ

片側の体積（mL）で 100、200、300、400、534.21、635.07、743.54、859.93、**984.55（最大）** です。ほかの値はエラーになります。

### 揺れを強くする

```python
SwayModel(400, "bra", adult=True, softness=1.5, damping=0.5)
```

| パラメータ | 範囲 | 効き方 |
|---|---|---|
| `softness`（柔らかさ） | 1（標準）〜2 | 大きいほど揺れの幅が増える。幅はおよそ同じ倍率になる |
| `damping`（減衰） | 1（標準）〜0.25 | 小さいほど、止まった後の揺れが長く残る |

見た目の調整用です。FEMと比べたのは標準の値だけです。[どのくらい変わるか](docs/USAGE.ja.md#6-揺れを強くする)

## FEMとどれくらい合うか

走り1周期の、先端の上下幅です（mm、FEM → このモデル）。新しい動きでの実力は「初めての走り」で見てください。

| サイズ | 条件 | 初めての走り | 調整に使った走り |
|---|---|---|---|
| 400 mL | なし | 57.4 → 61.1（+6%） | 52.7 → 54.4 |
| 400 mL | ブラ | 37.1 → 33.3（−10%） | 22.4 → 22.5 |
| 400 mL | ビキニ | 49.4 → 42.9（−13%） | 37.7 → 34.5 |
| 400 mL | スポブラ | 30.2 → 18.5（−39%）※ | 18.9 → 13.9 ※ |
| 743.54 mL | なし | 84.8 → 97.2（+15%）※ | 84.8 → 84.2 |
| 743.54 mL | ブラ | 73.7 → 60.3（−18%） | 51.8 → 50.8 |
| 743.54 mL | ビキニ | 73.8 → 74.4（+1%）※ | 65.9 → 66.5 |
| 743.54 mL | スポブラ | 54.8 → 46.5（−15%）※ | 39.7 → 38.1 ※ |

※ FEM側の計算が怪しい組です（要素のつぶれ、または布の交差）。

ゆるやかなダンスでは、9サイズすべてを比べました。調整外の動きで初めて評価した21組の平均誤差は、
19点のRMSEで0.61 mm、先端の上下幅で0.59 mmです。

`python tools/with_naturust.py validation/validate.py` で、`validation/fem/` のFEMの変位から52件の比較をすべて計算し直せます
（[結果](validation/results.csv)）。

### 限界

- **スポブラは、まだ当てになりません。** 走りでは揺れが小さく出すぎます
- 984.55 mLより大きいサイズと、間のサイズは使えません。大きいほうの2サイズは、ダンスでしかFEMと比べていません
- 右側は左側の鏡写しです。右側だけのFEMは計算していません
- 腕を上げる、触れる、寝る、逆さになる動きは扱えません
- 大きな回転ジャンプや、走りより強い衝撃は、同梱の検証に入っていません
- コマ数で結果が変わります。167 fpsの入力と比べ、走りの先端の幅は60 fpsで1〜4%、30 fpsで4〜12%小さく出ました。60 fps以上で使ってください
- FEMは、大人の体型1つ、材料の値1組、粗いメッシュで計算しています。実際の体には個人差があります

## 速さ

CPU の値は Apple M2（8コア）、macOS 27.2、rustc 1.92.0、Python 3.11.2、releaseビルドでの実測（2 次フォーク元 `NatuRust`）。
GPU の値は NVIDIA GeForce RTX 5080（Windows 11、CUDA 12.8 / Vulkan 1.4.341.1、release ビルド、毎フレーム Host⇔GPU 転送込み）での実測です。
[測定条件と測り方](docs/RUST.ja.md#7-速さ) · [GPU 詳細ベンチマーク](README.gpu.ja.md#実測ベンチマークrtx-5080)

| | NatuPy | NatuRust (CPU) | NatuRust-GPU (RTX 5080 CUDA `f64`) | NatuRust-GPU (RTX 5080 Vulkan `f64`) |
|---|---|---|---|---|
| 1ステップ、400 mL `none`、60 Hz | 663 µs | Rustから2.95 µs（225倍）、Pythonの `step()` で5.33 µs | バッチ並列向け（1人2モデルで 0.47 µs） | バッチ並列向け（1人2モデルで 4.30 µs） |
| 群衆の1人（2モデル）、1コマあたり | 1.36 ms | 6.19 µs（約220倍） | **0.473 µs**（5万人時、NatuPy 比約 2,870 倍） | **4.298 µs**（5万人時） |
| 60 fpsの1コマ（16.7 ms）に計算が収まる人数（描画は含まない） | 約12人 | 1スレッドで約2,560人、8スレッドで約9,000〜11,000人 | **約 33,000〜35,300 人** | **約 3,760〜3,885 人** |
| 1コマ分を10,000頂点に配分（回転あり） | | 108 µs | `GpuVertexMap` 対応（`5.2e-18 m` 一致） | `GpuVertexMap` 対応（`5.2e-18 m` 一致） |

速くなっても、FEMと比べた精度は変わりません。本 3 次フォークでは GPU 版（CUDA / Vulkan Compute / `NVIDIA/cuda-rust`）を追加していますが、含まないもの：サイズ、条件、物理の追加と、モデルの点の追加（どれも新しいFEMのデータが必要です）、WebAssembly、UnityやUnrealなどのエンジン向けのC言語の接続部。

## 論文

式の導出、係数の決め方、検証の詳細は論文にまとめています。

> るー「3Dアバター適用に向けた胸部動的FEM変位応答の非線形簡易式フィッティング」2026年12月29日（3ページ）
> [日本語版](paper/NatuPy_paper_ja.pdf) · [英語版](paper/NatuPy_paper_en.pdf)

| 論文での呼び方 | NatuPyとNatuRustでは |
|---|---|
| 個別式 | `SwayModel` の標準設定（`softness=1`、`damping=1`） |
| 新規走行入力 / 旧走行入力 | `validation/run_unseen.csv` / `run_fitted.csv` |
| 初検証・調整・追加と既評価（ダンス） | `validation/results.csv` の `unseen`・`fitted`・`development` |

論文にある、9サイズの間を補う計算（`coeff_root`）は、NatuPyにもNatuRustにも入っていません。

## 大人の体だけに

大人の体を表すモデルです。使うときに `adult=True` の指定が必要です。大人のキャラクターだけに使ってください。
これは作者からのお願いで、ライセンスに条件を足すものではありません。

## 開発

Python版のNatuPyは、比較の基準として `src/natupy/` に残しています。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install . './crates/naturust-py[numpy]' pytest mypy
python -m pytest tests
python -m pytest crates/naturust-py/tests
cargo test --locked --workspace
python tools/with_naturust.py validation/validate.py --check
```

テストでは、36組すべてを元の研究用コードの出力と比べます（差は1e-6 mm以内）。CIはLinuxとWindowsで試験します。
macOSは当面CIに入っておらず（Issue #34）、Apple M2の実機で手で確かめています。

## 作者とライセンス

本プロジェクトは以下の 3 段階の系譜からなる **3 次フォーク（GPU 演算対応版）** です：

1. **1 次（原著）**: [NatuPy](https://github.com/mino-minomushi/NatuPy) — モデル、係数、FEM のデータ、論文はるーさん（X: [@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru)）の成果です。
2. **2 次（Rust 移植）**: [NatuRust](https://github.com/takurot/NatuRust) — takurot さんによる Rust 移植です。
3. **3 次（GPU 対応版）**: [NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU) — PyRin-c による GPU 演算（CUDA / Vulkan Compute / NVIDIA `cuda-rust`）および検証 GUI の拡張フォークです。

コード、係数、FEM の変位、GPU 拡張のすべてが [MIT](LICENSE) です。
Copyright (c) 2026 るー（X: [@ru__ru__ru__ru](https://x.com/ru__ru__ru__ru)）

検証用の動きの1つは、別のMITのプロジェクトをもとにしています（[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）。
