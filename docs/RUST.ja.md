# NatuRust-GPU の使い方

[English](RUST.md) · [READMEに戻る](../README.ja.md) · [GPU 詳細ガイド](../README.gpu.ja.md)

本リポジトリ（[PyRin-c/NatuRust-GPU](https://github.com/PyRin-c/NatuRust-GPU)）は、**NatuPy（るーさん）→ NatuRust（takurot さん）→ NatuRust-GPU（PyRin-c）** の 3 次フォーク（GPU 演算対応版）です。
CPU 版の `naturust` は式も係数も NatuPy と同じまま、加えて GPU 並列計算クレート `naturust-gpu`（CUDA / Vulkan Compute `f64`）および `naturust-cuda-oxide`（NVIDIA `cuda-rust`）を提供します。

1. [変わることと、変わらないこと](#1-変わることと変わらないこと)
2. [入れ方](#2-入れ方)
3. [Python](#3-python)
4. [Rust](#4-rust)
5. [コマンド](#5-コマンド)
6. [群衆デモ](#6-群衆デモ)
7. [速さ](#7-速さ)
8. [natupy との違い](#8-natupy-との違い)
9. [GPU バックエンド](#9-gpu-バックエンド)

## 1. 変わることと、変わらないこと

- **FEM と比べた精度は変わりません。** 結果は `natupy` と 1e-9 mm 以内で一致します
  （`crates/naturust-py/tests/test_model_reference.py`）。`python tools/with_naturust.py validation/validate.py --check` は
  `validation/results.csv` と同じ値を出します。[README](../README.ja.md#限界) に書いた限界は、すべてそのまま当てはまります。
- **試験版（0.1.0）です。** 比べた相手は FEM で、人で測った値ではありません。
- **大人の体だけが対象です。** すべての入口で確認が必要です。Python では `adult=True`、Rust では `true`、コマンドでは `--adult` です。
- **公開していません。** crates.io にも PyPI にもありません。下のとおり、このリポジトリから入れます。
- **macOS は CI に入っていません。** CI は Linux と Windows で試験します。GitHub の macOS の実行環境が今は使えないためです
  （Issue #34）。macOS は Apple M2 の実機で手で確かめました。

## 2. 入れ方

Rust 1.85 以上（<https://rustup.rs>）が必要です。Python のパッケージには Python 3.9 以上も必要です。

```bash
git clone https://github.com/PyRin-c/NatuRust-GPU
cd NatuRust-GPU
python3 -m venv .venv
. .venv/bin/activate
pip install "./crates/naturust-py[numpy]"
```

最後の行で Rust のコードをコンパイルし、Python のパッケージ `naturust` を入れます。NumPy が要るのは `run()` と `VertexMap` だけです。
`[numpy]` を付けなくても、ほかの機能は動きます。

## 3. Python

### natupy と入れ替える

`naturust` は、`natupy` のすべての名前を同じ意味で持っています。import を変えれば、[USAGE.ja.md](USAGE.ja.md) のコードがそのまま動きます。

```python
import naturust as natupy

model = natupy.SwayModel(400, "sports", adult=True, side="L")
moved = model.step(1 / 60, natupy.AT_REST, arm=0.0)
print(moved["N3"])
```

今あるスクリプトを書き換えずに動かすときは、`tools/with_naturust.py` を通して起動します。

```bash
python tools/with_naturust.py examples/character.py
```

### 多くのコマをまとめて計算する：`run()`

`run(dt, drives, arms=None)` は `(N, 9)` の配列を受け取り、メートル単位の `(N, 19, 3)` の配列を返します。点の順は `POINTS` です。
値も、計算後の状態も、`step()` を N 回呼んだときと同じです。

```python
import numpy as np
from naturust import AT_REST, SwayModel

drives = np.tile(AT_REST, (600, 1))            # (N, 9): 10 s of standing still
drives[60:66, 1] -= 20.0                       # a short jolt upwards after 1 s
model = SwayModel(400, "bra", adult=True)
out = model.run(1 / 60, drives)                # (N, 19, 3), metres
print(out.shape, f"{1000 * out[:, 14, 1].min():.1f} mm")   # 14 = "N3", the tip
```

### メッシュの頂点：`VertexMap`

`VertexMap` は、19 点のずれを任意の数の頂点に配ります。`examples/character.py` の `vertex_weights()` と同じことをします。
片側に 1 つ、最初に 1 回だけ、休めの姿勢での頂点と先端の位置（ワールド座標、メートル、体は +z を向き、上は +y）から作ります。
`size` は、キャラクターの身長を 1.70 m で割った値です。

```python
from naturust import AT_REST, SwayModel, VertexMap

model = SwayModel(400, "bra", adult=True)
tip = (0.095, 1.13, 0.12)                      # left tip in the rest pose, world metres
vertices = [tip, (0.095, 1.19, 0.09), (0.06, 1.32, 0.03)]
vmap = VertexMap(vertices, tip, model.rest, size=1.60 / 1.70)
print(len(vmap), vmap.weights(0)["N3"])
moved = model.step(1 / 60, AT_REST)
offsets = vmap.apply(moved)                    # (3, 3): add to the skinned vertices
print(offsets.shape)
```

`apply(displacement, rotation=None)` には、`run()` の 1 コマも渡せます。そのコマの胸の回転を渡すと、ワールドの向きのずれが返ります。
どの点からも `reach`（既定は 5 cm。モデルの大きさでの値）より遠い頂点は 0 です。
`size` が 1 でないときは、`examples/character.py` と同じく、胸郭の位置を `size` で割ってから `drive_from_poses` に渡します。

頂点への配分は、点と点の間の表面をなめらかにするだけです。モデルの精度は上がらず、19 点の間に、モデルにない動きも増えません。

## 4. Rust

このリポジトリからライブラリを加えます。

```toml
[dependencies]
naturust = { git = "https://github.com/PyRin-c/NatuRust-GPU" }
# GPU バッチ演算を使う場合:
naturust-gpu = { git = "https://github.com/PyRin-c/NatuRust-GPU" }
```

```rust
use naturust::{Condition, Drive, Options, Point, Points, Side, SwayModel, Volume};

fn main() -> Result<(), naturust::Error> {
    let options = Options { side: Side::Left, ..Options::default() };
    let mut model = SwayModel::new(Volume::Ml400, Condition::Sports, true, options)?;

    let moved = model.step(1.0 / 60.0, &Drive::AT_REST, 0.0)?;
    println!("{:?}", moved[Point::N3]); // metres, thorax frame: (left, up, forward)

    let mut jolt = Drive::AT_REST;
    jolt.specific_force[1] -= 20.0;
    let drives = vec![jolt; 6];
    let arms = vec![0.0; drives.len()];
    let mut out = vec![Points::from([[0.0; 3]; 19]); drives.len()];
    model.run(1.0 / 60.0, &drives, &arms, &mut out)?;
    println!("{:.1} mm", 1000.0 * out[5][Point::N3][1]);
    Ok(())
}
```

- `SwayModel::new` の 3 番目の引数が、大人であることの確認です。`false` なら `Error::NotAdult` を返します。
- `step` と `run` はメモリを確保しません。`run` は、`step` をくり返し呼んだ結果とビット単位で一致し、何かを変える前にすべての入力を検査します。
- `drive_from_poses`、`arm_swing`、`VertexMap`、`VertexMapOptions` は Python と同じように働きます。
- `SwayModel` と `VertexMap` は `Send + Sync` です。ライブラリはスレッドを作りません。スレッドごとに別のモデルを持たせてください。

API とその規則の全体は [SPEC.md](SPEC.md) の 5 章にあります。

## 5. コマンド

Rust のプログラム `naturust` は、`natupy` と同じ CSV を読み書きします。

```bash
cargo build --release -p naturust-cli
target/release/naturust validation/run_unseen.csv --volume 400 --condition bra --adult -o out.csv
```

`cargo install --path crates/naturust-cli` で、`naturust` が `~/.cargo/bin` に入ります。誤りがあると `naturust: <理由>` を出し、
終了コード 2 で終わります。Python のパッケージにも同じコマンドがモジュールとしてあります。`python -m naturust` は `python -m natupy` と同じ引数を受け付けます。

## 6. 群衆デモ

1 人は、左と右の 2 つのモデルです。人どうしは触れず、影響もし合いません。

**違いを見る。** 同じ群衆を `natupy` と `naturust` で、どちらも 1 スレッドで計算し、1 つの HTML ファイル（`crowd.html`、ネットワークには接続しません）で並べて再生します。

```bash
python tools/crowd_demo.py --adult
```

オプションは `--people 200`、`--frames 60`、`-o crowd.html` です。両者の差が 1e-9 mm 以上なら、終了コード 1 で止まります。
再生は 60 fps が上限なので、見た目の差は計算時間の差より小さくなります。

**限界を測る。** `crowd.rs` は、Rust だけで群衆の時間を測ります。

```bash
cargo run --release -p naturust --example crowd -- --adult
cargo run --release -p naturust --example crowd -- --adult --find-max --threads 8
```

オプションは `--people 1000`、`--threads 1`、`--frames 120` です。`--find-max` は、1 コマの中央値が 16.7 ms に収まる最大の人数を探します。
結果は目安です。実行のたびに変わります。

## 7. 速さ

2026 年 12 月 30 日に、Apple M2（8 コア）、macOS 27.2、rustc 1.92.0、Python 3.11.2、release ビルドで測りました。
ほかのプログラムも動いていました（ロードアベレージ約 2.5）。

| | NatuPy | NatuRust |
|---|---|---|
| 1 ステップ、400 mL `none`、60 Hz | 663 µs | Rust から 2.95 µs（225 倍）、Python の `step()` で 5.33 µs、`run()` で 1 コマあたり 3.24 µs |
| 群衆の 1 人（2 モデル）、1 コマあたり | 1.36 ms | 6.19 µs（約 220 倍） |
| 60 fps の 1 コマ（16.7 ms）に収まる人数 | 約 12 人 | 1 スレッドで約 2,560 人。8 スレッドで 8,960〜11,264 人（3 回） |
| `VertexMap::apply`、10,000 頂点、回転あり | | 108 µs |

- 1 ステップ：`synthetic()` の 160 個の入力での 7 回の中央値。`tools/bench_ratio.py` の出力です。Rust の値は criterion の中央値です。
- 群衆：NatuPy は `tools/crowd_demo.py --adult`（200 人、60 コマ、1 コマの中央値 272 ms）です。NatuRust は `crowd.rs` の 1,000 人、
  1 スレッド（1 コマの中央値 6.19 ms）です。群衆は 36 のサイズと条件を順にくり返します。
- 同じデモで、Python から呼んだ `naturust` の `step()` は、200 人の 1 コマに 2.53 ms かかりました。

自分の機械で測るには、Python 3.11 で次を実行します。SPEC.md の 8.3 節が比べる版です。`tools/bench_ratio.py` は、ほかの版では
終了コード 1 で終わります。

```bash
cargo bench -p naturust-bench --bench perf
python tools/bench_ratio.py --reference
```

## 8. natupy との違い

結果は同じです。次の点は、わざと変えています（[SPEC.md](SPEC.md) の 9 章）。

- `dt` が 3600 秒を超えるとエラーです。
- 不正な姿勢（有限でない値、回転軸が決まらない、不正な `fps`）は `ValueError` です。`natupy` は、NaN や 0 を返すものと、
  `ZeroDivisionError` を出すものがあります。
- `softness` と `damping` は読み取り専用です。変えるには `tune()` を使います。`rest` は読むたびに新しい辞書を返します。
- `copy.copy` は独立したモデルを返します。pickle と継承には対応していません。
- Rust のコマンドは、標準入力の BOM を許し、`--vol` のような省略形を受け付けず、出力先を開けないときは終了コード 2 で終わります。

## 9. GPU バックエンド

本 3 次フォークでは、多数のモデルを同時にステップ実行する `naturust-gpu`（外部クレート依存ゼロ）と、NVIDIA 公式 `NVIDIA/cuda-rust` (`cuda-oxide`) 向けの `naturust-cuda-oxide` を追加しています。

- **`Backend::Cuda`** (`feature = "cuda"`): `nvcc` でビルド時にコンパイルした `f64` PTX を CUDA Driver API から実行（CUDA 12.8+）
- **`Backend::Vulkan`** (`feature = "vulkan"`): `glslc` でビルド時にコンパイルした `f64` SPIR-V (`GL_ARB_gpu_shader_fp64`) をネイティブ Vulkan 1.3/1.4 Compute で実行（Vulkan SDK 1.3/1.4+、`shaderFloat64` 対応 GPU）
- **`Backend::Cpu`**: 純 Rust `kernel_core` 参照実装（CPU `SwayModel` とビット一致）
- **`crates/naturust-cuda-oxide`**: NVIDIA 公式 [`NVIDIA/cuda-rust`](https://github.com/NVIDIA/cuda-rust) の `#[cuda_module]` / `#[kernel]` で `kernel_core` をそのまま GPU コンパイル

```rust
use naturust::{Condition, Drive, Options, Points, Side, Volume};
use naturust_gpu::{Backend, GpuBatch, ModelSpec};

let specs = vec![
    ModelSpec::new(Volume::Ml400, Condition::Bra, Options { side: Side::Left, ..Default::default() }),
    ModelSpec::new(Volume::Ml400, Condition::Bra, Options { side: Side::Right, ..Default::default() }),
];
let mut batch = GpuBatch::new(Backend::Auto, &specs, true)?;
let drives = vec![Drive::AT_REST; specs.len()];
let arms = vec![0.0; specs.len()];
let mut out = vec![Points::default(); specs.len()];
batch.step(1.0 / 60.0, &drives, &arms, &mut out)?;
```

群衆ベンチマークとインタラクティブ検証 GUI の起動方法、RTX 5080 実測値、`cuda-oxide` の Windows セットアップ手順は **[README.gpu.ja.md](../README.gpu.ja.md)** を参照してください。
