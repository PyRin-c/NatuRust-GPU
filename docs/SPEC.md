# NatuRust 機能仕様書

NatuPy 0.1.0 の計算を Rust に移植し、数値を変えずに高速化するための仕様です。19 点の変位をメッシュの頂点に配分する補間機能も含みます。
計算式の説明は [MODEL.md](MODEL.md)、利用方法の説明は [USAGE.ja.md](USAGE.ja.md) にあります。
この文書は、移植で守る挙動、公開 API、受け入れ基準を定めます。

基準となる実装は、コミット `dfc65a6` の `src/natupy/` です。この文書は、それを「参照実装」と呼びます。
この文書と参照実装が食い違うときは、[9 章](#9-参照実装と意図的に変える点)に書いた項目を除き、参照実装が正です。

## 1. 目的と範囲

### 1.1 作るもの

| 成果物 | 内容 |
|---|---|
| `naturust` crate | 計算の本体と、頂点への補間。Rust のライブラリ |
| `naturust-cli` crate | CSV を入出力する実行ファイル `naturust` |
| `naturust` Python パッケージ | 本体を PyO3 で包んだ拡張モジュール。`natupy` と同じ名前の API に、一括計算の `run()` と、補間の `VertexMap` を加える |
| 群衆デモ | 複数人を同時に計算し、Python と Rust の速さの差を目で見て比べる道具([11 章](#11-群衆デモ)) |

`src/natupy/` は変更しません。数値を照合する相手として残し、上流リポジトリの更新も取り込めるようにするためです。
Python パッケージの名前を `naturust` とするのは、同じ環境に `natupy` と並べて入れるためです。

### 1.2 作らないもの

- 計算式、係数、対応するサイズと条件の変更
- 参照実装にない物理(サイズの補間、接触、腕上げなど)
- `f32` 版、GPU 版、`no_std` 対応、C ABI、WebAssembly
- FEM ソルバー
- モデルの出力点(19 点)と内部の自由度(5)の追加。どちらも追加の FEM データと係数の当てはめが必要です。
- 頂点のスキニング、メッシュファイルの読み書き、頂点ごとの重みの手動編集
- crates.io と PyPI への公開作業。公開できる形にするところまでを範囲とします。

### 1.3 維持する制約

- 成人の身体だけを対象とします。すべての入口で、成人であることの明示を必須とします。
- MIT ライセンスと著作権表示を、crate と wheel に含めます。cargo も maturin も crate の外のファイルを含められないので、`LICENSE` と
  `THIRD_PARTY_NOTICES.md` の複製を 3 つの crate に置きます。CI で、リポジトリ直下のファイルとの一致を `cmp` で確かめます。
- 実験段階であること、FEM とだけ比較し人体の実測とは比較していないことを、README に書きます。

## 2. 現状の実測

Apple M2、macOS、rustc 1.92.0 で測りました。Rust の値は、この仕様を書くために作った試作の値です。
試作はリポジトリに含めません。入力は `tests/motion.py` の `synthetic()` です。

| 1 ステップの時間(7 回の中央値) | Python 3.14 | Rust 試作 | 比 |
|---|---|---|---|
| 400 mL `none`、60 Hz | 622 µs | 2.84 µs | 219 倍 |
| 400 mL `bra`、60 Hz | 710 µs | 3.82 µs | 186 倍 |
| 743.54 mL `none`、60 Hz | 612 µs | 2.82 µs | 217 倍 |
| 400 mL `none`、120 Hz | 467 µs | 2.17 µs | 215 倍 |

400 mL `none`、60 Hz での Rust の内訳は、動力学 1.60 µs(9 副ステップ)、読み出し 0.22 µs、履歴補正 1.03 µs です。

試作から、設計に効く事実が 3 つ分かりました。

1. **参照実装との差は、丸め誤差の範囲に収まります。** 36 ケース x 160 ステップ x 57 値の全 328,320 値が、Python 3.6、3.8、3.11 の
   結果と一致しました。3.14 との差は最大 7e-14 mm でした。
   8.1 節の激しい入力では、3.11 と 3.14 の参照実装どうしでも最大 1.4e-10 mm 違います。
2. **ビット単位の一致は、一般には保証できません。** 理由は 3 つあります。
   - Python の `x ** 2` は libm の `pow` を呼び、約 0.1% の入力で `x * x` と末尾のビットが違います。激しい入力では、246,240 値中 139 値が
     違いました。不規則な `dt` なども含め、差は最大 4e-14 mm でした。
   - Python 3.12 から、`sum()` が浮動小数点の補償加算をします。
   - `exp` などの末尾のビットは、OS の libm によって違います。
   このため、合格の基準には 1e-9 mm の許容差を使います。
3. **履歴補正の行列積は、列順に計算すると速くなります。** 57 x 196 の行列積は、行ごとの内積で 5.5 µs、列順の積和で 0.84 µs でした。
   列順でも、出力ごとの加算の順序は参照実装と同じです。

試作を Python 3.11 と比べても、参照実装は 660 µs で、比はほぼ同じです。

Python から呼ぶと、戻り値の辞書を作る費用などが 1 回あたり約 2.6 µs 加わります(最小の拡張モジュールで測定)。
この費用は計算本体と同程度なので、一括計算の `run()` を用意します。

頂点への補間も試作しました。10,000 頂点(1 頂点あたり平均 10.9 点の重み)で、適用は中央値 約 130 µs(201 回)、
重みの作成は約 2 ms です。ほかの処理と同時に動かすと、中央値が 261 µs になることもありました。

サイズ、条件、開始位置を変えた複数人(左右 1 組で 1 人)を、60 Hz で 1 フレームずつ計算した時間です。M2(8 コア)で、ほかの処理も動いている状態で
測りました。60 フレームの中央値です(Python は 30 フレーム)。

| 人数 | Python 3.11 | Rust、1 スレッド | Rust、8 スレッド |
|---|---|---|---|
| 20 | 28 ms | 測定なし | 測定なし |
| 100 | 138 ms | 0.65 ms | 0.55 ms |
| 1,000 | 測定なし | 6.5 ms | 4.5 ms |
| 3,000 | 測定なし | 22.7 ms | 6.9 ms |
| 10,000 | 測定なし | 65.8 ms | 19.4 ms |

1 フレームの持ち時間 16.7 ms に収まる人数は、Python で約 12 人、Rust の 1 スレッドで約 2,500 人です。

## 3. 構成

```
Cargo.toml                       workspace
crates/naturust/                 計算の本体。実行時の依存 crate なし
  data/coefficients.bin          36 ケースの係数
  src/{lib,types,error,coefficients,math,dynamics,history,readout,readout400,model,drive,vertex_map}.rs
  tests/                         参照値との照合、ヒープ確保の計測
  benches/                       criterion
  examples/crowd.rs              Rust だけの群衆デモ
crates/naturust-cli/             実行ファイル naturust
crates/naturust-py/              PyO3 拡張。pyproject.toml、python/naturust/、tests/ を含む
tools/pack_coefficients.py       JSON から coefficients.bin を作る(標準ライブラリだけを使う)
tools/with_naturust.py           natupy を naturust に差し替えて既存スクリプトを実行する
tools/check_tuning.py            tuning.csv を naturust で再計算して照合する
tools/bench_ratio.py             参照実装と naturust の速度の比を測る
tools/crowd_demo.py              群衆デモ。結果を 1 つの HTML に書き出す
src/natupy/                      参照実装。変更しない
```

- MSRV は 1.85、edition は 2021 とします。PyO3 0.30 の MSRV が 1.85 だからです。
- `naturust` crate は `#![forbid(unsafe_code)]` とします。
- `Cargo.lock` をコミットします。
- release プロファイルは `lto = "fat"`、`codegen-units = 1`、`panic = "unwind"`、`strip = false` とします。`unwind` は、PyO3 が panic を Python の例外に変えるために必要です。
  `strip = false` は、macOS で拡張モジュールを読み込むために必要です。既定の strip を通すと、numpy crate を含む拡張モジュールが
  `mis-aligned LINKEDIT string pool` で読み込めません(rustc 1.92.0)。`lto` の値を変えても直りません。
- `naturust` crate は、`tests/` と `benches/` をパッケージから除きます。リポジトリ直下の検証データを参照するためです。

`naturust-py` の設定は次のとおりです。

- 依存は `pyo3 = { version = "0.30", features = ["abi3-py39"] }` と `numpy = "0.30"` です。CPython 3.9 以降を、OS ごとに 1 つの wheel で支えます。
- `extension-module` feature を使いません。`cargo test` のリンクを壊すためです。`maturin>=1.9.4,<2` が、必要な環境変数を設定します。
- `[lib]` は `name = "_naturust"`、`crate-type = ["cdylib"]` です。`[tool.maturin]` は `python-source = "python"`、`module-name = "naturust._naturust"` です。

### 3.1 係数ファイル

`tools/pack_coefficients.py` が `src/natupy/data/*.json` を `coefficients.bin` に変換し、結果をコミットします。
`--check` を付けると、コミット済みのファイルと一致しなければ終了コード 1 を返します。

- 先頭は 4 バイトの `NATR`、`u32` の形式番号 1、`u32` のケース数 36 です。その後に各ケースの `f64` 値が続きます。すべてリトルエンディアンです。
- ケースの順は `VOLUMES_ML` x `CONDITIONS`(条件が内側)です。各ケースの長さは、ケースから一意に決まります。
- ケース内の順は次のとおりです。
  1. `center`、`force`、`spin`、`spin_squared`、`arm`、`stiffness`、`damping`
  2. 12 本の `straps`。それぞれ `direction`、`slack`、`damping` の順
  3. `corner`、`stop.radius`、`stop.stiffness`、`bend_limit`
  4. 19 点の `rest`、19 点の `limit`、`weights`。点は `POINTS` の順
  5. `cap_mm`、`history.weights`
  6. 400 mL `bra` だけ: `tau`、`level`、`arm_weight`、`memory_weights`、`vertical`、`vertical_level`、`state_weights`、`vertical_soften`
- 出力 57 値への重み行列(`weights`、`history.weights`、`memory_weights`、`state_weights`)は列順に並べます。ほかの行列は行順です。
- 変換は、JSON の数値を `f64` として読んだビットを保ちます。
- 変換ツールは、配列の形が次の表と違うとき、または有限でない値があるときに失敗します。

| 項目 | 形 |
|---|---|
| `center`、`arm` | 3、5 |
| `force`、`spin` | 5 x 3 |
| `spin_squared` | 5 x 6 |
| `stiffness`、`damping` | 5 x 5 |
| `straps` | 12 本。`direction` 5、`slack` 1、`damping` 1 |
| `rest`、`limit` | 19 x 3、19 |
| `weights` | 57 x 31(743.54 mL は 57 x 21) |
| `history.weights` | 57 x 196 |
| `tau`、`vertical` | 3、19 |
| `memory_weights`、`state_weights` | 57 x 26、57 x 28 |

- `readout400.kind`、`volume_ml`、`condition` は計算に使わないので、格納しません。

本体は `include_bytes!` でファイルを埋め込みます。ケースごとに、最初に使うときに 1 回だけ復号し、以後は共有します。
全体の大きさは約 3.8 MB です。

## 4. 計算の仕様

すべて `f64` で計算します。

### 4.1 数値の規則

- 和は 0.0 から始め、参照実装と同じ順序で左から足します。補償加算をしません。
- 式の括弧と演算の順序を参照実装に合わせます。`hinge` は `hypot` ではなく `sqrt(x*x + w*w)` です。
- 2 乗は `x * x` で計算します。参照実装が `x ** 2` と書いた所も同じです。
- FMA への置き換え(`mul_add`)と、fast-math に当たる機能を使いません。
- `exp`、`exp_m1`、`atan2` は標準ライブラリを使います。

### 4.2 `step(dt, drive, arm)` の順序

1. 入力を検査します([5.3 節](#53-入力の検査))。不正なら状態を変えずにエラーを返します。
2. `side` が R なら、入力を鏡映します。`drive` の 0、4、5、7、8 番と `arm` の符号を反転します。
3. 2 回目以降の呼び出しなら、動力学を `dt` だけ進めます。743.54 mL 以外では、続けて力の遅れ(15 ms)を更新します。
4. 今回の入力を「前回の入力」として保存します。
5. 状態から 57 値を読み出します。
6. 400 mL `bra` だけ、追加の読み出しを適用します。
7. 履歴補正を求め、各値を ±`cap_mm` に制限し、0.001 倍して足します。
8. `side` が R なら、出力の x の符号を反転します。

初回の呼び出しでは、動力学と力の遅れを進めません。履歴補正と追加の読み出しは、初回の入力がずっと続いていた状態で始めます。
そのため、初回の入力が静止と違えば、初回の出力は 0 とは限りません。力の遅れの初期値は 0 です。

### 4.3 動力学

- 状態は `z`(5)と `v`(5)で、初期値は 0 です。
- 副ステップ数は `n = max(1, ceil(dt / 0.002 - 1e-9))`、幅は `h = dt / n` です。
- 副ステップ `i` の入力は、前回と今回の入力を `(i + 0.5) / n` で線形補間した値です。
- 各副ステップの式は `_Dynamics._substep` のとおりです。12 本のストラップの減衰を行列 `m` に加え、半陰的に解きます。
- 5 x 5 の連立方程式は、ピボット選択なしのガウス消去で解きます。
- `|z| > stop.radius` のときだけ、戻す力を加えます。
- `softness` = s は `stiffness` を s で割り、ストラップの `direction` に `1 / sqrt(s)` を掛けます。`damping` は `damping` 行列とストラップの減衰に掛けます。
  ストラップの `slack` と、`-slack` から求める初期張力は変えません。

### 4.4 読み出し

特徴量は 31 個です。743.54 mL は先頭の 21 個だけを使います。

| 番号 | 特徴量 |
|---|---|
| 0 から 4 | `z` |
| 5 | `p` |
| 6 から 20 | 制限した `z` の積 `q_i q_j`(i ≤ j、i が外側) |
| 21、22 | `p * abs(p)`、`p * p` |
| 23 から 27 | 0.9 で制限した `v` |
| 28 から 30 | 23 で制限した、遅れを通した力 |

点ごとに変位の大きさが `limit` を超えたら、参照実装の `_read` の式で滑らかに縮めます。

### 4.5 履歴補正

- `_History.features` の順に 49 個の特徴量を作ります。
- 18、75、240 ms の 1 次遅れと、30 ms の 1 次遅れ 3 段の最終段を並べ、196 個にします。
- 3 段の遅れでは、各段の入力の始点に、前段の更新前の値を使います。

### 4.6 400 mL `bra` の追加項

`_Readout400Bra.step` のとおりです。`memory_weights` の特徴量は 26 個、`state_weights` は 28 個です。
縦方向の置き換えは、`memory_weights` を足した後の値と、足す前の値の両方を使います。

### 4.7 入力の作成

- `drive_from_poses` は、位置を 3 次スプラインの 2 階微分で加速度に、回転行列を相対回転ベクトルで角速度と角加速度にします。
- `loop` では、前後に 12 フレームずつ周期的に延ばして計算し、中央を返します。フレーム数が 12 未満でも同じ規則です。
- `arm_swing` は、角度の差を 62 で割り、-1 から 1 に制限します。差が NaN なら、参照実装と同じく 1.0 を返します。`clamp` は NaN を返すので使えません。

### 4.8 頂点への補間

19 点の変位を、任意の数の頂点に配分します。基準は、コミット `dfc65a6` の `examples/character.py` にある `vertex_weights()` と、`main()` の適用の式です。
補間は 19 点の間を滑らかにつなぐだけです。モデルの精度は上がらず、19 点の間の細かな動きも増えません。README と API の説明に、このことを書きます。

**重み。** 頂点ごとに 1 回だけ計算します。頂点 `v` とその側の先端 `tip` は、休めの姿勢でのワールド座標です。体は +z を向き、上は +y です。

1. `local = (v - tip) / size + rest[N3]` とし、19 点の `rest` との距離 `d_k` を求めます。
2. `g_k = exp(-0.5 * (d_k / spread)^2)`、`q = max(0, 1 - min(d_k) / reach)`、`fade = q * q * (3 - 2 * q)` とします。
3. `w_k = fade * g_k / sum(g)` とします。`sum(g)` が 0 なら 1 で割ります。
4. `w_k` が 1e-4 以下のものを捨てます。残りを正規化し直しません。

**適用。** 毎フレーム、`size * sum(w_k * 変位_k)` を求めます。回転行列を渡したときは、それを掛けてワールドの向きに変えます。
結果は、スキニング後の頂点の位置に足す変位です。`reach` の外の頂点は 0 です。

`size` は、体の身長を 1.70 m で割った値です。`size` が 1 でないときは、胸郭の位置を `size` で割ってから `drive_from_poses` に渡します。
API の説明にも、このことを書きます。

## 5. Rust API

### 5.1 型

```rust
pub const GRAVITY: f64 = 9.80665;
pub const MAX_VOLUME_ML: f64 = 984.55;
pub const VOLUMES_ML: [f64; 9];
pub const SOFTNESS_RANGE: RangeInclusive<f64>;  // 1.0..=2.0
pub const DAMPING_RANGE: RangeInclusive<f64>;   // 0.25..=1.0

pub enum Volume { Ml100, Ml200, Ml300, Ml400, Ml534_21, Ml635_07, Ml743_54, Ml859_93, Ml984_55 }
pub enum Condition { None, Bra, Sports, Bikini }
pub enum Side { Left, Right }
pub enum Point { T1, T2, U1, /* POINTS の順に 19 個 */ B3 }

pub struct Drive {
    pub specific_force: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub angular_acceleration: [f64; 3],
}
impl Drive { pub const AT_REST: Drive; }

pub struct Points([[f64; 3]; 19]);  // Index<Point>、as_array()、iter()
```

- `Volume` は `TryFrom<f64>` を実装します。一覧の値と完全に等しい `f64` だけを受け付けます。
- `Condition` は `FromStr` を実装します。英語名と、参照実装の別名(なし、ブラ、スポブラ、ビキニ)を受け付けます。

### 5.2 モデルと関数

```rust
pub struct Options { pub side: Side, pub softness: f64, pub damping: f64 }  // Default は Left、1.0、1.0

impl SwayModel {
    pub fn new(volume: Volume, condition: Condition, adult: bool, options: Options) -> Result<Self, Error>;
    pub fn step(&mut self, dt: f64, drive: &Drive, arm: f64) -> Result<Points, Error>;
    pub fn run(&mut self, dt: f64, drives: &[Drive], arms: &[f64], out: &mut [Points]) -> Result<(), Error>;
    pub fn tune(&mut self, softness: Option<f64>, damping: Option<f64>) -> Result<(), Error>;
    pub fn reset(&mut self);
    pub fn rest(&self) -> &Points;
    pub fn positions(&self, displacement: &Points) -> Points;
    // volume()、condition()、side()、softness()、damping()
}

pub fn drive_from_poses(positions: &[[f64; 3]], rotations: &[[[f64; 3]; 3]], fps: f64, looped: bool)
    -> Result<Vec<Drive>, Error>;
pub fn arm_swing(left_deg: f64, right_deg: f64) -> f64;

pub struct VertexMapOptions { pub size: f64, pub spread: f64, pub reach: f64 }  // Default は 1.0、0.022、0.05

impl VertexMap {
    pub fn new(vertices: &[[f64; 3]], tip: [f64; 3], rest: &Points, options: VertexMapOptions) -> Result<Self, Error>;
    pub fn len(&self) -> usize;                                       // 頂点の数。is_empty() も持つ
    pub fn weights(&self, vertex: usize) -> impl Iterator<Item = (Point, f64)> + '_;
    pub fn apply(&self, displacement: &Points, rotation: Option<&[[f64; 3]; 3]>, out: &mut [[f64; 3]]) -> Result<(), Error>;
}
```

- `SwayModel` は `Clone + Send + Sync` です。複製は、以後の状態を元と共有しません。
- `step` と `run` は、ヒープを確保しません。最初の復号は `new` の中で終えます。
- `run` は、同じ `dt` で `step` を順に呼んだ結果とビット単位で一致します。前回の続きから計算します。
- `run` は、計算の前にすべての入力を検査します。1 つでも不正なら、状態も `out` も変えません。
- `rest` は、`side` が R なら x の符号を反転した値です。`positions` は、この `rest` に変位を足します。
- `tune` は、指定しなかった値を保ちます。どちらかが範囲外なら、両方とも変えません。動きの途中でも使えます。
- `reset` は、`softness` と `damping` を保ったまま、作った直後の状態に戻します。
- 回転行列の添字は `[行][列]` です。列が、体の左、上、前の軸を表します。
- `VertexMap` は作成後に変わらず、`Clone + Send + Sync` です。片側に 1 つ作ります。右側には、右のモデルの `rest` と右の先端を渡します。
- `VertexMap` の重みは、0 でないものだけを連続した配列に持ちます。`apply` はヒープを確保しません。
- `weights` は、範囲外の番号で panic します。
- 並列化の機能は持ちません。左右や複数の体は、インスタンスごとに独立なので、呼び出し側がスレッドに分けます。

### 5.3 入力の検査

`Error` は `#[non_exhaustive]` の列挙型で、`std::error::Error` を実装します。

| 条件 | エラー |
|---|---|
| `adult` が `false` | `NotAdult` |
| 一覧にない体積、条件 | `UnknownVolume`、`UnknownCondition` |
| `softness`、`damping` が範囲外または NaN | `OutOfRange` |
| `dt` が正の有限値でない、`drive` か `arm` が有限でない | `InvalidStep` |
| `dt > 3600` | `InvalidStep` |
| `abs(arm) > 1.00001` | `ArmOutOfRange` |
| `run` の `drives`、`arms`、`out` の長さが違う | `LengthMismatch` |
| `VertexMap` の `size`、`spread`、`reach` が正の有限値でない、頂点、`tip`、`rest` が有限でない | `InvalidVertexMap` |
| `apply` の `out` の長さが頂点の数と違う | `LengthMismatch` |
| 姿勢が 3 フレーム未満、位置と回転の数が違う、位置か回転に有限でない値がある | `InvalidPoses` |
| 隣り合うフレームの回転軸が決まらない(`sine == 0` かつ `angle >= 1e-6`)。回転の差がちょうど 180 度のときと、0 の行列で起きる | `InvalidPoses` |
| `fps` が正の有限値でない、`(1 / fps)^2` が 0 か無限大になる | `InvalidPoses` |

`run` の入力が不正なときは、最初の不正なフレームの番号をエラーに含めます。
有限でも極端に大きい入力(例: 1e200)では、内部であふれて出力が NaN になることがあります。このとき panic せず、NaN を返します。
`reset` を呼ぶと元に戻ります。

## 6. Python API

### 6.1 `natupy` と同じ部分

`naturust` は、`natupy.__all__` のすべての名前を同じ意味で公開します。`import natupy` を `import naturust as natupy` に変えれば、
[USAGE.ja.md](USAGE.ja.md) と `examples/` のコードがそのまま動きます。

- `step()` は `{点の名前: (x, y, z)}` の辞書を返します。順序は `POINTS` の順です。
- `drive` には、9 個の値を持つ任意の反復可能オブジェクトを渡せます。各値を `float()` と同じ規則で変換します。`float` だけの `list` と `tuple` には高速な経路を設けます。
- `adult` は `True` そのものだけを受け付けます。`1` は `NotAdultError` です。
- `volume_ml` は、一覧の値と `==` で等しい数を受け付けます。`400` は使えます。`"400"` は `ValueError` です。
- 上の規則は PyO3 の型付き引数では表せません。`&Bound<PyAny>` で受け取って検査します。
- `NotAdultError` は `ValueError` の子クラスです。値の誤りは `ValueError` かその子クラス、`float(None)` のような型の誤りは `TypeError` です。
- 例外の文は、参照実装に同じ検査があるものでは、参照実装の文と同じにします。
- `step()` では GIL を解放しません。
- `rest`、`volume_ml`、`condition`、`side`、`softness`、`damping` を読めます。
- `copy.copy` と `copy.deepcopy` は、状態を含む独立した複製を返します。
- `python -m naturust` は、参照実装の `__main__.py` を移植したものです。引数、出力、終了コードは同じで、表示する名前だけを `naturust` に変えます。
  計算結果に NaN か無限大があれば、Rust の CLI と同じく、理由を出して終了コード 2 を返します。
  `naturust.__main__` は `COLUMNS` と `main(argv)` を公開します。
- wheel にはコマンド `naturust` を入れません。Rust の実行ファイルと名前が重なるためです。

### 6.2 一括計算

```python
SwayModel.run(dt, drives, arms=None) -> numpy.ndarray   # (N, 19, 3)、float64、メートル
```

- `drives` は `(N, 9)`、`arms` は `(N,)` の配列か、それに変換できるものです。`arms` を省くと、すべて 0 とします。
- 値と状態は、`step()` を N 回呼んだときと同じです。点の順は `POINTS` です。`N = 0` は、空の配列を返します。
- 形の誤りと不正な値は `ValueError` です。状態は変わりません。
- `numpy.asarray(x, dtype=float64)` で変換します。リスト、`float32`、連続でない配列も渡せます。
- 計算中は GIL を解放します。解放の前に入力を Rust 側へ複写し、別のスレッドの書き換えと競合しないようにします。
- 計算中のインスタンスを別のスレッドから使うと `RuntimeError` です。属性の読み取りも同じです。
- NumPy は `naturust[numpy]` で入る任意の依存です。`run()` 以外は NumPy なしで動きます。
- `run()` は、numpy crate を使う前に `numpy` を import し、なければ `ImportError` にします。確認を省くと、numpy crate が panic します。

### 6.3 頂点への補間

```python
VertexMap(vertices, tip, rest, *, size=1.0, spread=0.022, reach=0.05)
VertexMap.apply(displacement, rotation=None) -> numpy.ndarray   # (V, 3)、float64、メートル
VertexMap.weights(vertex) -> dict[str, float]
```

- `vertices` は `(V, 3)` の配列か、それに変換できるものです。`rest` は `model.rest` です。
- `displacement` には、`step()` が返す辞書か、`run()` が返す配列の 1 フレーム(`(19, 3)`)を渡します。
- `len(vertex_map)` は頂点の数です。`V = 0` も受け付けます。
- 形の誤りと、5.3 節の値の誤りは `ValueError` です。`weights` の範囲外の番号は `IndexError` です。負の番号は受け付けません。
- `VertexMap` には NumPy が必要です。変換の規則と、NumPy がないときの例外は `run()` と同じです。
- 長さ 0 の列(形が `(0,)`)は、`run()` の `drives` でも `vertices` でも、0 行として受け付けます。
- `displacement` の辞書に 19 点のどれかがなければ `ValueError` です。余分な名前は無視します。
- `apply` は、変位と回転が有限かどうかを検査しません。NaN はそのまま結果に出ます。
- `apply` は計算中に GIL を解放します。`VertexMap` は、複数のスレッドから同時に使えます。

型情報として `py.typed` と `.pyi` を含めます。

## 7. コマンドライン(Rust)

```
naturust <INPUT|-> --volume <ML> [--condition none|bra|sports|bikini] [--side L|R]
         [--softness X] [--damping X] --adult [-o <OUTPUT|->]
```

**入力。**
- UTF-8 の CSV です。ファイルでも標準入力でも、先頭の BOM を許します。ヘッダーに `t,fx,fy,fz,wx,wy,wz,ax,ay,az,p` の全列が必要です。
- 列の順は自由で、余分な列を無視します。値の前後の空白を許します。
- 長さ 0 の行を無視します。ヘッダーより長い行の余分な値は無視し、必要な列が足りない行はエラーです。
- `--condition` は英語名だけを受け付けます。
- データは 2 行以上必要です。
- 最初の行の `dt` は 2 行目と 1 行目の `t` の差、以後は直前の行との差です。`t` が増えない行はエラーです。

**出力。**
- ヘッダーは `t,T1_x_mm,T1_y_mm,...,B3_z_mm` の 58 列、改行は LF です。
- `t` は Python の `.9g` と同じ書式、変位はミリメートルで小数点以下 6 桁です。
- ヘッダーと `t` の列は `python -m natupy` と文字列として一致し、変位を数値として読んだ差は 1.5e-6 mm 以下です。変位の文字列は、丸めの境目と 0 の符号で違うことがあります。

**失敗。**
- 引数、入力、計算、出力の誤りは、標準エラーに `naturust: <理由>` を出し、終了コード 2 を返します。引数の解析の誤りだけは、clap の書式で出します。
- 計算結果に NaN か無限大があれば、計算の誤りとします。
- すべての計算が終わってから出力を開きます。計算に失敗したとき、出力ファイルを作らず、既存のファイルも変えません。
- 出力先のパイプが閉じたときは、panic せず、何も出さずに終了コード 0 で終了します。

## 8. 受け入れ基準

### 8.1 数値

| ID | 基準 |
|---|---|
| N1 | `tests/golden.json` の 36 ケースとの差が 1e-6 mm 未満 |
| N2 | 参照実装との差が 1e-9 mm 未満。下の 4 種類の入力を、36 ケースすべてで比べる |
| N3 | `validation/results.csv` の 52 行を再計算した差が 0.0011 以下。C2 で確かめる |
| N4 | `tools/check_tuning.py` が `validation/tuning.csv` の 288 行を再計算し、`tip_range_mm` と `seconds_until_below_1mm` の差が 0.011 以下 |
| N5 | `drive_from_poses` と `arm_swing` の、参照実装との差が 1e-9 未満。ループあり、なし、12 フレーム未満のループを含む |
| N6 | 右側の出力と `rest` が、入力を鏡映した左側の結果の鏡映と一致 |
| N7 | `run` と `step` の繰り返しがビット単位で一致 |

補間の基準は次のとおりです。

| ID | 基準 |
|---|---|
| V1 | 重みの、`vertex_weights()` との差が 1e-12 未満。左右、`size` が 1 以外、`reach` の内と外、19 点と同じ位置の頂点を含む 1,000 頂点以上で比べる |
| V2 | `apply` の、`character.py` の式との差が 1e-9 mm 未満。回転ありとなしを含む |
| V3 | `rest`、頂点、`tip`、変位を左右で鏡映すると、`apply` の結果も鏡映になる。回転ありでは、回転行列 `R` も `M R M`(`M = diag(-1, 1, 1)`)に変える |

N2 の入力は次の 4 種類です。1 だけでは、`stop`、`limit`、`softness`、`damping`、右側の処理を壊しても検出できません。

1. `synthetic()`、160 ステップ、標準設定
2. `test_violent_input_stays_bounded` と同じ 120 ステップ、`softness=2`、`damping=0.25`
3. `run_unseen.csv` の 1 周、`softness=1.5`、`damping=0.5`、右側
4. 不規則な `dt` の `synthetic()`。途中で `tune` と `reset` を挟む。`dt` には、`t = i / 100`(i = 1000 から 1200)の隣り合う差を含める。
   4.3 節の `- 1e-9` を落とすと副ステップ数が変わる値である

N2、N5、V1、V2 は `crates/naturust-py/tests/` の Python のテストで、`natupy` と `naturust` を同じプロセスで動かして比べます。Python の版は問いません。
`cargo test` では N1、N6、N7、V3 を確かめます。

### 8.2 互換性

| ID | 基準 |
|---|---|
| C1 | `tools/with_naturust.py` で `natupy` を差し替え、`tests/test_model.py` を変更せずに全件成功 |
| C2 | 同じ方法で `validation/validate.py --check` が成功 |
| C3 | Rust の CLI と `python -m natupy` の出力が、`validation/run_unseen.csv` と `dance.csv` で 7 章の条件どおりに一致。`.9g` の書式は、Python で作った 10,000 個以上の値と文字列の組でも確かめる |
| C4 | Linux では CPython 3.9、3.13、3.14、Windows では CPython 3.13、3.14 で、OS ごとに同じ配布用 wheel がバインディングのテストと C1、C2、NumPy なしでの C6 に成功 |
| C5 | 5.3 節の表の各行と 9 章の各行を、1 つ以上のテストで確かめる。`run` は、途中のフレームが不正なとき、状態も `out` も変わらないことを含む |
| C6 | `copy.copy` と `copy.deepcopy` の独立、計算中の別スレッドからの利用が `RuntimeError` になること、NumPy のない環境で `import naturust` と `step()` が動き、`run()` と `VertexMap` が `ImportError` になることを確かめる |
| C7 | Rust の CLI で、BOM 付きの標準入力、長さ 0 の行、長い行、短い行、増えない `t`、NaN になる入力、開けない出力先、閉じたパイプを確かめる。計算に失敗したとき、既存の出力ファイルが変わらないことを含む |

`tools/with_naturust.py` は、`natupy`、`natupy.model`、`natupy.drive`、`natupy.__main__` を差し替えます。`validate.py` と pytest の設定は
`src/` を検索パスに加えるので、差し替えが外れると参照実装どうしの比較になり、壊れた移植でも合格します。これを防ぐため、実行の前後に
`natupy.SwayModel` が `naturust.SwayModel` そのものであることを確かめ、違えば失敗させます。

差し替えは `multiprocessing` の子プロセスに伝わりません。`validation/tuning.py` を差し替えて実行してはいけません。`tools/check_tuning.py` は、
`naturust` を直接 import し、1 つのプロセスで計算します。

### 8.3 性能

測定条件は 400 mL `none`、release ビルドです。`synthetic(i / 120)` の 160 個を繰り返し、`dt = 1/60` を渡します。
比は、同じ機械の Python 3.11 で動かした参照実装の時間を、対象の時間で割った値です。

| ID | 対象 | 基準(Apple M2) | CI で失敗とする値 |
|---|---|---|---|
| P1 | Rust の `step` | 1 ステップ 4 µs 以下、かつ 150 倍以上 | 50 倍未満 |
| P2 | Python の `step()` | 80 倍以上 | 25 倍未満 |
| P3 | Python の `run()`、N = 10,000 | 1 フレームあたり、P1 の実測の 1.2 倍以下 | 50 倍未満 |
| P4 | `step`、`run`、`apply` のヒープ確保(Rust) | 0 回 | 1 回以上 |
| P5 | Rust の `VertexMap::apply`、回転あり。19 点のどれかから標準偏差 12 mm の正規分布でずらした 10,000 頂点(乱数の種は固定) | 500 µs 以下 | 2,000 µs 超過 |
| P6 | `crates/naturust/examples/crowd.rs` と同じ群衆、1,000 人、1 スレッド、1 フレームの中央値。criterion で測る | 10 ms 以下 | 50 ms 超過 |

`tools/bench_ratio.py` が、参照実装、`step()`、`run()` を測り、Rust の `step` の値を criterion の出力から読んで、比を出します。
P5 と P6 の時間も同じ出力から読みます。既定では CI の値、`--reference` を付けると M2 の基準と比べ、P1、P2、P3、P5、P6 のどれかが
満たさなければ終了コード 1 を返します。
P4 は、確保の回数を数える `#[global_allocator]` を使う統合テストで確かめます。

CI の機械は時間が揺れるので、CI では大きな後退だけを検出します。M2 の基準は、開発機で測って PR に記録します。

### 8.4 品質

- `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test`、`cargo doc` が警告なしで成功します。
- CI は Linux x86-64、macOS arm64、Windows x86-64 でテストします。Python 3.9 のジョブは `ubuntu-24.04` を使います。
  GitHub の macOS ランナーが割り当てられないため、当面は macOS を CI から外し、マージの前に macOS の実機で確認します（Issue #34 で戻します）。
- MSRV は `cargo +1.85 build --locked -p naturust -p naturust-cli` で確かめます。
- `cargo package -p naturust -p naturust-cli` が成功します。wheel に、ライセンスの 2 ファイルが入っています。
- チェックアウトの外に作った仮想環境に sdist をインストールし、`import naturust` と `SwayModel.step()` が成功します。
- 参照実装の Python CI は独立して実行します。`naturust` の Python のテストは配布用 wheel のジョブで実行します。
- `cargo llvm-cov -p naturust --fail-under-lines 80` が成功します。
- `test_violent_input_stays_bounded` と同じ入力で、全ケースの出力が有限かつ 0.3 m 未満です。

## 9. 参照実装と意図的に変える点

| 項目 | 参照実装 | NatuRust | 理由 |
|---|---|---|---|
| 大きな `dt` | 制限なし。`dt` に比例して時間がかかる | 3600 秒を超えたらエラー | 誤った時刻の入力で固まるのを防ぐ |
| 内部であふれる大きさの入力 | 多くは `OverflowError`、一部は NaN。CLI は終了コード 1 の場合がある | ライブラリは NaN を返す。CLI は終了コード 2 | 計算の途中で状態が半端になるのを避ける |
| `fps` が無限大、または `(1 / fps)^2` が 0 になる | `ZeroDivisionError` | `ValueError` / `InvalidPoses` | 検査の失敗をそろえる |
| `(1 / fps)^2` が無限大になる(極端に小さい `fps`) | 加速度 0 の結果を返す | `ValueError` / `InvalidPoses` | 検査の失敗をそろえる |
| 隣り合うフレームの回転軸が決まらない | `ZeroDivisionError` | `ValueError` / `InvalidPoses` | NaN の入力を返さない |
| 有限でない位置と回転 | NaN を含む結果を返す | `ValueError` / `InvalidPoses` | 後の `step` より早く誤りが分かる |
| 位置と回転の形 | 余分な要素を無視 | 3 要素、3 x 3 以外はエラー | 次元の誤りに早く気付ける |
| `softness`、`damping` への代入 | 値だけ変わり、計算にすぐには反映されない | 読み取り専用 | 反映されない代入を防ぐ。変更には `tune()` を使う |
| `rest` | 書き換えられる辞書 | 読むたびに新しい辞書 | 内部の値を守る |
| `copy.copy` | 内部の状態を元と共有する | 独立した複製 | 片方の `step` がもう片方を壊すのを防ぐ |
| pickle、継承 | できる | できない | 必要な用途がない |
| Rust の CLI の数値と引数 | 省略形(`--vol`)と、数値の `_`(`1_0`)を許す | 許さない | `python -m naturust` には残る |
| CLI の標準入力の BOM | エラー | Rust の CLI は許す | ファイルとそろえる |
| CLI の出力先を開けない | 終了コード 1 とトレースバック | Rust の CLI は終了コード 2 と理由 | 失敗の形をそろえる |

## 10. リスク

| リスク | 対策 |
|---|---|
| 最適化や式の写し間違いで、数値がずれる | N2 の 4 種類の入力を CI で常に確かめる |
| 上流が係数を更新し、`coefficients.bin` が古くなる | `pack_coefficients.py --check` を CI に入れる |
| 差し替えが外れ、参照実装どうしを比べる | `with_naturust.py` が、差し替わったことを実行の前後に確かめる |
| 性能の基準を満たせない | 動力学が最大の費用なので、ストラップの処理と 5 x 5 の解法を先に測る |

## 11. 群衆デモ

Rust 化の効果を体感するためのデモです。1 人は左右 2 つの `SwayModel` で表します。人どうしの接触や影響は計算しません。
本体に群衆用の API は加えません。インスタンスは互いに独立なので、デモの側で並べて計算します。

### 11.1 人の作り方

- 人 `i` のケースは、36 ケースを順に繰り返して割り当てます。
- 動きは、`examples/bounce.py` と同じ 24 フレームのループです。上下とひねりを `drive_from_poses`(ループあり)に渡し、腕の入力も同じ式で作ります。
  人 `i` のフレーム `f` には、ループの `(i + f) % 24` 番目の入力を渡します。左右のモデルには同じ入力を渡します。
- 乱数を使いません。同じ引数なら、変位は毎回同じです。

### 11.2 見て比べるデモ(`tools/crowd_demo.py`)

```
python tools/crowd_demo.py --adult [--people 200] [--frames 60] [-o crowd.html]
```

- 同じ群衆を、`natupy` と `naturust` の `step()` で 1 フレームずつ、どちらも 1 スレッドで計算します。フレームごとの時間を記録します。
- 両者の全変位の差が 1e-9 mm 未満であることを確かめます。違えば、HTML を書かずに終了コード 1 を返します。
- 標準出力に、1 フレームの時間の中央値と 95 パーセンタイル、出せるフレーム数、16.7 ms に収まる人数の推定を出します。
- HTML は 1 つのファイルで完結し、ネットワークに接続しません。左に Python、右に Rust を並べます。
- 1 人を 1 つのマスで表し、左側のモデルの `N3` の上下の変位を色で示します。色の範囲は、全員、全フレームで 1 つに決め、Python と Rust の
  両側で同じものを使います。体の形は描きません。色の意味と単位(mm)を凡例に書きます。
- 記録する時間は、全員の `step()` の呼び出しだけを含みます。モデルの作成、結果の記録、照合を含めません。
- 各側は、すべてのフレームを順に表示します。1 フレームの表示時間は、記録した時間と 1/60 秒の長い方です。間に合わない側は、動きが遅れて見えます。
- 各側は、最後のフレームで止まり、繰り返しません。もう一度再生すると、両側とも先頭から始まります。
- 各側に、1 フレームの計算時間の中央値、表示中のフレーム番号、再生の経過時間を書きます。両側の計算時間の比も書きます。
- 計算済みの結果の再生であること、再生は 60 fps が上限なので見た目の差は計算時間の差より小さいこと、測定した機械、Python の版、人数、
  どちらも 1 スレッドであることを画面に書きます。
- 自動再生せず、再生と停止のボタンを置きます。

既定の 200 人では、2 章の値から、Python は 1 フレーム約 280 ms(約 4 fps)、`naturust` は約 2 ms(60 fps)と見込みます。

### 11.3 人数の限界を測るデモ(`crowd.rs`)

```
cargo run --release -p naturust --example crowd -- --adult [--people 1000] [--threads 1] [--frames 120]
```

- 1 フレームの時間の中央値と 95 パーセンタイル、1 人あたりの時間を出します。
- `--find-max` を付けると、中央値が 16.7 ms に収まる最大の人数を探して出します。
- スレッドは標準ライブラリだけで作ります。`--threads` の数で、変位は変わりません。
- どちらのデモも、`--people` と `--threads` は 1 以上、`--frames` は 2 以上の整数です。違えば終了コード 2 を返します。時間の統計は、動力学を
  進めない最初のフレームを除いて求めます。
- `--find-max` は `--people` と同時に使えません。人数を倍にして上限を挟み、二分探索で 5% 以内まで絞ります。測定の揺れがあるので、結果は目安と表示します。

### 11.4 受け入れ基準

| ID | 基準 |
|---|---|
| D1 | `crowd_demo.py` が、8 人、10 フレームで成功し、HTML に外部への参照がない |
| D2 | `naturust` の変位をわざと 1e-6 mm ずらすと、`crowd_demo.py` が終了コード 1 を返す |
| D3 | `crowd.rs` の全フレームの変位が、スレッド数 1 と 4 でビット単位で一致。`crowd.rs` の中の `#[test]` で確かめる。`Cargo.toml` の `[[example]]` に `test = true` を付け、`cargo test` で実行されるようにする |
| D4 | 両方のデモが、`--adult` なしで終了コード 2 を返す |
| D5 | 開発機で既定の 200 人を再生する。右が約 1 秒で終わり、左の再生時間が記録した時間の合計と 5% 以内で合い、画面の中央値が標準出力と一致する。再生中の画面の画像を PR に付ける |
| D6 | 生成した HTML をオフラインの Chromium で開き、両側の初回描画、再生、停止、再度の再生を確認する |

D1、D2 と、`crowd_demo.py` の D4 は、`crates/naturust-py/tests/` のテストで確かめます。D2 は、`naturust.SwayModel` を、変位に 1e-6 mm を足す包みに
差し替えて行います。`crowd.rs` の D4 は、CI で実行して終了コードを確かめます。D6 は `tools/browser_tests/` の Playwright テストで確かめます。

## 12. 表面メッシュのビューア(`tools/mesh_viewer.py`)

```
python tools/mesh_viewer.py --adult [--people 64] [-o mesh.html]
```

19 点の計算結果から胸の表面のメッシュを作り、揺れを 1 人または複数人で見るページを書き出します。技術的な可視化で、大人の体だけを対象にします。
既定は 64 人です。画面で見分けられる人数として、50 人から 100 人ほどの群衆を想定します。`--people 1` で 1 人を大きく表示します。

### 12.1 メッシュ

- 19 点を内側から外側への 5 列に分けます。列 1 は T1、U1、M1、N1、列 2 は T2、U2、M2、N2、B2、列 3 は U3、M3、N3、B3、
  列 4 は U4、M4、N4、列 5 は U5、M5、N5 です。
- 各列の点を上から等間隔の節点に置き、3 次 Hermite スプラインでつなぎます。節点の傾きは前後の点の差です(両端は片側の差)。
  続けて、各行で 5 列を同じスプラインでつなぎます。自然 3 次スプラインは T1 の付近で面が折れたので使いません。
- 格子は、16 人以下では縦 24 区間、横 16 区間(25 x 17 頂点)、17 人以上では縦 12 区間、横 12 区間(13 x 13 頂点)です。縦の区間数は 12 の倍数にし、
  どの列の点も格子点に乗るようにします。小さなマスでは細かい格子は線が重なって読めず、ページも大きくなるためです。横 8 区間は動きの途中で面が折れたので使いません。
- 静止位置は `model.rest` です。19 点の位置の頂点は、`rest` と一致します。右は右のモデルの `rest` から同じ手順で作り、左の鏡像になります。
- 頂点の変位は `naturust.VertexMap`(`spread` 18 mm、`reach` 0.5 m、`size` 1)で配分します。19 点の位置の頂点での重みの 19 x 19 行列で
  19 点の変位を先に解いてから `apply` に渡し、面が計算した 19 点をちょうど通るようにします。
- 点の間の形は補間で、FEM のメッシュではありません。点の間の細かな動きは増えません。このことを画面に書きます。

### 12.2 人の作り方

依頼者の要望で、11.1 節の割り当てを次のように変えます。隣り合う人で、大きさ、条件、動きの位相がすべて違うようにするためです。

- 人 `i` の体積は `VOLUMES_ML[(i + 6) mod 9]`、条件は `CONDITIONS[i mod 4]` です。9 と 4 は互いに素なので、続く 36 人は 36 ケースが 1 回ずつです。
  最初の人は 743.54 mL、なしです。
- 動きは `examples/bounce.py` のループで、人 `i` はフレーム `f + 0.2 i` の姿勢と腕の入力から `drive_from_poses`(ループあり)で作ります。
  位相は人ごとに 0.2 フレームずつずれ、`--people` の上限 120 人まですべて違い、1 周期(24 フレーム)に収まります。
- 左右のモデルに同じ入力を渡し、`SwayModel.run` でループ 20 周を進めた後の 1 周(24 フレーム)を、繰り返し再生します。乱数は使いません。

### 12.3 ページ

- HTML は 1 つのファイルで完結し、ネットワークに接続しません。WebGL で描きます。
- ワイヤーフレーム、静止からの変位の大きさの色(mm の凡例、全員で共通)、19 点の白い印だけを描きます。肌の表現、質感、胴体や顔は描きません。
- 全員を同じ縮尺で描き、体積の違いが大きさの違いとして見えるようにします。
- 格子の列数は、ページを開いたときと窓の大きさが変わったときに、窓の縦横比と人数から選びます。最も大きな体のメッシュがマスに収まる縮尺が最大になる列数です。
  2 行以上になるときは、9 の倍数と 4 の倍数の列数を使いません。このため、左右と上下に隣り合う人は、体積と条件がどちらも違います。斜めの隣は保証しません。
- マスの幅が 104 px 以上、高さが 72 px 以上なら、マスの上端の 16 px に体積と条件を書き、メッシュはその下に描きます。それより小さいマスでは文字を隠し、
  人を指したときに体積と条件を表示します。文字を書ける列数の縮尺が最大の 1/1.2 以上なら、そちらを選びます。スクロールせずに全員が窓に収まります。
- 再生、停止、視点の回転(ドラッグ)とリセットができます。停止中は、視点や窓の大きさが変わったときに描画します。
- 変位は、全員の最大の成分を 32767 とする 16 ビット整数で持ちます。誤差は 1 段の半分以下です。

### 12.4 受け入れ基準

| ID | 基準 |
|---|---|
| M1 | 1 人と 36 人で、外部への参照がない HTML を書き出す。既定の人数は 50 から 100 人で、100 人の HTML は 8 MB 未満 |
| M2 | 19 点の位置の頂点の変位が、同じ入力の `step()` の値と 1e-12 m 以内で一致する。ページに書いた値は、保存の 1 段の半分以内で一致する |
| M3 | 右の面とその変位が、鏡映した入力を与えた左の鏡像になる(変位の差 1e-15 m 以内) |
| M4 | `--adult` がないとき、`--people` が 1 から 120 の整数でないとき、出力先がページの雛形と同じファイルのとき、終了コード 2 を返し、HTML を作らない |
| M5 | 36 人の全フレームの左右で、両方の格子とも、四角形が折れたり交差したりしない(隣り合う面の法線と、四角形の 2 つの三角形の法線の内積が正) |
| M6 | 100 人の再生が、開発機のブラウザで 30 fps 以上。1440 x 900、1920 x 1080、1280 x 720 の窓でスクロールせずに収まる |
| M7 | 9 の倍数でも 4 の倍数でもないすべての列数で、120 人までの左右と上下の隣の体積と条件が違う |
| M8 | 1 人と 20 人の HTML をオフラインの Chromium で開き、描画、停止中の再描画の抑制、視点変更とリセット、窓のリサイズ、再開を確認する |

M1 から M5 と M7 は `crates/naturust-py/tests/test_mesh_viewer.py` で確かめます。M6 は PR に測定値を書きます。
M8 は `tools/browser_tests/` の Playwright テストで確かめます。
