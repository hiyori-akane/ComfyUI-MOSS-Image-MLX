# ComfyUI-MOSS-Image-MLX

[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) を Apple Silicon の Mac で動かす、MLX 版の CLI を呼ぶ ComfyUI カスタムノードです。

| ノード | 呼ぶ CLI | 向いている用途 |
|---|---|---|
| `MOSS Image (mflux)` | [mflux](https://github.com/mflux-community/mflux) の `mflux-generate-moss-image` | LoRA を使いたい、品質を優先したい |
| `MOSS Image (felix)` | [moss-image-mlx](https://github.com/felix-ab/moss-image-mlx) の `moss-mlx` | メモリが少ない Mac、turbo で速く作りたい |

出力は `IMAGE` です。標準の **SaveImage** につなぐと、PNG にグラフ（`prompt`）が入ります。そのため、ComfyUI の画面や API から、seed などを変えてやり直せます。

## 前提

- Apple Silicon の Mac（MLX が必要です）
- ComfyUI（デスクトップ版で確認しました）

## 入れる

ComfyUI の `custom_nodes/` で clone して、ComfyUI を再起動します。

```sh
cd ~/ComfyUI/custom_nodes   # ComfyUI の custom_nodes フォルダ
git clone https://github.com/hiyori-akane/ComfyUI-MOSS-Image-MLX.git
```

ノードは「MOSS Image (MLX)」の分類に出ます。CLI を別に入れる必要はありません。

### CLI は初回の実行時に自動で入る

ノードを初めて実行すると、ノードのフォルダの中にノード専用の Python 環境（`.venv-mflux/`、`.venv-felix/`）を作り、CLI を入れます。

- 入るもの：mflux は修正の入った main のコミット（`54619d6`）、felix 版は `moss-image-mlx==0.2.0`。PyPI の mflux 0.24.0 は、長いプロンプト（4コマの JSON など）で真っ黒になるためです。
- ComfyUI の Python 環境には何も入れません。felix 版の `transformers>=5.3` などが、ComfyUI や他のカスタムノードとぶつからないようにするためです。
- 環境は [uv](https://docs.astral.sh/uv/) で作ります（Python 3.12）。uv は Comfy Desktop に同梱されています。uv が無いときは、ComfyUI の Python（3.11 以上が必要）の `venv` と `pip` で作ります。
- 初回はパッケージの取得に数分かかります。様子は ComfyUI のログに出ます。モデルファイル（.safetensors）は、そのあと CLI が初回に Hugging Face から取ってきます。
- 環境が壊れたとき（基になる Python が消えたなど）は、次の実行で作り直します。手で作り直すなら `.venv-*` フォルダを消します。

### 自分で入れた CLI を使う

自分で入れた CLI があれば、そちらを使います。ノードは次の順に探し、どこにも無いときだけ専用の環境を作ります。

1. 環境変数 `MOSS_MFLUX_BIN` / `MOSS_FELIX_BIN`（CLI のフルパス）
2. `PATH`
3. `~/.local/bin`（`uv tool install` の既定の場所）

uv の場所は、環境変数 `MOSS_UV` で指定できます。

## 使い方

`MOSS Image (mflux)` か `MOSS Image (felix)` の出力を、SaveImage につなぎます。

| 入力 | mflux | felix 版 | メモ |
|---|---|---|---|
| `text` | ○ | ○ | プロンプト。4コマなどの JSON もそのまま入れる |
| `negative_prompt` | ○ | ○ | 空なら使わない |
| `seed` / `steps` / `cfg` / `width` / `height` | ○ | ○ | felix 版の turbo では、steps は CLI が無視する |
| `model` | `sft` / `base` | `8bit` / `compact` | felix 版の `compact` は 24GB 未満の Mac 向け |
| `quantize` | 8 / 6 / 5 / 4 / 3 | — | 既定 8 |
| `turbo` | — | ○ | 既定オン |
| `lora_1` / `lora_2` と強さ | ○ | ○ | 空なら使わない。mflux は `repo:ファイル名`（Hugging Face）かパス。felix 版は kohya 形式のファイルのパス |
| `model_path`（追加の入力） | ○ | — | 微調整したモデルのフォルダ。空なら公式のモデル。下の「微調整したモデルを使う」を参照 |
| `transformer`（追加の入力） | — | ○ | 差し替える `transformer/` のフォルダ。空なら段（8bit / compact）のもの |
| `uncond_layer_skip`（追加の入力） | ○ | ○ | 既定オン。オフにすると、ネガティブ側で 22 層目を飛ばす処理をやめる |

- 実行の前に、ComfyUI が持っているモデルを解放します。MLX が統合メモリを使うためです。
- 実行中に ComfyUI でキャンセルすると、CLI のプロセスを止めます。
- 初回はモデルファイル（.safetensors）を Hugging Face から取ってきます（数十 GB、時間がかかります）。felix 版のモデルファイルは [`VisualInference/MOSS-Image-SFT-MLX-8bit`](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-8bit) にあります。モデルのライセンスは各配布元で確認してください。

## 微調整したモデルを使う

MOSS-Image を微調整したモデル（MossYume など）は、`model_path` / `transformer` で使えます。どちらも空のときは、これまでと同じ動きです。

- 読めるのは diffusers の形のフォルダです（`transformer/`、`vae/`、`text_encoder/`、`tokenizer/`）。ComfyUI 用の1ファイル（`diffusion_models/*.safetensors`）は、そのままでは読めません。先に変換してください（MossYume などは、下の「MossYume など微調整したモデルを使う」の手順で変換できます）。
- **mflux**：`model_path` に変換後のフォルダ（`transformer/` がある所）を入れます。`model` は元になったモデルに合わせます（MossYume は Base が元なので `base`）。CLI には `--model <フォルダ> --base-model moss-image-<model>` が渡ります。
- **felix 版**：`transformer` に変換後のフォルダの `transformer/` を入れます。文章エンコーダーと VAE は `model` の段（8bit / compact）のものを使います。読み込むときに `--dit-quant 8` で 8 ビットにします。両方の段の `transformer/config.json`（[`VisualInference/MOSS-Image-SFT-MLX-8bit`](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-8bit) と [`VisualInference/MOSS-Image-SFT-MLX-compact`](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-compact)）が 8 ビット・group_size 64 で、felix 版の `--dit-quant 8` も 8 ビット・group_size 64 のためです（2026-12-11 に確認）。
- felix 版の turbo は SFT の transformer 専用です。`transformer` を入れると turbo は自動でオフになり、ログに1行出ます。
- パスは `/` で始まる絶対パスか、`~` で始めて書きます。相対パスは ComfyUI を起動したフォルダから数えられるので、思った場所にならないことがあります。
- フォルダが無いとき、`*.safetensors` が無いとき、mflux で `vae/` が無いときは、CLI を動かす前にエラーになります。

### uncond_layer_skip

どちらの CLI も、既定ではネガティブ（uncond）側の計算で 22 層目を飛ばします（公式の設定）。`uncond_layer_skip` をオフにすると、飛ばさずに計算します。CLI には mflux なら `--uncond-skip-layers`（値なし）、felix 版なら `--uncond-skip-layers ""` が渡ります。微調整したモデルで、公式の設定が合うかを比べるときに使います。

追加の入力は ComfyUI の「optional」にあります。前に保存した PNG のグラフには無いので、送り直すと既定値（空・オン）で動き、これまでと同じ CLI の引数になります。

## MossYume など微調整したモデルを使う

[MossYume](https://huggingface.co/duongve/MossYume) は、duongve さんが [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) を微調整したモデルです（ライセンスは Apache-2.0）。モデルカードによると、アニメの画像と実写の画像を 1:1 で学習しています。

MossYume は ComfyUI 用の1ファイル（`diffusion_models/MossYume_v02.safetensors`、bf16、10,164,655,808 バイト）で配られています。1層ごとに q/k/v が1つのキー（`proj.qkv.weight`）にまとまっているので、mflux と felix 版はそのままでは読めません。[`tools/convert_mossyume.py`](./tools/convert_mossyume.py) で diffusers の形に変換してから、`model_path` / `transformer` に入れて使います。MOSS-Image-Base を微調整したほかのモデルも、同じ形（ComfyUI 用の1ファイルで、q/k/v がまとまっている）なら、同じ手順で変換できます。

**このリポジトリにモデルファイル（.safetensors）は入っていません。** MossYume のファイルは、各自で Hugging Face から取ってきてください。モデルのライセンスとモデルカードは、配布元で確認してください。

### 変換スクリプトがすること

- 標準ライブラリだけで動きます（torch / numpy / safetensors / mlx は不要）。Python 3.9 以上で動きます（macOS の `/usr/bin/python3` でも動きます）。
- 読むのは safetensors のヘッダーと、書き出すのに必要なバイト列だけです。64 MiB ずつコピーするので、メモリはほとんど使いません。
- キーの前に `model.diffusion_model.` などの接頭辞があれば、取り除きます。
- `layers.N.proj.qkv.weight`（形 [9216, 3072]）を、`proj.q` / `proj.k` / `proj.v`（それぞれ [3072, 3072]）に分けます。行の前から q、k、v の順です（ComfyUI の読み込み処理が `.chunk(3)` で分けるのと同じ順）。
- 変換後のキーと形が、基準にする MOSS-Image-Base の `transformer/` とすべて一致するかを確かめます。一致しないときは一覧を出し、何も書かずに終了コード 1 で終わります。`rope.bands`（mflux も felix 版も、読み込むときに捨てる定数）は、片方にしか無くても不一致にしません。
- `--out` の `transformer/` に、diffusers と同じ名前の分割ファイルと索引（`diffusion_pytorch_model.safetensors.index.json`）を書き、`config.json` を基準からコピーします。
- 途中のフォルダに書き、最後に名前を変えます。途中で止まっても、完成したように見えるフォルダは残りません。`--out` に中身があると上書きしません（置き換えるときは `--force` を付けます）。

### 手順

#### 1. MossYume を取ってくる

[duongve/MossYume](https://huggingface.co/duongve/MossYume) から `diffusion_models/MossYume_v02.safetensors`（約 10.2 GB）を取ってきます。どれか1つの方法で取れば十分です。

- **ComfyUI ですでに使っている場合:** `ComfyUI/models/diffusion_models/` などに置いてあるファイルを、そのまま `--src` に渡せます。取り直す必要はありません。
- **Hugging Face の CLI を使う場合:** `--local-dir` を付けると、キャッシュではなく分かりやすい場所に保存できます。

  ```sh
  hf download duongve/MossYume diffusion_models/MossYume_v02.safetensors --local-dir ~/models/MossYume
  ```

  保存先は `~/models/MossYume/diffusion_models/MossYume_v02.safetensors` になります。`hf` が無いときは、`pip install -U huggingface_hub` で入ります。
- **ブラウザで取る場合:** モデルのページの「Files and versions」から `diffusion_models/MossYume_v02.safetensors` を開き、ダウンロードします。保存した場所を `--src` に渡します。

#### 2. MOSS-Image-Base を用意する

基準には、MOSS-Image-Base の diffusers 形式のフォルダ（`transformer/`、`vae/`、`text_encoder/`、`tokenizer/` などがあるフォルダ）を使います。変換スクリプトは `transformer/` で突き合わせをし、それ以外は変換先からこのフォルダへのシンボリックリンクにします。

**すでにある場合:** mflux のノードで一度 `model` を `base` にして動かしていれば、Hugging Face のキャッシュにあります。`<hash>` の部分は環境ごとに違います。`HF_HOME` を変えているときは、`~/.cache/huggingface` をその場所に読み替えてください。

```sh
ls ~/.cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Image-Base/snapshots/
```

**無い場合:** 使うノードによって、取るものが違います。

- **mflux のノードで使う場合:** 全部が要ります（約 27 GB。text_encoder が約 16.8 GB、transformer が約 10.2 GB）。

  ```sh
  hf download OpenMOSS-Team/MOSS-Image-Base --local-dir ~/models/MOSS-Image-Base
  ```

- **felix 版のノードだけで使う場合:** `transformer/` だけで足ります（約 10.2 GB）。felix 版は、text_encoder と VAE を、ノードの `model`（`8bit` など）で選んだ MLX 版のモデルから読むためです。

  ```sh
  hf download OpenMOSS-Team/MOSS-Image-Base --include "transformer/*" --local-dir ~/models/MOSS-Image-Base
  ```

  あとで mflux でも使いたくなったら、`--include` を外して取り直し、変換もやり直してください（シンボリックリンクを作り直すため）。やり直すときは `--force` を付けるか、先に `$OUT` を消してください。

`--local-dir` で取ったフォルダは、キャッシュの snapshot と同じように `--base` に渡せます。

#### 置き場所を決める

以下では、次のように置いたとします（`OUT` は書き出し先。約 10.2 GB の空きが要ります）。自分の置き場所に合わせて書き換えてください。

どちらか片方の組だけを使ってください（両方を貼ると、後に書いたほうが使われます）。

```sh
# キャッシュにあるものを使う場合
SRC=~/.cache/huggingface/hub/models--duongve--MossYume/snapshots/<hash>/diffusion_models/MossYume_v02.safetensors
BASE=~/.cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Image-Base/snapshots/<hash>

# --local-dir で取った場合
SRC=~/models/MossYume/diffusion_models/MossYume_v02.safetensors
BASE=~/models/MOSS-Image-Base

OUT=~/models/MossYume-v02-diffusers
```

#### 3. `--dry-run` で確かめる

何も書かずに、形式と突き合わせの結果だけを表示します。ノードのフォルダ（このリポジトリの一番上）で動かします。

```sh
python3 tools/convert_mossyume.py --src "$SRC" --base "$BASE" --out "$OUT" --dry-run
```

MossYume v0.2 では、次のような表示になります（パスと、キーの対応の例と、次に試すコマンドは一部を省いています）。

```
入力: .../MossYume_v02.safetensors（10.16 GB、テンソル 379 個）
  接頭辞: なし
  q/k/v がまとまった形式: はい（分けるもの 42 個）
  書き出すテンソル: 463 個、10.16 GB
  キーの対応（例）:
    layers.0.proj.qkv.weight → layers.0.proj.q.weight [3072, 3072]
    ...
基準: .../transformer（テンソル 463 個）
基準（transformer）との突き合わせ: 一致しました

--dry-run なので何も書きませんでした。
次に試すコマンド（mflux）:
  ...
次に試すコマンド（felix 版。--turbo は付けない）:
  ...
```

- MossYume には `rope.bands` も入っているので、入力は 379 個です（基準の 463 個 − 42 層 × 2）。
- 「問題あり」と出たときは、変換しないでください。表示された一覧で、どのキーが足りない・余分・形が違うかが分かります。
- `--out` にすでに中身があると、「注意: このままでは本番の変換は止まります。」と出ます。置き換えてよいなら、本番で `--force` を付けます。

#### 4. 変換する

```sh
python3 tools/convert_mossyume.py --src "$SRC" --base "$BASE" --out "$OUT"
```

終わると、ComfyUI を通さずに CLI で試すときのコマンドが表示されます。

#### 5. ノードに設定する

| ノード | model | そのほかの入力 |
|---|---|---|
| MOSS Image (mflux) | `base` | `quantize` = `8`、`model_path` = `$OUT` のパス |
| MOSS Image (felix) | `8bit` | `transformer` = `$OUT/transformer` のパス、`turbo` = オフ |

- `uncond_layer_skip` は、どちらのノードでも既定（オン）のままで使えます。オフにすると、ネガティブ側で 22 層目を飛ばさずに計算します（上の「uncond_layer_skip」を参照）。
- モデルカードのおすすめは cfg 3〜5 です。

### 注意

- felix 版の turbo は使えません。turbo は SFT の transformer 専用のためです。`transformer` を入れると、ノードが turbo を自動でオフにします。
- `$OUT` の `vae/`、`text_encoder/`、`tokenizer/` などは、`--base` に渡したフォルダへのシンボリックリンクです。Hugging Face のキャッシュを整理したり、`--local-dir` のフォルダを消したりして Base が無くなると、`$OUT` も mflux では使えなくなります。
- ComfyUI の標準のサンプラー（モデルカードのおすすめは `er_sde` / `simple`）で作った画像とは、同じ seed でも同じになりません。mflux と felix 版は、それぞれ自分のスケジュールで生成するためです。

### 動作確認（MossYume）

2026-12-11 に、M1 Max 64GB の Mac で確かめました。生成の時間は、ComfyUI のログの「Prompt executed」の値です（768×1152、30 steps、cfg 4、seed 42）。

- 取得：`MossYume_v02.safetensors`（10,164,655,808 バイト）の取得に約 194 秒
- `--dry-run`：一致しました（接頭辞なし、分けた qkv 42 個、入力 379 個、出力 463 個、基準 463 個）
- 変換：約 3 秒

| ノード | 設定 | uncond_layer_skip オン | uncond_layer_skip オフ |
|---|---|---|---|
| MOSS Image (mflux) | `base`、q8 | 450 秒 | 440 秒 |
| MOSS Image (felix) | `8bit`、turbo オフ | 462 秒 | 483 秒 |

ピークメモリは、まだ正しく測れていません。

## ワークフローの例

[`example_workflows/`](./example_workflows/) に、日本語のセリフ入り4コマ（640x2560）の例があります。PNG か JSON を ComfyUI の画面にドラッグ＆ドロップすると、ワークフローが開きます。

| ファイル | ノード | 設定 |
|---|---|---|
| `moss_mflux_4koma.png` / `.json` | MOSS Image (mflux) | sft、q8、30 steps |
| `moss_felix_4koma.png` / `.json` | MOSS Image (felix) | 8bit、turbo |

## 実測（M1 Max 64GB）

| ノード | 条件 | 4コマ 640x2560 | ピークメモリ |
|---|---|---|---|
| mflux | main、q8、30 steps | 約16.5分 | 29.6GB |
| felix 版 | 8bit、turbo | 約4.4分 | 11.1GB |

## クラス名と入力名を変えない理由

クラス名（`MossImageMflux` / `MossImageFelix`）と入力名は、SaveImage が PNG に入れるグラフに残ります。変えると、それまでに作った画像のグラフを ComfyUI に送り直せなくなります。入力を足すことはできます（既定値を必ず付けます）。

## テスト

偽の CLI を使うので、MLX が無い環境でも動きます。変換スクリプト（`tools/convert_mossyume.py`）のテストも、小さな偽の safetensors で一緒に動きます。

```sh
python3 -m unittest discover -s tests -v
```

## 動作確認

M1 Max 64GB、ComfyUI デスクトップ版で確かめました。

- 日本語のセリフ入り4コマ（640x2560）を、両方のノードで生成できた（4つのセリフがすべて正しく出た）
- PNG にグラフが入り、seed を変えて送り直すと、同じ設定で作り直せた
- 実行中にキャンセルすると、CLI のプロセスも止まった
- CLI を入れていない状態から、初回の実行で専用の環境（uv、Python 3.12）が作られ、両方の CLI で画像を生成できた

## ライセンス

MIT（[LICENSE](./LICENSE)）。mflux は MIT、moss-image-mlx は Apache-2.0 です。

このリポジトリにモデルファイル（.safetensors）は入っていません。ノードと変換スクリプトが使うモデルは、次の配布元のものです。

- [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image)（[OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) など）：OpenMOSS-Team、Apache-2.0
- [MossYume](https://huggingface.co/duongve/MossYume)（MOSS-Image-Base の微調整）：duongve、Apache-2.0
