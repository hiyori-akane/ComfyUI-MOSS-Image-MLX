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
- 初回はパッケージの取得に数分かかります。様子は ComfyUI のログに出ます。モデルの重みは、さらに CLI が初回に Hugging Face から取ってきます。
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
- 初回はモデルの重みを Hugging Face から取ってきます（数十 GB、時間がかかります）。felix 版の重みは [`VisualInference/MOSS-Image-SFT-MLX-8bit`](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-8bit) です。重みのライセンスは各配布元で確認してください。

## 微調整したモデルを使う

MOSS-Image を微調整したモデル（MossYume など）は、`model_path` / `transformer` で使えます。どちらも空のときは、これまでと同じ動きです。

- 読めるのは diffusers の形のフォルダです（`transformer/`、`vae/`、`text_encoder/`、`tokenizer/`）。ComfyUI 用の1ファイル（`diffusion_models/*.safetensors`）は、そのままでは読めません。先に変換してください。
- **mflux**：`model_path` に変換後のフォルダ（`transformer/` がある所）を入れます。`model` は元になったモデルに合わせます（MossYume は Base が元なので `base`）。CLI には `--model <フォルダ> --base-model moss-image-<model>` が渡ります。
- **felix 版**：`transformer` に変換後のフォルダの `transformer/` を入れます。文章エンコーダーと VAE は `model` の段（8bit / compact）のものを使います。読み込むときに `--dit-quant 8` で 8 ビットにします。両方の段の `transformer/config.json`（[`VisualInference/MOSS-Image-SFT-MLX-8bit`](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-8bit) と [`VisualInference/MOSS-Image-SFT-MLX-compact`](https://huggingface.co/VisualInference/MOSS-Image-SFT-MLX-compact)）が 8 ビット・group_size 64 で、felix 版の `--dit-quant 8` も 8 ビット・group_size 64 のためです（2026-12-11 に確認）。
- felix 版の turbo は SFT の transformer 専用です。`transformer` を入れると turbo は自動でオフになり、ログに1行出ます。
- パスは `/` で始まる絶対パスか、`~` で始めて書きます。相対パスは ComfyUI を起動したフォルダから数えられるので、思った場所にならないことがあります。
- フォルダが無いとき、`*.safetensors` が無いとき、mflux で `vae/` が無いときは、CLI を動かす前にエラーになります。

### uncond_layer_skip

どちらの CLI も、既定ではネガティブ（uncond）側の計算で 22 層目を飛ばします（公式の設定）。`uncond_layer_skip` をオフにすると、飛ばさずに計算します。CLI には mflux なら `--uncond-skip-layers`（値なし）、felix 版なら `--uncond-skip-layers ""` が渡ります。微調整したモデルで、公式の設定が合うかを比べるときに使います。

追加の入力は ComfyUI の「optional」にあります。前に保存した PNG のグラフには無いので、送り直すと既定値（空・オン）で動き、これまでと同じ CLI の引数になります。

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

偽の CLI を使うので、MLX が無い環境でも動きます。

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
