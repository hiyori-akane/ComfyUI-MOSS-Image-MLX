#!/usr/bin/env python3
"""MossYume（ComfyUI 形式の1ファイル）を、MLX 版のツールが読める diffusers 形式の transformer/ に変換する。

- 標準ライブラリだけで動く（torch / numpy / safetensors / mlx は不要）。
- 読むのは safetensors のヘッダー（中身の一覧）と、書き出すのに必要なバイト列だけ。
  バイト列は 64 MiB ずつコピーするので、10 GB のファイルでもメモリはほとんど使わない。
- 1層ごとにまとまっている q/k/v（proj.qkv.weight）を、q・k・v の3つに分ける。
- 基準にする MOSS-Image（Base か SFT）の transformer と、キーの名前と形がすべて一致するかを確かめる。

使い方は、このリポジトリの README.md の「MossYume など微調整したモデルを使う」を見てください。
"""
# ↑ 3つの " で囲んだ文字列。ファイルの先頭に置くと「このファイルの説明（docstring）」になる

from __future__ import annotations  # 型ヒントの「str | None」などを Python 3.9 でも書けるようにする（型ヒントを実行時に評価しなくなる）

import argparse  # import 名前 で標準ライブラリを読み込む。argparse はコマンドラインの引数（--src など）を読む
import json  # JSON の文字列と Python の dict / list を相互に変換する
import os  # ファイル操作（シンボリックリンク作成・名前の変更など）
import shutil  # フォルダごと消す・ファイルをコピーする・空き容量を調べる
import struct  # バイト列と数値を相互に変換する（safetensors の先頭8バイトを読むのに使う）
import sys  # 標準出力・標準エラー出力や、終了コードを扱う
import time  # 経過時間を測る
from dataclasses import dataclass, field  # from モジュール import 名前 で、中の名前だけを直接使えるようにする。dataclass はデータを入れるだけのクラスを短く書く仕組み
from pathlib import Path  # ファイルパスをオブジェクトとして扱う（/ でつなげられる）

CHUNK = 64 * 1024 * 1024  # 名前 = 値 で変数に入れる。全部大文字の名前は「変えない値（定数）」の目印。* は掛け算。一度にコピーするバイト数（64 MiB）
DEFAULT_SHARD_GB = 5.0  # 1つのシャード（分割ファイル）の大きさの既定値（GB）。5.0 のように小数点があると float（小数）
GB = 10**9  # 1 GB のバイト数。** はべき乗（10 の 9 乗）

# safetensors の dtype 名 → 1要素のバイト数。{キー: 値, ...} は dict（辞書）を作る書き方
DTYPE_SIZES = {  # { を開いたまま改行すると、閉じる } までが1つの式になる
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,  # 1バイトの型。"キー": 値 を , で区切って並べる
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,  # 2バイトの型（MossYume は BF16）
    "I32": 4, "U32": 4, "F32": 4,  # 4バイトの型
    "I64": 8, "U64": 8, "F64": 8,  # 8バイトの型
}  # DTYPE_SIZES の dict を閉じる

# mflux も felix 版も、読み込むときに捨てるキー（計算で作り直す定数）。
# mflux: moss_image_weight_definition.py の key_transform、felix 版: dit.py の sanitize で捨てている。
# そのため、片方にだけあっても不一致として扱わない
IGNORED_BY_LOADERS = frozenset({"rope.bands"})  # {値} だけ（: が無い）だと集合（set）。frozenset(...) は「中身を変えられない集合」にする

SHARD_NAME = "diffusion_pytorch_model-{i:05d}-of-{n:05d}.safetensors"  # あとで .format(i=..., n=...) で埋める書式。{i:05d} は「5桁、足りない分は0で埋める」
INDEX_NAME = "diffusion_pytorch_model.safetensors.index.json"  # どのキーがどのシャードにあるかを書く索引ファイルの名前


class ConvertError(Exception):  # class 名前(親): でクラスを作り、親クラスを引き継ぐ。Exception を引き継ぐと例外として投げられる
    """変換を続けられないとき（ファイルが無い、書き出し先が使えないなど）に投げる例外。main が受け取ってエラー表示にする"""


@dataclass(frozen=True)  # @ はデコレーター。下のクラスに「データ用クラスの決まった処理」（__init__ など）を自動で付け足す。frozen=True で作ったあとの書き換えを禁止する
class TensorInfo:  # 親を書かない class 名前: は、ふつうのクラス
    """safetensors のヘッダーにある、1つのテンソルの情報"""

    name: str  # 「名前: 型」は型ヒント。dataclass ではこの並びがそのまま作るときの引数の順になる。キー名（例: layers.0.proj.q.weight）
    dtype: str  # 型の名前（例: BF16）
    shape: tuple  # 形（例: (3072, 3072)）。tuple は ( ) で書く、変えられないリスト
    start: int  # ファイルの先頭から数えた、データの開始位置（バイト）。int は整数
    nbytes: int  # データの長さ（バイト）


@dataclass  # () を付けないと、書き換えできるデータ用クラスになる
class Header:  # 1ファイル分のヘッダーの入れ物
    """1つの safetensors ファイルのヘッダー全体"""

    path: Path  # ファイルの場所
    tensors: dict  # キー名 → TensorInfo
    metadata: dict  # "__metadata__" の中身（無ければ空）
    file_size: int  # ファイル全体の大きさ（バイト）


@dataclass(frozen=True)  # 書き換え禁止のデータ用クラス（TensorInfo と同じ）
class OutTensor:  # 書き出す1つのテンソルの入れ物
    """書き出す1つのテンソル。どのファイルのどこからコピーするかを持つ"""

    name: str  # 書き出すときのキー名
    dtype: str  # 型の名前
    shape: tuple  # 形
    src: Path  # コピー元のファイル
    start: int  # コピー元での開始位置（バイト）
    nbytes: int  # 長さ（バイト）
    src_name: str  # 元のキー名（表示用）


@dataclass  # 書き換えできるデータ用クラス（Header と同じ）
class Plan:  # 変換の計画の入れ物
    """変換の計画。何をどう書き出すか"""

    prefix: str  # 取り除いた接頭辞（例: model.diffusion_model.）。無ければ ""
    fused_count: int  # 3つに分けた q/k/v の数
    tensors: list  # OutTensor のリスト（書き出す順）
    duplicates: list = field(default_factory=list)  # = の右は既定値。field(default_factory=list) は「作るたびに新しい空リストを既定値にする」（[] と書くと全部で1つのリストを共有してしまう）。同じ名前に2回なったキー
    broken: list = field(default_factory=list)  # 長さや位置がおかしい・型を知らないキー（上と同じ書き方）
    split_errors: list = field(default_factory=list)  # 3で割り切れず分けられなかったキー（上と同じ書き方）


@dataclass  # 書き換えできるデータ用クラス
class Report:  # 突き合わせの結果の入れ物
    """基準（Base / SFT）との突き合わせの結果"""

    missing: list  # 基準にあって変換後に無いキー
    extra: list  # 変換後にあって基準に無いキー
    shape_mismatch: list  # (キー, 変換後の形, 基準の形) のリスト
    dtype_diff: list  # (キー, 変換後の型, 基準の型) のリスト（警告だけ）
    ignored: list  # 片方にしか無いが、読み込み側が捨てるので問題にしないキー

    @property  # @property は「メソッドを、() を付けずに report.ok のように属性として読めるようにする」デコレーター
    def ok(self) -> bool:  # クラスの中の def はメソッド。最初の引数 self は「そのオブジェクト自身」。-> bool は「戻り値は True / False」という型ヒント
        return not (self.missing or self.extra or self.shape_mismatch)  # return 値 で呼び出し元へ値を返す。空のリストは偽、or はどれかが真なら真、not で反対にする。どれにも中身が無ければ True


def read_header(path: Path) -> Header:  # def 名前(引数: 型) -> 戻り値の型: で関数を作る。path（Path 型）を受け取り、Header を返す
    """safetensors のヘッダーだけを読む。中身のデータは読まない。"""
    path = Path(path)  # 文字列で渡されても Path にそろえる（同じ名前の変数に入れ直す）
    if not path.is_file():  # if 条件: は条件が真のときだけ下の字下げした行を動かす。not で反対にするので「ファイルが無ければ」
        raise ConvertError(f"ファイルがありません: {path}")  # raise 例外(メッセージ) で例外を投げ、ここで処理を止める。main の except ConvertError で受け取って表示する。f"...{式}..." は f 文字列で、{} の中の式の値が埋め込まれる
    file_size = path.stat().st_size  # stat() はファイルの情報を取る。.st_size はその中の大きさ（バイト）
    with path.open("rb") as f:  # with ... as f: は「開いたファイルを f として使い、ブロックを抜けたら必ず閉じる」書き方。"rb" はバイナリ読み込み
        raw_len = f.read(8)  # read(n) は n バイト読む。先頭の8バイト = ヘッダーの長さ
        if len(raw_len) != 8:  # len は長さ。!= は「等しくない」。8バイト読めなければ safetensors ではない
            raise ConvertError(f"safetensors ではありません（短すぎます）: {path}")  # ConvertError を投げる（上と同じ書き方）
        (header_len,) = struct.unpack("<Q", raw_len)  # "<Q" は「リトルエンディアンの符号なし64ビット整数」。結果は要素1つのタプルなので (x,) = で中身だけ取り出す
        if header_len <= 0 or 8 + header_len > file_size:  # <= は「以下」、> は「より大きい」。or はどちらかが真なら真。ヘッダーの長さがファイルに収まらない
            raise ConvertError(f"safetensors のヘッダーが壊れています: {path}")  # ConvertError を投げる
        header = json.loads(f.read(header_len))  # json.loads は JSON の文字列（バイト列）を dict にする
    data_start = 8 + header_len  # with を抜けたのでファイルは閉じている。データ部分はヘッダーの直後から始まる
    metadata = header.pop("__metadata__", None) or {}  # pop(キー, 既定値) はキーを取り出して dict から消す。無ければ None。A or B は「A が空・None なら B」なので {} になる
    tensors = {}  # {} だけだと空の dict。キー名 → TensorInfo を入れる
    for name, info in header.items():  # for 変数 in 並び: はくり返し。d.items() は (キー, 値) の組を順に出し、a, b で2つに分けて受け取る
        begin, end = info["data_offsets"]  # d["キー"] で dict の値を取り出す。[開始, 終了] の2つを一度に受け取る（アンパック）
        tensors[name] = TensorInfo(name, info["dtype"], tuple(info["shape"]), data_start + begin, end - begin)  # d[キー] = 値 で dict に入れる。クラス名(...) でデータ用クラスを作る（引数は上で書いた項目の順）。位置はファイル先頭からに直す
    return Header(path, tensors, metadata, file_size)  # 4つをまとめた Header を返す


def numel(shape: tuple) -> int:  # shape（タプル）を受け取り、int を返す関数
    """形から要素数を出す（すべての次元の掛け算）"""
    n = 1  # 掛け算の初期値
    for dim in shape:  # 次元を1つずつ取り出す
        n *= dim  # *= は n = n * dim の短縮形
    return n  # 掛け終わった要素数を返す


def read_base(base_dir: Path) -> tuple:  # 基準のフォルダを受け取り、タプル（2つの値）を返す関数
    """基準の snapshot から、transformer のキー・形と config.json の場所を読む（データは読まない）"""
    tdir = Path(base_dir) / "transformer"  # Path は / でパスをつなげられる
    config = tdir / "config.json"  # transformer の設定ファイル
    if not config.is_file():  # 無ければ基準として使えない
        raise ConvertError(f"{config} がありません。--base には transformer/config.json がある snapshot のフォルダを指定してください")  # ConvertError を投げる
    files = sorted(p for p in tdir.glob("*.safetensors") if not p.name.startswith("._"))  # glob はパターンに合うファイルを探す。(式 for x in y if 条件) は条件に合うものだけを順に作る書き方（ジェネレーター）。sorted で名前順に並べたリストにする。._ で始まるのは macOS のゴミファイル
    if not files:  # 空のリストは偽なので「1つも無ければ」
        raise ConvertError(f"{tdir} に *.safetensors がありません")  # ConvertError を投げる
    expected = {}  # キー名 → TensorInfo
    for file in files:  # シャードを順に
        expected.update(read_header(file).tensors)  # update は別の dict の中身をまとめて足す
    return expected, config  # return a, b と書くと2つの値をタプルにして返す


def fused_map(expected: dict) -> dict:  # dict を受け取り dict を返す関数
    """基準に X.q.p・X.k.p・X.v.p があって X.qkv.p が無いとき、X.qkv.p → (q, k, v の名前) を返す。

    text_embedder.blocks.N.qkv.weight のように、基準でも最初から1つのキーはここに入らない（分けない）。
    """
    out = {}  # 結果の dict
    for name in expected:  # dict を for で回すとキーが順に出る
        head, sep, tail = name.rpartition(".q.")  # rpartition は「最後に見つかった区切りで (前, 区切り, 後) の3つに分ける」。見つからなければ sep は ""
        if not sep:  # "" は偽なので「".q." を含まない名前なら」
            continue  # continue でこの周回の残りを飛ばし、次の周回へ
        k, v, fused = f"{head}.k.{tail}", f"{head}.v.{tail}", f"{head}.qkv.{tail}"  # 右の3つを左の3つの変数に一度に入れる。対応する k・v とまとめた名前を作る
        if k in expected and v in expected and fused not in expected:  # in は「含まれるか」、not in は「含まれないか」。and はすべて真のとき真
            out[fused] = (name, k, v)  # まとめた名前 → 3つの名前のタプル
    return out  # 作った対応表を返す


def detect_prefix(src_names: list, known: set) -> str:  # リストと集合を受け取り、文字列を返す関数
    """src のキーの前に付いている共通の接頭辞（例: model.diffusion_model.）を見つける。

    各キーを「.」の後ろで切っていき、残りが既知の名前になる位置を探す。いちばん多い接頭辞を選ぶ。
    """
    counts = {}  # 接頭辞 → 見つかった回数
    for name in src_names:  # src のキーを1つずつ
        cuts = [0] + [i + 1 for i, c in enumerate(name) if c == "."]  # [式 for ...] はリスト内包表記（条件に合う要素でリストを作る）。enumerate は (番号, 文字) を順に出す。== は「等しい」。リスト + リスト はつなげる
        for i in cuts:  # 前から順に切ってみる（長い残りから試す）。for の中に for を書ける
            if name[i:] in known:  # name[i:] はスライス。i 文字目から最後までの部分文字列
                counts[name[:i]] = counts.get(name[:i], 0) + 1  # name[:i] は先頭から i 文字目の手前まで。get(キー, 既定値) は無いとき既定値を返す。回数を1増やす
                break  # break で内側の for を抜ける（このキーは終わり）
    if not counts:  # 1つも既知の名前にならなかった
        return ""  # 空の文字列を返す。接頭辞なしとして扱う（突き合わせでまとめて不一致になる）
    return max(counts, key=lambda p: (counts[p], -len(p)))  # max(並び, key=関数) は関数の値がいちばん大きいものを返す。lambda 引数: 式 は名前のない小さな関数。タプルは前から順に比べるので、回数が多い順、同じなら短い接頭辞を選ぶ


def build_plan(src: Header, expected: dict) -> Plan:  # Header と dict を受け取り、Plan を返す関数
    """src のキーを、基準の名前に合わせた書き出し計画にする"""
    fused = fused_map(expected)  # 分けるべきまとめた名前の一覧
    known = set(expected) | set(fused) | IGNORED_BY_LOADERS  # set(dict) はキーの集合。| は集合の和（どちらかにあるもの全部）
    prefix = detect_prefix(list(src.tensors), known)  # list(dict) はキーのリスト。共通の接頭辞を探す
    plan = Plan(prefix=prefix, fused_count=0, tensors=[])  # 名前=値 の形で引数を渡す（キーワード引数）。duplicates などは省略したので既定値（空リスト）になる
    seen = {}  # 書き出す名前 → 元の名前（重複を見つけるため）
    for info in sorted(src.tensors.values(), key=lambda t: t.start):  # values() は値だけを順に出す。key=lambda で開始位置の順に並べる（読み込みが先頭から順になり速い）
        name = info.name[len(prefix):] if prefix and info.name.startswith(prefix) else info.name  # A if 条件 else B は「条件が真なら A、偽なら B」。接頭辞の分だけ先頭を切る
        size = DTYPE_SIZES.get(info.dtype)  # get(キー) は、キーが無ければ None を返す。1要素のバイト数
        if size is None:  # is None は「None であるか」。知らない型だと、形と長さが合うかを確かめられない
            plan.broken.append(f"{info.name}: 型 {info.dtype} を知らないため、形と長さが合うかを確かめられません（DTYPE_SIZES にありません）")  # append はリストの最後に1つ足す。確かめずに通さず、壊れているキーとして止める
            continue  # 次のキーへ
        if numel(info.shape) * size != info.nbytes:  # 要素数 × 1要素のバイト数 が長さと合わない
            plan.broken.append(f"{info.name}: 形 {list(info.shape)} と長さ {info.nbytes} バイトが合いません")  # 壊れているキーとして記録する。list(タプル) は表示を [a, b] にするため
            continue  # 次のキーへ
        if info.start + info.nbytes > src.file_size:  # ファイルの外を指している
            plan.broken.append(f"{info.name}: データがファイルの外を指しています")  # 壊れているキーとして記録する
            continue  # 次のキーへ
        if name in fused:  # 3つに分ける対象
            rows = info.shape[0] if info.shape else 0  # [0] は最初の要素（先頭の次元＝行数）。形が空のタプルなら 0
            if rows % 3 or info.nbytes % 3:  # % は割り算の余り。0 は偽、0 以外は真なので「3 で割り切れなければ」
                plan.split_errors.append(f"{info.name}: 形 {list(info.shape)} は3つに分けられません")  # 分けられないキーとして記録する
                continue  # 次のキーへ
            part = info.nbytes // 3  # // は切り捨ての割り算。1つ分のバイト数
            shape = (rows // 3, *info.shape[1:])  # ( , ) でタプルを作る。*x はリストやタプルの中身をその場に並べる。(行数/3, 残りの次元...) の形
            parts = [OutTensor(n, info.dtype, shape, src.path, info.start + j * part, part, info.name)  # q・k・v の3つを作るリスト内包表記。[ の中なら次の行に続けて書ける
                     for j, n in enumerate(fused[name])]  # (番号 j, 名前 n) の順に q・k・v を取り出し、行の 0〜1/3、1/3〜2/3、2/3〜最後 を割り当てる
            plan.fused_count += 1  # += は「自分に足す」。分けた数を数える
        else:  # else: は if の条件が偽のとき。分けないキーは、名前だけ合わせてそのまま書き出す
            parts = [OutTensor(name, info.dtype, info.shape, src.path, info.start, info.nbytes, info.name)]  # [ ] で要素1つだけのリストを作る
        for t in parts:  # 書き出すテンソルを1つずつ
            if t.name in seen:  # すでに同じ名前がある（qkv と q が両方あるなど）
                plan.duplicates.append(f"{t.name}: {seen[t.name]} と {t.src_name} が同じ名前になります")  # 重複として記録する
                continue  # 次へ
            seen[t.name] = t.src_name  # 名前を覚える
            plan.tensors.append(t)  # 計画に加える
    return plan  # できた計画を返す


def validate(plan: Plan, expected: dict) -> Report:  # Plan と dict を受け取り、Report を返す関数
    """書き出す予定のキーと形を、基準の transformer と突き合わせる"""
    out = {t.name: t for t in plan.tensors}  # {キー: 値 for ...} は辞書内包表記。名前 → OutTensor の dict を作る
    out_names, exp_names = set(out), set(expected)  # 2つの集合を一度に作る
    return Report(  # Report を作って返す。( を開いたまま改行し、引数を1つずつ書く
        missing=sorted(exp_names - out_names - IGNORED_BY_LOADERS),  # - は集合の差（左にあって右に無いもの）
        extra=sorted(out_names - exp_names - IGNORED_BY_LOADERS),  # 基準に無い余分なキー（上と同じ書き方）
        shape_mismatch=[(n, out[n].shape, expected[n].shape) for n in sorted(out_names & exp_names)  # & は集合の積（両方にあるもの）。形が違うキーのリスト内包表記で、次の行の if に続く
                        if tuple(out[n].shape) != tuple(expected[n].shape)],  # 形をタプルにそろえて比べ、違うものだけ残す
        dtype_diff=[(n, out[n].dtype, expected[n].dtype) for n in sorted(out_names & exp_names)  # 型が違うキー（上と同じ書き方で、次の行に続く）
                    if out[n].dtype != expected[n].dtype],  # 型の違いは警告だけにする
        ignored=sorted((out_names ^ exp_names) & IGNORED_BY_LOADERS),  # ^ は対称差（どちらか片方にだけあるもの）
    )  # Report( の引数を閉じる


def human(nbytes: int) -> str:  # int を受け取り、文字列を返す関数
    """バイト数を人が読みやすい GB 表記にする"""
    return f"{nbytes / GB:.2f} GB"  # / はふつうの割り算（小数になる）。{式:.2f} は「小数点以下2桁で表示」の書式


def print_layout(src: Header, plan: Plan) -> None:  # -> None は「何も返さない」
    """読み取った src の形式を表示する"""
    total = sum(t.nbytes for t in plan.tensors)  # sum に (式 for ...) を渡すと合計になる
    print(f"入力: {src.path}（{human(src.file_size)}、テンソル {len(src.tensors)} 個）")  # print(文字列) は標準出力に1行出す。{} の中では関数も呼べる（human(...) の結果を埋め込む）
    print(f"  接頭辞: {plan.prefix or 'なし'}")  # {A or 'なし'} で、接頭辞が "" なら「なし」を埋め込む。f 文字列の中の文字列は ' で囲む（" と区別するため）
    print(f"  q/k/v がまとまった形式: {'はい' if plan.fused_count else 'いいえ'}（分けるもの {plan.fused_count} 個）")  # {A if 条件 else B} で、分けたものが1つでもあれば「はい」を埋め込む
    print(f"  書き出すテンソル: {len(plan.tensors)} 個、{human(total)}")  # 個数と合計の大きさを埋め込んで出す
    samples = [t for t in plan.tensors if t.src_name != t.name][:6]  # 名前が変わるものだけのリストを作り、[:6] で先頭から最大6個に切る
    if samples:  # 1つでもあれば
        print("  キーの対応（例）:")  # 埋め込みの無いふつうの文字列を出す
        for t in samples:  # 例を1つずつ
            print(f"    {t.src_name} → {t.name} {list(t.shape)}")  # 元の名前 → 新しい名前 [形] を埋め込んで出す


def print_report(plan: Plan, report: Report, limit: int = 20) -> bool:  # limit: int = 20 は「省略したら 20」の既定値付き引数
    """突き合わせの結果を表示し、問題が無ければ True を返す"""

    def show(title: str, items: list) -> None:  # 関数の中で定義した関数（この関数の中だけで使える）。外側の limit もそのまま使える
        if items:  # 中身があるときだけ
            print(f"  {title}: {len(items)} 個")  # 見出しと個数を出す
            for item in items[:limit]:  # 多すぎると読めないので limit 個まで
                print(f"    - {item}")  # 1つずつ「- 中身」の形で出す
            if len(items) > limit:  # 省略した数を知らせる
                print(f"    …ほか {len(items) - limit} 個")  # {} の中で引き算した結果を埋め込む

    problems = plan.broken or plan.split_errors or plan.duplicates or not report.ok  # どれか1つでも中身があれば問題あり（真）
    print("基準（transformer）との突き合わせ: " + ("問題あり" if problems else "一致しました"))  # + は文字列の連結。( ) で A if 条件 else B を先に計算する
    show("壊れているキー", plan.broken)  # 中で定義した show を呼ぶ
    show("3つに分けられないキー", plan.split_errors)  # show を呼ぶ
    show("同じ名前になるキー", plan.duplicates)  # show を呼ぶ
    show("足りないキー（基準にあって変換後に無い）", report.missing)  # show を呼ぶ
    show("余分なキー（変換後にあって基準に無い）", report.extra)  # show を呼ぶ
    show("形が違うキー", [f"{n}: 変換後 {list(a)} / 基準 {list(b)}" for n, a, b in report.shape_mismatch])  # 3つ組を (n, a, b) で受け取り、表示用の文字列のリストにして渡す
    if report.dtype_diff:  # 型の違いは止めずに知らせる
        show("型が違うキー（警告だけ。読み込み側で変換されます）", [f"{n}: {a} / 基準 {b}" for n, a, b in report.dtype_diff])  # 上と同じ書き方で文字列のリストにする
    if report.ignored:  # 読み込み側が捨てるキー
        show("片方にしか無いが、mflux・felix 版とも読み込み時に捨てるキー（問題なし）", report.ignored)  # show を呼ぶ
    return not problems  # 問題が無ければ True を返す


def plan_shards(tensors: list, shard_bytes: int) -> list:  # リストと int を受け取り、リスト（シャードごとのリスト）を返す関数
    """テンソルを、1つが shard_bytes を超えないようにシャードへ分ける（1つで超えるテンソルは単独で入れる）"""
    shards, current, size = [], [], 0  # 3つを一度に入れる。シャードの一覧、作っている途中のシャード、その大きさ
    for t in tensors:  # 書き出す順に
        if current and size + t.nbytes > shard_bytes:  # 途中のシャードがあり、入れるとあふれるなら、今のシャードを閉じる
            shards.append(current)  # 一覧の最後に足す
            current, size = [], 0  # 新しいシャードを始める
        current.append(t)  # 今のシャードに入れる
        size += t.nbytes  # 大きさを足す
    if current:  # 最後のシャードを忘れずに足す
        shards.append(current)  # 一覧の最後に足す
    return shards  # シャードの一覧を返す


def header_bytes(tensors: list) -> bytes:  # リストを受け取り、bytes（バイト列）を返す関数
    """シャードのヘッダー（先頭8バイトの長さ + JSON）を作る。データが8バイト境界から始まるよう空白で埋める"""
    header = {"__metadata__": {"format": "pt"}}  # dict の中に dict を入れられる。diffusers / safetensors と同じメタデータ
    offset = 0  # データ部分の中での位置
    for t in tensors:  # テンソルを順に詰めて並べる（隙間を空けると safetensors の読み込みでエラーになる）
        header[t.name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [offset, offset + t.nbytes]}  # dict[キー] = 値 で1つ足す。位置は [開始, 終了]
        offset += t.nbytes  # 大きさを足していく
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")  # json.dumps は dict を JSON の文字列にする。separators で余分な空白を無くし、ensure_ascii=False で日本語をそのまま書く。.encode でバイト列にする
    raw += b" " * (-(8 + len(raw)) % 8)  # b" " はバイト列の空白。バイト列 * 数 でその数だけくり返す。-x % 8 で「8の倍数にするのに足りない数」（0〜7）を出す
    return struct.pack("<Q", len(raw)) + raw  # pack は unpack の逆で、数を8バイトにする。それを先頭に付けたバイト列を返す


def copy_range(src_f, dst_f, start: int, nbytes: int) -> None:  # 型ヒントの無い引数（src_f、dst_f）も書ける。開いたファイルを受け取り、何も返さない
    """src_f の start から nbytes バイトを、dst_f の今の位置へ CHUNK ずつコピーする"""
    src_f.seek(start)  # seek は読む位置を動かす
    left = nbytes  # 残りのバイト数
    while left > 0:  # while 条件: は条件が真の間くり返す
        buf = src_f.read(min(CHUNK, left))  # min は小さいほうを返す。最大 64 MiB ずつ読む
        if not buf:  # 空のバイト列は偽。何も読めない = ファイルが途中で終わっている
            raise ConvertError(f"{src_f.name} が途中で終わっています")  # ConvertError を投げる
        dst_f.write(buf)  # write でそのまま書く（型に関係なくバイトのままコピーする）
        left -= len(buf)  # -= は「自分から引く」。残りを減らす


def write_shards(shards: list, tdir: Path) -> dict:  # シャードの一覧と書き出し先を受け取り、dict を返す関数
    """シャードを書き出し、キー → シャード名 の dict を返す"""
    weight_map = {}  # 索引ファイルに書く対応表
    n = len(shards)  # シャードの数
    handles = {}  # コピー元ファイル → 開いたファイル（同じファイルを何度も開かないため）
    try:  # try: の中で例外が起きても、下の finally: の中は必ず実行される
        for i, shard in enumerate(shards, start=1):  # enumerate に start=1 を付けると番号を 1 から数える
            name = SHARD_NAME.format(i=i, n=n)  # 文字列.format(名前=値) で書式の {i:05d} などに値を入れてファイル名を作る
            t0 = time.monotonic()  # 開始時刻（時計を戻しても狂わない時計）
            with (tdir / name).open("wb") as out:  # "wb" はバイナリ書き込み。( ) で先にパスをつなげてから open を呼ぶ
                out.write(header_bytes(shard))  # 先にヘッダーを書く
                for t in shard:  # データを順に書く
                    if t.src not in handles:  # まだ開いていないコピー元なら開く
                        handles[t.src] = t.src.open("rb")  # 開いて dict に覚えておく
                    copy_range(handles[t.src], out, t.start, t.nbytes)  # バイト列をそのままコピー
                    weight_map[t.name] = name  # どのシャードに入れたかを記録
            size = sum(t.nbytes for t in shard)  # このシャードのデータの大きさ
            print(f"  [{i}/{n}] {name}  {human(size)}  {len(shard)} 個  {time.monotonic() - t0:.1f} 秒", flush=True)  # {式:.1f} は小数点以下1桁。flush=True で、ためずにすぐ画面へ出す（長い処理の途中経過が見える）
    finally:  # 例外があってもなくても最後に必ず実行する
        for h in handles.values():  # 開いたファイルを全部
            h.close()  # 閉じる
    return weight_map  # キー → シャード名 の対応表を返す


def link_others(base: Path, out: Path) -> list:  # Path を2つ受け取り、リストを返す関数
    """基準の snapshot にある transformer/ 以外の項目へ、out にシンボリックリンクを作る"""
    made = []  # 作ったリンクの (名前, リンク先)
    for entry in sorted(Path(base).iterdir()):  # iterdir はフォルダの中身を1つずつ出す
        if entry.name == "transformer" or entry.name.startswith("."):  # transformer は自分で作る。. で始まる隠しファイルは要らない
            continue  # 次の項目へ
        target = entry.resolve()  # resolve はシンボリックリンクをたどった先の絶対パスにする（HF キャッシュは blobs/ へのリンク）
        if not target.exists():  # リンク切れは作らない
            print(f"  注意: {entry} のリンク先がありません。飛ばします", file=sys.stderr)  # file=sys.stderr を付けると標準出力ではなく標準エラー出力に出す（注意やエラー用）
            continue  # 次の項目へ
        os.symlink(target, out / entry.name)  # out/名前 → リンク先 のシンボリックリンクを作る
        made.append((entry.name, target))  # (名前, リンク先) のタプルをリストの最後に足す
    return made  # 作ったリンクの一覧を返す


def is_empty_dir(path: Path) -> bool:  # Path を受け取り、True / False を返す関数
    """空のフォルダなら True"""
    return path.is_dir() and not any(path.iterdir())  # any は「1つでも真があれば True」。フォルダで、中身が1つも無ければ True を返す


def out_problem(out: Path, force: bool) -> str | None:  # -> str | None は「文字列か None を返す」という型ヒント（| は「または」）
    """--out に書き出せない理由を返す。書き出せるなら None。convert と --dry-run の両方で使う"""
    if out.is_symlink():  # out 自体がシンボリックリンクだと、置き換えるときに危ない
        return f"{out} はシンボリックリンクです。別の場所を指定してください"  # 理由の文字列を返す
    if out.exists() and not out.is_dir():  # ファイルがあるなら、--force でも置き換えない
        return f"{out} はフォルダではありません"  # 理由の文字列を返す
    if out.exists() and not is_empty_dir(out) and not force:  # 中身のある out は、--force が無ければ上書きしない
        return f"{out} はすでにあり、空ではありません。上書きするなら --force を付けてください"  # 理由の文字列を返す
    return None  # None は「何も無い」を表す値。書き出せる


def leftovers(out: Path) -> list:  # Path を受け取り、リストを返す関数
    """前の変換が途中で止まったときに残った .<out の名前>.partial-* / .old-* を探す"""
    if not out.parent.is_dir():  # .parent は1つ上のフォルダ。まだ無ければ残りも無い
        return []  # 空のリストを返す
    heads = (f".{out.name}.partial-", f".{out.name}.old-")  # 探す名前の頭2つのタプル。convert の tmp と old と同じ形
    return sorted(p for p in out.parent.iterdir() if p.name.startswith(heads))  # startswith にタプルを渡すと「どれかで始まれば True」。名前に [ などがあっても glob と違って取り違えない


def next_commands(out: Path) -> str:  # Path を受け取り、文字列を返す関数
    """変換のあとに試すコマンドを返す"""
    prompt = "1girl, solo, mature female, long hair, white shirt, cherry blossoms, outdoors, smile, looking at viewer"  # 試しに使うプロンプト（モデルカードにある Danbooru タグの書き方）
    return "\n".join([  # "\n".join(リスト) は、リストの文字列を改行でつないだ1つの文字列にする。[ を開いたまま次の行へ続く
        "次に試すコマンド（mflux）:",  # リストの1要素（1行分）
        f"  mflux-generate-moss-image --model {out} --base-model moss-image-base -q 8 \\",  # 文字列の中の \\ は文字の \ 1つ（シェルの行継続）
        f"    --prompt \"{prompt}\" --seed 42 --steps 30 --guidance 4 --width 768 --height 1152 --output mossyume_mflux.png",  # 文字列の中の \" は文字の " 1つ
        "次に試すコマンド（felix 版。--turbo は付けない）:",  # 1行分の文字列
        f"  moss-mlx --model 8bit --transformer {out / 'transformer'} --dit-quant 8 \\",  # {out / 'transformer'} は Path をつなげた結果を埋め込む
        f"    --seed 42 --steps 30 --guidance 4 --width 768 --height 1152 -o mossyume_felix.png -- \"{prompt}\"",  # felix 版のコマンドの2行目
    ])  # リストの ] と join( の ) を閉じる


def convert(src: Header, plan: Plan, base: Path, out: Path, shard_bytes: int, force: bool) -> None:  # 引数6つを受け取り、何も返さない関数
    """一時フォルダに書き出してから、最後に out へ名前を変える"""
    out = out.expanduser().absolute()  # ~ を展開し、絶対パスにする（メソッドを . で続けて呼べる）
    problem = out_problem(out, force)  # 書き出せない理由（無ければ None）
    if problem:  # None は偽、空でない文字列は真なので「理由があれば」
        raise ConvertError(problem)  # その理由で ConvertError を投げる
    left = leftovers(out)  # 前の変換の残り
    if left:  # 1つでもあれば知らせる（消すのは中身を確かめてからにしてもらうので、ここでは消さない）
        print("注意: 前の変換が途中で止まったときの残りがあります。中身を確かめてから消してください"  # 文字列を2行に分けて書くと、つながって1つの文字列になる。次の行へ続く
              "（.old- のものは --force で置き換える前の古いフォルダです）:", file=sys.stderr)  # 標準エラー出力に出す
        for p in left:  # 残りを1つずつ
            print(f"  {p}", file=sys.stderr)  # パスを標準エラー出力に出す
    out.parent.mkdir(parents=True, exist_ok=True)  # mkdir はフォルダを作る。parents=True で途中のフォルダも作り、exist_ok=True であってもエラーにしない
    total = sum(t.nbytes for t in plan.tensors)  # 書き出す量
    free = shutil.disk_usage(out.parent).free  # disk_usage(場所).free で書き出し先の空き容量
    if free < total + 64 * 1024 * 1024:  # < は「より小さい」。64 MiB の余裕を見て足りるか
        raise ConvertError(f"空き容量が足りません（必要 {human(total)}、空き {human(free)}）")  # ConvertError を投げる
    tmp = out.parent / f".{out.name}.partial-{os.getpid()}"  # 途中のフォルダ。getpid は今のプロセス番号（同時に動いてもぶつからない）
    old = out.parent / f".{out.name}.old-{os.getpid()}"  # --force のとき、古い out を一時的に置く場所
    try:  # try: の中で例外が起きたら、下の except: へ進む
        tdir = tmp / "transformer"  # 書き出す transformer フォルダ
        tdir.mkdir(parents=True)  # 途中のフォルダごと作る（exist_ok が無いので、すでにあればエラー）
        shards = plan_shards(plan.tensors, shard_bytes)  # シャードに分ける
        print(f"書き出し中: {len(plan.tensors)} 個、{human(total)} を {len(shards)} 個のシャードへ")  # 個数・大きさ・シャード数を埋め込んで出す
        weight_map = write_shards(shards, tdir)  # シャードを書く
        index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}  # 索引の中身。sorted で (キー, 値) を名前順に並べ、dict(...) で dict に戻す
        (tdir / INDEX_NAME).write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")  # write_text は文字列をファイルに書く。indent=2 で読みやすく整形
        shutil.copyfile(base / "transformer" / "config.json", tdir / "config.json")  # copyfile(元, 先) でファイルをコピー。設定は基準のものをそのまま使う
        links = link_others(base, tmp)  # vae/ などへのリンクを作る
        if out.exists():  # 空のフォルダか、--force で置き換える古いフォルダがある
            os.rename(out, old)  # rename(元, 先) で名前を変える。いったん別名にどける
        os.rename(tmp, out)  # 書き終わったので、一時フォルダを本来の名前にする（ここで初めて完成形が見える）
    except BaseException:  # except 型: でその型の例外を受け取る。BaseException はすべての例外（Ctrl+C の中断を含む）
        shutil.rmtree(tmp, ignore_errors=True)  # rmtree はフォルダを中身ごと消す。ignore_errors=True で、消せなくてもエラーにしない
        if old.exists() and not out.exists():  # どけた古いフォルダがあれば戻す
            os.rename(old, out)  # 元の名前に戻す
        raise  # raise だけを書くと、受け取った同じ例外をそのまま上に投げ直す
    shutil.rmtree(old, ignore_errors=True)  # 置き換えた古いフォルダを消す（中のリンクはたどらずリンクだけ消える）
    print(f"\n完了: {out}")  # 文字列の中の \n は改行。空行を1つ入れてから出す
    print(f"  transformer/: シャード {len(set(weight_map.values()))} 個、{INDEX_NAME}、config.json")  # set(...) で重複を除いてシャードの数を数える
    for name, target in links:  # 作ったリンクを (名前, リンク先) で受け取る
        print(f"  {name} → {target}")  # 名前 → リンク先 を出す
    print()  # 引数なしの print() は空行を出す
    print(next_commands(out))  # 関数が返した複数行の文字列をそのまま出す


def parse_args(argv: list | None) -> argparse.Namespace:  # list | None は「リストか None」。argparse.Namespace は parse_args が返す、引数の値の入れ物
    """コマンドラインの引数を読む"""
    p = argparse.ArgumentParser(description="MossYume（ComfyUI 形式の1ファイル）を diffusers 形式の transformer/ に変換する")  # 引数を読む道具を作る。description は --help に出る説明
    p.add_argument("--src", required=True, help="MossYume の .safetensors（例: MossYume_v02.safetensors）")  # add_argument で引数を1つ登録する。required=True は「省略できない」、help は --help に出る説明
    p.add_argument("--base", required=True, help="MOSS-Image Base（か SFT）の snapshot フォルダ。transformer/config.json があるところ")  # 省略できない引数（上と同じ書き方）
    p.add_argument("--out", help="書き出すフォルダ（--dry-run のときは省略できる）")  # required が無いので省略できる。省略すると None
    p.add_argument("--dry-run", action="store_true", help="形式と突き合わせの結果だけを表示し、何も書かない")  # action="store_true" は「付けたら True、付けなければ False」。- は _ に変わり args.dry_run で読む
    p.add_argument("--shard-size-gb", type=float, default=DEFAULT_SHARD_GB, help="シャード1つの大きさ（GB、既定 5）")  # type=float で小数に変換する。default は省略したときの値
    p.add_argument("--force", action="store_true", help="中身のある --out を置き換える")  # 付けたら True
    args = p.parse_args(argv)  # 登録した引数を読む。argv が None ならコマンドラインから読む
    if not args.dry_run and not args.out:  # 書き出すのに --out が無い
        p.error("--out を指定してください（--dry-run のときだけ省略できます）")  # error はメッセージを出して終了コード 2 でプログラムを終える
    if args.shard_size_gb <= 0:  # 0 以下のシャードは作れない
        p.error("--shard-size-gb は 0 より大きくしてください")  # メッセージを出して終了コード 2 で終える
    return args  # 読んだ引数の値（args.src などで読める）を返す


def main(argv: list | None = None) -> int:  # 型ヒントと既定値を両方書く形。省略したら None（コマンドラインから読む）。-> int は終了コードを返すこと
    """入口。終了コードを返す（0: 成功、1: キーが一致しない、2: そのほかのエラー）"""
    args = parse_args(argv)  # 引数を読む
    try:  # try: の中で ConvertError が起きたら、下の except へ進む
        src = read_header(Path(args.src).expanduser())  # MossYume のヘッダーを読む
        base = Path(args.base).expanduser()  # 基準の snapshot フォルダ
        expected, _config = read_base(base)  # 返ってきたタプルを2つに分けて受け取る。_ で始まる名前は「使わない値」の目印
        plan = build_plan(src, expected)  # 書き出し計画を作る
        print_layout(src, plan)  # 形式を表示
        print(f"基準: {base / 'transformer'}（テンソル {len(expected)} 個）")  # 基準のフォルダとテンソルの数を埋め込んで出す
        report = validate(plan, expected)  # 基準と突き合わせる
        if not print_report(plan, report):  # 結果を表示し、False（問題あり）が返ってきたら
            print("\n一致しないので書き出しません。上の一覧を確認してください。", file=sys.stderr)  # 改行してから標準エラー出力に出す
            return 1  # 1 を返す。最後の行の sys.exit(main()) が、この値を終了コードにしてプログラムを終える（1: 一致しない）
        if args.dry_run:  # 確認だけなら
            print("\n--dry-run なので何も書きませんでした。")  # 改行してから標準出力に出す
            if args.out:  # 書き出し先が分かっていれば
                out = Path(args.out).expanduser().absolute()  # convert と同じく ~ を展開して絶対パスにする
                problem = out_problem(out, args.force)  # 本番で止まる理由（無ければ None）
                if problem:  # 理由があれば、本番の前に知らせる
                    print(f"注意: このままでは本番の変換は止まります。{problem}", file=sys.stderr)  # 理由を埋め込んで標準エラー出力に出す
                print(next_commands(out))  # 次のコマンドも出しておく
            return 0  # 終了コード 0（成功）を返す
        convert(src, plan, base, Path(args.out), int(args.shard_size_gb * GB), args.force)  # 書き出す。int(...) で小数を切り捨てて整数にする
        return 0  # 終了コード 0（成功）を返す
    except ConvertError as e:  # except 型 as 変数: で、投げられた例外を e として受け取る
        print(f"エラー: {e}", file=sys.stderr)  # {e} で例外のメッセージを埋め込み、標準エラー出力に出す
        return 2  # 終了コード 2（そのほかのエラー）を返す


if __name__ == "__main__":  # __name__ は、直接実行したときだけ "__main__" になる。import されたときは下を動かさない
    sys.exit(main())  # sys.exit(数) で、その数を終了コードにしてプログラムを終える
