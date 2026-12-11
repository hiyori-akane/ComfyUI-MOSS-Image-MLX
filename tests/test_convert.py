"""convert_mossyume.py のテスト。標準ライブラリだけで動く。

小さな偽の safetensors（次元 4、2層、BF16）を手で作って変換し、バイト列が正しく分かれるかなどを確かめる。
リポジトリの一番上で  python3 -m unittest discover -s tests -v  で動かす（ノードのテストと一緒に動く）。
"""
import contextlib  # import 名前 で標準ライブラリを読み込む。contextlib には標準出力の行き先を一時的に変える道具（redirect_stdout）がある
import io  # 文字列をファイルのように扱う StringIO がある
import json  # JSON の読み書き
import os  # シンボリックリンクを作る・読む
import struct  # 数値とバイト列の変換
import subprocess  # 別のプロセスとしてスクリプトを実行する
import sys  # 今の Python の場所（sys.executable）など
import tempfile  # テストごとの使い捨てフォルダを作る
import unittest  # Python 標準のテストの仕組み
from pathlib import Path  # from モジュール import 名前 で、Path だけを直接使えるようにする

TOOL_DIR = Path(__file__).resolve().parent.parent / "tools"  # __file__ はこのファイルの場所。resolve で絶対パスにし、.parent を2回たどって tests/ の1つ上（リポジトリの一番上）にする。/ "tools" でその下の tools/ フォルダにする
sys.path.insert(0, str(TOOL_DIR))  # sys.path は import で探す場所のリスト。insert(0, 値) で先頭に足す（どこから実行しても import できるように）

import convert_mossyume as cm  # noqa: E402  # import 名前 as 別名 で、cm という短い名前で使えるようにする。noqa は「ファイルの途中で import している」という書式の警告を無視する印

D = 4  # 偽のモデルの次元（本物は 3072）。全部大文字の名前は定数の目印
LAYERS = 2  # 偽のモデルの層数（本物は 42）


def pattern(seed: int, count: int) -> bytes:  # def 名前(引数: 型) -> 戻り値の型: で関数を作る。int を2つ受け取り、bytes（バイト列）を返す
    """BF16 の要素 count 個分の、見分けのつくバイト列を作る（要素 i は seed*1000+i の 16 ビット値）"""
    return b"".join(struct.pack("<H", (seed * 1000 + i) & 0xFFFF) for i in range(count))  # "<H" は符号なし16ビット。& 0xFFFF で下16ビットだけ残す。range(count) は 0〜count-1。b"".join(...) でバイト列をつないで返す


def base_tensors() -> list:  # 引数なしで、リストを返す関数
    """基準（Base）の transformer にあるテンソル。(名前, 型, 形) のリスト"""
    items = []  # 空のリスト
    for n in range(LAYERS):  # for 変数 in 並び: はくり返し。range(2) は 0, 1
        items.append((f"layers.{n}.norm1.weight", "BF16", [D]))  # append はリストの最後に足す。(a, b, c) のタプルを1つ足す。f"...{n}..." は f 文字列で n の値を埋め込む
        for p in ("q", "k", "v", "o"):  # タプルも for で回せる。注意機構の4つの射影
            items.append((f"layers.{n}.proj.{p}.weight", "BF16", [D, D]))  # q・k・v・o の重みを足す
        items.append((f"layers.{n}.proj.ffn_up_gate.weight", "BF16", [4 * D, D]))  # FFN の重みを足す
    items.append(("text_embedder.blocks.0.qkv.weight", "BF16", [3 * D, D]))  # 基準でも1つのままのキー。分けてはいけない
    items.append(("shared_block_modulation.weight", "BF16", [6 * D, D]))  # 変調の重みを足す
    items.append(("rope.bands", "F32", [2]))  # 読み込み側が捨てる定数（基準にだけある）
    return items  # return 値 で呼び出し元へ返す。作ったリストを返す


def fused_tensors() -> list:  # 引数なしで、リストを返す関数
    """MossYume の形（q/k/v が1つにまとまっている）のテンソル"""
    out = []  # 結果のリスト
    for name, dtype, shape in base_tensors():  # 3つ組を name, dtype, shape の3つに分けて受け取る
        if name == "rope.bands":  # if 条件: は条件が真のときだけ下を動かす。== は「等しい」。MossYume には無い想定
            continue  # continue でこの周回の残りを飛ばし、次の周回へ
        if ".proj.k." in name or ".proj.v." in name:  # in は「含まれるか」、or はどちらかが真なら真。k と v は q の所でまとめて足す
            continue  # 次へ
        if ".proj.q." in name:  # q を qkv に置き換える
            out.append((name.replace(".proj.q.", ".proj.qkv."), dtype, [3 * D, D]))  # replace(古い, 新しい) は文字列の置き換え。行が3倍の形にする
        else:  # else: は if の条件が偽のとき
            out.append((name, dtype, shape))  # そのほかはそのまま足す
    return out  # できたリストを返す


def write_st(path: Path, items: list, seed0: int = 1) -> dict:  # seed0: int = 1 は「省略したら 1」の既定値付き引数。dict を返す
    """items から safetensors を手で書き、名前 → データのバイト列 を返す（ヘッダーはわざと詰めない）"""
    header, blobs, offset = {}, [], 0  # 3つを一度に入れる。ヘッダーの dict、データのリスト、位置
    for i, (name, dtype, shape) in enumerate(items):  # enumerate は (番号, 要素) を出す。(a, (b, c, d)) の形で入れ子のタプルを一度に受け取る
        count = 1  # 要素数（掛け算の初期値）
        for s in shape:  # 次元を1つずつ
            count *= s  # *= は「自分に掛ける」
        size = cm.DTYPE_SIZES.get(dtype, 2)  # get(キー, 既定値) は、キーが無いとき既定値を返す。知らない型（テスト用）は 2 バイトとして作る
        data = pattern(seed0 + i, count * size // 2)  # // は切り捨ての割り算。2バイト単位の模様を、必要なバイト数分作る
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}  # d[キー] = 値 で dict に1つ分のヘッダーを足す
        blobs.append((name, data))  # (名前, データ) を足す
        offset += len(data)  # += は「自分に足す」。位置を進める
    raw = json.dumps(header).encode()  # json.dumps で JSON の文字列にし、.encode() でバイト列にする
    path.parent.mkdir(parents=True, exist_ok=True)  # 親フォルダを作る（途中のフォルダも作り、あってもエラーにしない）
    with path.open("wb") as f:  # with ... as f: は開いたファイルを f として使い、ブロックを抜けたら必ず閉じる。"wb" はバイナリ書き込み
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(d for _, d in blobs))  # 長さ8バイト + ヘッダー + データ。_ は使わない値（名前）の目印
    return dict(blobs)  # [(名前, データ), ...] を dict(...) で dict にして返す


def read_all(tdir: Path) -> dict:  # Path を受け取り、dict を返す関数
    """書き出された transformer/ の全シャードを読み、名前 → (型, 形, バイト列) を返す"""
    index = json.loads((tdir / cm.INDEX_NAME).read_text())  # Path は / でつなげられる。read_text でファイルを文字列で読み、json.loads で dict にする
    out = {}  # 結果を入れる空の dict
    for shard in sorted(set(index["weight_map"].values())):  # d["キー"] で値を取り出す。values() は値だけ。set で重複を除き、sorted で名前順にする
        h = cm.read_header(tdir / shard)  # 変換スクリプト自身の読み込み関数で読み直す
        with (tdir / shard).open("rb") as f:  # "rb" はバイナリ読み込み
            for t in h.tensors.values():  # テンソルごとに
                f.seek(t.start)  # seek で読む位置をデータの先頭へ動かす
                out[t.name] = (t.dtype, list(t.shape), f.read(t.nbytes))  # (型, 形, 中身) のタプルを入れる
    return out  # 名前 → (型, 形, バイト列) を返す


def run(*argv) -> tuple:  # *argv は、渡された引数をいくつでもまとめてタプルで受け取る。タプルを返す
    """main を呼び、(終了コード, 標準出力, 標準エラー) を返す"""
    out, err = io.StringIO(), io.StringIO()  # 出力をためる入れ物を2つ作る
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):  # with A, B: で2つを同時に使う。この中の print の行き先を入れ物に変える
        code = cm.main([str(a) for a in argv])  # [式 for ...] はリスト内包表記。引数をすべて文字列にして main に渡す
    return code, out.getvalue(), err.getvalue()  # getvalue でためた文字列を取り出し、3つをタプルで返す


class ConvertTest(unittest.TestCase):  # class 名前(親): でクラスを作る。unittest.TestCase を引き継ぐと、test_ で始まるメソッドが1つずつテストになる
    def setUp(self):  # setUp という名前のメソッドは、各テストの前に自動で呼ばれる。self は「このテストのオブジェクト自身」
        """各テストの前に、使い捨てのフォルダに偽の基準 snapshot と MossYume を作る"""
        self.tmp = tempfile.TemporaryDirectory()  # self.名前 = 値 でオブジェクトに覚えさせると、ほかのメソッドからも self.tmp で読める。使い捨てフォルダを作る
        self.d = Path(self.tmp.name)  # そのパス
        self.base = self.d / "snapshots" / "abc123"  # HF キャッシュの snapshot に似せた場所
        write_st(self.base / "transformer" / "diffusion_pytorch_model.safetensors", base_tensors(), seed0=50)  # 名前=値 で既定値付きの引数を指定する。基準の重み（中身は使わない）
        (self.base / "transformer" / "config.json").write_text('{"dim": 4}\n')  # write_text は文字列をファイルに書く。基準の設定
        (self.base / "vae").mkdir()  # vae フォルダ（本物のフォルダ）を作る
        (self.base / "vae" / "diffusion_pytorch_model.safetensors").write_bytes(b"vae")  # write_bytes はバイト列を書く。中身はダミー
        blobs = self.d / "blobs"  # HF キャッシュの blobs/ に似せた場所
        blobs.mkdir()  # フォルダを作る
        (blobs / "deadbeef").write_text('{"_class_name": "MOSSImage"}')  # リンク先になる実体のファイル
        os.symlink("../../blobs/deadbeef", self.base / "model_index.json")  # symlink(行き先, リンクの場所)。HF と同じく、相対パスのシンボリックリンクにする
        (self.base / ".cache").mkdir()  # 隠しフォルダ（リンクしてはいけない）
        self.src = self.d / "MossYume_v02.safetensors"  # 入力のファイルの場所
        self.out = self.d / "out" / "MossYume-v02-diffusers"  # 書き出し先

    def tearDown(self):  # tearDown という名前のメソッドは、各テストの後に自動で呼ばれる
        """各テストの後に、使い捨てフォルダを消す"""
        self.tmp.cleanup()  # cleanup で使い捨てフォルダを中身ごと消す

    def convert(self, *extra):  # テストではない補助のメソッド（test_ で始まらない）。*extra で足す引数をタプルで受け取る
        """標準の引数で変換する。extra で引数を足せる"""
        return run("--src", self.src, "--base", self.base, "--out", self.out, *extra)  # 呼ぶ側の *extra はタプルの中身をその場に並べる。run の結果をそのまま返す

    def test_fused_split_is_byte_exact(self):  # test_ で始まるメソッドが1つのテストになる
        """qkv が q・k・v の3つに、バイト単位で正しく分かれる"""
        src = write_st(self.src, fused_tensors())  # MossYume の形の入力を作り、元のバイト列を受け取る
        code, out, err = self.convert()  # self.メソッド() で同じクラスのメソッドを呼ぶ。返ってきた3つを分けて受け取る
        self.assertEqual(code, 0, err)  # assertEqual(a, b, msg) は a と b が等しいことを確かめる。違えばテストは失敗し、msg（ここでは err）を表示する
        got = read_all(self.out / "transformer")  # 書き出された中身
        expected_names = {n for n, _, _ in base_tensors()} - {"rope.bands"}  # {式 for ...} は集合内包表記。- は集合の差。rope.bands は捨てる前提
        self.assertEqual(set(got), expected_names)  # キーの集合が基準と同じ
        for n in range(LAYERS):  # 層ごとに
            qkv = src[f"layers.{n}.proj.qkv.weight"]  # 元のまとめたバイト列
            third = len(qkv) // 3  # 1つ分の長さ
            for j, p in enumerate("qkv"):  # 文字列も for で1文字ずつ回せる。(0, "q"), (1, "k"), (2, "v")
                dtype, shape, data = got[f"layers.{n}.proj.{p}.weight"]  # 変換後の q / k / v を3つに分けて受け取る
                self.assertEqual((dtype, shape), ("BF16", [D, D]))  # 型と形をタプルにまとめて比べる
                self.assertEqual(data, qkv[j * third:(j + 1) * third])  # [a:b] は a から b の手前までのスライス。元の 1/3 ずつと同じバイト列
        self.assertEqual(got["text_embedder.blocks.0.qkv.weight"][2], src["text_embedder.blocks.0.qkv.weight"])  # [2] はタプルの3つ目（バイト列）。分けてはいけないものはそのまま
        self.assertEqual(got["layers.1.proj.o.weight"][2], src["layers.1.proj.o.weight"])  # ほかのキーもそのまま
        self.assertIn("rope.bands", out)  # assertIn(a, b) は a が b に含まれることを確かめる。捨てるキーとして表示している
        self.assertEqual((self.out / "transformer" / "config.json").read_text(), '{"dim": 4}\n')  # 設定がコピーされている

    def test_prefix_is_stripped(self):  # テスト: 接頭辞を取り除く
        """model.diffusion_model. のような接頭辞を見つけて取り除く"""
        items = [("model.diffusion_model." + n, t, s) for n, t, s in fused_tensors()]  # + は文字列の連結。すべてのキーに接頭辞を付ける
        write_st(self.src, items)  # 入力のファイルを作る
        code, out, err = run("--src", self.src, "--base", self.base, "--dry-run")  # まず --out なしの確認だけ
        self.assertEqual(code, 0, err)  # 終了コード 0（成功）であること
        self.assertIn("接頭辞: model.diffusion_model.", out)  # 見つけた接頭辞を表示している
        code, out, err = self.convert()  # 本番の変換
        self.assertEqual(code, 0, err)  # 成功したこと
        names = set(read_all(self.out / "transformer"))  # set(dict) はキーの集合。書き出されたキー
        self.assertIn("layers.0.proj.q.weight", names)  # 集合に含まれることも assertIn で確かめられる。接頭辞が無い名前になっている
        self.assertFalse(any(n.startswith("model.") for n in names))  # assertFalse(x) は x が偽であることを確かめる。any は1つでも真があれば True。接頭辞付きの名前は1つも残っていない

    def test_unfused_passes_through(self):  # テスト: 分かれているものはそのまま
        """すでに q/k/v が分かれていれば、そのままコピーする"""
        items = [x for x in base_tensors() if x[0] != "rope.bands"]  # [式 for x in y if 条件] で条件に合うものだけ残す。x[0] はタプルの最初＝名前。!= は「等しくない」
        src = write_st(self.src, items)  # 入力を作り、元のバイト列を受け取る
        code, out, err = self.convert()  # 変換する
        self.assertEqual(code, 0, err)  # 成功したこと
        self.assertIn("いいえ", out)  # 「まとまった形式: いいえ」と表示
        got = read_all(self.out / "transformer")  # 書き出された中身
        self.assertEqual({k: v[2] for k, v in got.items()}, src)  # {キー: 値 for ...} は辞書内包表記。全キーのバイト列が元と同じ

    def test_missing_key_fails(self):  # テスト: キーが足りない
        """キーが足りなければ、終了コード 1 で何も書かない"""
        items = [x for x in fused_tensors() if x[0] != "layers.1.norm1.weight"]  # 1つ抜く
        write_st(self.src, items)  # 入力のファイルを作る
        code, out, err = self.convert()  # 変換する
        self.assertEqual(code, 1)  # msg を省いた形。不一致として終了コード 1 で止まったこと
        self.assertIn("layers.1.norm1.weight", out)  # 足りないキーの名前を表示している
        self.assertFalse(self.out.exists())  # exists は「あるか」。書き出し先は作られていない

    def test_wrong_shape_fails(self):  # テスト: 形が違う
        """形が違えば、終了コード 1"""
        items = [(n, t, [5 * D, D] if n == "shared_block_modulation.weight" else s) for n, t, s in fused_tensors()]  # A if 条件 else B で、1つだけ形を変える
        write_st(self.src, items)  # 入力のファイルを作る
        code, out, err = self.convert()  # 変換する
        self.assertEqual(code, 1)  # 終了コード 1
        self.assertIn("形が違うキー", out)  # その見出しを表示している
        self.assertFalse(self.out.exists())  # 書き出し先は作られていない

    def test_extra_key_fails_and_real_exit_code(self):  # テスト: 余分なキーと、本当の終了コード
        """余分なキーがあれば、スクリプトとして実行しても終了コードが 0 以外になる"""
        write_st(self.src, fused_tensors() + [("unknown.weight", "BF16", [D])])  # リスト + リスト でつなげて1つ足す
        r = subprocess.run([sys.executable, str(TOOL_DIR / "convert_mossyume.py"), "--src", str(self.src),  # subprocess.run([コマンド, 引数...]) で別のプロセスとして実行する。sys.executable は今の Python。[ の中なので次の行へ続く
                            "--base", str(self.base), "--out", str(self.out)], capture_output=True, text=True)  # capture_output=True で出力を受け取り、text=True で文字列にする
        self.assertEqual(r.returncode, 1)  # returncode は終了コード
        self.assertIn("unknown.weight", r.stdout)  # stdout は受け取った標準出力。余分なキーを表示している
        self.assertFalse(self.out.exists())  # 書き出し先は作られていない

    def test_dry_run_writes_nothing(self):  # テスト: --dry-run は何も書かない
        """--dry-run では何も書かない"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        before = sorted(p.name for p in self.d.iterdir())  # iterdir はフォルダの中身を1つずつ出す。実行前の名前の一覧
        code, out, err = self.convert("--dry-run")  # --dry-run を足して動かす
        self.assertEqual(code, 0, err)  # 成功したこと
        self.assertIn("何も書きませんでした", out)  # そう表示している
        self.assertIn("mflux-generate-moss-image", out)  # 次のコマンドも出している
        self.assertNotIn("本番の変換は止まります", err)  # assertNotIn(a, b) は a が b に含まれないことを確かめる。書き出し先が無いので注意は出ない
        self.assertFalse(self.out.exists())  # 書き出し先が無い
        self.assertFalse(self.out.parent.exists())  # 親フォルダも作っていない
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), before)  # ほかにも何も増えていない

    def test_dry_run_warns_when_out_needs_force(self):  # テスト: --dry-run で、本番に --force が要ることを知らせる
        """中身のある --out に --dry-run すると、本番では --force が要ると知らせる（何も書かない）"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        self.out.mkdir(parents=True)  # 書き出し先を作り
        (self.out / "keep.txt").write_text("old")  # 中身を1つ入れておく
        code, out, err = self.convert("--dry-run")  # --dry-run で動かす
        self.assertEqual(code, 0, err)  # 確認だけなので成功（終了コード 0）
        self.assertIn("本番の変換は止まります", err)  # 本番で止まることを知らせている
        self.assertIn("--force", err)  # --force を案内している
        self.assertEqual([p.name for p in self.out.iterdir()], ["keep.txt"])  # 中身はそのまま
        code, out, err = self.convert("--dry-run", "--force")  # --force も付けて確かめる
        self.assertEqual(code, 0, err)  # 成功
        self.assertNotIn("本番の変換は止まります", err)  # --force があれば注意は出ない

    def test_sharding_writes_correct_index(self):  # テスト: シャードと索引
        """シャードを小さくすると複数に分かれ、索引がすべてのキーを正しく指す"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        code, out, err = self.convert("--shard-size-gb", "0.0000001")  # 0.0000001 GB = 100 バイトのシャード
        self.assertEqual(code, 0, err)  # 成功したこと
        tdir = self.out / "transformer"  # 書き出された transformer/
        index = json.loads((tdir / cm.INDEX_NAME).read_text())  # 索引を読む
        shards = sorted(p.name for p in tdir.glob("*.safetensors"))  # glob はパターンに合うファイルを探す。書かれたシャードの名前
        self.assertGreater(len(shards), 1)  # assertGreater(a, b) は a > b を確かめる。2つ以上に分かれている
        n = len(shards)  # シャードの数
        self.assertEqual(shards, [cm.SHARD_NAME.format(i=i, n=n) for i in range(1, n + 1)])  # range(1, n + 1) は 1〜n。.format で書式に番号を入れ、名前が -0000i-of-0000n の形か比べる
        self.assertEqual(sorted(set(index["weight_map"].values())), shards)  # 索引がすべてのシャードを指す
        total = 0  # データの合計
        for shard in shards:  # シャードを1つずつ
            h = cm.read_header(tdir / shard)  # シャードのヘッダーを読む
            for name, t in h.tensors.items():  # items() は (キー, 値) の組を出す
                self.assertEqual(index["weight_map"][name], shard)  # 索引の行き先が、実際にキーがあるシャード
                total += t.nbytes  # 大きさを足していく
        self.assertEqual(index["metadata"]["total_size"], total)  # ["a"]["b"] で入れ子の dict を2段たどる。合計サイズが合う
        self.assertEqual(len(index["weight_map"]), len(fused_tensors()) + LAYERS * 2)  # qkv 1つが3つになるので、層ごとに2つ増える

    def test_shards_reparse_and_are_aligned(self):  # テスト: シャードの並び方
        """書いたシャードが読み直せて、データが8バイト境界から始まり、隙間なく並ぶ"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        code, _, err = self.convert("--shard-size-gb", "0.0000002")  # 200 バイトのシャード。_ は使わない値（標準出力）
        self.assertEqual(code, 0, err)  # 成功したこと
        for shard in (self.out / "transformer").glob("*.safetensors"):  # シャードを1つずつ
            raw = shard.read_bytes()  # read_bytes でファイル全体をバイト列で読む
            (hl,) = struct.unpack("<Q", raw[:8])  # [:8] は先頭8バイト。unpack の結果は要素1つのタプルなので (x,) = で取り出す。ヘッダーの長さ
            self.assertEqual((8 + hl) % 8, 0)  # % は割り算の余り。データの開始位置が8の倍数
            header = json.loads(raw[8:8 + hl])  # 後ろの空白ごと JSON として読める
            self.assertEqual(header.pop("__metadata__"), {"format": "pt"})  # pop はキーを取り出して消す。メタデータ
            spans = sorted(v["data_offsets"] for v in header.values())  # 各テンソルの [開始, 終了] を開始位置の順に並べる
            self.assertEqual(spans[0][0], 0)  # [0][0] は最初の組の最初の値。データは 0 から始まる
            for a, b in zip(spans, spans[1:]):  # zip は2つのリストを並べて組にする。[1:] は2つ目から。隣どうしを比べる
                self.assertEqual(a[1], b[0])  # 前の終わり = 次の始まり（隙間なし）
            self.assertEqual(len(raw), 8 + hl + spans[-1][1])  # [-1] は最後の要素。ファイルの長さがちょうど合う
            self.assertEqual(set(cm.read_header(shard).tensors), set(header))  # 変換スクリプトの読み込み関数でも同じキー

    def test_symlinks_point_to_resolved_paths(self):  # テスト: transformer/ 以外のリンク
        """transformer/ 以外は、リンク先をたどった絶対パスへのシンボリックリンクになる"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        code, _, err = self.convert()  # 変換する
        self.assertEqual(code, 0, err)  # 成功したこと
        self.assertTrue((self.out / "vae").is_symlink())  # assertTrue(x) は x が真であることを確かめる。vae はリンク
        self.assertEqual(Path(os.readlink(self.out / "vae")), (self.base / "vae").resolve())  # readlink はリンクに書かれた行き先を読む。絶対パスを指している
        mi = self.out / "model_index.json"  # リンクのパス
        self.assertEqual(Path(os.readlink(mi)), (self.d / "blobs" / "deadbeef").resolve())  # blobs の実体を直接指す
        self.assertEqual(json.loads(mi.read_text())["_class_name"], "MOSSImage")  # リンクをたどって読める
        self.assertFalse((self.out / ".cache").exists())  # 隠しフォルダはリンクしない
        self.assertFalse((self.out / "transformer").is_symlink())  # transformer は本物のフォルダ
        self.assertEqual([p.name for p in self.out.parent.iterdir()], [self.out.name])  # 一時フォルダが残っていない（あるのは out だけ）

    def test_refuses_to_overwrite(self):  # テスト: 上書きしない
        """中身のある --out は --force が無いと上書きしない。空のフォルダには書ける"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        self.out.mkdir(parents=True)  # 空のフォルダを作っておく
        code, _, err = self.convert()  # 変換する
        self.assertEqual(code, 0, err)  # 空なら書ける
        keep = self.out / "transformer" / "config.json"  # 中身を確かめるファイル
        keep.write_text("old")  # 中身を変えておく
        code, _, err = self.convert()  # もう一度変換する
        self.assertEqual(code, 2)  # 終了コード 2 で断られる
        self.assertIn("--force", err)  # --force を案内している
        self.assertEqual(keep.read_text(), "old")  # 元のまま
        code, _, err = self.convert("--force")  # --force を付けて変換する
        self.assertEqual(code, 0, err)  # --force なら置き換える
        self.assertEqual(keep.read_text(), '{"dim": 4}\n')  # 新しい中身
        self.assertEqual([p.name for p in self.out.parent.iterdir()], [self.out.name])  # 古いフォルダも一時フォルダも残っていない

    def test_refuses_file_as_out(self):  # テスト: --out がファイル
        """--out がファイルなら、--force があっても置き換えない"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        self.out.parent.mkdir(parents=True)  # 親フォルダを作り
        self.out.write_text("file")  # 書き出し先の名前でファイルを置く
        code, _, err = self.convert("--force")  # --force を付けて変換する
        self.assertEqual(code, 2)  # 断られる
        self.assertIn("フォルダではありません", err)  # 理由を表示している
        self.assertEqual(self.out.read_text(), "file")  # ファイルはそのまま

    def test_warns_about_leftovers(self):  # テスト: 前の変換の残りを知らせる
        """前に止まった変換の .partial-* / .old-* が --out の横にあれば、名前を出して知らせる（消さない）"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        partial = self.out.parent / f".{self.out.name}.partial-99999"  # 前の変換の書きかけに似せた名前
        old = self.out.parent / f".{self.out.name}.old-99999"  # --force で置き換える前の古いフォルダに似せた名前
        partial.mkdir(parents=True)  # フォルダを作る
        old.mkdir()  # フォルダを作る
        code, _, err = self.convert()  # 変換する
        self.assertEqual(code, 0, err)  # 変換は止めない
        self.assertIn("前の変換が途中で止まった", err)  # 注意を出している
        self.assertIn(partial.name, err)  # 書きかけの名前を出している
        self.assertIn(old.name, err)  # 古いフォルダの名前も出している
        self.assertTrue(partial.is_dir() and old.is_dir())  # and は両方が真のとき真。どちらも消していない

    def test_failure_leaves_no_partial_output(self):  # テスト: 途中で失敗したとき
        """書いている途中で失敗しても、完成したように見えるフォルダを残さない"""
        write_st(self.src, fused_tensors())  # MossYume の形の入力を作る
        original = cm.copy_range  # () を付けずに関数の名前だけ書くと、関数そのものを変数に入れられる。元の関数を取っておく

        def broken(*args, **kwargs):  # 関数の中でも関数を作れる。**kwargs は名前付きの引数をまとめて dict で受け取る。何を渡されても受け取れる
            raise OSError("disk full")  # raise 例外(メッセージ) で例外を投げる。わざと失敗させる

        cm.copy_range = broken  # モジュールの関数を差し替える（convert の中から broken が呼ばれる）
        try:  # try: の中で例外が起きても、下の finally: の中は必ず実行される
            with self.assertRaises(OSError):  # with self.assertRaises(型): は、この中でその型の例外が起きることを確かめる（起きなければ失敗）
                self.convert()  # 変換する
        finally:  # 例外があってもなくても最後に必ず実行する
            cm.copy_range = original  # 必ず元に戻す（ほかのテストに影響させない）
        self.assertFalse(self.out.exists())  # 書き出し先は無い
        self.assertEqual(list(self.out.parent.iterdir()), [])  # 一時フォルダも消えている（親フォルダが空）

    def test_split_error_for_bad_shape(self):  # テスト: 3で割り切れない qkv
        """3で割り切れない qkv はエラーにする"""
        items = [(n, t, [3 * D + 1, D] if n == "layers.0.proj.qkv.weight" else s) for n, t, s in fused_tensors()]  # 1つだけ 3 で割り切れない形にする
        write_st(self.src, items)  # 入力のファイルを作る
        code, out, _ = self.convert()  # 変換する（標準エラーは使わないので _）
        self.assertEqual(code, 1)  # 終了コード 1
        self.assertIn("3つに分けられないキー", out)  # その見出しを表示している

    def test_unknown_dtype_is_broken(self):  # テスト: 知らない型
        """DTYPE_SIZES に無い型は、長さを確かめられないので壊れているキーとして止める"""
        items = [(n, "X99" if n == "shared_block_modulation.weight" else t, s) for n, t, s in fused_tensors()]  # 1つだけ知らない型にする
        write_st(self.src, items)  # 入力のファイルを作る（write_st は知らない型を 2 バイトとして作る）
        code, out, _ = self.convert()  # 変換する
        self.assertEqual(code, 1)  # 終了コード 1
        self.assertIn("壊れているキー", out)  # その見出しを表示している
        self.assertIn("X99 を知らないため", out)  # 理由を表示している
        self.assertFalse(self.out.exists())  # 書き出し先は作られていない


if __name__ == "__main__":  # __name__ は、直接実行したときだけ "__main__" になる
    unittest.main()  # このファイルのテストを全部動かす
