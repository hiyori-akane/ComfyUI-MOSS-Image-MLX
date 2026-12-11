import json
import os
import shlex
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from moss_cli import (  # noqa: E402
    FELIX, MFLUX, CliCancelled, CliFailed, CliNotFound,
    build_felix_args, build_mflux_args, find_bin, find_uv, generate, parse_progress, resolve_bin,
)
from moss_cli import InputError, check_inputs  # noqa: E402  # 追加した例外と確認用の関数。noqa は書式チェックの警告を消す印

FAKE = Path(__file__).resolve().parent / "fake_cli.py"
FAKE_ENV = Path(__file__).resolve().parent / "fake_env.py"

P = dict(text='{"t": "今日こそ\\"完璧\\"なケーキ！"}\n2行目', negative_prompt="", seed=1, steps=30, cfg=5.0,
         width=640, height=2560, model="sft", quantize=8, turbo=True,
         lora_1="axiomofmind/Moss-image-nsfw-uncensored-lora:pytorch_lora_weights.safetensors", lora_1_strength=0.7,
         lora_2="  ", lora_2_strength=1.0)


def assert_subsequence(a, seq):
    n = len(seq)
    assert any(a[i:i + n] == seq for i in range(len(a) - n + 1)), f"{seq} not in {a}"


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # ゾンビは止まったものとみなす
    status = os.popen(f"ps -o stat= -p {pid}").read().strip()
    return bool(status) and not status.startswith("Z")


def after(seconds):
    t0 = time.monotonic()
    return lambda: time.monotonic() - t0 > seconds


class ArgsTest(unittest.TestCase):
    def test_build_mflux_args(self):
        a = build_mflux_args(P, Path("/t/p.txt"), Path("/t/o.png"))
        for seq in (["--model", "moss-image-sft"], ["-q", "8"], ["--prompt-file", "/t/p.txt"], ["--seed", "1"],
                    ["--steps", "30"], ["--guidance", "5.0"], ["--width", "640"], ["--height", "2560"],
                    ["--lora", P["lora_1"], "0.7"], ["--output", "/t/o.png"]):
            assert_subsequence(a, seq)
        self.assertNotIn("--negative-prompt", a)
        self.assertEqual(a.count("--lora"), 1)

    def test_build_mflux_args_base_model(self):
        a = build_mflux_args({**P, "model": "base"}, Path("/t/p.txt"), Path("/t/o.png"))
        assert_subsequence(a, ["--model", "moss-image-base"])

    def test_build_felix_args(self):
        a = build_felix_args({**P, "model": "8bit", "negative_prompt": "teen"}, Path("/t/o.png"))
        for seq in (["--model", "8bit"], ["--turbo"], ["--negative-prompt", "teen"],
                    ["--lora", P["lora_1"] + "@0.7"], ["-o", "/t/o.png"]):
            assert_subsequence(a, seq)
        self.assertEqual(a[-1], P["text"])

    def test_build_felix_args_without_turbo(self):
        a = build_felix_args({**P, "model": "compact", "turbo": False}, Path("/t/o.png"))
        self.assertNotIn("--turbo", a)

    def test_parse_progress(self):
        self.assertEqual(parse_progress(" 7%|▋         | 2/30 [01:05<15:12, 32.59s/it]"), (2, 30))
        self.assertEqual(parse_progress("step 3/10     76.8 s"), (3, 10))
        self.assertIsNone(parse_progress("Fetching 26 files:   4%|▍  | 1/26 [00:00<00:06,  3.61it/s]"))
        self.assertIsNone(parse_progress("INFO: Using prompt from file"))


# 追加した入力を既定値のまま入れた辞書。{**P, ...} は P の中身を写して、後ろのキーを足す（同じキーなら上書き）
NEW_DEFAULTS = {**P, "model_path": "", "transformer": "", "uncond_layer_skip": True}  # 名前 = 値 で変数に入れる。全部大文字の名前は「変えない値」の目印


class FineTuneArgsTest(unittest.TestCase):  # class 名前(親): でクラスを作る。unittest.TestCase を引き継ぐと test_ で始まるメソッドが1つずつテストになる
    """微調整済みモデル（model_path / transformer）と uncond_layer_skip の引数"""

    def setUp(self):  # setUp は各テストの前に自動で呼ばれる。self は「このテストのオブジェクト自身」
        self.tmp = tempfile.TemporaryDirectory()  # self.名前 = 値 でオブジェクトに覚えさせると、ほかのメソッドからも読める。使い捨てのフォルダを作る
        self.d = Path(self.tmp.name)  # そのパス（変換後のフォルダに似せる）
        tdir = self.d / "transformer"  # Path は / でつなげられる。変換後の transformer/ に似せたフォルダ
        tdir.mkdir()  # フォルダを作る
        (tdir / "config.json").write_text("{}")  # write_text は文字列をファイルに書く。felix 版が読む設定ファイルの代わり
        (tdir / "diffusion_pytorch_model-00001-of-00001.safetensors").write_bytes(b"")  # write_bytes はバイト列を書く。b"" は空のバイト列。重みのファイルの代わり（中身は見ない）
        (self.d / "vae").mkdir()  # mflux が読む vae/ の代わり

    def tearDown(self):  # tearDown は各テストの後に自動で呼ばれる
        self.tmp.cleanup()  # 使い捨てのフォルダを中身ごと消す

    def test_old_prompt_gives_same_argv(self):  # def test_名前(self): が1つのテストになる
        # 古い保存データ（新しい入力が無い）でも、新しい入力が既定値でも、これまでとまったく同じ argv になる
        pf, out = Path("/t/p.txt"), Path("/t/o.png")  # 右の2つを左の2つの変数に一度に入れる
        old_mflux = ["--model", "moss-image-sft", "-q", "8", "--prompt-file", "/t/p.txt", "--seed", "1", "--steps", "30",  # [ ] はリスト。[ の中なら次の行へ続けて書ける
                     "--guidance", "5.0", "--width", "640", "--height", "2560", "--lora", P["lora_1"], "0.7",  # P["キー"] で dict の値を取り出す
                     "--output", "/t/o.png"]  # 変更前のコードが作っていた argv（そのまま書き写したもの）
        self.assertEqual(build_mflux_args(P, pf, out), old_mflux)  # assertEqual(a, b) は a と b が等しいことを確かめる（違えばテストは失敗）。新しい入力が無いとき
        self.assertEqual(build_mflux_args(NEW_DEFAULTS, pf, out), old_mflux)  # 新しい入力が既定値のときも同じ
        old_felix = ["--model", "8bit", "--seed", "1", "--steps", "30", "--guidance", "5.0", "--width", "640",  # felix 版の変更前の argv（次の行へ続く）
                     "--height", "2560", "--turbo", "--lora", P["lora_1"] + "@0.7", "-o", "/t/o.png", "--", P["text"]]  # + は文字列の連結
        self.assertEqual(build_felix_args({**P, "model": "8bit"}, out), old_felix)  # {**P, "キー": 値} で P を写して model だけ変えた dict を渡す。新しい入力が無いとき
        self.assertEqual(build_felix_args({**NEW_DEFAULTS, "model": "8bit"}, out), old_felix)  # 新しい入力が既定値のときも同じ

    def test_mflux_model_path(self):  # テスト: mflux に model_path を渡す
        a = build_mflux_args({**P, "model": "base", "model_path": f" {self.d} "}, Path("/t/p.txt"), Path("/t/o.png"))  # f"...{式}..." は f 文字列。前後にわざと空白を付ける（無視されること）
        assert_subsequence(a, ["--model", str(self.d), "--base-model", "moss-image-base"])  # このファイルの補助関数。リストの中にこの並びがそのまま入っていること
        self.assertEqual(a.count("--model"), 1)  # count は同じ要素の数。--model は1回だけ

    def test_mflux_model_path_expands_home(self):  # テスト: ~ 付きのパス
        a = build_mflux_args({**P, "model_path": "~/MossYume"}, Path("/t/p.txt"), Path("/t/o.png"))  # ~ はホームフォルダ
        assert_subsequence(a, ["--model", str(Path.home() / "MossYume"), "--base-model", "moss-image-sft"])  # Path.home() はホームフォルダ。~ が展開される

    def test_mflux_uncond_skip_off(self):  # テスト: mflux でスキップをやめる
        a = build_mflux_args({**P, "uncond_layer_skip": False}, Path("/t/p.txt"), Path("/t/o.png"))  # スキップを使わない
        i = a.index("--uncond-skip-layers")  # index は要素の位置を返す（無ければエラーになり、テストは失敗）
        self.assertEqual(a[i + 1], "--output")  # a[番号] でリストの要素を取り出す。値を付けずに次の引数が続く（mflux では「どの層も飛ばさない」）

    def test_felix_transformer_disables_turbo(self):  # テスト: felix 版に transformer を渡す
        for model in ("8bit", "compact"):  # for 変数 in 並び: でくり返す。両方の段で確かめる
            a = build_felix_args({**P, "model": model, "turbo": True, "transformer": str(self.d / "transformer")},  # turbo がオンのまま（( の中なので次の行へ続く）
                                 Path("/t/o.png"))  # 出力先
            assert_subsequence(a, ["--transformer", str(self.d / "transformer"), "--dit-quant", "8"])  # どちらの段も DiT は 8 ビット
            self.assertNotIn("--turbo", a)  # assertNotIn(a, b) は a が b に含まれないことを確かめる。turbo は付けない

    def test_felix_uncond_skip_off(self):  # テスト: felix 版でスキップをやめる
        a = build_felix_args({**P, "model": "8bit", "uncond_layer_skip": False}, Path("/t/o.png"))  # スキップを使わない
        assert_subsequence(a, ["--uncond-skip-layers", ""])  # 空の文字列を値にする（felix 版では「どの層も飛ばさない」）
        self.assertLess(a.index("--uncond-skip-layers"), a.index("--"))  # assertLess(a, b) は a < b を確かめる。プロンプトの前（-- より前）にある

    def test_check_inputs_missing_dir(self):  # テスト: フォルダが無い
        with self.assertRaisesRegex(InputError, "フォルダがありません"):  # with self.assertRaisesRegex(型, 文): は、この中でその文を含む、その型の例外が起きることを確かめる
            check_inputs("mflux", {**P, "model_path": str(self.d / "nope")})  # 無いフォルダを渡す
        with self.assertRaisesRegex(InputError, "フォルダがありません"):  # 同じ確かめ方。ファイルはフォルダとして扱わない
            check_inputs("felix", {**P, "transformer": str(self.d / "transformer" / "config.json")})  # ファイルを渡す

    def test_check_inputs_wrong_level(self):  # テスト: 1つずれたフォルダを渡した
        with self.assertRaisesRegex(InputError, "transformer/ がありません"):  # mflux に transformer/ そのものを渡した
            check_inputs("mflux", {**P, "model_path": str(self.d / "transformer")})  # 1つ下のフォルダを渡す
        with self.assertRaisesRegex(InputError, "config.json がありません"):  # felix 版に1つ上のフォルダを渡した
            check_inputs("felix", {**P, "transformer": str(self.d)})  # 1つ上のフォルダを渡す

    def test_check_inputs_no_safetensors(self):  # テスト: 重みのファイルが無い
        for f in (self.d / "transformer").glob("*.safetensors"):  # glob はパターンに合うファイルを探す
            f.unlink()  # unlink はファイルを消す。重みのファイルを消して、変換が途中で止まった状態にする
        (self.d / "transformer" / "._model.safetensors").write_bytes(b"")  # macOS のゴミファイルだけ置く（数えないこと）
        with self.assertRaisesRegex(InputError, r"transformer/ に \*\.safetensors がありません"):  # r"..." は \ をそのまま書ける文字列。正規表現では * と . に \ を付けて文字そのものにする
            check_inputs("mflux", {**P, "model_path": str(self.d)})  # mflux は transformer/ の中を見る
        with self.assertRaisesRegex(InputError, r"\*\.safetensors がありません"):  # 同じ確かめ方
            check_inputs("felix", {**P, "transformer": str(self.d / "transformer")})  # felix 版は渡したフォルダの中を見る

    def test_check_inputs_mflux_needs_vae(self):  # テスト: mflux で vae/ が無い
        (self.d / "vae").rmdir()  # rmdir は空のフォルダを消す
        with self.assertRaisesRegex(InputError, "vae/ がありません"):  # vae/ が無いと止まること
            check_inputs("mflux", {**P, "model_path": str(self.d)})  # 正しい階層のフォルダを渡す
        check_inputs("felix", {**P, "turbo": False, "transformer": str(self.d / "transformer")})  # felix 版は vae/ を見ないので、例外は起きない

    def test_check_inputs_ok_and_turbo_warning(self):  # テスト: 正しいフォルダと、turbo の知らせ
        logs = []  # 出したログをためる空のリスト
        check_inputs("mflux", {**P, "model_path": str(self.d)}, on_log=logs.append)  # 名前=値 でキーワード引数を渡す。logs.append（() なし）は関数そのものを渡す書き方。正しいフォルダなら何も起きない
        check_inputs("felix", {**P, "turbo": False, "transformer": str(self.d / "transformer")}, on_log=logs.append)  # turbo がオフなら知らせない
        self.assertEqual(logs, [])  # 警告も出ない（リストが空のまま）
        check_inputs("felix", {**P, "turbo": True, "transformer": str(self.d / "transformer")}, on_log=logs.append)  # turbo がオンのまま差し替える
        self.assertEqual(len(logs), 1)  # len は長さ。turbo をオフにしたことを1行だけ知らせる
        self.assertIn("turbo", logs[0])  # assertIn(a, b) は a が b に含まれることを確かめる。[0] は最初の要素
        check_inputs("felix", P, on_log=logs.append)  # 古いデータ（入力なし）は何も確かめない
        self.assertEqual(len(logs), 1)  # ログは増えていない


class FindBinTest(unittest.TestCase):
    def test_find_bin_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(CliNotFound) as cm:
                find_bin(MFLUX, env={"PATH": ""}, home=Path(tmp))
            self.assertIn(MFLUX.name, str(cm.exception))

    def test_find_bin_local_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = Path(tmp) / ".local/bin/moss-mlx"
            b.parent.mkdir(parents=True)
            b.write_text("#!/bin/sh\n")
            b.chmod(0o755)
            self.assertEqual(find_bin(FELIX, env={"PATH": ""}, home=Path(tmp)), str(b))

    def test_find_bin_env_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = Path(tmp) / "custom"
            b.write_text("#!/bin/sh\n")
            b.chmod(0o755)
            self.assertEqual(find_bin(FELIX, env={"PATH": "", "MOSS_FELIX_BIN": str(b)}, home=Path(tmp)), str(b))


def script(path, target):
    path.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(target))} \"$@\"\n")
    path.chmod(0o755)
    return str(path)


class ResolveBinTest(unittest.TestCase):
    """CLI が見つからないとき、ノード専用の仮想環境を作って入れる"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.home = self.d / "home"
        self.root = self.d / "node"
        self.home.mkdir()
        self.root.mkdir()
        self.uv = script(self.d / "uv", FAKE_ENV)
        self.python = script(self.d / "python3", FAKE_ENV)
        self.log = self.d / "env.log"
        self.saved = {k: os.environ.get(k) for k in ("FAKE_ENV_LOG", "FAKE_ENV_CLI", "FAKE_ENV_CLI_TARGET", "FAKE_ENV_FAIL")}
        os.environ.update(FAKE_ENV_LOG=str(self.log), FAKE_ENV_CLI="moss-mlx", FAKE_ENV_CLI_TARGET="/bin/echo")
        os.environ.pop("FAKE_ENV_FAIL", None)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def resolve(self, **kw):
        return resolve_bin(FELIX, env={"PATH": ""}, home=self.home, root=self.root,
                           **{"uv": self.uv, "python": self.python, "on_log": lambda s: None, **kw})

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []

    def installs(self):
        return [c for c in self.calls() if "install" in c]

    def test_creates_venv_with_uv(self):
        b = self.resolve()
        self.assertEqual(b, str(self.root / ".venv-felix" / "bin" / "moss-mlx"))
        self.assertTrue(any(c.split()[1:3] == ["venv", str(self.root / ".venv-felix")] for c in self.calls()))
        self.assertTrue(any("--python 3.12" in c for c in self.calls() if " venv " in f" {c} "))
        self.assertTrue(self.installs()[0].endswith(FELIX.package))

    def test_reuses_existing_venv(self):
        self.resolve()
        self.resolve()
        self.assertEqual(len(self.installs()), 1)

    def test_recreates_when_package_changes(self):
        self.resolve()
        (self.root / ".venv-felix" / ".moss-installed").write_text("moss-image-mlx==0.1.0\n")
        self.resolve()
        self.assertEqual(len(self.installs()), 2)

    def test_recreates_when_python_is_broken(self):
        self.resolve()
        (self.root / ".venv-felix" / "bin" / "python").unlink()
        self.resolve()
        self.assertEqual(len(self.installs()), 2)

    def test_install_failure_raises_and_retries_next_time(self):
        os.environ["FAKE_ENV_FAIL"] = "install"
        with self.assertRaises(CliFailed) as cm:
            self.resolve()
        self.assertIn("no matching distribution", str(cm.exception))
        self.assertFalse((self.root / ".venv-felix" / ".moss-installed").exists())
        os.environ.pop("FAKE_ENV_FAIL")
        self.resolve()
        self.assertEqual(len(self.installs()), 2)

    def test_falls_back_to_python_venv_without_uv(self):
        self.resolve(uv=None)
        self.assertTrue(any(c.split()[1:3] == ["-m", "venv"] for c in self.calls()))
        self.assertTrue(any(c.split()[1:4] == ["-m", "pip", "install"] for c in self.calls()))

    def test_prefers_installed_cli(self):
        b = self.home / ".local/bin/moss-mlx"
        b.parent.mkdir(parents=True)
        script(b, FAKE_ENV)
        self.assertEqual(self.resolve(), str(b))
        self.assertEqual(self.calls(), [])

    def test_mflux_is_pinned_to_fixed_commit(self):
        self.assertIn("54619d6288a6c90dcdfbee7a9555382ae46ccb92", MFLUX.package)
        self.assertEqual(FELIX.package, "moss-image-mlx==0.2.0")

    def test_find_uv(self):
        self.assertEqual(find_uv({"PATH": "", "MOSS_UV": "/x/uv"}, candidates=()), "/x/uv")
        self.assertEqual(find_uv({"PATH": ""}, candidates=(self.uv,)), self.uv)
        self.assertIsNone(find_uv({"PATH": ""}, candidates=(str(self.d / "nope"),)))


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        wrapper = d / "fake"
        wrapper.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE))} \"$@\"\n")
        wrapper.chmod(0o755)
        self.log = d / "argv.json"
        self.child_pid = d / "child.pid"
        self.env = {"MOSS_MFLUX_BIN": str(wrapper), "MOSS_FELIX_BIN": str(wrapper),
                    "FAKE_ARGV_LOG": str(self.log), "FAKE_CHILD_PID": str(self.child_pid)}
        self.saved = {k: os.environ.get(k) for k in [*self.env, "FAKE_MODE"]}
        os.environ.update(self.env)

    def tearDown(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def mode(self, m):
        os.environ["FAKE_MODE"] = m

    def test_generate_ok_mflux(self):
        self.mode("ok")
        progress = []
        before = set(os.listdir(tempfile.gettempdir()))
        out = generate("mflux", P, on_progress=lambda c, t: progress.append((c, t)))
        try:
            self.assertTrue(out.read_bytes().startswith(b"\x89PNG"))
        finally:
            out.unlink()
        logged = json.loads(self.log.read_text(encoding="utf-8"))
        self.assertEqual(logged["prompt_file_content"], P["text"])
        self.assertEqual(progress, [(1, 2), (2, 2)])
        leftover = [n for n in set(os.listdir(tempfile.gettempdir())) - before if n.startswith("moss-mlx-")]
        self.assertEqual(leftover, [])

    def test_on_progress_runs_on_calling_thread(self):
        # ComfyUI の進捗フックは中断フラグを消費するので、should_cancel と同じスレッドで呼ぶ必要がある
        import threading
        self.mode("ok")
        threads = []
        out = generate("felix", P, on_progress=lambda c, t: threads.append(threading.current_thread()), poll=0.05)
        out.unlink()
        self.assertTrue(threads)
        self.assertTrue(all(t is threading.current_thread() for t in threads))

    def test_on_progress_exception_kills_cli(self):
        # ComfyUI の進捗フックが中断の例外を投げたときも、CLI を残さずに例外をそのまま上げる
        self.mode("hang_progress")

        class Interrupted(Exception):
            pass

        def hook(c, t):
            raise Interrupted()
        with self.assertRaises(Interrupted):
            generate("felix", P, on_progress=hook, poll=0.05)
        child = int(self.child_pid.read_text())
        deadline = time.monotonic() + 3
        while pid_alive(child) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(pid_alive(child))

    def test_generate_ok_felix_passes_prompt_as_argument(self):
        self.mode("ok")
        out = generate("felix", P)
        out.unlink()
        logged = json.loads(self.log.read_text(encoding="utf-8"))
        self.assertEqual(logged["argv"][-1], P["text"])

    def test_generate_felix_with_transformer(self):  # テスト: generate から偽の CLI へ渡る引数
        # transformer を指定すると、偽の CLI に --transformer と --dit-quant が渡り、--turbo は渡らない
        self.mode("ok")  # このクラスの補助メソッド。成功する偽の CLI にする
        tdir = Path(self.tmp.name) / "conv" / "transformer"  # 変換後の transformer/ に似せたフォルダ
        tdir.mkdir(parents=True)  # parents=True で途中のフォルダごと作る
        (tdir / "config.json").write_text("{}")  # 設定ファイルの代わり
        (tdir / "diffusion_pytorch_model-00001-of-00001.safetensors").write_bytes(b"")  # 重みのファイルの代わり
        out = generate("felix", {**P, "model": "8bit", "transformer": str(tdir)})  # turbo は P のまま True
        out.unlink()  # 作られた PNG を消す
        argv = json.loads(self.log.read_text(encoding="utf-8"))["argv"]  # json.loads で JSON を dict にし、["argv"] で偽の CLI が受け取った引数を取り出す
        assert_subsequence(argv, ["--transformer", str(tdir), "--dit-quant", "8"])  # この並びで渡っている
        self.assertNotIn("--turbo", argv)  # --turbo は渡っていない

    def test_generate_bad_path_does_not_run_cli(self):  # テスト: パスが無ければ CLI を動かさない
        # パスが無ければ、CLI を動かす前に止まる
        self.mode("ok")  # 成功する偽の CLI（呼ばれないはず）
        with self.assertRaises(InputError):  # with self.assertRaises(型): は、この中でその型の例外が起きることを確かめる
            generate("mflux", {**P, "model_path": str(Path(self.tmp.name) / "nope")})  # 無いフォルダを渡す
        self.assertFalse(self.log.exists())  # assertFalse(x) は x が偽であること。偽の CLI は呼ばれていない（引数のログが無い）

    def test_generate_fail(self):
        self.mode("fail")
        with self.assertRaises(CliFailed) as cm:
            generate("felix", P)
        msg = str(cm.exception)
        self.assertIn("exit 3", msg)
        self.assertIn("line 29", msg)
        self.assertNotIn("line 5\n", msg + "\n")

    def test_generate_nopng(self):
        self.mode("nopng")
        with self.assertRaisesRegex(CliFailed, "PNG"):
            generate("felix", P)

    def test_cancel_kills_group(self):
        self.mode("hang")
        with self.assertRaises(CliCancelled):
            generate("felix", P, should_cancel=after(1.0), poll=0.1)
        child = int(self.child_pid.read_text())
        deadline = time.monotonic() + 3
        while pid_alive(child) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(pid_alive(child))


if __name__ == "__main__":
    unittest.main()
