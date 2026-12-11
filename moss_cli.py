"""MOSS-Image の MLX 版 CLI（mflux / felix 版）を子プロセスで呼ぶ。ComfyUI には依存しない。"""
from __future__ import annotations  # 型ヒントの「str | None」などを Python 3.9 でも書けるようにする（型ヒントを実行時に評価しなくなる）
import collections
import queue
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping


@dataclass(frozen=True)
class CliSpec:
    key: str
    name: str
    env: str
    package: str  # ノード専用の仮想環境に入れるもの（版を固定する）


# mflux は PyPI の 0.24.0 だと長いプロンプトで NaN（真っ黒）になる。修正の入った main のコミットに固定する
MFLUX = CliSpec("mflux", "mflux-generate-moss-image", "MOSS_MFLUX_BIN",
                "mflux @ git+https://github.com/mflux-community/mflux@54619d6288a6c90dcdfbee7a9555382ae46ccb92")
FELIX = CliSpec("felix", "moss-mlx", "MOSS_FELIX_BIN", "moss-image-mlx==0.2.0")

NODE_DIR = Path(__file__).resolve().parent
# Comfy Desktop に同梱されている uv
DESKTOP_UV = ("/Applications/Comfy Desktop.app/Contents/Resources/bootstrap-python/bin/uv",)
VENV_PYTHON = "3.12"  # uv で作るときの Python。ComfyUI の Python が更新されても影響を受けない
MARKER = ".moss-installed"
_AUTO = object()  # resolve_bin の uv を自動で探す印


class CliNotFound(RuntimeError):
    pass


class CliFailed(RuntimeError):
    pass


class CliCancelled(RuntimeError):
    pass


class InputError(ValueError):  # class 名前(親): で親クラスを引き継いだ例外を作る。入力の値が使えないときに投げる
    pass  # 中身は何も足さない（名前で区別するだけ）


# felix 版で --transformer を使うときの --dit-quant。どちらの段も DiT（transformer）は 8 ビット。
# 両方の段の transformer/config.json が 8 ビット・group_size 64（2026-12-11 に Hugging Face の
# VisualInference/MOSS-Image-SFT-MLX-8bit と -compact で確認）。felix 版の --dit-quant 8 も 8 ビット・group_size 64。
# compact は文章エンコーダーだけ 6 ビットで、DiT は 8bit と同じ
FELIX_DIT_QUANT = {"8bit": "8", "compact": "8"}  # {キー: 値} は dict（辞書）。段の名前 → --dit-quant の値


def find_bin(spec: CliSpec, env: Mapping[str, str] = os.environ, home: Path = Path.home()) -> str:
    """環境変数 → PATH → ~/.local/bin の順に探す。ComfyUI デスクトップ版の PATH には ~/.local/bin が無いことがある。"""
    if env.get(spec.env):
        return env[spec.env]
    found = shutil.which(spec.name, path=env.get("PATH", ""))
    if found:
        return found
    local = home / ".local" / "bin" / spec.name
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    raise CliNotFound(f"{spec.name} が見つかりません")


def find_uv(env: Mapping[str, str] = os.environ, candidates: tuple[str, ...] = DESKTOP_UV) -> str | None:
    """環境変数 MOSS_UV → PATH → Comfy Desktop 同梱の uv の順に探す"""
    if env.get("MOSS_UV"):
        return env["MOSS_UV"]
    found = shutil.which("uv", path=env.get("PATH", ""))
    if found:
        return found
    return next((c for c in candidates if os.access(c, os.X_OK)), None)


def ensure_venv(spec: CliSpec, root: Path, *, uv: str | None, python: str = sys.executable,
                on_log: Callable[[str], None] = print) -> str:
    """root/.venv-<key> に CLI を入れて、そのパスを返す。入れ終わった印（MARKER）が無いか、
    中身が違うか、python が動かなければ作り直す。ComfyUI の Python 環境には何も入れない。"""
    venv = root / f".venv-{spec.key}"
    py, cli, marker = venv / "bin" / "python", venv / "bin" / spec.name, venv / MARKER
    if marker.is_file() and marker.read_text().strip() == spec.package and cli.is_file() and _runs(py):
        return str(cli)
    on_log(f"[MOSS Image] {spec.name} をノード専用の環境に入れます（初回のみ、数分かかります）: {venv}")
    shutil.rmtree(venv, ignore_errors=True)
    if uv:
        steps = [[uv, "venv", str(venv), "--python", VENV_PYTHON],
                 [uv, "pip", "install", "--python", str(py), spec.package]]
    else:
        steps = [[python, "-m", "venv", str(venv)],
                 [str(py), "-m", "pip", "install", spec.package]]
    for argv in steps:
        r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in r.stdout.splitlines():
            on_log(f"[MOSS Image] {line}")
        if r.returncode != 0:
            tail = "\n".join(r.stdout.splitlines()[-20:])
            raise CliFailed(f"{spec.name} を入れられませんでした（{' '.join(argv[:3])}、exit {r.returncode}）:\n{tail}")
    if not cli.is_file():
        raise CliFailed(f"{spec.package} を入れましたが、{cli} がありません")
    marker.write_text(spec.package + "\n")
    on_log(f"[MOSS Image] {spec.name} を入れました")
    return str(cli)


def _runs(py: Path) -> bool:
    try:
        return subprocess.run([str(py), "-c", ""], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_bin(spec: CliSpec, *, env: Mapping[str, str] = os.environ, home: Path | None = None,
                root: Path = NODE_DIR, uv=_AUTO, python: str = sys.executable,
                on_log: Callable[[str], None] = print) -> str:
    """入っている CLI があればそれを、無ければノード専用の仮想環境を作って使う"""
    try:
        return find_bin(spec, env=env, home=home or Path.home())
    except CliNotFound:
        return ensure_venv(spec, root, uv=find_uv(env) if uv is _AUTO else uv, python=python, on_log=on_log)


def _common(p: dict) -> list[str]:
    a = []
    if p["negative_prompt"].strip():
        a += ["--negative-prompt", p["negative_prompt"]]
    a += ["--seed", str(p["seed"]), "--steps", str(p["steps"]), "--guidance", str(p["cfg"]),
          "--width", str(p["width"]), "--height", str(p["height"])]
    return a


def _loras(p: dict) -> list[tuple[str, float]]:
    return [(p[f"lora_{i}"].strip(), p[f"lora_{i}_strength"]) for i in (1, 2) if p[f"lora_{i}"].strip()]


def _path(p: dict, name: str) -> str:  # -> str は「戻り値は文字列」という型ヒント
    """追加の入力（パス）を読む。古い保存データには無いので get で既定値 "" にする。~ は展開する"""
    raw = p.get(name, "").strip()  # get(キー, 既定値) はキーが無いとき既定値を返す。strip は前後の空白を消す
    return str(Path(raw).expanduser().absolute()) if raw else ""  # A if 条件 else B。~ を展開して絶対パスにする（相対パスは今の作業フォルダ＝ComfyUI を起動したフォルダから数える）。空なら ""


def _skip_off(p: dict) -> bool:  # -> bool は戻り値が True / False
    """uncond_layer_skip がオフ（False）なら True。入力が無い古いデータはオン扱い"""
    return not p.get("uncond_layer_skip", True)  # not は真偽を反対にする


def build_mflux_args(p: dict, prompt_file: Path, output: Path) -> list[str]:
    model_path = _path(p, "model_path")  # 微調整済みモデルのフォルダ（空なら公式のモデル）
    if model_path:  # 空でない文字列は真として扱われる
        # フォルダを --model に渡し、元になったモデル（形の情報）を --base-model で伝える
        model = ["--model", model_path, "--base-model", f"moss-image-{p['model']}"]  # f"...{式}..." は式の値を埋め込む文字列
    else:  # 指定が無いとき
        model = ["--model", f"moss-image-{p['model']}"]  # これまでと同じ
    a = [*model, "-q", str(p["quantize"]), "--prompt-file", str(prompt_file), *_common(p)]  # *リスト はその中身をここに並べる
    for path, strength in _loras(p):
        a += ["--lora", path, str(strength)]
    if _skip_off(p):  # レイヤースキップを使わないとき
        a.append("--uncond-skip-layers")  # 値なしで付けると「どの層も飛ばさない」（mflux の引数の説明どおり）
    return a + ["--output", str(output)]


def build_felix_args(p: dict, output: Path) -> list[str]:
    a = ["--model", p["model"], *_common(p)]
    transformer = _path(p, "transformer")  # 差し替える transformer のフォルダ（空なら使わない）
    if transformer:  # 指定があるとき
        # 読み込むときに 8 ビットにする。段（8bit / compact）の DiT と同じ量子化にそろえる
        a += ["--transformer", transformer, "--dit-quant", FELIX_DIT_QUANT[p["model"]]]  # += はリストの後ろにつなげる
    if p["turbo"] and not transformer:  # turbo は SFT の transformer 専用なので、差し替えたときは付けない
        a.append("--turbo")
    if _skip_off(p):  # レイヤースキップを使わないとき
        a += ["--uncond-skip-layers", ""]  # 空の文字列を渡すと「どの層も飛ばさない」（felix 版の引数の説明どおり）
    for path, strength in _loras(p):
        a += ["--lora", f"{path}@{strength}"]
    # プロンプトは位置引数。"-" で始まる JSON でも引数と取り違えないよう -- の後に置く
    return a + ["-o", str(output), "--", p["text"]]


# mflux は tqdm（" 7%|▋ | 2/30 [01:05<..."）、felix 版は "step 3/10  76.8 s"。ダウンロードの "Fetching N files" は無視する
_TQDM = re.compile(r"^\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[")
_STEP = re.compile(r"^\s*step\s+(\d+)/(\d+)\b")


def parse_progress(line: str) -> tuple[int, int] | None:
    m = _STEP.match(line) or _TQDM.match(line)
    return (int(m[1]), int(m[2])) if m else None


def run_cli(argv: list[str], *, on_progress: Callable[[int, int], None] = lambda c, t: None,
            should_cancel: Callable[[], bool] = lambda: False, poll: float = 0.5) -> None:
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    tail = collections.deque(maxlen=20)
    # 進捗はキューに置き、呼び出し側のスレッドで on_progress に渡す。
    # ComfyUI の進捗フックは中断フラグを消費して例外を投げるので、別スレッドで呼ぶとキャンセルが失われる
    progress = queue.SimpleQueue()

    def report():
        while not progress.empty():
            on_progress(*progress.get())

    def read():
        buf = b""
        while chunk := proc.stdout.read1(4096):
            buf += chunk
            *lines, buf = re.split(rb"[\r\n]", buf)
            for raw in lines:
                line = raw.decode(errors="replace")
                if line.strip():
                    tail.append(line)
                    if (pr := parse_progress(line)):
                        progress.put(pr)
        if buf.strip():
            tail.append(buf.decode(errors="replace"))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while proc.poll() is None:
            report()
            if should_cancel():
                _kill_group(proc)
                reader.join(timeout=1)
                raise CliCancelled("キャンセルしました")
            time.sleep(poll)
        reader.join(timeout=5)
        report()
    except BaseException:
        # on_progress が投げた例外（ComfyUI の中断など）でも CLI を残さない
        _kill_group(proc)
        raise
    finally:
        proc.stdout.close()
    if proc.returncode != 0:
        raise CliFailed(f"{Path(argv[0]).name} が失敗しました（exit {proc.returncode}）:\n" + "\n".join(tail))


def _kill_group(proc: subprocess.Popen) -> None:
    for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            # 親が先に終わっても、孫が同じグループに残っていれば止める
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue
        return


def _has_safetensors(folder: Path) -> bool:  # Path を受け取り、True / False を返す
    """folder に *.safetensors が1つでもあれば True。._ で始まる macOS のゴミファイルは数えない"""
    return any(not f.name.startswith("._") for f in folder.glob("*.safetensors"))  # glob はパターンに合うファイルを探す。any は「1つでも真があれば True」。(式 for ...) は順に作るだけの書き方


def check_inputs(kind: str, p: dict, on_log: Callable[[str], None] = print) -> None:  # = print は省略時の既定値。-> None は何も返さない
    """CLI を動かす前に、追加の入力を確かめる。使えないときは InputError を投げる"""
    name = "model_path" if kind == "mflux" else "transformer"  # ノードごとのパスの入力名
    path = _path(p, name)  # 空なら ""
    if not path:  # 指定が無ければ確かめることは無い
        return  # ここで関数を抜ける
    if not Path(path).is_dir():  # フォルダとして存在しない
        raise InputError(f"{name} のフォルダがありません: {path}")  # raise で例外を投げる（ComfyUI の画面にこの文が出る）
    if kind == "mflux":  # mflux は diffusers の形（transformer/ と vae/ など）を読む
        tdir = Path(path) / "transformer"  # Path は / でパスをつなげられる
        if not tdir.is_dir():  # transformer/ が無い（transformer/ そのものを渡したときなど）
            raise InputError(f"{name} に transformer/ がありません。変換後のフォルダ（transformer/ と vae/ などがある所）を指定してください: {path}")  # InputError を投げる（上と同じ書き方）
        if not _has_safetensors(tdir):  # 重みのファイルが1つも無い（変換が途中で止まったときなど）
            raise InputError(f"{name} の transformer/ に *.safetensors がありません。変換が終わっているか確かめてください: {path}")  # InputError を投げる
        if not (Path(path) / "vae").is_dir():  # vae/ が無い（リンクが切れているときも is_dir は False）
            raise InputError(f"{name} に vae/ がありません。変換後のフォルダ（transformer/ と vae/ などがある所）を指定してください: {path}")  # InputError を投げる
    if kind == "felix":  # felix 版は transformer/ の中を直接読む
        if not (Path(path) / "config.json").is_file():  # transformer/ の設定ファイルが無い（1つ上のフォルダを渡したときなど）
            raise InputError(f"{name} に config.json がありません。変換後のフォルダの transformer/ を指定してください: {path}")  # InputError を投げる
        if not _has_safetensors(Path(path)):  # 重みのファイルが1つも無い
            raise InputError(f"{name} に *.safetensors がありません。変換が終わっているか確かめてください: {path}")  # InputError を投げる
    if kind == "felix" and p["turbo"]:  # turbo がオンのまま transformer を差し替えた
        on_log("[MOSS Image] turbo は SFT の transformer 専用なので、transformer を指定したため turbo をオフにしました")  # 1行だけ知らせる


def generate(kind: str, p: dict, **run_kw) -> Path:
    """CLI で1枚作り、PNG の一時ファイルのパスを返す。消すのは呼び出し側。"""
    check_inputs(kind, p, on_log=lambda s: print(s, file=sys.stderr))  # lambda 引数: 式 は小さな名前のない関数。標準エラー出力（ComfyUI のログ）に出す
    with tempfile.TemporaryDirectory(prefix="moss-mlx-") as d:
        out = Path(d) / "out.png"
        if kind == "mflux":
            prompt_file = Path(d) / "prompt.txt"
            prompt_file.write_text(p["text"], encoding="utf-8")
            argv = [resolve_bin(MFLUX), *build_mflux_args(p, prompt_file, out)]
        elif kind == "felix":
            argv = [resolve_bin(FELIX), *build_felix_args(p, out)]
        else:
            raise ValueError(kind)
        run_cli(argv, **run_kw)
        if not out.is_file():
            raise CliFailed(f"{Path(argv[0]).name} は正常に終わりましたが、PNG が出力されていません")
        fd, result = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        shutil.move(out, result)
        return Path(result)
