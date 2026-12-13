"""Prova paketinin içinde çalışır. SSH, veri aktarımı, ağ veya kurulum yapmaz."""

import argparse
import datetime
import platform
import json
import os
import sys
import time
import subprocess
import shutil
from pathlib import Path
from motor01 import digest, RESEARCH
from surekli import atomic

ROOT = Path(__file__).resolve().parent


def integrity():
    manifest = ROOT / "SHA256SUMS"
    files = {}
    for line in manifest.read_text().splitlines():
        sig, name = line.split("  ", 1)
        p = ROOT / name
        if (
            ROOT not in p.resolve().parents
            or p.is_symlink()
            or name in files
            or digest(p) != sig
        ):
            raise ValueError("Bozuk prova dosyası")
        files[name] = sig
    if not {
        "karar.json",
        "open.json",
        "durus.onnx",
        "merkez.onnx",
        "g5.mp4",
        "oturum.py",
    }.issubset(files):
        raise ValueError("Prova eksik")
    return digest(manifest)


def authorized(value):
    if not value:
        return None
    instant = datetime.datetime.fromisoformat(value)
    if instant.tzinfo is None or instant.timestamp() <= time.time():
        raise ValueError("Geçerli zaman dilimli oturum sonu gerekli")
    return instant.timestamp()


def fresh(root, name):
    for i in range(999):
        trial = root / f"{name}-{i:03}"
        if not trial.exists():
            return trial
    raise RuntimeError("Ayrı sonuç klasörü kullanın")


def long_input(path):
    if (
        path.exists()
        and path.with_suffix(".sha256").is_file()
        and digest(path) == path.with_suffix(".sha256").read_text().strip()
    ):
        return
    if path.exists():
        raise ValueError("Eksik önceki video için ayrı çıktı kökü gerekli")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Uzun akış için FFmpeg gerekli")
    tmp = path.with_suffix(".part.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-stream_loop",
            "43",
            "-i",
            str(ROOT / "g5.mp4"),
            "-t",
            "903",
            "-map",
            "0:v",
            "-c",
            "copy",
            "-an",
            "-map_metadata",
            "-1",
            str(tmp),
        ],
        check=True,
        timeout=45,
    )
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(digest(path))


def run(a):
    sig = integrity()
    until = authorized(a.authorized_until)
    if not a.host_ti:
        if not until or platform.machine() != "aarch64" or sys.platform != "linux":
            raise ValueError("Kartta onaylı oturum ve aarch64 Linux gerekli")
        if until - time.time() > 86400:
            raise ValueError("Oturum sonunu yeniden doğrulayın")
    elif platform.system() == "Linux" and platform.machine() == "aarch64":
        raise ValueError("Kart üzerinde yerel taklit kapalı")
    out = a.results.resolve()
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Paket dışına kaydedin")
    out.mkdir(exist_ok=True, parents=True)
    log = out / "durum.json"
    mode = "host" if a.host_ti else "board"
    state = (
        json.loads(log.read_text())
        if log.exists()
        else dict(bundle=sig, backend=mode, finished={}, failed=[])
    )
    if state["bundle"] != sig or state["backend"] != mode:
        raise ValueError("Farklı koşu için yeni dizin gerekli")
    common = [str(ROOT / "merkez.onnx"), str(ROOT / "durus.onnx")]
    if a.host_ti:
        common.extend(["--host-ti", str(a.host_ti.resolve())])
    if until:
        common.extend(["--until", str(until)])
    phases = [
        ("base-val", "base", "val", 0),
        ("candidate-val", "wide_recall", "val", 0),
        ("strict-val", "strict", "val", 0),
        ("base-test", "base", "test", 0),
        ("candidate-test", "wide_recall", "test", 0),
        ("strict-test", "strict", "test", 0),
        ("tidl", "wide_recall", "val", 0),
        ("interrupt", "wide_recall", "video", 8),
        ("restart", "wide_recall", "video", 8),
        ("stable", "wide_recall", "video", 900),
        ("strict-stable", "strict", "video", 900),
        ("five", "wide_recall", "video", 20),
        ("ema-val", "wide_recall", "val", 0),
        ("control-val", "wide_recall", "val", 0),
    ]
    presets = {
        "quick": ["base-val", "candidate-val", "interrupt", "restart"],
        "frames": [x[0] for x in phases[:6]],
        "all": [
            x[0]
            for x in phases
            if x[0] not in ("five", "strict-stable", "ema-val", "control-val")
        ],
        "research": ["ema-val", "control-val"],
    }
    requested = [
        name for token in a.phases.split(",") for name in presets.get(token, [token])
    ]
    if not set(requested).issubset({p[0] for p in phases}):
        raise ValueError("Aşama adı")
    for name, policy, kind, seconds in phases:
        if name not in requested:
            continue
        if name in state["finished"]:
            entry = state["finished"][name]
            for n, v in entry["sha256"].items():
                if digest(out / entry["folder"] / n) != v:
                    raise ValueError("Önceki sonuç değişmiş")
            print("Doğrulandı", name, flush=True)
            continue
        minimum = seconds + 85 if seconds else 80
        if until and until - time.time() < minimum:
            print("Kalan süre sınırlı", name, flush=True)
            continue
        args = list(common)
        if name in ("ema-val", "control-val"):
            model = ROOT / (name.split("-")[0] + "5.onnx")
            if not model.is_file() or digest(model) != RESEARCH[model.name]:
                raise ValueError("Sabit ara dönem modeli yok")
            args[0] = str(model)
        if name == "tidl":
            if a.host_ti or not a.acceleration:
                print("TIDL girdisi yok, aşama bekliyor", flush=True)
                continue
            for x, k in (("merkez", "center"), ("durus", "posture")):
                folder = a.acceleration / x
                if folder.is_dir():
                    args.extend(["--" + k + "-artifacts", str(folder.resolve())])
            if args == common:
                raise ValueError("Derleme yok")
        dest = fresh(out, name)
        args.extend(["--policy", policy])
        if kind == "video":
            path = ROOT / "g5.mp4"
            if seconds > 21:
                try:
                    long_input(out / "uzun.mp4")
                except (RuntimeError, subprocess.SubprocessError) as e:
                    state["failed"].append(dict(phase=name, error=type(e).__name__))
                    atomic(log, state)
                    continue
                path = out / "uzun.mp4"
            args.extend(
                [
                    str(path),
                    str(dest),
                    "--video-sha",
                    digest(path),
                    "--seconds",
                    str(seconds),
                    "--hz",
                    "5" if name == "five" else "2",
                ]
            )
            if name == "interrupt":
                args.extend(["--gap", "2"])
            script = "surekli.py"
            names = ["summary.json", "frames.jsonl"]
        else:
            args.extend([str(ROOT), str(dest), "--split", kind])
            script = "tam_kare.py"
            names = ["report.json", "pred.json"]
        budget = (until - time.time() - 6) if until else seconds + 240
        try:
            with (out / (dest.name + ".log")).open("w") as f:
                subprocess.run(
                    [sys.executable, "-B", str(ROOT / script), *args],
                    cwd=out,
                    timeout=min(seconds + 240, budget),
                    check=True,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
            result = json.loads((dest / names[0]).read_text())
            if name in ("ema-val", "control-val") and result["engine"]["onnx"][
                "merkez.onnx"
            ] != digest(Path(args[0])):
                raise ValueError("Ara model doğrulanamadı")
            if kind == "video":
                if not result["complete"] or result["counts"].get("processed", 0) == 0:
                    raise ValueError("Geçersiz video ölçümü")
                if name == "interrupt" and result["counts"].get("recoveries", 0) < 1:
                    raise ValueError("Kurtarma yok")
            elif name == "tidl" and not (
                result["engine"]["center_dsp_calls"]
                or result["engine"]["posture_dsp_calls"]
            ):
                raise ValueError("İzge alt grafiği doğrulanamadı")
            state["finished"][name] = dict(
                folder=dest.name, sha256={k: digest(dest / k) for k in names}
            )
            print("Tamamlandı", name, flush=True)
        except (subprocess.SubprocessError, ValueError, OSError) as e:
            state["failed"].append(
                dict(phase=name, error=type(e).__name__, folder=dest.name)
            )
            print("Yeniden denenebilir", name, type(e).__name__, flush=True)
        atomic(log, state)
    pending = set(requested) - set(state["finished"])
    if pending:
        print("Bekliyor", sorted(pending))
        return 2
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("--phases", default="quick")
    p.add_argument("--host-ti", type=Path)
    p.add_argument("--authorized-until")
    p.add_argument("--acceleration", type=Path)
    sys.exit(run(p.parse_args()))
