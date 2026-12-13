"""Sadece SHA listesi doğrulanan açık bileşenlerle ayrı ve geçici jüri provası."""

from pathlib import Path
import argparse
import shutil
import tempfile
import hashlib
import subprocess
import os
import sys
import json
from motor01 import CHECKS


def run(previous, out, staging=None):
    root = Path.cwd()
    team = Path("takimlar/izge")
    if not (root / "olcum/kontrol.py").is_file():
        raise ValueError("Depo kökünden çalıştırın")
    out.mkdir(exist_ok=False, parents=True)
    manifest = {
        r[1]: r[0]
        for r in (
            x.split("  ", 1) for x in (previous / "SHA256SUMS").read_text().splitlines()
        )
    }
    with tempfile.TemporaryDirectory() as d:
        trial = Path(d)
        for folder in [team, Path("olcum"), Path("sablon")]:
            shutil.copytree(
                root / folder,
                trial / folder,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".DS_Store", ".ruff_cache", ".pytest_cache"
                ),
            )
        n = 0
        for f, s in manifest.items():
            p = Path(f)
            if (
                team / "test-seti/goruntuler" in p.parents and p.suffix == ".png"
            ) or p in (team / "model/durus.onnx", team / "test-seti/siniflar.txt"):
                if ".." in p.parts or p.is_absolute() or (previous / p).is_symlink():
                    raise ValueError("Örnek yolu")
                data = (previous / p).read_bytes()
                if hashlib.sha256(data).hexdigest() != s:
                    raise ValueError("SHA uyuşmuyor")
                if p.suffix == ".onnx" and s != CHECKS[p.name]:
                    raise ValueError("Farklı model")
                n += int(p.suffix == ".png")
                (trial / p).parent.mkdir(parents=True, exist_ok=True)
                (trial / p).write_bytes(data)
        if n != 500:
            raise ValueError("500 açık kırpım gerekli")
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(
            PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"],
            TAKIM_DIZINI=str(trial / team),
            TEST_SETI=str(trial / team / "test-seti"),
            CIKTI_DIZINI=str(out.resolve()),
        )
        for cmd in (
            [sys.executable, "-B", "olcum/kontrol.py", "--takim", "izge"],
            ["bash", str(team / "degerlendir.sh")],
        ):
            subprocess.run(cmd, cwd=trial, check=True, env=env)
        check = json.loads((out / "denetim.json").read_text())
        if check["metrics"]["n"] != n or check["metrics"]["confusion"] != [
            [273, 5],
            [77, 145],
        ]:
            raise ValueError("Duruş sayımı değişmiş")
        if staging is not None:
            shutil.copytree(trial, staging)
        print(
            "Açık prova 500/500, aynı matris. Resmî ayrıcalıklı çalıştırıcı denenmedi."
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("approved", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--staging", type=Path)
    a = p.parse_args()
    run(a.approved, a.out, a.staging)
