"""Yalnız yerelde üret. Temel prova ile açık akış eki bağımsız olarak doğrulanır."""

import argparse
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from acik_kare import make_images
from juri import add
from paket import TEAM, bundle, manifest, sha
from tam_test import prepare

HERE = TEAM / "training/o1"
FILMS = {
    "1280x720_g9_601.mp4": "86fbbb3ad173ad9b7e6e379aabf150abd8a066b04b92e9c045a05dcbcd69b602",
    "2560x1440_g9_601.mp4": "ac0a40653c42f2b2a9de8f272b1721f8b02e26be30c3d4f1c13c5a20bc2d3eff",
    "2560x1440_g5_601.mp4": "5aafe344e8f6f417886e9e47c1fa8a73158a7c16e59b2ebf329b0474890f026f",
}
CENTER = "9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a"
QDQ = "874c120ba445da0f183f41f403b56ff95400f4e227ce972bdb490a2d4b1eacd9"


def copy(source, target, checksum=None):
    if target.exists() or source.is_symlink() or not source.is_file():
        raise ValueError("Kaynak veya hedef uygun değil")
    if checksum and sha(source) != checksum:
        raise ValueError("Açık girdi veya model özeti farklı")
    target.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, target)
    if source.suffix == ".sh":
        target.chmod(0o700)


def build(local, stage, target, extras=None):
    if target.exists() or not target.resolve().is_relative_to(local.resolve()):
        raise ValueError("Yerel kökte yeni bir hedef gerekli")
    target.mkdir(parents=True)
    core = target / "prova"
    core.mkdir()
    with TemporaryDirectory(dir=target) as tmp:
        work = Path(tmp)
        bundle(stage, local / "veri/test", work / "cpu")
        add(work / "juri")
        for folder in ("cpu", "juri"):
            parts = work / folder
            for f in sorted(parts.rglob("*")):
                if f.is_file() and f.name not in ("SHA256SUMS", "JURI.sha256"):
                    copy(f, core / f.relative_to(parts))
        for name in ("prova.sh", "olc.py", "ortam.py", "cikti.py"):
            copy(HERE / name, core / HERE / name)
        print("Prova dosyaları", manifest(core))
        if not extras:
            return
        edge = target / "akim"
        for name in (
            "canli",
            "algila",
            "coz",
            "iliskiler",
            "birlesim",
            "merkez_olc",
            "zincir",
            "tam_test",
            "on_islem",
        ):
            src = HERE / (name + ".py")
            copy(src, edge / src)
        for name in ("merkez", "akis", "komsuluk"):
            src = TEAM / "src" / (name + ".py")
            copy(src, edge / src)
        data = edge / "acik"
        for name, h in FILMS.items():
            copy(extras / "sunum" / name, data / name, h)
        copy(extras / "md/merkez.onnx", data / "merkez.onnx", CENTER)
        copy(extras / "int8-cpu/cpu-qdq.onnx", data / "qdq.onnx", QDQ)
        prepare(local, work / "full")
        copy(work / "full/crops.json", data / "crops.json")
        for split in ("test", "val"):
            make_images(local, split, work / split)
            for f in (work / split / split).iterdir():
                copy(f, data / split / f.name)
        copy(local / "veri/test/ATIF.txt", data / "ATIF.txt")
        if any((core / f.relative_to(edge)).exists() for f in edge.rglob("*") if f.is_file()):
            raise RuntimeError("Ek ile temel prova çakışıyor")
        print("Açık akış dosyaları", manifest(edge, "AKIS.sha256"))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for k in ("local", "stage", "target"):
        p.add_argument(k, type=Path)
    p.add_argument("--extras", type=Path)
    build(**vars(p.parse_args()))
