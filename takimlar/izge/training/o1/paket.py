"""Yalnız doğrulanmış açık veri ve çalıştırma koduyla asgari O1 paketi."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

SHA = "9bb8fa83323036ec510107ee9874a69d0aa191cde109c111e1db42f1ed5dda37"
TEAM = Path("takimlar/izge")


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def manifest(dest, name="SHA256SUMS"):
    files = sorted(f for f in dest.rglob("*") if f.is_file() and f.name != name)
    assert files and not any(f.is_symlink() for f in files)
    with (dest / name).open("x") as out:
        for f in files:
            out.write(sha(f) + "  " + f.relative_to(dest).as_posix() + "\n")
    return len(files)


def bundle(source, test, target):
    team = source / TEAM
    model = team / "model/durus.onnx"
    meta = json.loads((test / "manifest.json").read_text())
    if (
        meta["source"] != "10.5281/zenodo.20426189"
        or meta["jury_count"] != 500
        or sha(model) != SHA
    ):
        raise ValueError("Kaynak veya model doğrulanamadı")
    files = [
        Path(p)
        for p in (
            "model/durus.onnx",
            "docs/ATIF.txt",
            "test-seti/siniflar.txt",
            "degerlendir.sh",
            "src/yama.py",
            "src/durus.py",
            "src/ti_uyum.py",
            "src/degerlendir.py",
            "LICENSE",
        )
    ]
    for label, count in (("ayakta", 278), ("yatiyor", 222)):
        items = sorted((team / "test-seti/goruntuler" / label).glob("z1-*.png"))
        if len(items) != count:
            raise ValueError("Sınıf sayısı")
        files.extend(p.relative_to(team) for p in items)
    target.mkdir(parents=True)
    for p in files:
        src = team / p
        if (
            not src.is_file()
            or src.is_symlink()
            or not src.resolve().is_relative_to(team.resolve())
        ):
            raise ValueError("Kaynak dosya")
        if p.parts[0] == "test-seti" and sha(src) != sha(test / p):
            raise ValueError("Kırpım farkı")
        if p.parts[0] == "src" and sha(src) != sha(TEAM / p):
            raise ValueError("Kod sürümü")
        dst = target / TEAM / p
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
    print(manifest(target), "dosya")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("prova", "test", "hedef"):
        a.add_argument(k, type=Path)
    args = a.parse_args()
    bundle(args.prova, args.test, args.hedef)
