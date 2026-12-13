"""Yalnız açık eğitim/doğrulama kümeleri ve küçük eğitim kaynak paketi. Ağ kullanmaz."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def prepare(data, dest):
    root = Path(__file__).resolve().parents[1]
    if root in dest.resolve().parents or dest.exists():
        raise ValueError("Takımın dışında yeni bir hedef gerekli")
    m = json.loads((data / "manifest.json").read_text())
    if m.get("source") != "10.5281/zenodo.20426189" or m.get("license") != "CC BY 4.0" or "test" in m:
        raise ValueError("Yalnız açık eğitim ve doğrulama kullanılabilir")
    for split in ("train", "val"):
        file = data / (split + ".npz")
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest() != m[split]["sha256"]:
            raise ValueError("Kaynak doğrulanamadı")
    dest.mkdir(parents=True)
    code = [
        "src/yama.py",
        "src/durus.py",
        "training/egit.py",
        "training/envanter.py",
        "training/disari.py",
        "training/durus.json",
        "training/requirements-kaggle.txt",
        "LICENSE",
    ]
    for rel in code:
        to = dest / rel
        to.parent.mkdir(exist_ok=True)
        shutil.copy2(root / rel, to)
    for name in ("train.npz", "val.npz", "manifest.json", "ATIF.txt"):
        shutil.copy2(data / name, dest / name)
    print("Yerel eğitim girdisi", m["train"]["n"], m["val"]["n"], "test hariç")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.data, a.out)
