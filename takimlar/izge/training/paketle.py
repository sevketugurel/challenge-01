"""Yerel jüri provası. Sadece açık veriden üretilen dosyalar ve takım kaynakları."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def copy_bundle(data, model, target):
    if target.exists():
        raise FileExistsError("Yeni ve boş bir hedef seçin")
    root = Path(__file__).resolve().parents[1]
    if root in target.resolve().parents:
        raise ValueError("Paket çalışma ağacının dışında olmalı")
    meta = json.loads((data / "manifest.json").read_text())
    origin = json.loads((model / "export.json").read_text())
    if meta["source"] != "10.5281/zenodo.20426189" or meta.get("jury_count") != 500:
        raise ValueError("Açık veri manifesti bekleniyor")
    if hashlib.sha256((model / "durus.onnx").read_bytes()).hexdigest() != origin["sha256"]:
        raise ValueError("Model özeti değişti")
    samples = data / "test-seti"
    images = sorted((samples / "goruntuler").glob("*/*.png"))
    if len(images) != meta["jury_count"] or any(
        p.is_symlink() or not p.name.startswith("z1-") for p in images
    ):
        raise ValueError("Örnek sayısı veya kimlik farklı")
    team = target / "izge"
    team.mkdir(parents=True)
    for name in ["LICENSE", "README.md", "apt.txt", "requirements.txt", "degerlendir.sh"]:
        shutil.copy2(root / name, team / name)
    for folder in ["docs", "src", "training", "test-seti", "model"]:
        for source in (root / folder).rglob("*"):
            if not source.is_file() or source.is_symlink():
                continue
            if source.suffix not in (".py", ".md", ".sh", ".json", ".txt", ".csv", ".ipynb", ".html"):
                continue
            if folder in ("model", "test-seti") and source.name != "README.md":
                continue
            if any(p.startswith(".") or p == "__pycache__" for p in source.relative_to(root).parts):
                continue
            dest = team / source.relative_to(root)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(source, dest)
    (team / "model").mkdir(exist_ok=True)
    shutil.copy2(model / "durus.onnx", team / "model/durus.onnx")
    shutil.copy2(data / "ATIF.txt", team / "docs/ATIF.txt")
    shutil.copy2(samples / "siniflar.txt", team / "test-seti/siniflar.txt")
    for img in images:
        dest = team / "test-seti" / img.relative_to(samples)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, dest)
    print(len(images), "açık test kırpımı, 1 ONNX, otomatik aktarım yok")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ("data", "model", "target"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    copy_bundle(a.data, a.model, a.target)
