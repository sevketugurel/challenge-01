"""Kaggle için açık ve ayrı train/val kopyası. Ağ erişimi ve aktarım yok."""

import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from komsu_egit import digest, write
from merkez import WIDTH, HEIGHT


PUBLIC = "2cf60a2c1844af2553e62e694a3a5d843ec545dcab30c065345f8e294eddca23"
START = "b0403d0de8f6d80b57bc21f84346c3090f2b8ffe9fdbf1a9b68fe45a8fa5d808"


def prepare(local, dest):
    archive = local / "veri/acik/zenodo-v1.json"
    model = local / "sonuclar/kucuk/best.pt"
    if digest(archive) != PUBLIC or digest(model) != START:
        raise ValueError("İzinli açık kaynak sürümü gerekli")
    rows = json.loads(archive.read_text())
    paths = json.loads((local / "envanter/paths.json").read_text())
    start = torch.load(model, weights_only=True, map_location="cpu")
    if start["identity"][0] != PUBLIC or rows["license"] != "CC BY 4.0":
        raise ValueError("Kaynak doğrulanamadı")
    dest.mkdir(parents=True)
    torch.save(start["net"], dest / "start.pt")
    meta = dict(
        seed=29,
        source=rows["source"],
        license=rows["license"],
        initial=digest(dest / "start.pt"),
        origin=START,
        threshold=0.35,
        epochs=4,
        policy="paired final epoch, no test evaluation",
    )
    source = Path(__file__).parent
    for file in (
        "komsu_egit.py",
        "kucuk_tespit.py",
        "tespit.py",
        "requirements-kaggle.txt",
    ):
        shutil.copyfile(source / file, dest / file)
    shutil.copyfile(source.parent / "src/merkez.py", dest / "merkez.py")
    shutil.copyfile(source.parent / "LICENSE", dest / "LICENSE")
    shutil.copyfile(local / "veri/egitim/ATIF.txt", dest / "ATIF.txt")
    by_group = {}
    seen = set()
    for r in rows["samples"]:
        if by_group.setdefault(r["group"], r["split"]) != r["split"] or r["sha256"] in seen:
            raise ValueError("Grup veya kopya sızıntısı")
        seen.add(r["sha256"])
    for split in ("train", "val"):
        data = [r for r in rows["samples"] if r["split"] == split]
        imgs, labels, groups = [], [], []
        offsets = [0]
        for r in data:
            ref = paths[r["id"]]
            path = Path(ref["path"])
            if (
                ref["source"] != "Z1"
                or digest(path) != r["sha256"]
                or r["origin"] != "published_unverified"
            ):
                raise ValueError("Etiket veya görüntü kaynağı")
            frame = cv2.imread(str(path), 0)
            imgs.append(cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
            labels.extend(r["boxes"])
            groups.append(r["group"])
            offsets.append(len(labels))
        dst = dest / (split + ".npz")
        np.savez_compressed(
            dst,
            x=np.stack(imgs),
            labels=np.array(labels, np.float64),
            offsets=np.array(offsets),
            group=np.array(groups),
        )
        meta[split] = dict(
            n=len(groups), boxes=len(labels), groups=sorted(set(groups)), sha256=digest(dst)
        )
    write(dest / "experiment.json", meta)
    files = sorted(dest.iterdir())
    with (dest / "SHA256SUMS").open("x") as checksums:
        for f in files:
            checksums.write(digest(f) + "  " + f.name + "\n")
    print([(k, meta[k]["n"], meta[k]["boxes"]) for k in ("train", "val")])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("local", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    prepare(a.local, a.dest)
