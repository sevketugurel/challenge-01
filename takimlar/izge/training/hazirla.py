"""Yalnız izinli açık örnekleri dönüştür. Eğitim paketi test verisi içermez."""

import argparse
import hashlib
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from envanter import read, save
from yama import CLASSES, patch


def dataset(manifest, pathmap, output, evaluate=False):
    data = read(manifest)
    if (data["source"], data["license"], data["classes"]) != (
        "10.5281/zenodo.20426189",
        "CC BY 4.0",
        ["standing", "lying"],
    ):
        raise ValueError("Kaynak veya sınıflar doğrulanamadı")
    mapping = read(pathmap)
    groups = {}
    hashes = {}
    keys = set()
    for row in data["samples"]:
        ident = row["id"]
        if mapping[ident]["source"] != "Z1" or row["origin"] != "published_unverified":
            raise ValueError("Veri karışımı")
        fold = row["split"]
        if fold not in ("train", "val", "test") or ident in keys:
            raise ValueError("Kimlik veya bölüm hatası")
        keys.add(ident)
        if (
            groups.setdefault(row["group"], fold) != fold
            or hashes.setdefault(row["sha256"], fold) != fold
        ):
            raise ValueError("Kayıt ya da görüntü sızıntısı")
    output.mkdir(parents=True, exist_ok=True)
    summary = {k: data[k] for k in ("license", "author", "source", "version")}
    summary.update(
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        classes=CLASSES,
        change="Grup ayrımı, tekrar eleme, kutu kırpımı ve gri ölçek. Otomatik aktarım yok.",
    )
    for fold in ["test"] if evaluate else ["train", "val"]:
        bundle = []
        for row in data["samples"]:
            if row["split"] != fold:
                continue
            src = Path(mapping[row["id"]]["path"])
            if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Kaynak değişti")
            im = cv2.imread(str(src))
            if im is None or im.shape[:2] != (row["height"], row["width"]):
                raise ValueError("Bozuk görüntü")
            for idx, (label, *box) in enumerate(row["boxes"]):
                w = (box[2] - box[0]) * im.shape[1]
                h = (box[3] - box[1]) * im.shape[0]
                image = patch(im, box)
                uid = f"{row['id']}-{idx:03}"
                bundle.append((uid, image, label, w / h, row["group"], row["width"]))
        uid, images, y, ar, groups_v, widths = zip(*bundle)
        file = output / (fold + ".npz")
        np.savez_compressed(
            file,
            x=np.stack(images),
            y=np.asarray(y, np.int64),
            ratio=ar,
            group=groups_v,
            width=widths,
            id=uid,
        )
        summary[fold] = dict(
            n=len(y),
            classes=dict(Counter(y)),
            groups=sorted(set(groups_v)),
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        )
        if evaluate:
            # Sabit sıralı, model sonucuna bakılmadan seçilmiş <500 jüri örneği.
            test = output / "test-seti"
            for name in CLASSES:
                (test / "goruntuler" / name).mkdir(parents=True, exist_ok=True)
            (test / "siniflar.txt").write_text("\n".join(CLASSES) + "\n")
            chosen = sorted(bundle, key=lambda r: hashlib.sha256(("17/" + r[0]).encode()).hexdigest())[
                :500
            ]
            for key, image, label, *_ in chosen:
                if not cv2.imwrite(
                    str(test / "goruntuler" / CLASSES[label] / (key.lower() + ".png")), image
                ):
                    raise OSError("Örnek yazılamadı")
            summary["jury_count"] = len(chosen)
        print(fold, len(y), dict(Counter(y)))
    save(output / "manifest.json", summary)
    (output / "ATIF.txt").write_text(
        "Nilmini Pusweli, 2026. https://doi.org/10.5281/zenodo.20426189\n"
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/\n" + summary["change"] + "\n"
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("pathmap", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    dataset(a.manifest, a.pathmap, a.output, a.test)
