"""Yerel CPU, sabit YOLOX-S ve İzge modellerinden karşılaştırmalı ikinci tur çıktısı."""

import os
import argparse
from pathlib import Path
import cv2
from dondur import R, BASE, read, check, sha
from ortak01 import write
from motor01 import Pipeline
from tespit import agree, cows, pairs
from yama import patch


def run(root):
    spec = read(root / "havuz.json")
    hashes = read(root / "imza.json")
    df = read(root / "df.json")
    rt = read(root / "rt.json")
    pipe = Pipeline(
        R / "md/merkez.onnx", BASE / "sonuclar/model/durus.onnx", R / "zoo/8220-embedded.onnx"
    )
    path = root / "motor"
    path.mkdir(exist_ok=True)
    for k, e in spec.items():
        photo = root / "girdi" / (k + ".jpg")
        check(
            sha(photo) == hashes[k]["sha256"] == df[k]["sha256"] == rt[k]["sha256"],
            "Görüntü denetimi",
        )
        f = path / (k + ".json")
        if f.exists():
            check(read(f)["sha256"] == hashes[k]["sha256"], "Önbellek uyumsuz")
            continue
        im = cv2.imread(str(photo))
        left, right = cows(df[k], 0.55), cows(rt[k], 0.45)
        fitted = agree(left, right)
        proposals, classes, stats = pipe.run(im, "base")
        post = [round(float(pipe.pose.predict(patch(im, b))[1]), 4) for _, *b in fitted]
        hit = pairs([[p, *b] for *b, p in proposals], fitted)
        write(
            f,
            dict(
                sha256=hashes[k]["sha256"],
                proxy=fitted,
                posture=post,
                df=len(left),
                rt=len(right),
                hybrid=proposals,
                classes=classes,
                matched=len(hit),
                matched_indices=[j for _, j, _ in hit],
                origin="machine_unverified",
                timing=stats,
            ),
        )
    print(len(spec), "kare, yalnız yerel işlem", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
