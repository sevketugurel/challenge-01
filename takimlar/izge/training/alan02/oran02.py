"""Açık doğrulama grubunda politika etkisini değişmeyen pikseller üzerinde ayır."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from sabitle02 import read, sha, check, H, R, M
from alan_motor import views, dims, crop_geom
from motor01 import Pipeline
from yerel_ti import suppress
from merkez_olc import Merkez
from olcum01 import score
from yama import patch
from ortak01 import table, write
from acik_kare import HASH

POL = {
    "A0": "base",
    "N": "nms",
    "W": "weighted",
    "NW": "single",
    "A1": "wide_recall",
    "A2": "strict",
    "A3": "recall",
    "EMA1": "wide_recall",
    "EMA0": "base",
    "EMA2": "strict",
    "EMA3": "recall",
}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    src = read(M / "open.json")
    check(src["manifest"] == HASH and len(src["val"]) == 61, "Açık veri sürümü")
    data = src["val"]
    pipe = Pipeline(M / "merkez.onnx", M / "durus.onnx", R / "zoo/8220-embedded.onnx")
    ema = Merkez(M / "ema5.onnx")
    by = {m: dict(pred={}, classes={}) for m in POL}
    geometry = {}
    for i, r in enumerate(data):
        k = r["id"]
        p = M / "val" / (k + ".jpg")
        check(r["split"] == "val" and r["sha256"] == sha(p), "Doğrulama özeti")
        im = cv2.imread(str(p))
        y = suppress(pipe.y.detect(im))
        h, w = im.shape[:2]
        geometry[k] = dict(image=dims(w, h), policy={})
        cache = {}
        for m, code in POL.items():
            boxes, passes = views(im, ema if m.startswith("EMA") else pipe.c, y, code)
            by[m]["pred"][k] = boxes
            cls = []
            for b in boxes:
                key = tuple(b[:4])
                if key not in cache:
                    cache[key] = int(np.argmax(pipe.pose.predict(patch(im, b[:4]))))
                cls.append(cache[key])
            by[m]["classes"][k] = cls
            geometry[k]["policy"][m] = dict(
                passes=len(passes), pose=[crop_geom(w, h, b) for b in boxes]
            )
    for m, path in [
        ("A0", "tam/mac-val-base-kutular.json"),
        ("A1", "tam/mac-val-candidate-kutular.json"),
        ("A2", "tam/mac-val-strict-kutular.json"),
        ("EMA1", "egitim/erken/ema-val.json"),
    ]:
        check(by[m] == read(H / "rapor" / path), "İlk sonuçla uyuşmayan " + m)
    metrics = []
    for group in ("all", "narrow", "wide"):
        t = [
            r
            for r in data
            if group == "all" or (r["width"] / r["height"] > 2.5) == (group == "wide")
        ]
        for m, v in by.items():
            s = score(t, {r["id"]: v["pred"][r["id"]] for r in t}, v["classes"])
            metrics.append(dict(group=group, method=m, **s))
        print(
            group,
            [
                (r["method"], r["correct"], r["tp"], r["fp"])
                for r in metrics
                if r["group"] == group
            ],
        )
    table(out / "acik.csv", metrics)
    write(out / "sekiller.json", geometry)
    write(
        out / "ciktilar.json",
        dict(
            truth=[
                {k: r[k] for k in ("id", "boxes", "width", "height", "group")}
                for r in data
            ],
            methods=by,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
