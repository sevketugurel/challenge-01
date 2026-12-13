"""Ağı ortak kullanan ölçümlere ek olarak bağımsız, sırayla ve gerçek karelerde uçtan uca süre."""

import argparse
from pathlib import Path
import os, random
from time import perf_counter
import av
import numpy as np
from dondur import read, sha, check
from sabitle02 import BASE, M, R, D, RULES
from alan_motor import signal, roi, merge
from politika import project
from motor01 import Pipeline
from ortak01 import table
from yanit02 import preflight


def standalone(pipe, im, targets, name):
    h, w = im.shape[:2]
    start = perf_counter()
    boxes, poses, stage = pipe.run(im, "base" if name == "regional" else name)
    runs = 0
    if name == "regional":
        for t in targets:
            if signal(boxes, t)["flag"] is not None:
                continue
            a, b, c, d = roi(w, h, t)
            local, lab, _ = pipe.run(im[b:d, a:c], "base")
            runs += 1
            tr = (a / w, b / h, (c - a) / w, (d - b) / h)
            mapped = project(local, tr)
            new = merge(boxes, mapped, t)
            poses.extend(lab[mapped.index(z)] for z in new[len(boxes) :])
            boxes = new
    signs = [signal(boxes, q) for q in targets]
    return (
        boxes,
        signs,
        dict(
            ms=1000 * (perf_counter() - start),
            extra=runs,
            det=stage["yolox_ms"],
            center=stage["center_ms"],
            merge=stage["merge_ms"],
            posture=stage["posture_crops_ms"],
        ),
    )


def run(d, dest):
    preflight(d)
    master = read(d / "plan.json")["rows"]
    source = read(BASE / "envanter/paths.json")
    meta = read(BASE / "envanter/files.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    pipes = [
        Pipeline(M / model, M / "durus.onnx", R / "zoo/8220-embedded.onnx")
        for model in ("merkez.onnx", "ema5.onnx")
    ]
    rows = []
    policies = ["A0", "A1", "A2", "A3", "A4-1", "A5"]
    for i, (uid, v) in enumerate(
        sorted((k, y) for k, y in master.items() if y["arm"] == "boxes")
    ):
        key = v["key"]
        check(split[key] == "tarama", "Ayrım")
        path = Path(source[key]["path"])
        check(sha(path) == meta[key]["sha256"], "Dosya özeti")
        with av.open(str(path)) as f:
            f.streams.video[0].thread_count = 1
            im = next(f.decode(video=0)).to_ndarray(format="bgr24")
        saved = read(d / "pred" / (uid + ".json"))["methods"]
        if i == 0:
            for pipe in pipes:
                for _ in range(3):
                    pipe.run(im, "recall")
        seq = list(policies)
        random.Random(77 + i).shuffle(seq)
        for pos, tag in enumerate(seq):
            boxes, signs, measure = standalone(
                pipes[int(tag.startswith("A4"))], im, v["targets"], RULES[tag]
            )
            check(
                boxes == saved[tag]["boxes"] and signs == saved[tag]["signals"],
                "Kutu veya karar farklı",
            )
            rows.append(dict(uid=uid, method=tag, order=pos, **measure))
        if i % 10 == 9:
            print(i + 1, flush=True)
    table(dest / "gecikme.csv", rows)
    summary = []
    for k in policies:
        times = [v["ms"] for v in rows if v["method"] == k]
        q = np.percentile(times, [50, 95, 99]).round(3)
        summary.append(
            dict(
                method=k,
                n=len(times),
                p50=q[0],
                p95=q[1],
                p99=q[2],
                over_500=sum(t > 500 for t in times),
            )
        )
        print(k, q)
    table(dest / "sure.csv", summary)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=D)
    a = p.parse_args()
    run(a.root, a.dest)
