"""Düşük çözünürlüklü yapısal eşleme ile zaman kaydırılmış video kopyası taraması."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from envanter import read, save


def fingerprints(d):
    index = read(d / "index.json")
    times = np.asarray(index["times"])
    f = d / "iz-v1.npy"
    if f.exists():
        table = np.load(f, allow_pickle=False)
        if len(table) == len(times):
            return times, table

    def feature(i):
        im = cv2.imread(str(d / f"{i:06}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        return cv2.resize(im[8:85, 6:154], (40, 22), interpolation=cv2.INTER_AREA).reshape(-1)

    table = np.stack([feature(i) for i in range(len(times))])
    np.save(f, table, allow_pickle=False)
    return times, table


def compare(query, reference):
    t, a = query
    s, b = reference
    # İki karelik zaman adımlarında görsel benzerlik, sonra zaman tutarlılığı.
    sub = np.unique(np.linspace(0, len(a) - 1, min(25, len(a))).astype(int))
    u = a[sub].astype("float32")
    v = b.astype("float32")
    for x in (u, v):
        x -= x.mean(1, keepdims=True)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1)
    sim = u @ v.T
    pairs = np.argmax(sim, axis=1)
    shift = s[pairs] - t[sub]
    off = float(np.median(shift))
    indices = np.searchsorted(s, t + off)
    indices = np.minimum(len(s) - 1, indices)
    prev = np.maximum(0, indices - 1)
    indices = np.where(np.abs(s[prev] - t - off) < np.abs(s[indices] - t - off), prev, indices)
    error = np.abs(a.astype("float32") - b[indices]).mean(1)
    mad = float(np.median(error))
    support = float((np.abs(shift - off) < 1.5).mean())
    coverage = float((np.abs(s[indices] - t - off) < 0.6).mean())
    return dict(
        offset=round(off, 3),
        support=round(support, 3),
        coverage=round(coverage, 3),
        mad=round(mad, 3),
        p90=round(float(np.percentile(error, 90)), 3),
        similarity=round(float(np.median(sim.max(1))), 4),
        likely_copy=bool(mad < 5 and coverage > 0.90 and support > 0.6),
    )


def scan(root, dest):
    data = {x.name: fingerprints(x) for x in sorted(root.iterdir()) if (x / "index.json").exists()}
    prim = [k for k in data if k.startswith("R1-")]
    report = {}
    for k, arr in data.items():
        comps = {j: compare(arr, data[j]) for j in prim if j != k}
        best = min(comps, key=lambda j: comps[j]["mad"])
        report[k] = {"best": best, **comps[best]}
    save(dest, report)
    for k, v in report.items():
        print(k, v["best"], v["offset"], v["mad"], v["support"], v["similarity"], v["likely_copy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    scan(a.frames, a.dest)
