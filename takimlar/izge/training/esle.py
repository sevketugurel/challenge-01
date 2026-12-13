"""Görüntüde dağılmış durağan özniteliklerle kanal ve bakış açısı eşleme deneyi."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from acilar import template
from envanter import read, save


def features(gray):
    clahe = cv2.createCLAHE(2, (8, 8)).apply(gray)
    mask = np.zeros_like(gray)
    mask[38:328, 18:622] = 255
    kp, d = cv2.SIFT_create(nfeatures=900, contrastThreshold=0.025).detectAndCompute(clahe, mask)
    return np.float32([k.pt for k in kp]), d


def compare(a, b):
    x, d = a
    y, e = b
    if d is None or e is None or min(len(d), len(e)) < 6:
        return [0, 0, None]
    pairs = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=40)).knnMatch(d, e, k=2)
    match = [m for m, n in pairs if m.distance < 0.74 * n.distance]
    if len(match) < 4:
        return [0, 0, None]
    p = x[[m.queryIdx for m in match]]
    q = y[[m.trainIdx for m in match]]
    h, good = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=4)
    if h is None or not 0.7 < np.linalg.norm(h[0, :2]) < 1.3 or abs(h[0, 1]) > 0.22:
        return [0, 0, None]
    seen = good[:, 0] == 1
    count = len(set(map(tuple, np.int32(p[seen] / [128, 90]))))
    return [int(seen.sum()), count, round(float(np.linalg.norm(h[:2, 2])), 2)]


def run(folder, output):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1)
    groups = read(folder / "kanallar.json")
    shots = read(folder / "arsiv/snap.json")
    refs = {}
    for root in sorted((folder / "kare").glob("R1-*")):
        size = len(read(root / "index.json")["times"])
        refs[root.name] = features(
            template([root / f"{i:06}.jpg" for i in np.linspace(0, size - 1, 9, dtype=int)])
        )
    channels = {}
    for channel, v in groups.items():
        for bright in (True, False):
            ids = [i for i in v["selected"] if (shots[i]["color"] >= 1) == bright]
            if ids:
                files = [folder / "arsiv" / (i + ".jpg") for i in ids]
                channels[(channel, "color" if bright else "mono")] = features(template(files))
    report = {}
    for rec, f in refs.items():
        comparisons = {k: compare(f, g) for k, g in refs.items() if rec != k}
        comparisons.update({c + "-" + mode: compare(f, g) for (c, mode), g in channels.items()})
        report[rec] = comparisons
        print(rec, sorted(comparisons.items(), key=lambda x: x[1][0], reverse=True)[:3])
    health = {}
    for c, v in groups.items():
        hits = []
        for key in v["selected"]:
            frame = features(cv2.imread(str(folder / "arsiv" / (key + ".jpg")), 0))
            mode = "color" if shots[key]["color"] >= 1 else "mono"
            val = compare(frame, channels[(c, mode)])
            hits.append(val)
        health[c] = hits
    save(output, dict(records=report, health=health))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.folder, a.output)
