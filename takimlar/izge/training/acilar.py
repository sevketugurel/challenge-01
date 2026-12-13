"""Sabit görünüm eşleşmesi. Aynı saat veya benzer renk kamera kimliği değildir."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from envanter import read, save


def template(files):
    a = [cv2.imread(str(x), cv2.IMREAD_GRAYSCALE) for x in files]
    if not a or any(x is None for x in a):
        raise ValueError("Eksik görünüm örneği")
    return np.median(np.stack(a), axis=0).astype("uint8")


def edge(gray):
    roi = gray[36:331, 32:608]
    blur = cv2.GaussianBlur(roi, (5, 5), 1.2)
    grads = np.stack([cv2.Sobel(blur, cv2.CV_32F, *d) for d in [(1, 0), (0, 1)]])
    val = np.clip(grads, -75, 75)
    return (val / max(float(np.sqrt(np.sum(val * val))), 1)).reshape(-1)


def describe(gray):
    orb = cv2.ORB_create(nfeatures=1300, fastThreshold=12)
    mask = np.zeros_like(gray)
    mask[36:331, 32:608] = 255
    points, desc = orb.detectAndCompute(gray, mask)
    return np.float32([k.pt for k in points]), desc, edge(gray)


def match(left, right):
    a, d, u = left
    b, e, v = right
    score = dict(edge=round(float(np.sum(u * v)), 4), inliers=0, tiles=0, shift=None)
    if d is None or e is None or min(len(d), len(e)) < 4:
        return score
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d, e, k=2)
    good = [m for m, n in matches if m.distance < n.distance * 0.76]
    if len(good) < 4:
        return score
    x = a[[m.queryIdx for m in good]]
    y = b[[m.trainIdx for m in good]]
    h, mask = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=3)
    if h is None:
        return score
    pts = x[mask[:, 0] == 1]
    shift = np.linalg.norm(h[:2, 2])
    cells = len(set(tuple(t) for t in np.int32(pts / [128, 90])))
    score.update(
        inliers=len(pts),
        tiles=cells,
        shift=round(float(shift), 2),
        scale=round(float(np.linalg.norm(h[0, :2])), 4),
    )
    return score


def accept(score):
    return (
        score["inliers"] >= 15
        and score["tiles"] >= 4
        and 0.93 < score["scale"] < 1.07
        and score["shift"] < 42
    ) or score["edge"] >= 0.42


def survey(root, dest, ids):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(13)
    templates = {}
    for ident in ids:
        d = root / "kare" / ident
        n = len(read(d / "index.json")["times"])
        picks = np.linspace(0, n - 1, min(n, 13), dtype=int)
        templates[ident] = describe(template([d / f"{i:06}.jpg" for i in picks]))
    records = {}
    known = {}
    for ident, data in templates.items():
        scores = {k: match(data, v) for k, v in known.items()}
        best = (
            max(scores, key=lambda k: scores[k]["edge"] + 0.005 * min(100, scores[k]["inliers"]))
            if scores
            else ""
        )
        if not best or not accept(scores[best]):
            best = f"C{len(known) + 1:02}"
            known[best] = data
        records[ident] = dict(camera=best, evidence=scores)
    snaps = {}
    for path in sorted((root / "arsiv").glob("S*.jpg")):
        d = describe(cv2.imread(str(path), 0))
        scores = {k: match(d, v) for k, v in known.items()}
        best = max(scores, key=lambda k: scores[k]["edge"] + 0.005 * min(100, scores[k]["inliers"]))
        snaps[path.stem] = dict(camera=best if accept(scores[best]) else "?", evidence=scores)
    save(dest, dict(records=records, snapshots=snaps))
    print("Kayıt", dict(Counter(v["camera"] for v in records.values())))
    print("Anlık", dict(Counter(v["camera"] for v in snaps.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("ids", nargs="+")
    a = p.parse_args()
    survey(a.root, a.dest, a.ids)
