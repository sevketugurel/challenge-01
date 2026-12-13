"""Geniş kamera görünümünde örtüşmeli yatay dilimlerin marjinal katkısı."""

import argparse
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algila import Detector, now, desc


def overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return (
        ix
        * iy
        / max(1e-12, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy)
    )


def slices(img, detector, steps=3, full=True):
    w = img.shape[1]
    width = round(w * 1.32 / steps)
    sources = [(0, w)] if full else []
    for j in range(steps):
        left = round((w - width) * j / (steps - 1))
        sources.append((left, left + width))
    all_boxes = []
    for x, u in sources:
        boxes, _ = detector.detect(img[:, x:u])
        for left, t, r, b, c in boxes:
            if (x and left < 0.01) or (u < w and r > 0.99):
                continue
            all_boxes.append([(left * (u - x) + x) / w, t, (r * (u - x) + x) / w, b, c])
    keep = []
    for box in sorted(all_boxes, key=lambda b: -b[4]):
        if all(overlap(box, a) < 0.55 for a in keep):
            keep.append(box)
    return keep


def run(folder, steps, wide_only, threshold):
    cv2.setNumThreads(1)
    d = Detector(threshold)
    times = {"narrow": [], "wide": []}
    pred = {}
    for f in sorted(folder.glob("Z1-*.jpg")):
        im = cv2.imread(str(f))
        wide = im.shape[1] / im.shape[0] > 2.4
        t = now()
        pred[f.stem] = slices(im, d, steps) if wide or not wide_only else d.detect(im)[0]
        times["wide" if wide else "narrow"].append(now() - t)
    print(
        "IZGE_RESULT "
        + json.dumps(
            dict(
                meta=d.meta,
                pred=pred,
                steps=steps,
                wide_only=wide_only,
                ms={k: desc(x) for k, x in times.items()},
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("--steps", type=int, choices=(2, 3, 4), default=3)
    p.add_argument("--wide-only", action="store_true")
    p.add_argument("--score", type=float, default=0.1)
    a = p.parse_args()
    run(a.images, a.steps, a.wide_only, a.score)
