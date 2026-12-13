"""Eğitim ve doğrulama sınırında piksel ve grup sızıntısı kontrolü."""

import argparse
import hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import cv2
from ortak01 import write
from egit01 import config, dataset, require


def signatures(folder, conf, split):
    _, labels = dataset(folder, conf, split, 384)
    with np.load(folder / (split + ".npz"), allow_pickle=False) as a:
        raw = a["gray"]
    result = []
    pos = 0
    for row in labels:
        w, h = row["width"], row["height"]
        im = raw[pos : pos + w * h].reshape(h, w)
        pos += w * h
        reduced = cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA)
        vals = cv2.dct(reduced.astype(np.float32))[:8, :8].ravel()
        packed = int.from_bytes(np.packbits(vals > np.median(vals[1:])).tobytes(), "big")
        result.append(
            (
                row["group"],
                row["index"],
                hashlib.sha256(im.tobytes()).hexdigest(),
                packed,
                cv2.resize(im, (96, 40), interpolation=cv2.INTER_AREA),
            )
        )
    return result


def audit(folder, dest):
    c = config(folder)
    x, y = (signatures(folder, c, s) for s in ("train", "val"))
    errors = Counter()
    groups = Counter()
    distances = []
    mad = []
    for i, r in enumerate(x + y):
        for j, t in enumerate((x + y)[:i]):
            cross = j < len(x) <= i
            d = (r[3] ^ t[3]).bit_count()
            delta = float(cv2.mean(cv2.absdiff(r[4], t[4]))[0])
            if r[2] == t[2]:
                errors["exact"] += 1
            if d <= 8 and delta <= 3:
                errors["near"] += 1
                if r[0] == t[0] and abs(r[1] - t[1]) <= 1:
                    errors["adjacent"] += 1
                if cross:
                    errors["cross_near"] += 1
            if cross:
                mad.append(delta)
                if d <= 4:
                    distances.append(round(delta, 4))
                    groups[f"{t[0]}-{r[0]}"] += 1
    report = dict(
        train=len(x),
        validation=len(y),
        group_cross=sorted(set(c["train"]["groups"]) & set(c["val"]["groups"])),
        missing=0,
        invalid=0,
        exact_pairs=errors["exact"],
        near_pairs=errors["near"],
        adjacent_near=errors["adjacent"],
        cross_near=errors["cross_near"],
        near_rule="pHash64 <= 8 and mean absolute pixel difference <= 3, area resize 96x40",
        cross_pairs=len(mad),
        min_cross_mad=min(mad),
        phash_le4_mad=distances,
        flagged_groups=groups,
    )
    write(dest, report)
    require(not (errors["exact"] or errors["cross_near"] or report["group_cross"]))
    print(
        "Eğitim ve doğrulama",
        len(x),
        len(y),
        "yakın",
        report["cross_near"],
        "en düşük MAD",
        round(min(mad), 3),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    audit(a.data, a.dest)
