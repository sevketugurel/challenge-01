"""Kutu uzlaşması ve bire bir eşleşme. Yayınlanmış etiketler çiftlik doğrusu değildir."""

import argparse
from collections import Counter
from pathlib import Path

from merkez import iou


def cows(result, threshold=0.5, nms=0.65):
    keep = []
    for label, score, *a in sorted(result["boxes"], key=lambda x: -x[1]):
        if label != "cow" or score < threshold:
            continue
        if all(iou(a, b[1:]) < nms for b in keep):
            keep.append([score, *a])
    return keep


def pairs(pred, truth, minimum=0.5):
    remaining = set(range(len(truth)))
    assigned = []
    for j, b in sorted(enumerate(pred), key=lambda r: -r[1][0]):
        if not remaining:
            break
        score, ix = max((iou(b[1:], truth[i][1:]), i) for i in remaining)
        if score >= minimum:
            assigned.append((j, ix, score))
            remaining.remove(ix)
    return assigned


def agree(a, b, threshold=0.5):
    matched = pairs(a, b, threshold)
    return [
        [round((a[i][0] * b[j][0]) ** 0.5, 5)]
        + [round((aa + bb) / 2, 5) for aa, bb in zip(a[i][1:], b[j][1:])]
        for i, j, _ in matched
    ]


def metrics(a, b, truth, low=0.5, high=0.5):
    schemes = ["df", "rt", "both"]
    out = {}
    ids = sorted(set(a) & set(b) & set(truth))
    for scheme in schemes:
        scores = Counter()
        for i in ids:
            x, y = cows(a[i], low), cows(b[i], high)
            pred = x if scheme == "df" else y if scheme == "rt" else agree(x, y)
            gt = truth[i]["boxes"]
            matched = pairs(pred, gt)
            scores.update({"pred": len(pred), "gt": len(gt), "match": len(matched)})
        p, r = scores["match"] / max(1, scores["pred"]), scores["match"] / max(1, scores["gt"])
        out[scheme] = dict(
            n=len(ids),
            **scores,
            p=round(p, 4),
            r=round(r, 4),
            f1=round(2 * p * r / max(1e-9, p + r), 4),
        )
    return out


if __name__ == "__main__":
    from envanter import read, save

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    df, rt = (read(args.results / (k + ".json")) for k in ["df", "rt"])
    val = {r["id"]: r for r in read(args.dataset)["samples"] if r["split"] == "val"}
    if not val or not set(val) <= set(df) & set(rt):
        raise ValueError("Doğrulama kümesi veya öğretmen gözlemi eksik")
    outcomes = {"df0.55_rt0.45": metrics(df, rt, val, 0.55, 0.45)}
    for level in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        m = metrics(df, rt, val, level, level)
        outcomes[str(level)] = m
        print(level, m["df"]["n"], "df/rt/both", [(k["p"], k["r"], k["f1"]) for k in m.values()])
    save(args.results / "det_val.json", outcomes)
