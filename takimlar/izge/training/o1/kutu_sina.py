"""TI dedektörünü yerelde, eşik seçimi yalnız val üzerinde olmak üzere karşılaştır."""

import json
from collections import Counter
import argparse
from pathlib import Path

from acik_kare import rows
from tespit import pairs
from kalite import iou


def score(ground, pred, threshold):
    c = Counter()
    for r in ground:
        truth = r["boxes"]
        crowded = [
            any(i != j and iou(b[1:], q[1:]) >= 0.1 for j, q in enumerate(truth))
            for i, b in enumerate(truth)
        ]
        found = [[s, *b] for *b, s in pred[r["id"]] if s >= threshold]
        hits = {i for _, i, _ in pairs(found, truth)}
        c.update(
            frames=1,
            predictions=len(found),
            boxes=len(truth),
            matched=len(hits),
            blank=int(not found),
        )
        for i, box in enumerate(truth):
            for group in (
                ("lying" if box[0] else "standing"),
                "overlap" if crowded[i] else "isolated",
            ):
                c[group] += 1
                c[group + "_hit"] += int(i in hits)

    def ratio(n, d):
        return round(n / max(d, 1), 5)

    return dict(
        **c,
        confidence=threshold,
        precision=ratio(c["matched"], c["predictions"]),
        recall=ratio(c["matched"], c["boxes"]),
        f1=ratio(2 * c["matched"], c["predictions"] + c["boxes"]),
        **{
            k + "_recall": ratio(c[k + "_hit"], c[k])
            for k in ("lying", "standing", "overlap", "isolated")
        },
    )


def report(root, split, detections, threshold):
    annotations = rows(root, split)
    pred = detections["pred"]
    if not {r["id"] for r in annotations} == set(pred):
        raise ValueError("Eksik veya başka bölüme ait çıktı")
    if split == "test" and threshold is None:
        raise ValueError("Testten önce eşiği dondur")
    result = {"split": split, "iou": 0.5, "model": detections["meta"]["sha256"]}
    if threshold is None:
        search = [score(annotations, pred, s) for s in (0.10, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)]
        threshold = max(search, key=lambda v: v["f1"])["confidence"]
        result["search"] = search
    if threshold < detections["meta"]["score"]:
        raise ValueError("İstenen alt sınır ölçülmedi")
    result["total"] = score(annotations, pred, threshold)
    result["groups"] = {
        str(k): score([r for r in annotations if r["group"] == k], pred, threshold)
        for k in sorted({r["group"] for r in annotations})
    }
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("split", choices=["val", "test"])
    ap.add_argument("detection", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--threshold", type=float)
    a = ap.parse_args()
    data = report(a.root, a.split, json.loads(a.detection.read_text()), a.threshold)
    with a.output.open("x") as f:
        json.dump(data, f, indent=2)
    print(data["total"])
    print([(k, v["f1"]) for k, v in data["groups"].items()])
