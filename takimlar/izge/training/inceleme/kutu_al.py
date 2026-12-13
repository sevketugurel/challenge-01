"""Yerel kutu düzeltmelerini doğrula. Eğitim aktarımı için ayrıca karar gerekir."""

from pathlib import Path
import os
import argparse
import math
from collections import Counter
from dondur import read, check, sha
from ikinci import canonical
from ortak01 import write
from merkez import iou
from tespit import pairs


def validate(entry):
    check(
        set(entry) == {"boxes", "status"}
        and entry["status"] in ("pending", "insufficient", "checked"),
        "Onay alanı",
    )
    boxes = entry["boxes"]
    check(type(boxes) is list and len(boxes) <= 300, "Kutu sayısı")
    for obj in boxes:
        check(
            set(obj) == {"box", "posture", "visibility", "origin"}
            and obj["origin"] in ("manual_edit", "machine_unverified"),
            "Öneri kaynağı",
        )
        check(
            obj["posture"] in ("standing", "lying", "unknown")
            and obj["visibility"] in ("unknown", "visible", "partial", "severe"),
            "Nitelik",
        )
        check(
            type(obj["box"]) is list
            and len(obj["box"]) == 4
            and all(type(x) in (int, float) and math.isfinite(x) for x in obj["box"]),
            "Sayısal koordinat",
        )
        x, y, a, b = obj["box"]
        check(0 <= x < a <= 1 and 0 <= y < b <= 1, "Kutu sınırı")
    check(len(set(tuple(b["box"]) for b in boxes)) == len(boxes), "Aynı kutu iki kez")


def ingest(folder, response, dest):
    meta = read(folder / "anahtar/kutu.json")
    check(meta["batch"] == canonical(meta["entries"])[:16], "Kutu eşlemesi değişti")
    submission = read(response)
    check(
        set(submission) == {"records", "batch"}
        and submission["batch"] == meta["batch"]
        and set(submission["records"]) == set(meta["entries"]),
        "Kutu partisi",
    )
    counts = Counter()
    rows = {}
    for uid, entry in submission["records"].items():
        ref = meta["entries"][uid]
        check(sha(folder / "kutu" / (uid + ".jpg")) == ref["sha256"], "Görsel özeti")
        validate(entry)
        counts[entry["status"]] += 1
        if entry["status"] != "checked":
            continue
        b = entry["boxes"]
        caution = sum(iou(a["box"], v["box"]) > 0.90 for i, a in enumerate(b) for v in b[:i])
        counts["near_duplicate_pairs"] += caution
        scores = [[1, *z["box"]] for z in ref["proposals"]["initial"]]
        match = pairs(scores, [[0, *z["box"]] for z in b])
        counts.update(
            checked_boxes=len(b),
            initial=len(scores),
            matched=len(match),
            additions=len(b) - len(match),
            removed=len(scores) - len(match),
        )
        counts.update(x["visibility"] for x in b)
        rows[uid] = dict(
            boxes=b,
            review="one_human_corrected",
            near_duplicate_pairs=caution,
            use_for_training=False,
            independent_detection_truth=False,
        )
    check(not dest.exists(), "Mevcut onay kaydı korunuyor")
    write(
        dest,
        dict(batch=meta["batch"], submitted_sha=sha(response), audit=dict(counts), reviewed=rows),
    )
    print(dict(counts))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ("folder", "response", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    ingest(a.folder, a.response, a.dest)
