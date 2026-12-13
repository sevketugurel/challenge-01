"""Yalnız zamanlaması tarafımızdan oluşturulan 1113×355 doğrulama sekansına ait."""

from pathlib import Path
import argparse
import json
from acik_kare import rows
from kutu_sina import score


def evaluate(local, src):
    report = json.loads(src.read_text())
    wide = sorted(
        [r for r in rows(local, "val") if r["group"] == 5], key=lambda item: item["index"]
    )
    selected = {}
    for t, boxes in report["streams"][0]["audit"]:
        index = int(round(25 * t)) // 75
        if index in selected:
            continue
        selected[index] = boxes
    if sorted(selected) != list(range(len(wide))):
        raise ValueError("Her özgün kareden bir adet bekleniyor")
    predictions = {}
    for idx, item in enumerate(wide):
        boxes = selected[idx]
        if report["active_aspect"] is None:
            # ffmpeg için kısa kenar çift sayıya yuvarlanır. Çerçeveyi özgün koordinata taşı.
            h = (2560 * item["height"] // item["width"]) // 2 * 2
            ratio = h / 1440
            top = (1 - ratio) / 2
            boxes = [
                [left, max(0, (u - top) / ratio), r, min(1, (b - top) / ratio), p]
                for left, u, r, b, p in boxes
                if b > top and u < top + ratio
            ]
        predictions[item["id"]] = boxes
    return score(wide, predictions, 0.35)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("input", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.root, a.input), indent=2))
