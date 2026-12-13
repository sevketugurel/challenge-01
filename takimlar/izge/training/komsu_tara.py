"""Yedek yalnız bağımsız yardımcıları içerir. Özel örnek listeleri dışarıda bırakıldı."""

from kalite import iou
from komsuluk import projection
from tespit import agree, cows


def normalized(frame, full):
    x, y, u, v = frame
    a, b, c, d = full
    return [(x - a) / (c - a), (y - b) / (d - b), (u - a) / (c - a), (v - b) / (d - b)]


def transform(box, region):
    x, y, u, v = box
    a, b, c, d = region
    return [a + x * (c - a), b + y * (d - b), a + u * (c - a), b + v * (d - b)]


def detect(df, rt, region, targets):
    a = cows(df, 0.55)
    output = {}
    for name, level in [("standard", 0.45), ("weak", 0.25)]:
        labels = agree(a, cows(rt, level))
        boxes = [transform(d[1:], region) for d in labels]
        row = projection(boxes, targets)
        chosen = row.pop("ids")
        row["boxes"] = [[round(x, 6) for x in boxes[i]] for i in chosen]
        row["confidence"] = [labels[i][0] for i in chosen]
        row["origin"] = "pseudo_unverified"
        output[name] = row
    return output


def consistent(a, b, threshold=0.45):
    return bool(
        a["flag"] is not None
        and b["flag"] is not None
        and len(a["boxes"]) == len(b["boxes"])
        and all(iou(x, y) >= threshold for x, y in zip(a["boxes"], b["boxes"]))
    )
