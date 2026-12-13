"""Yedek yalnız bağımsız yardımcıları içerir. Özel örnek listeleri dışarıda bırakıldı."""

from incele import load
from kalite import area, overlap
from poz import measure


def support(zone, boxes):
    return [j for j, b in enumerate(boxes) if overlap(zone, b) / area(zone) >= 0.5]


def evidence(boxes, zone, image, pose, model):
    ids = support(zone, boxes)
    item = dict(
        n=len(ids), cover=round(max((overlap(zone, b) / area(zone) for b in boxes), default=0), 4)
    )
    if len(ids) == 1 and image is not None:
        b = boxes[ids[0]]
        res = measure(load(image), pose, model, b)
        item.update(
            box=b,
            head_neck=res["head"] and res["neck"],
            axis=res["axis_deg"],
            posture=res["posture"],
            same=res["same"],
            score=res["posture_score"],
        )
    return item
