"""Sabit kamera eksik konumlarını yalnız bölge geçişiyle tamamlamayı deneyen araştırma kolu."""

import math
from komsuluk import projection, distance
from merkez import iou


def recover(primary, extra, targets):
    add = []
    for b in sorted(extra, key=lambda z: -z[4]):
        if (
            not all(math.isfinite(v) for v in b)
            or len(b) != 5
            or not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1 and 0 <= b[4] <= 1)
        ):
            raise ValueError("Bölge kutusu")
        if all(iou(b[:4], a[:4]) < 0.45 for a in primary + add) and any(
            distance(b[:4], q) <= 1 for q in targets
        ):
            add.append(b)
    return primary + add


def fill(primary, targets, detect_roi, minimum=0.40):
    before = projection([b[:4] for b in primary], targets)
    if before["flag"] is not None:
        return dict(before=before, after=before, extra=False, boxes=primary)
    boxes = recover(primary, [b for b in detect_roi() if b[4] >= minimum], targets)
    after = projection([b[:4] for b in boxes], targets)
    return dict(before=before, after=after, extra=True, boxes=boxes)
