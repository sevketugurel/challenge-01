"""Statik 8 piksel adımlı İzge merkez ağı için değişken eğitim çözünürlüğü."""

import math
import cv2
import numpy as np
from merkez import iou


def candidates(raw, threshold=0.35):
    _, rows, cols = raw.shape
    height, width = rows * 8, cols * 8
    p = 1 / (1 + np.exp(-np.clip(raw[0], -25, 25)))
    peaks = cv2.dilate(p, np.ones((3, 3), np.uint8))
    proposals = []
    for i, j in np.argwhere((p >= threshold) & (p >= peaks)):
        dx, dy, w, h = raw[1:, i, j]
        cx = (j + 0.5 + dx) * 8 / width
        cy = (i + 0.5 + dy) * 8 / height
        w = 48 * math.exp(min(2, max(-3, w))) / width
        h = 48 * math.exp(min(2, max(-3, h))) / height
        box = [
            float(max(0, cx - w / 2)),
            float(max(0, cy - h / 2)),
            float(min(1, cx + w / 2)),
            float(min(1, cy + h / 2)),
        ]
        if box[0] < box[2] and box[1] < box[3]:
            proposals.append([*box, float(p[i, j])])
    out = []
    for b in sorted(proposals, key=lambda b: (b[-1], *b[:4]), reverse=True)[:100]:
        if all(iou(b[:4], v[:4]) < 0.5 for v in out):
            out.append(b)
    return out


def image(src, width):
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY) if src.ndim == 3 else src
    return (
        cv2.resize(gray, (width, width // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 127.5
        - 1
    )
