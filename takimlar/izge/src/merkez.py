"""İzge merkez tabanlı sığır dedektörünün gömülü ön ve son işlemesi."""

import math

import cv2
import numpy as np

WIDTH, HEIGHT, STEP = 384, 192, 8


def overlap(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    return max(0.0, right - left) * max(0.0, bottom - top)


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def iou(a, b):
    inter = overlap(a, b)
    return inter / max(1e-12, area(a) + area(b) - inter)


def resize(im):
    return (
        cv2.resize(im, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype("float32") / 127.5 - 1
    )


def decode(grid, minimum):
    scores = 1 / (1 + np.exp(-np.clip(grid[0], -25, 25)))
    candidates = []
    maxima = cv2.dilate(scores, np.ones((3, 3), np.uint8))
    for i, j in np.argwhere((scores >= minimum) & (scores >= maxima)):
        dx, dy, w, h = grid[1:, i, j]
        cx = (j + 0.5 + dx) * STEP / WIDTH
        cy = (i + 0.5 + dy) * STEP / HEIGHT
        w = 48 * math.exp(min(2, max(-3, w))) / WIDTH
        h = 48 * math.exp(min(2, max(-3, h))) / HEIGHT
        b = [
            float(max(0, cx - w / 2)),
            float(max(0, cy - h / 2)),
            float(min(1, cx + w / 2)),
            float(min(1, cy + h / 2)),
        ]
        if b[0] < b[2] and b[1] < b[3]:
            candidates.append([float(scores[i, j]), *b])
    result = []
    for b in sorted(candidates, reverse=True)[:100]:
        if all(iou(b[1:], v[1:]) < 0.5 for v in result):
            result.append(b)
    return result
