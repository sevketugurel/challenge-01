"""Kamera başına artımlı, sabit geometrili görsel gözlemci. Kaynak kare biriktirmez."""

import math

import cv2
import numpy as np
from akis import ilerle


def kutu(b):
    if (
        len(b) != 4
        or not all(math.isfinite(x) and 0 <= x <= 1 for x in b)
        or b[2] <= b[0]
        or b[3] <= b[1]
    ):
        raise ValueError("Geçersiz normalize bölge")
    coords = tuple(round(q * s) for q, s in zip(b, (320, 180, 320, 180)))
    if min(coords[2] - coords[0], coords[3] - coords[1]) < 6:
        raise ValueError("Bölge çok küçük")
    return coords


def yakin(a, b):
    ax, ay, au, av = a
    bx, by, bu, bv = b
    return math.hypot(
        (ax + au - bx - bu) / (au - ax + bu - bx), (ay + av - by - bv) / (av - ay + bv - by)
    )


def izleme(prev, gray):
    """Seyrek piramit akışı. Kamera ötelemesi için eşleşen köşelerin medyanı."""
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=420, qualityLevel=0.008, minDistance=6, blockSize=5)
    if pts is None or len(pts) < 12:
        return np.empty((0, 2)), np.empty(0), None
    target, ok, err = cv2.calcOpticalFlowPyrLK(
        prev,
        gray,
        pts,
        None,
        winSize=(13, 13),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
    )
    mask = (ok[:, 0] > 0) & (err[:, 0] < 16)
    xy = pts[mask, 0]
    if len(xy) < 12:
        return np.empty((0, 2)), np.empty(0), None
    delta = target[mask, 0] - xy
    shift = np.median(delta, axis=0)
    return xy, np.linalg.norm(delta - shift, axis=1), round(float(np.linalg.norm(shift)), 4)


class Gozlemci:
    def __init__(self, zones, gap=1.25):
        self.boxes = {key: kutu(r["box"]) for key, r in zones.items()}
        if not self.boxes:
            raise ValueError("Bölge yok")
        self.neighbors = {
            k: [j for j, v in self.boxes.items() if j != k and yakin(v, b) <= 1.65]
            for k, b in self.boxes.items()
        }
        self.gap = gap
        self.last = None
        self.prev = None
        self.frozen = None
        self.ref = None

    def interrupt(self, t):
        ilerle(self.last, t)
        self.last = t
        self.prev = self.frozen = self.ref = None

    def update(self, t, frame):
        ilerle(self.last, t)
        if frame is None:
            self.interrupt(t)
            return {k: None for k in self.boxes}, {"state": "missing"}
        if frame.ndim not in (2, 3) or not frame.size:
            raise ValueError("Geçersiz kare")
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        lum = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = cv2.GaussianBlur(lum, (5, 5), 0.9)
        dt = 0 if self.last is None else t - self.last
        self.last = t
        if self.prev is None or dt > self.gap:
            self.prev = gray
            self.ref = gray.astype("float32")
            self.frozen = None
            return {k: None for k in self.boxes}, {"state": "gap" if dt > self.gap else "first"}
        previous = self.prev
        self.prev = gray
        if np.array_equal(gray, previous):
            self.frozen = t - dt if self.frozen is None else self.frozen
        else:
            self.frozen = None
        xy, flow, shift = izleme(previous, gray)
        diff = gray.astype(np.int16) - previous
        light = round(float(np.median(diff[::4, ::4])))
        change = np.abs(diff - light) > 12
        global_motion = float(change.mean())
        stats = dict(shift=shift, global_motion=round(global_motion, 5), light=light, tracks=len(xy))
        invalid = None
        if self.frozen is not None and t - self.frozen >= 2:
            invalid = "freeze"
        elif shift is None or shift > 1.8 or global_motion > 0.62 or abs(light) > 30:
            invalid = "scene"
        if invalid:
            self.ref = gray.astype("float32")
            return {k: None for k in self.boxes}, dict(state=invalid, **stats)
        # Yavaş güncellenen geçmiş referans, yalnız güncel ölçümden SONRA değiştirilir.
        residual = gray - self.ref
        offset = float(np.median(residual[::4, ::4]))
        occupied = np.abs(residual - offset) > 22
        local = {}
        for k, (x, y, u, v) in self.boxes.items():
            patch = gray[y:v, x:u]
            contrast = float(cv2.meanStdDev(patch)[1][0, 0])
            clipped = float(((patch < 5) | (patch > 250)).mean())
            quality = min(1.0, contrast / 22) * (1 - clipped)
            if contrast < 6 or clipped > 0.65:
                continue
            valid = (xy[:, 0] >= x) & (xy[:, 0] < u) & (xy[:, 1] >= y) & (xy[:, 1] < v)
            density = float(change[y:v, x:u].mean())
            tracks = flow[valid]
            movement = float(np.minimum(tracks / 3, 1).mean()) if len(tracks) >= 4 else density
            motion = 0.76 * density + 0.24 * movement
            local[k] = (min(1.0, motion), float(occupied[y:v, x:u].mean()), quality)
        cv2.accumulateWeighted(gray, self.ref, 1 - math.exp(-dt / 75))
        obs = {k: None for k in self.boxes}
        for k, components in local.items():
            near = max((local[j][0] for j in self.neighbors[k] if j in local), default=0.0)
            obs[k] = tuple(round(z, 5) for z in (*components, near))
        return obs, dict(state="ok", **stats)
