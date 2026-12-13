"""Çevrimdışı hazırlık. Her kaydı PTS ile örnekle, kusurları gizleme."""

import argparse
import os
import time
from pathlib import Path

import av
import cv2
from envanter import read, save


def frames(path, hz=2.0, width=640, audit=None):
    import math

    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("Örnekleme hızı pozitif olmalı")
    stat = audit if audit is not None else {}
    stat.update(
        decoded=0, samples=0, missing_pts=0, invalid_pts=0, corrupt=0, gaps=0, max_gap=0.0, end=0.0
    )
    first = last = None
    due = 0
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        stream.thread_type = "FRAME"
        stream.thread_count = 4
        for frame in c.decode(stream):
            stat["decoded"] += 1
            if frame.is_corrupt:
                stat["corrupt"] += 1
                continue
            if frame.pts is None:
                stat["missing_pts"] += 1
                continue
            if first is None:
                first = frame.pts
            t = float((frame.pts - first) * frame.time_base)
            if last is not None:
                delta = t - last
                if delta <= 0:
                    stat["invalid_pts"] += 1
                    continue
                stat["gaps"] += int(delta > 0.25)
                stat["max_gap"] = max(stat["max_gap"], round(delta, 6))
            last = stat["end"] = t
            if t + 1e-7 < due / hz:
                continue
            due = math.floor(t * hz + 1e-7) + 1
            height = 2 * round(frame.height * width / frame.width / 2)
            bgr = frame.reformat(
                width=width, height=height, format="bgr24", interpolation="BILINEAR"
            ).to_ndarray()
            stat["samples"] += 1
            yield t, bgr


def sample(dest, ident, source, path, hz=2.0, width=640):
    target = dest / ident
    index = target / "index.json"
    signature = [source["sha256"], hz, width, 1]
    existing = read(index, {})
    if (
        existing.get("signature") == signature
        and existing.get("times")
        and all((target / f"{i:06}.jpg").is_file() for i in range(len(existing["times"])))
    ):
        return
    target.mkdir(parents=True, exist_ok=True)
    stats, ts = {}, []
    start = time.perf_counter()
    for i, (t, frame) in enumerate(frames(path, hz, width, stats)):
        ok = cv2.imwrite(str(target / f"{i:06}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise IOError("Kare yazılamadı")
        ts.append(t)
    stats["elapsed"] = round(time.perf_counter() - start, 3)
    save(index, dict(signature=signature, times=ts, stats=stats))
    print(ident, stats, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("inventory", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("ids", nargs="+")
    p.add_argument("--hz", type=float, default=2.0)
    p.add_argument("--width", type=int, default=640)
    a = p.parse_args()
    paths = read(a.inventory / "paths.json")
    meta = read(a.inventory / "files.json")
    for ident in a.ids:
        sample(a.dest, ident, meta[ident], paths[ident]["path"], a.hz, a.width)
