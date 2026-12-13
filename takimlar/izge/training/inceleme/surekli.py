"""Tek akışlı PTS provası. Açık fotoğraf dizisi, fiziksel kamera değildir."""

import argparse
import json
import os
import sys
import time
import resource
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from coz import Hardware, software
from iliskiler import Iliski
from motor01 import arguments, load, digest
from algila import desc


def rss():
    if sys.platform == "darwin":
        import ctypes
        import ctypes.util

        # proc_pidinfo, PROC_PIDTASKINFO. İkinci 64 bitlik alan resident_size.
        lib = ctypes.CDLL(ctypes.util.find_library("proc"))
        task = (ctypes.c_uint64 * 12)()
        if lib.proc_pidinfo(os.getpid(), 4, 0, ctypes.byref(task), ctypes.sizeof(task)) < 16:
            return None
        return round(task[1] / 2**20, 3)
    p = Path("/proc/self/statm")
    if p.exists():
        return round(int(p.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20, 3)
    return None


def atomic(p, data):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(p)


def summarize(folder, meta, completed):
    series = defaultdict(list)
    rows = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    for v in rows:
        for k, x in v.items():
            if x is not None and (k.endswith("_ms") or k in ("rss_mib", "appsink_buffers")):
                series[k].append(x)
    rsslist = series.get("rss_mib", [])

    def change(v):
        size = min(60, len(v) // 3)
        return round(float(np.median(v[-size:]) - np.median(v[:size])), 4) if size else None

    windows = []
    for j in range(0, len(rows), 60 * meta["hz"]):
        group = rows[j : j + 60 * meta["hz"]]
        windows.append(
            dict(
                n=len(group),
                dropped=sum(bool(r["dropped"]) for r in group),
                age_ms=desc([r["age_ms"] for r in group]),
                pacing_e2e_ms=desc([r["e2e_ms"] for r in group if not r["dropped"]]),
                rss_mib=desc([r["rss_mib"] for r in group if r["rss_mib"] is not None]),
            )
        )
    report = dict(
        **meta,
        complete=completed,
        frames_sha=digest(folder / "frames.jsonl"),
        peak_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (2**20 if sys.platform == "darwin" else 1024),
            4,
        ),
        rss_end_minus_start_mib=change(rsslist),
        age_drift_ms=change(series["age_ms"]),
        stages={k: desc(v) for k, v in series.items()},
        per_minute=windows,
    )
    atomic(folder / "summary.json", report)
    return report


def run(a):
    if a.seconds < 2 or a.seconds > 3600:
        raise ValueError("Süre")
    if a.until and time.time() + a.seconds + 15 >= a.until:
        raise TimeoutError("Yetkili süre yetersiz")
    if not a.host_ti and not a.until:
        raise ValueError("Kartta oturum sonu zorunlu")
    fingerprint = digest(a.video)
    if fingerprint != a.video_sha:
        raise ValueError("Video özeti")
    a.dest.mkdir(parents=True, exist_ok=False)
    pipe = load(a)
    this = Iliski("V1", "S1", delay=10)
    count = Counter()
    decode = {}
    stream = (
        software(a.video, decode) if a.host_ti else Hardware(a.video, paced=True, scaled=(640, 360))
    )
    first = prev = last_still = ref = None
    pending = False
    started = time.monotonic()
    startcpu = time.process_time()
    ref_wall = time.time_ns()
    done = False

    def report():
        wall = time.monotonic() - started
        return dict(
            policy=a.policy,
            source="repeated public stills",
            hz=a.hz,
            seconds=a.seconds,
            video_sha=fingerprint,
            model=pipe.profile(),
            target_pts_relative=True,
            wall_s=round(wall, 5),
            effective_fps=count["processed"] / wall,
            cpu_one_core_pct=round((time.process_time() - startcpu) / wall * 100, 3),
            clock_reference_unix_ns=ref_wall,
            counts=dict(count),
            decoder=decode if a.host_ti else stream.detail,
            planned=a.seconds * a.hz,
            last_pts=prev,
            first_pts=first,
            frames_per_image=a.frames,
            recovery_mode="observation gap" if a.gap else None,
        )

    frames = iter(stream)
    try:
        with (a.dest / "frames.jsonl").open("x", buffering=1) as log:
            for pts, src in frames:
                if first is None:
                    first = pts
                    ref = time.monotonic() - pts if a.host_ti else stream.ref / 1000
                t = pts - first
                if t + 1e-6 >= a.seconds:
                    done = True
                    break
                if prev is not None:
                    if pts <= prev:
                        raise ValueError("PTS sırası")
                    if pts - prev > 0.041:
                        count["decoder_gaps"] += 1
                    count["missing_source_frames"] += max(0, round((pts - prev) * 25) - 1)
                prev = pts
                count["decoded"] += 1
                due = ref + pts
                if a.host_ti and due > time.monotonic():
                    time.sleep(max(0, due - time.monotonic()))
                tick = int((t + 1e-6) * a.hz)
                if tick < count["scheduled"]:
                    continue
                if a.until and time.time() >= a.until - 5:
                    raise TimeoutError("Yetki bitiyor")
                count["no_sample"] += tick - count["scheduled"]
                count["scheduled"] = tick + 1
                arrival = time.monotonic()
                age = 1000 * (arrival - due)
                skip = a.gap is not None and a.gap <= t < a.gap + 3
                stale = age > 1000 / a.hz
                buffers = None
                if not a.host_ti and stream.sink.find_property("current-level-buffers"):
                    buffers = int(stream.sink.get_property("current-level-buffers"))
                row = dict(
                    index=tick,
                    pts=round(pts, 6),
                    due_s=round(due - started, 6),
                    arrival_s=round(arrival - started, 6),
                    age_ms=age,
                    dropped=skip or stale,
                    appsink_buffers=buffers,
                    gap_injected=skip,
                    rss_mib=rss(),
                )
                if skip or stale:
                    this.stream.interrupt("V1", "S1", t)
                    count["injected" if skip else "stale_dropped"] += 1
                    pending = True
                else:
                    if a.host_ti:
                        img = src.reformat(width=640, height=360, format="bgr24").to_ndarray()
                    else:
                        img = stream.frame(src)
                    h, w = img.shape[:2]
                    n = min(h, round(w / a.aspect))
                    offset = (h - n) // 2
                    img = img[offset : offset + n]
                    then = time.monotonic()
                    boxes, classes, parts = pipe.run(img, a.policy)
                    model_end = time.monotonic()
                    current = round(t * 25) / a.frames
                    cut = int(current) != last_still
                    events, signals = this.update(t, [b[:4] for b in boxes], cut=cut)
                    last_still = int(current)
                    finish = time.monotonic()
                    row.update(
                        **parts,
                        pre_ms=(then - arrival) * 1000,
                        logic_ms=1000 * (finish - model_end),
                        emission_s=round(finish - started, 6),
                        e2e_ms=1000 * (finish - due),
                        boxes=len(boxes),
                        lying=sum(classes),
                        signals=signals,
                        events=events,
                        recovered=pending,
                    )
                    if pending:
                        count["recoveries"] += 1
                        pending = False
                    count.update(
                        processed=1,
                        boxes=len(boxes),
                        late_after=int(row["e2e_ms"] > 1000 / a.hz),
                        events=len(events),
                    )
                log.write(json.dumps(row, allow_nan=False) + "\n")
                if tick % (a.hz * 30) == 0:
                    atomic(a.dest / "progress.json", report())
            if not done and prev is not None and abs(prev - first + 0.04 - a.seconds) < 0.002:
                done = True
    finally:
        frames.close()
        data = summarize(a.dest, report(), done)
    if not done:
        raise RuntimeError("Akış erken bitti")
    print(
        a.policy,
        count["processed"],
        "P95",
        data["stages"].get("e2e_ms", {}).get("p95"),
        "RSS değişimi",
        data["rss_end_minus_start_mib"],
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("video", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--video-sha", required=True)
    p.add_argument("--hz", type=int, choices=[2, 5], default=2)
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--gap", type=float)
    p.add_argument("--until", type=float)
    p.add_argument("--frames", type=int, choices=[10, 75], default=75)
    p.add_argument("--aspect", type=float, default=1113 / 355)
    run(p.parse_args())
