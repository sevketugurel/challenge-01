"""Aynı makinede eşzamanlı akışları dönüşümlü besler. Donanım ölçümü değildir."""

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from akis import Ayar
from envanter import read, save
from ornekle import frames
from saha import Kamera, rss_mib


def bench(mapping, regions, config, ids, duration):
    cv2.setNumThreads(1)
    m = read(mapping)
    cfg = Ayar(**read(config))
    inputs = []
    for i, k in enumerate(ids):
        audit = {}
        key = f"C{i + 1:02}"
        inputs.append(
            (Kamera(key, read(regions / (k + ".json")), cfg), frames(m[k]["path"], audit=audit), audit)
        )
    latencies = []
    states = Counter()
    candidates = Counter()
    totals = Counter()
    active = list(inputs)
    start = time.perf_counter()
    try:
        while active:
            for task in list(active):
                camera, gen, audit = task
                tic = time.perf_counter()
                item = next(gen, None)
                if item is None:
                    active.remove(task)
                    continue
                t, im = item
                hits, row = camera.update(t, im)
                latencies.append(1000 * (time.perf_counter() - tic))
                states[row["camera_state"]] += 1
                totals[camera.name] = t
                candidates[camera.name] += len(hits)
                if t >= duration:
                    active.remove(task)
    finally:
        for _, gen, _ in inputs:
            gen.close()
    elapsed = time.perf_counter() - start
    return dict(
        streams=len(inputs),
        elapsed=round(elapsed, 3),
        duration_s=dict(totals),
        decoded=sum(a["decoded"] for _, _, a in inputs),
        samples=len(latencies),
        candidates=dict(candidates),
        states=dict(states),
        peak_rss_mib=rss_mib(),
        aggregate_fps=round(len(latencies) / elapsed, 3),
        realtime_per_stream=round(min(totals.values()) / elapsed, 3),
        latency_ms=np.percentile(latencies, [50, 95, 99]).round(3).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("mapping", "regions", "config", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("records", nargs="+")
    p.add_argument("--duration", type=float, default=150)
    a = p.parse_args()
    result = bench(a.mapping, a.regions, a.config, a.records, a.duration)
    save(a.out, result)
    print(result)
