"""İlk dakika içindeki uzlaşan kutulardan sabit gözlem bölgeleri üretir."""

import argparse
from pathlib import Path

import numpy as np
from envanter import read, save
from kalite import area, iou, overlap
from tespit import agree, cows


def regions(name, times, df, rt):
    # Aynı zamanın birden çok çıktısı tek destek sayılır.
    indices = [i for i, t in enumerate(times) if t <= 50.25 and i % 20 == 0]
    if len(indices) < 5:
        # Kısa kayıt yalnız görsel hat sınamasına girer. 45 sn ısınma bitmeden aday üretemez.
        if times[-1] >= 45:
            raise ValueError("Kalibrasyon için en az 5 ayrı zaman gerekli")
        key = name + "/000000"
        boxes = agree(cows(df[key], 0.55), cows(rt[key], 0.45))
        short = {}
        for j, b in enumerate(boxes):
            if area(b[1:]) < 0.012 or any(
                overlap(b[1:], v["box"]) / min(area(b[1:]), area(v["box"])) > 0.33
                for v in short.values()
            ):
                continue
            short[f"B{j + 1:02}"] = dict(box=b[1:], outer=b[1:], support=1)
        if not short:
            raise ValueError("Kısa kayıtta ortak kutu yok")
        return dict(
            origin="auto_unverified_short", record=name, calibration_end=0, count=1, zones=short
        )
    candidates = []
    for i in indices:
        key = name + f"/{i:06}"
        if key not in df or key not in rt:
            raise ValueError("Eksik kalibrasyon gözlemi: " + key)
        seen = set()
        for _score, *b in agree(cows(df[key], 0.55), cows(rt[key], 0.45)):
            if min(b[2] - b[0], b[3] - b[1]) < 0.075 or area(b) < 0.012:
                continue
            if b[0] <= 0.005 or b[1] <= 0.03 or b[2] >= 0.995 or b[3] >= 0.987:
                continue
            best, j = max(
                (
                    (iou(b, np.median(group, axis=0)), j)
                    for j, group in enumerate(candidates)
                    if j not in seen
                ),
                default=(0, -1),
            )
            if best < 0.45:
                j = len(candidates)
                candidates.append([])
            candidates[j].append(b)
            seen.add(j)
    chosen = []
    for group in sorted(candidates, key=lambda g: -(len(g) + area(np.median(g, axis=0)))):
        if len(group) < max(3, len(indices) * 0.60):
            continue
        b = np.median(group, axis=0)
        # Kutunun merkeze yakın kısmı komşu hayvan karışmasını azaltır.
        x, y, u, v = b
        dx, dy = 0.1 * (u - x), 0.1 * (v - y)
        inner = [x + dx, y + dy, u - dx, v - dy]
        if any(overlap(inner, p["box"]) / min(area(inner), area(p["box"])) > 0.33 for p in chosen):
            continue
        chosen.append(
            dict(
                box=[round(float(z), 5) for z in inner],
                support=len(group),
                outer=[round(float(z), 5) for z in b],
            )
        )
    if not chosen:
        raise ValueError("Güvenilir bölge yok, elle tanımlı bölge gerekli")
    chosen.sort(key=lambda r: (r["box"][0], r["box"][1]))
    return dict(
        origin="auto_unverified",
        record=name,
        calibration_end=times[indices[-1]],
        count=len(indices),
        zones={f"B{i:02}": p for i, p in enumerate(chosen, 1)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frames", type=Path)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("ids", nargs="+")
    a = p.parse_args()
    df, rt = [read(a.results / (x + ".json")) for x in ("df", "rt")]
    for name in a.ids:
        times = read(a.frames / name / "index.json")["times"]
        cfg = regions(name, times, df, rt)
        save(a.out / (name + ".json"), cfg)
        print(name, "bölge", len(cfg["zones"]), "destek", [x["support"] for x in cfg["zones"].values()])
