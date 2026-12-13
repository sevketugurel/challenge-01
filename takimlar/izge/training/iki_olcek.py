"""Seçimi zor iki örneğin iki alandaki kararlılığı. İnsan etiketi üretmez."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
from durus import Durus
from envanter import read, save
from incele import put
from kalite import iou
from kapsama import evidence
from odak import DETAIL, geometry, source_frames
from poz import pose_session
from tespit import agree, cows

SIZES = ((960, 640), (1440, 960))


def prepare(root):
    data = root / "veri"
    folder = data / "olcek"
    folder.mkdir(exist_ok=True)
    files, meta = {}, {}
    paths = read(root / "envanter/paths.json")
    for e in read(root / "inceleme/review.json")["events"]:
        ident = e["id"]
        if ident not in DETAIL or e["split"] != "dev":
            continue
        record = e["record"]
        times = read(data / "kare" / record / "index.json")["times"]
        targets = [e["start"] + 2 * i for i in range(int(e["duration"] / 2))]
        stamps = [min(times, key=lambda t: abs(t - v)) for v in targets]
        if any(abs(t - s) > 0.1 for t, s in zip(targets, stamps)):
            raise ValueError("Kesinti veya büyük zaman farkı")
        rows = []
        for i, (_t, actual, frame) in enumerate(source_frames(paths[record]["path"], stamps)):
            raw = frame.to_ndarray(format="bgr24")
            views = []
            for w, h in SIZES:
                x, y, inner = geometry(e["box"], w, h)
                key = f"olcek/{ident}_{i:03}_{w}"
                target = data / (key + ".png")
                put(target, raw[y : y + h, x : x + w])
                files[key] = str(target)
                views.append(dict(key=key, area=inner, x=x, y=y, w=w, h=h))
            rows.append(dict(t=actual, views=views))
        meta[ident] = sorted(rows, key=lambda r: r["t"])
    if set(meta) != DETAIL:
        raise ValueError("İnceleme kimlikleri değişti")
    save(data / "olcek.json", files)
    save(data / "olcek_meta.json", meta)
    print("İki boyutta kırpım", len(files))


def project(v, box):
    x, y, u, b = box
    return [v["x"] + v["w"] * x, v["y"] + v["h"] * y, v["x"] + v["w"] * u, v["y"] + v["h"] * b]


def analyze(root):
    data, results = root / "veri", root / "sonuclar"
    df, rt = (read(results / f"olcek_{m}.json") for m in ("df", "rt"))
    model = Durus(results / "model/durus.onnx")
    pose = pose_session(root / "model/pose.onnx")
    rows, report = {}, {}
    for ident, items in read(data / "olcek_meta.json").items():
        counts = Counter(stamps=len(items), aligned=0, standing=0, lying=0, disagree=0)
        rows[ident] = []
        for row in items:
            values = []
            for v in row["views"]:
                k = v["key"]
                boxes = [d[1:] for d in agree(cows(df[k], 0.55), cows(rt[k], 0.45))]
                item = evidence(boxes, v["area"], data / (k + ".png"), pose, model)
                if item["n"] == 1:
                    item["source_box"] = project(v, item["box"])
                    counts[str(v["w"]) + "_unique"] += 1
                    if item["same"]:
                        counts[str(v["w"]) + ("_lying" if item["posture"] else "_standing")] += 1
                values.append(item)
            a, b = values
            match = a["n"] == b["n"] == 1 and iou(a["source_box"], b["source_box"]) >= 0.5
            if match:
                counts["aligned"] += 1
                if a["same"] and b["same"] and a["posture"] == b["posture"]:
                    counts["lying" if a["posture"] else "standing"] += 1
                else:
                    counts["disagree"] += 1
            rows[ident].append(dict(t=row["t"], views=values, aligned=match))
        report[ident] = dict(counts)
        print(ident, report[ident])
    save(results / "olcek_ayrinti.json", dict(origin="machine_unverified", evidence=rows))
    save(results / "olcek_ozet.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("step", choices=["prepare", "analyze"])
    a = p.parse_args()
    cv2.setNumThreads(1)
    (prepare if a.step == "prepare" else analyze)(a.root)
