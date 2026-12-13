"""AP-10K yansıma tutarlılığı. Piksel yakınlığı temas veya basınç göstermez."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from envanter import read, save
from komsu_tara import normalized
from poz import crop, pose_session, predict

# https://raw.githubusercontent.com/open-mmlab/mmpose/main/configs/_base_/datasets/ap10k.py
FLIP = [1, 0, 2, 3, 4, 8, 9, 10, 5, 6, 7, 14, 15, 16, 11, 12, 13]
PAWS = [7, 10, 13, 16]


def measure(model, image, box, region):
    a, b, c, d = region
    scale = np.asarray([c - a, d - b])
    origin = np.asarray([a, b])
    norm = (np.asarray(box).reshape(2, 2) - origin) / scale
    tile, corner, width = crop(image, norm.reshape(-1))
    pts, cf = predict(model, [tile, cv2.flip(tile, 1)])
    x = pts[0]
    y = pts[1, FLIP].copy()
    y[:, 0] = 255 / 256 - y[:, 0]
    position = ((x + y) * 0.5 * width + corner) / np.asarray(
        [image.shape[1], image.shape[0]]
    ) * scale + origin
    offset = np.linalg.norm(x - y, axis=1)
    score = np.minimum(cf[0], cf[1, FLIP])
    margin = 0.04 * min(box[2] - box[0], box[3] - box[1])
    inside = (
        (position >= np.asarray(box[:2]) - margin) & (position <= np.asarray(box[2:]) + margin)
    ).all(axis=1)
    good = inside & (offset <= 0.06) & (score >= 0.35)
    feet = [j for j in PAWS if good[j] and good[j - 1] and position[j, 1] > position[j - 1, 1]]
    return dict(
        position=position.round(6).tolist(),
        good=good.tolist(),
        feet=feet,
        score=score.astype(float).round(3).tolist(),
        offset=offset.round(3).tolist(),
        head=bool(good[2] and (good[0] or good[1])),
        neck=bool(good[3]),
    )


def near_feet(obs, target):
    x, y, u, v = target
    return [
        j
        for j in obs["feet"]
        if x <= obs["position"][j][0] <= u and y <= obs["position"][j][1] <= (y + v) / 2
    ]


def relation(model, image, region, row):
    boxes = row["boxes"]
    if row["state"] not in ("pair", "triple"):
        return dict(state=row["state"], flag=row["flag"])
    if len(boxes) == 2:
        upper, target = boxes
        obs = measure(model, image, upper, region)
        lower = measure(model, image, target, region)
        near = near_feet(obs, target)
        return dict(state="pair", flag=row["flag"], top=obs, bottom=lower, feet_near=near)
    return dict(state="triple", flag=row["flag"], mid=measure(model, image, boxes[1], region))


def run(root, pose, source):
    o = root / "ozel"
    model = pose_session(pose)
    entries = read(o / (source + "_bulgu.json"))
    dest = o / (source + "_poz.json")
    previous = {}
    if source.startswith("yogun"):
        previous.update(read(o / "video_poz.json", {}))
        previous.update(read(o / "yogun_on_poz.json", {}))
    previous.update(read(dest, {}))
    data = {}
    report = defaultdict(lambda: defaultdict(Counter))
    windows = read(o / "kirpim.json")
    for key, r in entries.items():
        out = {}
        for view, both in r["views"].items():
            if view.startswith("genel"):
                continue
            mode = "standard" if view.startswith("sol") else "weak"
            obs = both[mode]
            path = (
                o / (view + ".png")
                if source == "query"
                else o / "kesit" / (key + "_" + view + ".jpg")
            )
            stamp = hashlib.sha256(
                path.read_bytes()
                + json.dumps([obs, windows[view], windows["genel"]], sort_keys=True).encode()
            ).hexdigest()
            detail = previous.get(key, {}).get(view, {})
            if detail.get("stamp") != stamp:
                im = cv2.imread(str(path))
                if im is None:
                    raise ValueError("Görsel eksik")
                detail = relation(model, im, normalized(windows[view], windows["genel"]), obs)
                detail["stamp"] = stamp
            c = report[r["group"]][view]
            c["sample"] += 1
            c["selected"] += int(obs["flag"] is True)
            if detail["state"] == "pair":
                c["pair"] += 1
                c["foot_seen"] += int(bool(detail["top"]["feet"]))
                c["foot_overlaps"] += int(bool(detail["feet_near"]))
                c["lower_head_seen"] += int(detail["bottom"]["head"])
                c["selected_foot_seen"] += int(obs["flag"] and bool(detail["top"]["feet"]))
                c["selected_foot_overlaps"] += int(obs["flag"] and bool(detail["feet_near"]))
            elif detail["state"] == "triple":
                c["triple"] += 1
                c["middle_head"] += int(detail["mid"]["head"])
                c["selected_middle_head"] += int(obs["flag"] and detail["mid"]["head"])
            out[view] = detail
        data[key] = out
    save(dest, data)
    save(root / "sonuclar" / (source + "_poz.json"), report)
    for group, views in report.items():
        print(group, {name: dict(c) for name, c in views.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("pose", type=Path)
    p.add_argument("source", choices=["query", "arsiv", "video", "yogun", "benzer"])
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a.root, a.pose, a.source)
