"""Yoğun taramada yalnız karar için gereken pozları çalıştır. Önbellek ile eşitliği denetle."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
from envanter import read, save
from komsu_kanit import observe, relative
from komsu_poz import measure, near_feet
from komsu_tara import consistent, normalized
from poz import pose_session


def staged(model, views, windows, folder, key, cached, stats):
    names = ["sol_genis", "sol"]
    a, b = [views[v]["standard"] for v in names]
    if not (consistent(a, b) and a["flag"] and b["flag"]):
        return {}
    results = {}
    calls = {}
    for view in names:
        box = views[view]["standard"]
        path = folder / "kesit" / (key + "_" + view + ".jpg")
        stamp = hashlib.sha256(
            path.read_bytes()
            + json.dumps([box, windows[view], windows["genel"]], sort_keys=True).encode()
        ).hexdigest()
        ref = cached.get(key, {}).get(view, {})
        if ref.get("stamp") == stamp:
            top = ref["top"]
            calls[view] = ref["bottom"]
            stats["cached"] += 1
        else:
            im = cv2.imread(str(path))
            if im is None:
                raise ValueError("Kesit eksik")
            region = normalized(windows[view], windows["genel"])
            top = measure(model, im, box["boxes"][0], region)
            stats["inferred"] += 1
            calls[view] = (im, region, box["boxes"][1])
        near = near_feet(top, box["boxes"][1])
        results[view] = dict(top=top, feet_near=near, state="pair", flag=True, stamp=stamp)
        if not near:
            results["early_stop"] = "foot"
            return results
    u, v = [results[n] for n in names]
    if not any(
        relative(u["top"]["position"][j], v["top"]["position"][j], a["boxes"][1]) <= 0.1
        for j in set(u["feet_near"]) & set(v["feet_near"])
    ):
        results["early_stop"] = "foot"
        return results
    for name, source in calls.items():
        if isinstance(source, dict):
            results[name]["bottom"] = source
            stats["cached"] += 1
        else:
            img, region, target = source
            results[name]["bottom"] = measure(model, img, target, region)
            stats["inferred"] += 1
    return results


def run(root, pose):
    o = root / "ozel"
    model = pose_session(pose)
    rows = read(o / "yogun_bulgu.json")
    windows = read(o / "kirpim.json")
    cache = read(o / "video_poz.json", {})
    cache.update(read(o / "yogun_on_poz.json", {}))
    target = o / "yogun_poz.json"
    data = {}
    stats = Counter()
    start = time.perf_counter()
    for i, (key, v) in enumerate(rows.items()):
        views = v["views"]
        stats["full_pair_calls"] += 2 * sum(
            d["standard"]["state"] == "pair" for d in views.values()
        )
        row = staged(model, views, windows, o, key, cache, stats)
        if key in cache:
            first = observe(views, cache[key], "L")
            actual = observe(views, row, "L")
            if not all(
                first[z] == actual[z] for z in ("state", "flag", "foot", "score") if z in first
            ):
                raise ValueError("Önceki gözlemle farklı karar")
            stats["verified"] += 1
        data[key] = row
        if i % 100 == 0:
            print(i, dict(stats), flush=True)
    save(target, data)
    save(
        root / "sonuclar/kademeli.json",
        dict(
            **stats,
            total_calls=stats["cached"] + stats["inferred"],
            total_frames=len(data),
            mixed_elapsed_s=round(time.perf_counter() - start, 3),
        ),
    )
    print("Tamamlanan", len(data), dict(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("pose", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a.root, a.pose)
