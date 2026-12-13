"""Ortadaki kutu eksikken yerel baş göstergesini ve koridor kontrolünü ölçer."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from envanter import read, save
from komsu_kanit import relative
from komsu_poz import measure
from komsu_tara import normalized
from poz import pose_session


def landmark(session, im, area, anchor):
    x, y, rx, ry = anchor
    pred = []
    for f in [1.0, 1.2]:
        box = [x - f * rx, y - f * ry, x + f * rx, y + f * ry]
        p = measure(session, im, box, area)
        pred.append(dict(head=p["head"], nose=p["position"][2], score=p["score"][:3]))
    a, b = pred
    residual = relative(a["nose"], b["nose"], [x - rx, y - ry, x + rx, y + ry])
    return dict(
        support=bool(a["head"] and b["head"] and residual <= 0.10),
        delta=round(residual, 4),
        scales=pred,
    )


def probe(root, pose):
    o = root / "ozel"
    model = pose_session(pose)
    windows = read(o / "kirpim.json")
    region = normalized(windows["sag_genis"], windows["genel"])
    zones = read(o / "bas_alan.json")
    detail = {}
    summary = defaultdict(Counter)
    for source in ("query", "arsiv", "video"):
        candidates = read(o / (source + "_bulgu.json"))
        for key, entry in candidates.items():
            p = o / "sag_genis.png" if source == "query" else o / "kesit" / (key + "_sag_genis.jpg")
            img = cv2.imread(str(p))
            if img is None:
                raise ValueError("Görüntü eksik")
            result = {
                name: landmark(model, img, region, zones[name]) for name in ("target", "control")
            }
            c = summary[entry["group"]]
            c["n"] += 1
            c["corridor"] += int(result["control"]["support"])
            c["target"] += int(result["target"]["support"])
            obs = entry["views"]["sag_genis"]["weak"]
            if result["target"]["support"] and len(obs["boxes"]) >= 2:
                c["between_proposals"] += 1
                # Başka bir komşunun başını saymamak için yalnız iki dış burun da izlenebiliyorsa dene.
                middle = result["target"]["scales"][0]["nose"]
                outer = [
                    measure(model, img, b, region) for b in [obs["boxes"][0], obs["boxes"][-1]]
                ]
                ok = all(p["head"] for p in outer)
                centers = [outer[0]["position"][2], middle, outer[1]["position"][2]]
                separate = ok and all(b[1] - a[1] > 0.045 for a, b in zip(centers, centers[1:]))
                result.update(distinct=bool(separate), neighbors_visible=ok)
                c["three_ordered_heads"] += int(separate)
                if obs["state"] == "middle_unresolved":
                    c["unresolved_head_cue"] += 1
                    c["unresolved_distinct"] += int(separate)
            detail[key] = result
        print(source, len(detail), flush=True)
    save(o / "bas_ayrinti.json", detail)
    save(root / "sonuclar/bas_ozet.json", summary)
    print({k: dict(v) for k, v in summary.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("pose", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    probe(a.root, a.pose)
