"""İki kadrajdaki yerel, sıralı görsel dayanağı denetler. Kimlik ve temas doğrulamaz."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from envanter import read, save
from komsu_tara import consistent
from komsuluk import Komsuluk


def relative(a, b, box):
    scale = np.array(box[2:]) - box[:2]
    return float(np.linalg.norm((np.array(a) - b) / scale))


def proportion(boxes):
    # Üst ve alt kutunun görünür genişlik oranı. Yalnız sıralama içindir.
    far, near = boxes[0], boxes[-1]
    return (far[2] - far[0]) / (near[2] - near[0])


def shape_difference(boxes, reference):
    return abs(math.log(proportion(boxes) / proportion(reference)))


def observe(views, poses, side):
    pair = side == "L"
    name = "sol" if pair else "sag"
    mode = "standard" if pair else "weak"
    wa, wb = name + "_genis", name
    a, b = views[wa][mode], views[wb][mode]
    base = dict(
        flag=None,
        origin="auto_unverified",
        side=side,
        coverage=[a["score"], b["score"]],
        matched=False,
        projected=False,
        head=False,
        foot=None,
    )
    if not consistent(a, b):
        return dict(
            base, state="ambiguous" if a["flag"] is not None and b["flag"] is not None else "unseen"
        )
    base["matched"] = True
    if not a["flag"] and not b["flag"]:
        return dict(base, flag=False, state="no_overlap")
    if not (a["flag"] and b["flag"]):
        return dict(base, state="unstable_overlap")
    base["projected"] = True
    if pair and poses.get("early_stop") == "foot":
        return dict(base, state="unresolved_foot", head=None, foot=False, foot_index=[])
    pa, pb = poses[wa], poses[wb]
    if pa["state"] != a["state"] or pb["state"] != b["state"]:
        raise ValueError("Poz ve kutu eşleşmesi değişti")
    label = "bottom" if pair else "mid"
    ra, rb = pa[label], pb[label]
    nose = (
        ra["good"][2]
        and rb["good"][2]
        and relative(ra["position"][2], rb["position"][2], a["boxes"][1]) <= 0.1
    )
    base["head"] = bool(nose and (ra["head"] or rb["head"]))
    if pair:
        common = set(pa["feet_near"]) & set(pb["feet_near"])
        hits = [
            j
            for j in sorted(common)
            if relative(pa["top"]["position"][j], pb["top"]["position"][j], a["boxes"][1]) <= 0.1
        ]
        base["foot"] = bool(hits)
        base["foot_index"] = hits
        if not hits:
            return dict(base, state="unresolved_foot")
    if not base["head"]:
        return dict(base, state="unresolved_head")
    return dict(base, state="review", flag=True)


def evaluate(root, source, delay=10.0):
    o, s = root / "ozel", root / "sonuclar"
    meta = read(o / "deney.json")
    data = read(o / (source + "_bulgu.json"))
    poses = read(o / (source + "_poz.json"))
    evidence = {}
    counts = defaultdict(lambda: defaultdict(Counter))
    temporal = source == "yogun"
    notices = []
    stream = Komsuluk(delay=delay)
    for key, v in data.items():
        points = {}
        for side in ["L"] if temporal else ["L", "R"]:
            obs = observe(v["views"], poses[key], side)
            group = v["group"]
            c = counts[group][side]
            c.update(
                dict(
                    n=1,
                    aligned=int(obs["matched"]),
                    overlap=int(obs["projected"]),
                    head_support=int(bool(obs["head"])),
                    foot_support=int(bool(obs["foot"])),
                    unknown=int(obs["flag"] is None),
                )
            )
            c[obs["state"]] += 1
            points[side] = obs
            if temporal:
                e = stream.update(meta["camera"], meta["record"], side, v["t"], obs["flag"])
                if e:
                    notices.append(dict(**e, frame=key, signal="projected_pair", verified=False))
        evidence[key] = dict(t=v["t"], group=v["group"], sides=points)
    save(o / (source + "_kanit.json"), evidence)
    save(s / (source + "_kanit.json"), counts)
    if temporal:
        save(o / (source + "_aday.json"), notices)
        print("Aday sayısı", len(notices))
    for group, totals in counts.items():
        print(group, {k: dict(v) for k, v in totals.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source", choices=["query", "arsiv", "video", "yogun", "benzer"])
    a = p.parse_args()
    evaluate(a.root, a.source)
