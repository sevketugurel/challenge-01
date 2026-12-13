"""Üç geliştirme kanalında etiket dışı ölçek deneyi. Öğretmen uzlaşısı yalnız tanı içindir."""

import argparse
import os
from pathlib import Path
from time import perf_counter
import av
import numpy as np
from sabitle02 import P, BASE, D, M, R, read, sha, check
from yanit02 import preflight
from ortak01 import write, table
from alan_motor import dims, signal, merge, roi, crop_geom
from motor01 import Pipeline
from politika import project
from merkez import iou
from alan_olc import match


def rect(plan, size):
    w, h = size
    if plan == "ikili":
        return [(0, 0, round(w * 0.6), h), (round(w * 0.4), 0, w, h)]
    if plan == "dort":
        return [
            (round(w * x), round(h * y), round(w * (x + 0.6)), round(h * (y + 0.6)))
            for x in [0, 0.4]
            for y in [0, 0.4]
        ]
    raise ValueError("Pencere")


def stable(b, crop, w, h):
    a, y, u, v = crop
    return not (
        (a > 0 and b[0] < 0.02)
        or (y > 0 and b[1] < 0.02)
        or (u < w and b[2] > 0.98)
        or (v < h and b[3] > 0.98)
    )


def select(d):
    spec = read(d / "plan.json")
    pool = read(P / "havuz.json")
    group = read(d / "ilk.json")["camera_split"]
    blocked = (
        {r["key"] for r in spec["rows"].values()}
        | set(spec["audit"])
        | {k for c in spec["cal"].values() for k in c["keys"]}
    )
    keys = sorted(
        k
        for k, v in pool.items()
        if k not in blocked
        and v["arm"] == "boxes"
        and v["channel"] in group["future_development"]
    )
    check(
        len(keys) == 12
        and not set(group["future_protected"]) & {pool[k]["channel"] for k in keys},
        "Geliştirme sızıntısı",
    )
    return keys


def run(d, out):
    preflight(d)
    keys = select(d)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "deney.json",
        dict(
            n=12,
            methods=["A0", "A5", "ortak", "ikili", "dort"],
            selection="unused development only",
            sha=sha(Path(__file__)),
            iou=0.5,
            seam=0.02,
        ),
    )
    files = read(BASE / "envanter/files.json")
    paths = read(BASE / "envanter/paths.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    val = read(d / "plan.json")
    pool = read(P / "havuz.json")
    engine = Pipeline(M / "merkez.onnx", M / "durus.onnx", R / "zoo/8220-embedded.onnx")
    data = []
    checks = {}
    for i, key in enumerate(keys):
        chan = pool[key]["channel"]
        check(split[key] == "tarama", "Ayrım")
        path = Path(paths[key]["path"])
        check(sha(path) == files[key]["sha256"], "Özet")
        with av.open(str(path)) as f:
            f.streams.video[0].thread_count = 1
            im = next(f.decode(video=0)).to_ndarray(format="bgr24")
        h, w = im.shape[:2]
        targets = val["cal"][chan]["slots"]
        if i == 0:
            engine.run(im, "base")
        uid = f"D{i + 1:02}"
        checks[uid] = {}
        for method in ("A0", "A5", "ortak", "ikili", "dort"):
            t0 = perf_counter()
            b, _, _ = engine.run(im, "base")
            missing = [t for t in targets if signal(b, t)["flag"] is None]
            if method == "A5":
                regions = [(roi(w, h, t), t) for t in missing]
            elif method == "ortak" and missing:
                flat = sum(missing, [])
                regions = [(roi(w, h, flat), flat)]
            elif method in ("ikili", "dort"):
                regions = [(xy, []) for xy in rect(method, (w, h))]
            else:
                regions = []
            geo = []
            calls = 1
            for box, t in regions:
                if method == "A5" and signal(b, t)["flag"] is not None:
                    continue
                a, y, u, v = box
                local, _, _ = engine.run(im[y:v, a:u], "base")
                calls += 1
                geo.append(
                    dict(
                        bounds=box,
                        input=dims(u - a, v - y),
                        postures=[crop_geom(u - a, v - y, q) for q in local],
                    )
                )
                if not t:
                    local = [z for z in local if stable(z, box, w, h)]
                add = project(local, (a / w, y / h, (u - a) / w, (v - y) / h))
                if t:
                    b = merge(b, add, t)
                else:
                    for z in sorted(add, key=lambda q: -q[4]):
                        if all(iou(z, j) < 0.5 for j in b):
                            b.append(z)
            duration = (perf_counter() - t0) * 1000
            checks[uid][method] = dict(
                boxes=b,
                geo=geo,
                calls=calls,
                ms=duration,
                posture_boxes=[crop_geom(w, h, row) for row in b],
            )
        ref = [b[1:] for b in read(P / "motor" / (key + ".json"))["proxy"]]
        for method, r in checks[uid].items():
            boxes = r["boxes"]
            matched = match(boxes, ref)
            small = [
                j
                for j, b in enumerate(ref)
                if min((b[2] - b[0]) * 640, (b[3] - b[1]) * 360) < 32
            ]
            covered = aligned = 0
            for t in targets:
                g, z = signal(ref, t), signal(boxes, t)
                covered += int(z["flag"] is not None)
                aligned += int(
                    g["flag"] is not None
                    and z["flag"] is not None
                    and [matched.get(j) for j in g["ids"]] == z["ids"]
                )
            data.append(
                dict(
                    uid=uid,
                    channel=chan,
                    method=method,
                    reference=len(ref),
                    hit=len(matched),
                    unmatched=len(boxes) - len(matched),
                    small=len(small),
                    small_hit=len(set(small) & set(matched)),
                    zones=len(targets),
                    observable=covered,
                    same=aligned,
                    calls=r["calls"],
                    ms=round(r["ms"], 3),
                )
            )
        checks[uid]["ref"] = ref
    write(out / "yeni.json", checks)
    table(out / "yeni.csv", data)
    for method in dict.fromkeys(q["method"] for q in data):
        rows = [q for q in data if q["method"] == method]
        print(
            method,
            *(
                sum(q[k] for q in rows)
                for k in [
                    "reference",
                    "hit",
                    "unmatched",
                    "small",
                    "small_hit",
                    "zones",
                    "observable",
                    "same",
                    "calls",
                ]
            ),
            round(np.median([r["ms"] for r in rows]), 1),
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=D)
    a = parser.parse_args()
    run(a.root, a.output)
