"""Tek geliştirme videosunda yalnız son aralığın yerel optik akışı ve donmuş kutular."""

from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import os

import cv2
import numpy as np
from dondur import BASE, A, read, check, sha
from durus import Durus
from hareket import inside, tracks
from komsuluk import common, area
from ortak01 import write
from yama import patch


def signature(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def pull(a, b, boxes):
    """İki görüntü arasındaki arka plan ve nokta akışı. Kötü arka planı sıfır sayma."""
    shift = float(abs(np.mean(a[:45]) - np.mean(b[:45])))
    trace = tracks(a, b)
    if trace is None:
        return dict(light=shift, quality="yetersiz", local=[None, None])
    xy, dxy, camera, noise = trace
    valid = camera <= 2 and noise <= 2 and shift < 12
    row = dict(
        light=shift,
        camera=float(camera),
        spread=float(noise),
        quality="iyi" if valid else "uyumsuz",
        local=[None, None],
    )
    if not valid or len(boxes) != 2:
        return row
    for i, box in enumerate(boxes):
        mask = inside(xy, box, 0.07) & ~inside(xy, boxes[1 - i], 0)
        if mask.sum() < 6:
            continue
        v = dxy[mask]
        motion = max(0.0, np.percentile(np.linalg.norm(v, axis=1), 80) - noise)
        med = np.median(v, axis=0)
        coherence = np.mean(np.linalg.norm(v - med, axis=1) <= 2)
        row["local"][i] = dict(
            n=int(mask.sum()),
            px=float(motion),
            delta=med.tolist(),
            coherence=float(coherence),
        )
    return row


def summarize(rows, boxes, elapsed):
    result = [None, None]
    if (
        not (1.4 <= elapsed <= 2.6 and 3 <= len(rows) <= 5)
        or not boxes
        or any(r["quality"] != "iyi" for r in rows)
    ):
        return result
    for j, box in enumerate(boxes):
        good = [r["local"][j] for r in rows if r["local"][j] is not None]
        if len(good) < 3:
            continue
        w, h = 640 * (box[2] - box[0]), 360 * (box[3] - box[1])
        delta = np.sum([g["delta"] for g in good], axis=0)
        result[j] = dict(
            rate=float(sum(g["px"] for g in good) / (np.hypot(w, h) * elapsed)),
            dx=float(delta[0] / 640),
            dy=float(delta[1] / 360),
            n=min(g["n"] for g in good),
            coherence=min(g["coherence"] for g in good),
            complete=len(rows) == len(good),
        )
    return result


def axis(gray, box, other):
    """Kutu içindeki görünen kenarların uzun ekseni. Anatomik kimlik veya yön vermez."""
    a, b, c, d = box
    x, y, w, h = round(640 * a), round(360 * b), round(640 * c), round(360 * d)
    img = gray[y:h, x:w]
    if not img.size:
        return None
    edge = cv2.Canny(img, 50, 125)
    j, i = np.where(edge != 0)
    pts = np.column_stack([x + i, y + j])
    norm = pts / [640, 360]
    keep = pts[inside(norm, box, 0.07) & ~inside(norm, other, 0)]
    if len(keep) < 35:
        return None
    ev, U = np.linalg.eigh(np.cov(keep.T))
    if ev[0] <= 0 or ev[1] / ev[0] < 2:
        return None
    return float(np.degrees(np.arctan2(U[1, 1], U[0, 1])) % 180)


def features(gray, boxes, pose):
    if len(boxes) != 2:
        return []
    vals = []
    for j, box in enumerate(boxes):
        other = boxes[1 - j]
        vals.append(
            dict(
                p=float(pose.predict(patch(gray, box))[1]),
                axis=axis(gray, box, other),
                space=1 - common(box, other) / area(box),
            )
        )
    return vals


def run(base, dest):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(17)
    src = base / "sabit" / A
    record = read(src / "deney.json")["record"]
    check(
        read(BASE / "envanter/ayrim_v1.json")[record] == "gelistirme",
        "Geliştirme verisi gerekli",
    )
    folder = BASE / "veri/kare" / record
    times = read(folder / "index.json")["times"]
    model = BASE / "sonuclar/model/durus.onnx"
    check(
        sha(model) == read(base / "sabit/kayit.json")["models"]["durus"],
        "Model uyuşmuyor",
    )
    pose = Durus(model)
    ref = read(src / "yogun_bulgu.json")
    region = read(base / "bolge/sinyal.json")
    targets = read(src / "anchor.json")["L"]
    check(len(ref) == 813 and ref.keys() == region.keys(), "Seri eksik")
    clips = read(base / "hareket/gizli.json")
    check(
        clips["batch"] == signature(clips["entries"])[:16]
        and set(clips["entries"]) == {f"T{i:02}" for i in range(1, 13)},
        "Klip parti kimliği",
    )
    for ident, v in clips["entries"].items():
        check(
            sha(base / "tur02/hareket" / (ident + ".mp4")) == v["sha256"],
            "Klip değişmiş",
        )
    check(not dest.exists(), "Yeni klasör gerekli")
    dest.mkdir(parents=True)
    meta = dict(
        box_sha=sha(base / "bolge/sinyal.json"),
        reference_sha=sha(src / "yogun_bulgu.json"),
        anchor_sha=sha(src / "anchor.json"),
        model_sha=sha(model),
        clip_sha=sha(base / "hareket/gizli.json"),
        capture="gelistirme",
        algorithm_sha=sha(Path(__file__)),
        cv=cv2.__version__,
        numpy=np.__version__,
    )
    total = Counter()
    data = []
    g = hashlib.sha256()
    prev_t = prev_gray = None
    prev = []
    start = 0
    for k, v in region.items():
        frame = int(k[1:])
        t = times[frame]
        check(t == ref[k]["t"] and (prev_t is None or t > prev_t), "PTS uyuşmuyor")
        rows = []
        for idx in range(start, frame + 1):
            buf = (folder / f"{idx:06d}.jpg").read_bytes()
            g.update(hashlib.sha256(buf).digest())
            gray = cv2.imdecode(np.frombuffer(buf, np.uint8), 0)
            check(gray is not None and gray.shape == (360, 640), "Kare okunamadı")
            total.update(frames=1)
            if prev_gray is not None:
                if not 0 < times[idx] - times[idx - 1] <= 0.75:
                    rows.append(dict(quality="kesinti"))
                else:
                    info = pull(prev_gray, gray, prev)
                    total.update(
                        camera_gt_05=int(info.get("camera", 0) > 0.5),
                        light_ge_12=int(info["light"] >= 12),
                    )
                    rows.append(info)
                total[rows[-1]["quality"]] += 1
            prev_gray = gray
        dt = t - prev_t if prev_t is not None else 0
        selected = [v["boxes"][j][:4] for j in v["after"]["ids"]]
        check(len(selected) in (0, 2), "İkili bölge bekleniyor")
        flow = summarize(rows, prev, dt)
        data.append(
            dict(
                t=t,
                index=frame,
                before=v["before"]["flag"],
                after=v["after"]["flag"],
                det=[b[:4] for b in v["boxes"]],
                pair=selected,
                teacher=ref[k]["views"]["sol_genis"]["standard"]["boxes"],
                features=features(prev_gray, selected, pose),
                flow=flow,
                quality=all(r["quality"] == "iyi" for r in rows),
                bg=max((r.get("camera", 0) for r in rows), default=0),
                light=max((r.get("light", 0) for r in rows), default=0),
            )
        )
        prev = selected
        start = frame + 1
        prev_t = t
    meta.update(frame_stream_sha=g.hexdigest(), pts_sha=signature(times), counts=total)
    write(dest / "akis.json", dict(meta=meta, targets=targets, rows=data))
    print(len(data), dict(total))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    run(a.base, a.dest)
