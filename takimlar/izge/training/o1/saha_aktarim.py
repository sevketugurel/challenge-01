"""Kartta koşan merkez ağını özel geliştirme kadrajlarında yerelde sına. Eğitim yok."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from komsuluk import Komsuluk, projection
from komsu_tara import normalized, transform, consistent
from merkez_olc import Merkez
from merkez import iou

SHA = "9cf43181cb7c8fb42f175f0b57a297757a24d61566233e270bf781d65e0e0f7a"


def read(p):
    return json.loads(p.read_text())


def run(root, model, result, mode, yolo=False):
    cv2.setNumThreads(1)
    data = root / "ornek01/ozel"
    if yolo:
        from yerel_ti import Yolo, suppress

        engine = Yolo(model)
    else:
        if hashlib.sha256(model.read_bytes()).hexdigest() != SHA:
            raise ValueError("O1 üzerinde sınanmış merkez modeli bekleniyor")
        engine = Merkez(model)
    result.mkdir(parents=True)
    private = result / "ozel"
    private.mkdir()
    indices = read(root / "envanter/ayrim_v1.json")
    anchor = read(data / "anchor.json")
    windows = read(data / "kirpim.json")
    regions = {v: normalized(x, windows["genel"]) for v, x in windows.items() if v != "genel"}
    stats = defaultdict(Counter)
    order = []
    details = {}
    times = []
    clock = Komsuluk(delay=10, max_gap=2.6)
    for part in ["arsiv", "benzer"] if mode == "archive" else ["yogun"]:
        previous = read(data / (part + "_bulgu.json"))
        teacher = read(data / (part + "_kanit.json"))
        for key, row in previous.items():
            if mode == "archive" and indices[key] != "tarama":
                raise ValueError("Ayrılmış bölüme erişim engellendi")
            t = row["t"]
            if mode == "video":
                if t is None or len(order) and t <= order[-1]:
                    raise ValueError("PTS sırası")
                order.append(t)
            details[key] = {"t": t}
            for side, view in (("L", "sol"), ("R", "sag")):
                level = "standard" if side == "L" else "weak"
                counts = stats[part + "_" + side]
                views = {}
                for name in [view + "_genis", view]:
                    f = data / "kesit" / (key + "_" + name + ".jpg")
                    if not f.is_file():
                        counts["missing"] += 1
                        continue
                    img = cv2.imread(str(f), cv2.IMREAD_COLOR if yolo else cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        raise ValueError("Geçersiz kadraj")
                    start = perf_counter()
                    if yolo:
                        proposals = suppress(engine.detect(img))
                    else:
                        proposals, _ = engine.detect(img)
                    times.append((perf_counter() - start) * 1000)
                    boxes = [transform(b[:4], regions[name]) for b in proposals]
                    item = projection(boxes, anchor[side])
                    item["boxes"] = [boxes[i] for i in item.pop("ids")]
                    views[name] = item
                    counts["views"] += 1
                    counts["detections"] += len(boxes)
                    counts["empty"] += int(not boxes)
                    counts["complete"] += int(item["flag"] is not None)
                    counts["middle_unresolved"] += int(item["state"] == "middle_unresolved")
                    if name in row["views"]:
                        labels = row["views"][name][level]["boxes"]
                        linked = set()
                        scores = sorted(
                            (
                                (iou(a, b), i, j)
                                for i, a in enumerate(labels)
                                for j, b in enumerate(boxes)
                            ),
                            reverse=True,
                        )
                        matched = set()
                        for overlap, i, j in scores:
                            if overlap >= 0.50 and i not in linked and j not in matched:
                                linked.add(i)
                                matched.add(j)
                        counts["teacher_boxes"] += len(labels)
                        counts["teacher_matched"] += len(linked)
                        counts["teacher_all"] += int(len(labels) == len(linked) > 0)
                counts["frames"] += 1
                flag = None
                if len(views) == 2 and consistent(*views.values()):
                    counts["consistent"] += 1
                    a, b = views.values()
                    if a["flag"] == b["flag"]:
                        flag = a["flag"]
                counts["unknown" if flag is None else "projected" if flag else "clear"] += 1
                support = teacher[key]["sides"].get(side, {}).get("flag")
                if support:
                    counts["pose_proposals"] += 1
                    counts["also_projected"] += int(flag is True)
                ev = clock.update("view", part, side, t, flag) if mode == "video" else None
                if ev:
                    counts["notices"] += 1
                details[key][side] = dict(views=views, flag=flag, candidate=ev)
    if mode == "video" and len(order) != 813:
        raise ValueError("Geliştirme dizisi eksik")
    summary = dict(
        model=engine.digest if yolo else SHA,
        source="local_development_only",
        device="host_cpu",
        role="host_yolox_s_nms65" if yolo else "merkez_only",
        reference="unverified_teacher_agreement",
        threshold=0.40 if yolo else 0.35,
        mode=mode,
        crop_calls=len(times),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        n_frames=len(details),
        stats=stats,
        verified_events=0,
    )
    (private / "aday.json").write_text(json.dumps(details, allow_nan=False))
    (result / "ozet.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(
        mode,
        len(details),
        [
            (
                k,
                v["teacher_matched"],
                v["teacher_boxes"],
                v["complete"],
                v["consistent"],
                v["unknown"],
                v["notices"],
            )
            for k, v in stats.items()
        ],
    )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    for key in ("root", "model", "result"):
        parser.add_argument(key, type=Path)
    parser.add_argument("mode", choices=["video", "archive"])
    parser.add_argument("--yolo", action="store_true")
    run(**vars(parser.parse_args()))
