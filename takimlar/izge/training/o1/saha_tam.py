"""Yerel kamera aktarımı. Sabit kalibrasyon ve kutu uzlaşması, özel etiket üretmez."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import av
import cv2
import numpy as np
from komsuluk import Komsuluk, projection
from merkez_olc import Merkez
from ornekle import frames
from saha_aktarim import read, SHA
from tespit import pairs


def dataset(local, video, audit):
    mapping = read(local / "envanter/paths.json")
    eligible = read(local / "envanter/ayrim_v1.json")
    folder = local / "ornek01/ozel"
    if video:
        key = read(folder / "deney.json")["record"]
        if eligible[key] != "gelistirme":
            raise ValueError("Geliştirme videosu gerekli")
        meta = iter(read(folder / "yogun_bulgu.json").items())
        for t, image in frames(mapping[key]["path"], hz=0.5, width=2560, audit=audit):
            item, row = next(meta)
            if abs(row["t"] - t) > 0.0001:
                raise ValueError("PTS uyuşmuyor")
            yield "yogun", item, t, image
        if next(meta, None) is not None:
            raise ValueError("Gözlem eksik")
    else:
        for part in ["arsiv", "benzer"]:
            for key in read(folder / (part + "_bulgu.json")):
                if eligible[key] != "tarama":
                    raise ValueError("Ayrılmış bölüm")
                with av.open(mapping[key]["path"]) as src:
                    src.streams.video[0].thread_count = 1
                    f = next(src.decode(video=0))
                    if f.is_corrupt or (f.width, f.height) != (2560, 1440):
                        raise ValueError("Kare veya kalibrasyon")
                    yield part, key, None, f.to_ndarray(format="bgr24")


def measure(local, model, output, video=False, ti_model=None):
    if hashlib.sha256(model.read_bytes()).hexdigest() != SHA:
        raise ValueError("Merkez model sürümü")
    cv2.setNumThreads(1)
    network = Merkez(model)
    yolo = None
    if ti_model:
        from yerel_ti import Yolo
        from birlesim import combine

        yolo = Yolo(ti_model)
    output.mkdir(parents=True)
    private = output / "ozel"
    private.mkdir()
    cfg = local / "ornek01/ozel"
    anchor = read(cfg / "anchor.json")
    reference = {}
    counters = defaultdict(lambda: defaultdict(Counter))
    notice = Komsuluk(delay=10, max_gap=2.6)
    audit = {}
    latencies = defaultdict(list)
    frames_processed = 0
    seen = set()
    start = perf_counter()
    with (private / "gozlem.jsonl").open("x") as log:
        for part, key, t, image in dataset(local, video, audit):
            if key in seen:
                raise ValueError("Tekrar")
            seen.add(key)
            if part not in reference:
                reference[part] = read(cfg / (part + "_bulgu.json"))
            row = reference[part][key]
            frames_processed += 1
            begin = perf_counter()
            center, _ = network.detect(image)
            latencies["center"].append((perf_counter() - begin) * 1000)
            result = {"center": center}
            if yolo:
                begin = perf_counter()
                raw = yolo.detect(image)
                latencies["yolo"].append((perf_counter() - begin) * 1000)
                result.update(yolo=raw, hybrid=combine(raw, center))
            for name, proposals in result.items():
                for side, view, mode in [
                    ("L", "sol_genis", "standard"),
                    ("R", "sag_genis", "weak"),
                ]:
                    counts = counters[name][part + "_" + side]
                    counts["frames"] += 1
                    counts["boxes"] += len(proposals)
                    counts["empty"] += int(not proposals)
                    ob = projection([b[:4] for b in proposals], anchor[side])
                    flag = ob["flag"]
                    counts["unknown" if flag is None else "projected" if flag else "clear"] += 1
                    counts["middle_unresolved"] += int(ob["state"] == "middle_unresolved")
                    if view in row["views"]:
                        pseudo = row["views"][view][mode]["boxes"]
                        matches = pairs(
                            [[b[4], *b[:4]] for b in proposals], [[0, *b] for b in pseudo]
                        )
                        counts["teacher_boxes"] += len(pseudo)
                        counts["teacher_matched"] += len(matches)
                        counts["teacher_complete_sets"] += int(len(pseudo) == len(anchor[side]))
                        counts["teacher_all"] += int(len(matches) == len(anchor[side]))
                    event = notice.update(name, part, side, t, flag) if video else None
                    counts["notices"] += int(event is not None)
                    log.write(
                        json.dumps(
                            dict(
                                id=key,
                                t=t,
                                method=name,
                                side=side,
                                ob=ob,
                                boxes=proposals,
                                event=event,
                            ),
                            allow_nan=False,
                        )
                        + "\n"
                    )
    if frames_processed != (813 if video else 166):
        raise ValueError("Gerçek örnek sayısı farklı")
    meta = dict(
        role="local_full_frame",
        verified_events=0,
        device="host_cpu",
        source="development_only",
        elapsed_s=round(perf_counter() - start, 4),
        model=SHA,
        ti_model=yolo.digest if yolo else None,
        n=frames_processed,
        audit=audit,
        comparison="unverified_teacher_wide_only_iou_50",
        median_ms={k: float(np.median(v)) for k, v in latencies.items()},
        results=counters,
    )
    (output / "ozet.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    for name, records in counters.items():
        print(
            name,
            [
                (
                    k,
                    v["teacher_matched"],
                    v["teacher_boxes"],
                    v["unknown"],
                    v["projected"],
                    v["notices"],
                )
                for k, v in records.items()
            ],
        )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for key in ("local", "model", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--video", action="store_true")
    p.add_argument("--ti-model", type=Path)
    measure(**vars(p.parse_args()))
