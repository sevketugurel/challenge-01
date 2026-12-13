"""İlk 24 dışındaki aynı kanaldan aktarım kontrolü. Referans, iki öğretmenin kutu uzlaşmasıdır."""

import argparse
import os
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
import av
import cv2
import numpy as np
from dondur import read, BASE, R, A, sha, check
from ortak01 import write, table, stats
from komsu_tara import transform, normalized
from tespit import pairs
from komsuluk import projection
from tamamla import recover
from merkez import iou
from yerel_ti import Yolo, suppress
from algila import prepare, decode
from birlesim import combine
from ham import grid
from uzlasma import configs, vote
from merkez_olc import Merkez


def detector(yolo, im):
    x, w, h = prepare(im, 640)
    return suppress(
        decode(yolo.session.run(["dets", "labels"], {yolo.name: x}), w, h, 19, 0.30, dynamic=True)
    )


def evaluate(frozen, work, out):
    cv2.setNumThreads(1)
    blocked = {v["key"] for v in read(frozen / R / "kor/ozel/esleme.json")["entries"].values()}
    check(len(blocked) == 24, "İlk seçki")
    roots = read(BASE / "envanter/paths.json")
    files = read(BASE / "envanter/files.json")
    splits = read(BASE / "envanter/ayrim_v1.json")
    anchor = read(frozen / A / "anchor.json")
    windows = read(frozen / A / "kirpim.json")
    yolo = Yolo(R / "zoo/8220-embedded.onnx")
    center = Merkez(R / "md/merkez.onnx")
    old = {}
    for line in (frozen / R / "ti-saha-arsiv/ozel/gozlem.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["id"] not in blocked and row["side"] == "L":
            old[row["id"], row["method"]] = row["boxes"]
    counts = defaultdict(Counter)
    times = defaultdict(list)
    work.mkdir(parents=True, exist_ok=True)
    for pool in ("arsiv", "benzer"):
        refs = read(frozen / A / (pool + "_bulgu.json"))
        for key, entry in refs.items():
            if key in blocked:
                continue
            check(splits[key] == "tarama" and files[key]["kind"] == "snapshot", "Geliştirme verisi")
            path = Path(roots[key]["path"])
            check(sha(path) == files[key]["sha256"], "Kaynak özeti")
            file = work / (key + ".json")
            if not file.exists():
                with av.open(str(path)) as stream:
                    stream.streams.video[0].thread_count = 1
                    im = next(stream.decode(video=0)).to_ndarray(format="bgr24")
                check(im.shape[:2] == (1440, 2560), "Görüntü geometrisi")
                t = time.perf_counter()
                y = detector(yolo, im)
                mid = time.perf_counter()
                whole = combine(suppress(old[key, "yolo"]), old[key, "center"])
                views = {
                    name: dict(tr=tr, grid=grid(center, buf), y=[v for v in y if v[-1] >= 0.4])
                    for name, tr, buf in [
                        ("full", (0, 0, 1, 1), im),
                        ("flip", (1, 0, -1, 1), cv2.flip(im, 1)),
                    ]
                }
                strict = vote(views, configs()["strict"], False)
                tight = vote(views, configs()["wide_recall"], False)
                data = {}
                localtimes = {
                    "full_s_ms": 1000 * (mid - t),
                    "double_c_and_policy_ms": 1000 * (time.perf_counter() - mid),
                }
                for side, name in (("L", "sol_genis"), ("R", "sag_genis")):
                    region = normalized(windows[name], windows["genel"])
                    x1, y1, x2, y2 = np.rint(np.array(region) * [2560, 1440, 2560, 1440]).astype(
                        int
                    )
                    tic = time.perf_counter()
                    roi = [
                        [*transform(b[:4], region), b[4]] for b in detector(yolo, im[y1:y2, x1:x2])
                    ]
                    localtimes[side] = 1000 * (time.perf_counter() - tic)
                    data[side] = dict(
                        base=whole,
                        strict=strict,
                        wide_recall=tight,
                        low_anchor=recover(whole, y, anchor[side]),
                        roi_fill=recover(whole, roi, anchor[side]),
                        roi_and_low=recover(whole, y + roi, anchor[side]),
                    )
                write(file, dict(data=data, time_ms=localtimes))
            replay = read(file)
            for name, t in replay["time_ms"].items():
                times[name].append(t)
            for side, view, mode in [("L", "sol_genis", "standard"), ("R", "sag_genis", "weak")]:
                r = entry["views"][view][mode]
                complete = r["flag"] is not None
                truth = r["boxes"]
                for arm, pred in replay["data"][side].items():
                    cues = projection([v[:4] for v in pred], anchor[side])
                    got = cues["flag"] is not None
                    match = pairs([[b[4], *b[:4]] for b in pred], [[0, *b] for b in truth])
                    selected = [pred[i] for i in cues["ids"]]
                    exact = (
                        complete
                        and got
                        and all(iou(b[:4], ref) >= 0.5 for b, ref in zip(selected, truth))
                    )
                    for group in ("all", pool):
                        c = counts[group, side, arm]
                        c.update(
                            frames=1,
                            total_proposals=len(pred),
                            full_geometry=int(got),
                            unknown=int(not got),
                            flagged=int(cues["flag"] is True),
                            teacher_complete=int(complete),
                            teacher_proposals=len(truth),
                            teacher_agree=len(match),
                            all_positions=int(exact),
                            middle_or_lower=int(complete and any(ix == 1 for _, ix, _ in match)),
                            whole_agreement=int(exact and cues["flag"] == r["flag"]),
                            unsupported_geometry=int(got and not complete),
                            mismatch_complete=int(complete and got and not exact),
                        )
    result = [dict(pool=pool, side=side, policy=n, **v) for (pool, side, n), v in counts.items()]
    check(len(times["L"]) == 142, "Deney kapsamı")
    table(out / "aktarim142.csv", result)
    write(
        out / "aktarim.json",
        dict(
            excluded_first=24,
            pool=142,
            comparison="machine_proxy_only",
            real_gt=False,
            reference="D-FINE and RT-DETR, IoU >= .50, complete slots only for positional agreement",
            host_stage_ms={k: stats(v) for k, v in times.items()},
        ),
    )
    for r in result:
        if r["pool"] == "all":
            print(
                *(
                    r[k]
                    for k in (
                        "side",
                        "policy",
                        "full_geometry",
                        "teacher_complete",
                        "all_positions",
                        "middle_or_lower",
                        "unsupported_geometry",
                    )
                )
            )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for n in ("frozen", "work", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    evaluate(a.frozen, a.work, a.out)
