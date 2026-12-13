"""Daha önce dondurulan ana çıktıyı kullanır. Yalnız eksik dizide yerel ikinci geçiş."""

import argparse
import os
import time
from pathlib import Path
from collections import Counter
import cv2
from dondur import A, BASE, R, read, check, sha
from ortak01 import stats, write
from komsu_tara import transform, normalized
from komsuluk import Komsuluk
from kalibre_saha import detected
from yerel_ti import suppress, Yolo
from merkez import iou
from tamamla import fill


def run(frozen, work, out):
    cv2.setNumThreads(1)
    work.mkdir(parents=True, exist_ok=True)
    source = frozen / R / "ti-saha-video/ozel/gozlem.jsonl"
    ref = read(frozen / A / "yogun_bulgu.json")
    prior = read(frozen / A / "yogun_kanit.json")
    images = read(frozen / A / "yogun_df.json")
    windows = read(frozen / A / "kirpim.json")
    region = normalized(windows["sol_genis"], windows["genel"])
    check(
        read(BASE / "envanter/ayrim_v1.json")[read(frozen / A / "deney.json")["record"]]
        == "gelistirme",
        "Bölüm",
    )
    y = Yolo(R / "zoo/8220-embedded.onnx")
    targets = read(frozen / A / "anchor.json")["L"]
    stats_by = {key: Counter() for key in ("before", "after")}
    times = []
    results = {}
    tracker = Komsuluk(delay=10.0, max_gap=2.6)
    for k, t, b in detected(source):
        check(ref[k]["t"] == t, "PTS")

        def extra():
            name = k + "_sol_genis"
            p = A / "kesit" / (name + ".jpg")
            check(sha(p) == images[name]["sha256"], "Kesit")
            cache = work / (k + ".json")
            if not cache.exists():
                img = cv2.imread(str(p))
                begin = time.perf_counter()
                det = suppress(y.detect(img))
                elapsed = (time.perf_counter() - begin) * 1000
                write(
                    cache,
                    dict(ms=elapsed, pred=[[*transform(box[:4], region), box[4]] for box in det]),
                )
            v = read(cache)
            times.append(v["ms"])
            return v["pred"]

        trial = fill(b, targets, extra)
        box = ref[k]["views"]["sol_genis"]["standard"]["boxes"]
        results[k] = trial
        for key, c in stats_by.items():
            obs = trial[key]
            selected = [trial["boxes"][i] for i in obs["ids"]]
            status = obs["flag"]
            exact = len(box) == len(selected) == 2 and all(
                iou(a[:4], q) >= 0.5 for a, q in zip(selected, box)
            )
            event = tracker.update("C1", key, "L", t, status)
            c.update(
                frames=1,
                observed=int(status is not None),
                unknown=int(status is None),
                suggested=int(status is True),
                clear=int(status is False),
                teacher_complete=int(len(box) == 2),
                matches_both=int(exact),
                unsupported=int(not box and status is not None),
                notices=int(event is not None),
                prior_flag=int(prior[k]["sides"]["L"]["flag"] is True),
                prior_flag_and_projected=int(
                    prior[k]["sides"]["L"]["flag"] is True and status is True
                ),
            )
    check(len(results) == 813, "Eksik seri")
    write(work / "sinyal.json", results)
    write(
        out,
        dict(
            hz=0.5,
            device="host_cpu",
            time_source="original_pts",
            views=1,
            additional_calls=len(times),
            extra_ms_excluding_decode=stats(times),
            confirmed_events=None,
            **stats_by,
        ),
    )
    print("Ek bölge geçişi", len(times), "medyan ms", stats(times)["median"])
    for key, v in stats_by.items():
        print(key, dict(v))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ("frozen", "work", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.frozen, a.work, a.out)
