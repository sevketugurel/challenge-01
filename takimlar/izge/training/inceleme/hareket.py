"""İki iz konumunda sabit kamera düzeltilmiş iç hareket ve net kayma. Yalnız geliştirme."""

from pathlib import Path
import argparse
import os
from collections import Counter
import numpy as np
import cv2
from dondur import BASE, A, check, read, sha
from ortak01 import write, stats, table
from merkez import iou
from durus import Durus
from yama import patch


def tracks(a, b):
    points = cv2.goodFeaturesToTrack(a, 550, 0.005, 5, blockSize=5)
    if points is None:
        return None
    args = dict(winSize=(15, 15), maxLevel=2)
    dst, good, err = cv2.calcOpticalFlowPyrLK(a, b, points, None, **args)
    rev, back, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, None, **args)
    ok = (
        (good[:, 0] > 0)
        & (back[:, 0] > 0)
        & (err[:, 0] < 25)
        & (np.linalg.norm(rev[:, 0] - points[:, 0], axis=1) < 1.5)
    )
    src = points[ok, 0]
    vec = dst[ok, 0] - src
    h, w = a.shape
    xy = src / [w, h]
    # Arka duvar, orta koridor ve sağ üst hat. Geçersiz arka plan, sıfır hareket sayılmaz.
    bg = (
        (xy[:, 1] < 0.13)
        | ((xy[:, 0] > 0.54) & (xy[:, 0] < 0.61))
        | ((xy[:, 0] > 0.82) & (xy[:, 1] < 0.4))
    )
    if sum(bg) < 10:
        return None
    camera = np.median(vec[bg], axis=0)
    return (
        xy,
        vec - camera,
        np.linalg.norm(camera),
        np.median(np.linalg.norm(vec[bg] - camera, axis=1)),
    )


def inside(u, b, margin):
    x, y, a, d = b
    dx, dy = (a - x) * margin, (d - y) * margin
    return (u[:, 0] > x + dx) & (u[:, 0] < a - dx) & (u[:, 1] > y + dy) & (u[:, 1] < d - dy)


def measure(trace, b, other):
    if trace is None:
        return None
    xy, flow, global_shift, noise = trace
    if global_shift > 2 or noise > 2:
        return None
    mask = inside(xy, b, 0.07) & ~inside(xy, other, 0)
    if int(mask.sum()) < 6:
        return None
    # Boyuta göre ölçeklenmiş 80. yüzdelik artık hareket, arka plan gürültüsü düştükten sonra.
    vec = flow[mask]
    d = np.linalg.norm(vec, axis=1)
    scale = np.hypot((b[2] - b[0]) * 640, (b[3] - b[1]) * 360)
    return [
        float(max(0, np.percentile(d, 80) - noise) / scale),
        float(global_shift),
        int(mask.sum()),
        float(np.median(d) / scale),
    ]


def observe(frozen, work):
    cv2.setNumThreads(1)
    cfg = read(frozen / A / "deney.json")
    rec = cfg["record"]
    check(read(BASE / "envanter/ayrim_v1.json")[rec] == "gelistirme", "Ayrılmış video")
    folder = BASE / "veri/kare" / rec
    time = read(folder / "index.json")["times"]
    raw = read(frozen / A / "yogun_bulgu.json")
    support = read(frozen / A / "yogun_kanit.json")
    nodes = [
        (int(k[1:]), v["t"], v["views"]["sol_genis"]["standard"], support[k]["sides"]["L"]["flag"])
        for k, v in raw.items()
    ]
    check(len(nodes) == 813 and all(time[j] == t for j, t, _, _ in nodes), "PTS")
    model = BASE / "sonuclar/model/durus.onnx"
    check(sha(model) == read(frozen / "kayit.json")["models"]["durus"], "Model")
    pose = Durus(model)

    def load(idx):
        return cv2.imread(str(folder / f"{idx:06d}.jpg"), 0)

    def sample(img, b):
        return round(float(pose.predict(patch(img, b))[1]), 5)

    valid = [[], []]
    counts = Counter()
    for (start, t, r, sig), (stop, u, q, _) in zip(nodes, nodes[1:]):
        x, y = r["boxes"], q["boxes"]
        if not (
            1.4 <= u - t <= 2.6
            and 3 <= stop - start <= 5
            and max(np.diff(time[start : stop + 1])) <= 0.75
        ):
            counts["gap_intervals"] += 1
            continue
        if not x or not y:
            counts["missing_pair_intervals"] += 1
            continue
        ims = [load(i) for i in range(start, stop + 1)]
        check(all(v is not None and v.shape == (360, 640) for v in ims), "Örnek")
        traces = [tracks(a, b) for a, b in zip(ims, ims[1:])]
        counts["flow_pairs"] += len(traces)
        for z in (0, 1):
            identity = iou(x[z], y[z])
            if identity < 0.45 or identity <= iou(x[z], y[1 - z]):
                counts[f"unstable_{z}"] += 1
                continue
            sub = [measure(v, x[z], x[1 - z]) for v in traces]
            usable = [v for v in sub if v is not None]
            if len(usable) < 3:
                counts[f"insufficient_{z}"] += 1
                continue
            m = np.array(usable)
            valid[z].append(
                dict(
                    start=start,
                    stop=stop,
                    t=t,
                    end=u,
                    box=x[z],
                    last=y[z],
                    iou=identity,
                    high=float(m[:, 0].sum() / (u - t)),
                    background=float(m[:, 1].max()),
                    min_points=int(m[:, 2].min()),
                    median=float(m[:, 3].sum() / (u - t)),
                    p=sample(ims[0], x[z]),
                    over=r["score"],
                    flag=sig,
                )
            )
    work.mkdir(parents=True, exist_ok=False)
    result = dict(
        times=len(time),
        length=time[-1],
        max_gap=max(np.diff(time)),
        points=len(nodes),
        counts=counts,
        tracks=valid,
    )
    write(work / "akis.json", result)
    return result


def vec(b):
    return np.array([(b[2] + b[0]) * 320, (b[3] + b[1]) * 180])


def block(rows, threshold):
    size = np.median(
        [
            np.hypot((v["box"][2] - v["box"][0]) * 640, (v["box"][3] - v["box"][1]) * 360)
            for v in rows
        ]
    )
    centers = [vec(v["box"]) for v in rows] + [vec(rows[-1]["last"])]
    net = np.linalg.norm(centers[0] - centers[-1]) / size
    path = sum(np.linalg.norm(a - b) for a, b in zip(centers, centers[1:])) / size
    flags = [v["high"] >= threshold for v in rows]
    bursts = sum(f and not prev for f, prev in zip(flags, [False] + flags))
    probs = np.array([v["p"] for v in rows])
    return dict(
        first=rows[0]["start"],
        last=rows[-1]["stop"],
        t=rows[0]["t"],
        end=rows[-1]["end"],
        motion=float(np.mean([v["high"] for v in rows])),
        net=float(net),
        trajectory=float(path),
        bursts=bursts,
        points=min(v["min_points"] for v in rows),
        min_iou=min(v["iou"] for v in rows),
        max_global_px=max(v["background"] for v in rows),
        median_overlap=float(np.median([v["over"] for v in rows])),
        proposed=sum(v["flag"] is True for v in rows),
        unknown=sum(v["flag"] is None for v in rows),
        p_lying=float(np.median(probs)),
        origin="motion_proxy_unverified",
    )


def windows(track, threshold, step=10):
    i = 0
    while i + 10 <= len(track):
        current = track[i : i + 10]
        if all(a["stop"] == b["start"] for a, b in zip(current, current[1:])):
            yield block(current, threshold)
            i += step
        else:
            i += 1


def analyze(src, work, report):
    raw = {k: v for k, v in src.items() if k != "tracks"}
    selected = []
    groups = []
    audit = []
    for j, track in enumerate(src["tracks"]):
        upper = float(np.percentile([v["high"] for v in track], 75))
        low = float(np.percentile([v["high"] for v in track], 25))
        independent = list(windows(track, upper))
        check(independent, "Kesintisiz pencere yok")

        def bucket(v):
            if v["bursts"] >= 2:
                return "tekrar_az_kayma" if v["net"] < 0.10 else "tekrar_kayma"
            return "dusuk" if v["motion"] <= low else "diger"

        for v in independent:
            v.update(role=j, signal=bucket(v))
        raw["position_" + str(j)] = dict(
            intervals=len(track),
            window_count=len(independent),
            flow_p75=upper,
            flow_p25=low,
            with_bursts=sum(v["bursts"] >= 2 for v in independent),
            stable=sum(v["net"] < 0.10 for v in independent),
            counts=Counter(v["signal"] for v in independent),
            below_10pct_sensitivity={
                str(t): sum(v["net"] < t and v["bursts"] >= 2 for v in independent)
                for t in [0.05, 0.1, 0.15]
            },
            posture_likely_lying=sum(v["p_lying"] >= 0.5 for v in independent),
            median_pts=stats([v["points"] for v in independent]),
        )
        for label in ["tekrar_az_kayma", "tekrar_kayma", "diger", "dusuk"]:
            g = [v for v in independent if v["signal"] == label]
            groups.append(
                dict(
                    role=j,
                    category=label,
                    n=len(g),
                    posture_lying_proxy=sum(v["p_lying"] >= 0.5 for v in g),
                    **{
                        m: stats([v[m] for v in g])
                        for m in (
                            "motion",
                            "net",
                            "trajectory",
                            "median_overlap",
                            "min_iou",
                            "unknown",
                            "proposed",
                        )
                    },
                )
            )
        audit.extend(independent)
        selected.extend([dict(v, role=j, signal=bucket(v)) for v in windows(track, upper, 1)])
    # Aynı anı iki defa seçme. Düşük hareket de inceleme listesinde kalır.
    chosen = []
    for label in ["tekrar_az_kayma", "tekrar_kayma", "dusuk", "diger"] * 3:
        pool = [
            v
            for v in selected
            if v["signal"] == label
            and all(v["end"] + 8 < u["t"] or v["t"] > u["end"] + 8 for u in chosen)
        ]
        if pool:
            chosen.append(max(pool, key=lambda v: v["motion"] * (-1 if label == "dusuk" else 1)))
    # Aşırı durağan aralık, 25. yüzdelik koşulunu sağlayan pencere yoksa en düşük ortalama.
    if not any(v["signal"] == "dusuk" for v in chosen):
        pool = [
            v
            for v in selected
            if all(v["end"] + 8 < u["t"] or v["t"] > u["end"] + 8 for u in chosen)
        ]
        if pool:
            chosen.append(min(pool, key=lambda v: v["motion"]))
    raw.update(groups=groups, review_windows=len(chosen), verified_attempts=None)
    write(work / "pencereler.json", chosen)
    write(report / "hareket.json", raw)
    table(
        report / "pencere.csv",
        [{k: v for k, v in r.items() if k not in ("t", "end", "first", "last")} for r in audit],
    )
    print("Akış", raw["counts"], "inceleme", len(chosen))
    for j in range(2):
        d = raw["position_" + str(j)]
        print(j, d["intervals"], d["window_count"], d["counts"], d["below_10pct_sensitivity"])


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for n in ("frozen", "work", "report"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    raw = (
        read(a.work / "akis.json") if (a.work / "akis.json").exists() else observe(a.frozen, a.work)
    )
    analyze(raw, a.work, a.report)
