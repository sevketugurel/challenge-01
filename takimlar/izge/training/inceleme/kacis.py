"""979 yayımlanmış nesne üzerindeki kart hatalarını parçala. Seçim yapmaz."""

import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import cv2
from acik_kare import rows
from birlesim import combine
from yerel_ti import suppress
from dondur import R, BASE, check, read, sha
from merkez import decode, iou
from olcum01 import traits, hits, score, compare, frac
from ortak01 import table, write, stats


def group(v, edges):
    i = np.searchsorted(edges, v, side="right")
    return (str(edges[i - 1]) if i else "min") + ".." + (str(edges[i]) if i < len(edges) else "max")


def ious(a, b):
    top = np.maximum(a[:, :2], b[:2])
    bot = np.minimum(a[:, 2:4], b[2:])
    inter = np.prod(np.maximum(0, bot - top), axis=1)
    return inter / np.maximum(
        1e-12, (b[2] - b[0]) * (b[3] - b[1]) + (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) - inter
    )


def stages(grid):
    s = 1 / (1 + np.exp(-np.clip(grid[0], -25, 25)))
    yy, xx = np.indices(s.shape)
    center = np.stack((xx + 0.5 + grid[1], yy + 0.5 + grid[2]), -1) * 8 / [384, 192]
    half = np.exp(np.clip(grid[3:].transpose(1, 2, 0), -3, 2)) * 24 / [384, 192]
    peak = s >= cv2.dilate(s, np.ones((3, 3), np.uint8))
    return np.concatenate(
        [np.clip(center - half, 0, 1), np.clip(center + half, 0, 1), s[..., None], peak[..., None]],
        axis=2,
    ).reshape(-1, 6)


def sort_reason(raw, grid, ti, det, c, full, b):
    rr = raw[ious(raw, b) >= 0.5]
    gg = grid[ious(grid, b) >= 0.5]
    cp = gg[gg[:, 5] == 1]
    ctop = max((float(v[4]) for v in cp), default=0)
    anytop = max((float(v[4]) for v in gg), default=0)
    cow = rr[rr[:, 5] == 19]
    prob = max((float(v[4]) for v in cow), default=0)
    label = int(rr[rr[:, 6].argmax(), 5]) if len(rr) else None

    def fit(boxes):
        return any(iou(v[:4], b) >= 0.5 for v in boxes)

    if fit(ti):
        s = "O1 retained"
    elif fit(det):
        s = "host available only"
    elif prob >= 0.4:
        s = "host NMS"
    elif prob >= 0.01:
        s = "host below .40"
    elif len(rr) and max(rr[:, 6]) >= 0.01:
        s = "host other top class"
    elif len(rr):
        s = "host below .01"
    else:
        s = "host geometry under .50"
    if fit(c):
        m = "retained"
    elif ctop >= 0.35:
        m = "NMS or top100"
    elif anytop >= 0.35:
        m = "local maximum"
    elif len(gg):
        m = "below .35"
    else:
        m = "geometry under .50"
    best = max([iou(v[:4], b) for v in full], default=0)
    if best >= 0.5:
        why = "one_to_one_competition"
    elif fit(c):
        why = "fusion_or_replay"
    elif best >= 0.3:
        why = "localization_30_50"
    elif best >= 0.1:
        why = "weak_10_30"
    else:
        why = "no_nearby"
    return dict(
        closest_iou=round(best, 6),
        cause=why,
        ti_path=s,
        center_path=m,
        ti_host_top_class=label,
        raw_cow_best=round(prob, 6),
        center_peak=round(ctop, 6),
        center_any=round(anytop, 6),
    )


def run(frozen, root, dest):
    src = frozen / R / "kart"
    h = read(src / "h-test.json")["pred"]
    y = read(src / "s-test.json")["pred"]
    p = read(src / "h-test-durus.json")
    cl = p["classes"]
    check(p["detector_file_sha256"] == sha(src / "h-test.json"), "Duruş ilişkisi")
    data = rows(frozen / BASE, "test")
    base = score(data, h, cl)
    check(base["matrix"] == [[281, 13, 236], [88, 213, 148]], "Referans karışıklık matrisi")
    lines = []
    by = Counter()
    replay = {}
    for item in data:
        k = item["id"]
        ti = y[k]
        full = h[k]
        check(full[: len(ti)] == ti, "İlk dedektör ayrışmadı")
        with np.load(root / "test" / (k + ".npz"), allow_pickle=False) as srcgrid:
            raw, grid = srcgrid["raw"], srcgrid["full"]
        g = stages(grid)
        c = [[*box, w] for w, *box in decode(grid, 0.35)]
        det = suppress([v for v in read(root / "test" / (k + ".json"))["full"]["y"] if v[4] >= 0.4])
        calc = combine(ti, c)
        replay[k] = calc
        same = len(calc) == len(full) and np.allclose(calc, full, atol=1e-4)
        ok = {j: i for i, j, _ in hits(full, item["boxes"])}
        check(set(ok) == {j for _, j, _ in hits(calc, item["boxes"])}, "Hedef listesi sapması")
        by.update(
            same_atol_1e4=int(same),
            exact=int(calc == full),
            images=1,
            center_proposals=len(c),
            removed_by_merge=len(ti) + len(c) - len(calc),
            ti_accepted=len(ti),
            host_yolo=len(det),
        )
        for i, (cat, *b) in enumerate(item["boxes"]):
            x = traits(item, i)
            check(
                0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1 and cat in (0, 1), "Etiket aralığı"
            )
            info = sort_reason(raw, g, ti, det, c, full, b)
            found = i in ok
            if found:
                info["cause"] = "matched"
            lines.append(
                dict(
                    public_frame=k,
                    object_index=i,
                    miss=int(not found),
                    class_error=int(found and cl[k][ok[i]] != cat),
                    **x,
                    **info,
                )
            )
    bins = dict(
        short=[32, 48, 64, 96],
        pixels=[1600, 4096, 10000, 20000],
        relative_area=[0.01, 0.02, 0.04, 0.08],
        short_ti=[24, 32, 48, 64],
        short_center=[16, 24, 32, 48],
        aspect=[0.5, 0.8, 1.25, 2],
        density=[6, 10, 15],
        projected_coverage=[0.05, 0.2, 0.5],
        neighbor_iou=[0.01, 0.1, 0.3, 0.5, 0.9],
        edge_dist=[0.001, 0.02, 0.05],
        raw_cow_best=[0.01, 0.1, 0.3, 0.4, 0.6],
        center_peak=[0.05, 0.15, 0.25, 0.35, 0.6],
    )
    slices = []
    for attr in [
        *bins,
        "posture",
        "resolution",
        "group",
        "near_edge",
        "overlap",
        "cause",
        "ti_path",
        "center_path",
    ]:
        levels = Counter()
        missed = Counter()
        wrong = Counter()
        for r in lines:
            level = group(r[attr], bins[attr]) if attr in bins else str(r[attr])
            levels[level] += 1
            missed[level] += r["miss"]
            wrong[level] += r["class_error"]
        for k, n in sorted(levels.items()):
            slices.append(
                dict(
                    attribute=attr,
                    interval_open_right=k,
                    total=n,
                    missed=missed[k],
                    miss_rate=frac(missed[k], n),
                    posture_errors=wrong[k],
                )
            )
    miss = [x for x in lines if x["miss"]]
    digest = dict(
        board=base,
        per_group=compare(data, h, cl),
        replay=by,
        matched_replayed=score(data, replay)["tp"],
        by_miss={
            k: Counter(r[k] for r in miss)
            for k in ["cause", "ti_path", "center_path", "posture", "resolution"]
        },
        geometry_no_class=Counter(
            str(r["ti_host_top_class"]) for r in miss if r["ti_path"] == "host other top class"
        ),
        distributions={
            k: {
                status: stats([r[k] for r in lines if r["miss"] == idx])
                for idx, status in enumerate(["hit", "miss"])
            }
            for k in bins
        },
        duplicates_iou90=sum(x["neighbor_iou"] >= 0.9 for x in lines),
        occlusion_known=0,
        physical_camera_mapping=False,
    )
    table(dest / "nesne979.csv", lines)
    table(dest / "kiriklar.csv", slices)
    write(dest / "teshis.json", digest)
    print(base["matrix"], by, digest["by_miss"])
    for name in ["short_ti", "overlap", "near_edge", "density", "resolution", "aspect"]:
        print(
            name,
            [
                (x["interval_open_right"], x["missed"], x["total"])
                for x in slices
                if x["attribute"] == name
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("frozen", "root", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.frozen, a.root, a.dest)
