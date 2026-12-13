"""Anonim kutu ve komşuluk ölçümleri. Gözlenmeyen özellikler bilinmiyor kalır."""

import argparse
from pathlib import Path
from collections import Counter
import csv
import numpy as np
from dondur import read, check, sha
from sabitle02 import D, RULES, H, X, U, OLD
from yanit02 import preflight
from tespit import pairs
from merkez import iou
from komsuluk import projection, distance
from ortak01 import write, table
from kutu_al import ingest
from alan_motor import signal


def rate(a, b):
    return round(a / b, 6) if b else None


def match(boxes, truth):
    return {
        j: i
        for i, j, _ in pairs([[b[4], *b[:4]] for b in boxes], [[0, *b] for b in truth])
    }


def matches(b, q):
    return sorted(match(b, q))


def veto(flag, prob):
    if flag is not True:
        return flag
    return None if prob is None else prob >= 0.5


def why(b, t):
    v = signal(b, t)
    if v["flag"] is not None:
        return "positive" if v["flag"] else "negative"
    n = sum(any(distance(x, z) <= 1 for x in b) for z in t)
    if n == 0:
        return "empty_slots"
    return "partial" if n < len(t) else "assignment"


def posture(p):
    return None if p is None else "lying" if p >= 0.5 else "standing"


def frame(row, m, ref):
    z = row["methods"][m]
    b = z["boxes"]
    gt = [o["box"] for o in ref]
    mp = match(b, gt)
    tp = len(mp)
    result = Counter(
        frames=1,
        reference=len(gt),
        tp=tp,
        fp=len(b) - tp,
        fn=len(gt) - tp,
        small=0,
        small_hit=0,
        duplicate=0,
        overlap_pred=0,
        lying=0,
        lying_hit=0,
        occluded=0,
        occluded_hit=0,
        known_posture=0,
        correct_posture=0,
        correctly_localized_known=0,
        positions=0,
        covered=0,
        eligible=0,
        abstained=0,
        pair=0,
        pair_full=0,
        triple=0,
        triple_full=0,
        pair_same=0,
        triple_same=0,
        uncalibrated=int(not row["targets"]),
        pair_ready=0,
        triple_ready=0,
        roi_passes=len(z["regions"]),
        flipped=int(z["center_passes"] == 2),
    )
    hits = set(mp.values())
    for i, x in enumerate(b):
        result["duplicate"] += int(
            i not in hits and any(iou(x, gt[k]) >= 0.5 for k in mp)
        )
        result["overlap_pred"] += int(any(iou(x, w) >= 0.5 for w in b[:i]))
    for j, ob in enumerate(ref):
        x, y, r, s = gt[j]
        for name, cond in (
            ("small", min((r - x) * 640, (s - y) * 360) < 32),
            ("lying", ob.get("posture") == "lying"),
            ("occluded", ob.get("visibility") in ("partial", "severe")),
        ):
            if cond:
                result[name] += 1
                result[name + "_hit"] += int(j in mp)
        if ob.get("posture") in ("standing", "lying"):
            result["known_posture"] += 1
            if j in mp:
                result["correctly_localized_known"] += 1
                result["correct_posture"] += int(
                    ob["posture"] == posture(z["lying"][mp[j]])
                )
    for t, a in zip(row["targets"], z["signals"], strict=True):
        kind = "pair" if len(t) == 2 else "triple"
        result["eligible"] += 1
        result["abstained"] += int(a["flag"] is None)
        result[kind] += 1
        result[kind + "_full"] += int(a["flag"] is not None)
        g = projection(gt, t)
        if g["flag"] is None:
            continue
        result[kind + "_ready"] += 1
        result["positions"] += len(t)
        result["covered"] += sum(j in mp for j in g["ids"])
        result[kind + "_same"] += int(
            a["flag"] is not None and [mp.get(j) for j in g["ids"]] == a["ids"]
        )
    return result, mp


def score(rows, refs, m):
    totals = Counter()
    lat = []
    extra = []
    for k, r in rows.items():
        c, _ = frame(r, m, refs[k])
        totals.update(c)
        cost = r["methods"][m]["cost"]
        lat.append(cost["total"])
        extra.append(cost["total"] - r["y_ms"])
    a = totals
    n = a["reference"]
    t = a["tp"]
    f = a["fp"]

    def qt(arr, q):
        return round(float(np.percentile(arr, q)), 3)

    return dict(
        **a,
        precision=rate(t, t + f),
        recall=rate(t, n),
        f1=rate(2 * t, t + n + f),
        fp_frame=rate(f, len(rows)),
        small_recall=rate(a["small_hit"], a["small"]),
        lying_recall=rate(a["lying_hit"], a["lying"]),
        occluded_recall=rate(a["occluded_hit"], a["occluded"]),
        matched_pose_accuracy=rate(
            a["correct_posture"], a["correctly_localized_known"]
        ),
        e2e=rate(a["correct_posture"], a["known_posture"]),
        slot_recall=rate(a["covered"], a["positions"]),
        abstention=rate(a["abstained"], a["eligible"]),
        median_ms=qt(lat, 50),
        p95_ms=qt(lat, 95),
        nonshared_median_ms=qt(extra, 50),
        nonshared_p95_ms=qt(extra, 95),
    )


def paired(rows, refs, u, v):
    rng = np.random.default_rng(41213)
    c = Counter(gain=0, lost=0, gain_frames=0, lost_frames=0, changed_frames=0)
    boot = np.zeros((3000, 4))
    for chan in sorted(set(q["channel"] for q in rows.values())):
        arr = []
        for k, r in rows.items():
            if r["channel"] != chan:
                continue
            t = [b["box"] for b in refs[k]]
            (a, b) = [r["methods"][j] for j in (u, v)]
            old, new = [set(matches(x["boxes"], t)) for x in (a, b)]
            c.update(
                gain=len(new - old),
                lost=len(old - new),
                gain_frames=int(len(new) > len(old)),
                lost_frames=int(len(old) > len(new)),
                changed_frames=int(a["boxes"] != b["boxes"]),
            )
            arr.append(
                [
                    len(new) - len(old),
                    len(t),
                    len(b["boxes"]) - len(a["boxes"]) - len(new) + len(old),
                    b["cost"]["total"] - a["cost"]["total"],
                ]
            )
        boot += np.array(arr)[rng.integers(len(arr), size=(len(boot), len(arr)))].sum(1)
    n = boot[:, 1] > 0
    return dict(
        left=u,
        right=v,
        **c,
        delta_recall95=np.percentile(boot[n, 0] / boot[n, 1], [2.5, 97.5])
        .round(5)
        .tolist()
        if n.any()
        else None,
        delta_unmatched95=np.percentile(boot[:, 2], [2.5, 97.5]).round(3).tolist(),
        delta_mean_ms95=np.percentile(boot[:, 3] / len(rows), [2.5, 97.5])
        .round(4)
        .tolist(),
    )


def detect(rows, refs, source, folder):
    data = []
    for chan in ["all"] + sorted(set(r["channel"] for r in rows.values())):
        part = {k: v for k, v in rows.items() if chan == "all" or v["channel"] == chan}
        for m in RULES:
            data.append(
                dict(
                    channel=chan,
                    reference_type=source,
                    method=m,
                    **score(part, refs, m),
                )
            )
    table(folder / "tespit.csv", data)
    comparisons = [
        ("A0", "A1"),
        ("A0", "N"),
        ("A0", "W"),
        ("N", "NW"),
        ("W", "NW"),
        ("NW", "F"),
        ("F", "A3"),
        ("A2", "A3"),
        ("A1", "A3"),
        ("A0", "A5"),
    ] + [("A" + str(i), "A4-" + str(i)) for i in range(4)]
    table(folder / "esli.csv", [paired(rows, refs, a, b) for a, b in comparisons])
    table(
        folder / "kare.csv",
        [
            dict(uid=k, channel=r["channel"], method=m, **frame(r, m, refs[k])[0])
            for k, r in sorted(rows.items())
            for m in RULES
        ],
    )
    return data


def diagnose(rows, out):
    tableout = []
    stages = []
    for k, v in rows.items():
        old = read(H / "rapor/insan/sabit.json")["predictions"]["G" + k[1:]]
        ref = v["proxy"]
        check(v["methods"]["A0"]["signals"][0] == old["full"], "Eski tanı değişti")
        for i, e in enumerate(v["suppression"]):
            stages.append(dict(uid="G" + k[1:], slot=i + 1, **e))
        for tag in RULES:
            z = v["methods"][tag]
            boxes = z["boxes"]
            mp = match(boxes, ref)
            a = z["signals"][0]
            prob = z["lying"][mp[1]] if 1 in mp else None
            center_index = a["ids"][1] if a["flag"] is not None else None
            candidate_pose = (
                z["lying"][center_index] if center_index is not None else None
            )
            new = boxes[len(v["methods"]["A0"]["boxes"]) :] if tag == "A5" else []
            tableout.append(
                dict(
                    uid="G" + k[1:],
                    method=tag,
                    proxy=len(ref),
                    det=len(boxes),
                    hit=len(mp),
                    target_proxy=1 in mp,
                    target_lying_p=prob,
                    candidate_target_lying_p=candidate_pose,
                    slots=[int(i in mp) for i in range(len(ref))],
                    slot_iou=[
                        round(max((iou(q, b) for b in boxes), default=0), 5)
                        for q in ref
                    ],
                    selected_same=bool(
                        len(mp) == len(ref)
                        and a["ids"] == [mp[i] for i in range(len(ref))]
                    ),
                    state=a["state"],
                    signal=a["flag"],
                    score=a["score"],
                    shares=a.get("shares"),
                    cause=why(boxes, v["targets"][0]),
                    require_lying=veto(a["flag"], candidate_pose),
                    roi_new=len(new),
                    roi_new_outside_proxy=sum(
                        all(iou(b, t) < 0.5 for t in ref) for b in new
                    ),
                    unverified_fp=None,
                )
            )
    table(out / "bes.csv", tableout)
    table(out / "bastirma.csv", stages)


def main(d, out, boxes=None):
    locked = preflight(d)
    rows = {k: read(d / "pred" / (k + ".json")) for k in locked["predictions"]}
    out.mkdir(parents=True, exist_ok=False)
    if boxes:
        ingest(U, boxes, out / "ithal.json")
        records = read(boxes)["records"]
        refs = {k: v["boxes"] for k, v in records.items() if v["status"] == "checked"}
        check(bool(refs), "Onaylı kare yok")
        return detect({k: rows[k] for k in refs}, refs, "assisted_human", out)
    group = {k: v for k, v in rows.items() if v["arm"] == "boxes"}
    refs = {k: [dict(box=b) for b in r["proxy"]] for k, r in group.items()}
    results = detect(group, refs, "unverified_teacher", out)
    diagnose({k: v for k, v in rows.items() if v["arm"] == "prior"}, out)
    for k, v in rows.items():
        v.pop("key", None)
    write(out / "tahmin.json", rows)
    table(
        out / "kapsam.csv",
        [
            dict(
                arm=r["arm"],
                channel=r["channel"],
                uid=k,
                method=m,
                slots=len(t),
                state=why(z["boxes"], t),
                geometry=r["geometry"]["original"],
                boxes=len(z["boxes"]),
                p=z["signals"][0]["flag"],
                score=z["signals"][0]["score"],
                teacher=why(r["proxy"], t),
                matched=len(matches(z["boxes"], r["proxy"])),
                reference=len(r["proxy"]),
            )
            for k, r in rows.items()
            if k.startswith("G")
            for t in r["targets"]
            for m, z in r["methods"].items()
        ],
    )
    compact = {key: val for key, val in read(d / "ilk.json").items() if key != "proof"}
    compact.update(
        sources={
            p.name: sha(p)
            for p in [
                X / "sabitle02.py",
                X / "alan_motor.py",
                X / "yanit02.py",
                X / "alan_olc.py",
            ]
        },
        seal=sha(d / "kilit.json"),
        predictions=locked["predictions"],
        time=locked["utc"],
    )
    write(out / "protokol.json", compact)
    for r in results[: len(RULES)]:
        print(
            *(
                r[k]
                for k in (
                    "method",
                    "tp",
                    "fp",
                    "small_hit",
                    "pair_full",
                    "triple_full",
                    "pair_same",
                    "triple_same",
                    "median_ms",
                    "nonshared_median_ms",
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=D)
    parser.add_argument("--boxes", type=Path)
    args = parser.parse_args()
    main(args.root, args.out, args.boxes)
