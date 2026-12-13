"""Tam kare, tek sığır sınıfı. Nesneler güven azalan sırada bire bir eşlenir."""

from collections import Counter
import numpy as np
from merkez import iou, overlap, area
from tespit import pairs


def frac(a, b):
    return round(a / b, 6) if b else None


def hits(pred, truth):
    return pairs([[p, *b] for *b, p in pred], truth)


def traits(item, i):
    c, *b = item["boxes"][i]
    w, h = item["width"], item["height"]
    fw, fh = (b[2] - b[0]) * w, (b[3] - b[1]) * h
    nei = [a[1:] for j, a in enumerate(item["boxes"]) if j != i]
    close = max((iou(b, a) for a in nei), default=0)
    part = max((overlap(b, a) / area(b) for a in nei), default=0)
    side = min(b[0], b[1], 1 - b[2], 1 - b[3])
    return dict(
        posture="lying" if c else "standing",
        group=item["group"],
        resolution=f"{w}x{h}",
        density=len(nei) + 1,
        width=round(fw, 4),
        height=round(fh, 4),
        pixels=round(fw * fh, 3),
        short=round(min(fw, fh), 3),
        relative_area=round(area(b), 6),
        aspect=round(fw / fh, 4),
        overlap=close >= 0.1,
        neighbor_iou=round(close, 6),
        projected_coverage=round(part, 6),
        near_edge=side <= 0.02,
        edge_dist=round(side, 6),
        short_ti=round(min(fw * 640 / w, fh * round(h * 640 / w) / h), 3),
        short_center=round(min(fw * 384 / w, fh * 192 / h), 3),
    )


def score(data, pred, classes=None, **info):
    if {i["id"] for i in data} != pred.keys():
        raise ValueError("Eksik veya fazladan kare")
    c = Counter()
    ranking = []
    mat = np.zeros((2, 3), dtype=int)
    for item in data:
        k = item["id"]
        p, t = pred[k], item["boxes"]
        if classes is not None and len(classes[k]) != len(p):
            raise ValueError("Kutu ve duruş sayısı")
        found = hits(p, t)
        matched = {j: i for i, j, _ in found}
        ranked = {i for i, _, _ in found}
        ranking.extend((b[4], int(j in ranked)) for j, b in enumerate(p))
        c.update(n=len(t), detections=len(p), tp=len(found))
        for j, (category, *box) in enumerate(t):
            for cond in (
                "lying" if category else "standing",
                "overlap"
                if any(i != j and iou(box, a[1:]) >= 0.1 for i, a in enumerate(t))
                else "isolated",
                "small"
                if min(
                    (box[2] - box[0]) * 640,
                    (box[3] - box[1]) * round(640 * item["height"] / item["width"]),
                )
                < 32
                else "large",
                "edge" if min(*box[:2], 1 - box[2], 1 - box[3]) <= 0.02 else "inside",
            ):
                c[cond] += 1
                c[cond + "_tp"] += int(j in matched)
            if classes is not None:
                mat[category, classes[k][matched[j]] if j in matched else 2] += 1
    tp, n, d = c["tp"], c["n"], c["detections"]
    fp = d - tp
    # Eşit puanlar tek eşikte değerlendirilir. Çalışma eşiği altında ek tahmin yok.
    ap = 0
    if d and n:
        seq = np.asarray(sorted(ranking, key=lambda x: -x[0]))
        last = np.r_[np.diff(seq[:, 0]) != 0, True]
        rec = seq[:, 1].cumsum()[last] / n
        prec = (seq[:, 1].cumsum() / np.arange(1, d + 1))[last]
        ap = float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1]))
    result = dict(
        **info,
        frames=len(data),
        boxes=n,
        detections=d,
        tp=tp,
        fp=fp,
        miss=n - tp,
        fp_frame=frac(fp, len(data)),
        precision=frac(tp, d),
        recall=frac(tp, n),
        f1=frac(2 * tp, d + n),
        ap50_truncated=round(ap, 6),
    )
    for name in ("lying", "standing", "overlap", "isolated", "small", "large", "edge", "inside"):
        result.update(
            {
                name + "_hit": c[name + "_tp"],
                name: c[name],
                name + "_recall": frac(c[name + "_tp"], c[name]),
            }
        )
    if classes is not None:
        good = int(mat[0, 0] + mat[1, 1])
        result.update(
            correct=good,
            wrong_posture=tp - good,
            matched_accuracy=frac(good, tp),
            e2e=frac(good, n),
            matrix=mat.tolist(),
            e2e_standing=frac(int(mat[0, 0]), int(mat[0].sum())),
            e2e_lying=frac(int(mat[1, 1]), int(mat[1].sum())),
        )
    return result


def compare(data, pred, classes=None):
    return {
        str(group): score(
            [v for v in data if v["group"] == group],
            {v["id"]: pred[v["id"]] for v in data if v["group"] == group},
            classes,
        )
        for group in sorted({x["group"] for x in data})
    }


def paired(data, a, b, runs=2500):
    # Çerçeve içinde hayvanlar bağımlı olabilir. Örnekleme birimi görüntü, katman kaynak grubu.
    rng = np.random.default_rng(171212)

    def by_frame(v, p):
        return [len(hits(p[v["id"]], v["boxes"])), len(p[v["id"]]), len(v["boxes"])]

    draws = np.zeros((runs, 2, 3))
    for g in sorted(set(v["group"] for v in data)):
        subset = [v for v in data if v["group"] == g]
        values = np.array([[by_frame(v, p) for p in (a, b)] for v in subset])
        draws += values[rng.integers(0, len(values), (runs, len(values)))].sum(1)
    tp, d, n = draws.transpose(2, 0, 1)
    return {
        k: np.percentile(vals[:, 1] - vals[:, 0], [2.5, 50, 97.5]).round(5).tolist()
        for k, vals in dict(
            precision=tp / np.maximum(1, d), recall=tp / n, f1=2 * tp / (d + n)
        ).items()
    }
