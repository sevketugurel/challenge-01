"""Arşivden çevrimdışı tekrar. Yalnız Python standart kitaplığı gerekir."""

from pathlib import Path
import hashlib
import json
import csv
import argparse
from collections import Counter
from zaman_denetim import check as timeseries


def require(value, msg):
    if not value:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(p):
    return json.loads(p.read_text())


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def iou(a, b):
    def area(z):
        return (z[2] - z[0]) * (z[3] - z[1])

    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / max(1e-12, area(a) + area(b) - overlap)


def assign(b, t):
    left = set(range(len(t)))
    matches = {}
    for i in sorted(range(len(b)), key=lambda i: -b[i][4]):
        if not left:
            break
        v, j = max((iou(b[i], t[j]), j) for j in left)
        if v >= 0.5:
            matches[j] = i
            left.remove(j)
    return matches


def verify(root):
    paths = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        s, f = line.split("  ", 1)
        p = root / f
        require(
            f not in paths
            and not p.is_symlink()
            and root.resolve() in p.resolve().parents
            and digest(p.read_bytes()) == s,
            "Arşiv özeti",
        )
        paths.add(f)
    require(
        {"00_OZET.md", "MANIFEST.json", "sayilar/analiz/tahmin.json"} <= paths,
        "Eksik arşiv",
    )
    print("SHA-256", len(paths))


def audit(r):
    a = r / "analiz"
    preds = read(a / "tahmin.json")
    protocol = read(a / "protokol.json")
    require(
        len(preds) == 103 and preds.keys() == protocol["predictions"].keys(), "Kayıtlar"
    )
    for k, v in preds.items():
        b = (
            json.dumps(v, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
        require(digest(b) == protocol["predictions"][k], "Etiket öncesi tahmin")
    scores = rows(a / "tespit.csv")
    shared = read(r / "ortak/geri.json")
    frames = {k: v for k, v in preds.items() if v["arm"] == "boxes"}
    require(len(frames) == 50 and shared.keys() == frames.keys(), "Kutu grubu")
    for s in scores + [{**x, "method": "A6"} for x in rows(r / "ortak/ozet.csv")]:
        tag = s["method"]
        tally = Counter()
        for k, v in frames.items():
            if s["channel"] not in ("all", v["channel"]):
                continue
            t = v["proxy"]
            p = shared[k] if tag == "A6" else v["methods"][tag]
            b = p["boxes"]
            h = assign(b, t)
            tally.update(
                tp=len(h),
                reference=len(t),
                fp=len(b) - len(h),
                fn=len(t) - len(h),
                abstained=sum(q["flag"] is None for q in p["signals"]),
                duplicate=sum(
                    i not in h.values() and any(iou(x, t[j]) >= 0.5 for j in h)
                    for i, x in enumerate(b)
                ),
            )
        require(all(tally[key] == int(s[key]) for key in tally), "Kutu özeti")
    print("50 kare, otomatik referans ve kanal karşılaştırmaları", len(scores) + 6)
    lines = rows(r / "kor/kararlar.csv")
    require(len(lines) == len({q["uid"] for q in lines}) == 48, "İnsan eşlemesi")
    decisions = []
    for q in lines:
        v = preds[q["uid"]]
        require((q["arm"], q["channel"]) == (v["arm"], v["channel"]), "İnsan katmanı")
        for m, rec in v["methods"].items():
            value = rec["signals"][0]["flag"]
            require(q[m] == ("unknown" if value is None else str(value)), "Kör karar")
        group = {
            k: (
                {"True": True, "False": False, "unknown": None}[v]
                if k not in ("uid", "arm", "channel", "size")
                else int(v)
                if k == "size"
                else v
            )
            for k, v in q.items()
            if k != "human"
        }
        decisions.append(group)
    require(
        digest(json.dumps(decisions, sort_keys=True).encode())
        == read(r / "kor/oncesi.json")["prejoin"],
        "Yöntem mühürü",
    )
    scores = rows(r / "kor/gruplar.csv")
    for s in scores:
        mat = [[0] * 3 for _ in range(2)]
        for q in lines:
            if (
                q["arm"] != s["arm"]
                or s["channel"] not in ("all", q["channel"])
                or q["human"] == "insufficient"
            ):
                continue
            yes = q["human"] == "intervention" or (
                q["human"] == "risk" and s["target"] == "A"
            )
            mat[int(yes)][["False", "True", "unknown"].index(q[s["method"]])] += 1
        require(mat == json.loads(s["matrix_with_unknown"]), "Çekimserler")
    for arm in ("natural", "diagnostic"):
        print(arm, dict(Counter(q["human"] for q in lines if q["arm"] == arm)))
    print("Kanal ve hedef matrisi", len(scores))
    for s in rows(a / "bes.csv"):
        v = preds["B" + s["uid"][1:]]
        method = v["methods"][s["method"]]
        h = assign(method["boxes"], v["proxy"])
        require(
            len(h) == int(s["hit"]) and (1 in h) == (s["target_proxy"] == "True"),
            "İlk tur",
        )
    open_data = read(r / "oran/ciktilar.json")
    tests = rows(r / "oran/acik.csv")
    for t in tests:
        met = open_data["methods"][t["method"]]
        total = Counter()
        for q in open_data["truth"]:
            k = q["id"]
            if t["group"] != "all" and (
                (q["width"] / q["height"] > 2.5) != (t["group"] == "wide")
            ):
                continue
            truth = q["boxes"]
            boxes = met["pred"][k]
            hit = assign(boxes, [x[1:] for x in truth])
            total.update(
                tp=len(hit),
                fp=len(boxes) - len(hit),
                correct=sum(
                    truth[j][0] == met["classes"][k][i] for j, i in hit.items()
                ),
            )
        require(all(total[k] == int(t[k]) for k in total), "Açık doğrulama")
    print("Tam kare açık değerlendirme", len(tests))
    timeseries(r / "zaman")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        verify(a.folder)
    audit(a.folder / "sayilar")
