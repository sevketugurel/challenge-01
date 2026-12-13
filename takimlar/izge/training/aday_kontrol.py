"""Otomatik adayın üretim karesi dahil dört anda bağımsız kutu desteği."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from envanter import read, save
from kalite import area, overlap
from tespit import agree, cows


def selection(root, events):
    files = {}
    frames = {}
    for e in events:
        k = e["record"]
        folder = root / "kare" / k
        t = np.array(read(folder / "index.json")["times"])
        keys = []
        for ts in [max(0, e["onset"] - 10), e["onset"], e["emitted"], min(e["end"], e["emitted"] + 12)]:
            j = int(np.argmin(abs(t - ts)))
            key = k + f"/{j:06}"
            files[key] = str(folder / f"{j:06}.jpg")
            keys.append(key)
        frames[e["id"]] = keys
    return files, frames


def check(root, results, manifest, prepare):
    data = read(manifest)
    events = data["events"] + data["comparisons"]
    files, keys = selection(root, events)
    if prepare:
        save(root / "event_frames.json", files)
        return
    df, rt = (read(results / (m + ".json")) for m in ("df", "rt"))
    labels = {}
    counts = {}
    for e in events:
        zone = e["box"]
        vals = []
        for k in keys[e["id"]]:
            jointly = agree(cows(df[k], 0.55), cows(rt[k], 0.45))
            frac, b = max([(overlap(zone, a[1:]) / area(zone), a) for a in jointly], default=(0, []))
            vals.append(dict(frame=k, coverage=round(frac, 4), box=b))
        covers = [v["coverage"] >= 0.5 for v in vals]
        labels[e["id"]] = dict(
            origin="machine_unverified",
            evidence=vals,
            supported_at_emit=covers[2],
            supported_all=all(covers),
        )
        name = e["signal"]
        counts.setdefault(name, Counter()).update(dict(n=1, emit=int(covers[2]), all=int(all(covers))))
    # Görsel destek zayıfsa da aday silinmez. Her farklı kayıt ve sinyalden bir örnek saklanır.
    extra = set()
    for e in events:
        evidence = labels[e["id"]]
        e["support_emit"] = evidence["supported_at_emit"]
        e["support_all"] = evidence["supported_all"]
        e["support_coverage"] = round(evidence["evidence"][2]["coverage"], 3)
        e["review_reason"] = "diverse" if e["review"] else "ranked_only"
        if e["rank"] is None:
            e["review_reason"] = "comparison"
        elif not e["support_emit"]:
            k = (e["record"], e["signal"])
            if k not in extra:
                e["review"] = True
                e["review_reason"] = "support_failure"
                extra.add(k)
    save(manifest.with_name("review.json"), data)
    save(results / "event_support.json", labels)
    save(results / "event_support_stats.json", counts)
    print("Tümü", sum([v for k, v in counts.items() if k not in ("control", "hard")], Counter()))
    for k, v in counts.items():
        print(k, dict(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "results", "manifest"):
        p.add_argument(key, type=Path)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    check(a.root, a.results, a.manifest, a.prepare)
