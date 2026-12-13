"""Önce doğrulama, sonra tercihi sabitle. Kart kaydı ile yerel CPU ayrı tutulur."""

from pathlib import Path
import argparse
import time
import numpy as np
from dondur import BASE, R, read, check, sha
from acik_kare import rows
from ortak01 import write, table
from politika import predict, trials
from olcum01 import score, compare, paired


def cached(root, split, records, origin):
    board = read(R / ("kart/s-" + split + ".json"))["pred"] if origin == "board_replay" else {}
    if board and split != "val":
        raise ValueError("Kartta düşük eşik yalnız doğrulamada mevcut")
    out = {}
    for row in records:
        k = row["id"]
        v = read(root / split / (k + ".json"))
        with np.load(root / split / (k + ".npz"), allow_pickle=False) as arrays:
            for tag in v:
                v[tag]["grid"] = arrays[tag]
        if board:
            v["full"]["y"] = board[k]
        out[k] = v
    return out


def validate(root, dest):
    records = rows(BASE, "val")
    real = read(R / "kart/h-val.json")["pred"]
    write(
        dest / "kart_dogrulama.json",
        dict(global_metrics=score(records, real), by_group=compare(records, real)),
    )
    summary = []
    winners = {}
    for source in ("board_replay", "host"):
        cache = cached(root, "val", records, source)
        baseline = None
        for name, conf in trials().items():
            if source == "board_replay" and (conf["ys"] < 0.30 or conf["views"] != ["full"]):
                continue
            pred = {}
            time_ms = []
            for r in records:
                k = r["id"]
                start = time.perf_counter()
                wide = r["width"] / r["height"] > 2.5
                pred[k] = predict(cache[k], conf, wide)
                use = conf["views"] if wide or not conf.get("wide_only") else ["full"]
                post = (time.perf_counter() - start) * 1000
                time_ms.append(
                    post
                    + sum(
                        (v["ms_y"] if tag == "full" or not conf.get("center_only") else 0)
                        + (v["ms_c"] if tag == "full" or not conf.get("ti_only") else 0)
                        for tag, v in cache[k].items()
                        if tag in use
                    )
                )
            z = score(records, pred)
            g = compare(records, pred)
            if name == "baseline":
                baseline = z
                ref = pred
                startgroup = g
                if source == "board_replay":
                    check(
                        z["tp"] == 314
                        and z["detections"] == 410
                        and all(np.allclose(real[k], v, atol=0.0001) for k, v in pred.items()),
                        "Val kart tabanı",
                    )
            # Önceden belirlenmiş çoklu koruma. Hassasiyet en fazla 4 puan, F1 en fazla 1 puan kaybedebilir.
            allowed = (
                z["precision"] >= baseline["precision"] - 0.04
                and z["f1"] >= baseline["f1"] - 0.01
                and all(z[u] >= baseline[u] for u in ("lying_hit", "overlap_hit", "tp"))
                and all(g[x]["recall"] >= startgroup[x]["recall"] - 0.015 for x in g)
            )
            summary.append(
                dict(
                    source=source,
                    policy=name,
                    eligible=allowed,
                    **z,
                    recall_wide=g["5"]["recall"],
                    recall_narrow=g["9"]["recall"],
                    f1_wide=g["5"]["f1"],
                    f1_narrow=g["9"]["f1"],
                    host_cached_stage_ms=round(float(np.median(time_ms)), 4)
                    if source == "host"
                    else None,
                )
            )
            if source not in winners or (
                allowed
                and (z["tp"], z["f1"])
                > (winners[source]["overall"]["tp"], winners[source]["overall"]["f1"])
            ):
                winners[source] = dict(
                    name=name, config=conf, overall=z, groups=g, delta=paired(records, ref, pred)
                )
    table(dest / "dogrulama.csv", summary)
    write(
        dest / "secim.json",
        dict(split="val", reference=sha(R / "kart/h-val.json"), winners=winners),
    )
    for src in winners:
        for v in summary:
            if v["source"] == src and (
                v["eligible"] or v["policy"] in ["m_25", "wide_tile", "scale", "s_10_host", "flip"]
            ):
                print(
                    src[:2],
                    v["policy"],
                    *[
                        v[q]
                        for q in (
                            "tp",
                            "fp",
                            "precision",
                            "f1",
                            "lying_hit",
                            "overlap_hit",
                            "eligible",
                        )
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    validate(a.root, a.dest)
