"""İlk analizden sonra yalnız 50 kutu karesinde tek ortak kırpım. Eğitim veya kör risk testi yapılmaz."""

import os
import argparse
from pathlib import Path
from time import perf_counter
import av
from sabitle02 import BASE, D, M, R
from dondur import read, sha, check
from ortak01 import write, table
from alan_motor import signal, roi, merge, dims, crop_geom
from alan_olc import score, paired, match
from politika import project
from motor01 import Pipeline
from yanit02 import preflight


def single(pipe, im, zones):
    start = perf_counter()
    b, ps, stage = pipe.run(im, "base")
    orig = b
    h, w = im.shape[:2]
    todo = [z for zone in zones if signal(b, zone)["flag"] is None for z in zone]
    regions = []
    if todo:
        a, v, c, d = roi(w, h, todo)
        selected, poses, _ = pipe.run(im[v:d, a:c], "base")
        extra = project(selected, (a / w, v / h, (c - a) / w, (d - v) / h))
        b = merge(orig, extra, todo)
        ps.extend(poses[extra.index(x)] for x in b[len(orig) :])
        regions.append(
            dict(
                rect=[a, v, c, d],
                geometry=dims(c - a, d - v),
                pose=[crop_geom(c - a, d - v, x) for x in selected],
            )
        )
    flags = [signal(b, t) for t in zones]
    elapsed = 1000 * (perf_counter() - start)
    return orig, dict(
        boxes=b,
        lying=ps,
        signals=flags,
        center_passes=1,
        regions=regions,
        cost=dict(total=elapsed, yolo=stage["yolox_ms"]),
    )


def run(d, dest):
    preflight(d)
    desc = read(d / "plan.json")
    paths = read(BASE / "envanter/paths.json")
    files = read(BASE / "envanter/files.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    dest.mkdir(exist_ok=False, parents=True)
    pipe = Pipeline(M / "merkez.onnx", M / "durus.onnx", R / "zoo/8220-embedded.onnx")
    rows = {}
    refs = {}
    individual = []
    records = {}
    for uid, v in desc["rows"].items():
        if v["arm"] != "boxes":
            continue
        k = v["key"]
        check(split[k] == "tarama", "Sızıntı")
        p = Path(paths[k]["path"])
        check(sha(p) == files[k]["sha256"], "İmza")
        with av.open(str(p)) as stream:
            stream.streams.video[0].thread_count = 1
            im = next(stream.decode(video=0)).to_ndarray(format="bgr24")
        r = read(d / "pred" / (uid + ".json"))
        if not rows:
            for _ in range(3):
                pipe.run(im, "base")
        ref, res = single(pipe, im, r["targets"])
        check(ref == r["methods"]["A0"]["boxes"], "A0 farklı")
        r["methods"]["A6"] = res
        rows[uid] = r
        refs[uid] = [{"box": b} for b in v["proxy"]]
        individual.append(
            dict(
                uid=uid,
                channel=v["channel"],
                ms=res["cost"]["total"],
                matches=len(match(res["boxes"], v["proxy"])),
                proposals=len(res["boxes"]),
                roi=len(res["regions"]),
            )
        )
        records[uid] = res
    write(dest / "geri.json", records)
    table(dest / "kare.csv", individual)
    out = []
    for c in ["all"] + sorted(set(r["channel"] for r in rows.values())):
        sub = {k: v for k, v in rows.items() if c == "all" or v["channel"] == c}
        m = score(sub, refs, "A6")
        for a in ["nonshared_median_ms", "nonshared_p95_ms"]:
            m.pop(a)
        out.append(dict(channel=c, **m))
    table(dest / "ozet.csv", out)
    write(dest / "esli.json", {m: paired(rows, refs, m, "A6") for m in ["A0", "A5"]})
    print(
        {
            k: out[0][k]
            for k in (
                "tp",
                "fp",
                "f1",
                "roi_passes",
                "pair_same",
                "triple_same",
                "abstained",
                "median_ms",
                "p95_ms",
            )
        }
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--root", type=Path, default=D)
    a = p.parse_args()
    run(a.root, a.dest)
