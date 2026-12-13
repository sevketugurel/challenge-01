"""İkinci doğrulama turu. Başlıca ölçüt, koruma sınırları içindeki bulunmuş kutu sayısı."""

import argparse
from pathlib import Path
from dondur import BASE
from acik_kare import rows
from karsilastir import cached
from olcum01 import score, compare, paired
from politika import policy, predict
from uzlasma import vote, configs
from ortak01 import write, table


def decide(root, dest):
    data = rows(BASE, "val")
    choices = {}
    out = []
    for src in ("board_replay", "host"):
        cache = cached(root, "val", data, src)
        for name, conf in {"base": policy(), **configs()}.items():
            fun = vote if "single" in conf else predict
            pred = {
                r["id"]: fun(cache[r["id"]], conf, r["width"] / r["height"] > 2.5) for r in data
            }
            z = score(data, pred)
            g = compare(data, pred)
            if name == "base":
                b = z
                base = pred
                groups = g
            guard = (
                z["precision"] >= b["precision"] - 0.04
                and z["f1"] >= b["f1"] - 0.01
                and all(z[k] >= b[k] for k in ("tp", "overlap_hit", "lying_hit"))
                and all(g[k]["recall"] >= groups[k]["recall"] - 0.015 for k in g)
            )
            out.append(
                dict(
                    source=src,
                    policy=name,
                    eligible=guard,
                    **z,
                    wide_hit=g["5"]["tp"],
                    wide_fp=g["5"]["fp"],
                    narrow_hit=g["9"]["tp"],
                    narrow_fp=g["9"]["fp"],
                )
            )
            if guard:
                choices.setdefault(name, []).append(
                    dict(
                        source=src, overall=z, groups=g, delta=paired(data, base, pred), config=conf
                    )
                )
    table(dest / "oylama.csv", out)
    name = max(
        (c for c in choices if len(choices[c]) == 2),
        key=lambda k: tuple(sum(a["overall"][m] for a in choices[k]) for m in ("tp", "f1")),
    )
    write(
        dest / "oylama-karari.json",
        dict(
            policy=name,
            results=choices[name],
            selection="val only, eligible on both branches, max total TP then F1",
        ),
    )
    for v in out:
        print(
            v["source"][:2],
            v["policy"],
            *[
                v[k]
                for k in ("tp", "fp", "precision", "f1", "lying_hit", "overlap_hit", "eligible")
            ],
        )
    print("Aday", name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    decide(a.root, a.dest)
