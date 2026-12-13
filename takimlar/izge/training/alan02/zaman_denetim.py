"""Yalnız anonim sayılarla akışın özet sonuçlarını tekrar denetle."""

import argparse
import csv
from pathlib import Path
import json


def count(rows, name, rank=None):
    cells = [r[name] if rank is None else r[name][rank] for r in rows]
    if not set(cells).issubset({"?", "0", "1"}):
        raise ValueError(name)
    return len(cells) - cells.count("?"), cells.count("1")


def check(root):
    with (root / "zaman_seri.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    summary = json.loads((root / "zaman_sayilar.json").read_text())
    with (root / "zaman_esleme.csv").open() as stream:
        methods = {
            r["variant"]: r
            for r in csv.DictReader(stream)
            if float(r["margin"]) == summary["config"]["margin"]
        }
    if len(samples) != summary["observations"] or [
        int(i["id"]) for i in samples
    ] != list(range(1, len(samples) + 1)):
        raise ValueError("Örnek dizisi eksik")
    for i, m in enumerate(summary["methods"]):
        n, k = count(samples, m)
        alarms = sum(int(r["notifications"][i]) for r in samples)
        if [n, k, alarms] != [
            int(methods[m][z]) for z in ("observed", "positive", "notices")
        ]:
            raise ValueError("Olay uyuşmazlığı")
        if m in ("after", "one", "chain") and sum(
            int(r[m + "_match"]) for r in samples
        ) != int(methods[m]["matches_teacher"]):
            raise ValueError("Öğretmen uyuşmazlığı")
    for s in ("compression", "orientation"):
        a = summary["features"][s]
        if count(samples, s) != (a["evaluable"], a["positive"]):
            raise ValueError(s)
    for i, name in enumerate(summary["signals"]):
        for role in ("0", "1"):
            d = summary["features"][name + "_" + role]
            if count(samples, "signals_" + role, i) != (d["evaluable"], d["positive"]):
                raise ValueError(name)
    print(
        len(samples),
        "örnek,",
        len(methods),
        "yöntem,",
        len(summary["features"]),
        "özellik sayımı doğrulandı.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    check(p.parse_args().root)
