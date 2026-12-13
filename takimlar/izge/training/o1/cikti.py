"""Tek bir ölçüm satırını ayıkla. Alt grafik kanıtı olmadan sonuç verme."""

from pathlib import Path
import argparse
import json
import re


def parse(text):
    rows = [
        s.removeprefix("IZGE_RESULT ") for s in text.splitlines() if s.startswith("IZGE_RESULT ")
    ]
    if len(rows) != 1:
        raise ValueError("Tek bir sonuç satırı gerekli")
    result = json.loads(rows[0])
    meta = result.get("detector", result.get("meta", {}))
    detector = meta.get("first", meta)
    count = detector.get("verified_calls", 0)
    if (
        not count
        or detector.get("subgraphs", 0) < 1
        or detector.get("providers", [None])[0] != "TIDLExecutionProvider"
    ):
        raise ValueError("Yürütme profili yok")
    placement = re.findall(r"Offloaded Nodes\s*-\s*(\d+),\s*Total Nodes\s*-\s*(\d+)", text)
    if not placement or not 0 < int(placement[-1][0]) <= int(placement[-1][1]):
        raise ValueError("Düğüm yerleşimi yok")
    if "streams" in result and sum(s["stats"]["selected"] for s in result["streams"]) != count:
        raise ValueError("Çalıştırma sayısı farklı")
    return result, placement[-1]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data, nodes = parse(a.log.read_text(errors="replace"))
    with a.output.open("x") as stream:
        json.dump(data, stream, allow_nan=False)
    print(a.output.name, "TIDL düğümleri", "/".join(nodes))
