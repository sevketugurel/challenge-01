"""Aynı görsel ölçümlerin nedensel zaman kurallarını karşılaştırır."""

import argparse
import json
from collections import Counter
from pathlib import Path

from akis import Akis, Ayar
from envanter import read, save


def replay(folder, dest, cfg, engine=Akis):
    metrics = read(folder / "metrics.json")
    cam = metrics["camera"]
    rec = metrics["record"]
    state = engine(cfg)
    events = []
    values = []
    with (folder / "observations.jsonl").open() as trace:
        for i, line in enumerate(trace):
            row = json.loads(line)
            for k, v in row["obs"].items():
                hits, _ = state.update(cam, rec, k, row["t"], v)
                for e in hits:
                    events.append(dict(index=i, **e))
                    values.append(row["global_motion"])
    suppressed = sum(a.suppressed for a in state.tracks.values())
    counts = dict(Counter(a["signal"] for a in events))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "events.jsonl").write_text("".join(json.dumps(a) + "\n" for a in events))
    out = dict(counts=counts, n=len(events), suppressed=suppressed, global_at_emission=values)
    save(dest / "replay.json", out)
    print(rec, counts, "aday", len(events), "baskılanan", suppressed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--config", type=Path)
    a = p.parse_args()
    for f in sorted(a.input.glob("*/metrics.json")):
        replay(f.parent, a.output / f.parent.name, Ayar(**(read(a.config) if a.config else {})))
