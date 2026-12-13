"""Sabit eşiklerle kayıtlı kutulardan ikili ve üçlü izdüşümü tekrar hesapla."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

from birlesim import combine
from komsuluk import Komsuluk, projection
from saha_aktarim import read, SHA
from tespit import pairs
from yerel_ti import suppress, EMBEDDED


def evaluate(local, run, result):
    original = read(run / "ozet.json")
    if (
        original["ti_model"] != EMBEDDED
        or original["model"] != SHA
        or original["source"] != "development_only"
    ):
        raise ValueError("Girdi uyuşmuyor")
    source = local / "ornek01/ozel"
    is_video = original["n"] == 813
    sections = ["yogun"] if is_video else ["arsiv", "benzer"]
    ref = {}
    for section in sections:
        pose = read(source / (section + "_kanit.json"))
        for key, row in read(source / (section + "_bulgu.json")).items():
            ref[key] = section, row, pose[key]["sides"]
    anchor = read(source / "anchor.json")
    if len(ref) != original["n"]:
        raise ValueError("Farklı örnekler")
    result.mkdir(parents=True)
    private = result / "ozel"
    private.mkdir()
    engine = Komsuluk(delay=10, max_gap=2.6)
    stats = defaultdict(lambda: defaultdict(Counter))
    windows = []
    seen = set()
    previous = None
    with (run / "ozel/gozlem.jsonl").open() as f, (private / "sinyal.jsonl").open("x") as out:
        for line in f:
            obs = json.loads(line)
            if obs["side"] != "L":
                continue
            if obs["method"] == "center":
                previous = obs
                continue
            if obs["method"] != "yolo":
                continue
            key, t = obs["id"], obs["t"]
            if key in seen or not previous or previous["id"] != key:
                raise ValueError("Sıra ve kapsam farkı")
            seen.add(key)
            part, row, support = ref[key]
            if t != row["t"]:
                raise ValueError("Zaman uyuşmuyor")
            reduced = suppress(obs["boxes"])
            for mode, boxes in [("yolo", reduced), ("hybrid", combine(reduced, previous["boxes"]))]:
                for side, view, level in [
                    ("L", "sol_genis", "standard"),
                    ("R", "sag_genis", "weak"),
                ]:
                    c = stats[mode][part + "_" + side]
                    item = projection([b[:4] for b in boxes], anchor[side])
                    flag = item["flag"]
                    c["frames"] += 1
                    c["boxes"] += len(boxes)
                    c["unknown" if flag is None else "projected" if flag else "clear"] += 1
                    c["middle_unresolved"] += int(item["state"] == "middle_unresolved")
                    if view in row["views"]:
                        reference = row["views"][view][level]["boxes"]
                        hits = pairs([[b[4], *b[:4]] for b in boxes], [[0, *b] for b in reference])
                        c["teacher_boxes"] += len(reference)
                        c["teacher_matched"] += len(hits)
                        c["teacher_complete_sets"] += int(len(reference) == len(anchor[side]))
                        c["teacher_all"] += int(len(hits) == len(anchor[side]))
                    if side in support:
                        human_free = support[side]["flag"]
                        c["pose_review"] += int(human_free is True)
                        c["also_projected"] += int(human_free is True and flag is True)
                    event = engine.update(mode, part, side, t, flag) if is_video else None
                    if event:
                        c["notices"] += 1
                        windows.append(
                            dict(
                                **event,
                                verified=False,
                                signal="projected_pair" if side == "L" else "projected_triple",
                            )
                        )
                    out.write(
                        json.dumps(
                            dict(key=key, t=t, side=side, mode=mode, **item), allow_nan=False
                        )
                        + "\n"
                    )
    if seen != set(ref):
        raise ValueError("Eksik kayıt")
    (private / "events.json").write_text(json.dumps(windows, indent=2))
    data = dict(
        n=len(seen),
        results=stats,
        reference="unverified_teacher",
        device="host_cpu",
        verified_events=0,
        extra_nms=0.65,
        temporal=is_video,
        delay_s=10,
        missing_resets_evidence=True,
        comparison="teacher_wide_only_iou_50",
        labels_used_for_training=False,
    )
    (result / "ozet.json").write_text(json.dumps(data, allow_nan=False, indent=2))
    print(
        len(seen),
        [
            (
                key,
                d["teacher_matched"],
                d["teacher_boxes"],
                d["unknown"],
                d["projected"],
                d["also_projected"],
                d["pose_review"],
                d["notices"],
            )
            for key, d in stats["hybrid"].items()
        ],
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ["local", "run", "result"]:
        p.add_argument(name, type=Path)
    evaluate(**vars(p.parse_args()))
