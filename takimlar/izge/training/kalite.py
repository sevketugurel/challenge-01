"""Açık duruş kümesini denetle. Grup ayrımını içerik sızıntısına karşı koru."""

import argparse
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from arsiv import phash
from envanter import read, save


def overlap(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    return max(0.0, right - left) * max(0.0, bottom - top)


def area(a):
    return (a[2] - a[0]) * (a[3] - a[1])


def iou(a, b):
    inter = overlap(a, b)
    return inter / max(1e-12, area(a) + area(b) - inter)


def labels(lines):
    result, errors = [], Counter()
    for line in lines:
        if not line.strip():
            continue
        try:
            c, x, y, w, h = map(float, line.split())
            if c not in (0, 1) or not all(map(math.isfinite, [x, y, w, h])) or w <= 0 or h <= 0:
                raise ValueError
            a = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
            # Dışa aktarım yuvarlaması. Yalnız <0.023 px taşmaları kırp, say ve özgün dosyayı koru.
            if min(a) < -2e-5 or max(a) > 1.00002:
                raise ValueError
            if min(a) < -1e-9 or max(a) > 1.000000001:
                errors["rounded_clip"] += 1
            a = [round(min(1.0, max(0.0, v)), 7) for v in a]
            if area(a) <= 0:
                raise ValueError
        except ValueError:
            errors["invalid"] += 1
            continue
        repeats = [int(lab) for lab, *other in result if iou(a, other) >= 0.95]
        if repeats:
            errors["repeated" if c in repeats else "conflict"] += 1
            continue
        result.append([int(c), *a])
    return result, errors


def audit(inventory, dest, source="Z1"):
    data = read(inventory / "files.json")
    paths = {
        k: Path(v["path"])
        for k, v in read(inventory / "paths.json").items()
        if k in data and data[k]["src"] == source
    }
    ann = {(p.parts[-3], p.stem): p for k, p in paths.items() if data[k]["kind"] == "label"}
    report, count, issues = {}, Counter(), Counter()
    images, pix, hashes, bad, originals = {}, {}, {}, set(), {}
    groups = defaultdict(set)
    for k, path in sorted(paths.items()):
        if data[k]["kind"] != "image":
            continue
        count["images"] += 1
        m = re.fullmatch(r"BarnCam-01-(\d+)_frame_(\d+)_jpg(?:\.rf\..+)?", path.stem, re.I)
        if not m:
            issues["unparsed_group"] += 1
            continue
        group, seq = int(m[1]), int(m[2])
        old = path.parts[-3]
        groups[group].add(old)
        # Oturum numaraları yalnız grup anahtarıdır, fiziksel kamera garantisi yoktur.
        fold = "test" if group in (1, 11) else "val" if group in (5, 9) else "train"
        orig = ann.pop((old, path.stem), None)
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if im is None or orig is None:
            issues["corrupt" if im is None else "missing"] += 1
            continue
        lines = orig.read_text().splitlines()
        boxes, errors = labels(lines)
        count["lines"] += sum(bool(s.strip()) for s in lines)
        issues.update(errors)
        if set(errors) - {"rounded_clip"} or not boxes:
            bad.add(k)
            if not boxes:
                issues["empty"] += 1
        images[k] = dict(
            id=k,
            split=fold,
            group=group,
            index=seq,
            width=im.shape[1],
            height=im.shape[0],
            origin="published_unverified",
            boxes=boxes,
        )
        pix[k] = cv2.resize(im, (96, 40), interpolation=cv2.INTER_AREA)
        hashes[k] = int(phash(im), 16)
        originals[k] = old
    issues["orphan"] += len(ann)
    if not images:
        raise ValueError("Eşlenen görüntü yok")
    order = {"test": 0, "val": 1, "train": 2}
    ids = sorted(
        images, key=lambda k: (order[images[k]["split"]], images[k]["group"], images[k]["index"])
    )
    pairs, removed, leakage = [], set(), []
    for j, b in enumerate(ids):
        for a in ids[:j]:
            if images[a]["width"] != images[b]["width"]:
                continue
            hamming = (hashes[a] ^ hashes[b]).bit_count()
            tight = data[a]["sha256"] == data[b]["sha256"]
            if not tight and hamming > 8:
                continue
            mad = cv2.mean(cv2.absdiff(pix[a], pix[b]))[0]
            if not tight and mad > 3.0:
                continue
            count["exact_pairs" if tight else "near_pairs"] += 1
            if (
                images[a]["group"] == images[b]["group"]
                and abs(images[a]["index"] - images[b]["index"]) <= 1
            ):
                count["adjacent_pairs"] += 1
            if originals[a] != originals[b]:
                count["orig_near_leaks"] += 1
            if images[a]["split"] != images[b]["split"]:
                leakage.append([a, b])
            pairs.append([a, b, hamming, round(mad, 3)])
            if a not in bad and a not in removed:
                removed.add(b)
    available = [images[k] for k in ids if k not in removed and k not in bad]
    keep = {x["id"] for x in available}
    count["group_orig_leaks"] = sum(len(v) > 1 for v in groups.values())
    report.update(
        counts=dict(count),
        issues=dict(issues),
        raw_groups=len(groups),
        bad_images=len(bad),
        duplicate_exclusions=len(removed - bad),
        cross_before=len(leakage),
        cross_after=sum(a in keep and b in keep for a, b in leakage),
    )
    for fold in order:
        rows = [x for x in available if x["split"] == fold]
        report[fold] = dict(
            images=len(rows),
            groups=sorted(set(x["group"] for x in rows)),
            classes=dict(Counter(b[0] for x in rows for b in x["boxes"])),
            widths=dict(Counter(x["width"] for x in rows)),
        )
        for r in rows:
            r["sha256"] = data[r["id"]]["sha256"]
    assert not report["cross_after"]
    save(
        dest / "zenodo-v1.json",
        dict(
            version=1,
            source="10.5281/zenodo.20426189",
            license="CC BY 4.0",
            author="Nilmini Pusweli",
            classes=["standing", "lying"],
            samples=available,
        ),
    )
    save(dest / "qc.json", report)
    save(dest / "qc_pairs.json", pairs)
    print(report)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    audit(args.inventory, args.dest)
