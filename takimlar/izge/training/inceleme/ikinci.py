"""Bağımsız yerel inceleme ve kutu doğrulama kuyruklarını bir kez mühürle."""

import argparse
import random
import os
import itertools
import hashlib
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from dondur import BASE, TEAM, R, read, check, sha, verify_labels
from ortak01 import write
from komsuluk import center, projection, common, area
from havuz import SEED
from insan import evaluate, TASKS, compare
from tespit import cows


def canonical(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def positions(items):
    # İlk sekiz ayrı tanı karesinden yalnız tekrarlanan görüntü merkezleri.
    # Fiziksel durak sınırı, yön veya kesitler arası birey kimliği çıkarılmaz.
    observations = [[b[1:] for b in x["proxy"]] for x in items]
    pool = []
    for boxes in observations:
        for b in boxes:
            cx, cy = center(b)
            rx, ry = np.clip(
                [0.46 * (b[2] - b[0]), 0.41 * (b[3] - b[1])], [0.052, 0.048], [0.15, 0.112]
            )
            nearest = []
            for source in observations:

                def dist(xy):
                    return ((cx - xy[0]) / rx) ** 2 + ((cy - xy[1]) / ry) ** 2

                point = min((center(z) for z in source), key=dist, default=None)
                if point and dist(point) <= 1:
                    nearest.append(point)
            if len(nearest) >= 3:
                x, y = np.median(nearest, axis=0)
                pool.append((len(nearest), [round(float(t), 5) for t in (x, y, rx, ry)]))
    slots = []
    for _, v in sorted(pool, reverse=True):
        if all(((v[0] - x) / rx) ** 2 + ((v[1] - y) / ry) ** 2 > 1.1 for x, y, rx, ry in slots):
            slots.append(v)
    slots = sorted(slots, key=lambda v: v[1])

    def neighbor(a, b):
        return 0.035 < b[1] - a[1] < 0.36 and abs(b[0] - a[0]) < min(0.21, a[2] + b[2])

    choices = []
    for length in [2, 3]:
        possible = []
        for t in itertools.combinations(slots, length):
            if not all(neighbor(a, b) for a, b in zip(t, t[1:])):
                continue
            support = sum(projection(obs, t)["flag"] is not None for obs in observations)
            if support < 2:
                continue
            slope = sum(abs(a[0] - b[0]) for a, b in zip(t, t[1:]))
            possible.append((support, -slope, list(t)))
        if possible:
            choices.append(max(possible)[2])
    return choices


def features(v, s):
    boxes = [b[1:] for b in v["proxy"]]
    over = max(
        (common(a, b) / min(area(a), area(b)) for a, b in itertools.combinations(boxes, 2)),
        default=0.0,
    )
    return dict(
        mono=int(s["color"] < 1),
        light=s["median"],
        density=len(boxes),
        over=over,
        disagreement=abs(v["df"] - v["rt"]) + len(boxes) - v["matched"],
        lying=sum(p >= 0.5 for p in v["posture"]),
        border=sum(min(*a[:2], 1 - a[2], 1 - a[3]) <= 0.02 for a in boxes),
    )


def predict(v, slots):
    boxes = [a[1:] for a in v["proxy"]]
    full = [a[:4] for a in v["hybrid"]]
    empty = dict(flag=None, state="uncalibrated", ids=[], score=None)
    return {
        key: projection(src, slots) if slots else empty
        for key, src in (("teacher", boxes), ("edge", full))
    }


def select(frozen, root):
    rng = random.Random(SEED + 1)
    items = read(root / "havuz.json")
    s = read(BASE / "veri/arsiv/snap.json")
    images = read(root / "imza.json")
    files = read(BASE / "envanter/files.json")
    split = read(BASE / "envanter/ayrim_v1.json")
    old = [v["key"] for v in read(frozen / R / "kor/ozel/esleme.json")["entries"].values()]
    channels = read(BASE / "envanter/channels.json")
    check(
        all(
            split[k] == "tarama" and channels[k]["channel"] == v["channel"]
            for k, v in items.items()
        ),
        "Saha sızıntısı",
    )
    check(
        not {channels[k]["channel"] for k in old} & {x["channel"] for x in items.values()},
        "Kanal tekrarı",
    )
    obs = {k: read(root / "motor" / (k + ".json")) for k in items}
    props = {k: features(v, s[k]) for k, v in obs.items()}
    reviewed, annotated, calib = [], [], {}
    for c in sorted({x["channel"] for x in items.values()}):
        keys = [k for k, v in items.items() if v["channel"] == c]
        label = [k for k in keys if items[k]["arm"] == "boxes"]
        if label:
            # Her kanalda önceden tanımlı çeşitlilik hedefleri. Olası eksikler doğrulanmış etiket sayılmaz.
            for j, goal in enumerate(
                [
                    "over",
                    "disagreement",
                    "lying",
                    "density",
                    "light",
                    "border",
                    "mono",
                    "disagreement",
                    "over",
                    "lying",
                ]
            ):

                def gain(k):
                    v = props[k]
                    index = items[k]["order"]
                    same = sum(
                        items[z]["channel"] == c and items[z]["order"] == index for z in annotated
                    )
                    value = v[goal] if goal != "light" else -v[goal]
                    return (same < 3, v["density"] > 0 or v["disagreement"] > 0, value)

                k = max(label, key=gain)
                annotated.append(k)
                label.remove(k)
            continue
        natural = [k for k in keys if items[k]["arm"] == "natural"]
        pool = [k for k in keys if items[k]["arm"] == "diagnostic"]
        seeds = pool[::2][:8]
        pool = [k for k in pool if k not in seeds]
        targets = positions([obs[k] for k in seeds])
        calib[c] = dict(targets=targets, source=seeds)
        zones = targets or [[]]

        def entry(k, anchors):
            return dict(
                source=k,
                channel=c,
                arm=items[k]["arm"],
                positions=anchors,
                **predict(obs[k], anchors),
            )

        for j, k in enumerate(natural):
            reviewed.append(entry(k, zones[j % len(zones)]))
        options = [entry(k, t) for k in pool for t in zones]
        for j, goal in enumerate(["interaction", "disagreement", "control", "mono"]):

            def merit(z):
                k = z["source"]
                t, h = z["teacher"], z["edge"]
                val = {
                    "interaction": (t["flag"] is True, t["score"] or 0),
                    "disagreement": (t["flag"] != h["flag"], props[k]["disagreement"]),
                    "control": (t["flag"] is False, t["score"] or 0),
                    "mono": (props[k]["mono"], -props[k]["light"]),
                }[goal]
                return (t["flag"] is not None, *val, len(z["positions"]) == 2 + j % 2)

            pick = max(options, key=merit)
            options = [z for z in options if z["source"] != pick["source"]]
            reviewed.append(dict(pick, criterion=goal))
    rng.shuffle(reviewed)
    rng.shuffle(annotated)
    picked = [x["source"] for x in reviewed] + annotated
    check(len(reviewed) == 48 and len(annotated) == 50 and len(set(picked)) == 98, "Kuyruk boyutu")
    check(
        not ({v["channel"] for v in reviewed} & {items[k]["channel"] for k in annotated}),
        "Etiket kanalı",
    )
    allkeys = picked + old
    check(len(set(files[k]["sha256"] for k in allkeys)) == len(allkeys), "Tekrar")
    ph = min(
        (int(s[k]["hash"], 16) ^ int(s[q]["hash"], 16)).bit_count()
        for k in picked
        for q in allkeys
        if k != q
    )
    dh = min(
        (images[k]["thumb"] ^ images[q]["thumb"]).bit_count()
        for k, q in itertools.combinations(picked, 2)
    )
    timegap = min(
        abs(files[k]["rev"][1] - files[q]["rev"][1]) / 1e9
        for k, q in itertools.combinations(picked, 2)
        if items[k]["channel"] == items[q]["channel"]
    )
    check(ph > 4 and dh > 4 and timegap >= 3600, "Benzerlik koruması")
    return (
        reviewed,
        annotated,
        calib,
        dict(
            n=48,
            natural=24,
            diagnostic=24,
            annotation=50,
            blind_channels=len(calib),
            annotation_channels=len(set(items[k]["channel"] for k in annotated)),
            initial_shared_channels=0,
            calibration_images=sum(len(v["source"]) for v in calib.values()),
            calibration_channels=sum(bool(v["targets"]) for v in calib.values()),
            holdout=0,
            exact_duplicates=0,
            min_archive_phash=ph,
            min_selected_dhash=dh,
            same_channel_min_filetime_gap_s=round(timegap, 1),
            capture_clock_verified=False,
            shared_events_verified=False,
        ),
    )


def crop(im, slots):
    if not slots:
        return im.copy(), im.copy()
    h, w = im.shape[:2]
    x, y, rx, ry = np.array(slots).T
    box = np.clip(
        [min(x - 2.1 * rx), min(y - 1.9 * ry), max(x + 2.1 * rx), max(y + 1.9 * ry)], 0, 1
    )
    left, t, r, b = np.rint(box * [w, h, w, h]).astype(int)
    ctx = im.copy()
    cv2.rectangle(ctx, (left, t), (r - 1, b - 1), (229, 230, 219), 3)
    return im[t:b, left:r], ctx


def prepare(frozen, root, dest, report):
    picks, tasks, calib, stats = select(frozen, root)
    check(not dest.exists(), "Özgün ikinci tur korunuyor")
    blind = dest / "kor"
    private = dest / "anahtar"
    boxes = dest / "kutu"
    for p in (blind, private, boxes):
        p.mkdir(parents=True)
    ids = {}
    for i, v in enumerate(picks, 1):
        uid = f"G{i:02}"
        path = root / "girdi" / (v["source"] + ".jpg")
        im = cv2.imread(str(path))
        thumbs = crop(im, v["positions"])
        digest = []
        for suffix, img in zip(["", "b"], thumbs):
            out = blind / (uid + suffix + ".jpg")
            check(cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 95]), "Yazma")
            digest.append(sha(out))
        ids[uid] = dict(v, sha256=digest, frozen=read(root / "motor" / (v["source"] + ".json")))
    batch = canonical(ids)[:16]
    tpl = (frozen / TEAM / "training/kor_incele.html").read_text()
    tpl = (
        tpl.replace("__KIMLIK__", batch)
        .replace("__ADET__", "48")
        .replace(
            "Ortadaki komşu hayvanlara bakın.",
            "Yakın görünümdeki komşuları değerlendirin. Geniş görünümde çerçeve aynı alanı gösterir.",
        )
        .replace("İZGE · YEREL İNCELEME", "İZGE · İKİNCİ KÖR İNCELEME")
    )
    (blind / "index.html").write_text(tpl)
    secret = private / "kor.json"
    write(
        secret,
        dict(
            batch=batch,
            entries=ids,
            calibration=calib,
            config="projection-v1, fixed geometry, no pose or time",
            source_code=sha(Path(__file__)),
        ),
    )
    table = {}
    mapping = {}
    df = read(root / "df.json")
    n = 0
    for i, k in enumerate(tasks, 1):
        uid = f"K{i:02}"
        im = root / "girdi" / (k + ".jpg")
        shutil.copyfile(im, boxes / (uid + ".jpg"))
        data = read(root / "motor" / (k + ".json"))
        preds = [
            dict(box=b, posture="unknown", visibility="unknown", origin="machine_unverified")
            for score, *b in data["proxy"]
        ]
        # Uzlaşılmamış D-FINE kutuları ayrı öneri olarak, isteğe bağlı gösterilir.
        more = []
        from merkez import iou

        for score, *b in cows(df[k], 0.40):
            if all(iou(b, z["box"]) < 0.45 for z in preds + more):
                more.append(
                    dict(
                        box=b, posture="unknown", visibility="unknown", origin="machine_unverified"
                    )
                )
        table[uid] = dict(initial=preds, extra=more)
        n += len(preds)
        mapping[uid] = dict(source=k, sha256=sha(im), proposals=table[uid])
    boxid = canonical(mapping)[:16]
    write(private / "kutu.json", dict(batch=boxid, entries=mapping))
    template = Path(__file__).with_name("kutu.html").read_text()
    (boxes / "index.html").write_text(
        template.replace("__DATA__", json.dumps(table)).replace("__ID__", boxid)
    )
    for file in [secret, private / "kutu.json"]:
        file.chmod(0o400)
    stats.update(
        batch=batch,
        snapshot_sha256=sha(secret),
        box_batch=boxid,
        box_manifest_sha256=sha(private / "kutu.json"),
        pre_annotations=n,
        verified_boxes=0,
    )
    write(report, stats)
    print(
        "Kör tur", len(ids), "Kutu kuyruğu", len(mapping), "otomatik", n, "koruma", stats["holdout"]
    )


def ingest(folder, response, dest, second):
    saved = read(folder / "anahtar/kor.json")
    entries = saved["entries"]
    check(canonical(entries)[:16] == saved["batch"], "Dondurulmuş eşleme değişti")
    for uid, v in entries.items():
        check(
            [sha(folder / "kor" / (uid + s + ".jpg")) for s in ("", "b")] == v["sha256"],
            "Görsel değişti",
        )
    y = verify_labels(read(response), saved["batch"], entries)
    out = {}
    for arm in ["natural", "diagnostic"]:
        subset = {k: y[k] for k, v in entries.items() if v["arm"] == arm}
        out[arm] = {
            x: {
                task: evaluate(subset, {k: entries[k][x]["flag"] for k in subset}, labels)
                for task, labels in TASKS.items()
            }
            for x in ["edge", "teacher"]
        }
        if second:
            z = verify_labels(read(second), saved["batch"], entries)
            out[arm]["agreement"] = compare(subset, {k: z[k] for k in subset})
    check(not dest.exists(), "Önceki sonuçlar korundu")
    write(dest, dict(batch=saved["batch"], by_arm=out, reviewer_sha=sha(response)))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    for name in ("frozen", "root", "dest", "report"):
        a.add_argument(name, type=Path)
    b = sub.add_parser("ingest")
    for name in ("folder", "response", "dest"):
        b.add_argument(name, type=Path)
    b.add_argument("--second", type=Path)
    v = p.parse_args()
    if v.cmd == "prepare":
        prepare(v.frozen, v.root, v.dest, v.report)
    else:
        ingest(v.folder, v.response, v.dest, v.second)
