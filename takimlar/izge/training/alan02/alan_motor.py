"""Yerel ikili kıyas. Hiçbir kullanıcı yanıtını açmaz. Ana kamera girdisi yerel özgün kare."""

import argparse, random, os, time
from datetime import datetime, timezone
from pathlib import Path
import cv2, numpy as np, av
from sabitle02 import RULES, BASE, R, D, X, M, verify, sha, check, read
from ortak01 import write
from ikinci import canonical
from motor01 import Pipeline
from yerel_ti import suppress
from merkez_olc import Merkez
from merkez import resize, iou, decode
from komsuluk import projection, distance
from politika import predict, policy, project
from uzlasma import configs, vote
from yama import patch
from ham import instrument, run_yolo


def geo(w, h):
    check(w > 0 and h > 0, "Boyut")
    return [int(w), int(h), round(w / h, 7)]


def dims(w, h):
    scale = 640 / max(w, h)
    return dict(
        original=geo(w, h),
        yolo_content=geo(round(w * scale), round(h * scale)),
        yolo_input=geo(640, 640),
        center=geo(384, 192),
        wide=w / h > 2.5,
    )


def crop_geom(w, h, b):
    u = round(w * b[2]) - round(w * b[0])
    v = round(h * b[3]) - round(h * b[1])
    if min(u, v) <= 0:
        return None
    s = 80 / max(u, v)
    return [geo(u, v), geo(max(1, round(s * u)), max(1, round(s * v))), geo(80, 80)]


def roi(w, h, t):
    x, y, a, b = np.array(t).T
    v = np.clip(
        [min(x - 2.1 * a), min(y - 1.9 * b), max(x + 2.1 * a), max(y + 1.9 * b)], 0, 1
    )
    return np.rint(v * [w, h, w, h]).astype(int).tolist()


def signal(boxes, t):
    if not t:
        return dict(flag=None, ids=[], state="uncalibrated", score=None)
    return projection([x[:4] for x in boxes], t)


def merge(boxes, extra, t):
    out = list(boxes)
    for b in sorted(extra, key=lambda a: -a[4]):
        if min((distance(b, z) for z in t), default=2) <= 1 and all(
            iou(b, x) < 0.5 for x in out
        ):
            out.append(b)
    return out


def plan(name, aspect):
    cfg = (
        configs()
        | {"base": policy(), "weighted": policy(weighted=True), "nms": policy(nms=0.5)}
    )[name]
    return cfg, (cfg["views"] if not cfg.get("wide_only") or aspect > 2.5 else ["full"])


def now():
    return time.perf_counter_ns() / 1e6


def views(im, model, raw, rule):
    wide = im.shape[1] / im.shape[0] > 2.5
    cfg, passes = plan(rule, im.shape[1] / im.shape[0])
    vs = {}
    for tag in passes:
        flip = tag == "flip"
        img = cv2.flip(im, 1) if flip else im
        gray = resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        grid = model.sess.run(["grid"], {"gray": gray[None, None]})[0][0]
        check(np.isfinite(grid).all(), "Izgara")
        vs[tag] = dict(
            grid=grid, tr=(1, 0, -1, 1) if flip else (0, 0, 1, 1), y=[] if flip else raw
        )
    return (vote if "single" in cfg else predict)(vs, cfg, wide), vs


def diagnose(ref, im, grid, raw, y, combined, sess):
    from agirlik import candidates

    _, arr = run_yolo(sess, im)
    out = []
    for b in ref:
        ix = np.flatnonzero([iou(v[:4], b) >= 0.5 for v in arr])
        yy = [j for j in ix if int(arr[j, 5]) == 19 and arr[j, 4] >= 0.40]
        passed = any(arr[j, 7] for j in yy)

        def hit(z):
            return round(max((iou(x, b) for x in z), default=0), 5)

        center_raw = candidates(grid, 0.01)
        out.append(
            dict(
                yolo_score=round(max((float(arr[j, 4]) for j in ix), default=0), 5),
                yolo_suitable=len(yy),
                yolo_graph_nms_all_lost=bool(yy and not passed),
                yolo_before=hit(raw),
                yolo_after=hit(y),
                center_low=hit(center_raw),
                center=hit([[*q, s] for s, *q in decode(grid, 0.35)]),
                combined=hit(combined),
            )
        )
    return out


def one(im, uid, entry, pipe, ema, probe):
    begin = now()
    raw = pipe.y.detect(im)
    y = suppress(raw)
    yms = now() - begin
    h, w = im.shape[:2]
    out = dict(
        channel=entry["channel"],
        arm=entry["arm"],
        geometry=dims(w, h),
        targets=entry["targets"],
        proxy=entry["proxy"],
        y_ms=yms,
        methods={},
    )
    order = list(RULES)
    random.Random(2380 + int(uid[1:])).shuffle(order)
    for tag in order:
        name = RULES[tag]
        t = now()
        rec = name == "regional"
        boxes, v = views(
            im, ema if tag.startswith("A4") else pipe.c, y, "base" if rec else name
        )
        regions = []
        for slots in entry["targets"] if rec else []:
            if signal(boxes, slots)["flag"] is not None:
                continue
            a, b, c, d = roi(w, h, slots)
            start = now()
            local, _, _ = pipe.run(im[b:d, a:c], "base")
            tr = (a / w, b / h, (c - a) / w, (d - b) / h)
            before = len(boxes)
            boxes = merge(boxes, project(local, tr), slots)
            regions.append(
                dict(
                    rect=[a, b, c, d],
                    geometry=dims(c - a, d - b),
                    before=before,
                    added=len(boxes) - before,
                    ms=now() - start,
                    crops=[crop_geom(c - a, d - b, q) for q in local],
                )
            )
        mid = now()
        labels = []
        crops = []
        for box in boxes:
            geometry = crop_geom(w, h, box)
            crops.append(geometry)
            labels.append(
                round(float(pipe.pose.predict(patch(im, box[:4]))[1]), 6)
                if geometry
                else None
            )
        done = now()
        signals = [signal(boxes, targets) for targets in entry["targets"]]
        end = now()
        out["methods"][tag] = dict(
            boxes=boxes,
            signals=signals,
            lying=labels,
            center_passes=len(v),
            regions=regions,
            crops=crops,
            cost=dict(
                center_merge_roi=mid - t,
                posture=done - mid,
                relation=end - done,
                total=yms + end - t,
            ),
        )
        if probe and tag == "A0":
            out["suppression"] = diagnose(
                entry["proxy"], im, v["full"]["grid"], raw, y, boxes, probe
            )
    return out


def run(d):
    cfg = verify(d)
    check(sha(d / "plan.json") == cfg["plan"], "Plan değişmiş")
    rows = read(d / "plan.json")["rows"]
    src = read(BASE / "envanter/paths.json")
    files = read(BASE / "envanter/files.json")
    sel = read(BASE / "envanter/ayrim_v1.json")
    policy_hash = canonical(
        {p.name: sha(p) for p in [X / "alan_motor.py", X / "sabitle02.py"]}
    )
    root = d / "pred"
    root.mkdir(exist_ok=True)
    start = d / "kosu.json"
    spec = dict(inputs=sha(d / "ilk.json"), code=policy_hash, policies=RULES)
    if start.exists():
        check(read(start) == spec, "Sürüm değişti, yeni hedef gerekli")
    else:
        write(start, spec)
    pipe = Pipeline(M / "merkez.onnx", M / "durus.onnx", R / "zoo/8220-embedded.onnx")
    ema = Merkez(M / "ema5.onnx")
    probe = instrument()
    sig = {}
    keys = sorted(rows)
    for i, uid in enumerate(keys):
        v = rows[uid]
        k = v["key"]
        check(sel[k] == "tarama" and files[k]["kind"] == "snapshot", "Korunan örnek")
        out = root / (uid + ".json")
        if not out.exists():
            p = Path(src[k]["path"])
            check(sha(p) == files[k]["sha256"], "Veri özeti")
            with av.open(str(p)) as f:
                f.streams.video[0].thread_count = 1
                frame = next(f.decode(video=0))
                check(not frame.is_corrupt, "Bozuk kare")
                im = frame.to_ndarray(format="bgr24")
            check(im.shape == (1440, 2560, 3), "Kamera")
            if not i:
                for _ in range(2):
                    pipe.run(im, "recall")
                    views(im, ema, [], "recall")
            res = one(im, uid, v, pipe, ema, probe if uid.startswith("B") else None)
            tmp = out.with_suffix(".part")
            write(tmp, res)
            tmp.chmod(0o400)
            tmp.replace(out)
        sig[uid] = sha(out)
        if (i + 1) % 20 == 0:
            print(i + 1, flush=True)
    sealed = d / "kilit.json"
    if not sealed.exists():
        write(
            sealed,
            dict(**spec, predictions=sig, utc=datetime.now(timezone.utc).isoformat()),
        )
        sealed.chmod(0o400)
    check(read(sealed)["predictions"] == sig, "Tahmin değişti")
    print(len(sig), sha(sealed))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path, nargs="?", default=D)
    run(parser.parse_args().dest)
