"""İlk kör grubu kimliksizleştirir. Yalnızca hazır ve hash denetimli kaynakları okur."""

from itertools import combinations
import argparse
import os
import shutil
import math
import json
from pathlib import Path
import numpy as np
from dondur import read, check, verify, sha, R, A, verify_labels
from komsu_kanit import observe
from komsu_tara import normalized, detect
from maske_sina import axis, iou
from birlesim import combine
from komsuluk import projection
from yerel_ti import suppress
from tespit import pairs
from ortak01 import write
from merkez import iou as box_iou


def rounded(x):
    return None if x is None else round(float(x), 6)


def axes(a, b):
    aa, bb = axis(a), axis(b)
    if aa is None or bb is None:
        return None
    delta = abs(aa - bb)
    return min(delta, 180 - delta)


def geometry(path):
    with np.load(path, allow_pickle=False) as d:
        masks = d["masks"].astype("uint8")
        wide = d["wide_masks"].astype("uint8")
        boxes = d["boxes"].astype("uint8")
        check(len(masks) in (2, 3), "Bölge sayısı")
        links = [(0, 1)] + ([(1, 2)] if len(masks) == 3 else [])
        maskmax = max(iou(a, b) for a, b in combinations(masks, 2))
        boxmax = max(iou(a, b) for a, b in combinations(boxes, 2))
        angle = [axes(masks[a], masks[b]) for a, b in links]
        angle = [a for a in angle if a is not None]
        support = np.any(np.delete(masks, 1, axis=0), axis=0)
        # Görünen komşu piksellerinin hedef dikdörtgenindeki payı. Fiziksel boşluğu ölçmez.
        within = boxes[1].astype(bool)
        union = masks.any(axis=0)
        return dict(
            mask_max_iou=rounded(maskmax),
            box_max_iou=rounded(boxmax),
            mask_min_repeat_iou=rounded(min(iou(a, b) for a, b in zip(masks, wide))),
            relative_visible_axis_deg=rounded(np.mean(angle) if angle else None),
            axis_pairs=len(angle),
            neighbor_in_target=rounded(support[within].mean()),
            target_mask_fill=rounded(masks[1][within].mean()),
            visible_background_proxy=rounded((~union[within]).mean()),
            focus_background_proxy=rounded((~union).mean()),
            tight_border_instances=sum(
                int(bool(x[0].any() or x[-1].any() or x[:, 0].any() or x[:, -1].any()))
                for x in masks
            ),
        )


def keypoints(poses, boxes):
    focus = poses.get("bottom", poses.get("mid"))
    if not focus:
        return dict()

    def near(j):
        if not (focus["good"][j] and "top" in poses and poses["top"]["good"][j]):
            return None
        w, h = np.subtract(boxes[1][2:], boxes[1][:2])
        dx, dy = np.subtract(focus["position"][j], poses["top"]["position"][j])
        return rounded(math.hypot(dx / w, dy / h))

    return dict(
        target_head_proxy=bool(focus["head"]),
        target_neck_proxy=bool(focus["neck"]),
        target_keypoints=sum(focus["good"]),
        nose_distance=near(2),
        neck_distance=near(3),
    )


def build(frozen, context, dest):
    meta = verify(frozen)
    bucket = read(frozen / R / "kor/ozel/esleme.json")
    pres = read(frozen / "yanit.json")
    m = bucket["entries"]
    verify_labels(pres, bucket["batch"], m)
    anchors = read(frozen / A / "anchor.json")
    windows = read(frozen / A / "kirpim.json")
    details = read(frozen / R / "maske/ozel/detay.json")
    nose = read(frozen / A / "bas_ayrinti.json")
    texture = read(frozen / A / "doku_olcum.json")
    data = {
        s: {
            sfx: read(frozen / A / (s + "_" + sfx + ".json"))
            for sfx in ("bulgu", "kanit", "poz", "df", "rt")
        }
        for s in ("arsiv", "benzer")
    }
    for model in ("df", "rt"):
        data["arsiv"][model].update(read(frozen / A / ("ek_" + model + ".json")))
    boxes = {}
    for line in (frozen / R / "ti-saha-arsiv/ozel/gozlem.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["side"] == "L":
            boxes[r["id"], r["method"]] = r["boxes"]
    nms = {}
    for line in (frozen / R / "nms-arsiv/ozel/sinyal.jsonl").read_text().splitlines():
        r = json.loads(line)
        nms[r["key"], r["side"], r["mode"]] = r
    zoom = read(frozen / R / "ti-yakin/ozel/aday.json")
    ctx = read(context)
    prior = read(frozen / A / "inceleme_indeks.json")
    priority = set()  # Özel elle seçilen kayıtlar yedekte bulunmaz.
    original = {}
    features = {}
    for uid, e in sorted(m.items()):
        key, section, side, view = (e[k] for k in ("key", "section", "side", "view"))
        mode = "standard" if side == "L" else "weak"
        source = data[section]
        row = source["bulgu"][key]
        pose = source["poz"][key]
        obs = source["kanit"][key]["sides"][side]
        check(
            row["t"] is None and observe(row["views"], pose, side) == obs,
            "Özgün kanıt yeniden üretilemedi",
        )
        broad = view + "_genis"
        for v in (view, broad):
            cut = key + "_" + v
            original_view = detect(
                source["df"][cut],
                source["rt"][cut],
                normalized(windows[v], windows["genel"]),
                anchors[side],
            )[mode]
            check(original_view == row["views"][v][mode], "Özgün tespit uyuşmuyor")
        small, big = (row["views"][n][mode] for n in (view, broad))
        y = suppress(boxes[key, "yolo"])
        h = combine(y, boxes[key, "center"])
        saved = {}
        for name, b in (("yolo", y), ("hybrid", h)):
            signal = projection([v[:4] for v in b], anchors[side])
            rec = nms[key, side, name]
            check(all(rec[k] == v for k, v in signal.items()), "NMS/konum uyuşmuyor")
            saved[name] = signal
        truth = big["boxes"]
        match = pairs([[b[4], *b[:4]] for b in h], [[0, *b] for b in truth])
        indices = sorted(j for _, j, _ in match)
        z = zoom[key][side]
        obs_other = source["kanit"][key]["sides"].get("R" if side == "L" else "L", {})
        check(row["group"] in ("mono", "renk", "benzer_L", "benzer_R"), "Özgün seçim sınıfı")
        original[uid] = dict(
            group=e["group"],
            pool=section,
            original_category=row["group"],
            side=side,
            priority=(key, side) in priority,
            static=obs,
            other_side=obs_other.get("flag"),
            full=saved["hybrid"],
            yolo=saved["yolo"],
            zoom=z["flag"],
            wide=big,
            tight=small,
            actual_animals=None,
            posture=None,
            temporal_alarm=None,
            risk_score=None,
            full_cows=len(h),
            full_aligned_with_wide=indices,
            full_max_iou_to_wide=[
                rounded(max((box_iou(ref, b[:4]) for b in h), default=0)) for ref in truth
            ],
            full_selected_boxes=[h[j] for j in saved["hybrid"]["ids"]],
        )
        check(len(details[uid]["instances"]) == len(truth), "Maske uyuşmuyor")
        observed = geometry(frozen / R / "maske/ozel" / (uid + ".npz"))
        points = keypoints(pose[view], small["boxes"])
        a, b = obs["coverage"]
        after = ctx["cases"][uid]["posthoc_p_lying"]
        aux = nose.get(key, {}) if side == "R" else {}
        txt = texture.get(key, {}).get("summary", {}).get(side, {})
        features[uid] = dict(
            **observed,
            **points,
            aux_right_distinct_heads=aux.get("distinct"),
            aux_right_neighbors=aux.get("neighbors_visible"),
            aux_right_nose_shift=aux.get("target", {}).get("delta"),
            source_similarity=txt.get("mean"),
            wide_projection=a,
            tight_projection=b,
            crop_delta=rounded(abs(a - b)),
            min_teacher_confidence=min(big["confidence"] + small["confidence"]),
            target_cross_view_iou=rounded(box_iou(truth[1], small["boxes"][1])),
            min_box_repeat_iou=rounded(min(box_iou(t, z) for t, z in zip(truth, small["boxes"]))),
            triple_gap=small.get("projected_gap"),
            pair_horizontal=small.get("horizontal"),
            foot_support=len(obs["foot_index"]) if "foot_index" in obs else None,
            complete_full_proxy=int(len(indices) == len(truth)),
            target_full_proxy=int(1 in indices),
            posthoc_lying=after["wide"][1],
            posthoc_tight_lying=after["tight"][1],
            stall_intrusion=None,
            physical_visible_area=None,
            occlusion_fraction=None,
            displacement=None,
            motion=None,
            duration=None,
            tracking=None,
        )
    check(len(original) == 24 and sum(v["priority"] for v in original.values()) == 2, "Eşleme")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "sabit.json", dict(batch=bucket["batch"], predictions=original))
    write(dest / "olcum.json", features)
    write(dest / "baglam.json", ctx)
    write(
        dest / "yontem.json",
        dict(
            batch=bucket["batch"],
            snapshot_sha256=sha(frozen / "kayit.json"),
            snapshot_utc=meta["utc"],
            previous_director_sha256=meta["previous_archive"],
            original_archive_comparison=meta["agreement"],
            model_sha256=meta["models"],
            original_inputs_sha256={
                (
                    k
                    if not k.startswith(".yerel/")
                    else "input-" + str(i + 1).zfill(3) + "-" + Path(k).name
                ): v
                for i, (k, v) in enumerate(sorted(meta["files"].items()))
                if k.startswith("takimlar/")
                or k.endswith(
                    (
                        "yanit.json",
                        "esleme.json",
                        "_kanit.json",
                        "_poz.json",
                        "_bulgu.json",
                        "sinyal.jsonl",
                        "gozlem.jsonl",
                        "anchor.json",
                        "kirpim.json",
                        "_df.json",
                        "_rt.json",
                        "doku_olcum.json",
                        "bas_ayrinti.json",
                        "detay.json",
                        "aday.json",
                        "secim.json",
                    )
                )
            },
            frame_digest_count=len(meta["images"]),
            source_verified=24,
            views_reproduced=48,
            teacher=dict(
                df=0.55,
                rt_L=0.45,
                rt_R=0.25,
                iou=0.5,
                cow_nms=0.65,
                crop_match=0.45,
                nose_shift=0.10,
                foot_shift=0.10,
                confidence=0.35,
                flip=0.06,
            ),
            projection=dict(
                pair_min=0.15,
                pair_horizontal=0.5,
                triple_each=0.08,
                triple_union=0.5,
                targets=anchors,
            ),
            full_host=dict(yolo=0.40, nms=0.65, center=0.35, join=0.5),
            reviewer_count=1,
            operational_alarms=None,
            prior_risk_probability=None,
        ),
    )
    shutil.copyfile(frozen / "yanit.json", dest / "yanit.json")
    print("Özgün sinyal", len(original), "iki kadraj ve iki tam kare koşulu doğrulandı")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    for name in ("frozen", "context", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    build(a.frozen, a.context, a.dest)
