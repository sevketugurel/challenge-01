"""Aynı hayvan önerilerini iki kadrajda karşılaştır. Tamamen çevrimdışı gözlem."""

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
from PIL import Image
from komsu_tara import normalized

REV = "de431c4043854a71d8101e17995dfe596bf101a5"
WEIGHT = "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"


def load(device):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    from transformers import Sam2Config, Sam2Model, Sam2Processor, Sam2ImageProcessorFast

    torch.set_num_threads(3)
    torch.manual_seed(17)
    p = Path.home() / ".cache/huggingface/hub/models--facebook--sam2.1-hiera-tiny/snapshots" / REV
    if hashlib.sha256((p / "model.safetensors").read_bytes()).hexdigest() != WEIGHT:
        raise ValueError("Öğretmen kaynağı eşleşmedi")
    config = Sam2Config.from_dict(json.loads((p / "config.json").read_text()))
    model, info = Sam2Model.from_pretrained(
        str(p), config=config, local_files_only=True, output_loading_info=True
    )
    if any(info.values()):
        raise RuntimeError("Beklenmeyen model parametreleri")
    model.eval().to(device)
    proc = Sam2Processor(image_processor=Sam2ImageProcessorFast())

    @torch.inference_mode()
    def predict(img, prompts):
        args = proc(images=img, input_boxes=[prompts.tolist()], return_tensors="pt")
        result = model(
            pixel_values=args["pixel_values"].to(device),
            input_boxes=args["input_boxes"].to(device),
            multimask_output=False,
        )
        masks = proc.image_processor.post_process_masks(
            result.pred_masks.cpu(), args["original_sizes"]
        )[0]
        return masks[:, 0].numpy().astype(np.uint8)

    return predict


def iou(a, b):
    return int((a & b).sum()) / max(1, int((a | b).sum()))


def axis(mask):
    # Orientation modulo 180 degrees. Almost circular masks give unreliable axes.
    m = cv2.moments(mask, True)
    if m["m00"] < 30:
        return None
    xx, yy, xy = m["mu20"], m["mu02"], m["mu11"]
    gap = math.hypot(xx - yy, 2 * xy)
    if gap < 0.25 * (xx + yy):
        return None
    return math.degrees(0.5 * math.atan2(2 * xy, xx - yy))


def project(masks, focus, size):
    h, w = masks.shape[-2:]
    x, y, r, b = np.rint(np.clip(focus, 0, 1) * [w, h, w, h]).astype(int)
    if r <= x or b <= y:
        raise ValueError("Kadrajlar kesişmiyor")
    return np.stack(
        [
            cv2.resize(np.ascontiguousarray(m[y:b, x:r]), size, interpolation=cv2.INTER_NEAREST)
            for m in masks
        ]
    )


def run(case_root, blind, output, device):
    keys = json.loads((blind / "ozel/esleme.json").read_text())["entries"]
    source = case_root / "ozel"
    windows = json.loads((source / "kirpim.json").read_text())
    inputs = {
        k: json.loads((source / (k + "_bulgu.json")).read_text()) for k in ("arsiv", "benzer")
    }
    cv2.setNumThreads(1)
    output.mkdir(parents=True)
    priv = output / "ozel"
    priv.mkdir()
    begin = time.perf_counter()
    predict = load(device)
    init = time.perf_counter() - begin
    timing = []
    data = defaultdict(list)
    counts = Counter()
    records = {}
    for uid, entry in sorted(keys.items()):
        view = entry["view"]
        selected = inputs[entry["section"]][entry["key"]]["views"]
        mode = "standard" if view == "sol" else "weak"
        pairs = {}
        for name in (view, view + "_genis"):
            metadata = selected[name][mode]
            raw = metadata["boxes"]
            if len(raw) != (2 if view == "sol" else 3):
                raise ValueError("Hatalı kişi sayısı")
            with Image.open(source / "kesit" / (entry["key"] + "_" + name + ".jpg")) as jpg:
                img = jpg.convert("RGB")
            w, h = img.size
            if name == view:
                size = (round(360 * w / h), 360)
            region = normalized(windows[name], windows["genel"])
            prompts = np.clip([normalized(b, region) for b in raw], 0, 1) * [w, h, w, h]
            if np.any(prompts[:, 2:] <= prompts[:, :2]):
                raise ValueError("Geçersiz istem kutusu")
            tic = time.perf_counter()
            pred = predict(img, prompts)
            timing.append((time.perf_counter() - tic) * 1000)
            rect = np.zeros_like(pred)
            for j, (left, t, r, b) in enumerate(prompts.round().astype(int)):
                rect[j, t:b, left:r] = 1
            focus = normalized(windows[view], windows[name])
            pairs[name] = (project(rect, focus, size), project(pred, focus, size))
            counts["views"] += 1
            counts["prompts"] += len(raw)
        (bo, ma), (b2, m2) = pairs.values()
        counts["scenes"] += 1
        np.savez_compressed(priv / (uid + ".npz"), boxes=bo, masks=ma, wide_boxes=b2, wide_masks=m2)
        data["visible_box_union"].append(float(bo.max(0).mean()))
        data["visible_mask_union"].append(float(ma.max(0).mean()))
        data["mask_coverage_change"].append(abs(float(ma.max(0).mean() - m2.max(0).mean())))
        conflicts = []
        for i, j in combinations(range(len(bo)), 2):
            bi, mi = iou(bo[i], bo[j]), iou(ma[i], ma[j])
            data["adjacent_box_iou"].append(bi)
            data["adjacent_mask_iou"].append(mi)
            counts["box_collapse_proxy"] += int(bi >= 0.70)
            counts["mask_collapse_proxy"] += int(mi >= 0.70)
            counts["overlap_reduced"] += int(bi - mi > 0.05)
            counts["overlap_increased"] += int(mi - bi > 0.05)
            if mi >= 0.70:
                conflicts.append([i, j])
        records[uid] = {"mask_conflict_pairs": conflicts, "instances": []}
        for a, b, c, d in zip(bo, ma, b2, m2):
            bi, mi = iou(a, c), iou(b, d)
            data["view_box_iou"].append(bi)
            data["view_mask_iou"].append(mi)
            counts["instances"] += 1
            counts["box_consistent_50"] += int(bi >= 0.5)
            counts["mask_consistent_50"] += int(mi >= 0.5)
            counts["mask_invalid_proxy"] += int(min(b.sum(), d.sum()) < 30)
            data["mask_inside_box"].append(float((a & b).sum()) / max(1, int(b.sum())))
            alpha, beta = axis(b), axis(d)
            if alpha is not None and beta is not None:
                angle = abs(alpha - beta)
                data["axis_difference_deg"].append(min(angle, 180 - angle))
            records[uid]["instances"].append([round(bi, 4), round(mi, 4)])
        print("Yerel çift kadraj", counts["scenes"], flush=True)

    def stats(vals):
        return dict(
            n=len(vals),
            median=round(float(np.median(vals)), 5),
            mean=round(float(np.mean(vals)), 5),
            p95=round(float(np.percentile(vals, 95)), 5),
        )

    out = dict(
        model="facebook/sam2.1-hiera-tiny",
        revision=REV,
        weight_sha256=WEIGHT,
        license="Apache-2.0",
        device=device,
        init_s=round(init, 3),
        first_ms=round(timing[0], 3),
        warm_ms=stats(timing[1:]),
        prompt_source="offline_teacher_boxes",
        peak_process_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1048576 if sys.platform == "darwin" else 1024),
            2,
        ),
        counts=dict(counts),
        stats={k: stats(v) for k, v in data.items()},
        verified_masks=0,
        training=False,
    )
    (priv / "detay.json").write_text(json.dumps(records))
    (output / "maske.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print("Bitti", dict(counts))


if __name__ == "__main__":
    os.umask(0o077)
    a = argparse.ArgumentParser()
    for n in ("examples", "blind", "output"):
        a.add_argument(n, type=Path)
    a.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = a.parse_args()
    run(args.examples, args.blind, args.output, args.device)
