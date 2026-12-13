"""COCO öğretmeni ile yerel ön etiketleme. İndirme, uzaktan kod ve telemetri kapalı."""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
    os.environ[key] = "1"

MODELS = {
    "rt": ("PekingU/rtdetr_v2_r101vd", "2c5dbbd2d4d8c8814827a3b42737ba1afce3cf2a"),
    "df": ("ustc-community/dfine-xlarge-obj2coco", "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d"),
}


def run(paths, dest, key, device, batch):
    import torch
    from envanter import read, save
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    torch.set_num_threads(4)
    torch.manual_seed(17)
    repo, rev = MODELS[key]
    folder = (
        Path.home()
        / ".cache/huggingface/hub"
        / ("models--" + repo.replace("/", "--"))
        / "snapshots"
        / rev
    )
    if not folder.is_dir() or "license: apache-2.0" not in (folder / "README.md").read_text().lower():
        raise RuntimeError("Lisansı doğrulanmış yerel sürüm yok")
    cached = read(dest, {})

    # Aynı kimlikte farklı görüntü veya sürüm önbellekten sessizce alınmaz.
    digest = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in paths.items()}
    todo = [
        (name, path)
        for name, path in paths.items()
        if cached.get(name, {}).get("revision") != rev or cached[name].get("sha256") != digest[name]
    ]
    if not todo:
        print("Önbellekte", len(paths))
        return
    model = (
        AutoModelForObjectDetection.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    prep = AutoImageProcessor.from_pretrained(
        str(folder), local_files_only=True, use_fast=False, trust_remote_code=False
    )
    names = model.config.id2label
    assert "cow" in names.values()
    delay, n = [], []
    for i in range(0, len(todo), batch):
        group = todo[i : i + batch]
        images = [Image.open(f).convert("RGB") for _, f in group]
        start = time.perf_counter()
        with torch.inference_mode():
            inputs = prep(images=images, return_tensors="pt")
            out = model(**{k: v.to(device) for k, v in inputs.items()})
            boxes = prep.post_process_object_detection(
                out, target_sizes=[(1, 1)] * len(group), threshold=0.12
            )
        for (ident, _), pred in zip(group, boxes):
            det = []
            for lab, score, box in zip(
                pred["labels"].tolist(), pred["scores"].tolist(), pred["boxes"].tolist()
            ):
                if names[lab] not in ("cow", "horse", "sheep", "person", "dog", "elephant"):
                    continue
                xy = [round(min(1.0, max(0.0, v)), 5) for v in box]
                if xy[2] > xy[0] and xy[3] > xy[1]:
                    det.append([names[lab], round(score, 5), *xy])
            cached[ident] = dict(
                model=key, revision=rev, origin="machine_unverified", sha256=digest[ident], boxes=det
            )
            n.append(sum(b[0] == "cow" and b[1] >= 0.45 for b in det))
        delay.append((time.perf_counter() - start) / len(group))
        if i % (batch * 10) == 0 or i + batch >= len(todo):
            save(dest, cached)
            print(
                key,
                device,
                len(n),
                "medyan inek",
                statistics.median(n),
                "ms/örnek",
                round(1000 * statistics.median(delay)),
                flush=True,
            )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("samples", type=Path, help="Kimlik ve hazırlanan yerel karelerin göreli yolları")
    p.add_argument("dest", type=Path)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--device", choices=["mps", "cpu", "cuda"], default="cpu")
    p.add_argument("--batch", type=int, default=2)
    a = p.parse_args()
    run(json.loads(a.samples.read_text()), a.dest, a.model, a.device, a.batch)
