"""Küçük aday deneyi. Tek geçişli ızgara dedektörü yalnız açık eğitim görüntülerini görür."""

import argparse
import hashlib
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from merkez import WIDTH, HEIGHT, STEP, resize, decode, iou
from tespit import pairs
from torch import nn
from torch.nn import functional as F

SEED = 17


def detector():
    layers = []
    incoming = 1
    for ch, stride in [
        (12, 2),
        (16, 1),
        (24, 2),
        (24, 1),
        (40, 2),
        (48, 1),
        (48, 1),
        (48, 1),
        (48, 1),
    ]:
        layers.extend(
            [
                nn.Conv2d(incoming, ch, 3, padding=1, stride=stride, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(),
            ]
        )
        incoming = ch
    layers.append(nn.Conv2d(incoming, 5, 1))
    nn.init.constant_(layers[-1].bias[0], -3.0)
    return nn.Sequential(*layers)


def load(manifest, mapping, fold):
    from envanter import read

    files = read(mapping)
    corpus = read(manifest)
    if corpus["source"] != "10.5281/zenodo.20426189":
        raise ValueError("Beklenmedik veri kaynağı")
    batch = []
    for r in corpus["samples"]:
        if r["split"] != fold:
            continue
        key = r["id"]
        path = Path(files[key]["path"])
        if (
            files[key]["source"] != "Z1"
            or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]
        ):
            raise ValueError("Kaynak doğrulaması başarısız")
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        batch.append((key, resize(im), r["boxes"]))
    return batch


def sample(image, boxes, rng, *, weighted=False):
    flip = rng.random() < 0.5
    scale = float(rng.uniform(0.82, 1.16))
    offset = rng.uniform(-1, 1, 2) * [32, 16]
    size = np.array([WIDTH, HEIGHT])
    base = (1 - scale) * size * 0.5 + offset
    warp = np.float32([[scale, 0, base[0]], [0, scale, base[1]]])
    src = image[:, ::-1] if flip else image
    aug = cv2.warpAffine(src, warp, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    aug = np.clip(aug * rng.uniform(0.7, 1.2) + rng.uniform(-0.23, 0.23), -1, 1)
    y = np.zeros((5, HEIGHT // STEP, WIDTH // STEP), np.float32)
    extra = np.ones_like(y[0])
    for idx, (label, x1, y1, x2, y2) in enumerate(boxes):
        if flip:
            x1, x2 = 1 - x2, 1 - x1
        xy = np.clip([x1, y1] * size * scale + base, 0, size)
        uv = np.clip([x2, y2] * size * scale + base, 0, size)
        w, h = uv - xy
        if min(w, h) < 8:
            continue
        cx, cy = (xy + uv) / (2 * STEP)
        j, i = int(cx), int(cy)
        y[:, i, j] = [1, cx - j - 0.5, cy - i - 0.5, math.log(w / 48), math.log(h / 48)]
        if weighted:
            crowded = any(
                j != idx and iou(boxes[idx][1:], b[1:]) >= 0.10 for j, b in enumerate(boxes)
            )
            extra[i, j] = 1 + 0.5 * int(label == 1) + 0.5 * int(crowded)
    if weighted:
        return aug, np.concatenate((y, extra[None]))
    return aug, y


def criterion(out, truth):
    p = out[:, 0].sigmoid()
    pos = truth[:, 0]
    weights = torch.where(pos > 0.5, (1 - p) ** 2, p**2)
    focal = F.binary_cross_entropy_with_logits(out[:, 0], pos, reduction="none")
    reg = F.smooth_l1_loss(out[:, 1:], truth[:, 1:5], reduction="none", beta=0.2)
    if truth.shape[1] == 6:
        gain = truth[:, 5]
        # Negatifleri koru. Pozitiflerin toplam ağırlığı iki kolda da aynı kalsın.
        gain = torch.where(pos > 0, gain * pos.sum() / (gain * pos).sum().clamp_min(1), 1.0)
        weights = weights * gain
        reg = reg * gain[:, None]
    return ((focal * weights).sum() + 0.55 * (reg * pos[:, None]).sum()) / pos.sum().clamp_min(1)


def evaluate(raw, labels, threshold):
    actual = sum(len(b) for b in labels)
    detected = matched = loose = 0
    for item, b in zip(raw, labels):
        pred = decode(item, threshold)
        detected += len(pred)
        matched += len(pairs(pred, b))
        loose += len(pairs(pred, b, 0.3))
    return dict(
        n=len(raw),
        gt=actual,
        det=detected,
        tp=matched,
        p=round(matched / max(1, detected), 4),
        r=round(matched / max(1, actual), 4),
        f1=round(2 * matched / max(1, detected + actual), 4),
        f1_30=round(2 * loose / max(1, detected + actual), 4),
        threshold=threshold,
    )


def train(manifest, mapping, out, device="mps", epochs=12):
    from envanter import save

    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train = load(manifest, mapping, "train")
    val = load(manifest, mapping, "val")
    x = torch.from_numpy(np.stack([i[1] for i in val])[:, None]).to(device)
    y = [i[2] for i in val]
    net = detector().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0005)
    out.mkdir(exist_ok=True, parents=True)
    history = []
    latest = out / "last.pt"
    identity = (hashlib.sha256(manifest.read_bytes()).hexdigest(), SEED, device, epochs)
    if latest.exists():
        checkpoint = torch.load(latest, weights_only=True, map_location="cpu")
        if identity != checkpoint["identity"]:
            raise ValueError("Deney değişti")
        history = checkpoint["history"]
        opt.load_state_dict(checkpoint["optimizer"])
        net.load_state_dict(checkpoint["net"])
    print(
        "Eğitim/doğrulama",
        len(train),
        len(val),
        "parametre",
        sum(p.numel() for p in net.parameters()),
    )
    for ep in range(len(history), epochs):
        start = time.perf_counter()
        net.train()
        losses = []
        rng = np.random.default_rng(SEED + ep)
        for g in opt.param_groups:
            g["lr"] = 0.002 if ep < epochs * 0.7 else 0.0005
        for idx in np.array_split(rng.permutation(len(train)), math.ceil(len(train) / 12)):
            data = [sample(*train[i][1:], rng) for i in idx]
            imgs, target = (torch.from_numpy(np.stack(z)).float().to(device) for z in zip(*data))
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(imgs[:, None]), target)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        net.eval()
        with torch.inference_mode():
            raw = torch.cat([net(part).cpu() for part in x.split(12)]).numpy()
        refs = [evaluate(raw, y, t) for t in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)]
        best = max(refs, key=lambda s: s["f1"])
        if not history or best["f1"] > max(item["f1"] for item in history):
            torch.save(
                dict(net=net.state_dict(), identity=identity, epoch=ep + 1, val=best),
                out / "best.tmp",
            )
            (out / "best.tmp").replace(out / "best.pt")
        item = dict(
            epoch=ep + 1,
            elapsed=round(time.perf_counter() - start, 3),
            loss=round(float(np.mean(losses)), 3),
            **best,
        )
        history.append(item)
        torch.save(
            dict(
                net=net.state_dict(), identity=identity, history=history, optimizer=opt.state_dict()
            ),
            out / "last.tmp",
        )
        (out / "last.tmp").replace(latest)
        save(out / "track.json", history)
        print(item, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("manifest", "mapping", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    a = p.parse_args()
    train(a.manifest, a.mapping, a.out, a.device)
