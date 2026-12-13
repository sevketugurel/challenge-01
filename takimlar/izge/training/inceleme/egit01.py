"""Açık veri, sığır sınıfı, bilinen küçük ağ. Sabit son dönem ve yerel devam noktası."""

import argparse
import os
import random
import json
import hashlib
import math
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from copy import deepcopy
from agirlik import candidates, image
from kucuk_tespit import detector, criterion
from ortak01 import write
from olcum01 import score, compare


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(ok):
    if not ok:
        raise ValueError("Veri veya deney kimliği uyuşmuyor")


def dataset(folder, conf, split, width):
    source = folder / (split + ".npz")
    m = conf[split]
    require(digest(source) == m["sha256"] and split in ("train", "val"))
    with np.load(source, allow_pickle=False) as a:
        meta, off, y, gray = (a[k] for k in ("metadata", "offsets", "labels", "gray"))
    require(
        len(meta) == m["n"]
        and len(y) == m["boxes"]
        and len(off) == len(meta) + 1
        and off[0] == 0
        and off[-1] == len(y)
        and (np.diff(off) > 0).all()
        and gray.dtype == np.uint8
        and set(meta[:, 2]) == set(m["groups"])
        and len(set(map(tuple, meta[:, 2:]))) == len(meta)
    )
    require(
        y.shape == (len(y), 5)
        and np.isfinite(y).all()
        and np.isin(y[:, 0], [0, 1]).all()
        and np.all(y[:, 1:3] < y[:, 3:])
        and np.all((y >= 0) & (y <= 1))
    )
    x, records = [], []
    begin = 0
    for i, (w, h, g, idx) in enumerate(meta.tolist()):
        require(0 < w < 2048 and 0 < h < 1024)
        im = gray[begin : begin + w * h].reshape(h, w)
        begin += w * h
        x.append(image(im, width))
        records.append(
            dict(
                id=str(i),
                width=w,
                height=h,
                group=g,
                index=idx,
                boxes=y[off[i] : off[i + 1]].tolist(),
            )
        )
    require(begin == len(gray))
    return np.stack(x), records


def sample(im, boxes, rng, partial):
    h, w = im.shape
    size = np.array([w, h])
    scale = rng.uniform(0.82, 1.16)
    flip = rng.random() < 0.5
    shift = (1 - scale) * size * 0.5 + rng.uniform(-1, 1, 2) * size / 12
    warp = np.float32([[scale, 0, shift[0]], [0, scale, shift[1]]])
    result = cv2.warpAffine(
        im[:, ::-1] if flip else im, warp, (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    result = np.clip(result * rng.uniform(0.7, 1.2) + rng.uniform(-0.23, 0.23), -1, 1)
    label = np.zeros((5, h // 8, w // 8), np.float32)
    strips = []
    collision = 0
    for _, x, y, r, b in boxes:
        if flip:
            x, r = 1 - r, 1 - x
        a = np.clip([x, y] * size * scale + shift, 0, size)
        u = np.clip([r, b] * size * scale + shift, 0, size)
        dx, dy = u - a
        if min(dx, dy) < 8:
            continue
        cx, cy = (a + u) / 16
        i, j = int(cy), int(cx)
        if label[0, i, j]:
            collision += 1
            continue
        label[:, i, j] = [1, cx - j - 0.5, cy - i - 0.5, math.log(dx / 48), math.log(dy / 48)]
        strips.append((a, u))
    # Aynı tohum ve geometrik artırım, her kolda aynı rastgele sayı tüketimi.
    toss, start, offset, shade = rng.random(4)
    if partial and toss < 0.50 and strips:
        v, u = strips[int(start * len(strips))]
        corner = int(v[0] + (0.05 + 0.68 * offset) * (u[0] - v[0]))
        span = max(2, int((u[0] - v[0]) * 0.18))
        result[int(v[1]) : int(u[1]), corner : corner + span] = 2 * shade - 1
    return result, label, collision


def config(folder):
    conf = json.loads((folder / "train_config.json").read_text())
    sets = [set(conf[f]["groups"]) for f in ("train", "val")] + [set(conf["holdout_groups"])]
    require(
        conf["source"] == "10.5281/zenodo.20426189"
        and conf["license"] == "CC BY 4.0"
        and not any(s & t for i, s in enumerate(sets) for t in sets[:i])
        and conf["initial"] == digest(folder / "start.pt")
        and conf["epochs"] == 6
        and conf["threshold"] == 0.35
    )
    return conf


def train(folder, output, arm, device, limit=None):
    cfg = config(folder)
    width, partial = cfg["arms"][arm]
    seed = cfg["seed"]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device in ("cpu", "cuda"):
        torch.use_deterministic_algorithms(True)
    if device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    x, labels = dataset(folder, cfg, "train", width)
    val, items = dataset(folder, cfg, "val", width)
    model = detector()
    model.load_state_dict(torch.load(folder / "start.pt", map_location="cpu", weights_only=True))
    model.to(device)
    smooth = arm.startswith("ema")
    ema = deepcopy(model).eval().requires_grad_(False) if smooth else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0005)
    run = output / arm
    run.mkdir(parents=True, exist_ok=True)
    stamp = [digest(folder / "train_config.json"), arm, width, seed, str(torch.__version__)]
    hist = []
    file = run / "last.pt"
    if file.exists():
        d = torch.load(file, map_location="cpu", weights_only=True)
        require(d["experiment"] == stamp)
        model.load_state_dict(d["raw"] if smooth else d["model"])
        if smooth:
            ema.load_state_dict(d["model"])
        opt.load_state_dict(d["optimizer"])
        hist = d["history"]
        print(arm, "devam", len(hist), flush=True)
    total = cfg["epochs"] if limit is None else min(cfg["epochs"], limit)
    for epoch in range(len(hist), total):
        tic = time.perf_counter()
        model.train()
        rng = np.random.default_rng(seed + epoch)
        losses = []
        collisions = 0
        for subset in np.array_split(
            rng.permutation(len(labels)), math.ceil(len(labels) / cfg["batch"])
        ):
            batch = [sample(x[i], labels[i]["boxes"], rng, partial) for i in subset]
            xx, yy, cc = zip(*batch)
            collisions += sum(cc)
            xx, yy = [torch.from_numpy(np.stack(z)).float().to(device) for z in (xx, yy)]
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xx[:, None]), yy)
            if not torch.isfinite(loss):
                raise ValueError("Kayıp")
            loss.backward()
            opt.step()
            if smooth:
                with torch.no_grad():
                    for s, t in zip(ema.state_dict().values(), model.state_dict().values()):
                        if s.is_floating_point():
                            s.lerp_(t, 1 - cfg["decay"])
                        else:
                            s.copy_(t)
            losses.append(float(loss.detach().cpu()))
        model.eval()
        deploy = ema if smooth else model
        with torch.inference_mode():
            result = torch.cat(
                [deploy(u.to(device)).cpu() for u in torch.from_numpy(val[:, None]).split(12)]
            ).numpy()
        pred = {row["id"]: candidates(raw) for row, raw in zip(items, result)}
        measured = score(items, pred)
        hist.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                seconds=time.perf_counter() - tic,
                collisions=collisions,
                val=measured,
                group=compare(items, pred),
                backend=device,
            )
        )
        torch.save(
            dict(
                model=deploy.state_dict(),
                raw=model.state_dict() if smooth else None,
                optimizer=opt.state_dict(),
                history=hist,
                experiment=stamp,
            ),
            file.with_suffix(".part"),
        )
        file.with_suffix(".part").replace(file)
        write(
            run / "training.json",
            dict(
                arm=arm,
                seed=seed,
                backend=device,
                experiment=stamp,
                history=hist,
                final=len(hist) == cfg["epochs"],
            ),
        )
        print(
            arm, epoch + 1, "TP FP F1", measured["tp"], measured["fp"], measured["f1"], flush=True
        )
    return hist


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--arm",
        choices=["all", "control", "resolution", "partial", "ema", "ema_partial"],
        default="all",
    )
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    for arm in config(a.data)["arms"] if a.arm == "all" else [a.arm]:
        train(a.data, a.out, arm, a.device, a.limit)
